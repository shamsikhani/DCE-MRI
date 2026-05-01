from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.stats import wilcoxon
from tqdm import tqdm

from BreastDM_UNet2D_Baseline import (
    build_case_entries,
    choose_device,
    dice_iou_sensitivity,
    init_model,
    normalize_channels,
    pearson_corr,
    prepare_case_tensor,
    read_metadata,
    spearman_corr,
)
from PublicMRI_Union_UNet2D import (
    CaseEntry,
    load_model_from_checkpoint,
    predict_case_mask_cascade,
    predict_case_mask_single,
)


EPS = 1e-6


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    checkpoint: str | None = None
    threshold: float | None = None
    use_tta: bool = False
    use_lcc: bool = False
    needs_threshold_search: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparative BreastDM research study and final-result generator.")
    parser.add_argument("--data-dir", default="data/BreastDM", help="Prepared BreastDM tensor directory.")
    parser.add_argument("--metadata-file", default="data/BreastDM/breastdm_meta_data.json", help="BreastDM metadata JSON.")
    parser.add_argument("--baseline-checkpoint", default="outputs/breastdm_unet2d_final/best_model.pth", help="Best checkpoint from the sequence-aware channel model.")
    parser.add_argument("--union-checkpoint", default="outputs/public_union_breastdm_phase2_baseline/best_model.pth", help="Best checkpoint from the union-mask model.")
    parser.add_argument("--roi-checkpoint", default="outputs/public_union_breastdm_phase2_roi/best_model.pth", help="Best checkpoint from the ROI stage-2 model.")
    parser.add_argument("--output-dir", default="outputs/breastdm_research_study", help="Final study output directory.")
    parser.add_argument("--image-size", type=int, default=256, help="Inference image size.")
    parser.add_argument("--input-channels", type=int, default=3, help="Model input channel count.")
    parser.add_argument("--inference-batch-size", type=int, default=16, help="Batch size for case inference.")
    parser.add_argument("--roi-padding", type=int, default=24, help="ROI padding used by the cascade model.")
    parser.add_argument("--threshold-min", type=float, default=0.35, help="Minimum threshold for validation sweep.")
    parser.add_argument("--threshold-max", type=float, default=0.60, help="Maximum threshold for validation sweep.")
    parser.add_argument("--threshold-step", type=float, default=0.01, help="Step size for validation sweep.")
    parser.add_argument("--bootstrap-samples", type=int, default=5000, help="Number of bootstrap samples for confidence intervals.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="", help="Optional torch device override.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_baseline_model(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model = init_model(device)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def case_entry_from_baseline(entry: dict) -> CaseEntry:
    return CaseEntry(
        dataset="BreastDM",
        case_id=entry["case_id"],
        split=entry["split"],
        label_kind="dense_mask",
        image_path=entry["image_path"],
        mask_path=entry["mask_path"],
        box_path=None,
        num_slices=int(entry["num_slices"]),
        num_channels=3,
        height=369,
        width=369,
        voxel_volume_mm3=None,
    )


def largest_connected_component(mask: torch.Tensor) -> torch.Tensor:
    array = mask.cpu().numpy().astype(np.uint8)
    labeled, num_components = ndimage.label(array)
    if num_components <= 1:
        return mask
    component_sizes = ndimage.sum(array, labeled, range(1, num_components + 1))
    largest_component = int(np.argmax(component_sizes)) + 1
    filtered = (labeled == largest_component).astype(np.float32)
    return torch.from_numpy(filtered)


def predict_baseline_case(
    model: torch.nn.Module,
    entry: dict,
    image_size: int,
    device: torch.device,
    threshold: float,
    use_tta: bool,
    use_lcc: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    images, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], image_size)
    with torch.no_grad():
        logits = model(images.to(device))
        if use_tta:
            for dims in ((3,), (2,), (2, 3)):
                logits += torch.flip(model(torch.flip(images, dims=dims).to(device)), dims=dims)
            logits /= 4.0
        probs = torch.sigmoid(logits).cpu()
    pred_union = (probs > threshold).float().max(dim=1).values
    if use_lcc:
        pred_union = largest_connected_component(pred_union)
    target_union = masks.max(dim=1).values
    return pred_union, target_union


def threshold_grid(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


def evaluate_baseline_mean_dice(
    model: torch.nn.Module,
    entries: list[dict],
    split: str,
    image_size: int,
    device: torch.device,
    threshold: float,
    use_tta: bool,
    use_lcc: bool,
) -> float:
    dice_scores = []
    for entry in [item for item in entries if item["split"] == split]:
        pred_union, target_union = predict_baseline_case(
            model,
            entry,
            image_size=image_size,
            device=device,
            threshold=threshold,
            use_tta=use_tta,
            use_lcc=use_lcc,
        )
        dice_scores.append(
            dice_iou_sensitivity(
                pred_union.unsqueeze(0).unsqueeze(0),
                target_union.unsqueeze(0).unsqueeze(0),
            )["dice"]
        )
    return float(np.mean(dice_scores))


def tune_baseline_threshold(
    model: torch.nn.Module,
    entries: list[dict],
    image_size: int,
    device: torch.device,
    use_tta: bool,
    use_lcc: bool,
    threshold_values: list[float],
) -> tuple[float, list[dict]]:
    sweep_rows = []
    best_threshold = threshold_values[0]
    best_val_dice = -math.inf
    for threshold in threshold_values:
        val_dice = evaluate_baseline_mean_dice(
            model,
            entries,
            split="val",
            image_size=image_size,
            device=device,
            threshold=threshold,
            use_tta=use_tta,
            use_lcc=use_lcc,
        )
        test_dice = evaluate_baseline_mean_dice(
            model,
            entries,
            split="test",
            image_size=image_size,
            device=device,
            threshold=threshold,
            use_tta=use_tta,
            use_lcc=use_lcc,
        )
        row = {
            "use_tta": use_tta,
            "use_lcc": use_lcc,
            "threshold": threshold,
            "val_mean_dice": val_dice,
            "test_mean_dice": test_dice,
        }
        sweep_rows.append(row)
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_threshold = threshold
    return best_threshold, sweep_rows


def evaluate_case_rows(
    method_name: str,
    family: str,
    test_entries: list[dict],
    predictor,
) -> list[dict]:
    rows = []
    for entry in tqdm(test_entries, desc=f"Evaluating {method_name}"):
        pred_union, target_union = predictor(entry)
        metrics = dice_iou_sensitivity(
            pred_union.unsqueeze(0).unsqueeze(0),
            target_union.unsqueeze(0).unsqueeze(0),
        )
        reference_voxels = float(target_union.sum().item())
        predicted_voxels = float(pred_union.sum().item())
        absolute_percentage_error = abs(predicted_voxels - reference_voxels) / max(reference_voxels, 1.0)
        rows.append(
            {
                "method": method_name,
                "family": family,
                "case_id": entry["case_id"],
                "union_case_dice": metrics["dice"],
                "union_case_iou": metrics["iou"],
                "union_case_sensitivity": metrics["sensitivity"],
                "reference_union_voxels": reference_voxels,
                "predicted_union_voxels": predicted_voxels,
                "absolute_percentage_error": absolute_percentage_error,
                "prediction_empty": int(predicted_voxels == 0),
            }
        )
    return rows


def summarize_method(rows: list[dict]) -> dict[str, float]:
    reference = np.array([row["reference_union_voxels"] for row in rows], dtype=np.float64)
    predicted = np.array([row["predicted_union_voxels"] for row in rows], dtype=np.float64)
    dice_values = np.array([row["union_case_dice"] for row in rows], dtype=np.float64)
    iou_values = np.array([row["union_case_iou"] for row in rows], dtype=np.float64)
    sensitivity_values = np.array([row["union_case_sensitivity"] for row in rows], dtype=np.float64)
    absolute_errors = np.abs(predicted - reference)
    absolute_percentage_errors = np.array([row["absolute_percentage_error"] for row in rows], dtype=np.float64)
    median_reference = np.median(reference)
    small_mask = reference < median_reference
    large_mask = ~small_mask

    return {
        "test_union_case_dice_mean": float(np.mean(dice_values)),
        "test_union_case_dice_median": float(np.median(dice_values)),
        "test_union_case_iou_mean": float(np.mean(iou_values)),
        "test_union_case_sensitivity_mean": float(np.mean(sensitivity_values)),
        "test_small_tumour_dice_mean": float(np.mean(dice_values[small_mask])),
        "test_large_tumour_dice_mean": float(np.mean(dice_values[large_mask])),
        "test_volume_mae_voxels": float(np.mean(absolute_errors)),
        "test_volume_mape_percent": float(np.mean(absolute_percentage_errors) * 100.0),
        "test_volume_pearson": pearson_corr(reference, predicted),
        "test_volume_spearman": spearman_corr(reference, predicted),
        "test_empty_prediction_cases": int(sum(row["prediction_empty"] for row in rows)),
    }


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    means = np.empty(samples, dtype=np.float64)
    n = len(values)
    for index in range(samples):
        sample_indices = rng.integers(0, n, size=n)
        means[index] = float(np.mean(values[sample_indices]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float, float]:
    diffs = np.empty(samples, dtype=np.float64)
    n = len(values_a)
    for index in range(samples):
        sample_indices = rng.integers(0, n, size=n)
        diffs[index] = float(np.mean(values_b[sample_indices] - values_a[sample_indices]))
    return (
        float(np.mean(values_b - values_a)),
        float(np.percentile(diffs, 2.5)),
        float(np.percentile(diffs, 97.5)),
    )


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_overlays(
    output_dir: Path,
    entries_by_case_id: dict[str, dict],
    case_rows_by_method: dict[str, list[dict]],
    baseline_model: torch.nn.Module,
    enhanced_method: MethodSpec,
    enhanced_threshold: float,
    image_size: int,
    device: torch.device,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    enhanced_rows = sorted(case_rows_by_method[enhanced_method.name], key=lambda row: row["union_case_dice"], reverse=True)
    representative_case_ids = []
    if enhanced_rows:
        representative_case_ids.extend(
            [
                enhanced_rows[0]["case_id"],
                enhanced_rows[len(enhanced_rows) // 2]["case_id"],
                enhanced_rows[-1]["case_id"],
            ]
        )

    for case_id in dict.fromkeys(representative_case_ids):
        entry = entries_by_case_id[case_id]
        pred_plain, target_union = predict_baseline_case(
            baseline_model,
            entry,
            image_size=image_size,
            device=device,
            threshold=0.5,
            use_tta=False,
            use_lcc=False,
        )
        pred_enhanced, _ = predict_baseline_case(
            baseline_model,
            entry,
            image_size=image_size,
            device=device,
            threshold=enhanced_threshold,
            use_tta=enhanced_method.use_tta,
            use_lcc=enhanced_method.use_lcc,
        )
        images, _ = prepare_case_tensor(entry["image_path"], entry["mask_path"], image_size)
        target_sums = target_union.reshape(target_union.shape[0], -1).sum(dim=1)
        pred_sums = pred_enhanced.reshape(pred_enhanced.shape[0], -1).sum(dim=1)
        slice_idx = int(torch.argmax(target_sums).item()) if float(target_sums.max().item()) > 0 else int(torch.argmax(pred_sums).item())

        background = images[slice_idx, 1].cpu().numpy() if images.shape[1] > 1 else images[slice_idx, 0].cpu().numpy()
        truth = target_union[slice_idx].cpu().numpy()
        plain = pred_plain[slice_idx].cpu().numpy()
        enhanced = pred_enhanced[slice_idx].cpu().numpy()

        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        axes[0].imshow(background, cmap="gray")
        axes[0].set_title(f"{case_id}\nInput")
        axes[1].imshow(background, cmap="gray")
        axes[1].imshow(truth, alpha=0.45, cmap="Greens")
        axes[1].set_title("Ground Truth")
        axes[2].imshow(background, cmap="gray")
        axes[2].imshow(plain, alpha=0.45, cmap="Reds")
        axes[2].set_title("Default")
        axes[3].imshow(background, cmap="gray")
        axes[3].imshow(enhanced, alpha=0.45, cmap="Blues")
        axes[3].set_title("Enhanced")
        for axis in axes:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"{case_id}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    metadata = read_metadata(Path(args.metadata_file))
    entries = build_case_entries(Path(args.data_dir), metadata)
    test_entries = [entry for entry in entries if entry["split"] == "test"]
    entries_by_case_id = {entry["case_id"]: entry for entry in entries}

    baseline_model = load_baseline_model(args.baseline_checkpoint, device=device)
    union_model = load_model_from_checkpoint(args.union_checkpoint, device=device, in_channels=args.input_channels) if Path(args.union_checkpoint).exists() else None
    roi_model = load_model_from_checkpoint(args.roi_checkpoint, device=device, in_channels=args.input_channels) if Path(args.roi_checkpoint).exists() else None

    threshold_values = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
    threshold_sweep_rows = []

    methods = [
        MethodSpec(name="channel_fixed_0p50", family="sequence_aware", checkpoint=args.baseline_checkpoint, threshold=0.5),
        MethodSpec(name="channel_tta_0p50", family="sequence_aware", checkpoint=args.baseline_checkpoint, threshold=0.5, use_tta=True),
        MethodSpec(name="channel_tta_lcc_val_tuned", family="sequence_aware", checkpoint=args.baseline_checkpoint, use_tta=True, use_lcc=True, needs_threshold_search=True),
    ]

    if union_model is not None:
        methods.append(MethodSpec(name="union_model", family="union_mask"))
    if union_model is not None and roi_model is not None:
        methods.append(MethodSpec(name="union_roi_cascade", family="roi_cascade"))

    tuned_thresholds: dict[str, float] = {}
    for method in methods:
        if not method.needs_threshold_search:
            continue
        best_threshold, sweep_rows = tune_baseline_threshold(
            baseline_model,
            entries,
            image_size=args.image_size,
            device=device,
            use_tta=method.use_tta,
            use_lcc=method.use_lcc,
            threshold_values=threshold_values,
        )
        tuned_thresholds[method.name] = best_threshold
        for row in sweep_rows:
            row["method"] = method.name
        threshold_sweep_rows.extend(sweep_rows)

    case_rows_by_method: dict[str, list[dict]] = {}
    comparison_rows = []

    for method in methods:
        if method.family == "sequence_aware":
            threshold = tuned_thresholds.get(method.name, method.threshold)

            def predictor(entry: dict, *, threshold: float = threshold, use_tta: bool = method.use_tta, use_lcc: bool = method.use_lcc):
                return predict_baseline_case(
                    baseline_model,
                    entry,
                    image_size=args.image_size,
                    device=device,
                    threshold=threshold,
                    use_tta=use_tta,
                    use_lcc=use_lcc,
                )

            case_rows = evaluate_case_rows(method.name, method.family, test_entries, predictor)
            summary = summarize_method(case_rows)
            comparison_rows.append(
                {
                    "method": method.name,
                    "family": method.family,
                    "threshold": threshold,
                    "use_tta": method.use_tta,
                    "use_lcc": method.use_lcc,
                    **summary,
                }
            )
            case_rows_by_method[method.name] = case_rows

        elif method.name == "union_model" and union_model is not None:
            def predictor(entry: dict):
                case = case_entry_from_baseline(entry)
                pred = predict_case_mask_single(
                    union_model,
                    case,
                    image_size=args.image_size,
                    input_channels=args.input_channels,
                    inference_batch_size=args.inference_batch_size,
                    device=device,
                    bbox=None,
                )
                pred = F.interpolate(
                    pred.unsqueeze(1),
                    size=(args.image_size, args.image_size),
                    mode="nearest",
                ).squeeze(1)
                _, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], args.image_size)
                return pred, masks.max(dim=1).values

            case_rows = evaluate_case_rows(method.name, method.family, test_entries, predictor)
            summary = summarize_method(case_rows)
            comparison_rows.append(
                {
                    "method": method.name,
                    "family": method.family,
                    "threshold": 0.5,
                    "use_tta": False,
                    "use_lcc": False,
                    **summary,
                }
            )
            case_rows_by_method[method.name] = case_rows

        elif method.name == "union_roi_cascade" and union_model is not None and roi_model is not None:
            def predictor(entry: dict):
                case = case_entry_from_baseline(entry)
                pred = predict_case_mask_cascade(
                    union_model,
                    roi_model,
                    case,
                    image_size=args.image_size,
                    input_channels=args.input_channels,
                    inference_batch_size=args.inference_batch_size,
                    device=device,
                    roi_padding=args.roi_padding,
                )
                pred = F.interpolate(
                    pred.unsqueeze(1),
                    size=(args.image_size, args.image_size),
                    mode="nearest",
                ).squeeze(1)
                _, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], args.image_size)
                return pred, masks.max(dim=1).values

            case_rows = evaluate_case_rows(method.name, method.family, test_entries, predictor)
            summary = summarize_method(case_rows)
            comparison_rows.append(
                {
                    "method": method.name,
                    "family": method.family,
                    "threshold": 0.5,
                    "use_tta": False,
                    "use_lcc": False,
                    **summary,
                }
            )
            case_rows_by_method[method.name] = case_rows

    save_csv(output_dir / "threshold_sweep.csv", threshold_sweep_rows)
    save_csv(output_dir / "method_comparison.csv", comparison_rows)

    combined_case_rows = []
    for rows in case_rows_by_method.values():
        combined_case_rows.extend(rows)
    save_csv(output_dir / "test_case_metrics_all_methods.csv", combined_case_rows)

    if "channel_tta_lcc_val_tuned" in case_rows_by_method:
        save_csv(output_dir / "final_method_test_case_metrics.csv", case_rows_by_method["channel_tta_lcc_val_tuned"])

    rng = np.random.default_rng(args.seed)
    bootstrap_summary = {}
    baseline_dice = None
    enhanced_dice = None
    if "channel_fixed_0p50" in case_rows_by_method:
        baseline_dice = np.array([row["union_case_dice"] for row in case_rows_by_method["channel_fixed_0p50"]], dtype=np.float64)
        low, high = bootstrap_mean_ci(baseline_dice, rng, args.bootstrap_samples)
        bootstrap_summary["channel_fixed_0p50_mean_dice_ci95"] = [low, high]
    if "channel_tta_lcc_val_tuned" in case_rows_by_method:
        enhanced_dice = np.array([row["union_case_dice"] for row in case_rows_by_method["channel_tta_lcc_val_tuned"]], dtype=np.float64)
        low, high = bootstrap_mean_ci(enhanced_dice, rng, args.bootstrap_samples)
        bootstrap_summary["channel_tta_lcc_val_tuned_mean_dice_ci95"] = [low, high]
    if baseline_dice is not None and enhanced_dice is not None:
        mean_diff, low_diff, high_diff = paired_bootstrap_diff_ci(baseline_dice, enhanced_dice, rng, args.bootstrap_samples)
        bootstrap_summary["enhanced_minus_baseline_mean_dice_diff"] = mean_diff
        bootstrap_summary["enhanced_minus_baseline_mean_dice_diff_ci95"] = [low_diff, high_diff]
        bootstrap_summary["enhanced_vs_baseline_wilcoxon_p"] = float(wilcoxon(enhanced_dice, baseline_dice, alternative="greater").pvalue)

    with (output_dir / "bootstrap_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(bootstrap_summary, handle, indent=2)

    final_method_name = "channel_tta_lcc_val_tuned" if "channel_tta_lcc_val_tuned" in case_rows_by_method else comparison_rows[0]["method"]
    final_method_row = next(row for row in comparison_rows if row["method"] == final_method_name)

    study_summary = {
        "title": "BreastDM public DCE-MRI tumour segmentation study",
        "device": str(device),
        "image_size": args.image_size,
        "baseline_checkpoint": args.baseline_checkpoint,
        "union_checkpoint": args.union_checkpoint if union_model is not None else None,
        "roi_checkpoint": args.roi_checkpoint if roi_model is not None else None,
        "threshold_search_grid": threshold_values,
        "tuned_thresholds": tuned_thresholds,
        "final_method": final_method_name,
        "final_method_summary": final_method_row,
        "method_comparison": comparison_rows,
        "bootstrap_summary": bootstrap_summary,
    }
    with (output_dir / "study_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(study_summary, handle, indent=2)

    if "channel_tta_lcc_val_tuned" in tuned_thresholds:
        save_comparison_overlays(
            figures_dir,
            entries_by_case_id=entries_by_case_id,
            case_rows_by_method=case_rows_by_method,
            baseline_model=baseline_model,
            enhanced_method=MethodSpec(
                name="channel_tta_lcc_val_tuned",
                family="sequence_aware",
                use_tta=True,
                use_lcc=True,
            ),
            enhanced_threshold=tuned_thresholds["channel_tta_lcc_val_tuned"],
            image_size=args.image_size,
            device=device,
        )

    print(json.dumps(study_summary, indent=2))


if __name__ == "__main__":
    main()
