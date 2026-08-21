from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from BreastDM_Research_Study import largest_connected_component, load_baseline_model, set_seed
from BreastDM_UNet2D_Baseline import build_case_entries, choose_device, prepare_case_tensor, read_metadata


EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap stability analysis for the validation-selected threshold.")
    parser.add_argument("--data-dir", default="data/BreastDM")
    parser.add_argument("--metadata-file", default="data/BreastDM/breastdm_meta_data.json")
    parser.add_argument("--checkpoint", default="outputs/breastdm_unet2d_final/best_model.pth")
    parser.add_argument("--output-dir", default="outputs/breastdm_research_study_matched15")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold-min", type=float, default=0.35)
    parser.add_argument("--threshold-max", type=float, default=0.60)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def threshold_grid(start: float, stop: float, step: float) -> np.ndarray:
    count = int(round((stop - start) / step)) + 1
    return np.round(start + np.arange(count) * step, 4)


def dice_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    intersection = float((prediction * target).sum().item())
    denominator = float(prediction.sum().item() + target.sum().item())
    return (2.0 * intersection + EPS) / (denominator + EPS)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_metadata(Path(args.metadata_file))
    entries = build_case_entries(Path(args.data_dir), metadata)
    validation_entries = [entry for entry in entries if entry["split"] == "val"]
    model = load_baseline_model(args.checkpoint, device=device)
    thresholds = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    case_ids: list[str] = []
    case_dice = np.empty((len(validation_entries), len(thresholds)), dtype=np.float64)

    for case_index, entry in enumerate(validation_entries):
        images, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], args.image_size)
        with torch.no_grad():
            logits = model(images.to(device))
            for dims in ((3,), (2,), (2, 3)):
                logits += torch.flip(model(torch.flip(images, dims=dims).to(device)), dims=dims)
            probabilities = torch.sigmoid(logits / 4.0).cpu()
        target_union = masks.max(dim=1).values
        case_ids.append(entry["case_id"])
        for threshold_index, threshold in enumerate(thresholds):
            prediction = (probabilities > float(threshold)).float().max(dim=1).values
            prediction = largest_connected_component(prediction)
            case_dice[case_index, threshold_index] = dice_score(prediction, target_union)

    validation_means = case_dice.mean(axis=0)
    selected_index = int(np.argmax(validation_means))
    selected_threshold = float(thresholds[selected_index])

    rng = np.random.default_rng(args.seed)
    sample_indices = rng.integers(0, len(case_ids), size=(args.bootstrap_samples, len(case_ids)))
    bootstrap_means = case_dice[sample_indices].mean(axis=1)
    bootstrap_selected_indices = np.argmax(bootstrap_means, axis=1)
    bootstrap_selected_thresholds = thresholds[bootstrap_selected_indices]
    unique_thresholds, selection_counts = np.unique(bootstrap_selected_thresholds, return_counts=True)
    selection_count_map = {
        f"{float(threshold):.2f}": int(count)
        for threshold, count in zip(unique_thresholds, selection_counts, strict=True)
    }

    summary = {
        "validation_case_count": len(case_ids),
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "selected_threshold_full_validation_set": selected_threshold,
        "selected_threshold_full_validation_mean_dice": float(validation_means[selected_index]),
        "validation_mean_dice_min_across_grid": float(validation_means.min()),
        "validation_mean_dice_max_across_grid": float(validation_means.max()),
        "validation_mean_dice_range_across_grid": float(validation_means.max() - validation_means.min()),
        "bootstrap_selected_threshold_median": float(np.median(bootstrap_selected_thresholds)),
        "bootstrap_selected_threshold_percentile_95": [
            float(np.percentile(bootstrap_selected_thresholds, 2.5)),
            float(np.percentile(bootstrap_selected_thresholds, 97.5)),
        ],
        "bootstrap_probability_selecting_0p49": float(np.mean(bootstrap_selected_thresholds == 0.49)),
        "bootstrap_probability_selecting_0p45_to_0p52": float(
            np.mean((bootstrap_selected_thresholds >= 0.45) & (bootstrap_selected_thresholds <= 0.52))
        ),
        "bootstrap_selection_counts": selection_count_map,
    }
    with (output_dir / "threshold_bootstrap_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with (output_dir / "threshold_validation_case_dice.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", *[f"threshold_{threshold:.2f}" for threshold in thresholds]])
        for case_id, row in zip(case_ids, case_dice, strict=True):
            writer.writerow([case_id, *row.tolist()])

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

