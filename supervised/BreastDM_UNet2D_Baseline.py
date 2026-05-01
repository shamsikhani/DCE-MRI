from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EPS = 1e-6


@dataclass(frozen=True)
class SliceRecord:
    case_id: str
    split: str
    image_path: str
    mask_path: str
    slice_idx: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BreastDM 2D U-Net baseline experiment.")
    parser.add_argument("--data-dir", default="data/BreastDM", help="Prepared BreastDM tensor directory.")
    parser.add_argument("--metadata-file", default="data/BreastDM/breastdm_meta_data.json", help="BreastDM metadata JSON.")
    parser.add_argument("--output-dir", default="outputs/breastdm_unet2d_baseline", help="Experiment output directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--image-size", type=int, default=256, help="Square image size used for training and evaluation.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="", help="Optional torch device override, e.g. cuda:0 or cpu.")
    parser.add_argument("--save-overlays", type=int, default=3, help="Number of representative overlay figures to save.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def read_metadata(metadata_file: Path) -> list[dict]:
    with metadata_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["cases"]


def build_case_entries(data_dir: Path, metadata: list[dict]) -> list[dict]:
    entries = []
    for item in metadata:
        file_stub = item["file_stub"]
        entries.append(
            {
                "case_id": item["case_id"],
                "split": item["split"],
                "image_path": str(data_dir / "images" / f"{file_stub}.npy"),
                "mask_path": str(data_dir / "masks" / f"{file_stub}.npy"),
                "num_slices": item["num_slices"],
            }
        )
    return entries


def build_slice_records(entries: list[dict], split: str) -> list[SliceRecord]:
    records: list[SliceRecord] = []
    for entry in entries:
        if entry["split"] != split:
            continue
        for slice_idx in range(entry["num_slices"]):
            records.append(
                SliceRecord(
                    case_id=entry["case_id"],
                    split=entry["split"],
                    image_path=entry["image_path"],
                    mask_path=entry["mask_path"],
                    slice_idx=slice_idx,
                )
            )
    return records


@lru_cache(maxsize=64)
def load_npy(path: str) -> np.ndarray:
    return np.load(path)


def normalize_channels(image: torch.Tensor) -> torch.Tensor:
    normalized = image.clone()
    for channel in range(normalized.shape[0]):
        channel_tensor = normalized[channel]
        mean = channel_tensor.mean()
        std = channel_tensor.std()
        if torch.isfinite(std) and std > 0:
            normalized[channel] = (channel_tensor - mean) / std
        else:
            normalized[channel] = channel_tensor - mean
    return normalized


class BreastDMSliceDataset(Dataset):
    def __init__(self, records: list[SliceRecord], image_size: int, train: bool) -> None:
        self.records = records
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image_volume = load_npy(record.image_path)
        mask_volume = load_npy(record.mask_path)

        image = torch.from_numpy(image_volume[record.slice_idx].astype(np.float32) / 255.0)
        mask = torch.from_numpy(mask_volume[record.slice_idx].astype(np.float32))

        image = F.interpolate(image.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False).squeeze(0)
        mask = F.interpolate(mask.unsqueeze(0), size=(self.image_size, self.image_size), mode="nearest").squeeze(0)
        image = normalize_channels(image)

        if self.train:
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=(1,))
                mask = torch.flip(mask, dims=(1,))
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=(2,))
                mask = torch.flip(mask, dims=(2,))
            scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.2
            shift = (torch.rand(1).item() - 0.5) * 0.2
            image = image * scale + shift

        return image, mask


def dice_iou_sensitivity(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.float()
    target = target.float()
    dims = tuple(range(2, pred.ndim))
    intersection = (pred * target).sum(dim=dims)
    pred_sum = pred.sum(dim=dims)
    target_sum = target.sum(dim=dims)
    union = pred_sum + target_sum - intersection

    dice = (2.0 * intersection + EPS) / (pred_sum + target_sum + EPS)
    iou = (intersection + EPS) / (union + EPS)
    sensitivity = (intersection + EPS) / (target_sum + EPS)

    return {
        "dice": float(dice.mean().item()),
        "iou": float(iou.mean().item()),
        "sensitivity": float(sensitivity.mean().item()),
    }


def init_model(device: torch.device) -> nn.Module:
    model = UNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=3,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    return model.to(device)


def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    batch_channel_dice = []
    batch_channel_iou = []
    batch_channel_sensitivity = []
    batch_union_dice = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            channel_metrics = dice_iou_sensitivity(preds, masks)
            union_metrics = dice_iou_sensitivity(preds.max(dim=1, keepdim=True).values, masks.max(dim=1, keepdim=True).values)

            batch_channel_dice.append(channel_metrics["dice"])
            batch_channel_iou.append(channel_metrics["iou"])
            batch_channel_sensitivity.append(channel_metrics["sensitivity"])
            batch_union_dice.append(union_metrics["dice"])

    return {
        "channel_dice": float(np.mean(batch_channel_dice)),
        "channel_iou": float(np.mean(batch_channel_iou)),
        "channel_sensitivity": float(np.mean(batch_channel_sensitivity)),
        "union_dice": float(np.mean(batch_union_dice)),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    autocast_enabled = device.type == "cuda"

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
                loss = loss_function(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = loss_function(model(images), masks)
            loss.backward()
            optimizer.step()

        losses.append(float(loss.item()))

    return float(np.mean(losses))


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rankdata(x), rankdata(y))


def prepare_case_tensor(image_path: str, mask_path: str, image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    image_volume = load_npy(image_path)
    mask_volume = load_npy(mask_path)
    num_slices = image_volume.shape[0]

    images = torch.from_numpy(image_volume.astype(np.float32) / 255.0)
    masks = torch.from_numpy(mask_volume.astype(np.float32))

    images = F.interpolate(images, size=(image_size, image_size), mode="bilinear", align_corners=False)
    masks = F.interpolate(masks, size=(image_size, image_size), mode="nearest")

    normalized = torch.empty_like(images)
    for idx in range(num_slices):
        normalized[idx] = normalize_channels(images[idx])
    return normalized, masks


def save_overlay(output_path: Path, case_id: str, image_volume: torch.Tensor, target_union: torch.Tensor, pred_union: torch.Tensor) -> None:
    target_sums = target_union.reshape(target_union.shape[0], -1).sum(dim=1)
    pred_sums = pred_union.reshape(pred_union.shape[0], -1).sum(dim=1)
    if target_sums.max().item() > 0:
        slice_idx = int(torch.argmax(target_sums).item())
    else:
        slice_idx = int(torch.argmax(pred_sums).item())

    background = image_volume[slice_idx, 1].cpu().numpy()
    truth = target_union[slice_idx].cpu().numpy()
    pred = pred_union[slice_idx].cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(background, cmap="gray")
    axes[0].set_title(f"{case_id}\nPost-contrast")
    axes[1].imshow(background, cmap="gray")
    axes[1].imshow(truth, alpha=0.45, cmap="Greens")
    axes[1].set_title("Ground Truth")
    axes[2].imshow(background, cmap="gray")
    axes[2].imshow(pred, alpha=0.45, cmap="Reds")
    axes[2].set_title("Prediction")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_cases(
    model: nn.Module,
    entries: list[dict],
    split: str,
    image_size: int,
    device: torch.device,
    overlay_dir: Path,
    num_overlays: int,
) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    case_results = []

    split_entries = [entry for entry in entries if entry["split"] == split]
    with torch.no_grad():
        for entry in tqdm(split_entries, desc=f"Evaluating {split} cases"):
            images, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], image_size)
            logits = model(images.to(device))
            preds = (torch.sigmoid(logits).cpu() > 0.5).float()

            channel_metrics = dice_iou_sensitivity(preds.unsqueeze(0), masks.unsqueeze(0))
            pred_union = preds.max(dim=1).values
            target_union = masks.max(dim=1).values
            union_metrics = dice_iou_sensitivity(pred_union.unsqueeze(0).unsqueeze(0), target_union.unsqueeze(0).unsqueeze(0))

            reference_volume = float(target_union.sum().item())
            predicted_volume = float(pred_union.sum().item())
            abs_pct_error = abs(predicted_volume - reference_volume) / max(reference_volume, 1.0)

            case_results.append(
                {
                    "case_id": entry["case_id"],
                    "split": split,
                    "channel_dice": channel_metrics["dice"],
                    "channel_iou": channel_metrics["iou"],
                    "channel_sensitivity": channel_metrics["sensitivity"],
                    "union_case_dice": union_metrics["dice"],
                    "union_case_iou": union_metrics["iou"],
                    "reference_union_voxels": reference_volume,
                    "predicted_union_voxels": predicted_volume,
                    "absolute_percentage_error": abs_pct_error,
                }
            )

    sorted_cases = sorted(case_results, key=lambda item: item["union_case_dice"], reverse=True)
    representative = []
    if sorted_cases:
        representative.append(sorted_cases[0]["case_id"])
        representative.append(sorted_cases[len(sorted_cases) // 2]["case_id"])
        representative.append(sorted_cases[-1]["case_id"])

    representative = representative[: max(num_overlays, 0)]
    representative = list(dict.fromkeys(representative))

    for case_id in representative:
        entry = next(item for item in split_entries if item["case_id"] == case_id)
        images, masks = prepare_case_tensor(entry["image_path"], entry["mask_path"], image_size)
        with torch.no_grad():
            preds = (torch.sigmoid(model(images.to(device))).cpu() > 0.5).float()
        save_overlay(
            overlay_dir / f"{split}_{case_id}.png",
            case_id,
            images,
            masks.max(dim=1).values,
            preds.max(dim=1).values,
        )

    reference_volumes = np.array([item["reference_union_voxels"] for item in case_results], dtype=np.float64)
    predicted_volumes = np.array([item["predicted_union_voxels"] for item in case_results], dtype=np.float64)
    case_dices = np.array([item["union_case_dice"] for item in case_results], dtype=np.float64)
    channel_dices = np.array([item["channel_dice"] for item in case_results], dtype=np.float64)
    case_ious = np.array([item["union_case_iou"] for item in case_results], dtype=np.float64)
    volume_errors = np.abs(predicted_volumes - reference_volumes)
    volume_pct_errors = np.array([item["absolute_percentage_error"] for item in case_results], dtype=np.float64)

    summary = {
        f"{split}_channel_dice_mean": float(np.mean(channel_dices)),
        f"{split}_union_case_dice_mean": float(np.mean(case_dices)),
        f"{split}_union_case_iou_mean": float(np.mean(case_ious)),
        f"{split}_volume_mae_voxels": float(np.mean(volume_errors)),
        f"{split}_volume_mape_percent": float(np.mean(volume_pct_errors) * 100.0),
        f"{split}_volume_pearson": pearson_corr(reference_volumes, predicted_volumes),
        f"{split}_volume_spearman": spearman_corr(reference_volumes, predicted_volumes),
    }
    return summary, case_results


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    metadata_file = Path(args.metadata_file)
    output_dir = Path(args.output_dir)
    overlay_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"Using device: {device}")

    metadata = read_metadata(metadata_file)
    entries = build_case_entries(data_dir, metadata)

    train_records = build_slice_records(entries, "train")
    val_records = build_slice_records(entries, "val")
    test_records = build_slice_records(entries, "test")
    print(f"Train slices: {len(train_records)} | Val slices: {len(val_records)} | Test slices: {len(test_records)}")

    train_dataset = BreastDMSliceDataset(train_records, args.image_size, train=True)
    val_dataset = BreastDMSliceDataset(val_records, args.image_size, train=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = init_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_function = DiceCELoss(sigmoid=True, squared_pred=True)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    log_rows = []
    best_state = None
    best_epoch = -1
    best_union_dice = -math.inf

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, loss_function, device)
        val_metrics = validate(model, val_loader, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_channel_dice": val_metrics["channel_dice"],
            "val_channel_iou": val_metrics["channel_iou"],
            "val_channel_sensitivity": val_metrics["channel_sensitivity"],
            "val_union_dice": val_metrics["union_dice"],
        }
        log_rows.append(row)
        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.4f} | "
            f"val_union_dice={val_metrics['union_dice']:.4f} | "
            f"val_channel_dice={val_metrics['channel_dice']:.4f}"
        )

        if val_metrics["union_dice"] > best_union_dice:
            best_union_dice = val_metrics["union_dice"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save(best_state, output_dir / "best_model.pth")

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)

    val_summary, val_case_rows = evaluate_cases(model, entries, "val", args.image_size, device, overlay_dir, 0)
    test_summary, test_case_rows = evaluate_cases(model, entries, "test", args.image_size, device, overlay_dir, args.save_overlays)

    summary = {
        "experiment": "BreastDM_UNet2D_Baseline",
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "best_epoch": best_epoch,
        "best_val_union_dice": best_union_dice,
        "train_slice_count": len(train_records),
        "val_slice_count": len(val_records),
        "test_slice_count": len(test_records),
    }
    summary.update(val_summary)
    summary.update(test_summary)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_csv(output_dir / "training_log.csv", log_rows)
    write_csv(output_dir / "val_case_metrics.csv", val_case_rows)
    write_csv(output_dir / "test_case_metrics.csv", test_case_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
