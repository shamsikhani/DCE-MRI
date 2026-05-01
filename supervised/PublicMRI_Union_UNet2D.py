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
DEFAULT_METADATA_FILENAMES = {
    "breastdm": "breastdm_meta_data.json",
    "ispy1": "ispy1_meta_data.json",
    "duke": "duke_meta_data.json",
}


@dataclass(frozen=True)
class CaseEntry:
    dataset: str
    case_id: str
    split: str
    label_kind: str
    image_path: str
    mask_path: str | None
    box_path: str | None
    num_slices: int
    num_channels: int
    height: int
    width: int
    voxel_volume_mm3: float | None


@dataclass(frozen=True)
class SliceRecord:
    case_index: int
    slice_idx: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified public breast-MRI 2D union-mask training and evaluation.")
    parser.add_argument("--datasets", default="BreastDM", help="Comma-separated dense-label datasets to use, e.g. BreastDM,ISPY1.")
    parser.add_argument("--weak-eval-datasets", default="DUKE", help="Comma-separated weak-label datasets for optional external evaluation.")
    parser.add_argument("--data-root", default="data", help="Prepared data root.")
    parser.add_argument("--output-dir", default="outputs/public_mri_union_unet2d", help="Experiment output directory.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--inference-batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--image-size", type=int, default=256, help="Square training size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="", help="Optional torch device override.")
    parser.add_argument("--input-channels", type=int, default=3, help="Model input channel count.")
    parser.add_argument("--split-mode", choices=("existing", "resplit"), default="existing", help="Use existing splits or create a new combined train/val split from non-test cases.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation fraction when --split-mode=resplit.")
    parser.add_argument("--roi-train", action="store_true", help="Train a second-stage model on GT-derived ROI crops.")
    parser.add_argument("--roi-padding", type=int, default=24, help="Pixel padding around ROI boxes.")
    parser.add_argument("--checkpoint", default="", help="Optional checkpoint for fine-tuning or evaluation-only.")
    parser.add_argument("--evaluate-only", action="store_true", help="Skip training and only run evaluation.")
    parser.add_argument("--cascade-stage1-checkpoint", default="", help="Optional whole-image checkpoint for cascade evaluation with an ROI-trained stage-2 model.")
    parser.add_argument("--save-overlays", type=int, default=3, help="Representative overlay figures to save for dense test evaluation.")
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


def normalize_name(name: str) -> str:
    return name.strip().lower()


def parse_name_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def metadata_filename_for_dataset(dataset_name: str) -> str:
    normalized = normalize_name(dataset_name)
    if normalized not in DEFAULT_METADATA_FILENAMES:
        raise KeyError(f"No metadata filename mapping is defined for dataset '{dataset_name}'.")
    return DEFAULT_METADATA_FILENAMES[normalized]


def resolve_relative_path(dataset_root: Path, raw_path: str | None, default_subdir: str, file_stub: str) -> str | None:
    if raw_path:
        return str((dataset_root / raw_path).resolve())
    return str((dataset_root / default_subdir / f"{file_stub}.npy").resolve())


def canonical_split(raw_split: str) -> str:
    split = str(raw_split).strip().lower()
    if split in {"train", "training"}:
        return "train"
    if split in {"val", "valid", "validation"}:
        return "val"
    if split in {"test", "testing", "external_test"}:
        return "test"
    return "unknown"


def read_metadata(dataset_name: str, data_root: Path) -> list[CaseEntry]:
    dataset_root = data_root / dataset_name
    metadata_path = dataset_root / metadata_filename_for_dataset(dataset_name)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found for {dataset_name}: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    cases: list[CaseEntry] = []
    for item in payload.get("cases", []):
        file_stub = item["file_stub"]
        cases.append(
            CaseEntry(
                dataset=dataset_name,
                case_id=item["case_id"],
                split=canonical_split(item.get("split", "unknown")),
                label_kind=item.get("label_kind", "dense_mask"),
                image_path=resolve_relative_path(dataset_root, item.get("image_path"), "images", file_stub),
                mask_path=resolve_relative_path(dataset_root, item.get("mask_path"), "masks", file_stub) if item.get("mask_path") is not None or (dataset_root / "masks" / f"{file_stub}.npy").exists() else None,
                box_path=str((dataset_root / item["box_path"]).resolve()) if item.get("box_path") else None,
                num_slices=int(item["num_slices"]),
                num_channels=int(item["num_channels"]),
                height=int(item["height"]),
                width=int(item["width"]),
                voxel_volume_mm3=float(item["voxel_volume_mm3"]) if item.get("voxel_volume_mm3") is not None else None,
            )
        )
    return cases


def split_dense_cases(cases: list[CaseEntry], mode: str, val_fraction: float, seed: int) -> dict[str, list[CaseEntry]]:
    dense_cases = [case for case in cases if case.label_kind == "dense_mask" and case.mask_path]
    if mode == "existing":
        train_cases = [case for case in dense_cases if case.split == "train"]
        val_cases = [case for case in dense_cases if case.split == "val"]
        test_cases = [case for case in dense_cases if case.split == "test"]
    else:
        test_cases = [case for case in dense_cases if case.split == "test"]
        pool_cases = [case for case in dense_cases if case.split != "test"]
        if len(pool_cases) < 2:
            raise RuntimeError("Need at least two dense cases outside the test split to create a new train/val split.")
        shuffled = list(pool_cases)
        random.Random(seed).shuffle(shuffled)
        val_count = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_fraction))))
        val_cases = shuffled[:val_count]
        train_cases = shuffled[val_count:]

    if not train_cases:
        raise RuntimeError("No training cases were found for the selected dense datasets.")
    if not val_cases:
        raise RuntimeError("No validation cases were found for the selected dense datasets.")
    return {"train": train_cases, "val": val_cases, "test": test_cases}


def build_slice_records(cases: list[CaseEntry]) -> list[SliceRecord]:
    records: list[SliceRecord] = []
    for case_index, case in enumerate(cases):
        for slice_idx in range(case.num_slices):
            records.append(SliceRecord(case_index=case_index, slice_idx=slice_idx))
    return records


@lru_cache(maxsize=128)
def load_npy(path: str) -> np.ndarray:
    return np.load(path)


def collapse_mask_volume(mask_volume: np.ndarray) -> np.ndarray:
    if mask_volume.ndim == 3:
        collapsed = mask_volume[:, np.newaxis, :, :]
    elif mask_volume.ndim == 4:
        collapsed = (mask_volume > 0).max(axis=1, keepdims=True).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported mask volume shape: {mask_volume.shape}")
    return collapsed.astype(np.uint8)


def adapt_input_channels(image_tensor: torch.Tensor, target_channels: int) -> torch.Tensor:
    if image_tensor.shape[0] == target_channels:
        return image_tensor
    if image_tensor.shape[0] > target_channels:
        return image_tensor[:target_channels]
    repeats = math.ceil(target_channels / image_tensor.shape[0])
    return image_tensor.repeat(repeats, 1, 1)[:target_channels]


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


def compute_union_bbox(mask_volume: np.ndarray, padding: int) -> tuple[int, int, int, int]:
    if mask_volume.ndim == 4:
        union_2d = (mask_volume > 0).max(axis=(0, 1))
        height = mask_volume.shape[2]
        width = mask_volume.shape[3]
    else:
        union_2d = (mask_volume > 0).max(axis=0)
        height = mask_volume.shape[1]
        width = mask_volume.shape[2]

    coords = np.argwhere(union_2d > 0)
    if coords.size == 0:
        return 0, height, 0, width

    row_min, col_min = coords.min(axis=0)
    row_max, col_max = coords.max(axis=0)
    row_start = max(0, int(row_min) - padding)
    row_end = min(height, int(row_max) + padding + 1)
    col_start = max(0, int(col_min) - padding)
    col_end = min(width, int(col_max) + padding + 1)
    return row_start, row_end, col_start, col_end


def crop_2d(tensor: torch.Tensor, bbox: tuple[int, int, int, int]) -> torch.Tensor:
    row_start, row_end, col_start, col_end = bbox
    return tensor[:, row_start:row_end, col_start:col_end]


class DenseSliceDataset(Dataset):
    def __init__(
        self,
        cases: list[CaseEntry],
        records: list[SliceRecord],
        image_size: int,
        input_channels: int,
        train: bool,
        roi_train: bool,
        roi_padding: int,
    ) -> None:
        self.cases = cases
        self.records = records
        self.image_size = image_size
        self.input_channels = input_channels
        self.train = train
        self.roi_train = roi_train
        self.roi_padding = roi_padding
        self.case_bboxes = self._precompute_bboxes() if roi_train else {}

    def _precompute_bboxes(self) -> dict[int, tuple[int, int, int, int]]:
        boxes: dict[int, tuple[int, int, int, int]] = {}
        for index, case in enumerate(self.cases):
            if not case.mask_path:
                continue
            boxes[index] = compute_union_bbox(collapse_mask_volume(load_npy(case.mask_path)), self.roi_padding)
        return boxes

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        case = self.cases[record.case_index]

        image_volume = load_npy(case.image_path)
        mask_volume = collapse_mask_volume(load_npy(case.mask_path))

        image = torch.from_numpy(image_volume[record.slice_idx].astype(np.float32))
        image = adapt_input_channels(image, self.input_channels)
        if image.max().item() > 1.5:
            image = image / 255.0
        mask = torch.from_numpy(mask_volume[record.slice_idx].astype(np.float32))

        if self.roi_train:
            image = crop_2d(image, self.case_bboxes[record.case_index])
            mask = crop_2d(mask, self.case_bboxes[record.case_index])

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


def init_model(device: torch.device, in_channels: int, out_channels: int) -> nn.Module:
    model = UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    return model.to(device)


def load_matching_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    current_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in current_state and tuple(current_state[key].shape) == tuple(value.shape)
    }
    current_state.update(compatible)
    model.load_state_dict(current_state)


def predict_union_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    if preds.shape[1] == 1:
        return preds
    return preds.max(dim=1, keepdim=True).values


def union_dice(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.float()
    target = target.float()
    intersection = float((pred * target).sum().item())
    pred_sum = float(pred.sum().item())
    target_sum = float(target.sum().item())
    return (2.0 * intersection + EPS) / (pred_sum + target_sum + EPS)


def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    batch_dices = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            preds = predict_union_from_logits(model(images))
            batch_dices.append(union_dice(preds, masks))
    return {"union_dice": float(np.mean(batch_dices)) if batch_dices else float("nan")}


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

    return float(np.mean(losses)) if losses else float("nan")


def run_model_in_batches(model: nn.Module, images: torch.Tensor, device: torch.device, batch_size: int) -> torch.Tensor:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size].to(device)
            outputs.append(model(batch).cpu())
    return torch.cat(outputs, dim=0)


def prepare_case_images(
    case: CaseEntry,
    image_size: int,
    input_channels: int,
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, tuple[int, int]]:
    image_volume = load_npy(case.image_path).astype(np.float32)
    original_height, original_width = image_volume.shape[2], image_volume.shape[3]

    slices = []
    for slice_index in range(image_volume.shape[0]):
        image = torch.from_numpy(image_volume[slice_index])
        image = adapt_input_channels(image, input_channels)
        if image.max().item() > 1.5:
            image = image / 255.0
        if bbox is not None:
            image = crop_2d(image, bbox)
        image = F.interpolate(image.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
        image = normalize_channels(image)
        slices.append(image)

    return torch.stack(slices, dim=0), (original_height, original_width)


def restore_prediction_to_full_size(
    pred_small: torch.Tensor,
    full_shape: tuple[int, int, int],
    bbox: tuple[int, int, int, int] | None,
) -> torch.Tensor:
    num_slices, height, width = full_shape
    pred_small = F.interpolate(pred_small, size=(height if bbox is None else bbox[1] - bbox[0], width if bbox is None else bbox[3] - bbox[2]), mode="nearest")
    pred_small = pred_small.squeeze(1)
    if bbox is None:
        return pred_small

    output = torch.zeros((num_slices, height, width), dtype=pred_small.dtype)
    row_start, row_end, col_start, col_end = bbox
    output[:, row_start:row_end, col_start:col_end] = pred_small
    return output


def predict_case_mask_single(
    model: nn.Module,
    case: CaseEntry,
    image_size: int,
    input_channels: int,
    inference_batch_size: int,
    device: torch.device,
    bbox: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    images, original_hw = prepare_case_images(case, image_size=image_size, input_channels=input_channels, bbox=bbox)
    logits = run_model_in_batches(model, images, device=device, batch_size=inference_batch_size)
    pred_small = predict_union_from_logits(logits)
    return restore_prediction_to_full_size(pred_small, (case.num_slices, original_hw[0], original_hw[1]), bbox)


def predict_case_mask_cascade(
    stage1_model: nn.Module,
    stage2_model: nn.Module,
    case: CaseEntry,
    image_size: int,
    input_channels: int,
    inference_batch_size: int,
    device: torch.device,
    roi_padding: int,
) -> torch.Tensor:
    stage1_pred = predict_case_mask_single(
        stage1_model,
        case,
        image_size=image_size,
        input_channels=input_channels,
        inference_batch_size=inference_batch_size,
        device=device,
        bbox=None,
    )
    if float(stage1_pred.sum().item()) <= 0:
        return stage1_pred

    bbox = compute_union_bbox(stage1_pred.numpy()[:, np.newaxis, :, :], roi_padding)
    stage2_pred = predict_case_mask_single(
        stage2_model,
        case,
        image_size=image_size,
        input_channels=input_channels,
        inference_batch_size=inference_batch_size,
        device=device,
        bbox=bbox,
    )
    if float(stage2_pred.sum().item()) <= 0 and float(stage1_pred.sum().item()) > 0:
        return stage1_pred
    return stage2_pred


def load_target_union(case: CaseEntry) -> torch.Tensor:
    if not case.mask_path:
        raise FileNotFoundError(f"No mask path is available for dense case {case.case_id}.")
    return torch.from_numpy(collapse_mask_volume(load_npy(case.mask_path)).squeeze(1).astype(np.float32))


def dice_iou_sensitivity_binary(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.float()
    target = target.float()
    intersection = float((pred * target).sum().item())
    pred_sum = float(pred.sum().item())
    target_sum = float(target.sum().item())
    union = pred_sum + target_sum - intersection
    return {
        "dice": (2.0 * intersection + EPS) / (pred_sum + target_sum + EPS),
        "iou": (intersection + EPS) / (union + EPS),
        "sensitivity": (intersection + EPS) / (target_sum + EPS),
    }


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


def binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = float(np.logical_and(y_true == 1, y_pred == 1).sum())
    tn = float(np.logical_and(y_true == 0, y_pred == 0).sum())
    fp = float(np.logical_and(y_true == 0, y_pred == 1).sum())
    fn = float(np.logical_and(y_true == 1, y_pred == 0).sum())
    precision = tp / max(tp + fp, EPS)
    recall = tp / max(tp + fn, EPS)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, EPS)
    f1 = (2.0 * precision * recall) / max(precision + recall, EPS)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def save_overlay(output_path: Path, case: CaseEntry, pred_union: torch.Tensor, target_union: torch.Tensor) -> None:
    image_volume = load_npy(case.image_path).astype(np.float32)
    background_channel = 1 if image_volume.shape[1] > 1 else 0
    target_sums = target_union.reshape(target_union.shape[0], -1).sum(dim=1)
    pred_sums = pred_union.reshape(pred_union.shape[0], -1).sum(dim=1)
    slice_idx = int(torch.argmax(target_sums).item()) if float(target_sums.max().item()) > 0 else int(torch.argmax(pred_sums).item())

    background = image_volume[slice_idx, background_channel]
    if background.max() > 1.5:
        background = background / 255.0
    truth = target_union[slice_idx].cpu().numpy()
    pred = pred_union[slice_idx].cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(background, cmap="gray")
    axes[0].set_title(f"{case.case_id}\nInput")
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


def summarize_dense_rows(rows: list[dict], prefix: str) -> dict[str, float | None]:
    if not rows:
        return {}

    reference_voxels = np.array([row["reference_union_voxels"] for row in rows], dtype=np.float64)
    predicted_voxels = np.array([row["predicted_union_voxels"] for row in rows], dtype=np.float64)
    dices = np.array([row["union_case_dice"] for row in rows], dtype=np.float64)
    ious = np.array([row["union_case_iou"] for row in rows], dtype=np.float64)
    sensitivities = np.array([row["union_case_sensitivity"] for row in rows], dtype=np.float64)
    voxel_errors = np.abs(predicted_voxels - reference_voxels)
    pct_errors = np.array([row["absolute_percentage_error"] for row in rows], dtype=np.float64)

    summary: dict[str, float | None] = {
        f"{prefix}_union_case_dice_mean": float(np.mean(dices)),
        f"{prefix}_union_case_iou_mean": float(np.mean(ious)),
        f"{prefix}_union_case_sensitivity_mean": float(np.mean(sensitivities)),
        f"{prefix}_volume_mae_voxels": float(np.mean(voxel_errors)),
        f"{prefix}_volume_mape_percent": float(np.mean(pct_errors) * 100.0),
        f"{prefix}_volume_pearson": pearson_corr(reference_voxels, predicted_voxels),
        f"{prefix}_volume_spearman": spearman_corr(reference_voxels, predicted_voxels),
    }

    ml_rows = [row for row in rows if row["reference_volume_ml"] is not None and row["predicted_volume_ml"] is not None]
    if ml_rows:
        reference_ml = np.array([row["reference_volume_ml"] for row in ml_rows], dtype=np.float64)
        predicted_ml = np.array([row["predicted_volume_ml"] for row in ml_rows], dtype=np.float64)
        ml_errors = np.abs(predicted_ml - reference_ml)
        ml_pct_errors = np.array([row["absolute_percentage_error_ml"] for row in ml_rows], dtype=np.float64)
        summary.update(
            {
                f"{prefix}_volume_mae_ml": float(np.mean(ml_errors)),
                f"{prefix}_volume_mape_ml_percent": float(np.mean(ml_pct_errors) * 100.0),
                f"{prefix}_volume_ml_pearson": pearson_corr(reference_ml, predicted_ml),
                f"{prefix}_volume_ml_spearman": spearman_corr(reference_ml, predicted_ml),
            }
        )
    else:
        summary.update(
            {
                f"{prefix}_volume_mae_ml": None,
                f"{prefix}_volume_mape_ml_percent": None,
                f"{prefix}_volume_ml_pearson": None,
                f"{prefix}_volume_ml_spearman": None,
            }
        )

    for dataset_name in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset_name]
        subset_dices = np.array([row["union_case_dice"] for row in subset], dtype=np.float64)
        summary[f"{prefix}_{dataset_name}_union_case_dice_mean"] = float(np.mean(subset_dices))
        summary[f"{prefix}_{dataset_name}_case_count"] = int(len(subset))

    return summary


def evaluate_dense_cases(
    cases: list[CaseEntry],
    predictor,
    overlay_dir: Path,
    num_overlays: int,
) -> tuple[dict[str, float | None], list[dict]]:
    overlay_dir.mkdir(parents=True, exist_ok=True)
    case_rows = []
    for case in tqdm(cases, desc="Evaluating dense cases"):
        pred_union = predictor(case)
        target_union = load_target_union(case)
        metrics = dice_iou_sensitivity_binary(pred_union, target_union)

        reference_voxels = float(target_union.sum().item())
        predicted_voxels = float(pred_union.sum().item())
        absolute_percentage_error = abs(predicted_voxels - reference_voxels) / max(reference_voxels, 1.0)
        reference_volume_ml = None
        predicted_volume_ml = None
        absolute_percentage_error_ml = None
        if case.voxel_volume_mm3 is not None:
            reference_volume_ml = reference_voxels * case.voxel_volume_mm3 / 1000.0
            predicted_volume_ml = predicted_voxels * case.voxel_volume_mm3 / 1000.0
            absolute_percentage_error_ml = abs(predicted_volume_ml - reference_volume_ml) / max(reference_volume_ml, 1e-6)

        case_rows.append(
            {
                "dataset": case.dataset,
                "case_id": case.case_id,
                "split": case.split,
                "union_case_dice": metrics["dice"],
                "union_case_iou": metrics["iou"],
                "union_case_sensitivity": metrics["sensitivity"],
                "reference_union_voxels": reference_voxels,
                "predicted_union_voxels": predicted_voxels,
                "absolute_percentage_error": absolute_percentage_error,
                "reference_volume_ml": reference_volume_ml,
                "predicted_volume_ml": predicted_volume_ml,
                "absolute_percentage_error_ml": absolute_percentage_error_ml,
            }
        )

    sorted_rows = sorted(case_rows, key=lambda row: row["union_case_dice"], reverse=True)
    representatives: list[str] = []
    if sorted_rows:
        representatives.append(sorted_rows[0]["case_id"])
        representatives.append(sorted_rows[len(sorted_rows) // 2]["case_id"])
        representatives.append(sorted_rows[-1]["case_id"])

    representatives = list(dict.fromkeys(representatives[: max(num_overlays, 0)]))
    for case_id in representatives:
        case = next(item for item in cases if item.case_id == case_id)
        pred_union = predictor(case)
        target_union = load_target_union(case)
        save_overlay(overlay_dir / f"{case.dataset}_{case.case_id}.png", case, pred_union, target_union)

    return summarize_dense_rows(case_rows, "dense"), case_rows


def evaluate_weak_cases(cases: list[CaseEntry], predictor) -> tuple[dict[str, float], list[dict]]:
    rows = []
    for case in tqdm(cases, desc="Evaluating weak-label cases"):
        if not case.box_path:
            continue
        with Path(case.box_path).open("r", encoding="utf-8") as handle:
            box = json.load(handle)
        pred_union = predictor(case)
        y_true = np.zeros(case.num_slices, dtype=np.uint8)
        start_slice = max(0, int(box["Start Slice"]))
        end_slice = min(case.num_slices - 1, int(box["End Slice"]))
        y_true[start_slice : end_slice + 1] = 1
        y_pred = (pred_union.reshape(pred_union.shape[0], -1).sum(dim=1).cpu().numpy() > 0).astype(np.uint8)
        metrics = binary_classification_metrics(y_true, y_pred)

        row_start = max(0, int(box["Start Row"]))
        row_end = min(case.height - 1, int(box["End Row"]))
        col_start = max(0, int(box["Start Column"]))
        col_end = min(case.width - 1, int(box["End Column"]))
        in_box = pred_union[start_slice : end_slice + 1, row_start : row_end + 1, col_start : col_end + 1]
        box_hit = float(in_box.sum().item() > 0)

        rows.append(
            {
                "dataset": case.dataset,
                "case_id": case.case_id,
                "slice_accuracy": metrics["accuracy"],
                "slice_precision": metrics["precision"],
                "slice_recall": metrics["recall"],
                "slice_f1": metrics["f1"],
                "box_hit": box_hit,
                "predicted_positive_slices": int(y_pred.sum()),
                "reference_positive_slices": int(y_true.sum()),
            }
        )

    if not rows:
        return {}, []

    summary = {
        "weak_case_count": int(len(rows)),
        "weak_slice_accuracy_mean": float(np.mean([row["slice_accuracy"] for row in rows])),
        "weak_slice_precision_mean": float(np.mean([row["slice_precision"] for row in rows])),
        "weak_slice_recall_mean": float(np.mean([row["slice_recall"] for row in rows])),
        "weak_slice_f1_mean": float(np.mean([row["slice_f1"] for row in rows])),
        "weak_box_hit_rate_mean": float(np.mean([row["box_hit"] for row in rows])),
    }
    return summary, rows


def infer_out_channels_from_state_dict(state_dict: dict[str, torch.Tensor]) -> int:
    for key in ("model.2.0.conv.bias", "model.2.0.conv.weight"):
        if key in state_dict:
            tensor = state_dict[key]
            return int(tensor.shape[0])
    raise KeyError("Could not infer output channels from the checkpoint state dict.")


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device, in_channels: int) -> nn.Module:
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    out_channels = infer_out_channels_from_state_dict(state_dict)
    model = init_model(device, in_channels=in_channels, out_channels=out_channels)
    model.load_state_dict(state_dict)
    model.eval()
    return model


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

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    overlay_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    dense_dataset_names = parse_name_list(args.datasets)
    dense_cases_all: list[CaseEntry] = []
    for dataset_name in dense_dataset_names:
        dense_cases_all.extend(read_metadata(dataset_name, data_root))

    weak_dataset_names = parse_name_list(args.weak_eval_datasets)
    weak_cases_all: list[CaseEntry] = []
    for dataset_name in weak_dataset_names:
        try:
            weak_cases_all.extend(read_metadata(dataset_name, data_root))
        except FileNotFoundError:
            continue
    weak_cases_all = [case for case in weak_cases_all if case.label_kind == "weak_box" and Path(case.image_path).exists()]

    split_cases = split_dense_cases(dense_cases_all, mode=args.split_mode, val_fraction=args.val_fraction, seed=args.seed)
    train_cases = split_cases["train"]
    val_cases = split_cases["val"]
    test_cases = split_cases["test"]

    print(
        f"Using device: {device}\n"
        f"Dense train cases: {len(train_cases)} | val cases: {len(val_cases)} | test cases: {len(test_cases)}\n"
        f"Weak external cases available: {len(weak_cases_all)}"
    )

    train_records = build_slice_records(train_cases)
    val_records = build_slice_records(val_cases)
    print(f"Train slices: {len(train_records)} | Val slices: {len(val_records)}")

    train_dataset = DenseSliceDataset(
        train_cases,
        train_records,
        image_size=args.image_size,
        input_channels=args.input_channels,
        train=True,
        roi_train=args.roi_train,
        roi_padding=args.roi_padding,
    )
    val_dataset = DenseSliceDataset(
        val_cases,
        val_records,
        image_size=args.image_size,
        input_channels=args.input_channels,
        train=False,
        roi_train=args.roi_train,
        roi_padding=args.roi_padding,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    if args.evaluate_only and not args.checkpoint:
        raise ValueError("--evaluate-only requires --checkpoint.")

    if args.evaluate_only:
        model = load_model_from_checkpoint(args.checkpoint, device=device, in_channels=args.input_channels)
        training_log_rows: list[dict] = []
        best_epoch = None
        best_val_union_dice = None
    else:
        model = init_model(device, in_channels=args.input_channels, out_channels=1)
        if args.checkpoint:
            state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            load_matching_state_dict(model, state_dict)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        loss_function = DiceCELoss(sigmoid=True, squared_pred=True)
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        training_log_rows = []
        best_state = None
        best_epoch = -1
        best_val_union_dice = -math.inf

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler, loss_function, device)
            val_metrics = validate(model, val_loader, device)
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_union_dice": val_metrics["union_dice"],
            }
            training_log_rows.append(row)
            print(f"Epoch {epoch:02d} | loss={train_loss:.4f} | val_union_dice={val_metrics['union_dice']:.4f}")

            if val_metrics["union_dice"] > best_val_union_dice:
                best_val_union_dice = val_metrics["union_dice"]
                best_epoch = epoch
                best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                torch.save(best_state, output_dir / "best_model.pth")

        if best_state is None:
            raise RuntimeError("Training did not produce a checkpoint.")
        model.load_state_dict(best_state)

    stage1_model = None
    if args.cascade_stage1_checkpoint:
        stage1_model = load_model_from_checkpoint(args.cascade_stage1_checkpoint, device=device, in_channels=args.input_channels)

    if stage1_model is not None and args.roi_train:
        dense_predictor = lambda case: predict_case_mask_cascade(  # noqa: E731
            stage1_model,
            model,
            case,
            image_size=args.image_size,
            input_channels=args.input_channels,
            inference_batch_size=args.inference_batch_size,
            device=device,
            roi_padding=args.roi_padding,
        )
        dense_eval_mode = "cascade"
    else:
        dense_predictor = lambda case: predict_case_mask_single(  # noqa: E731
            model,
            case,
            image_size=args.image_size,
            input_channels=args.input_channels,
            inference_batch_size=args.inference_batch_size,
            device=device,
            bbox=None,
        )
        dense_eval_mode = "single"

    val_summary, val_rows = evaluate_dense_cases(val_cases, dense_predictor, overlay_dir / "val", 0)
    test_summary, test_rows = evaluate_dense_cases(test_cases, dense_predictor, overlay_dir / "test", args.save_overlays) if test_cases else ({}, [])
    weak_summary, weak_rows = evaluate_weak_cases(weak_cases_all, dense_predictor) if weak_cases_all else ({}, [])

    val_summary = {f"val_{key}": value for key, value in val_summary.items()}
    test_summary = {f"test_{key}": value for key, value in test_summary.items()}
    weak_summary = {f"duke_{key}": value for key, value in weak_summary.items()}

    summary = {
        "experiment": "PublicMRI_Union_UNet2D",
        "seed": args.seed,
        "device": str(device),
        "dense_datasets": dense_dataset_names,
        "weak_eval_datasets": weak_dataset_names,
        "split_mode": args.split_mode,
        "roi_train": args.roi_train,
        "roi_padding": args.roi_padding,
        "dense_eval_mode": dense_eval_mode,
        "input_channels": args.input_channels,
        "image_size": args.image_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs if not args.evaluate_only else 0,
        "best_epoch": best_epoch,
        "best_val_union_dice": best_val_union_dice,
        "train_case_count": len(train_cases),
        "val_case_count": len(val_cases),
        "test_case_count": len(test_cases),
        "train_slice_count": len(train_records),
        "val_slice_count": len(val_records),
    }
    summary.update(val_summary)
    summary.update(test_summary)
    summary.update(weak_summary)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_csv(output_dir / "training_log.csv", training_log_rows)
    write_csv(output_dir / "val_dense_case_metrics.csv", val_rows)
    write_csv(output_dir / "test_dense_case_metrics.csv", test_rows)
    write_csv(output_dir / "weak_case_metrics.csv", weak_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
