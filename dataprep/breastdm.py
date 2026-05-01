from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


LEGACY_DATA_PATH = Path("full_data/BreastDM/seg3D")
UNPACKED_DATA_PATH = Path("full_data/BreastDM_unpacked/seg")
OUTPUT_PATH = Path("data/BreastDM")
SELECTED_SEQUENCES = ("VIBRANT", "VIBRANT+C1", "SUB1")


def ensure_output_dirs() -> None:
    (OUTPUT_PATH / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT_PATH / "masks").mkdir(parents=True, exist_ok=True)


def save_metadata(metadata: dict) -> None:
    with (OUTPUT_PATH / "breastdm_meta_data.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def convert_legacy_seg3d() -> None:
    curr_idx = 0
    metadata = {
        "source_format": "legacy_seg3d_npy",
        "selected_sequences": "all_available",
        "cases": [],
    }

    for labels_dir in tqdm(sorted(LEGACY_DATA_PATH.rglob("*")), desc="Legacy BreastDM"):
        if not labels_dir.is_dir() or "labels" not in str(labels_dir):
            continue

        image_dir = Path(str(labels_dir).replace("labels", "images"))
        if not image_dir.exists():
            continue

        filenames = sorted(path.name for path in labels_dir.iterdir() if path.is_file())
        if not filenames:
            continue

        sequences = []
        labels = []
        for filename in filenames:
            label = np.load(labels_dir / filename).transpose(-1, 0, 1)
            image = np.load(image_dir / filename).transpose(-1, 0, 1)

            valid_slices = np.where(image.reshape(image.shape[0], -1).sum(axis=1) > 0)[0]
            image = image[valid_slices]
            label = label[valid_slices]

            sequences.append(image)
            labels.append(label)

        image_array = np.asarray(sequences).transpose(1, 0, 2, 3)
        label_array = np.asarray(labels).transpose(1, 0, 2, 3)

        file_stub = f"dm_{curr_idx:04d}"
        np.save(OUTPUT_PATH / "images" / f"{file_stub}.npy", image_array)
        np.save(OUTPUT_PATH / "masks" / f"{file_stub}.npy", label_array)

        metadata["cases"].append(
            {
                "file_stub": file_stub,
                "split": "unknown",
                "case_id": labels_dir.parent.name,
                "num_slices": int(image_array.shape[0]),
                "num_channels": int(image_array.shape[1]),
                "height": int(image_array.shape[2]),
                "width": int(image_array.shape[3]),
            }
        )
        curr_idx += 1

    save_metadata(metadata)
    print(f"Converted {curr_idx} legacy BreastDM cases into {OUTPUT_PATH}.")


def load_grayscale(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def stack_case(images_root: Path, labels_root: Path, case_id: str) -> tuple[np.ndarray, np.ndarray]:
    image_channels = []
    mask_channels = []
    expected_stems: list[str] | None = None

    for sequence in SELECTED_SEQUENCES:
        image_files = sorted((images_root / case_id / sequence).glob("*.jpg"))
        label_files = sorted((labels_root / case_id / sequence).glob("*.png"))

        if not image_files:
            raise FileNotFoundError(f"No image files found for {case_id} sequence {sequence}.")
        if len(image_files) != len(label_files):
            raise ValueError(
                f"Image/label slice count mismatch for {case_id} sequence {sequence}: "
                f"{len(image_files)} images vs {len(label_files)} labels."
            )

        image_stems = [path.stem for path in image_files]
        label_stems = [path.stem for path in label_files]
        if image_stems != label_stems:
            raise ValueError(f"Slice names do not align for {case_id} sequence {sequence}.")
        if expected_stems is None:
            expected_stems = image_stems
        elif expected_stems != image_stems:
            raise ValueError(f"Slice list differs across sequences for {case_id}.")

        image_stack = np.stack([load_grayscale(path) for path in image_files], axis=0)
        mask_stack = np.stack([(load_grayscale(path) > 0).astype(np.uint8) for path in label_files], axis=0)

        image_channels.append(image_stack)
        mask_channels.append(mask_stack)

    images = np.stack(image_channels, axis=1)
    masks = np.stack(mask_channels, axis=1)
    return images, masks


def convert_unpacked_archive() -> None:
    metadata = {
        "source_format": "unpacked_jpg_png",
        "selected_sequences": list(SELECTED_SEQUENCES),
        "cases": [],
    }

    for split in ("train", "val", "test"):
        images_root = UNPACKED_DATA_PATH / split / "images"
        labels_root = UNPACKED_DATA_PATH / split / "labels"
        case_dirs = sorted(path for path in images_root.iterdir() if path.is_dir())

        for case_dir in tqdm(case_dirs, desc=f"BreastDM {split}", leave=False):
            case_id = case_dir.name
            images, masks = stack_case(images_root, labels_root, case_id)

            file_stub = f"dm_{split}_{case_id}"
            np.save(OUTPUT_PATH / "images" / f"{file_stub}.npy", images)
            np.save(OUTPUT_PATH / "masks" / f"{file_stub}.npy", masks)

            metadata["cases"].append(
                {
                    "file_stub": file_stub,
                    "split": split,
                    "case_id": case_id,
                    "num_slices": int(images.shape[0]),
                    "num_channels": int(images.shape[1]),
                    "height": int(images.shape[2]),
                    "width": int(images.shape[3]),
                }
            )

    save_metadata(metadata)
    print(f"Converted {len(metadata['cases'])} BreastDM cases into {OUTPUT_PATH}.")


def main() -> None:
    ensure_output_dirs()

    if UNPACKED_DATA_PATH.exists():
        convert_unpacked_archive()
        return

    if LEGACY_DATA_PATH.exists():
        convert_legacy_seg3d()
        return

    raise FileNotFoundError(
        "Could not find BreastDM data. Expected either "
        f"'{UNPACKED_DATA_PATH}' or '{LEGACY_DATA_PATH}'."
    )


if __name__ == "__main__":
    main()
