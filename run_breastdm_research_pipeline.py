from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command BreastDM research pipeline.")
    parser.add_argument("--skip-convert", action="store_true", help="Skip BreastDM conversion.")
    parser.add_argument("--skip-channel-train", action="store_true", help="Skip sequence-aware channel-model training.")
    parser.add_argument("--skip-union-train", action="store_true", help="Skip union-mask model training.")
    parser.add_argument("--skip-roi-train", action="store_true", help="Skip ROI stage-2 model training.")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip the comparative study analysis step.")
    parser.add_argument("--channel-output-dir", default="outputs/breastdm_unet2d_research", help="Output directory for the channel model.")
    parser.add_argument("--union-output-dir", default="outputs/breastdm_union_research", help="Output directory for the union model.")
    parser.add_argument("--roi-output-dir", default="outputs/breastdm_roi_research", help="Output directory for the ROI stage-2 model.")
    parser.add_argument("--analysis-output-dir", default="outputs/breastdm_research_study", help="Output directory for the final study analysis.")
    parser.add_argument("--epochs-channel", type=int, default=15, help="Epochs for channel-model training.")
    parser.add_argument("--epochs-union", type=int, default=15, help="Epochs for union-model training.")
    parser.add_argument("--epochs-roi", type=int, default=15, help="Epochs for ROI-stage training.")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    python = sys.executable
    root = Path(__file__).resolve().parent

    if not args.skip_convert:
        run_command([python, str(root / "dataprep" / "breastdm.py")])

    channel_checkpoint = root / args.channel_output_dir / "best_model.pth"
    if not args.skip_channel_train:
        run_command(
            [
                python,
                str(root / "supervised" / "BreastDM_UNet2D_Baseline.py"),
                "--output-dir",
                args.channel_output_dir,
                "--epochs",
                str(args.epochs_channel),
            ]
        )

    union_checkpoint = root / args.union_output_dir / "best_model.pth"
    if not args.skip_union_train:
        run_command(
            [
                python,
                str(root / "supervised" / "PublicMRI_Union_UNet2D.py"),
                "--datasets",
                "BreastDM",
                "--weak-eval-datasets",
                "DUKE",
                "--output-dir",
                args.union_output_dir,
                "--epochs",
                str(args.epochs_union),
            ]
        )

    roi_checkpoint = root / args.roi_output_dir / "best_model.pth"
    if not args.skip_roi_train:
        run_command(
            [
                python,
                str(root / "supervised" / "PublicMRI_Union_UNet2D.py"),
                "--datasets",
                "BreastDM",
                "--weak-eval-datasets",
                "DUKE",
                "--output-dir",
                args.roi_output_dir,
                "--epochs",
                str(args.epochs_roi),
                "--roi-train",
            ]
        )

    if not args.skip_analysis:
        baseline_checkpoint = channel_checkpoint if channel_checkpoint.exists() else root / "outputs" / "breastdm_unet2d_final" / "best_model.pth"
        union_checkpoint_arg = union_checkpoint if union_checkpoint.exists() else root / "outputs" / "public_union_breastdm_phase2_baseline" / "best_model.pth"
        roi_checkpoint_arg = roi_checkpoint if roi_checkpoint.exists() else root / "outputs" / "public_union_breastdm_phase2_roi" / "best_model.pth"
        run_command(
            [
                python,
                str(root / "supervised" / "BreastDM_Research_Study.py"),
                "--baseline-checkpoint",
                str(baseline_checkpoint),
                "--union-checkpoint",
                str(union_checkpoint_arg),
                "--roi-checkpoint",
                str(roi_checkpoint_arg),
                "--output-dir",
                args.analysis_output_dir,
            ]
        )


if __name__ == "__main__":
    main()

