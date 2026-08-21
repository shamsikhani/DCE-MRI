# DCE-MRI Breast Tumour Segmentation

Reproducible code for the public-data BreastDM DCE-MRI tumour-segmentation experiments reported in the accompanying thesis.

The repository contains:

- BreastDM archive conversion and case-level metadata generation;
- the three-channel sequence-aware U-Net;
- matched-budget direct union-mask and ROI-cascade ablations;
- flip test-time augmentation, validation-only threshold selection, and 3D largest-connected-component refinement;
- case-level overlap and tumour-burden evaluation;
- paired bootstrap and Wilcoxon comparison;
- validation-threshold bootstrap stability analysis.

The public imaging archive, generated tensors, trained weights, and experiment outputs are intentionally excluded.

## Exact dataset snapshot

The thesis used the BreastDM segmentation archive described by Zhao et al. (2023), downloaded from the dataset authors' public distribution on 29 April 2026.

- Source paper: https://doi.org/10.1016/j.compbiomed.2023.107255
- Archive size: `1,303,964,654` bytes
- SHA-256: `64D8E621B98AA3D88BA66D283E06B6592D87D122E1FACEB90904F1BFD97CE6E5`
- Selected sequences: `VIBRANT`, `VIBRANT+C1`, and `SUB1`

The source distribution does not expose a semantic release number, so the size and checksum identify the exact snapshot used. Confirm the checksum locally with:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath full_data\BreastDM_drive
```

Extract the public segmentation data so this path exists before conversion:

```text
full_data/BreastDM_unpacked/seg/
```

The dataset publication describes acquisition at Taizhou Central Hospital between January 2018 and September 2021. Users remain responsible for checking the source licence, governance terms, and any ethics or consent documentation supplied by the custodians.

## Environment

The recorded thesis environment was:

- Python 3.11.9
- PyTorch 2.5.1 with CUDA 12.1
- MONAI 1.5.2
- NumPy 2.4.2
- SciPy 1.17.1
- Pillow 12.1.0
- Matplotlib 3.10.9
- tqdm 4.67.3

Create the environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

For a CUDA build matched to local drivers, install the appropriate PyTorch wheel from the official PyTorch index before installing the remaining requirements if necessary.

## Complete reproduction

From the repository root, the following command converts the dataset, trains all model families for the same 15-epoch maximum budget, and runs the comparative analysis:

```powershell
.venv\Scripts\python run_breastdm_research_pipeline.py `
  --epochs-channel 15 `
  --epochs-union 15 `
  --epochs-roi 15 `
  --channel-output-dir outputs/breastdm_channel_matched15 `
  --union-output-dir outputs/breastdm_union_matched15 `
  --roi-output-dir outputs/breastdm_roi_matched15 `
  --analysis-output-dir outputs/breastdm_research_study_matched15
```

If prepared tensors or checkpoints already exist, use the relevant `--skip-*` flags shown by:

```powershell
.venv\Scripts\python run_breastdm_research_pipeline.py --help
```

Run the validation-threshold sensitivity analysis after the main study:

```powershell
.venv\Scripts\python supervised/BreastDM_Threshold_Stability.py `
  --checkpoint outputs/breastdm_channel_matched15/best_model.pth `
  --output-dir outputs/breastdm_research_study_matched15
```

## Expected outputs

The analysis directory contains the evidence needed to reproduce the principal thesis results:

- `method_comparison.csv`: aggregate held-out metrics for all methods;
- `test_case_metrics_all_methods.csv`: case-level results for every method;
- `final_method_test_case_metrics.csv`: case-level results for the selected method;
- `threshold_sweep.csv`: validation and test summary across the prespecified threshold grid;
- `bootstrap_summary.json`: paired Dice confidence intervals and Wilcoxon result;
- `threshold_bootstrap_summary.json`: selection stability across 10,000 validation-case resamples;
- `study_summary.json`: experiment configuration and headline metrics;
- `figures/`: selected qualitative comparisons.

## Recorded configuration and compute

The thesis runs used case-level splits of 166 training, 19 validation, and 50 test cases; seed 42; 256 x 256 images; batch size 16; AdamW with learning rate `1e-3` and weight decay `1e-5`; cosine annealing; and best-validation checkpoint selection.

Controlled 15-epoch reruns on an NVIDIA RTX A2000 8 GB laptop GPU took approximately 171 seconds for the sequence-aware model, 314 seconds for the union-mask model, and 188 seconds for the ROI model. Final TTA plus LCC inference took about 0.112 seconds per test case, excluding model loading. Timings are hardware-specific.

## Reproducibility notes

- Python, NumPy, and PyTorch generators use seed 42 by default.
- CUDA deterministic algorithms are not forced, so bitwise-identical results across platforms are not guaranteed.
- Threshold selection uses validation cases only. The 19-case validation set produced a broad bootstrap selection interval, so threshold 0.49 should not be interpreted as precisely calibrated.
- The test set must not be used to select a threshold, checkpoint, or post-processing rule.

