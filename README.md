# DCE-MRI Breast Tumour Segmentation

Code for the public-data DCE-MRI breast tumour segmentation experiments reported in the thesis.

The repository contains the BreastDM preparation script, sequence-aware U-Net training code, union/ROI ablations, and final evaluation script. Public imaging data, trained model weights, generated outputs, and thesis text are not included.

Main entry point:

```bash
python run_breastdm_research_pipeline.py
```

The BreastDM dataset should be obtained from its original public source and prepared locally before training or evaluation.
