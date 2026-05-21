# Model Card — Brain Tumor MRI Assistant

## Overview
Two-stage Vision Transformer (ViT) pipeline:
- Stage 1: Tumor vs No Tumor (binary classification)
- Stage 2: Tumor type (glioma, meningioma, pituitary)

## Intended Use
Academic demonstration and research prototyping. Outputs are probabilistic and must be reviewed by qualified professionals.

## Training Data
MRI image datasets organized into:
- Stage 1: `no_tumor/`, `tumor/`
- Stage 2: `glioma/`, `meningioma/`, `pituitary/`

Patient-level stratified split is used where patient IDs are available. If patient IDs are missing, the pipeline falls back to image-level split.

## Metrics
Run the evaluation report to generate test metrics:
```
python src/report_metrics.py
```

Metrics produced:
- Accuracy, precision, recall, F1
- Confusion matrices
- Per-class report (Stage 2)

## Limitations
- Performance depends on dataset quality and labeling.
- Domain shift across scanners or institutions can reduce accuracy.
- Not calibrated for clinical decision-making.

## Ethical Considerations
- Use for educational purposes only.
- Do not use for diagnosis or treatment decisions.
- Ensure dataset consent and compliance with data usage policies.
