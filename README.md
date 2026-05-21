# Brain Tumor MRI Classification (ViT + ML/DL)

This project implements a two-stage pipeline:

1. **Stage 1 (Detection)**: Tumor vs No Tumor.
2. **Stage 2 (Type)**: Glioma vs Meningioma vs Pituitary (only if tumor is detected).

Key requirements satisfied:
- MRI images only.
- Patient-level stratified split (80/20).
- Normalize images and resize to 224x224.
- Augment training data only.
- ViT backbone with frozen base layers first, fine-tune later.
- Early stopping, Adam optimizer, LR=1e-4 for transfer learning.
- Separate models for detection (BCE) and tumor type (CE).
- Website for uploading MRI and showing step-wise results + confidence.
- No medical advice text.

## Project Layout

- `src/train_stage1.py`: Train tumor detection.
- `src/train_stage2.py`: Train tumor type classification.
- `src/evaluate_stage1.py`: Accuracy, precision, recall/sensitivity, specificity, F1, balanced accuracy, confusion matrix.
- `src/evaluate_stage2.py`: Accuracy, macro/weighted precision-recall-F1, per-class metrics, confusion matrix.
- `web/app.py`: FastAPI web app for inference.
- `scripts/build_manifest.py`: Build CSV manifest with patient IDs.
- `docs/ARTICLE.md`: ML+DS article referencing the 2025 ViT ensemble paper.
- `docs/DATASET.md`: Dataset source and limitations template.

## Dataset Manifest (Required)

This project **splits by patient, not by image**. Provide a CSV manifest with columns:

```
path,label,patient_id
/abs/path/image1.jpg,no_tumor,001
/abs/path/image2.jpg,tumor,001
```

Create a manifest from folders:

```
PYTHONPATH=. \
python scripts/build_manifest.py --input /path/to/stage1 --output data/manifest_stage1.csv --allow-image-level
PYTHONPATH=. \
python scripts/build_manifest.py --input /path/to/stage2 --output data/manifest_stage2.csv --allow-image-level
```

Expected folders:
- Stage 1: `no_tumor/` and `tumor/`
- Stage 2: `glioma/`, `meningioma/`, `pituitary/`

If your filenames do **not** encode patient IDs, the pipeline now **falls back to image-level split** by default. This is less reliable and can inflate performance, but is acceptable for a final-year prototype when patient metadata is unavailable.

If you only have a 4-class dataset (including `no_tumor`) and want to auto-generate Stage 1 from Stage 2:
```
PYTHONPATH=. python scripts/make_stage1_from_stage2.py --input data/manifest_stage2.csv --output data/manifest_stage1.csv
```

## Training

Stage 1 (tumor detection):
```
python src/train_stage1.py --manifest data/manifest_stage1.csv --model-out models/stage1_vit.pth
```

Stage 2 (tumor type):
```
python src/train_stage2.py --manifest data/manifest_stage2.csv --model-out models/stage2_vit.pth
```

Notes:
- Default config: 224x224, batch size 16, LR 1e-4, 100 epochs, early stopping.
- Stage 1 uses `BCEWithLogitsLoss` with a single-logit output.
- Stage 2 uses cross-entropy loss with 3 classes.
- Base ViT layers are frozen for the first 10 epochs, then unfrozen with a lower LR.

## Evaluation

Stage 1 metrics:
```
python src/evaluate_stage1.py --manifest data/manifest_stage1.csv --model models/stage1_vit.pth
```

Stage 2 metrics:
```
python src/evaluate_stage2.py --manifest data/manifest_stage2.csv --model models/stage2_vit.pth
```

Combined report (writes to `docs/REPORT.md`):
```
python src/report_metrics.py
```

Use the test split **once** for final reporting. Repeated tuning should be done on a validation split only.

## Results

Generate the evaluation report, then include a short summary in your final write-up:
- `docs/REPORT.md` (metrics + confusion matrices)
- `docs/images/` (confusion matrix plots if matplotlib is installed)
- `docs/metrics.csv` (summary metrics)
- `docs/per_class.csv` (per-class metrics for Stage 2)

## Web App

```
PYTHONPATH=. uvicorn web.app:app --reload
```

Open `http://127.0.0.1:8000` and upload a single MRI image.

- The model is loaded once at startup.
- Inference is optimized with `torch.inference_mode()`.
- GPU is optional (auto-detected).
- Target inference latency is under 2 seconds on typical hardware.

## Ethics & Safety

- Dataset source must be documented in `docs/DATASET.md`.
- Model limitations are stated in `docs/ARTICLE.md` and in the UI.
- No patient data is stored by the web app.

## Model Card

See `docs/MODEL_CARD.md` for intended use, limitations, and evaluation guidance.
