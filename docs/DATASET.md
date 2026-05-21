# Dataset Sources and Limitations

## Sources
Document the MRI datasets used for training/testing. Include source links, license, and access date.

Example format:
- Dataset: Brain MRI Images for Brain Tumor Detection (Kaggle)
- URL: <paste URL>
- License: <license>
- Accessed: YYYY-MM-DD

Current dataset used in this project:
- Dataset: Brain Tumor MRI Dataset (Kaggle mirror; 4 classes: glioma, meningioma, pituitary, no_tumor)
- DOI (Zenodo mirror): 10.5281/zenodo.12735702
- URL (Kaggle): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Accessed: 2026-02-09

## Recommended Options (Pick One and Document It Above)
- Kaggle: Brain Tumor MRI Dataset (glioma, meningioma, pituitary, no_tumor).
- Mendeley Data: Brain Tumor MRI Dataset (glioma, meningioma, pituitary, no_tumor).

## Patient-Level Grouping
Patient IDs are not available in the Kaggle dataset filenames. This project falls back to image-level grouping
for splits, which can inflate performance compared to true patient-level splits. This limitation is documented.

## Limitations
- Public datasets may not represent real-world clinical diversity.
- Image quality and acquisition protocols vary across sources.
- Labels may be noisy or inconsistent.
