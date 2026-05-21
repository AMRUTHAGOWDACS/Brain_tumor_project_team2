Date: March 28, 2026
DOI: To be assigned
Title: A Two-Stage Vision Transformer Pipeline for Brain Tumor MRI Screening and Tumor Type Classification
Authors: Author Name
Affiliation 1: Department of Computer Science, [Your Institution], [City], [Country]
Corresponding: Corresponding author: [your-email@example.com].
Footnote: This manuscript reports an academic project built with a public brain MRI dataset released under CC BY 4.0. No patient-identifying information is used, and the system is intended for research and educational use only.
Abstract: Brain tumor analysis from magnetic resonance imaging can support earlier screening, but deployment-ready systems must balance accuracy, reproducibility, and interface simplicity. This paper presents a two-stage Vision Transformer pipeline for brain tumor MRI analysis and its integration into a lightweight web application. Stage 1 performs binary screening between tumor and no_tumor scans, while Stage 2 classifies tumor-positive scans into glioma, meningioma, or pituitary classes. The system is trained on a public four-class MRI dataset reorganized into two manifests: a 7023-image screening set and a 5023-image subtype set. All images are resized to 224 x 224, normalized with ImageNet statistics, and augmented during training only through random horizontal flips and rotations. Both stages use a pretrained vit_tiny_patch16_224 backbone with frozen-head training followed by end-to-end fine-tuning. On the held-out test split, Stage 1 achieved 95.06% accuracy, 96.67% precision, 96.41% recall, 91.67% specificity, and 96.54% F1 score. Stage 2 achieved 99.20% accuracy with a macro F1 score of 99.21%. The pipeline is deployed through FastAPI to provide upload-based inference, confidence reporting, and PDF export.
Index Terms: brain tumor classification, FastAPI, magnetic resonance imaging, transfer learning, vision transformer, web deployment

## INTRODUCTION

Brain tumors require careful MRI assessment, and delayed interpretation can affect downstream clinical decisions. Automated image analysis cannot replace expert review, but it can support academic screening workflows, benchmarking, and user-facing decision support prototypes. For such systems to be useful in a project setting, they should combine strong classification performance with consistent preprocessing, transparent evaluation, and a deployment path that is simple enough to reproduce.

Vision Transformers have become strong image classifiers because self-attention models long-range relationships between image patches [2]. In brain MRI classification, recent work has shown that transformer-derived features can also be combined with classical machine learning ensembles to improve robustness [4]. However, many high-performing research pipelines are more complex than necessary for a compact academic prototype.

This paper presents a two-stage pipeline built around pretrained Vision Transformer backbones. Stage 1 screens MR images for tumor presence, and Stage 2 classifies tumor-positive images as glioma, meningioma, or pituitary. The same project also includes a FastAPI website that performs inference, displays confidence values, and exports a PDF report. The main contribution is not a new model family but a reproducible end-to-end workflow that couples transformer-based accuracy with practical deployment decisions. In particular, the project documents a complete two-stage MRI classification pipeline, reports measured results on public data, and translates the trained models into a lightweight web application with explicit safety boundaries.

## RELATED WORK

Public brain tumor MRI benchmarks have encouraged rapid experimentation with convolutional and transformer-based models. The dataset used in this project is a four-class public collection assembled by Nickparvar [1], containing glioma, meningioma, pituitary, and no_tumor scans. Because these images are easy to access and already labeled, they are useful for reproducible academic benchmarking, although they do not replace multi-center clinical data.

ViT models tokenize an image into fixed-size patches and perform classification using transformer blocks [2]. Pretraining on large-scale image corpora such as ImageNet [3] makes these models attractive for transfer learning when medical datasets are moderate in size. Ullah and Kim [4] recently showed that ViT feature fusion and ensemble learning can achieve strong brain tumor MRI performance. In contrast, the current project keeps the deployment path simpler by using direct ViT classifiers in both stages. This reduces system complexity while preserving the option to extend the project toward hybrid feature-based ensembles later.

## MATERIALS AND METHODS

### Dataset and Preprocessing

The project uses the public Brain Tumor MRI Dataset [1]. For Stage 1, the dataset is reorganized into a binary screening manifest with 7023 images: 2000 no_tumor images and 5023 tumor images. For Stage 2, only tumor-positive images are retained, yielding 5023 subtype images distributed across glioma (1621), meningioma (1645), and pituitary (1757) classes.

The implementation targets grouped splitting when patient identifiers exist. In this dataset, however, reliable patient IDs are not available in the filenames, so image stems act as surrogate group identifiers. As a result, the present study should be interpreted as image-level evaluation rather than true patient-level validation. Each image is converted to RGB, resized to 224 x 224, and normalized with ImageNet mean and standard deviation [3]. Data augmentation is applied only during training and consists of random horizontal flipping with probability 0.5 and random rotation up to 15 degrees. No augmentation is used during validation or testing.

### Two-Stage Architecture

Both stages use the vit_tiny_patch16_224 architecture provided through a pretrained transformer backbone. The classifier head is replaced to match the task output dimension. Stage 1 produces a single logit and is optimized with binary cross-entropy with logits loss. Stage 2 predicts three tumor classes and uses class-weighted cross-entropy to reduce the effect of mild class imbalance.

During inference, Stage 2 is executed only when Stage 1 predicts tumor presence. This routing logic reduces unnecessary secondary computation and matches a screening-first workflow. The staged design also lets the interface report a tumor screening confidence separately from the subtype probabilities.

### Training Protocol

The training configuration uses a batch size of 32, learning rate 1e-4, weight decay 1e-4, seed 42, and a maximum of 200 epochs. Transfer learning is staged. The backbone is frozen for the first 10 epochs so the new classifier head can adapt to MRI features, and then the full model is unfrozen and fine-tuned at one tenth of the initial learning rate. Early stopping with patience 8 prevents prolonged overfitting.

Stage 1 is trained with Adam, whereas Stage 2 uses AdamW together with a ReduceLROnPlateau scheduler. The train, validation, and test partitions follow a nominal 70/15/15 grouped stratification strategy with fixed randomness for reproducibility.

### Web Deployment

The trained checkpoints are integrated into a FastAPI application that loads both models once at startup. Uploaded images are processed in memory, passed through the same evaluation transforms used offline, and presented through a stepwise result page. The website reports the Stage 1 decision, Stage 2 probabilities when applicable, dataset summaries, preprocessing previews, and PDF export.

The interface also states that the system is intended for academic use only and does not provide medical advice. This deployment component shows that the classification pipeline can be translated from offline experimentation to an accessible end-to-end interface.

## RESULTS AND DISCUSSION

### Screening Performance

Stage 1 was evaluated on a held-out test partition of 1053 images. The screening model achieved 95.06% accuracy, 96.67% precision, 96.41% recall, 91.67% specificity, 96.54% F1 score, and 94.04% balanced accuracy. The confusion matrix contained 275 true negatives, 25 false positives, 27 false negatives, and 726 true positives.

The high recall is valuable for a screening stage because it reduces missed tumor cases, although the lower specificity shows that some no_tumor scans are still escalated unnecessarily. From a system perspective, this is a reasonable tradeoff for an academic screening prototype because the second stage is only triggered when Stage 1 predicts tumor presence.

### Subtype Classification

Stage 2 was evaluated on 753 tumor-positive test images and achieved 99.20% accuracy, 99.21% macro precision, 99.20% macro recall, and 99.21% macro F1 score. Per-class F1 scores were 99.59% for glioma, 98.99% for meningioma, and 99.04% for pituitary. Only six subtype predictions were incorrect across the entire test partition.

Most subtype errors occurred between meningioma and pituitary classes, suggesting that these categories remain more visually confusable than glioma in this dataset. Even so, the class-wise results are tightly clustered, which indicates that the model is not achieving its macro score by overfitting to a single dominant class.

### Practical Interpretation and Limitations

The results indicate that a compact transformer pipeline can perform strongly on a public brain MRI benchmark without the engineering overhead of deeper ensembles. The two-stage design also improves interpretability from a system perspective because the final subtype label is conditioned on an earlier screening decision that is exposed to the user interface.

The reported metrics should not be read as clinical performance. The dataset is public, relatively clean, and not representative of all scanners, institutions, or acquisition protocols. More importantly, the current evaluation falls back to image-level grouping because patient identifiers are unavailable, which can inflate generalization estimates. The system also operates on single MRI images rather than full multi-sequence studies and has not been calibrated or validated in a hospital workflow.

## CONCLUSION

This paper presented a two-stage ViT-based brain tumor MRI classification system coupled with a lightweight FastAPI deployment. Using standardized preprocessing, staged transfer learning, and reproducible evaluation scripts, the project achieved 95.06% accuracy for tumor screening and 99.20% accuracy for subtype classification on the public test sets.

The implementation shows that strong MRI classification performance can be packaged into an approachable web interface while still documenting safety and data limitations. Future work should prioritize true patient-level evaluation, cross-institution validation, calibration, and the addition of multi-sequence MRI or feature-level ensemble methods.

## ACKNOWLEDGMENT

The author thanks the open-source contributors behind the public dataset, timm, PyTorch, FastAPI, and related tooling that made this academic prototype possible.

## REFERENCES

[1] M. Nickparvar, "brain-tumor-mri-dataset," Zenodo, Jul. 2024, doi: 10.5281/zenodo.12735702.

[2] A. Dosovitskiy et al., "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale," in Proc. Int. Conf. Learn. Representations, 2021.

[3] J. Deng, W. Dong, R. Socher, L. J. Li, K. Li, and L. Fei-Fei, "ImageNet: A Large-Scale Hierarchical Image Database," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., Miami, FL, USA, 2009, pp. 248-255.

[4] Z. Ullah and J. Kim, "Hierarchical Deep Feature Fusion and Ensemble Learning for Enhanced Brain Tumor MRI Classification," Mathematics, vol. 13, no. 17, Art. no. 2787, 2025, doi: 10.3390/math13172787.
