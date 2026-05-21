import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from config import TrainConfig, DataConfig, ModelConfig
from data import read_manifest, MRIDataset, extract_groups_labels
from models import build_vit_classifier, get_device
from split import stratified_group_split_three
from utils import build_transforms, set_seed


def load_checkpoint_model(model_path: Path, num_classes: int):
    checkpoint = torch.load(model_path, map_location="cpu")
    vit_name = checkpoint.get("vit_name", ModelConfig().vit_name)
    model = build_vit_classifier(vit_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def build_loader(rows, cfg: TrainConfig) -> DataLoader:
    ds = MRIDataset(rows, transform=build_transforms(cfg.image_size, train=False))
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers), ds


def evaluate_stage1(model, loader: DataLoader, label_map: Dict[int, str], device: torch.device) -> Dict[str, object]:
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[float] = []
    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1).cpu()
            preds = (probs > 0.5).long().tolist()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", pos_label=1)
    cm = confusion_matrix(all_labels, all_preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "labels": label_map,
        "probs": all_probs,
        "targets": all_labels,
    }


def evaluate_stage2(model, loader: DataLoader, label_map: Dict[int, str], device: torch.device) -> Dict[str, object]:
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []
    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu()
            preds = logits.argmax(dim=1).cpu().tolist()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro")
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=[label_map.get(i, str(i)) for i in range(len(label_map))])

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_precision": per_precision,
        "per_recall": per_recall,
        "per_f1": per_f1,
        "per_support": per_support,
        "confusion_matrix": cm,
        "labels": label_map,
        "report": report,
        "preds": all_preds,
        "targets": all_labels,
        "probs": all_probs,
    }


def cm_to_markdown(cm) -> str:
    if len(cm) == 2:
        lines = ["| | Pred 0 | Pred 1 |", "|---|---:|---:|"]
    else:
        lines = ["| | Pred 0 | Pred 1 | Pred 2 |", "|---|---:|---:|---:|"]
    for i, row in enumerate(cm):
        row_cells = " | ".join(str(x) for x in row)
        lines.append(f"| True {i} | {row_cells} |")
    return "\n".join(lines)


def save_confusion_matrix(cm, labels: List[str], out_path: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except ModuleNotFoundError:
        return None

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    thresh = cm.max() / 2.0 if cm.max() else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.colorbar(im, ax=ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def save_roc_curve(targets: List[int], probs: List[float], out_path: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError:
        return None

    fpr, tpr, _ = roc_curve(targets, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#00d4ff", lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#9fb0c3", lw=1, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def save_pr_curve(targets: List[int], probs: List[float], out_path: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError:
        return None

    precision, recall, _ = precision_recall_curve(targets, probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color="#5effa1", lw=2)
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def save_multiclass_curves(
    targets: List[int],
    probs: List[List[float]],
    labels: List[str],
    out_path: Path,
    title: str,
    curve_fn,
    y_label: str,
) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError:
        return None

    y_true = label_binarize(targets, classes=list(range(len(labels))))
    prob_arr = torch.tensor(probs).numpy()

    fig, ax = plt.subplots(figsize=(5, 4))
    for i, name in enumerate(labels):
        x_vals, y_vals, _ = curve_fn(y_true[:, i], prob_arr[:, i])
        ax.plot(x_vals, y_vals, lw=2, label=name)

    ax.set_title(title)
    ax.set_xlabel("Recall" if y_label == "Precision" else "False Positive Rate")
    ax.set_ylabel(y_label)
    ax.legend(loc="lower right", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def write_csv(path: Path, rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(",".join(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation report for both stages")
    parser.add_argument("--stage1-manifest", type=Path, default=DataConfig().stage1_manifest)
    parser.add_argument("--stage2-manifest", type=Path, default=DataConfig().stage2_manifest)
    parser.add_argument("--stage1-model", type=Path, default=Path("models/stage1_vit.pth"))
    parser.add_argument("--stage2-model", type=Path, default=Path("models/stage2_vit.pth"))
    parser.add_argument("--out", type=Path, default=Path("docs/REPORT.md"))
    args = parser.parse_args()

    cfg = TrainConfig()
    set_seed(cfg.seed)
    device = get_device()

    rows1 = read_manifest(args.stage1_manifest)
    labels1, groups1 = extract_groups_labels(rows1)
    _, _, test_idx1 = stratified_group_split_three(labels1, groups1, seed=cfg.seed)
    test_rows1 = [rows1[i] for i in test_idx1]
    loader1, ds1 = build_loader(test_rows1, cfg)

    model1, ckpt1 = load_checkpoint_model(args.stage1_model, num_classes=1)
    model1.to(device)
    model1.eval()

    label_map1 = ckpt1.get("labels", ds1.label_to_index)
    inv_label1 = {v: k for k, v in label_map1.items()}

    stage1 = evaluate_stage1(model1, loader1, label_map1, device)

    rows2 = read_manifest(args.stage2_manifest)
    labels2, groups2 = extract_groups_labels(rows2)
    _, _, test_idx2 = stratified_group_split_three(labels2, groups2, seed=cfg.seed)
    test_rows2 = [rows2[i] for i in test_idx2]
    loader2, ds2 = build_loader(test_rows2, cfg)

    model2, ckpt2 = load_checkpoint_model(args.stage2_model, num_classes=3)
    model2.to(device)
    model2.eval()

    label_map2 = ckpt2.get("labels", ds2.label_to_index)
    inv_label2 = {v: k for k, v in label_map2.items()}

    stage2 = evaluate_stage2(model2, loader2, label_map2, device)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    images_dir = out.parent / "images"
    stage1_labels = [inv_label1.get(i, str(i)) for i in range(len(inv_label1))]
    stage2_labels = [inv_label2.get(i, str(i)) for i in range(len(inv_label2))]

    cm1_path = save_confusion_matrix(stage1["confusion_matrix"], stage1_labels, images_dir / "stage1_confusion.png", "Stage 1 Confusion Matrix")
    cm2_path = save_confusion_matrix(stage2["confusion_matrix"], stage2_labels, images_dir / "stage2_confusion.png", "Stage 2 Confusion Matrix")
    roc_path = save_roc_curve(stage1["targets"], stage1["probs"], images_dir / "stage1_roc.png", "Stage 1 ROC Curve")
    pr_path = save_pr_curve(stage1["targets"], stage1["probs"], images_dir / "stage1_pr.png", "Stage 1 Precision-Recall Curve")
    stage2_roc_path = save_multiclass_curves(
        stage2["targets"],
        stage2["probs"],
        stage2_labels,
        images_dir / "stage2_roc.png",
        "Stage 2 ROC Curves (One-vs-Rest)",
        roc_curve,
        "True Positive Rate",
    )
    stage2_pr_path = save_multiclass_curves(
        stage2["targets"],
        stage2["probs"],
        stage2_labels,
        images_dir / "stage2_pr.png",
        "Stage 2 Precision-Recall Curves (One-vs-Rest)",
        precision_recall_curve,
        "Precision",
    )

    cm1_md = f"![](images/{cm1_path.name})" if cm1_path else "_Install matplotlib to generate confusion matrix plots._"
    cm2_md = f"![](images/{cm2_path.name})" if cm2_path else "_Install matplotlib to generate confusion matrix plots._"
    roc_md = f"![](images/{roc_path.name})" if roc_path else "_Install matplotlib to generate ROC curve plot._"
    pr_md = f"![](images/{pr_path.name})" if pr_path else "_Install matplotlib to generate PR curve plot._"
    stage2_roc_md = f"![](images/{stage2_roc_path.name})" if stage2_roc_path else "_Install matplotlib to generate stage 2 ROC curves._"
    stage2_pr_md = f"![](images/{stage2_pr_path.name})" if stage2_pr_path else "_Install matplotlib to generate stage 2 PR curves._"

    metrics_csv = out.parent / "metrics.csv"
    write_csv(metrics_csv, [
        ["stage", "metric", "value"],
        ["stage1", "accuracy", f"{stage1['accuracy']:.4f}"],
        ["stage1", "precision", f"{stage1['precision']:.4f}"],
        ["stage1", "recall", f"{stage1['recall']:.4f}"],
        ["stage1", "f1", f"{stage1['f1']:.4f}"],
        ["stage2", "accuracy", f"{stage2['accuracy']:.4f}"],
        ["stage2", "macro_precision", f"{stage2['precision']:.4f}"],
        ["stage2", "macro_recall", f"{stage2['recall']:.4f}"],
        ["stage2", "macro_f1", f"{stage2['f1']:.4f}"],
    ])

    per_class_csv = out.parent / "per_class.csv"
    per_class_rows = [["stage", "class", "precision", "recall", "f1", "support"]]
    for idx, label in enumerate(stage2_labels):
        per_class_rows.append([
            "stage2",
            label,
            f"{stage2['per_precision'][idx]:.4f}",
            f"{stage2['per_recall'][idx]:.4f}",
            f"{stage2['per_f1'][idx]:.4f}",
            str(stage2['per_support'][idx]),
        ])
    write_csv(per_class_csv, per_class_rows)
    content = f"""# Evaluation Report

## Stage 1 (Tumor vs No Tumor)
- Accuracy: {stage1['accuracy']:.4f}
- Precision: {stage1['precision']:.4f}
- Recall: {stage1['recall']:.4f}
- F1 Score: {stage1['f1']:.4f}
- Label Map: {inv_label1}

### Confusion Matrix (Table)
{cm_to_markdown(stage1['confusion_matrix'])}

### Confusion Matrix (Plot)
{cm1_md}

### ROC Curve (Stage 1)
{roc_md}

### Precision-Recall Curve (Stage 1)
{pr_md}

## Stage 2 (Tumor Type)
- Accuracy: {stage2['accuracy']:.4f}
- Macro Precision: {stage2['precision']:.4f}
- Macro Recall: {stage2['recall']:.4f}
- Macro F1 Score: {stage2['f1']:.4f}
- Label Map: {inv_label2}

### Confusion Matrix (Table)
{cm_to_markdown(stage2['confusion_matrix'])}

### Confusion Matrix (Plot)
{cm2_md}

### Classification Report
```
{stage2['report']}
```

### ROC Curves (Stage 2)
{stage2_roc_md}

### Precision-Recall Curves (Stage 2)
{stage2_pr_md}
"""

    out.write_text(content)
    print(f"Report written to {out}")
    print(f"Metrics CSV written to {metrics_csv}")
    print(f"Per-class CSV written to {per_class_csv}")


if __name__ == "__main__":
    main()
