import argparse
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from config import TrainConfig, DataConfig, ModelConfig
from data import read_manifest, MRIDataset, extract_groups_labels
from models import build_vit_classifier, get_device
from split import stratified_group_split_three
from utils import build_transforms, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 1 (Tumor vs No Tumor)")
    parser.add_argument("--manifest", type=Path, default=DataConfig().stage1_manifest)
    parser.add_argument("--model", type=Path, default=Path("models/stage1_vit.pth"))
    args = parser.parse_args()

    cfg = TrainConfig()
    set_seed(cfg.seed)

    rows = read_manifest(args.manifest)
    labels, groups = extract_groups_labels(rows)
    _, _, test_idx = stratified_group_split_three(labels, groups, seed=cfg.seed)
    test_rows = [rows[i] for i in test_idx]

    test_ds = MRIDataset(test_rows, transform=build_transforms(cfg.image_size, train=False))
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    checkpoint = torch.load(args.model, map_location="cpu")
    vit_name = checkpoint.get("vit_name", ModelConfig().vit_name)
    model = build_vit_classifier(vit_name, num_classes=1, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    device = get_device()
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1).cpu()
            preds = (probs > 0.5).long().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    label_map = checkpoint.get("labels", test_ds.label_to_index)
    inv_label = {v: k for k, v in label_map.items()}
    tumor_label = None
    for idx, name in inv_label.items():
        if "tumor" in name.lower() and "no" not in name.lower():
            tumor_label = idx
            break
    if tumor_label is None:
        tumor_label = 1

    other_labels = [idx for idx in sorted(inv_label) if idx != tumor_label]
    no_tumor_label = other_labels[0] if other_labels else (0 if tumor_label != 0 else 1)
    ordered_labels = [no_tumor_label, tumor_label]
    ordered_names = [inv_label.get(idx, str(idx)) for idx in ordered_labels]

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, pos_label=tumor_label, zero_division=0)
    recall = recall_score(all_labels, all_preds, pos_label=tumor_label, zero_division=0)
    f1 = f1_score(all_labels, all_preds, pos_label=tumor_label, zero_division=0)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds, labels=ordered_labels)

    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    print("Stage 1 Evaluation")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (Tumor): {precision:.4f}")
    print(f"Recall/Sensitivity (Tumor): {recall:.4f}")
    print(f"Specificity (No Tumor): {specificity:.4f}")
    print(f"F1 Score (Tumor): {f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print("Per-class Summary:")
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=ordered_labels,
            target_names=ordered_names,
            zero_division=0,
        )
    )
    print(f"Confusion Matrix label order (rows=true, cols=pred): {ordered_names}")
    print("Confusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()
