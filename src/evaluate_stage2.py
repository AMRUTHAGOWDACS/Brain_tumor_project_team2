import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from config import TrainConfig, DataConfig, ModelConfig
from data import read_manifest, MRIDataset, extract_groups_labels
from models import build_vit_classifier, get_device
from split import stratified_group_split_three
from utils import build_transforms, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 (Tumor Type)")
    parser.add_argument("--manifest", type=Path, default=DataConfig().stage2_manifest)
    parser.add_argument("--model", type=Path, default=Path("models/stage2_vit.pth"))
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
    model = build_vit_classifier(vit_name, num_classes=3, pretrained=False)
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
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    label_map = checkpoint.get("labels", test_ds.label_to_index)
    inv_label = {v: k for k, v in label_map.items()}
    ordered_labels = sorted(inv_label)
    ordered_names = [inv_label.get(idx, str(idx)) for idx in ordered_labels]

    accuracy = accuracy_score(all_labels, all_preds)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        all_labels, all_preds, labels=ordered_labels, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=ordered_labels)

    print("Stage 2 Evaluation")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall: {weighted_recall:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")
    print("Per-class metrics:")
    for idx, name in enumerate(ordered_names):
        print(
            f"- {name}: "
            f"precision={per_precision[idx]:.4f}, "
            f"recall={per_recall[idx]:.4f}, "
            f"f1={per_f1[idx]:.4f}, "
            f"support={int(per_support[idx])}"
        )
    print("Classification Report:")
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
