import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import TrainConfig, DataConfig, ModelConfig
from data import read_manifest, MRIDataset, extract_groups_labels
from models import build_vit_classifier, freeze_backbone, unfreeze_all, build_optimizer, get_device
from split import stratified_group_split_three
from train_utils import EarlyStopping, run_epoch_binary
from utils import build_transforms, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 (Tumor vs No Tumor)")
    parser.add_argument("--manifest", type=Path, default=DataConfig().stage1_manifest)
    parser.add_argument("--model-out", type=Path, default=Path("models/stage1_vit.pth"))
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for quick runs")
    parser.add_argument("--num-workers", type=int, default=None, help="Override num_workers")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights download")
    args = parser.parse_args()

    cfg = TrainConfig()
    set_seed(cfg.seed)

    rows = read_manifest(args.manifest)
    labels, groups = extract_groups_labels(rows)
    train_idx, val_idx, test_idx = stratified_group_split_three(labels, groups, seed=cfg.seed)

    train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]
    test_rows = [rows[i] for i in test_idx]
    print(f"Split counts -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}")

    label_set = sorted({row.label for row in rows})
    label_map = None
    if set(label_set) == {"no_tumor", "tumor"}:
        label_map = {"no_tumor": 0, "tumor": 1}

    train_ds = MRIDataset(train_rows, transform=build_transforms(cfg.image_size, train=True), label_to_index=label_map)
    val_ds = MRIDataset(val_rows, transform=build_transforms(cfg.image_size, train=False), label_to_index=label_map)
    test_ds = MRIDataset(test_rows, transform=build_transforms(cfg.image_size, train=False), label_to_index=label_map)

    if len(train_ds.label_to_index) != 2:
        raise ValueError("Stage 1 requires exactly 2 classes (tumor, no_tumor)")

    num_workers = cfg.num_workers if args.num_workers is None else args.num_workers
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers)

    model_cfg = ModelConfig()
    pretrained = model_cfg.pretrained and not args.no_pretrained
    model = build_vit_classifier(model_cfg.vit_name, num_classes=1, pretrained=pretrained)
    device = get_device()
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()

    freeze_backbone(model)
    optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    early_stopper = EarlyStopping(patience=cfg.early_stopping_patience)

    best_state = None
    epochs = cfg.epochs if args.epochs is None else args.epochs
    for epoch in range(epochs):
        if epoch == cfg.freeze_epochs:
            unfreeze_all(model)
            optimizer = build_optimizer(model, lr=cfg.lr * 0.1, weight_decay=cfg.weight_decay)

        train_loss, train_acc = run_epoch_binary(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch_binary(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f}"
        )

        if val_loss < early_stopper.best_loss:
            best_state = {
                "model": model.state_dict(),
                "labels": train_ds.label_to_index,
                "vit_name": model_cfg.vit_name,
            }

        if early_stopper.step(val_loss):
            print("Early stopping triggered")
            break

    if best_state is None:
        raise RuntimeError("No model state saved")

    model.load_state_dict(best_state["model"])
    test_loss, test_acc = run_epoch_binary(model, test_loader, criterion, device)
    print(f"Final Test Loss {test_loss:.4f} Acc {test_acc:.4f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.model_out)
    print(f"Saved Stage 1 model to {args.model_out}")


if __name__ == "__main__":
    main()
