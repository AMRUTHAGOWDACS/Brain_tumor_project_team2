import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import TrainConfig, DataConfig, ModelConfig
from data import read_manifest, MRIDataset, extract_groups_labels
from models import build_vit_classifier, freeze_backbone, unfreeze_all, build_optimizer, get_device
from split import stratified_group_split_three
from train_utils import EarlyStopping, run_epoch
from utils import build_transforms, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 (Tumor Type)")
    parser.add_argument("--manifest", type=Path, default=DataConfig().stage2_manifest)
    parser.add_argument("--model-out", type=Path, default=Path("models/stage2_vit.pth"))
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for quick runs")
    parser.add_argument("--target-acc", type=float, default=None, help="Stop when val acc reaches this value")
    parser.add_argument("--num-workers", type=int, default=None, help="Override num_workers")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights download")
    parser.add_argument("--balanced", action="store_true", help="Use balanced sampling for training")
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="Enable focal loss with gamma > 0")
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

    train_ds = MRIDataset(train_rows, transform=build_transforms(cfg.image_size, train=True))
    val_ds = MRIDataset(val_rows, transform=build_transforms(cfg.image_size, train=False))
    test_ds = MRIDataset(test_rows, transform=build_transforms(cfg.image_size, train=False))

    if len(train_ds.label_to_index) != 3:
        raise ValueError("Stage 2 requires exactly 3 classes (glioma, meningioma, pituitary)")

    device = get_device()

    # Class-weighted loss to mitigate imbalance
    label_counts = {label: 0 for label in train_ds.label_to_index}
    for row in train_rows:
        label_counts[row.label] += 1
    class_weights = torch.tensor(
        [1.0 / max(label_counts[label], 1) for label in train_ds.label_to_index],
        dtype=torch.float32,
    )
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    class_weights = class_weights.to(device)

    num_workers = cfg.num_workers if args.num_workers is None else args.num_workers
    sampler = None
    if args.balanced:
        sample_weights = [1.0 / max(label_counts[row.label], 1) for row in train_rows]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers)

    model_cfg = ModelConfig()
    pretrained = model_cfg.pretrained and not args.no_pretrained
    model = build_vit_classifier(model_cfg.vit_name, num_classes=3, pretrained=pretrained)
    model.to(device)

    if args.focal_gamma > 0:
        def focal_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce = torch.nn.functional.cross_entropy(logits, targets, weight=class_weights, reduction="none")
            pt = torch.exp(-ce)
            loss = ((1 - pt) ** args.focal_gamma) * ce
            return loss.mean()
        criterion = focal_loss
    else:
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    early_stopper = EarlyStopping(patience=cfg.early_stopping_patience)

    best_state = None
    epochs = cfg.epochs if args.epochs is None else args.epochs
    for epoch in range(epochs):
        if epoch == cfg.freeze_epochs:
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=cfg.lr * 0.1,
                weight_decay=cfg.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2
            )

        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f}"
        )

        scheduler.step(val_loss)

        if val_loss < early_stopper.best_loss:
            best_state = {
                "model": model.state_dict(),
                "labels": train_ds.label_to_index,
                "vit_name": model_cfg.vit_name,
            }

        if args.target_acc is not None and val_acc >= args.target_acc:
            print(f"Target val acc reached: {val_acc:.4f} >= {args.target_acc:.4f}. Stopping.")
            if val_loss < early_stopper.best_loss:
                best_state = {
                    "model": model.state_dict(),
                    "labels": train_ds.label_to_index,
                    "vit_name": model_cfg.vit_name,
                }
            break

        if early_stopper.step(val_loss):
            print("Early stopping triggered")
            break

    if best_state is None:
        raise RuntimeError("No model state saved")

    model.load_state_dict(best_state["model"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)
    print(f"Final Test Loss {test_loss:.4f} Acc {test_acc:.4f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.model_out)
    print(f"Saved Stage 2 model to {args.model_out}")


if __name__ == "__main__":
    main()
