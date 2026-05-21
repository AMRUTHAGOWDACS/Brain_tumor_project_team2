# phase3_train_classifier.py
import argparse
import random
from typing import List

import numpy as np  # type: ignore
import torch  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
import torch.nn as nn  # type: ignore
import torch.optim as optim  # type: ignore
from torch.utils.data import TensorDataset, DataLoader  # type: ignore

# -----------------------------
# 0. REPRODUCIBILITY
# -----------------------------
base_seed = 42

parser = argparse.ArgumentParser(description="Train feature classifier (ensemble supported)")
parser.add_argument("--ensemble", type=int, default=1, help="Number of models to ensemble")
parser.add_argument("--epochs", type=int, default=400, help="Max epochs per model (early stopping applies)")
parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
parser.add_argument("--fast", action="store_true", help="Enable faster training (less deterministic)")
args = parser.parse_args()

if args.fast:
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
else:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -----------------------------
# 1. LOAD SAVED FEATURES
# -----------------------------
# Expected: features [num_samples, 197, 192], labels [num_samples]
data = torch.load('vit_features_all.pt')
features = data['features']
labels = data['labels']

# Use CLS token and mean-pooled token features: [num_samples, 384]
cls_token = features[:, 0, :]
mean_token = features.mean(dim=1)
features = torch.cat([cls_token, mean_token], dim=1)

# -----------------------------
# 2. SPLIT INTO TRAIN AND VALIDATION
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=base_seed,
    stratify=labels
)

print("X_train shape:", X_train.shape)
print("X_val shape  :", X_val.shape)

# -----------------------------
# 3. NORMALIZE FEATURES (TRAIN STATS ONLY)
# -----------------------------
train_mean = X_train.mean(dim=0, keepdim=True)
train_std = X_train.std(dim=0, keepdim=True)
train_std = torch.clamp(train_std, min=1e-6)

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std

# -----------------------------
# 4. DATALOADERS
# -----------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

batch_size = 32
batch_size = args.batch_size
if args.fast:
    batch_size = max(batch_size, 128)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    pin_memory=(device.type == "cuda"),
)

val_dataset = TensorDataset(X_val, y_val)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    pin_memory=(device.type == "cuda"),
)

# -----------------------------
# 5. CLASSIFIER MODEL
# -----------------------------
class FeatureClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.fc(x)

input_dim = X_train.shape[1]
num_classes = 3
model = FeatureClassifier(input_dim, num_classes).to(device)

# -----------------------------
# 6. TRAINING SETUP + ENSEMBLE
# -----------------------------
epochs = args.epochs
patience = args.patience

class_counts = torch.bincount(y_train)
class_weights = 1.0 / torch.clamp(class_counts.float(), min=1.0)
class_weights = class_weights / class_weights.sum() * len(class_counts)
class_weights = class_weights.to(device)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_one(seed: int, idx: int) -> float:
    set_seed(seed)
    model = FeatureClassifier(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    use_amp = args.fast and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(xb)
                loss = criterion(outputs, yb)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(xb)
                    loss = criterion(outputs, yb)
                val_loss += loss.item() * xb.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        val_loss /= len(val_loader.dataset)
        val_acc = correct / total

        scheduler.step(val_acc)

        print(
            f"[Model {idx}] Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"vit_feature_classifier_best_{idx}.pth")

        if (epoch + 1) - best_epoch >= patience:
            print(f"[Model {idx}] Early stopping at epoch {epoch+1}. Best epoch: {best_epoch}")
            break

    print(f"[Model {idx}] Best Val Acc: {best_val_acc:.4f} at epoch {best_epoch}")
    return best_val_acc

def evaluate_ensemble(model_paths: List[str]) -> float:
    models = []
    for path in model_paths:
        m = FeatureClassifier(input_dim, num_classes).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        models.append(m)

    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits_sum = None
            for m in models:
                logits = m(xb)
                logits_sum = logits if logits_sum is None else logits_sum + logits
            preds = logits_sum.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return correct / total

best_scores = []
model_paths = []
for i in range(args.ensemble):
    seed = base_seed + i * 17
    best_scores.append(train_one(seed, i + 1))
    model_paths.append(f"vit_feature_classifier_best_{i+1}.pth")

if args.ensemble > 1:
    ens_acc = evaluate_ensemble(model_paths)
    print(f"Ensemble Val Acc ({args.ensemble} models): {ens_acc:.4f}")
else:
    print(f"Single model best val acc: {best_scores[0]:.4f}")
