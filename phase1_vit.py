# phase1_vit.py
import torch # type: ignore
from torchvision import datasets, transforms # type: ignore
from torch.utils.data import DataLoader # type: ignore
import timm # type: ignore
import torch.nn as nn # type: ignore

# -----------------------------
# 1. TRANSFORMS (Resizing for ViT)
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -----------------------------
# 2. LOAD DATASET
# -----------------------------
dataset_path = "dataset"
dataset = datasets.ImageFolder(dataset_path, transform=transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# Print classes
print("Detected Classes:", dataset.classes)
if any(c.lower() in {"no_tumor", "notumor", "no-tumor"} for c in dataset.classes):
    raise SystemExit(
        "This legacy script expects only 3 tumor classes. "
        "Use the manifest-based pipeline in src/ for datasets that include no_tumor."
    )

# -----------------------------
# 3. LOAD ViT MODEL
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model('vit_tiny_patch16_224', pretrained=True)
model.head = nn.Linear(model.head.in_features, 3)   # 3 tumor classes
model = model.to(device)
model.eval()  # Set to evaluation mode

# -----------------------------
# 4. EXTRACT FEATURES FOR THE ENTIRE DATASET
# -----------------------------
all_features = []
all_labels = []

with torch.no_grad():
    for images, labels in dataloader:
        images = images.to(device)
        features = model.forward_features(images)  # Extract ViT features
        all_features.append(features.cpu())
        all_labels.append(labels)

all_features = torch.cat(all_features)
all_labels = torch.cat(all_labels)

# -----------------------------
# 5. SAVE FEATURES AND LABELS
# -----------------------------
torch.save({'features': all_features, 'labels': all_labels}, 'vit_features_all.pt')
print("All features extracted and saved successfully!")
print("Features shape:", all_features.shape)
print("Labels shape  :", all_labels.shape)