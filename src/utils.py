import random
from typing import Tuple

import numpy as np
import torch
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    base = [
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        base.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
        ])
    base.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(base)


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def sigmoid_confidence(logit: torch.Tensor) -> float:
    return torch.sigmoid(logit).item()


def softmax_confidence(logits: torch.Tensor) -> Tuple[int, float]:
    probs = torch.softmax(logits, dim=0)
    conf, idx = probs.max(dim=0)
    return idx.item(), conf.item()
