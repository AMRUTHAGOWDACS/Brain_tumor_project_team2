from typing import Tuple

import timm
import torch
import torch.nn as nn


def build_vit_classifier(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    model = timm.create_model(model_name, pretrained=pretrained)
    if hasattr(model, "head"):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    elif hasattr(model, "classifier"):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("Unknown model head for ViT")
    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "head" in name or "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)


def get_device(prefer: str = "mps") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def logits_to_confidence(logits: torch.Tensor) -> Tuple[int, float]:
    probs = torch.softmax(logits, dim=1)
    conf, idx = probs.max(dim=1)
    return idx.item(), conf.item()
