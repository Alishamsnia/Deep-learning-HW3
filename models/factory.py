"""Model builders and feature-layer helpers for pretrained vision backbones."""

from __future__ import annotations

from typing import Callable

import torch.nn as nn
from torchvision import models


def build_model(architecture: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """Build a torchvision model adapted to CIFAR-10 classification."""

    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


def get_gradcam_layer(model: nn.Module) -> nn.Module:
    """Return the last convolutional block used for Grad-CAM."""

    if hasattr(model, "layer4"):
        return model.layer4[-1]
    if hasattr(model, "features"):
        return model.features[-1]
    raise ValueError(f"Unsupported model type for Grad-CAM: {model.__class__.__name__}")


def get_feature_layer(model: nn.Module) -> nn.Module:
    """Return the module used to collect penultimate embeddings."""

    return get_gradcam_layer(model)


def model_family_name(model: nn.Module) -> str:
    """Return a stable family name for reporting and dispatch."""

    if hasattr(model, "fc") and hasattr(model, "layer4"):
        return model.__class__.__name__.lower()
    if hasattr(model, "classifier") and hasattr(model, "features"):
        return "mobilenet_v2"
    return model.__class__.__name__.lower()


def has_pretrained_weights(architecture: str) -> bool:
    """Return whether the selected architecture supports torchvision pretrained weights."""

    return architecture in {"resnet18", "resnet34", "mobilenet_v2"}
