"""Pretrained backbones with a new 10-class classification head."""

import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES

SUPPORTED_ARCHS = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


def build_model(arch: str = "resnet18", num_classes: int = NUM_CLASSES,
                pretrained: bool = True) -> nn.Module:
    """Load an ImageNet-pretrained model and replace its last layer.

    The pretrained layers already know generic visual features (edges,
    textures, shapes); only the final layer is replaced so that the network
    outputs 10 animal classes instead of 1000 ImageNet classes.
    """
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch {arch!r}; choose from {SUPPORTED_ARCHS}")
    return model
