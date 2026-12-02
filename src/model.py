"""
Model definitions: a Custom CNN baseline and transfer-learning ResNet50 / EfficientNet-B0.

Architecture notes
------------------
Custom CNN : 4 blocks of [Conv3x3-BN-ReLU, Conv3x3-BN-ReLU, MaxPool2] with 32/64/128/256
             channels -> global average pooling -> 2-layer classifier. Trained from scratch.
ResNet50   : 50-layer residual network (He et al., 2016). Skip connections let gradients flow
             through very deep stacks. ImageNet-pretrained; the final FC layer is replaced.
EfficientNetB0 : compound-scaled mobile inverted-bottleneck network (Tan & Le, 2019) with
             squeeze-and-excitation. ImageNet-pretrained; the classifier is replaced.

Transfer learning is two-stage (see train.py): (1) freeze the pretrained backbone and train only
the new head, (2) unfreeze everything and fine-tune with a small learning rate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = config.DROPOUT):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        blocks = []
        for i in range(4):
            blocks.append(nn.Sequential(
                nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                nn.BatchNorm2d(chans[i + 1]),
                nn.ReLU(),
                nn.Conv2d(chans[i + 1], chans[i + 1], 3, padding=1, bias=False),
                nn.BatchNorm2d(chans[i + 1]),
                nn.ReLU(),               # index 5 -> used as Grad-CAM target layer
                nn.MaxPool2d(2),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.blocks(x)))


def _disable_inplace(model: nn.Module) -> None:
    """In-place activations can break gradient hooks used by Grad-CAM; switch them off."""
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = False


def build_model(name: str, num_classes: int = config.NUM_CLASSES,
                pretrained: bool = True, dropout: float = config.DROPOUT) -> nn.Module:
    name = name.lower()
    if name == "custom_cnn":
        model = CustomCNN(num_classes, dropout)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout, inplace=False), nn.Linear(in_f, num_classes))
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {config.MODEL_NAMES}")
    _disable_inplace(model)
    return model


def head_parameters(model: nn.Module, name: str):
    if name == "resnet50":
        return list(model.fc.parameters())
    if name == "efficientnet_b0":
        return list(model.classifier.parameters())
    return list(model.parameters())


def freeze_backbone(model: nn.Module, name: str, freeze: bool) -> None:
    """freeze=True  -> only the classification head is trainable (transfer-learning stage 1).
       freeze=False -> every parameter is trainable (stage 2: fine-tuning)."""
    for p in model.parameters():
        p.requires_grad = not freeze
    if freeze:
        for p in head_parameters(model, name):
            p.requires_grad = True


def get_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional feature map: the layer Grad-CAM explains."""
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    if name == "custom_cnn":
        return model.blocks[-1][5]
    raise ValueError(name)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


# --------------------------------------------------------------------------- #
# Checkpoint helpers
# --------------------------------------------------------------------------- #
def save_checkpoint(path: Path, model: nn.Module, name: str, **extra) -> None:
    torch.save({"model_state": model.state_dict(), "model_name": name,
                "classes": config.CLASSES, "img_size": config.IMG_SIZE, **extra}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu"):
    """Returns (model in eval mode, metadata dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, meta
