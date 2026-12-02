"""
Image transforms.

Training transforms add random geometric and photometric variation so the network sees a
different version of each image every epoch (reduces over-fitting, helps rare classes).
Validation / test / inference use ONLY deterministic resize + normalisation, so that
reported metrics are not affected by randomness.
"""
import sys
from pathlib import Path

import torch
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def get_train_transforms(img_size: int = config.IMG_SIZE) -> T.Compose:
    return T.Compose([
        # random crop + resize => random zoom (scale 0.75-1.0 of the area)
        T.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),          # dermoscopy has no canonical "up"
        T.RandomRotation(degrees=30),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        T.ToTensor(),
        T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def get_eval_transforms(img_size: int = config.IMG_SIZE) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def denormalize(tensor: torch.Tensor):
    """Undo ImageNet normalisation. tensor: (3,H,W) -> numpy uint8 (H,W,3)."""
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
