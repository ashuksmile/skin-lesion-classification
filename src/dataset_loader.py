"""PyTorch Dataset / DataLoader construction."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.augmentation import get_eval_transforms, get_train_transforms  # noqa: E402
from src.data_preprocessing import load_splits  # noqa: E402


class SkinLesionDataset(Dataset):
    """Returns (image_tensor, label) for each row of a split DataFrame (needs `path`, `label`)."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])


def default_num_workers() -> int:
    # Windows + multiprocessing workers is slow/fragile for notebooks and VS Code runs
    return 0 if os.name == "nt" else min(4, os.cpu_count() or 1)


def make_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Oversample rare classes: each sample's weight = 1 / (count of its class)."""
    counts = train_df["label"].value_counts()
    sample_w = train_df["label"].map(lambda l: 1.0 / counts[l]).values
    return WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                 num_samples=len(train_df), replacement=True)


def get_dataloaders(batch_size: int = config.BATCH_SIZE,
                    img_size: int = config.IMG_SIZE,
                    num_workers: int | None = None,
                    use_sampler: bool = False):
    """Build train/val/test loaders from the CSV splits written by data_preprocessing."""
    train_df, val_df, test_df = load_splits()
    num_workers = default_num_workers() if num_workers is None else num_workers
    pin = torch.cuda.is_available()

    train_ds = SkinLesionDataset(train_df, get_train_transforms(img_size))
    val_ds = SkinLesionDataset(val_df, get_eval_transforms(img_size))
    test_ds = SkinLesionDataset(test_df, get_eval_transforms(img_size))

    sampler = make_weighted_sampler(train_df) if use_sampler else None
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=num_workers, pin_memory=pin,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, train_df
