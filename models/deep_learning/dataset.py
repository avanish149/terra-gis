"""
models/deep_learning/dataset.py

PyTorch Dataset and DataLoader factory for U-Net segmentation training.
Supports on-the-fly augmentation using torchvision transforms.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import random


class LULCPatchDataset(Dataset):
    """
    Loads pre-extracted image patches and label patches stored as .npy files.

    Directory layout expected:
        patches_dir/
            images/   patch_0000.npy  ...  # (C, H, W) float32
            labels/   patch_0000.npy  ...  # (H, W)    int64

    Parameters
    ----------
    patches_dir : root directory with images/ and labels/ sub-dirs
    augment     : apply random horizontal/vertical flips and 90° rotations
    """

    def __init__(self, patches_dir: str | Path, augment: bool = False):
        self.patches_dir = Path(patches_dir)
        self.augment     = augment
        self.img_paths   = sorted((self.patches_dir / "images").glob("*.npy"))
        self.lbl_paths   = sorted((self.patches_dir / "labels").glob("*.npy"))

        if len(self.img_paths) != len(self.lbl_paths):
            raise ValueError(
                f"Mismatch: {len(self.img_paths)} images vs {len(self.lbl_paths)} labels"
            )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = np.load(self.img_paths[idx]).astype(np.float32)   # (C, H, W)
        label = np.load(self.lbl_paths[idx]).astype(np.int64)     # (H, W)

        # Replace NaN with 0 (nodata pixels)
        image = np.nan_to_num(image, nan=0.0)

        img_t = torch.from_numpy(image)   # (C, H, W)
        lbl_t = torch.from_numpy(label)   # (H, W)

        if self.augment:
            img_t, lbl_t = self._augment(img_t, lbl_t)

        return img_t, lbl_t

    # ------------------------------------------------------------------
    @staticmethod
    def _augment(
        img: torch.Tensor, lbl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Random horizontal flip, vertical flip, and 90° rotation."""
        if random.random() > 0.5:
            img = TF.hflip(img)
            lbl = TF.hflip(lbl.unsqueeze(0)).squeeze(0)

        if random.random() > 0.5:
            img = TF.vflip(img)
            lbl = TF.vflip(lbl.unsqueeze(0)).squeeze(0)

        k = random.choice([0, 1, 2, 3])
        if k > 0:
            img = torch.rot90(img, k, dims=[1, 2])
            lbl = torch.rot90(lbl, k, dims=[0, 1])

        return img, lbl


# ---------------------------------------------------------------------------
# Save / load patch arrays
# ---------------------------------------------------------------------------

def save_patches(
    patches: np.ndarray,    # (N, C, H, W)
    labels:  np.ndarray,    # (N, H, W)
    out_dir: str | Path,
    split:   str = "train",
) -> None:
    """Save individual patch .npy files to out_dir/{split}/images|labels/."""
    base = Path(out_dir) / split
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "labels").mkdir(parents=True, exist_ok=True)

    for i, (img, lbl) in enumerate(zip(patches, labels)):
        np.save(base / "images" / f"patch_{i:06d}.npy", img)
        np.save(base / "labels" / f"patch_{i:06d}.npy", lbl)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    patches_dir: str | Path,
    batch_size: int = 8,
    num_workers: int = 4,
) -> dict[str, DataLoader]:
    """
    Build train, val, and test DataLoaders from a patches directory.

    Expected structure:
        patches_dir/
            train/ images/ labels/
            val/   images/ labels/
            test/  images/ labels/

    Returns
    -------
    dict with keys 'train', 'val', 'test'
    """
    patches_dir = Path(patches_dir)
    loaders: dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        split_dir = patches_dir / split
        if not split_dir.exists():
            continue
        augment = split == "train"
        ds = LULCPatchDataset(split_dir, augment=augment)
        loaders[split] = DataLoader(
            ds,
            batch_size  = batch_size,
            shuffle     = (split == "train"),
            num_workers = num_workers,
            pin_memory  = torch.cuda.is_available(),
            drop_last   = (split == "train"),
        )

    return loaders
