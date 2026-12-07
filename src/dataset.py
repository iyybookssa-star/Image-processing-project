"""
dataset.py – PyTorch Dataset and DataLoader for paired low-light / normal-light images.

Supports the LOL dataset layout:
    data/raw/lol_dataset/our485/
        low/   -> low-light input images
        high/  -> ground-truth normal-light images
"""

import os
import glob
from typing import Tuple, Optional, Callable

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class LOLDataset(Dataset):
    """Paired low-light / normal-light image dataset (LOL format)."""

    VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        pair_transform: Optional[Callable] = None,
    ):
        """
        Args:
            root_dir: Path containing ``low/`` and ``high/`` subdirectories.
            transform: Independent transform applied to both images (e.g. ToTensor).
            pair_transform: Joint transform applied to the (low, high) pair together
                            so that random crops / flips stay consistent.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.pair_transform = pair_transform

        low_dir = os.path.join(root_dir, "low")
        high_dir = os.path.join(root_dir, "high")

        if not os.path.isdir(low_dir) or not os.path.isdir(high_dir):
            raise FileNotFoundError(
                f"Expected 'low/' and 'high/' subdirectories inside {root_dir}"
            )

        # Collect and sort filenames so pairs are aligned by name
        self.low_paths = sorted(
            [
                p
                for p in glob.glob(os.path.join(low_dir, "*"))
                if os.path.splitext(p)[1].lower() in self.VALID_EXTENSIONS
            ]
        )
        self.high_paths = sorted(
            [
                p
                for p in glob.glob(os.path.join(high_dir, "*"))
                if os.path.splitext(p)[1].lower() in self.VALID_EXTENSIONS
            ]
        )

        if len(self.low_paths) != len(self.high_paths):
            raise ValueError(
                f"Mismatch: {len(self.low_paths)} low images vs "
                f"{len(self.high_paths)} high images in {root_dir}"
            )

        if len(self.low_paths) == 0:
            raise FileNotFoundError(f"No images found in {low_dir}")

    def __len__(self) -> int:
        return len(self.low_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        low_img = Image.open(self.low_paths[idx]).convert("RGB")
        high_img = Image.open(self.high_paths[idx]).convert("RGB")

        # Joint transform (random crop, flip) keeps the pair consistent
        if self.pair_transform is not None:
            low_img, high_img = self.pair_transform(low_img, high_img)

        # Independent transform (ToTensor, Normalize)
        if self.transform is not None:
            low_img = self.transform(low_img)
            high_img = self.transform(high_img)

        filename = os.path.basename(self.low_paths[idx])
        return low_img, high_img, filename


class UnpairedDataset(Dataset):
    """Single-directory dataset for generalization testing (no ground truth)."""

    VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    def __init__(self, image_dir: str, transform: Optional[Callable] = None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = sorted(
            [
                p
                for p in glob.glob(os.path.join(image_dir, "*"))
                if os.path.splitext(p)[1].lower() in self.VALID_EXTENSIONS
            ]
        )
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in {image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        filename = os.path.basename(self.image_paths[idx])
        return img, filename


# ---------------------------------------------------------------------------
# Helper: build DataLoaders from config
# ---------------------------------------------------------------------------

def build_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and test DataLoaders from a config dict.

    Returns:
        (train_loader, test_loader)
    """
    from src.transforms import get_train_pair_transform, get_base_transform

    data_cfg = config["data"]

    train_dataset = LOLDataset(
        root_dir=data_cfg["train_dir"],
        transform=get_base_transform(),
        pair_transform=get_train_pair_transform(data_cfg.get("patch_size", 256)),
    )

    test_dataset = LOLDataset(
        root_dir=data_cfg["test_dir"],
        transform=get_base_transform(),
        pair_transform=None,  # No random augmentations at test time
    )

    # Pin memory only when a CUDA GPU is available; default to 0 workers on Windows
    # to prevent PyTorch DataLoader multiprocessing issues.
    use_pin = torch.cuda.is_available()
    default_workers = 0 if os.name == "nt" else 2
    workers = data_cfg.get("num_workers", default_workers)

    # Training loader: shuffled mini-batches of augmented 256x256 patches
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 8),
        shuffle=True,
        num_workers=workers,
        pin_memory=use_pin,
        drop_last=True,
    )

    # Test loader: batch_size=1 so full-resolution images of any size can be evaluated
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_pin,
    )

    return train_loader, test_loader

