"""
transforms.py – Augmentation and preprocessing transforms for paired images.

Provides:
    - get_base_transform(): ToTensor + optional normalization.
    - get_train_pair_transform(patch_size): Synchronized random crop + flip for pairs.
"""

import random
from typing import Tuple

from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Base transform (applied independently to each image)
# ---------------------------------------------------------------------------

def get_base_transform() -> T.Compose:
    """Convert PIL image to tensor in [0, 1] range."""
    return T.Compose([
        T.ToTensor(),  # [0, 255] -> [0.0, 1.0], HWC -> CHW
    ])


# ---------------------------------------------------------------------------
# Paired transform (applied jointly so crops / flips are consistent)
# ---------------------------------------------------------------------------

class PairedRandomCropAndFlip:
    """Apply the same random crop, horizontal flip, and rotation to both images."""

    def __init__(self, patch_size: int = 256):
        self.patch_size = patch_size

    def __call__(
        self, low: Image.Image, high: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        # --- Random Crop (same coordinates applied to both low and high images) ---
        w, h = low.size
        ps = self.patch_size

        if w >= ps and h >= ps:
            i = random.randint(0, h - ps)  # Top row offset
            j = random.randint(0, w - ps)  # Left column offset
            low = TF.crop(low, i, j, ps, ps)
            high = TF.crop(high, i, j, ps, ps)
        else:
            # Fallback: resize smaller images up to the required patch_size
            low = TF.resize(low, (ps, ps))
            high = TF.resize(high, (ps, ps))

        # --- Synchronized Random Horizontal Flip (p = 0.5) ---
        if random.random() > 0.5:
            low = TF.hflip(low)
            high = TF.hflip(high)

        # --- Synchronized Random Vertical Flip (p = 0.5) ---
        if random.random() > 0.5:
            low = TF.vflip(low)
            high = TF.vflip(high)

        # --- Synchronized Orthogonal 90°/180°/270° Rotation (p = 0.5) ---
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])
            low = TF.rotate(low, angle)
            high = TF.rotate(high, angle)

        return low, high


def get_train_pair_transform(patch_size: int = 256) -> PairedRandomCropAndFlip:
    """Return the joint pair transform for training."""
    return PairedRandomCropAndFlip(patch_size)


# ---------------------------------------------------------------------------
# Test-time transform (resize to fixed size if needed, no augmentation)
# ---------------------------------------------------------------------------

class PairedResize:
    """Resize both images to a fixed size (for consistent batching at test time)."""

    def __init__(self, size: Tuple[int, int] = (400, 600)):
        self.size = size

    def __call__(
        self, low: Image.Image, high: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        low = TF.resize(low, self.size)
        high = TF.resize(high, self.size)
        return low, high

