"""
clahe.py – Contrast Limited Adaptive Histogram Equalization for low-light images.

CLAHE divides the image into small tiles, applies histogram equalization locally
within each tile, and uses bilinear interpolation to stitch the tiles together.
The clip limit prevents over-amplification of noise.
"""

import numpy as np
import cv2
from typing import Tuple


class CLAHEEnhancer:
    """Enhance low-light images using CLAHE on the luminance channel."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
    ):
        """
        Args:
            clip_limit: Contrast limit for redistribution. Higher = more contrast.
            tile_grid_size: Number of tiles in (rows, cols) for local equalization.
        """
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=tile_grid_size
        )

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE to the luminance channel (supports uint8 and float32).

        Args:
            image: Image of shape (H, W, 3).

        Returns:
            Enhanced image with the same dtype and value range as input.
        """
        # Convert float [0, 1] inputs to uint8 for OpenCV LAB conversion
        is_float = np.issubdtype(image.dtype, np.floating)
        img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8) if is_float else image

        # Apply CLAHE only to the perceptual lightness (L) channel in LAB space
        lab = cv2.cvtColor(img_u8, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        res = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return res.astype(np.float32) / 255.0 if is_float else res

    def enhance_sweep(
        self, image: np.ndarray, clip_values: list
    ) -> dict:
        """
        Run CLAHE with multiple clip limits and return {clip_limit: enhanced_image}.
        """
        results = {}
        for cl in clip_values:
            clahe = cv2.createCLAHE(
                clipLimit=cl, tileGridSize=self.tile_grid_size
            )
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            results[cl] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return results

