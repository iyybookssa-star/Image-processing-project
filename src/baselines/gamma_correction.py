"""
gamma_correction.py – Gamma-based brightness adjustment for low-light images.

    output = 255 * (input / 255) ^ gamma

A gamma value < 1 brightens the image; > 1 darkens it.
"""

import numpy as np
import cv2


class GammaCorrection:
    """Apply power-law (gamma) transform to brighten low-light images."""

    def __init__(self, gamma: float = 0.4):
        """
        Args:
            gamma: Power-law exponent. Default 0.4 (brightening).
        """
        if gamma <= 0:
            raise ValueError("Gamma must be positive.")
        self.gamma = gamma
        # Pre-compute look-up table for speed
        self._lut = self._build_lut(gamma)

    @staticmethod
    def _build_lut(gamma: float) -> np.ndarray:
        # output = 255 * (input / 255) ^ gamma  -> gamma < 1 brightens
        table = np.array(
            [np.clip((i / 255.0) ** gamma * 255.0, 0, 255) for i in range(256)],
            dtype=np.uint8,
        )
        return table

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance an image using gamma correction (supports uint8 and float32).

        Args:
            image: Image array of shape (H, W, 3).

        Returns:
            Enhanced image with the same dtype and value range as input.
        """
        # Convert float [0, 1] inputs to uint8 for fast OpenCV LUT lookup
        is_float = np.issubdtype(image.dtype, np.floating)
        img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8) if is_float else image
        # Map every pixel intensity through the pre-computed 256-entry power-law table
        res = cv2.LUT(img_u8, self._lut)
        return res.astype(np.float32) / 255.0 if is_float else res

    def enhance_sweep(
        self, image: np.ndarray, gamma_values: list
    ) -> dict:
        """
        Run multiple gamma values and return a dict of {gamma: enhanced_image}.
        Useful for hyperparameter tuning.
        """
        results = {}
        for g in gamma_values:
            lut = self._build_lut(g)
            results[g] = cv2.LUT(image, lut)
        return results

