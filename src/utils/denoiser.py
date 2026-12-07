"""
denoiser.py – Denoising routines for the ablation study.

Used to test: does denoising the low-light image BEFORE enhancement improve results?
Supports bilateral filtering, Gaussian blur, and non-local means denoising.
"""

import numpy as np
import cv2


class Denoiser:
    """Apply various denoising methods to images."""

    # Supported denoising algorithms for pre-enhancement ablation experiments
    METHODS = {"bilateral", "gaussian", "nlm"}

    def __init__(self, method: str = "bilateral", **kwargs):
        """
        Args:
            method: One of "bilateral", "gaussian", "nlm" (non-local means).
            **kwargs: Method-specific parameters.
        """
        # Validate requested method name early to prevent silent fallback
        if method not in self.METHODS:
            raise ValueError(
                f"Unknown denoising method '{method}'. Choose from {self.METHODS}"
            )
        self.method = method
        self.params = kwargs

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to an image (supports both uint8 and float32 [0, 1]).

        Args:
            image: (H, W, 3) image in BGR or RGB.

        Returns:
            Denoised image in the same dtype and range as input.
        """
        # OpenCV denoising filters expect 8-bit unsigned integers [0, 255];
        # convert float [0, 1] inputs temporarily and convert back afterward.
        is_float = np.issubdtype(image.dtype, np.floating)
        if is_float:
            img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        else:
            img_u8 = image

        # Dispatch to the selected denoising filter
        if self.method == "bilateral":
            res = self._bilateral(img_u8)
        elif self.method == "gaussian":
            res = self._gaussian(img_u8)
        elif self.method == "nlm":
            res = self._non_local_means(img_u8)
        else:
            res = img_u8

        # Restore original float32 [0, 1] scale if the caller passed a float image
        if is_float:
            return res.astype(np.float32) / 255.0
        return res

    def _bilateral(self, image: np.ndarray) -> np.ndarray:
        # Edge-preserving filter: smooths flat regions while keeping sharp edges intact
        d = self.params.get("d", 9)                      # Pixel neighborhood diameter
        sigma_color = self.params.get("sigma_color", 75) # Intensity similarity weight
        sigma_space = self.params.get("sigma_space", 75) # Spatial proximity weight
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

    def _gaussian(self, image: np.ndarray) -> np.ndarray:
        # Isotropic low-pass filter: fast noise reduction, slightly blurs fine edges
        kernel_size = self.params.get("kernel_size", 5)  # Must be an odd integer
        sigma = self.params.get("sigma", 1.0)            # Gaussian standard deviation
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

    def _non_local_means(self, image: np.ndarray) -> np.ndarray:
        # Patch-based denoising: averages similar patches across a wider search window
        h = self.params.get("h", 10)                             # Filter strength (luminance & color)
        template_window = self.params.get("template_window", 7)  # Patch size for similarity comparison
        search_window = self.params.get("search_window", 21)     # Area searched for matching patches
        return cv2.fastNlMeansDenoisingColored(
            image, None, h, h, template_window, search_window
        )

