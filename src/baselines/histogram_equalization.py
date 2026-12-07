"""
histogram_equalization.py – Global histogram equalization for low-light images.

Converts to YUV colour space and equalizes only the Y (luminance) channel
to avoid colour distortion.
"""

import numpy as np
import cv2


class HistogramEqualization:
    """Enhance low-light images with global histogram equalization."""

    def __init__(self, color_space: str = "yuv"):
        """
        Args:
            color_space: Colour space for luminance extraction.
                         "yuv" – equalize Y channel (default).
                         "hsv" – equalize V channel.
        """
        self.color_space = color_space.lower()
        if self.color_space not in ("yuv", "hsv"):
            raise ValueError(f"Unsupported colour space: {color_space}")

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Apply global histogram equalization (supports uint8 and float32).

        Args:
            image: Image of shape (H, W, 3).

        Returns:
            Enhanced image with the same dtype and value range as input.
        """
        # Convert float [0, 1] inputs to uint8 before OpenCV color conversion
        is_float = np.issubdtype(image.dtype, np.floating)
        img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8) if is_float else image

        # Equalize only the luminance channel so hue and chrominance stay natural
        if self.color_space == "yuv":
            converted = cv2.cvtColor(img_u8, cv2.COLOR_BGR2YUV)
            converted[:, :, 0] = cv2.equalizeHist(converted[:, :, 0])  # Y = luminance
            res = cv2.cvtColor(converted, cv2.COLOR_YUV2BGR)
        else:  # hsv
            converted = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)
            converted[:, :, 2] = cv2.equalizeHist(converted[:, :, 2])  # V = value/brightness
            res = cv2.cvtColor(converted, cv2.COLOR_HSV2BGR)

        return res.astype(np.float32) / 255.0 if is_float else res

