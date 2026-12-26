"""CPU-heavy MRI preprocessing for Stage 8: canonical crop plus non-local-means denoising.

Kept torch-free so spawned ring-buffer workers can use it without loading CUDA libraries. The
original step costs ~0.6 ms/image, so one worker nearly always feeds the GPU and the Auto-Tuner
never has a real choice to make. Denoising is a genuine MRI step with a tunable cost.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.preprocess import brain_contour_crop_rgb, decode_jpeg_bytes_to_rgb, normalize_rgb_to_chw

# level -> (templateWindowSize, searchWindowSize) for cv2.fastNlMeansDenoising
DENOISE_LEVELS: dict[str, tuple[int, int]] = {"denoise_light": (3, 7), "denoise_heavy": (5, 11), "denoise_medium": (3, 11)}


def preprocess_with_denoise(path_str: str, level: str) -> np.ndarray:
    template, search = DENOISE_LEVELS[level]
    rgb = brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(Path(path_str).read_bytes()))
    gray = cv2.fastNlMeansDenoising(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, 10, template, search)
    return normalize_rgb_to_chw(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


def denoise_checksum(args: tuple[str, str]) -> float:
    return float(preprocess_with_denoise(*args).sum(dtype=np.float64))
