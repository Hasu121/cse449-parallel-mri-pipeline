"""CPU-heavy MRI preprocessing for Stage 8: canonical crop plus non-local-means denoising.

Kept torch-free so spawned ring-buffer workers can use it without loading CUDA libraries. The
original step costs ~0.6 ms/image, so one worker nearly always feeds the GPU and the Auto-Tuner
never has a real choice to make. Denoising is a genuine MRI step with a tunable cost.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.preprocess import brain_contour_crop_rgb, decode_jpeg_bytes_to_rgb, normalize_rgb_to_chw

# level -> (templateWindowSize, searchWindowSize) for cv2.fastNlMeansDenoising
DENOISE_LEVELS: dict[str, tuple[int, int]] = {"denoise_light": (3, 7), "denoise_heavy": (5, 11), "denoise_medium": (3, 11)}


IGPU_SUFFIX = "@igpu"  # "denoise_heavy@igpu" runs the denoising step on an OpenCL device
OCL_VENDOR_ENV = "CSE449_OCL_VENDOR"  # expected device vendor; the default is Intel
_ocl_checked = False
# OpenCV reads OPENCV_OPENCL_DEVICE once, when cv2 loads, and otherwise picks the NVIDIA GPU. Set it
# before importing this module (see bench/stage11_igpu.py); opencl_device_name() checks the result.


def opencl_device_name() -> str:
    """Name of the OpenCL device in use; raises if it is not the vendor that was asked for."""
    global _ocl_checked
    vendor = os.environ.get(OCL_VENDOR_ENV, "Intel")
    cv2.ocl.setUseOpenCL(True)
    name = cv2.ocl.Device.getDefault().name() if cv2.ocl.useOpenCL() else ""
    vendor_name = cv2.ocl.Device.getDefault().vendorName() if name else ""
    if vendor.lower() not in f"{name} {vendor_name}".lower():
        raise RuntimeError(f"OpenCL device is {name or 'missing'!r}, expected {vendor}")
    _ocl_checked = True
    return name


def _denoise(gray: np.ndarray, template: int, search: int, igpu: bool) -> np.ndarray:
    if not igpu:
        return cv2.fastNlMeansDenoising(gray, None, 10, template, search)
    if not _ocl_checked:
        opencl_device_name()
    return cv2.fastNlMeansDenoising(cv2.UMat(gray), None, 10, template, search).get()


def preprocess_with_denoise(path_str: str, level: str) -> np.ndarray:
    igpu = level.endswith(IGPU_SUFFIX)
    template, search = DENOISE_LEVELS[level.removesuffix(IGPU_SUFFIX)]
    rgb = brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(Path(path_str).read_bytes()))
    gray = _denoise(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), template, search, igpu)
    return normalize_rgb_to_chw(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


def denoise_checksum(args: tuple[str, str]) -> float:
    return float(preprocess_with_denoise(*args).sum(dtype=np.float64))
