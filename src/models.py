"""Workload Models for CSE 449 Benchmarks: ResNet-50, ViT-B/16, and UNet2D.

Supports:
- Deterministic 4-class Brain Tumor classification (`resnet50`, `vit_b_16`)
- Pure-PyTorch 4-stage encoder-decoder `UNet2D` (`3 -> 64 -> 128 -> 256 -> 512` + bottleneck `1024`
  with skip connections -> `1`-channel `224x224` lesion segmentation mask head)
- True IEEE `FP32` (TF32 disabled for clean SIMT vs. Tensor Core contrast) and `FP16` autocast
- GPU-offloaded `uint8` HWC `(B, 224, 224, 3)` -> normalized CHW tensor preprocessing (`4x` PCIe cut)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

from src.preprocess import CLEAN_TRAIN_MEAN, CLEAN_TRAIN_STD

NUM_CLASSES: int = 4


class _DoubleConv(nn.Module):
    """Two `(3x3 Conv2d -> BatchNorm2d -> ReLU)` layers (standard Ronneberger U-Net block)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet2D(nn.Module):
    """4-stage 2D U-Net (`3 -> 64 -> 128 -> 256 -> 512`, bottleneck `1024`, `1x224x224` mask head)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = _DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = _DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = _DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = _DoubleConv(512, 1024)

        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = _DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = _DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(128, 64)

        self.head = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)               # (B, 64, 224, 224)
        s2 = self.enc2(self.pool1(s1))  # (B, 128, 112, 112)
        s3 = self.enc3(self.pool2(s2))  # (B, 256, 56, 56)
        s4 = self.enc4(self.pool3(s3))  # (B, 512, 28, 28)

        b = self.bottleneck(self.pool4(s4))  # (B, 1024, 14, 14)

        d4 = self.dec4(torch.cat([self.up4(b), s4], dim=1))   # (B, 512, 28, 28)
        d3 = self.dec3(torch.cat([self.up3(d4), s3], dim=1))  # (B, 256, 56, 56)
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))  # (B, 128, 112, 112)
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))  # (B, 64, 224, 224)
        return self.head(d1)                                  # (B, 1, 224, 224)


def build_inference_model(
    model_name: str,
    *,
    num_classes: int = NUM_CLASSES,
    device: str | torch.device = "cuda",
    seed: int = 44914,
) -> nn.Module:
    """Instantiate deterministic `resnet50`, `vit_b_16`, or `unet2d` in eval mode on `device`."""
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    key = model_name.strip().lower()
    if key in {"resnet50", "resnet-50"}:
        model: nn.Module = tvm.resnet50(weights=None, num_classes=num_classes)
    elif key in {"vit_b_16", "vit-b/16", "vit"}:
        model = tvm.vit_b_16(weights=None, num_classes=num_classes)
    elif key in {"unet2d", "unet", "u-net"}:
        model = UNet2D(in_channels=3, out_channels=1)
    else:
        raise ValueError(
            f"Unsupported model_name: {model_name!r} (expected 'resnet50', 'vit_b_16', or 'unet2d')"
        )

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def forward_model(model: nn.Module, x_gpu: torch.Tensor, precision: str = "fp16") -> torch.Tensor:
    """Execute inference forward pass in explicit `fp32` (SIMT) or `fp16` (Tensor Core autocast)."""
    prec = precision.strip().lower()
    with torch.inference_mode():
        if prec == "fp16" and x_gpu.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return model(x_gpu)
        if prec == "fp32":
            if x_gpu.dtype != torch.float32:
                x_gpu = x_gpu.float()
            return model(x_gpu)
        return model(x_gpu)


def forward_fp16(model: nn.Module, x_gpu: torch.Tensor) -> torch.Tensor:
    """Backward-compatible FP16 inference wrapper used by Stage 2 L2 pipelines."""
    return forward_model(model, x_gpu, precision="fp16")


def gpu_normalize_uint8_hwc(
    x_u8_hwc_gpu: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    mean: float = CLEAN_TRAIN_MEAN,
    std: float = CLEAN_TRAIN_STD,
) -> torch.Tensor:
    """Normalize `(B, H, W, 3)` `uint8` tensor directly on GPU into contiguous `(B, 3, H, W)`.

    Computes affine scale+shift in FP32 before optional FP16 cast so precision matches CPU FP32 norm.
    """
    scale = float(1.0 / (255.0 * std))
    shift = float(-mean / std)
    chw_f32 = x_u8_hwc_gpu.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32)
    chw_f32.mul_(scale).add_(shift)
    if out_dtype != torch.float32:
        return chw_f32.to(dtype=out_dtype)
    return chw_f32
