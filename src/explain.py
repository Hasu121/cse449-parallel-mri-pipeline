"""Pure-PyTorch Explainability for Stage 5 (`src/explain.py`):
- Grad-CAM on `ResNet-50` (`layer4[-1]`)
- Attention Rollout on `ViT-B/16` (all 12 `encoder.layers[i].self_attention` blocks)

Renders `figures/stage5_explainability.svg` on representative `test` MRI scans
(1 per class, prioritizing strict `d > 6` pHash-disjoint scans, plus 1 failure case if present).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocess import brain_contour_crop_rgb, normalize_rgb_to_chw
from src.splits import CLASS_NAMES

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def compute_resnet50_gradcam(
    model: nn.Module,
    x_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute pure-PyTorch Grad-CAM heatmap `(224, 224)` in `[0, 1]` on `ResNet-50` `layer4[-1]`."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.layer4[-1]  # type: ignore[attr-defined]

    def _fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x_tensor)
            probs = torch.softmax(logits.float(), dim=1)
            pred_cls = int(probs.argmax(dim=1).item())
            pred_conf = float(probs[0, pred_cls].item())
            cls_idx = pred_cls if target_class is None else int(target_class)
            score = logits[0, cls_idx]
            score.backward()

        act = activations[0]       # (1, C, 7, 7)
        grad = gradients[0]        # (1, C, 7, 7)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam_up[0, 0].cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, pred_cls, pred_conf
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)


def compute_vit_attention_rollout(
    model: nn.Module,
    x_tensor: torch.Tensor,
    discard_ratio: float = 0.0,
) -> tuple[np.ndarray, int, float]:
    """Compute pure-PyTorch Attention Rollout `(224, 224)` in `[0, 1]` for `torchvision` `ViT-B/16`."""
    model.eval()
    attn_maps: list[np.ndarray] = []
    originals: list[tuple[nn.Module, Any]] = []

    encoder_layers = model.encoder.layers  # type: ignore[attr-defined]
    for blk in encoder_layers:
        sa = blk.self_attention
        orig_fwd = sa.forward
        originals.append((sa, orig_fwd))

        def _make_wrapped(fn: Any) -> Any:
            def _wrapped(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any) -> Any:
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = True
                out, weights = fn(query, key, value, **kwargs)
                if weights is not None:
                    attn_maps.append(weights[0].detach().float().cpu().numpy())
                return out, weights
            return _wrapped

        sa.forward = _make_wrapped(orig_fwd)  # type: ignore[method-assign]

    try:
        with torch.no_grad():
            logits = model(x_tensor)
            probs = torch.softmax(logits.float(), dim=1)
            pred_cls = int(probs.argmax(dim=1).item())
            pred_conf = float(probs[0, pred_cls].item())
    finally:
        for sa, orig_fwd in originals:
            sa.forward = orig_fwd  # type: ignore[method-assign]

    if not attn_maps:
        return np.zeros((224, 224), dtype=np.float32), pred_cls, pred_conf

    num_tokens = attn_maps[0].shape[0]
    eye = np.eye(num_tokens, dtype=np.float32)
    rollout = eye.copy()
    for attn in attn_maps:
        a = attn.astype(np.float32)
        if discard_ratio > 0.0:
            flat = a.reshape(-1)
            k = int(len(flat) * discard_ratio)
            if k > 0:
                thresh = np.partition(flat, k)[k]
                a = np.where(a < thresh, 0.0, a)
        a_hat = 0.5 * a + 0.5 * eye
        row_sum = a_hat.sum(axis=-1, keepdims=True)
        a_hat = a_hat / np.maximum(row_sum, 1e-8)
        rollout = a_hat @ rollout

    # CLS token (index 0) attention to 14x14 spatial patches (indices 1..196)
    cls_attn = rollout[0, 1:]
    grid_sz = int(round(np.sqrt(len(cls_attn))))
    mask = cls_attn.reshape(grid_sz, grid_sz)
    mask_up = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    m_min, m_max = float(mask_up.min()), float(mask_up.max())
    if m_max > m_min:
        mask_up = (mask_up - m_min) / (m_max - m_min)
    else:
        mask_up = np.zeros_like(mask_up)
    return mask_up, pred_cls, pred_conf


def render_explainability_svg(
    resnet_model: nn.Module,
    vit_model: nn.Module,
    selected_rows: list[dict[str, Any]],
    output_svg: Path,
    device: torch.device,
) -> Path:
    """Render multi-row Grad-CAM + Attention Rollout panel to `output_svg`."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "svg.fonttype": "none"})
    n_rows = len(selected_rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.1 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Cropped Input MRI (224x224)",
        "ResNet-50 Grad-CAM (layer4)",
        "ViT-B/16 Attention Rollout (12 Layers)",
    ]

    for r_idx, row in enumerate(selected_rows):
        img_path = WORKSPACE_ROOT / str(row["rel_path"])
        raw_bytes = img_path.read_bytes()
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cropped = brain_contour_crop_rgb(rgb)
        chw = normalize_rgb_to_chw(cropped)
        x_gpu = torch.from_numpy(chw).unsqueeze(0).to(device=device, dtype=torch.float32)

        cam_map, r_pred, r_conf = compute_resnet50_gradcam(resnet_model, x_gpu)
        vit_map, v_pred, v_conf = compute_vit_attention_rollout(vit_model, x_gpu)

        true_lbl = str(row["class_label"])
        tag = str(row.get("panel_tag", ""))
        disjoint_str = "d>6 disjoint" if bool(row.get("is_phash_disjoint_d6", False)) else "d<=6"

        # Col 0: Original cropped MRI
        ax0 = axes[r_idx, 0]
        ax0.imshow(cropped)
        ax0.set_axis_off()
        ax0.set_title(
            f"{col_titles[0]}\nTrue: {true_lbl} ({disjoint_str}) {tag}" if r_idx == 0 else f"True: {true_lbl} ({disjoint_str}) {tag}",
            fontsize=9.0,
        )

        # Col 1: ResNet-50 Grad-CAM overlay
        ax1 = axes[r_idx, 1]
        ax1.imshow(cropped)
        ax1.imshow(cam_map, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax1.set_axis_off()
        r_ok = "OK" if CLASS_NAMES[r_pred] == true_lbl else "ERR"
        ax1.set_title(
            f"{col_titles[1]}\nPred: {CLASS_NAMES[r_pred]} ({r_conf*100:.1f}%, {r_ok})" if r_idx == 0 else f"Pred: {CLASS_NAMES[r_pred]} ({r_conf*100:.1f}%, {r_ok})",
            fontsize=9.0,
            color=("#1b7f3a" if r_ok == "OK" else "#c0392b"),
        )

        # Col 2: ViT-B/16 Attention Rollout overlay
        ax2 = axes[r_idx, 2]
        ax2.imshow(cropped)
        ax2.imshow(vit_map, cmap="magma", alpha=0.48, vmin=0.0, vmax=1.0)
        ax2.set_axis_off()
        v_ok = "OK" if CLASS_NAMES[v_pred] == true_lbl else "ERR"
        ax2.set_title(
            f"{col_titles[2]}\nPred: {CLASS_NAMES[v_pred]} ({v_conf*100:.1f}%, {v_ok})" if r_idx == 0 else f"Pred: {CLASS_NAMES[v_pred]} ({v_conf*100:.1f}%, {v_ok})",
            fontsize=9.0,
            color=("#1b7f3a" if v_ok == "OK" else "#c0392b"),
        )

    fig.suptitle("Stage 5 Explainability: ResNet-50 Grad-CAM vs. ViT-B/16 Attention Rollout (Locked Test Scans)", fontweight="bold")
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg")
    plt.close(fig)
    return output_svg
