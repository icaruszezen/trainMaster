"""预标注模型子进程执行器：统一 JSON-lines 协议，在各自隔离的 venv 中按需懒加载本地视觉模型。

支持模型（10 个本地模型）：
- 异常检测：dinov2（SubspaceAD / Memory Bank）、
  anomalib（PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA）、musc（零 OK 批量互评）
- 开放检测 / 全能定位：llmdet、groundingdino、yoloe26、wevisone、locateanything
- 像素分割：sam2（SAM 2.1 Apache-2.0）、sam3（SAM 3 / 3.1 PCS + 框/点/范例分割）

协议：
- 启动命令：python -m trainmaster_trainer.prelabel.worker --spec <JSON>
- 模型加载（及可选 OK 记忆库拟合）完成后输出一行：
  {"ready": true, "model": "...", "device": "cuda:0"|"cpu", "memory_bank_size": N, "fit_ms": 120}
- 之后 stdin 每行读一条请求：
  - 单图推理：{"id": 123, "path": "/abs/img.jpg", "boxes": [...], "points": [[x, y], ...], "params": {...}}
  - 批量推理：{"cmd": "infer_batch", "id": "b1", "items": [{"id": 1, "path": "..."}], "params": {...}}
  - OK 记忆库：{"cmd": "fit_ok", "id": "...", "ok_paths": [...]} / {"cmd": "clear_ok", "id": "..."}
- stdout 每行输出一条 JSON 响应；读到空行或 EOF 正常退出并释放显存。
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import inspect
import io
import json
import logging
import math
import os
import re
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from . import industrial_ops

log = logging.getLogger(__name__)

# Distinct BGR colors for multi-instance mask overlay rendering.
_MASK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (220, 180, 40),
    (80, 210, 120),
    (90, 120, 240),
    (230, 120, 210),
    (60, 200, 230),
    (160, 230, 80),
)


def _pick_device(requested: str | None = None) -> str:
    req = (requested or "").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        count = torch.cuda.device_count()
        if req.startswith("cuda:"):
            try:
                idx = int(req.split(":", 1)[1])
                if 0 <= idx < count:
                    return f"cuda:{idx}"
                if count == 1:
                    return "cuda:0"
            except ValueError:
                pass
        return "cuda:0"
    except Exception:
        return "cpu"


def _pick_cuda_dtype(device: str) -> Any:
    """Choose bfloat16 on Ampere+ CUDA GPUs, float16 on older CUDA GPUs (Turing/Volta), float32 on CPU."""
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(is_bf16):
        with contextlib.suppress(Exception):
            if is_bf16():
                return torch.bfloat16
    return torch.float16


def _amp_context(device: str, dtype: Any | None = None) -> Any:
    import torch

    if not device.startswith("cuda"):
        return contextlib.nullcontext()
    use_dtype = dtype if dtype is not None else _pick_cuda_dtype(device)
    if use_dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=use_dtype)


def _merge_params(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    if not override:
        return dict(base)
    merged = dict(base)
    merged.update(override)
    return merged


def _read_bgr(path: str) -> Any:
    import cv2
    import numpy as np

    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError("图片文件为空")
    img = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if img is not None:
        return img
    from PIL import Image

    with Image.open(io.BytesIO(data)) as pil:
        rgb = pil.convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _encode_png_b64(img_array: Any) -> str:
    import cv2

    ok, buf = cv2.imencode(".png", img_array)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _param_int(params: dict[str, Any], key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _param_float(params: dict[str, Any], key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _resolve_calibration_mode(params: dict[str, Any]) -> str:
    if params.get("auto_calibrate") is False:
        return "manual"
    mode = str(params.get("calibration_mode", "p99") or "p99").strip().lower()
    if mode in ("manual", "fixed", "off", "none"):
        return "manual"
    if mode == "mean_sigma":
        return "mean_sigma"
    return "p99"


def _encode_rle(mask_u8: Any) -> dict[str, Any] | None:
    """将二值 uint8 mask (0/1 或 0/255) 编码为标准 COCO 压缩 RLE。"""
    return industrial_ops._encode_rle_pure(mask_u8)


def _paint_mask_on_overlay(overlay: Any, mask_bin: Any, idx: int) -> None:
    import numpy as np

    color = np.array(_MASK_PALETTE_BGR[idx % len(_MASK_PALETTE_BGR)], dtype=np.float32)
    fg = mask_bin > 0
    if np.any(fg):
        overlay[fg] = (overlay[fg].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)


def _attach_mask_to_box(
    box: dict[str, Any],
    mask_bin: Any,
    w: int,
    h: int,
    *,
    mask_score: float,
    tighten: bool,
    overlay: Any,
    color_idx: int,
) -> tuple[dict[str, Any], str]:
    """Attach pixel mask metadata (area, score, COCO RLE) to a box and optionally tighten bbox."""
    import cv2
    import numpy as np

    nb = dict(box)
    if mask_bin is None:
        return nb, ""
    if mask_bin.shape != (h, w):
        mask_bin = cv2.resize(
            (mask_bin > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
    else:
        mask_bin = (mask_bin > 0).astype(np.uint8)
    area = int(np.sum(mask_bin > 0))
    if area <= 0:
        return nb, ""
    nb["mask_area"] = float(area)
    nb["mask_score"] = round(float(mask_score), 4)
    nb["mask_rle"] = _encode_rle(mask_bin)
    _paint_mask_on_overlay(overlay, mask_bin, color_idx)
    if tighten:
        ys, xs = np.where(mask_bin > 0)
        nb["x1"] = float(int(xs.min()))
        nb["y1"] = float(int(ys.min()))
        nb["x2"] = float(int(xs.max()) + 1)
        nb["y2"] = float(int(ys.max()) + 1)
    return nb, _encode_png_b64(mask_bin * 255)


def _heatmap_to_boxes_and_png(
    score_map: Any,
    width: int,
    height: int,
    *,
    score_threshold: float,
    min_area: int,
    max_boxes: int,
    default_label: str,
    source_model: str,
) -> tuple[list[dict[str, Any]], str, float]:
    """将归一化或原始异常得分热图（H×W float32）转为候选框列表、可视化热图 PNG base64 与最大得分。"""
    import cv2
    import numpy as np

    resized = cv2.resize(
        score_map.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC
    )
    max_score = float(np.max(resized)) if resized.size else 0.0
    norm = np.clip(resized, 0.0, 1.0)
    if max_score > 1.0:
        lo = float(np.min(resized))
        norm = (resized - lo) / max(max_score - lo, 1e-6)

    heat_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heatmap_b64 = _encode_png_b64(heat_color)

    binary = (norm >= float(score_threshold)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for idx in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[idx, i]) for i in range(5))
        if area < min_area or bw <= 1 or bh <= 1:
            continue
        region_score = float(np.mean(norm[labels == idx]))
        peak_score = float(np.max(norm[labels == idx]))
        conf = round(min(1.0, max(0.0, 0.5 * region_score + 0.5 * peak_score)), 4)
        candidates.append(
            (
                peak_score * math.sqrt(float(area)),
                {
                    "x1": float(max(0, x)),
                    "y1": float(max(0, y)),
                    "x2": float(min(width, x + bw)),
                    "y2": float(min(height, y + bh)),
                    "label": default_label or "defect",
                    "score": conf,
                    "source_model": source_model,
                },
            )
        )
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    boxes = [box for _, box in candidates[: max(1, max_boxes)]]
    return boxes, heatmap_b64, round(max_score, 4)


def _split_labels(raw: Any, default: str = "defect") -> list[str]:
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        text = str(raw or "").strip()
        # Split on commas (ASCII/Chinese), ideographic comma, semicolons, newlines, or non-decimal periods.
        items = [
            p.strip() for p in re.split(r"(?:[,\n;；，、。]|(?<!\d)\.(?!\d))+", text) if p.strip()
        ]
    return items or [default]


def _postprocess_grounded_od(
    processor: Any,
    outputs: Any,
    input_ids: Any,
    *,
    box_threshold: float,
    text_threshold: float,
    target_sizes: list[tuple[int, int]],
    text_labels: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Call HF post_process_grounded_object_detection across transformers 4.49–5.x & MMGroundingDino signatures."""
    fn = processor.post_process_grounded_object_detection
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {
        "target_sizes": target_sizes,
    }
    if "input_ids" in params and input_ids is not None:
        kwargs["input_ids"] = input_ids
    if "text_labels" in params and text_labels is not None:
        kwargs["text_labels"] = text_labels
    if "text_threshold" in params:
        kwargs["text_threshold"] = text_threshold
    if "threshold" in params:
        kwargs["threshold"] = box_threshold
    elif "box_threshold" in params:
        kwargs["box_threshold"] = box_threshold
    return fn(outputs, **kwargs)[0]


def _resolve_grounded_label(raw_label: Any, candidates: list[str], default: str) -> str:
    """Resolve string or integer/tensor label IDs returned by HF grounded-OD post-processors."""
    if hasattr(raw_label, "item"):
        with contextlib.suppress(Exception):
            raw_label = raw_label.item()
    if isinstance(raw_label, int) and not isinstance(raw_label, bool):
        if 0 <= raw_label < len(candidates):
            return candidates[raw_label]
        return default
    text = str(raw_label).strip()
    return text or default


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Kernels (SubspaceAD PCA & MuSc LNAMD + MSM + RsCIN)
# Kept framework-agnostic so unit tests verify the exact math without GPU/torch.


def fit_subspacead_pca(patches: Any, pca_ev: float = 0.99) -> dict[str, Any]:
    """Fit a SubspaceAD (CVPR 2026) normal PCA subspace via covariance eigendecomposition.

    Args:
        patches: (N, D) float array of L2-normalized patch embeddings.
        pca_ev: cumulative explained variance threshold in (0, 1).
    Returns:
        dict with mean (1, D), basis (D, K), baseline (float), scale (float).
    """
    import numpy as np

    x = np.asarray(patches, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("SubspaceAD 需要至少 1 个 patch 特征向量")
    n, d = x.shape
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    # Covariance matrix is D x D (384x384 or 768x768) -> fast & exact even for large N.
    denom = max(n - 1, 1)
    cov = (xc.T @ xc) / float(denom)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total_var = float(np.sum(eigvals))
    ev_target = min(0.9999, max(0.5, float(pca_ev)))
    if total_var <= 1e-12:
        k = 1
    else:
        cum = np.cumsum(eigvals) / total_var
        k = int(np.searchsorted(cum, ev_target) + 1)
    # Keep strictly fewer than D components when D > 1 so out-of-subspace anomalies have residual.
    max_k = max(1, min(d - 1, n - 1)) if d > 1 and n > 1 else 1
    k = max(1, min(k, max_k))
    basis = eigvecs[:, :k].astype(np.float32)

    # Calibrate score normalization against in-distribution residuals.
    proj = (xc @ basis) @ basis.T
    fit_res = np.linalg.norm(xc - proj, axis=-1)
    baseline = float(np.percentile(fit_res, 50)) if fit_res.size else 0.0
    p99 = float(np.percentile(fit_res, 99)) if fit_res.size else 0.2
    scale = max(p99 * 2.5 - baseline, 0.25)
    return {
        "mean": mean.astype(np.float32),
        "basis": basis,
        "baseline": baseline,
        "scale": scale,
        "components": k,
    }


def score_subspacead_pca(patches: Any, subspace: dict[str, Any]) -> Any:
    """Score query patch embeddings (M, D) by PCA subspace reconstruction residual."""
    import numpy as np

    q = np.asarray(patches, dtype=np.float32)
    xc = q - subspace["mean"]
    basis = subspace["basis"]
    proj = (xc @ basis) @ basis.T
    residual = np.linalg.norm(xc - proj, axis=-1)
    baseline = float(subspace.get("baseline", 0.0))
    scale = max(float(subspace.get("scale", 0.5)), 1e-4)
    return np.clip((residual - baseline) / scale, 0.0, 1.0).astype(np.float32)


def _lnamd_aggregate_grid(grid_feats: Any, r: int) -> Any:
    """Local Neighborhood Aggregation with Multiple Degrees (MuSc LNAMD) on (G, G, D)."""
    import numpy as np

    g_h, g_w, d = grid_feats.shape
    if r <= 1:
        agg = grid_feats.astype(np.float32, copy=False)
    else:
        pad = r // 2
        padded = np.pad(grid_feats, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        # Integral-image / sliding-window sum for fast exact r x r average pooling.
        acc = np.zeros((g_h, g_w, d), dtype=np.float32)
        for dy in range(r):
            for dx in range(r):
                acc += padded[dy : dy + g_h, dx : dx + g_w, :]
        agg = acc / float(r * r)
    flat = agg.reshape(-1, d)
    norms = np.linalg.norm(flat, axis=-1, keepdims=True)
    return flat / np.maximum(norms, 1e-6)


def musc_score_batch(
    patch_grids: Sequence[Any],
    cls_feats: Any | None = None,
    *,
    r_list: Sequence[int] = (1, 3, 5),
    msm_percent: float = 0.3,
    rscin_k: int = 3,
) -> list[Any]:
    """Compute MuSc (ICLR 2024 / TPAMI 2026) zero-shot anomaly score maps for a batch.

    Implements LNAMD + Mutual Scoring Mechanism (MSM) + Re-scoring with Constrained
    Image-level Neighborhood (RsCIN) over a list of spatial patch grids (G, G, D).
    """
    import numpy as np

    b = len(patch_grids)
    if b == 0:
        return []
    degrees = [max(1, int(r)) for r in r_list if int(r) >= 1] or [1, 3, 5]
    g_h, g_w, _ = patch_grids[0].shape

    if b == 1:
        # Single-image graceful fallback: spatial non-local mutual scoring within the image.
        accum = np.zeros((g_h * g_w,), dtype=np.float32)
        yy, xx = np.mgrid[0:g_h, 0:g_w]
        coords = np.stack([yy.ravel(), xx.ravel()], axis=-1)
        dist2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
        for r in degrees:
            feats = _lnamd_aggregate_grid(patch_grids[0], r)
            sim = feats @ feats.T
            excl = max(r, 2)
            sim = np.where(dist2 <= excl * excl, -1.0, sim)
            k = min(5, max(1, feats.shape[0] - 1))
            topk = np.partition(sim, -k, axis=-1)[:, -k:]
            accum += np.clip(1.0 - np.mean(topk, axis=-1), 0.0, 1.0)
        return [(accum / float(len(degrees))).reshape(g_h, g_w).astype(np.float32)]

    # Multi-image batch MSM across all scales.
    n_patches = g_h * g_w
    accum_maps = [np.zeros((n_patches,), dtype=np.float32) for _ in range(b)]
    keep_peers = max(1, int(math.ceil(max(0.05, min(1.0, float(msm_percent))) * (b - 1))))

    for r in degrees:
        scale_feats = [_lnamd_aggregate_grid(grid, r) for grid in patch_grids]
        for i in range(b):
            fi = scale_feats[i]
            peer_dists = np.empty((n_patches, b - 1), dtype=np.float32)
            col = 0
            for j in range(b):
                if j == i:
                    continue
                sim = fi @ scale_feats[j].T
                min_dist = np.clip(1.0 - np.max(sim, axis=-1), 0.0, 1.0)
                peer_dists[:, col] = min_dist
                col += 1
            # Interval average of lowest `keep_peers` distances ignores defective peers.
            if keep_peers < b - 1:
                lowest = np.partition(peer_dists, keep_peers - 1, axis=-1)[:, :keep_peers]
            else:
                lowest = peer_dists
            accum_maps[i] += np.mean(lowest, axis=-1)

    maps = [(m / float(len(degrees))).reshape(g_h, g_w).astype(np.float32) for m in accum_maps]

    # RsCIN: refine image-level scaling via constrained image-level neighborhood.
    if cls_feats is not None and b >= 3:
        cls = np.asarray(cls_feats, dtype=np.float32)
        if cls.shape[0] == b:
            norms = np.linalg.norm(cls, axis=-1, keepdims=True)
            cls = cls / np.maximum(norms, 1e-6)
            sim_mat = cls @ cls.T
            np.fill_diagonal(sim_mat, -1.0)
            img_scores = np.array([float(np.max(m)) for m in maps], dtype=np.float32)
            k_nb = min(max(1, int(rscin_k)), b - 1)
            refined: list[Any] = []
            for i in range(b):
                top_idx = np.argsort(sim_mat[i])[::-1][:k_nb]
                weights = np.maximum(sim_mat[i, top_idx], 0.0)
                w_sum = float(np.sum(weights))
                if w_sum > 1e-6 and img_scores[i] > 1e-6:
                    nb_score = float(np.sum(weights * img_scores[top_idx]) / w_sum)
                    target = 0.85 * float(img_scores[i]) + 0.15 * nb_score
                    factor = min(1.25, max(0.75, target / float(img_scores[i])))
                    refined.append(np.clip(maps[i] * factor, 0.0, 1.0).astype(np.float32))
                else:
                    refined.append(maps[i])
            maps = refined

    return maps


def _load_dinov2_vitb14_backbone(models_dir: Path, img_size: int, device: str) -> Any:
    """Shared local offline DINOv2 ViT-B/14 loader used by AnomalibRunner and MuScRunner."""
    import timm
    import torch

    backbone_dir = models_dir / "dinov2_vitb14_timm"
    if not backbone_dir.is_dir():
        raise RuntimeError(f"缺少 DINOv2 ViT-B/14 骨干权重目录：{backbone_dir}")

    model = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=img_size,
    )
    weight_file = next(
        (
            p
            for name in ("model.safetensors", "pytorch_model.bin", "model.pth")
            if (p := backbone_dir / name).is_file()
        ),
        None,
    )
    if weight_file is None:
        raise RuntimeError(f"在 {backbone_dir} 下未找到 model.safetensors 或 pytorch_model.bin")
    if weight_file.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(weight_file))
    else:
        state = torch.load(str(weight_file), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def _preprocess_imagenet_tensor(bgr: Any, img_size: int, device: str) -> Any:
    import cv2
    import numpy as np
    import torch

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = (
        resized.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# 1. DINOv2 / DINOv3 + SubspaceAD（PCA 子空间残差 + 传统特征记忆库 + 零 OK 批量）


class DINOv2Runner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        ok_paths: list[str],
        *,
        device: str | None = None,
    ) -> None:
        import timm
        import torch

        self.device = _pick_device(device)
        self.params = params
        backbone_key = str(params.get("backbone", "dinov2_vits14")).strip().lower()
        self.backbone_key = backbone_key

        backbone_map: dict[str, tuple[str, str, int]] = {
            "dinov2_vits14": ("dinov2_vits14_pretrain.pth", "vit_small_patch14_dinov2.lvd142m", 14),
            "dinov3_vits16": (
                "dinov3_vits16_pretrain.pth",
                "vit_small_patch16_dinov3.lvd1689m",
                16,
            ),
            "dinov3_vitb16": (
                "dinov3_vitb16_pretrain.pth",
                "vit_base_patch16_dinov3.lvd1689m",
                16,
            ),
        }
        ckpt_name, timm_name, patch_size = backbone_map.get(
            backbone_key, backbone_map["dinov2_vits14"]
        )
        ckpt = models_dir / ckpt_name
        if not ckpt.is_file():
            # Fall back to standard DINOv2 ViT-S/14 if an optional DINOv3 file is absent.
            fallback_ckpt = models_dir / "dinov2_vits14_pretrain.pth"
            if backbone_key != "dinov2_vits14" and fallback_ckpt.is_file():
                log.warning(
                    "可选骨干权重 %s 不存在，自动回退至 dinov2_vits14_pretrain.pth", ckpt_name
                )
                ckpt = fallback_ckpt
                timm_name = "vit_small_patch14_dinov2.lvd142m"
                patch_size = 14
            else:
                raise RuntimeError(f"缺少 DINOv2/v3 权重文件：{ckpt}")

        self.patch_size = patch_size
        req_size = int(
            params.get("image_size") or params.get("img_size") or (518 if patch_size == 14 else 512)
        )
        self.img_size = max(224, (req_size // patch_size) * patch_size)

        try:
            self.model = timm.create_model(
                timm_name, pretrained=False, num_classes=0, img_size=self.img_size
            )
        except Exception as exc:
            fallback_ckpt = models_dir / "dinov2_vits14_pretrain.pth"
            if not fallback_ckpt.is_file():
                raise RuntimeError(
                    f"当前 timm 不支持骨干 {timm_name}（{exc}），且回退权重 {fallback_ckpt} 不存在"
                ) from exc
            log.warning(
                "timm 创建 %s 失败（%s），自动回退至 dinov2_vits14_pretrain.pth", timm_name, exc
            )
            ckpt = fallback_ckpt
            self.patch_size = 14
            self.img_size = max(224, (self.img_size // 14) * 14)
            self.model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                img_size=self.img_size,
            )

        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.model.load_state_dict(state, strict=False)
        self.model.eval().to(self.device)
        self.memory_bank: Any = None
        self.subspace: dict[str, Any] | None = None
        self.ok_sample_count: int = 0
        self.ok_global_feats: Any = None
        self.ok_orig_indices: list[int] = []
        self.ok_kept_paths: list[str] = []
        self.calibration: dict[str, Any] | None = None
        if ok_paths:
            self.fit_ok(ok_paths)

    def _extract_tokens(self, bgr: Any) -> tuple[Any, int]:
        import torch
        import torch.nn.functional as F

        tensor = _preprocess_imagenet_tensor(bgr, self.img_size, self.device)
        with torch.no_grad():
            feats = self.model.forward_features(tensor)
            grid = self.img_size // self.patch_size
            n_patches = grid * grid
            patches = feats[:, -n_patches:, :].squeeze(0)
            patches = F.normalize(patches.float(), dim=-1)
        return patches, grid

    def _match_nearest_ok(
        self, patches: Any, ok_globals: Any, ok_orig_indices: Sequence[int]
    ) -> tuple[int | None, float | None, int | None]:
        """返回 (在原 ok_paths 中的索引, 余弦相似度, 在去重后 ok_kept_paths 中的位置)。"""
        import numpy as np

        if ok_globals is None or len(ok_orig_indices) == 0:
            return None, None, None
        g = patches.detach().cpu().numpy().mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(g))
        if n > 1e-6:
            g = g / n
        sims = ok_globals @ g
        best_pos = int(np.argmax(sims))
        best_score = round(float(sims[best_pos]), 4)
        return int(ok_orig_indices[best_pos]), best_score, best_pos

    def _build_bank_and_subspace(self, ok_paths: list[str], pca_ev: float) -> dict[str, Any]:
        import numpy as np
        import torch

        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        unique_paths, orig_indices, dedup_removed = industrial_ops.dedupe_ok_paths(ok_paths)

        banks: list[Any] = []
        per_ok_patches: list[Any] = []
        global_vecs: list[Any] = []
        kept_orig_indices: list[int] = []
        kept_paths: list[str] = []
        grid_last = self.img_size // self.patch_size
        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid_last = self._extract_tokens(bgr_f)
                p_cpu = patches.cpu()
                banks.append(p_cpu)
                p_np = p_cpu.numpy()
                per_ok_patches.append(p_np)
                gv = p_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                global_vecs.append(gv / gn if gn > 1e-6 else gv)
                kept_orig_indices.append(orig_idx)
                kept_paths.append(p)
            except Exception as exc:
                log.warning("DINOv2 skipping unreadable OK sample %s: %s", p, exc)
        if not banks:
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 DINOv2 / SubspaceAD 特征库")
        bank = torch.cat(banks, dim=0)
        max_bank = int(self.params.get("max_memory_tokens", 12000))
        if bank.shape[0] > max_bank:
            idx = torch.linspace(0, bank.shape[0] - 1, max_bank).long()
            bank = bank[idx]
        subspace = fit_subspacead_pca(bank.numpy(), pca_ev=pca_ev)
        bank_dev = bank.to(self.device)
        ok_globals = np.stack(global_vecs, axis=0).astype(np.float32)

        # Leave-one-out / in-distribution OK peak calibration (Spec Stage 2.2)
        method = str(self.params.get("method", "subspacead")).strip().lower()
        cal_mode = _resolve_calibration_mode(self.params)
        thr_mult = _param_float(self.params, "threshold_multiplier", 1.0)
        fallback_thr = _param_float(self.params, "score_threshold", 0.45)

        ok_peaks: list[float] = []
        loo_unavailable = method != "subspacead" and len(per_ok_patches) <= 1
        if not loo_unavailable:
            for idx_i, p_np in enumerate(per_ok_patches):
                if method == "subspacead":
                    s_map = score_subspacead_pca(p_np, subspace).reshape(grid_last, grid_last)
                else:
                    # Leave-one-out against other OK patches (subsampled for speed)
                    others = [per_ok_patches[j] for j in range(len(per_ok_patches)) if j != idx_i]
                    other_mat = np.concatenate(others, axis=0)
                    if other_mat.shape[0] > 4096:
                        sel = np.linspace(0, other_mat.shape[0] - 1, 4096).astype(np.int64)
                        other_mat = other_mat[sel]
                    sim = p_np @ other_mat.T
                    s_map = np.clip(1.0 - np.max(sim, axis=-1), 0.0, 2.0).reshape(
                        grid_last, grid_last
                    )
                ok_peaks.append(float(np.max(s_map)))

        eff_cal_mode = "manual" if (cal_mode == "manual" or loo_unavailable) else cal_mode
        user_thr_f = fallback_thr if eff_cal_mode == "manual" else None
        calib = industrial_ops.calibrate_ok_threshold(
            ok_peaks,
            mode=eff_cal_mode,
            multiplier=thr_mult,
            user_threshold=user_thr_f,
            ok_dedup_removed=dedup_removed,
            model="dinov2",
            algorithm=method,
            backbone=self.backbone_key,
            image_size=self.img_size,
            aug_filter=aug_filter,
            aug_filter_kernel=aug_kernel if aug_filter not in ("", "none", "off") else 0,
            align_impl=str(self.params.get("align_impl", "none")),
        )
        if loo_unavailable:
            calib["ok_count"] = len(kept_paths)
        return {
            "bank": bank_dev,
            "subspace": subspace,
            "ok_used": len(kept_paths),
            "ok_globals": ok_globals,
            "ok_orig_indices": kept_orig_indices,
            "ok_kept_paths": kept_paths,
            "calibration": calib,
        }

    def fit_ok(self, ok_paths: list[str]) -> int:
        pca_ev = float(self.params.get("pca_ev", 0.99))
        fitted = self._build_bank_and_subspace(ok_paths, pca_ev)
        self.memory_bank = fitted["bank"]
        self.subspace = fitted["subspace"]
        self.ok_sample_count = int(fitted["ok_used"])
        self.ok_global_feats = fitted["ok_globals"]
        self.ok_orig_indices = list(fitted["ok_orig_indices"])
        self.ok_kept_paths = list(fitted["ok_kept_paths"])
        self.calibration = fitted["calibration"]
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.subspace = None
        self.ok_sample_count = 0
        self.ok_global_feats = None
        self.ok_orig_indices = []
        self.ok_kept_paths = []
        self.calibration = None

    def _score_from_patches(
        self,
        patches: Any,
        grid: int,
        eff: dict[str, Any],
        bank: Any,
        subspace: dict[str, Any] | None,
    ) -> Any:
        import torch

        method = str(eff.get("method", "subspacead")).strip().lower()
        if method == "subspacead":
            if subspace is None:
                if bool(eff.get("batch_zero_shot", False)):
                    # Single-image playground fallback when batch_zero_shot=True without OK bank.
                    subspace = fit_subspacead_pca(
                        patches.detach().cpu().numpy(), pca_ev=float(eff.get("pca_ev", 0.99))
                    )
                else:
                    raise RuntimeError(
                        "SubspaceAD 尚未拟合 OK 正常子空间，请先上传 OK 正样本或开启 batch_zero_shot 模式"
                    )
            scores = score_subspacead_pca(patches.detach().cpu().numpy(), subspace)
            return scores.reshape(grid, grid)

        if bank is None:
            raise RuntimeError(
                "DINOv2 尚未构建 OK 正常特征记忆库，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
            )
        with torch.no_grad():
            sim = torch.matmul(patches, bank.T)
            max_sim, _ = sim.max(dim=-1)
            return (1.0 - max_sim).clamp(0.0, 2.0).reshape(grid, grid).cpu().numpy()

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del points
        eff = _merge_params(self.params, params)
        bgr_orig = _read_bgr(path)
        h, w = int(bgr_orig.shape[0]), int(bgr_orig.shape[1])

        bank = self.memory_bank
        subspace = self.subspace
        ok_globals = self.ok_global_feats
        ok_orig_indices = self.ok_orig_indices
        ok_kept_paths = self.ok_kept_paths
        calib = self.calibration
        if ok_paths:
            fitted = self._build_bank_and_subspace(ok_paths, float(eff.get("pca_ev", 0.99)))
            bank = fitted["bank"]
            subspace = fitted["subspace"]
            ok_globals = fitted["ok_globals"]
            ok_orig_indices = fitted["ok_orig_indices"]
            ok_kept_paths = fitted["ok_kept_paths"]
            calib = fitted["calibration"]

        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = _param_int(eff, "aug_filter_kernel", 3)
        bgr_proc = industrial_ops.apply_aug_filter(bgr_orig, aug_filter, aug_kernel)
        patches_init, grid = self._extract_tokens(bgr_proc)
        nearest_ok_idx, nearest_ok_score, nearest_pos = self._match_nearest_ok(
            patches_init, ok_globals, ok_orig_indices
        )

        # Optional alignment to nearest OK reference (with inverse coordinate mapping)
        align_impl = str(eff.get("align_impl", "none")).strip().lower()
        affine_m = None
        did_align = False
        patches = patches_init
        if (
            align_impl not in ("", "none", "off")
            and nearest_pos is not None
            and nearest_pos < len(ok_kept_paths)
        ):
            try:
                ref_bgr = _read_bgr(ok_kept_paths[nearest_pos])
                aligned_bgr, affine_m, did_align = industrial_ops.align_image_to_reference(
                    bgr_orig, ref_bgr, align_impl
                )
                if did_align:
                    patches, grid = self._extract_tokens(
                        industrial_ops.apply_aug_filter(aligned_bgr, aug_filter, aug_kernel)
                    )
            except Exception:
                affine_m = None
                did_align = False

        dist = self._score_from_patches(patches, grid, eff, bank, subspace)

        cal_mode = _resolve_calibration_mode(eff)
        thr_mult = _param_float(eff, "threshold_multiplier", 1.0)
        if (
            cal_mode != "manual"
            and calib
            and str(calib.get("method", "")).lower() != "manual"
            and float(calib.get("threshold", 0.0)) > 0
        ):
            eff_thr = float(calib["threshold"]) * thr_mult
        else:
            eff_thr = _param_float(eff, "score_threshold", 0.45)

        boxes, masks_b64, heatmap_b64, max_score = industrial_ops.extract_boxes_from_raw_heatmap(
            dist,
            w,
            h,
            threshold=eff_thr,
            peak_window=_param_int(eff, "peak_window", 3),
            box_source=str(eff.get("box_source", "heat")),
            heat_ratio=_param_float(eff, "heat_ratio", 0.55),
            min_core_ratio=_param_float(eff, "min_core_ratio", 0.0),
            min_area=_param_int(eff, "min_area", 120),
            min_box_frac=_param_float(eff, "min_box_frac", 0.0002),
            max_box_frac=_param_float(eff, "max_box_frac", 0.70),
            nms_iou=_param_float(eff, "nms_iou", 0.40),
            contain_thr=_param_float(eff, "contain_thr", 0.85),
            max_boxes=_param_int(eff, "max_boxes", 10),
            default_label=str(eff.get("default_label", "defect")),
            source_model="dinov2",
        )
        if did_align and affine_m is not None:
            dist, boxes, masks_b64 = industrial_ops.invert_aligned_map_and_boxes(
                dist, boxes, masks_b64, affine_m, w, h
            )
            heatmap_b64, max_score = industrial_ops.render_heatmap_png_b64(dist, w, h, eff_thr)

        raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(dist)
        res: dict[str, Any] = {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "masks_b64": masks_b64,
            "heatmap_b64": heatmap_b64,
            "raw_heatmap_b64": raw_hm_b64,
            "raw_heatmap_shape": raw_hm_shape,
            "max_score": max_score,
            "aligned": did_align,
        }
        if nearest_ok_idx is not None:
            res["nearest_ok_index"] = nearest_ok_idx
            res["nearest_ok_score"] = nearest_ok_score
        return res

    def infer_batch(
        self,
        items: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Batch SubspaceAD zero-shot inference: fits a shared PCA subspace across the batch."""
        import numpy as np

        eff = _merge_params(self.params, params)
        if not items:
            return []
        method = str(eff.get("method", "subspacead")).strip().lower()
        if (
            self.subspace is not None
            or method == "memory_bank"
            or not bool(eff.get("batch_zero_shot", False))
        ):
            per_item_results: list[dict[str, Any]] = []
            for it in items:
                try:
                    out = self.infer(
                        str(it["path"]),
                        it.get("boxes") or [],
                        params=_merge_params(eff, it.get("params")),
                    )
                    per_item_results.append({**out, "id": it.get("id")})
                except Exception as exc:
                    per_item_results.append({"id": it.get("id"), "ok": False, "error": str(exc)})
            return per_item_results

        extracted: list[tuple[dict[str, Any], int, int, Any, int] | tuple[dict[str, Any], str]] = []
        all_patches: list[Any] = []
        for it in items:
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                patches, grid = self._extract_tokens(bgr)
                p_np = patches.detach().cpu().numpy()
                extracted.append((it, w, h, p_np, grid))
                all_patches.append(p_np)
            except Exception as exc:
                extracted.append((it, str(exc)))

        subspace: dict[str, Any] | None = None
        if all_patches:
            stacked = np.concatenate(all_patches, axis=0)
            max_tokens = int(eff.get("max_memory_tokens", 16000))
            if stacked.shape[0] > max_tokens:
                idx = np.linspace(0, stacked.shape[0] - 1, max_tokens).astype(np.int64)
                stacked = stacked[idx]
            subspace = fit_subspacead_pca(stacked, pca_ev=float(eff.get("pca_ev", 0.99)))

        results: list[dict[str, Any]] = []
        for rec in extracted:
            if len(rec) == 2:
                it, err = rec
                results.append({"id": it.get("id"), "ok": False, "error": err})
                continue
            it, w, h, p_np, grid = rec
            item_eff = _merge_params(eff, it.get("params"))
            assert subspace is not None
            dist = score_subspacead_pca(p_np, subspace).reshape(grid, grid)
            boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
                dist,
                w,
                h,
                score_threshold=_param_float(item_eff, "score_threshold", 0.45),
                min_area=_param_int(item_eff, "min_area", 120),
                max_boxes=_param_int(item_eff, "max_boxes", 3),
                default_label=str(item_eff.get("default_label", "defect")),
                source_model="dinov2",
            )
            raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(dist)
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "heatmap_b64": heatmap_b64,
                    "raw_heatmap_b64": raw_hm_b64,
                    "raw_heatmap_shape": raw_hm_shape,
                    "max_score": max_score,
                }
            )
        return results


# ---------------------------------------------------------------------------
# 2. MuSc（ICLR 2024 / TPAMI 2026 零 OK 样本批量互评异常检测）


class MuScRunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        ok_paths: list[str],
        *,
        device: str | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.params = params
        self.img_size = max(224, (int(params.get("img_size", 518)) // 14) * 14)
        self.model = _load_dinov2_vitb14_backbone(models_dir, self.img_size, self.device)
        self.ref_grids: list[Any] = []
        self.ref_cls: list[Any] = []
        self.ok_sample_count: int = 0
        if ok_paths:
            self.fit_ok(ok_paths)

    def _extract_grid_and_cls(self, bgr: Any) -> tuple[Any, Any]:
        import torch
        import torch.nn.functional as F

        tensor = _preprocess_imagenet_tensor(bgr, self.img_size, self.device)
        grid = self.img_size // 14
        n_patches = grid * grid
        with torch.no_grad():
            patches = None
            cls_tok = None
            if hasattr(self.model, "get_intermediate_layers"):
                try:
                    raw_layers = self.model.get_intermediate_layers(
                        tensor, n=[5, 8, 11], reshape=False, return_prefix_tokens=True
                    )
                    patch_list = []
                    last_prefix = None
                    for item in raw_layers:
                        if isinstance(item, tuple) and len(item) >= 2:
                            patch_tok, prefix_tok = item[0], item[1]
                            patch_list.append(
                                F.normalize(patch_tok[:, -n_patches:, :].float(), dim=-1)
                            )
                            last_prefix = prefix_tok
                        else:
                            patch_list.append(F.normalize(item[:, -n_patches:, :].float(), dim=-1))
                    if patch_list:
                        patches = F.normalize(
                            torch.stack(patch_list, dim=0).mean(dim=0).squeeze(0), dim=-1
                        )
                    if last_prefix is not None:
                        cls_tok = F.normalize(last_prefix[:, 0, :].squeeze(0).float(), dim=-1)
                except Exception:
                    try:
                        layers = self.model.get_intermediate_layers(
                            tensor, n=[5, 8, 11], reshape=False
                        )
                        stacked = torch.stack(
                            [
                                F.normalize(layer[:, -n_patches:, :].float(), dim=-1)
                                for layer in layers
                            ],
                            dim=0,
                        )
                        patches = F.normalize(stacked.mean(dim=0).squeeze(0), dim=-1)
                    except Exception:
                        patches = None
            if patches is None or cls_tok is None:
                feats = self.model.forward_features(tensor)
                if patches is None:
                    patches = F.normalize(feats[:, -n_patches:, :].squeeze(0).float(), dim=-1)
                if cls_tok is None:
                    cls_tok = F.normalize(feats[:, 0, :].squeeze(0).float(), dim=-1)
        return (
            patches.reshape(grid, grid, -1).cpu().numpy(),
            cls_tok.cpu().numpy(),
        )

    def fit_ok(self, ok_paths: list[str]) -> int:
        grids, clss = [], []
        for p in ok_paths:
            try:
                g, c = self._extract_grid_and_cls(_read_bgr(p))
                grids.append(g)
                clss.append(c)
            except Exception as exc:
                log.warning("MuSc skipping unreadable reference sample %s: %s", p, exc)
        self.ref_grids = grids
        self.ref_cls = clss
        self.ok_sample_count = len(grids)
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.ref_grids = []
        self.ref_cls = []
        self.ok_sample_count = 0

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del points
        import numpy as np

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        grid_f, cls_f = self._extract_grid_and_cls(bgr)

        peer_grids = list(self.ref_grids)
        peer_cls = list(self.ref_cls)
        if ok_paths:
            peer_grids, peer_cls = [], []
            for p in ok_paths:
                with contextlib.suppress(Exception):
                    pg, pc = self._extract_grid_and_cls(_read_bgr(p))
                    peer_grids.append(pg)
                    peer_cls.append(pc)

        all_grids = [grid_f, *peer_grids]
        all_cls = np.stack([cls_f, *peer_cls], axis=0) if peer_cls else None
        r_list = eff.get("r_list") or [1, 3, 5]
        maps = musc_score_batch(all_grids, all_cls, r_list=r_list)
        boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
            maps[0],
            w,
            h,
            score_threshold=float(eff.get("score_threshold", 0.45)),
            min_area=int(eff.get("min_area", 120)),
            max_boxes=int(eff.get("max_boxes", 3)),
            default_label=str(eff.get("default_label", "defect")),
            source_model="musc",
        )
        raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(maps[0])
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "heatmap_b64": heatmap_b64,
            "raw_heatmap_b64": raw_hm_b64,
            "raw_heatmap_shape": raw_hm_shape,
            "max_score": max_score,
        }

    def infer_batch(
        self,
        items: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        import numpy as np

        eff = _merge_params(self.params, params)
        if not items:
            return []
        r_list = eff.get("r_list") or [1, 3, 5]

        valid_entries: list[tuple[int, dict[str, Any], int, int, Any, Any]] = []
        errors: dict[int, str] = {}
        for idx, it in enumerate(items):
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                g, c = self._extract_grid_and_cls(bgr)
                valid_entries.append((idx, it, w, h, g, c))
            except Exception as exc:
                errors[idx] = str(exc)

        score_maps: dict[int, Any] = {}
        if valid_entries:
            grids = [e[4] for e in valid_entries] + list(self.ref_grids)
            clss = np.stack([e[5] for e in valid_entries] + list(self.ref_cls), axis=0)
            maps = musc_score_batch(grids, clss, r_list=r_list)
            for pos, entry in enumerate(valid_entries):
                score_maps[entry[0]] = maps[pos]

        results: list[dict[str, Any]] = []
        valid_by_idx = {e[0]: e for e in valid_entries}
        for idx, it in enumerate(items):
            if idx in errors:
                results.append({"id": it.get("id"), "ok": False, "error": errors[idx]})
                continue
            _, _, w, h, _, _ = valid_by_idx[idx]
            item_eff = _merge_params(eff, it.get("params"))
            boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
                score_maps[idx],
                w,
                h,
                score_threshold=_param_float(item_eff, "score_threshold", 0.45),
                min_area=_param_int(item_eff, "min_area", 120),
                max_boxes=_param_int(item_eff, "max_boxes", 3),
                default_label=str(item_eff.get("default_label", "defect")),
                source_model="musc",
            )
            raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(score_maps[idx])
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "heatmap_b64": heatmap_b64,
                    "raw_heatmap_b64": raw_hm_b64,
                    "raw_heatmap_shape": raw_hm_shape,
                    "max_score": max_score,
                }
            )
        return results


# ---------------------------------------------------------------------------
# 3. Anomalib 工业级异常检测（真正按 algorithm 路由：PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA）


def _greedy_coreset_indices(feats: Any, target_size: int) -> Any:
    """Fast approximate k-center greedy coreset subsampling on (N, D) L2-normalized numpy array."""
    import numpy as np

    n = feats.shape[0]
    if n <= target_size:
        return np.arange(n, dtype=np.int64)
    # Pre-reduce extremely large pools uniformly before greedy selection to bound latency.
    pool_limit = max(target_size * 4, 8000)
    pool_idx = (
        np.linspace(0, n - 1, pool_limit).astype(np.int64)
        if n > pool_limit
        else np.arange(n, dtype=np.int64)
    )
    pool = feats[pool_idx]
    m = pool.shape[0]
    chosen = np.empty(target_size, dtype=np.int64)
    chosen[0] = 0
    min_dist = np.full(m, np.inf, dtype=np.float32)
    # Limit exact greedy passes to 256 anchors, then stratified-fill remainder for fast CPU/GPU fit.
    greedy_steps = min(target_size, 256)
    for step in range(1, greedy_steps):
        last = pool[chosen[step - 1]]
        dist = 1.0 - (pool @ last)
        min_dist = np.minimum(min_dist, dist)
        chosen[step] = int(np.argmax(min_dist))
    if greedy_steps < target_size:
        rem_mask = np.ones(m, dtype=bool)
        rem_mask[chosen[:greedy_steps]] = False
        rem_indices = np.flatnonzero(rem_mask)
        pick = np.linspace(0, len(rem_indices) - 1, target_size - greedy_steps).astype(np.int64)
        chosen[greedy_steps:] = rem_indices[pick]
    return pool_idx[chosen]


def _pca_foreground_mask(patches_np: Any, grid: int) -> Any:
    """AnomalyDINO-style PCA 1st-component foreground mask separating object from uniform background."""
    import numpy as np

    xc = patches_np - patches_np.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(xc.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    pc1 = xc @ eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    # Assume border patches belong mostly to background to pick foreground sign.
    pc1_grid = pc1.reshape(grid, grid)
    border = np.concatenate([pc1_grid[0, :], pc1_grid[-1, :], pc1_grid[:, 0], pc1_grid[:, -1]])
    if float(np.median(border)) > float(np.median(pc1_grid)):
        pc1 = -pc1
    thresh = float(np.percentile(pc1, 20))
    mask = pc1 >= thresh
    if int(np.sum(mask)) < max(4, grid):
        return np.ones(patches_np.shape[0], dtype=bool)
    return mask


class AnomalibRunner:
    SUPPORTED_ALGORITHMS = ("patchcore", "anomalydino", "dinomaly", "anomalyvfm", "winclip", "cfa")

    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        ok_paths: list[str],
        *,
        device: str | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.params = params
        self.algorithm = self._normalize_algorithm(params.get("algorithm"))
        req_size = int(params.get("image_size") or params.get("img_size") or 518)
        self.img_size = max(224, (req_size // 14) * 14)
        self.model = _load_dinov2_vitb14_backbone(models_dir, self.img_size, self.device)
        self.memory_bank: Any = None
        self.anomalydino_bank: Any = None
        self.dinomaly_subspace: dict[str, Any] | None = None
        self.cfa_center: Any = None
        self.cfa_radius: float = 0.2
        self.ok_sample_count: int = 0
        self.ok_global_feats: Any = None
        self.ok_orig_indices: list[int] = []
        self.ok_kept_paths: list[str] = []
        self.calibration: dict[str, Any] | None = None
        if ok_paths:
            self.fit_ok(ok_paths)

    @classmethod
    def _normalize_algorithm(cls, raw: Any) -> str:
        alg = str(raw or "patchcore").strip().lower()
        return alg if alg in cls.SUPPORTED_ALGORITHMS else "patchcore"

    def _extract_tokens(self, bgr: Any, *, multi_layer: bool = False) -> tuple[Any, int]:
        import torch
        import torch.nn.functional as F

        tensor = _preprocess_imagenet_tensor(bgr, self.img_size, self.device)
        grid = self.img_size // 14
        n_patches = grid * grid
        with torch.no_grad():
            if multi_layer and hasattr(self.model, "get_intermediate_layers"):
                try:
                    layers = self.model.get_intermediate_layers(tensor, n=[3, 7, 11], reshape=False)
                    parts = [
                        F.normalize(layer[:, -n_patches:, :].squeeze(0).float(), dim=-1)
                        for layer in layers
                    ]
                    patches = F.normalize(torch.stack(parts, dim=0).mean(dim=0), dim=-1)
                    return patches, grid
                except Exception:
                    pass
            feats = self.model.forward_features(tensor)
            patches = F.normalize(feats[:, -n_patches:, :].squeeze(0).float(), dim=-1)
        return patches, grid

    def _extract_single_and_multi(self, bgr: Any) -> tuple[Any, Any, int]:
        import torch
        import torch.nn.functional as F

        tensor = _preprocess_imagenet_tensor(bgr, self.img_size, self.device)
        grid = self.img_size // 14
        n_patches = grid * grid
        with torch.no_grad():
            if hasattr(self.model, "get_intermediate_layers"):
                try:
                    layers = self.model.get_intermediate_layers(tensor, n=[3, 7, 11], reshape=False)
                    parts = [
                        F.normalize(layer[:, -n_patches:, :].squeeze(0).float(), dim=-1)
                        for layer in layers
                    ]
                    if parts:
                        p_single = parts[-1]
                        p_multi = F.normalize(torch.stack(parts, dim=0).mean(dim=0), dim=-1)
                        return p_single, p_multi, grid
                except Exception:
                    pass
            feats = self.model.forward_features(tensor)
            patches = F.normalize(feats[:, -n_patches:, :].squeeze(0).float(), dim=-1)
        return patches, patches, grid

    def _match_nearest_ok(
        self, patches: Any, ok_globals: Any, ok_orig_indices: Sequence[int]
    ) -> tuple[int | None, float | None, int | None]:
        import numpy as np

        if ok_globals is None or len(ok_orig_indices) == 0:
            return None, None, None
        g = patches.detach().cpu().numpy().mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(g))
        if n > 1e-6:
            g = g / n
        sims = ok_globals @ g
        best_pos = int(np.argmax(sims))
        best_score = round(float(sims[best_pos]), 4)
        return int(ok_orig_indices[best_pos]), best_score, best_pos

    def _fit_all_structures(self, ok_paths: list[str]) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch

        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        unique_paths, orig_indices, dedup_removed = industrial_ops.dedupe_ok_paths(ok_paths)

        single_banks: list[Any] = []
        multi_banks: list[Any] = []
        dino_fg_banks: list[Any] = []
        global_vecs: list[Any] = []
        kept_orig_indices: list[int] = []
        kept_paths: list[str] = []
        grid_last = self.img_size // 14

        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                p_single, p_multi, grid_last = self._extract_single_and_multi(bgr_f)
                p_single_np = p_single.cpu().numpy()
                single_banks.append(p_single_np)
                multi_banks.append(p_multi.cpu().numpy())

                gv = p_single_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                global_vecs.append(gv / gn if gn > 1e-6 else gv)
                kept_orig_indices.append(orig_idx)
                kept_paths.append(p)

                # AnomalyDINO: foreground-masked + horizontal-flip multi-view augmentation.
                fg = _pca_foreground_mask(p_single_np, grid_last)
                dino_fg_banks.append(p_single_np[fg])
                flipped = cv2.flip(bgr_f, 1)
                p_flip, _ = self._extract_tokens(flipped, multi_layer=False)
                p_flip_np = p_flip.cpu().numpy()
                fg_flip = _pca_foreground_mask(p_flip_np, grid_last)
                dino_fg_banks.append(p_flip_np[fg_flip])
            except Exception as exc:
                log.warning("Anomalib skipping unreadable OK sample %s: %s", p, exc)

        if not single_banks:
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 Anomalib 模板")

        max_bank = int(self.params.get("coreset_size", 15000))

        # 1. PatchCore greedy coreset memory bank.
        full_single = np.concatenate(single_banks, axis=0)
        core_idx = _greedy_coreset_indices(full_single, min(max_bank, full_single.shape[0]))
        pc_bank = torch.from_numpy(full_single[core_idx]).to(self.device)

        # 2. AnomalyDINO foreground-masked multi-view bank.
        full_fg = np.concatenate(dino_fg_banks, axis=0)
        if full_fg.shape[0] > max_bank:
            fg_idx = np.linspace(0, full_fg.shape[0] - 1, max_bank).astype(np.int64)
            full_fg = full_fg[fg_idx]
        ad_bank = torch.from_numpy(full_fg).to(self.device)

        # 3. Dinomaly / AnomalyVFM multi-layer reconstruction subspace.
        full_multi = np.concatenate(multi_banks, axis=0)
        if full_multi.shape[0] > max_bank:
            m_idx = np.linspace(0, full_multi.shape[0] - 1, max_bank).astype(np.int64)
            full_multi = full_multi[m_idx]
        dinomaly_sub = fit_subspacead_pca(
            full_multi, pca_ev=float(self.params.get("pca_ev", 0.985))
        )

        # 4. CFA coupled hypersphere center + radius.
        center_np = full_single.mean(axis=0, keepdims=True)
        center_norm = center_np / np.maximum(
            np.linalg.norm(center_np, axis=-1, keepdims=True), 1e-6
        )
        dists_to_c = np.linalg.norm(full_single - center_norm, axis=-1)
        radius = float(np.percentile(dists_to_c, 90))
        cfa_center = torch.from_numpy(center_norm.astype(np.float32)).to(self.device)
        ok_globals = np.stack(global_vecs, axis=0).astype(np.float32)

        # 5. Leave-one-out OK auto-calibration (Spec Stage 2.2)
        cal_mode = _resolve_calibration_mode(self.params)
        thr_mult = _param_float(self.params, "threshold_multiplier", 1.0)
        fallback_thr = _param_float(self.params, "score_threshold", 0.50)

        ok_peaks: list[float] = []
        n_ok = len(single_banks)
        loo_unavailable = self.algorithm not in ("dinomaly", "anomalyvfm") and n_ok <= 1
        if not loo_unavailable:
            for idx_i in range(n_ok):
                if self.algorithm in ("dinomaly", "anomalyvfm"):
                    s_map = score_subspacead_pca(multi_banks[idx_i], dinomaly_sub).reshape(
                        grid_last, grid_last
                    )
                else:
                    others = [single_banks[j] for j in range(n_ok) if j != idx_i]
                    other_mat = np.concatenate(others, axis=0)
                    if other_mat.shape[0] > 4096:
                        sel = np.linspace(0, other_mat.shape[0] - 1, 4096).astype(np.int64)
                        other_mat = other_mat[sel]
                    sim = single_banks[idx_i] @ other_mat.T
                    if self.algorithm == "anomalydino":
                        k = min(3, other_mat.shape[0])
                        topk = np.partition(sim, -k, axis=-1)[:, -k:]
                        d = np.clip(1.0 - np.mean(topk, axis=-1), 0.0, 2.0)
                        fg_i = _pca_foreground_mask(single_banks[idx_i], grid_last)
                        s_map = np.where(fg_i, d, d * 0.35).reshape(grid_last, grid_last)
                    elif self.algorithm == "cfa":
                        c_dist = np.linalg.norm(single_banks[idx_i] - center_norm, axis=-1)
                        excess = np.clip((c_dist - max(radius, 0.1)) / max(radius, 0.15), 0.0, 2.0)
                        nn_dist = np.clip(1.0 - np.max(sim, axis=-1), 0.0, 2.0)
                        s_map = (0.5 * excess + 0.5 * nn_dist).reshape(grid_last, grid_last)
                    else:
                        # PatchCore soft-reweighted k=5 neighborhood dispersion (matches _score_by_algorithm).
                        k = min(5, other_mat.shape[0])
                        topk_sim = np.sort(np.partition(sim, -k, axis=-1)[:, -k:], axis=-1)[:, ::-1]
                        dists = np.clip(1.0 - topk_sim, 0.0, 2.0)
                        nearest = dists[:, 0]
                        shifted = (dists - np.max(dists, axis=-1, keepdims=True)) * 4.0
                        exp_w = np.exp(shifted)
                        weights = exp_w[:, 0] / np.maximum(np.sum(exp_w, axis=-1), 1e-8)
                        s_map = np.clip(
                            nearest * (1.0 - 0.35 * weights) + 0.35 * np.mean(dists, axis=-1),
                            0.0,
                            2.0,
                        ).reshape(grid_last, grid_last)
                ok_peaks.append(float(np.max(s_map)))

        eff_cal_mode = "manual" if (cal_mode == "manual" or loo_unavailable) else cal_mode
        user_thr_f = fallback_thr if eff_cal_mode == "manual" else None
        calib = industrial_ops.calibrate_ok_threshold(
            ok_peaks,
            mode=eff_cal_mode,
            multiplier=thr_mult,
            user_threshold=user_thr_f,
            ok_dedup_removed=dedup_removed,
            model=f"anomalib:{self.algorithm}",
            algorithm=self.algorithm,
            backbone="dinov2_vitb14",
            image_size=self.img_size,
            aug_filter=aug_filter,
            aug_filter_kernel=aug_kernel if aug_filter not in ("", "none", "off") else 0,
            align_impl=str(self.params.get("align_impl", "none")),
        )
        if loo_unavailable:
            calib["ok_count"] = n_ok

        return {
            "memory_bank": pc_bank,
            "anomalydino_bank": ad_bank,
            "dinomaly_subspace": dinomaly_sub,
            "cfa_center": cfa_center,
            "cfa_radius": max(radius, 0.1),
            "ok_used": n_ok,
            "ok_globals": ok_globals,
            "ok_orig_indices": kept_orig_indices,
            "ok_kept_paths": kept_paths,
            "calibration": calib,
        }

    def fit_ok(self, ok_paths: list[str]) -> int:
        fitted = self._fit_all_structures(ok_paths)
        self.memory_bank = fitted["memory_bank"]
        self.anomalydino_bank = fitted["anomalydino_bank"]
        self.dinomaly_subspace = fitted["dinomaly_subspace"]
        self.cfa_center = fitted["cfa_center"]
        self.cfa_radius = fitted["cfa_radius"]
        self.ok_sample_count = int(fitted["ok_used"])
        self.ok_global_feats = fitted["ok_globals"]
        self.ok_orig_indices = list(fitted["ok_orig_indices"])
        self.ok_kept_paths = list(fitted["ok_kept_paths"])
        self.calibration = fitted["calibration"]
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.anomalydino_bank = None
        self.dinomaly_subspace = None
        self.cfa_center = None
        self.cfa_radius = 0.2
        self.ok_sample_count = 0
        self.ok_global_feats = None
        self.ok_orig_indices = []
        self.ok_kept_paths = []
        self.calibration = None

    def _score_by_algorithm(
        self,
        algorithm: str,
        bgr: Any,
        state: dict[str, Any],
    ) -> Any:
        import numpy as np
        import torch

        alg = self._normalize_algorithm(algorithm)

        if alg == "winclip":
            # WinCLIP: multi-scale windowed local contrast (works zero-shot or fused with OK bank).
            patches, grid = self._extract_tokens(bgr, multi_layer=True)
            grid_np = patches.cpu().numpy().reshape(grid, grid, -1)
            local_map = musc_score_batch([grid_np], r_list=(1, 3, 5))[0]
            bank = state.get("memory_bank")
            if bank is not None:
                with torch.no_grad():
                    sim = torch.matmul(patches, bank.T)
                    k = min(3, int(bank.shape[0]))
                    topk_sim, _ = torch.topk(sim, k=k, dim=-1)
                    ref_map = (
                        (1.0 - topk_sim.mean(dim=-1))
                        .clamp(0.0, 2.0)
                        .reshape(grid, grid)
                        .cpu()
                        .numpy()
                    )
                return (0.55 * ref_map + 0.45 * local_map).astype(np.float32)
            return local_map

        if state.get("memory_bank") is None:
            raise RuntimeError(
                f"Anomalib ({alg}) 模板尚未初始化，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
            )

        if alg in ("dinomaly", "anomalyvfm"):
            patches, grid = self._extract_tokens(bgr, multi_layer=True)
            sub = state["dinomaly_subspace"]
            scores = score_subspacead_pca(patches.cpu().numpy(), sub)
            return scores.reshape(grid, grid)

        if alg == "anomalydino":
            patches, grid = self._extract_tokens(bgr, multi_layer=False)
            p_np = patches.cpu().numpy()
            fg_mask = _pca_foreground_mask(p_np, grid)
            bank = state["anomalydino_bank"]
            with torch.no_grad():
                sim = torch.matmul(patches, bank.T)
                k = min(3, int(bank.shape[0]))
                topk_sim, _ = torch.topk(sim, k=k, dim=-1)
                dist = (1.0 - topk_sim.mean(dim=-1)).clamp(0.0, 2.0).cpu().numpy()
            # Dampen background noise outside foreground object mask.
            dist = np.where(fg_mask, dist, dist * 0.35)
            return dist.reshape(grid, grid).astype(np.float32)

        if alg == "cfa":
            patches, grid = self._extract_tokens(bgr, multi_layer=False)
            center = state["cfa_center"]
            radius = float(state["cfa_radius"])
            bank = state["memory_bank"]
            with torch.no_grad():
                c_dist = torch.norm(patches - center, dim=-1)
                excess = torch.clamp((c_dist - radius) / max(radius, 0.15), 0.0, 2.0)
                sim = torch.matmul(patches, bank.T)
                nn_dist = (1.0 - sim.max(dim=-1).values).clamp(0.0, 2.0)
                combined = (0.5 * excess + 0.5 * nn_dist).reshape(grid, grid).cpu().numpy()
            return combined.astype(np.float32)

        # Default: PatchCore greedy coreset kNN with soft neighborhood reweighting.
        patches, grid = self._extract_tokens(bgr, multi_layer=False)
        bank = state["memory_bank"]
        with torch.no_grad():
            sim = torch.matmul(patches, bank.T)
            k = min(5, int(bank.shape[0]))
            topk_sim, _ = torch.topk(sim, k=k, dim=-1)
            dists = (1.0 - topk_sim).clamp(0.0, 2.0)
            nearest = dists[:, 0]
            # PatchCore soft reweighting by k-nearest dispersion.
            weights = torch.softmax(dists * 4.0, dim=-1)[:, 0]
            score = (nearest * (1.0 - 0.35 * weights) + 0.35 * dists.mean(dim=-1)).clamp(0.0, 2.0)
            return score.reshape(grid, grid).cpu().numpy().astype(np.float32)

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del points
        eff = _merge_params(self.params, params)
        alg = self._normalize_algorithm(eff.get("algorithm", self.algorithm))
        bgr_orig = _read_bgr(path)
        h, w = int(bgr_orig.shape[0]), int(bgr_orig.shape[1])

        state: dict[str, Any] = {
            "memory_bank": self.memory_bank,
            "anomalydino_bank": self.anomalydino_bank,
            "dinomaly_subspace": self.dinomaly_subspace,
            "cfa_center": self.cfa_center,
            "cfa_radius": self.cfa_radius,
            "ok_globals": self.ok_global_feats,
            "ok_orig_indices": self.ok_orig_indices,
            "ok_kept_paths": self.ok_kept_paths,
            "calibration": self.calibration,
        }
        if ok_paths:
            state = self._fit_all_structures(ok_paths)

        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = int(eff.get("aug_filter_kernel", 3) or 3)
        bgr_proc = industrial_ops.apply_aug_filter(bgr_orig, aug_filter, aug_kernel)

        # Match nearest OK reference once per NG image via DINOv2 global embeddings.
        nearest_ok_idx = None
        nearest_ok_score = None
        nearest_pos = None
        if state.get("ok_globals") is not None and len(state.get("ok_orig_indices") or []) > 0:
            p_init, _ = self._extract_tokens(bgr_proc, multi_layer=False)
            nearest_ok_idx, nearest_ok_score, nearest_pos = self._match_nearest_ok(
                p_init, state["ok_globals"], state["ok_orig_indices"]
            )

        # Optional contour / SIFT alignment to nearest OK reference.
        align_impl = str(eff.get("align_impl", "none")).strip().lower()
        affine_m = None
        did_align = False
        score_bgr = bgr_proc
        kept_paths = state.get("ok_kept_paths") or []
        if (
            align_impl not in ("", "none", "off")
            and nearest_pos is not None
            and nearest_pos < len(kept_paths)
        ):
            try:
                ref_bgr = _read_bgr(kept_paths[nearest_pos])
                aligned_bgr, affine_m, did_align = industrial_ops.align_image_to_reference(
                    bgr_orig, ref_bgr, align_impl
                )
                if did_align:
                    score_bgr = industrial_ops.apply_aug_filter(aligned_bgr, aug_filter, aug_kernel)
            except Exception:
                affine_m = None
                did_align = False

        dist = self._score_by_algorithm(alg, score_bgr, state)

        calib = state.get("calibration")
        cal_mode = _resolve_calibration_mode(eff)
        thr_mult = _param_float(eff, "threshold_multiplier", 1.0)
        if (
            cal_mode != "manual"
            and calib
            and str(calib.get("method", "")).strip().lower() != "manual"
            and float(calib.get("threshold", 0.0)) > 0
        ):
            eff_thr = float(calib["threshold"]) * thr_mult
        else:
            eff_thr = _param_float(eff, "score_threshold", 0.50)

        boxes, masks_b64, heatmap_b64, max_score = industrial_ops.extract_boxes_from_raw_heatmap(
            dist,
            w,
            h,
            threshold=eff_thr,
            peak_window=_param_int(eff, "peak_window", 3),
            box_source=str(eff.get("box_source", "mask")),
            heat_ratio=_param_float(eff, "heat_ratio", 0.55),
            min_core_ratio=_param_float(eff, "min_core_ratio", 0.0),
            min_area=_param_int(eff, "min_area", 120),
            min_box_frac=_param_float(eff, "min_box_frac", 0.0002),
            max_box_frac=_param_float(eff, "max_box_frac", 0.70),
            nms_iou=_param_float(eff, "nms_iou", 0.40),
            contain_thr=_param_float(eff, "contain_thr", 0.85),
            max_boxes=_param_int(eff, "max_boxes", 10),
            default_label=str(eff.get("default_label", "defect")),
            source_model="anomalib",
        )
        if did_align and affine_m is not None:
            dist, boxes, masks_b64 = industrial_ops.invert_aligned_map_and_boxes(
                dist, boxes, masks_b64, affine_m, w, h
            )
            heatmap_b64, max_score = industrial_ops.render_heatmap_png_b64(dist, w, h)

        raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(dist)
        res: dict[str, Any] = {
            "ok": True,
            "width": w,
            "height": h,
            "algorithm": alg,
            "boxes": boxes,
            "masks_b64": masks_b64,
            "heatmap_b64": heatmap_b64,
            "raw_heatmap_b64": raw_hm_b64,
            "raw_heatmap_shape": raw_hm_shape,
            "max_score": max_score,
            "aligned": did_align,
        }
        if nearest_ok_idx is not None:
            res["nearest_ok_index"] = nearest_ok_idx
            res["nearest_ok_score"] = nearest_ok_score
        return res


# ---------------------------------------------------------------------------
# 4. LLMDet（CVPR 2025 Highlight，Apache-2.0，HuggingFace 原生零样本开放检测）


class LLMDetRunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "llmdet"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 LLMDet 权重目录：{model_dir}")
        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(self.device)
        self.model.eval()

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths, points
        import cv2
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        labels = _split_labels(eff.get("caption") or eff.get("labels"), default="defect")
        box_thresh = float(eff.get("box_threshold", 0.30))
        text_thresh = float(eff.get("text_threshold", 0.25))
        max_boxes = int(eff.get("max_boxes", 25))

        try:
            inputs = self.processor(images=pil, text=[labels], return_tensors="pt").to(self.device)
        except Exception:
            caption = " . ".join(labels).lower()
            if not caption.endswith("."):
                caption += "."
            inputs = self.processor(images=pil, text=caption, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        post = _postprocess_grounded_od(
            self.processor,
            outputs,
            inputs.get("input_ids"),
            box_threshold=box_thresh,
            text_threshold=text_thresh,
            target_sizes=[(h, w)],
            text_labels=[labels],
        )
        out_labels = post.get("text_labels")
        if out_labels is None:
            out_labels = post.get("labels")
        if out_labels is None:
            out_labels = []
        if hasattr(out_labels, "tolist"):
            out_labels = out_labels.tolist()
        boxes: list[dict[str, Any]] = []
        for xyxy, score, label in zip(
            post["boxes"].tolist(), post["scores"].tolist(), out_labels, strict=False
        ):
            x1, y1, x2, y2 = xyxy
            boxes.append(
                {
                    "x1": round(max(0.0, min(float(w), x1)), 2),
                    "y1": round(max(0.0, min(float(h), y1)), 2),
                    "x2": round(max(0.0, min(float(w), x2)), 2),
                    "y2": round(max(0.0, min(float(h), y2)), 2),
                    "label": _resolve_grounded_label(label, labels, labels[0]),
                    "score": round(float(score), 4),
                    "source_model": "llmdet",
                }
            )
        boxes.sort(key=lambda b: b["score"], reverse=True)
        return {"ok": True, "width": w, "height": h, "boxes": boxes[: max(1, max_boxes)]}


# ---------------------------------------------------------------------------
# 5. GroundingDINO 开放词表检测


class GroundingDINORunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.params = params
        self.mode = ""
        self.model: Any = None
        self.processor: Any = None

        hf_dir = models_dir / "groundingdino-hf"
        pth_file = models_dir / "groundingdino_swint_ogc.pth"
        bert_dir = models_dir / "bert-base-uncased"

        if hf_dir.is_dir() and any(hf_dir.iterdir()):
            self._load_hf(hf_dir)
        elif pth_file.is_file() and bert_dir.is_dir():
            self._load_classic(pth_file, bert_dir)
        else:
            raise RuntimeError(
                f"缺少 GroundingDINO 权重：请放置 {pth_file} 与 {bert_dir}/（或 {hf_dir}/）"
            )

    def _load_hf(self, hf_dir: Path) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(str(hf_dir), local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(hf_dir), local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.mode = "hf"

    def _load_classic(self, pth_file: Path, bert_dir: Path) -> None:
        try:
            import torch
            from groundingdino.models import build_model
            from groundingdino.util.slconfig import SLConfig
            from groundingdino.util.utils import clean_state_dict

            cfg_candidates = [
                pth_file.parent / "GroundingDINO_SwinT_OGC_local.py",
                pth_file.parent.parent / "configs" / "GroundingDINO_SwinT_OGC_local.py",
            ]
            cfg_path = next((c for c in cfg_candidates if c.is_file()), None)
            if cfg_path is None:
                import groundingdino

                cfg_path = (
                    Path(groundingdino.__file__).parent / "config" / "GroundingDINO_SwinT_OGC.py"
                )
            args = SLConfig.fromfile(str(cfg_path))
            args.device = self.device
            args.text_encoder_type = str(bert_dir)
            model = build_model(args)
            checkpoint = torch.load(str(pth_file), map_location="cpu")
            model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
            model.eval().to(self.device)
            self.model = model
            self.mode = "classic"
        except Exception as exc:
            raise RuntimeError(
                f"加载 GroundingDINO 经典权重失败（{exc}）。"
                "请确认训练节点已安装 groundingdino 或放置 HuggingFace 格式权重目录 groundingdino-hf/"
            ) from exc

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths, points
        import cv2
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        caption_labels = _split_labels(eff.get("caption"), default="defect")
        caption = str(eff.get("caption") or "defect").strip().lower()
        if not caption.endswith("."):
            caption += "."
        box_thresh = float(eff.get("box_threshold", 0.30))
        text_thresh = float(eff.get("text_threshold", 0.25))
        max_boxes = int(eff.get("max_boxes", 20))

        boxes: list[dict[str, Any]] = []
        if self.mode == "hf":
            inputs = self.processor(images=pil, text=caption, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            post = _postprocess_grounded_od(
                self.processor,
                outputs,
                inputs.get("input_ids"),
                box_threshold=box_thresh,
                text_threshold=text_thresh,
                target_sizes=[(h, w)],
                text_labels=[caption_labels],
            )
            labels = post.get("text_labels")
            if labels is None:
                labels = post.get("labels")
            if labels is None:
                labels = []
            if hasattr(labels, "tolist"):
                labels = labels.tolist()
            for xyxy, score, label in zip(
                post["boxes"].tolist(), post["scores"].tolist(), labels, strict=False
            ):
                x1, y1, x2, y2 = xyxy
                boxes.append(
                    {
                        "x1": round(max(0.0, min(float(w), x1)), 2),
                        "y1": round(max(0.0, min(float(h), y1)), 2),
                        "x2": round(max(0.0, min(float(w), x2)), 2),
                        "y2": round(max(0.0, min(float(h), y2)), 2),
                        "label": _resolve_grounded_label(label, caption_labels, "object"),
                        "score": round(float(score), 4),
                        "source_model": "groundingdino",
                    }
                )
        else:
            import groundingdino.datasets.transforms as T
            from groundingdino.util.inference import predict

            transform = T.Compose(
                [
                    T.RandomResize([800], max_size=1333),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            tensor, _ = transform(pil, None)
            raw_boxes, logits, phrases = predict(
                model=self.model,
                image=tensor,
                caption=caption,
                box_threshold=box_thresh,
                text_threshold=text_thresh,
                device=self.device,
            )
            for (cx, cy, bw, bh), score, phrase in zip(
                raw_boxes.tolist(), logits.tolist(), phrases, strict=False
            ):
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                x2 = (cx + bw / 2.0) * w
                y2 = (cy + bh / 2.0) * h
                boxes.append(
                    {
                        "x1": round(max(0.0, min(float(w), x1)), 2),
                        "y1": round(max(0.0, min(float(h), y1)), 2),
                        "x2": round(max(0.0, min(float(w), x2)), 2),
                        "y2": round(max(0.0, min(float(h), y2)), 2),
                        "label": str(phrase).strip() or "object",
                        "score": round(float(score), 4),
                        "source_model": "groundingdino",
                    }
                )

        boxes.sort(key=lambda b: b["score"], reverse=True)
        return {"ok": True, "width": w, "height": h, "boxes": boxes[: max(1, max_boxes)]}


# ---------------------------------------------------------------------------
# 6. YOLOE-26（Ultralytics 8.4 原生实时开放词表检测+分割：文本 / SAVPE 视觉提示 / Prompt-Free）


def _normalize_box_exemplars(raw_boxes: Any, default_label: str = "object") -> list[dict[str, Any]]:
    """Normalize exemplar boxes from either list[dict] or list[[x1, y1, x2, y2]]."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw_boxes, list):
        return out
    for idx, item in enumerate(raw_boxes):
        if isinstance(item, dict):
            if not all(k in item for k in ("x1", "y1", "x2", "y2")):
                continue
            x1, y1, x2, y2 = (
                float(item["x1"]),
                float(item["y1"]),
                float(item["x2"]),
                float(item["y2"]),
            )
            lbl = str(item.get("label") or "").strip() or (
                default_label if default_label else f"exemplar_{idx}"
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 4:
            x1, y1, x2, y2 = (
                float(item[0]),
                float(item[1]),
                float(item[2]),
                float(item[3]),
            )
            lbl = default_label if default_label else f"exemplar_{idx}"
        else:
            continue
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": lbl})
    return out


class YOLOE26Runner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLOE

        self.device = _pick_device(device)
        self.params = params
        self.yoloe_dir = models_dir / "yoloe26"
        self.main_ckpt = self.yoloe_dir / "yoloe-26s-seg.pt"
        self.pf_ckpt = self.yoloe_dir / "yoloe-26s-seg-pf.pt"
        self.clip_ckpt = self.yoloe_dir / "mobileclip2_b.ts"

        if not self.main_ckpt.is_file() and not self.pf_ckpt.is_file():
            raise RuntimeError(f"缺少 YOLOE-26 权重文件：{self.main_ckpt}")

        self._cls = YOLOE
        self._active_ckpt: Path | None = None
        self.model: Any = None
        self._last_classes: tuple[str, ...] | None = None
        self._last_prompt_mode: str | None = None

        prompt_mode = str(params.get("prompt_mode", "text")).strip().lower()
        self._ensure_model(prompt_mode)

    def _ensure_model(self, prompt_mode: str) -> None:
        if prompt_mode == "prompt_free":
            if not self.pf_ckpt.is_file():
                raise RuntimeError(
                    f"YOLOE-26 Prompt-Free 模式需要专用权重文件：{self.pf_ckpt}（请在模型管理中下载完整 YOLOE-26 权重）"
                )
            want = self.pf_ckpt
        else:
            if not self.main_ckpt.is_file():
                raise RuntimeError(
                    f"YOLOE-26 {prompt_mode} 模式需要基础权重文件：{self.main_ckpt}（不支持回退到 prompt-free 权重）"
                )
            want = self.main_ckpt

        if self.model is None or self._active_ckpt != want:
            self.model = self._cls(str(want))
            self._active_ckpt = want
            self._last_classes = None
            self._last_prompt_mode = prompt_mode
            return

        # Ultralytics caches model.predictor across predict() calls; switching between
        # visual (YOLOEVPSegPredictor) and text/prompt_free modes must reset predictor state.
        if self._last_prompt_mode != prompt_mode:
            if hasattr(self.model, "predictor"):
                self.model.predictor = None
            if prompt_mode == "text":
                self._last_classes = None
            self._last_prompt_mode = prompt_mode

    def _apply_text_classes(self, classes: list[str]) -> None:
        key = tuple(classes)
        if self._last_classes == key:
            return
        # Ensure offline MobileCLIP2 lookup finds local mobileclip2_b.ts when present.
        prev_cwd = os.getcwd()
        try:
            if self.clip_ckpt.is_file():
                os.chdir(str(self.yoloe_dir))
            text_pe = self.model.get_text_pe(classes)
            self.model.set_classes(classes, text_pe)
            self._last_classes = key
        finally:
            with contextlib.suppress(OSError):
                os.chdir(prev_cwd)

    def infer(
        self,
        path: str,
        input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths, points
        import numpy as np

        eff = _merge_params(self.params, params)
        prompt_mode = str(eff.get("prompt_mode", "text")).strip().lower()
        self._ensure_model(prompt_mode)

        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        output_masks = bool(eff.get("output_masks", True))
        max_boxes = int(eff.get("max_boxes", 30))
        iou = float(eff.get("iou", 0.50))

        if prompt_mode == "visual":
            conf = float(eff.get("conf", 0.05))
            exemplars = _normalize_box_exemplars(
                list(input_boxes or eff.get("exemplar_boxes") or []), default_label=""
            )
            if not exemplars:
                return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}
            bboxes = np.array(
                [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in exemplars],
                dtype=np.float32,
            )
            # Group exemplars sharing the same label under one SAVPE class id.
            label_to_id: dict[str, int] = {}
            cls_id_list: list[int] = []
            for b in exemplars:
                lbl = b["label"]
                if lbl not in label_to_id:
                    label_to_id[lbl] = len(label_to_id)
                cls_id_list.append(label_to_id[lbl])
            cls_ids = np.array(cls_id_list, dtype=np.int32)
            label_map = {cid: lbl for lbl, cid in label_to_id.items()}
            vp_kwargs: dict[str, Any] = {
                "source": bgr,
                "visual_prompts": {"bboxes": bboxes, "cls": cls_ids},
                "conf": conf,
                "iou": iou,
                "device": self.device,
                "verbose": False,
            }
            with contextlib.suppress(ImportError):
                from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

                vp_kwargs["predictor"] = YOLOEVPSegPredictor
            results = self.model.predict(**vp_kwargs)
        elif prompt_mode == "prompt_free":
            conf = float(eff.get("conf", 0.25))
            label_map = {}
            results = self.model.predict(
                source=bgr, conf=conf, iou=iou, device=self.device, verbose=False
            )
        else:
            conf = float(eff.get("conf", 0.25))
            classes = _split_labels(eff.get("classes") or eff.get("caption"), default="defect")
            self._apply_text_classes(classes)
            label_map = dict(enumerate(classes))
            results = self.model.predict(
                source=bgr, conf=conf, iou=iou, device=self.device, verbose=False
            )

        out_boxes: list[dict[str, Any]] = []
        masks_b64: list[str] = []
        overlay = bgr.copy()
        has_any_mask = False

        if results:
            r0 = results[0]
            names = getattr(r0, "names", None) or {}
            det_boxes = getattr(r0, "boxes", None)
            det_masks = getattr(r0, "masks", None)
            mask_data = (
                det_masks.data.detach().cpu().numpy()
                if (
                    output_masks
                    and det_masks is not None
                    and getattr(det_masks, "data", None) is not None
                )
                else None
            )
            if det_boxes is not None and len(det_boxes) > 0:
                xyxy_arr = det_boxes.xyxy.detach().cpu().numpy()
                conf_arr = det_boxes.conf.detach().cpu().numpy()
                cls_arr = det_boxes.cls.detach().cpu().numpy().astype(int)
                order = np.argsort(conf_arr)[::-1][: max(1, max_boxes)]
                for out_i, idx in enumerate(order):
                    x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx])
                    cid = int(cls_arr[idx])
                    label = (
                        label_map.get(cid)
                        or (names.get(cid) if isinstance(names, dict) else None)
                        or "object"
                    )
                    score = round(float(conf_arr[idx]), 4)
                    box: dict[str, Any] = {
                        "x1": round(max(0.0, min(float(w), x1)), 2),
                        "y1": round(max(0.0, min(float(h), y1)), 2),
                        "x2": round(max(0.0, min(float(w), x2)), 2),
                        "y2": round(max(0.0, min(float(h), y2)), 2),
                        "label": str(label).strip() or "object",
                        "score": score,
                        "source_model": "yoloe26",
                    }
                    if mask_data is not None and idx < len(mask_data):
                        box, m_b64 = _attach_mask_to_box(
                            box,
                            mask_data[idx] > 0.5,
                            w,
                            h,
                            mask_score=score,
                            tighten=False,
                            overlay=overlay,
                            color_idx=out_i,
                        )
                        if m_b64:
                            has_any_mask = True
                        masks_b64.append(m_b64)
                    else:
                        masks_b64.append("")
                    out_boxes.append(box)

        resp: dict[str, Any] = {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": out_boxes,
            "masks_b64": masks_b64,
        }
        if has_any_mask:
            resp["mask_overlay_b64"] = _encode_png_b64(overlay)
        return resp


# ---------------------------------------------------------------------------
# 7. WeVisOne-VL-4B（腾讯 Apache-2.0 全能视觉理解与像素级分割）


def _parse_wevisone_output(
    text: str,
    width: int,
    height: int,
    *,
    default_label: str,
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """Parse WeVisOne-VL text output (cleanly returns empty on 'None' / no-target replies)."""
    cleaned = re.sub(r"<think>.*?</think>|<thought>.*?</thought>", "", text, flags=re.S | re.I)
    stripped = cleaned.strip()
    if not stripped or stripped.lower() in (
        "none",
        "null",
        "[]",
        "{}",
        "no object",
        "无",
        "无目标",
    ):
        return [], []
    boxes, points = _parse_locate_output(
        stripped, width, height, default_label=default_label, source_model="wevisone"
    )
    return boxes, points


class WeVisOneRunner:
    _TASK_ALIASES = {
        "detect": "detection",
        "segment": "segmentation",
        "refer": "referring",
    }

    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "wevisone"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 WeVisOne-VL-4B 权重目录：{model_dir}")

        self.backend = "transformers"
        self.processor: Any = None
        self.model: Any = None
        self.dtype = _pick_cuda_dtype(self.device)
        dtype_str = (
            "bfloat16"
            if self.dtype == torch.bfloat16
            else ("float16" if self.dtype == torch.float16 else "float32")
        )

        # Prefer official wevisone_vl package (WeVisOneVL engine); keep compat fallback.
        try:
            import wevisone_vl

            if hasattr(wevisone_vl, "WeVisOneVL"):
                self.model = wevisone_vl.WeVisOneVL(
                    str(model_dir),
                    backend="transformers",
                    device=self.device,
                    dtype=dtype_str,
                )
                self.backend = "wevisone_vl"
                return
            if hasattr(wevisone_vl, "WeVisOnePipeline"):
                self.model = wevisone_vl.WeVisOnePipeline.from_pretrained(
                    str(model_dir), device=self.device, torch_dtype=self.dtype
                )
                self.backend = "wevisone_pipeline"
                return
        except ImportError:
            pass

        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True
        )
        loaders: list[Any] = []
        with contextlib.suppress(ImportError):
            from transformers import AutoModelForImageTextToText

            loaders.append(AutoModelForImageTextToText)
        with contextlib.suppress(ImportError):
            from transformers import AutoModelForVision2Seq

            loaders.append(AutoModelForVision2Seq)
        from transformers import AutoModel

        loaders.append(AutoModel)

        last_exc: Exception | None = None
        for loader in loaders:
            try:
                self.model = loader.from_pretrained(
                    str(model_dir),
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=self.dtype,
                ).to(self.device)
                break
            except Exception as exc:
                last_exc = exc
        if self.model is None:
            raise RuntimeError(f"加载 WeVisOne-VL-4B 模型失败：{last_exc}") from last_exc
        self.model.eval()

    @classmethod
    def _normalize_task(cls, task: str) -> str:
        t = (task or "detection").strip().lower()
        return cls._TASK_ALIASES.get(t, t)

    @classmethod
    def _build_prompt(cls, task: str, query: str) -> str:
        """Build prompts aligned with official Tencent/WeVisOne-VL prompts.py templates."""
        t = cls._normalize_task(task)
        labels = _split_labels(query, default="defect")
        phrase = query.strip() or "defect"
        if t == "referring":
            return f"Locate the instances that match the following description: {phrase}"
        if t in ("segmentation", "matting"):
            return (
                "Locate the instances that match the following description "
                f"and provide the alpha mattes: {phrase}"
            )
        if t == "point":
            return "point to: " + ". ".join(labels)
        if t == "count_box":
            return f"How many {phrase} in the image? Please count them with boxes."
        if t == "ocr":
            return "detect all the word in the box format"
        return (
            "Locate all the instances that match the following description: "
            + ". ".join(labels)
            + "."
        )

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths, points
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        task = self._normalize_task(str(eff.get("task", "detection")))
        query = str(eff.get("query") or eff.get("caption") or "defect").strip()
        labels = _split_labels(query, default="defect")
        default_lbl = labels[0]
        max_boxes = int(eff.get("max_boxes", 30))
        tighten = bool(eff.get("tighten_boxes", True))
        mask_thresh = float(eff.get("mask_threshold", 0.5))

        raw_masks: list[Any] = []
        boxes: list[dict[str, Any]] = []
        out_points: list[list[float]] = []

        if self.backend == "wevisone_vl":
            # Official prompts._labels splits strings only on newlines, so pass list[str]
            # for multi-label tasks ('detection', 'point').
            query_arg: Any = labels if task in ("detection", "point") else query
            pred = self.model.predict(
                pil,
                task=task,
                query=query_arg,
                decode_matting=(task in ("segmentation", "matting")),
            )
            response_text = str(getattr(pred, "response", "") or "")
            parsed_boxes, out_points = (
                _parse_wevisone_output(response_text, w, h, default_label=default_lbl)
                if response_text
                else ([], [])
            )
            res_boxes = list(getattr(pred, "boxes", None) or [])
            res_masks = list(getattr(pred, "masks", None) or [])
            if res_boxes:
                # Official InferenceResult.boxes are normalized [0, 1] xyxy aligned with masks.
                for idx, rb in enumerate(res_boxes):
                    if isinstance(rb, dict):
                        boxes.append({**rb, "source_model": "wevisone"})
                    elif isinstance(rb, (list, tuple)) and len(rb) >= 4:
                        v1, v2, v3, v4 = (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]))
                        max_v = max(v1, v2, v3, v4)
                        x1 = _scale_coord(v1, w, max_v)
                        y1 = _scale_coord(v2, h, max_v)
                        x2 = _scale_coord(v3, w, max_v)
                        y2 = _scale_coord(v4, h, max_v)
                        if x1 > x2:
                            x1, x2 = x2, x1
                        if y1 > y2:
                            y1, y2 = y2, y1
                        lbl = parsed_boxes[idx]["label"] if idx < len(parsed_boxes) else default_lbl
                        boxes.append(
                            {
                                "x1": round(max(0.0, min(float(w), x1)), 2),
                                "y1": round(max(0.0, min(float(h), y1)), 2),
                                "x2": round(max(0.0, min(float(w), x2)), 2),
                                "y2": round(max(0.0, min(float(h), y2)), 2),
                                "label": lbl,
                                "score": 0.9,
                                "source_model": "wevisone",
                            }
                        )
            else:
                boxes = parsed_boxes
            for m in res_masks:
                raw_masks.append(np.asarray(m))
        elif self.backend == "wevisone_pipeline":
            pred = self.model(pil, task=task, query=query)
            if isinstance(pred, dict):
                parsed_boxes: list[dict[str, Any]] = []
                if pred.get("text"):
                    parsed_boxes, out_points = _parse_wevisone_output(
                        str(pred["text"]), w, h, default_label=default_lbl
                    )
                explicit_boxes = [
                    {**b, "source_model": "wevisone"}
                    for b in (pred.get("boxes") or [])
                    if isinstance(b, dict)
                ]
                boxes = explicit_boxes if explicit_boxes else parsed_boxes
                for m in pred.get("masks") or []:
                    raw_masks.append(np.asarray(m))
        else:
            prompt = self._build_prompt(task, query)
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[text], images=[pil], return_tensors="pt").to(self.device)
            if (
                self.device.startswith("cuda")
                and "pixel_values" in inputs
                and hasattr(inputs["pixel_values"], "is_floating_point")
                and inputs["pixel_values"].is_floating_point()
            ):
                inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            with torch.no_grad(), _amp_context(self.device, self.dtype):
                if task in ("segmentation", "matting") and hasattr(self.model, "predict_masks"):
                    pred_out = self.model.predict_masks(**inputs)
                    if isinstance(pred_out, dict):
                        for m in pred_out.get("masks") or []:
                            arr = (
                                m.detach().float().cpu().numpy()
                                if hasattr(m, "detach")
                                else np.asarray(m)
                            )
                            raw_masks.append(arr)
                        decoded = str(pred_out.get("text") or "")
                    else:
                        decoded = ""
                else:
                    gen = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                    trimmed = gen[:, inputs["input_ids"].shape[1] :]
                    # Preserve special tokens (<box>, </box>, <0>..<1000>, <OBJ>) required for coordinate parsing!
                    decoded = self.processor.batch_decode(
                        trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )[0]
            if decoded:
                boxes, out_points = _parse_wevisone_output(decoded, w, h, default_label=default_lbl)

        overlay = bgr.copy()
        masks_b64: list[str] = []
        has_any_mask = False

        # If model returned pixel masks without boxes (e.g. pure segmentation/matting), derive boxes from masks.
        if raw_masks and not boxes:
            for idx, m in enumerate(raw_masks[: max(1, max_boxes)]):
                mask_bin = (np.asarray(m) > mask_thresh).astype(np.uint8)
                if mask_bin.shape != (h, w):
                    mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                ys, xs = np.where(mask_bin > 0)
                if len(xs) == 0:
                    continue
                base_box: dict[str, Any] = {
                    "x1": float(int(xs.min())),
                    "y1": float(int(ys.min())),
                    "x2": float(int(xs.max()) + 1),
                    "y2": float(int(ys.max()) + 1),
                    "label": default_lbl,
                    "score": 0.9,
                    "source_model": "wevisone",
                }
                nb, m_b64 = _attach_mask_to_box(
                    base_box,
                    mask_bin,
                    w,
                    h,
                    mask_score=0.9,
                    tighten=tighten,
                    overlay=overlay,
                    color_idx=idx,
                )
                if m_b64:
                    has_any_mask = True
                masks_b64.append(m_b64)
                boxes.append(nb)
        elif raw_masks and boxes:
            new_boxes: list[dict[str, Any]] = []
            for idx, b in enumerate(boxes[: max(1, max_boxes)]):
                m = raw_masks[idx] if idx < len(raw_masks) else None
                nb, m_b64 = _attach_mask_to_box(
                    b,
                    (np.asarray(m) > mask_thresh) if m is not None else None,
                    w,
                    h,
                    mask_score=float(b.get("score", 0.9)),
                    tighten=tighten,
                    overlay=overlay,
                    color_idx=idx,
                )
                if m_b64:
                    has_any_mask = True
                masks_b64.append(m_b64)
                new_boxes.append(nb)
            boxes = new_boxes
        else:
            boxes = boxes[: max(1, max_boxes)]

        out_points = out_points[: max(1, max_boxes)]
        resp: dict[str, Any] = {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "points": out_points,
        }
        if masks_b64:
            resp["masks_b64"] = masks_b64
        if has_any_mask:
            resp["mask_overlay_b64"] = _encode_png_b64(overlay)
        return resp


# ---------------------------------------------------------------------------
# 8. LocateAnything-3B（修复为对齐官方 AutoModel + Hybrid Parallel Box Decoding + <box> 标签解析）


def _scale_coord(val: float, limit: int, max_v: float) -> float:
    if max_v <= 1.001:
        return val * float(limit)
    if max_v <= 1000.5:
        return val / 1000.0 * float(limit)
    return val


def _extract_tag_label(prefix: str) -> str:
    """Extract optional category label immediately preceding a <box>/<point> tag."""
    if not prefix:
        return ""
    ref_m = re.search(r"<(?:ref|c)>(.*?)</(?:ref|c)>\s*[:：]?\s*$", prefix, re.S | re.I)
    if ref_m:
        lbl = re.sub(r"\s+", " ", ref_m.group(1)).strip()
        if lbl:
            return lbl
    # Strip any preceding tags (e.g. closing </c>) and inspect only the trailing clause.
    tail = re.sub(r"<[^>]+>", " ", prefix)
    tail = re.split(r"[\n,;；]+", tail)[-1].strip()
    m = re.search(r"([A-Za-z0-9_\-\u4e00-\u9fff ]{1,40})\s*[:：]?\s*$", tail)
    if not m:
        return ""
    raw_lbl = m.group(1).strip()
    if raw_lbl.lower() in ("box", "boxes", "point", "points", "object", "detect", "none", "null"):
        return ""
    if len(raw_lbl.split()) > 6:
        return ""
    return raw_lbl


def _parse_locate_output(
    text: str,
    width: int,
    height: int,
    *,
    default_label: str,
    source_model: str = "locateanything",
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """解析 LocateAnything-3B / WeVisOne-VL 官方 <box>/<point> 标签与 JSON 框/点位输出。"""
    boxes: list[dict[str, Any]] = []
    points: list[list[float]] = []

    # 1. Official LocateAnything-3B & WeVisOne-VL tag formats:
    #    [optional label / <ref>label</ref> / <c>label</c>] <box><x1><y1><x2><y2>[<OBJ>]</box>
    #    or multi-group <box><x1><y1><x2><y2>,<x1><y1><x2><y2></box>
    #    or point tags <box><x><y></box> / <point><x><y></point>
    tag_block_re = re.compile(r"<(box|point)>(.*?)</\1>", re.S | re.I)
    num_re = re.compile(r"<([0-9]+(?:\.[0-9]+)?)>")
    prev_end = 0
    for m in tag_block_re.finditer(text):
        tag_kind = m.group(1).lower()
        body = m.group(2)
        prefix = text[prev_end : m.start()]
        prev_end = m.end()
        lbl = _extract_tag_label(prefix) or default_label

        chunks = re.split(r"(?:[,;]|<OBJ>)+", body, flags=re.I)
        for chunk in chunks:
            nums = [float(x) for x in num_re.findall(chunk)]
            if not nums:
                continue
            if tag_kind == "point" or len(nums) == 2:
                # Emit one or more (x, y) points.
                pair_count = len(nums) // 2
                for i in range(pair_count):
                    v1, v2 = nums[2 * i], nums[2 * i + 1]
                    max_v = max(v1, v2)
                    px = _scale_coord(v1, width, max_v)
                    py = _scale_coord(v2, height, max_v)
                    points.append(
                        [
                            round(max(0.0, min(float(width), px)), 2),
                            round(max(0.0, min(float(height), py)), 2),
                        ]
                    )
            elif len(nums) >= 4:
                quad_count = len(nums) // 4
                for i in range(quad_count):
                    v1, v2, v3, v4 = (
                        nums[4 * i],
                        nums[4 * i + 1],
                        nums[4 * i + 2],
                        nums[4 * i + 3],
                    )
                    max_v = max(v1, v2, v3, v4)
                    x1 = _scale_coord(v1, width, max_v)
                    y1 = _scale_coord(v2, height, max_v)
                    x2 = _scale_coord(v3, width, max_v)
                    y2 = _scale_coord(v4, height, max_v)
                    if x1 > x2:
                        x1, x2 = x2, x1
                    if y1 > y2:
                        y1, y2 = y2, y1
                    boxes.append(
                        {
                            "x1": round(max(0.0, min(float(width), x1)), 2),
                            "y1": round(max(0.0, min(float(height), y1)), 2),
                            "x2": round(max(0.0, min(float(width), x2)), 2),
                            "y2": round(max(0.0, min(float(height), y2)), 2),
                            "label": lbl,
                            "score": 0.9,
                            "source_model": source_model,
                        }
                    )

    if boxes or points:
        return boxes, points

    # 2. JSON array / object fallback (0-1, 0-1000, or pixel coordinates).
    dec = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        idx_b = text.find("[", pos)
        idx_o = text.find("{", pos)
        starts = [i for i in (idx_b, idx_o) if i >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = dec.raw_decode(text, start)
        except Exception:
            pos = start + 1
            continue
        pos = max(end, start + 1)

        items: list[Any] = []
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            if any(k in parsed for k in ("bbox_2d", "box_2d", "bbox", "box", "point_2d", "point")):
                items = [parsed]
            else:
                for key in ("boxes", "objects", "detections", "results", "items", "points"):
                    val = parsed.get(key)
                    if isinstance(val, list):
                        items.extend(val)

        for it in items:
            if not isinstance(it, dict):
                continue
            bbox = it.get("bbox_2d") or it.get("box_2d") or it.get("bbox") or it.get("box")
            if isinstance(bbox, list) and len(bbox) == 4:
                v1, v2, v3, v4 = (float(v) for v in bbox)
                max_v = max(v1, v2, v3, v4)
                x1 = _scale_coord(v1, width, max_v)
                y1 = _scale_coord(v2, height, max_v)
                x2 = _scale_coord(v3, width, max_v)
                y2 = _scale_coord(v4, height, max_v)
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1
                boxes.append(
                    {
                        "x1": round(max(0.0, min(float(width), x1)), 2),
                        "y1": round(max(0.0, min(float(height), y1)), 2),
                        "x2": round(max(0.0, min(float(width), x2)), 2),
                        "y2": round(max(0.0, min(float(height), y2)), 2),
                        "label": str(it.get("label") or it.get("category") or default_label),
                        "score": round(float(it.get("score", it.get("confidence", 0.9))), 4),
                        "source_model": source_model,
                    }
                )
            pt = it.get("point_2d") or it.get("point")
            if isinstance(pt, list) and len(pt) == 2:
                v1, v2 = float(pt[0]), float(pt[1])
                max_v = max(v1, v2)
                px = _scale_coord(v1, width, max_v)
                py = _scale_coord(v2, height, max_v)
                points.append(
                    [
                        round(max(0.0, min(float(width), px)), 2),
                        round(max(0.0, min(float(height), py)), 2),
                    ]
                )
        if boxes or points:
            break
    return boxes, points


class LocateAnythingRunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "locateanything"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 LocateAnything-3B 权重目录：{model_dir}")
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True
        )
        self.tokenizer: Any = None
        with contextlib.suppress(Exception):
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True, trust_remote_code=True
            )
        self.dtype = _pick_cuda_dtype(self.device)
        loaders: list[Any] = [AutoModel]
        with contextlib.suppress(ImportError):
            from transformers import AutoModelForImageTextToText

            loaders.append(AutoModelForImageTextToText)
        with contextlib.suppress(ImportError):
            from transformers import AutoModelForVision2Seq

            loaders.append(AutoModelForVision2Seq)

        self.model: Any = None
        last_exc: Exception | None = None
        for loader in loaders:
            try:
                self.model = loader.from_pretrained(
                    str(model_dir),
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=self.dtype,
                ).to(self.device)
                break
            except Exception as exc:
                last_exc = exc
        if self.model is None:
            raise RuntimeError(f"加载 LocateAnything-3B 模型失败：{last_exc}") from last_exc
        self.model.eval()

    @staticmethod
    def _build_official_prompt(mode: str, categories: list[str], phrase: str) -> str:
        """Build official NVIDIA LocateAnything-3B LocateAnythingWorker prompt templates."""
        if mode == "detect_text":
            return "Detect all the text in box format."
        if mode == "point":
            target = phrase or ", ".join(categories) or "defect"
            return f"Point to: {target}."
        if mode == "ground":
            target = phrase or ", ".join(categories) or "defect"
            return f"Locate all the instances that match the following description: {target}."
        # Official open-vocab detection prompt using `</c>` category separator.
        cats = categories if categories else ([phrase] if phrase else ["defect"])
        return (
            "Locate all the instances that matches the following description: "
            + "</c>".join(cats)
            + "."
        )

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths, points
        import cv2
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        mode = str(eff.get("mode", "detect")).strip().lower()
        generation_mode = str(eff.get("generation_mode", "hybrid")).strip().lower()
        categories = eff.get("categories") or []
        if isinstance(categories, str):
            categories = [c.strip() for c in re.split(r"[,，\n]+", categories) if c.strip()]
        phrase = str(eff.get("phrase", "")).strip()
        max_boxes = int(eff.get("max_boxes", 30))

        prompt = self._build_official_prompt(mode, categories, phrase)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}],
            }
        ]

        # Use NVIDIA LocateAnything official py_apply_chat_template + process_vision_info when present.
        if hasattr(self.processor, "py_apply_chat_template"):
            text = self.processor.py_apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        images_arg: list[Any] = [pil]
        if hasattr(self.processor, "process_vision_info"):
            with contextlib.suppress(Exception):
                vision_out = self.processor.process_vision_info(messages)
                image_inputs = vision_out[0] if isinstance(vision_out, tuple) else vision_out
                if image_inputs:
                    images_arg = image_inputs
        else:
            with contextlib.suppress(ImportError, Exception):
                from qwen_vl_utils import process_vision_info

                image_inputs, _ = process_vision_info(messages)
                if image_inputs:
                    images_arg = image_inputs

        inputs = self.processor(text=[text], images=images_arg, return_tensors="pt").to(self.device)
        if (
            self.device.startswith("cuda")
            and "pixel_values" in inputs
            and hasattr(inputs["pixel_values"], "is_floating_point")
            and inputs["pixel_values"].is_floating_point()
        ):
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)

        gen_kwargs: dict[str, Any] = {}
        gen_sig = inspect.signature(self.model.generate)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values()
        )
        if has_var_kw or "max_new_tokens" in gen_sig.parameters:
            gen_kwargs["max_new_tokens"] = 1024
        if has_var_kw or "do_sample" in gen_sig.parameters:
            gen_kwargs["do_sample"] = False
        if "tokenizer" in gen_sig.parameters and self.tokenizer is not None:
            gen_kwargs["tokenizer"] = self.tokenizer
        if "generation_mode" in gen_sig.parameters:
            gen_kwargs["generation_mode"] = generation_mode
        if "threshold" in gen_sig.parameters and eff.get("threshold") is not None:
            gen_kwargs["threshold"] = float(eff["threshold"])

        with torch.no_grad(), _amp_context(self.device, self.dtype):
            gen = self.model.generate(**inputs, **gen_kwargs)

        # Official NVIDIA AutoModel.generate returns str or (answer_str, history, stats),
        # while standard HF Vision2Seq models return a 2D token-ID tensor.
        if isinstance(gen, str):
            decoded = gen
        elif isinstance(gen, tuple) and gen and isinstance(gen[0], str):
            decoded = gen[0]
        else:
            seq = gen[0] if isinstance(gen, tuple) else gen
            input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
            trimmed = (
                seq[:, input_len:]
                if getattr(seq, "ndim", 0) >= 2 and seq.shape[1] > input_len
                else seq
            )
            decoder = self.tokenizer or self.processor
            decoded = decoder.batch_decode(
                trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )[0]

        boxes, out_points = _parse_locate_output(
            decoded, w, h, default_label=phrase or (categories[0] if categories else "object")
        )
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes[: max(1, max_boxes)],
            "points": out_points[: max(1, max_boxes)],
        }


# ---------------------------------------------------------------------------
# 9. SAM 2.1（Meta 纯 Apache-2.0 像素级掩码分割，Transformers 原生 Sam2Model）


class SAM2Runner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        from transformers import Sam2Model, Sam2Processor

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "sam2"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 SAM 2.1 权重目录：{model_dir}")
        self.processor = Sam2Processor.from_pretrained(str(model_dir), local_files_only=True)
        self.dtype = _pick_cuda_dtype(self.device)
        self.model = Sam2Model.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def _binarize_mask(mask_np: Any) -> Any:
        import numpy as np

        arr = np.asarray(mask_np)
        if arr.dtype == np.bool_:
            return arr.astype(np.uint8)
        if arr.size == 0:
            return np.zeros_like(arr, dtype=np.uint8)
        # Raw logits can be negative or > 1.0; probabilities lie in [0, 1].
        thresh = 0.0 if (float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0) else 0.5
        return (arr > thresh).astype(np.uint8)

    def _select_mask(
        self, masks_np: Any, scores_np: Any, mask_mode: str, conf_thresh: float
    ) -> tuple[Any, float]:
        import numpy as np

        if masks_np.ndim == 2:
            return self._binarize_mask(masks_np), float(scores_np[0]) if len(scores_np) else 1.0
        bin_masks = np.stack([self._binarize_mask(m) for m in masks_np], axis=0)
        if mask_mode == "union":
            sel = bin_masks[scores_np >= conf_thresh]
            if len(sel) == 0:
                sel = bin_masks[:1]
            return np.any(sel > 0, axis=0).astype(np.uint8), float(np.max(scores_np))
        if mask_mode == "best":
            idx = int(np.argmax(scores_np))
            return bin_masks[idx], float(scores_np[idx])
        areas = [int(np.sum(m > 0)) for m in bin_masks]
        idx = int(np.argmax(areas))
        return bin_masks[idx], float(scores_np[idx])

    def _filter_forward_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Exclude processor metadata keys not accepted by Sam2Model.forward."""
        excluded = {"original_sizes", "reshaped_input_sizes"}
        filtered = {k: v for k, v in raw_inputs.items() if k not in excluded}
        try:
            sig = inspect.signature(self.model.forward)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not has_var_kw:
                filtered = {k: v for k, v in filtered.items() if k in sig.parameters}
        except (TypeError, ValueError):
            pass
        return filtered

    def infer(
        self,
        path: str,
        input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        use_points = bool(eff.get("use_points", True))
        pts = list(points or []) if use_points else []

        if not input_boxes and not pts:
            return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}

        tighten = bool(eff.get("tighten_boxes", True))
        mask_mode = str(eff.get("mask_mode", "largest"))
        conf_thresh = float(
            eff.get("confidence_threshold", eff.get("sam_conf", 0.50))
            if eff.get("confidence_threshold") is not None
            else eff.get("sam_conf", 0.50)
        )
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        proc_kwargs: dict[str, Any] = {"images": pil, "return_tensors": "pt"}
        prompt_boxes: list[dict[str, Any]] = []
        if input_boxes:
            box_coords = [
                [
                    float(b.get("x1", 0)),
                    float(b.get("y1", 0)),
                    float(b.get("x2", w)),
                    float(b.get("y2", h)),
                ]
                for b in input_boxes
            ]
            proc_kwargs["input_boxes"] = [box_coords]
            prompt_boxes = list(input_boxes)
        elif pts:
            proc_kwargs["input_points"] = [[[[float(p[0]), float(p[1])]] for p in pts]]
            proc_kwargs["input_labels"] = [[[1] for _ in pts]]
            prompt_boxes = [
                {
                    "x1": max(0.0, float(p[0]) - 8.0),
                    "y1": max(0.0, float(p[1]) - 8.0),
                    "x2": min(float(w), float(p[0]) + 8.0),
                    "y2": min(float(h), float(p[1]) + 8.0),
                    "label": "object",
                    "score": 0.9,
                    "source_model": "sam2",
                }
                for p in pts
            ]

        inputs = self.processor(**proc_kwargs).to(self.device)
        if (
            self.device.startswith("cuda")
            and "pixel_values" in inputs
            and hasattr(inputs["pixel_values"], "is_floating_point")
            and inputs["pixel_values"].is_floating_point()
        ):
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)

        with torch.no_grad(), _amp_context(self.device, self.dtype):
            if hasattr(self.model, "get_image_embeddings") and "pixel_values" in inputs:
                img_emb = self.model.get_image_embeddings(inputs["pixel_values"])
                call_inputs = self._filter_forward_inputs(
                    {k: v for k, v in inputs.items() if k != "pixel_values"}
                )
                call_inputs["image_embeddings"] = img_emb
                outputs = self.model(**call_inputs, multimask_output=True)
            else:
                call_inputs = self._filter_forward_inputs(dict(inputs.items()))
                outputs = self.model(**call_inputs, multimask_output=True)

        orig_sizes = inputs["original_sizes"]
        if hasattr(orig_sizes, "cpu"):
            orig_sizes = orig_sizes.cpu()
        post_masks = self.processor.post_process_masks(
            outputs.pred_masks.detach().float().cpu(),
            orig_sizes,
        )[0]
        scores_all = (
            outputs.iou_scores.detach().float().cpu().numpy()[0]
            if getattr(outputs, "iou_scores", None) is not None
            else np.ones((len(prompt_boxes), 1), dtype=np.float32)
        )

        drop_invalid = bool(eff.get("drop_invalid_mask", False))
        split_components = bool(eff.get("split_components", False))
        fallback_input_mask = bool(eff.get("fallback_to_input_mask", False))
        union_masks = bool(eff.get("union_masks", False))
        min_area = _param_int(eff, "min_area", 40)

        out_boxes: list[dict[str, Any]] = []
        masks_b64: list[str] = []
        overlay = bgr.copy()
        for idx, box in enumerate(prompt_boxes):
            mask_bin: Any = None
            mask_score = float(box.get("score", 1.0))
            if idx < len(post_masks):
                m_np = post_masks[idx].numpy()
                s_np = scores_all[idx].reshape(-1) if idx < len(scores_all) else np.ones(len(m_np))
                mask_bin, mask_score = self._select_mask(m_np, s_np, mask_mode, conf_thresh)
            in_mask_bin = _decode_box_input_mask(box, w, h) if fallback_input_mask else None
            if drop_invalid or split_components or fallback_input_mask:
                r_boxes, r_masks = industrial_ops.refine_sam_mask_boxes(
                    box,
                    mask_bin,
                    w,
                    h,
                    mask_score=mask_score,
                    conf_thresh=conf_thresh,
                    tighten=tighten,
                    drop_invalid_mask=drop_invalid,
                    split_components=split_components,
                    fallback_to_input_mask=fallback_input_mask,
                    input_mask_bin=in_mask_bin,
                    min_area=min_area,
                    attach_fn=_attach_mask_to_box,
                    overlay=overlay,
                    color_offset=len(out_boxes),
                )
                out_boxes.extend(r_boxes)
                masks_b64.extend(r_masks)
            else:
                nb, m_b64 = _attach_mask_to_box(
                    box,
                    mask_bin,
                    w,
                    h,
                    mask_score=mask_score,
                    tighten=tighten,
                    overlay=overlay,
                    color_idx=idx,
                )
                masks_b64.append(m_b64)
                out_boxes.append(nb)

        if union_masks and out_boxes:
            out_boxes, masks_b64 = industrial_ops.union_sam_masks_to_boxes(
                out_boxes,
                masks_b64,
                w,
                h,
                min_area=min_area,
                source_model="sam2",
            )

        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": out_boxes,
            "masks_b64": masks_b64,
            "mask_overlay_b64": _encode_png_b64(overlay),
        }


def _decode_box_input_mask(box: dict[str, Any], w: int, h: int) -> Any | None:
    """Decode optional embedded input mask_rle on a box for SAM heat-core fallback."""
    rle = box.get("mask_rle")
    if not isinstance(rle, dict):
        return None
    try:
        from . import tm_cv

        m = tm_cv.decode_mask_rle(rle)
        if m is not None and m.shape != (h, w):
            import cv2

            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return (m > 0).astype("uint8") if m is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 10. SAM 3 / SAM 3.1（修复 set_image 重复编码性能 bug + 解锁 PCS 文本/范例/点提示概念分割）


class SAM3Runner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.params = params
        ckpt = models_dir / "sam3" / "sam3.pt"
        alt_ckpt = models_dir / "sam3" / "sam3.1_multiplex.pt"
        if not ckpt.is_file() and alt_ckpt.is_file():
            ckpt = alt_ckpt
        if not ckpt.is_file():
            raise RuntimeError(f"缺少 SAM 3 / 3.1 权重文件：{ckpt}（或 {alt_ckpt}）")
        self.ckpt = ckpt
        self.backend = ""
        self.model: Any = None
        self.processor: Any = None
        self._semantic_predictor: Any = None

        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            dev_arg = "cuda" if self.device.startswith("cuda") else "cpu"
            model = build_sam3_image_model(
                device=dev_arg, checkpoint_path=str(ckpt), load_from_HF=False
            ).to(self.device)
            self.model = model
            self.processor = Sam3Processor(model, device=self.device)
            self.backend = "sam3"
            return
        except ImportError:
            pass

        try:
            from ultralytics import SAM

            self.model = SAM(str(ckpt))
            self.backend = "ultralytics_sam"
        except Exception as exc:
            raise RuntimeError(f"加载 SAM 3 失败：{exc}") from exc

    def _get_semantic_predictor(self, conf_thresh: float) -> Any:
        """Lazily create and cache Ultralytics SAM3SemanticPredictor to avoid reloading 3GB weights per image."""
        if self._semantic_predictor is None:
            from ultralytics.models.sam import SAM3SemanticPredictor

            self._semantic_predictor = SAM3SemanticPredictor(
                overrides={
                    "model": str(self.ckpt),
                    "conf": conf_thresh,
                    "device": self.device,
                    "verbose": False,
                }
            )
        elif hasattr(self._semantic_predictor, "args"):
            self._semantic_predictor.args.conf = conf_thresh
        return self._semantic_predictor

    def _extract_sam3_masks(self, out: dict[str, Any]) -> tuple[Any, Any]:
        import numpy as np

        masks_t = out.get("masks")
        scores_t = out.get("scores")
        if masks_t is None or len(masks_t) == 0:
            return None, None
        masks_np = (
            masks_t.detach().float().cpu().numpy()
            if hasattr(masks_t, "detach")
            else np.asarray(masks_t)
        )
        if masks_np.ndim == 4:
            masks_np = masks_np[:, 0]
        if scores_t is not None:
            scores_np = (
                scores_t.detach().float().cpu().numpy().reshape(-1)
                if hasattr(scores_t, "detach")
                else np.asarray(scores_t).reshape(-1)
            )
        else:
            scores_np = np.ones(len(masks_np), dtype=np.float32)
        return masks_np, scores_np

    def _infer_pcs_text(
        self,
        bgr: Any,
        pil: Any,
        w: int,
        h: int,
        eff: dict[str, Any],
    ) -> dict[str, Any]:
        """SAM 3 Promptable Concept Segmentation (PCS): text prompt -> all matching instance masks + boxes."""
        import cv2
        import numpy as np
        import torch

        prompts = _split_labels(eff.get("text_prompt") or eff.get("caption"), default="defect")
        conf_thresh = float(eff.get("confidence_threshold", 0.50))
        tighten = bool(eff.get("tighten_boxes", True))
        max_boxes = int(eff.get("max_boxes", 30))

        out_boxes: list[dict[str, Any]] = []
        masks_b64: list[str] = []
        overlay = bgr.copy()

        if self.backend == "sam3":
            with torch.no_grad(), _amp_context(self.device):
                # Encode image ONCE across all text concepts.
                state = self.processor.set_image(pil)
                for concept in prompts:
                    if hasattr(self.processor, "reset_all_prompts"):
                        self.processor.reset_all_prompts(state)
                    out = self.processor.set_text_prompt(prompt=concept, state=state)
                    masks_np, scores_np = self._extract_sam3_masks(out)
                    if masks_np is None:
                        continue
                    order = np.argsort(scores_np)[::-1]
                    for idx in order:
                        if float(scores_np[idx]) < conf_thresh:
                            continue
                        mask_bin = (masks_np[idx] > 0.5).astype(np.uint8)
                        if mask_bin.shape != (h, w):
                            mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                        ys, xs = np.where(mask_bin > 0)
                        if len(xs) == 0:
                            continue
                        base_box: dict[str, Any] = {
                            "x1": float(int(xs.min())),
                            "y1": float(int(ys.min())),
                            "x2": float(int(xs.max()) + 1),
                            "y2": float(int(ys.max()) + 1),
                            "label": concept,
                            "score": round(float(scores_np[idx]), 4),
                            "source_model": "sam3",
                        }
                        nb, m_b64 = _attach_mask_to_box(
                            base_box,
                            mask_bin,
                            w,
                            h,
                            mask_score=float(scores_np[idx]),
                            tighten=tighten,
                            overlay=overlay,
                            color_idx=len(out_boxes),
                        )
                        masks_b64.append(m_b64)
                        out_boxes.append(nb)
                        if len(out_boxes) >= max(1, max_boxes):
                            break
                    if len(out_boxes) >= max(1, max_boxes):
                        break
        else:
            # Cached Ultralytics SAM3SemanticPredictor fallback for text concept prompts.
            try:
                predictor = self._get_semantic_predictor(conf_thresh)
                predictor.set_image(bgr)
                res = predictor(text=prompts)
            except Exception as exc:
                raise RuntimeError(
                    f"SAM 3 PCS 文本概念分割需要官方 sam3 包或支持 SAM3SemanticPredictor 的 ultralytics：{exc}"
                ) from exc

            if res and getattr(res[0], "masks", None) is not None:
                m_data = res[0].masks.data.detach().cpu().numpy()
                b_data = getattr(res[0], "boxes", None)
                confs = (
                    b_data.conf.detach().cpu().numpy()
                    if (b_data is not None and getattr(b_data, "conf", None) is not None)
                    else np.ones(len(m_data))
                )
                cls_arr = (
                    b_data.cls.detach().cpu().numpy().astype(int)
                    if (b_data is not None and getattr(b_data, "cls", None) is not None)
                    else None
                )
                names = getattr(res[0], "names", None) or {}
                order = (
                    np.argsort(confs)[::-1] if len(confs) == len(m_data) else np.arange(len(m_data))
                )
                for idx in order:
                    if len(out_boxes) >= max(1, max_boxes):
                        break
                    score = float(confs[idx]) if idx < len(confs) else 0.9
                    if score < conf_thresh:
                        continue
                    m_resized = cv2.resize(
                        m_data[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                    )
                    mask_bin = (m_resized > 0.5).astype(np.uint8)
                    ys, xs = np.where(mask_bin > 0)
                    if len(xs) == 0:
                        continue
                    cid = int(cls_arr[idx]) if (cls_arr is not None and idx < len(cls_arr)) else 0
                    lbl = (
                        prompts[cid]
                        if 0 <= cid < len(prompts)
                        else (
                            str(names.get(cid))
                            if isinstance(names, dict) and cid in names
                            else prompts[0]
                        )
                    )
                    base_box = {
                        "x1": float(int(xs.min())),
                        "y1": float(int(ys.min())),
                        "x2": float(int(xs.max()) + 1),
                        "y2": float(int(ys.max()) + 1),
                        "label": lbl,
                        "score": round(score, 4),
                        "source_model": "sam3",
                    }
                    nb, m_b64 = _attach_mask_to_box(
                        base_box,
                        mask_bin,
                        w,
                        h,
                        mask_score=score,
                        tighten=tighten,
                        overlay=overlay,
                        color_idx=len(out_boxes),
                    )
                    masks_b64.append(m_b64)
                    out_boxes.append(nb)

        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": out_boxes,
            "masks_b64": masks_b64,
            "mask_overlay_b64": _encode_png_b64(overlay),
        }

    def infer(
        self,
        path: str,
        input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del ok_paths
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        prompt_mode = str(eff.get("prompt_mode", "box")).strip().lower()
        if prompt_mode == "text":
            return self._infer_pcs_text(bgr, pil, w, h, eff)

        tighten = bool(eff.get("tighten_boxes", True))
        mask_mode = str(eff.get("mask_mode", "largest"))
        conf_thresh = float(
            eff.get("confidence_threshold", eff.get("sam_conf", 0.50))
            if eff.get("confidence_threshold") is not None
            else eff.get("sam_conf", 0.50)
        )
        max_boxes = int(eff.get("max_boxes", 30))

        # Point prompt mode: accept explicit points or fall back to centers of input_boxes.
        if prompt_mode == "point":
            pts = list(points or [])
            if not pts and input_boxes:
                pts = [
                    [
                        (float(b.get("x1", 0)) + float(b.get("x2", w))) / 2.0,
                        (float(b.get("y1", 0)) + float(b.get("y2", h))) / 2.0,
                    ]
                    for b in input_boxes
                ]
            if not pts:
                return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}
            out_boxes: list[dict[str, Any]] = []
            masks_b64: list[str] = []
            overlay = bgr.copy()
            if self.backend == "sam3":
                with torch.no_grad(), _amp_context(self.device):
                    state = self.processor.set_image(pil)
                    for idx, pt in enumerate(pts):
                        if hasattr(self.processor, "reset_all_prompts"):
                            self.processor.reset_all_prompts(state)
                        px, py = float(pt[0]), float(pt[1])
                        # Encode small normalized prompt box around point if point API unavailable.
                        if hasattr(self.processor, "add_point_prompt"):
                            out = self.processor.add_point_prompt(
                                point=[px / max(w, 1), py / max(h, 1)], label=True, state=state
                            )
                        else:
                            bw = 12.0 / max(w, 1)
                            bh = 12.0 / max(h, 1)
                            out = self.processor.add_geometric_prompt(
                                box=[px / max(w, 1), py / max(h, 1), bw, bh],
                                label=True,
                                state=state,
                            )
                        masks_np, scores_np = self._extract_sam3_masks(out)
                        mask_bin = None
                        mask_score = 0.9
                        if masks_np is not None:
                            best_i = int(np.argmax(scores_np))
                            mask_bin = (masks_np[best_i] > 0.5).astype(np.uint8)
                            mask_score = float(scores_np[best_i])
                        base_box = {
                            "x1": max(0.0, px - 8.0),
                            "y1": max(0.0, py - 8.0),
                            "x2": min(float(w), px + 8.0),
                            "y2": min(float(h), py + 8.0),
                            "label": "object",
                            "score": round(mask_score, 4),
                            "source_model": "sam3",
                        }
                        nb, m_b64 = _attach_mask_to_box(
                            base_box,
                            mask_bin,
                            w,
                            h,
                            mask_score=mask_score,
                            tighten=tighten,
                            overlay=overlay,
                            color_idx=idx,
                        )
                        masks_b64.append(m_b64)
                        out_boxes.append(nb)
            else:
                res = self.model.predict(
                    source=bgr,
                    points=[[[float(p[0]), float(p[1])]] for p in pts],
                    labels=[[1] for _ in pts],
                    device=self.device,
                    verbose=False,
                )
                m_data = (
                    res[0].masks.data.detach().cpu().numpy()
                    if (res and getattr(res[0], "masks", None) is not None)
                    else []
                )
                for idx, pt in enumerate(pts):
                    px, py = float(pt[0]), float(pt[1])
                    mask_bin = None
                    if idx < len(m_data):
                        m_r = cv2.resize(
                            m_data[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                        )
                        mask_bin = (m_r > 0.5).astype(np.uint8)
                    base_box = {
                        "x1": max(0.0, px - 8.0),
                        "y1": max(0.0, py - 8.0),
                        "x2": min(float(w), px + 8.0),
                        "y2": min(float(h), py + 8.0),
                        "label": "object",
                        "score": 0.9,
                        "source_model": "sam3",
                    }
                    nb, m_b64 = _attach_mask_to_box(
                        base_box,
                        mask_bin,
                        w,
                        h,
                        mask_score=0.9,
                        tighten=tighten,
                        overlay=overlay,
                        color_idx=idx,
                    )
                    masks_b64.append(m_b64)
                    out_boxes.append(nb)
            return {
                "ok": True,
                "width": w,
                "height": h,
                "boxes": out_boxes,
                "masks_b64": masks_b64,
                "mask_overlay_b64": _encode_png_b64(overlay),
            }

        # In exemplar mode, also accept inline params.exemplar_boxes when input_boxes is empty.
        active_boxes = list(input_boxes or [])
        if prompt_mode == "exemplar" and not active_boxes:
            active_boxes = _normalize_box_exemplars(
                eff.get("exemplar_boxes"), default_label="object"
            )
        if not active_boxes:
            return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}

        out_boxes = []
        masks_b64 = []
        overlay = bgr.copy()

        if self.backend == "sam3":
            with torch.no_grad(), _amp_context(self.device):
                # Performance fix: hoist set_image(pil) OUTSIDE the per-box loop!
                state = self.processor.set_image(pil)
                if prompt_mode == "exemplar":
                    # Visual exemplar PCS: feed exemplar box(es) and keep ALL matched instances.
                    if hasattr(self.processor, "reset_all_prompts"):
                        self.processor.reset_all_prompts(state)
                    out: dict[str, Any] = {}
                    for box in active_boxes:
                        x1, y1 = float(box.get("x1", 0)), float(box.get("y1", 0))
                        x2, y2 = float(box.get("x2", w)), float(box.get("y2", h))
                        cx = ((x1 + x2) / 2.0) / max(w, 1)
                        cy = ((y1 + y2) / 2.0) / max(h, 1)
                        bw = max(1.0, x2 - x1) / max(w, 1)
                        bh = max(1.0, y2 - y1) / max(h, 1)
                        out = self.processor.add_geometric_prompt(
                            box=[cx, cy, bw, bh], label=True, state=state
                        )
                    masks_np, scores_np = self._extract_sam3_masks(out)
                    if masks_np is not None:
                        lbl = str(active_boxes[0].get("label") or "object")
                        for idx in np.argsort(scores_np)[::-1]:
                            if len(out_boxes) >= max(1, max_boxes):
                                break
                            if float(scores_np[idx]) < conf_thresh:
                                continue
                            mask_bin = (masks_np[idx] > 0.5).astype(np.uint8)
                            if mask_bin.shape != (h, w):
                                mask_bin = cv2.resize(
                                    mask_bin, (w, h), interpolation=cv2.INTER_NEAREST
                                )
                            ys, xs = np.where(mask_bin > 0)
                            if len(xs) == 0:
                                continue
                            base_box = {
                                "x1": float(int(xs.min())),
                                "y1": float(int(ys.min())),
                                "x2": float(int(xs.max()) + 1),
                                "y2": float(int(ys.max()) + 1),
                                "label": lbl,
                                "score": round(float(scores_np[idx]), 4),
                                "source_model": "sam3",
                            }
                            nb, m_b64 = _attach_mask_to_box(
                                base_box,
                                mask_bin,
                                w,
                                h,
                                mask_score=float(scores_np[idx]),
                                tighten=tighten,
                                overlay=overlay,
                                color_idx=len(out_boxes),
                            )
                            masks_b64.append(m_b64)
                            out_boxes.append(nb)
                else:
                    # Standard per-box refinement reusing the single encoded image state.
                    drop_invalid = bool(eff.get("drop_invalid_mask", False))
                    split_components = bool(eff.get("split_components", False))
                    fallback_input_mask = bool(eff.get("fallback_to_input_mask", False))
                    min_area = _param_int(eff, "min_area", 40)
                    for idx, box in enumerate(active_boxes):
                        if hasattr(self.processor, "reset_all_prompts"):
                            self.processor.reset_all_prompts(state)
                        x1, y1 = float(box.get("x1", 0)), float(box.get("y1", 0))
                        x2, y2 = float(box.get("x2", w)), float(box.get("y2", h))
                        cx = ((x1 + x2) / 2.0) / max(w, 1)
                        cy = ((y1 + y2) / 2.0) / max(h, 1)
                        bw = max(1.0, x2 - x1) / max(w, 1)
                        bh = max(1.0, y2 - y1) / max(h, 1)
                        out = self.processor.add_geometric_prompt(
                            box=[cx, cy, bw, bh], label=True, state=state
                        )
                        masks_np, scores_np = self._extract_sam3_masks(out)
                        mask_bin: Any = None
                        mask_score = float(box.get("score", 1.0))
                        if masks_np is not None:
                            if mask_mode == "union":
                                sel = masks_np[scores_np >= conf_thresh]
                                if len(sel) == 0:
                                    sel = masks_np[:1]
                                mask_bin = np.any(sel > 0.5, axis=0).astype(np.uint8)
                                mask_score = float(np.max(scores_np))
                            elif mask_mode == "best":
                                best_i = int(np.argmax(scores_np))
                                mask_bin = (masks_np[best_i] > 0.5).astype(np.uint8)
                                mask_score = float(scores_np[best_i])
                            else:
                                areas = [int(np.sum(m > 0.5)) for m in masks_np]
                                best_i = int(np.argmax(areas))
                                mask_bin = (masks_np[best_i] > 0.5).astype(np.uint8)
                                mask_score = float(scores_np[best_i])
                        in_mask_bin = (
                            _decode_box_input_mask(box, w, h) if fallback_input_mask else None
                        )
                        if drop_invalid or split_components or fallback_input_mask:
                            r_boxes, r_masks = industrial_ops.refine_sam_mask_boxes(
                                box,
                                mask_bin,
                                w,
                                h,
                                mask_score=mask_score,
                                conf_thresh=conf_thresh,
                                tighten=tighten,
                                drop_invalid_mask=drop_invalid,
                                split_components=split_components,
                                fallback_to_input_mask=fallback_input_mask,
                                input_mask_bin=in_mask_bin,
                                min_area=min_area,
                                attach_fn=_attach_mask_to_box,
                                overlay=overlay,
                                color_offset=len(out_boxes),
                            )
                            out_boxes.extend(r_boxes)
                            masks_b64.extend(r_masks)
                        else:
                            nb, m_b64 = _attach_mask_to_box(
                                box,
                                mask_bin,
                                w,
                                h,
                                mask_score=mask_score,
                                tighten=tighten,
                                overlay=overlay,
                                color_idx=idx,
                            )
                            masks_b64.append(m_b64)
                            out_boxes.append(nb)
        else:
            all_bboxes = [
                [
                    float(b.get("x1", 0)),
                    float(b.get("y1", 0)),
                    float(b.get("x2", w)),
                    float(b.get("y2", h)),
                ]
                for b in active_boxes
            ]
            if prompt_mode == "exemplar":
                # Use cached SAM3SemanticPredictor for visual exemplar PCS when available.
                try:
                    predictor = self._get_semantic_predictor(conf_thresh)
                    predictor.set_image(bgr)
                    res = predictor(bboxes=all_bboxes, labels=[1] * len(all_bboxes))
                except Exception as exc:
                    raise RuntimeError(
                        "SAM 3 范例概念分割（exemplar）需要官方 sam3 包"
                        f"或支持 SAM3SemanticPredictor 的 ultralytics：{exc}"
                    ) from exc

                if res and getattr(res[0], "masks", None) is not None:
                    m_data = res[0].masks.data.detach().cpu().numpy()
                    b_data = getattr(res[0], "boxes", None)
                    confs = (
                        b_data.conf.detach().cpu().numpy()
                        if (b_data is not None and getattr(b_data, "conf", None) is not None)
                        else np.ones(len(m_data))
                    )
                    lbl = str(active_boxes[0].get("label") or "object")
                    order = (
                        np.argsort(confs)[::-1]
                        if len(confs) == len(m_data)
                        else np.arange(len(m_data))
                    )
                    for idx in order:
                        if len(out_boxes) >= max(1, max_boxes):
                            break
                        score = float(confs[idx]) if idx < len(confs) else 0.9
                        if score < conf_thresh:
                            continue
                        m_r = cv2.resize(
                            m_data[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                        )
                        mask_bin = (m_r > 0.5).astype(np.uint8)
                        ys, xs = np.where(mask_bin > 0)
                        if len(xs) == 0:
                            continue
                        base_box = {
                            "x1": float(int(xs.min())),
                            "y1": float(int(ys.min())),
                            "x2": float(int(xs.max()) + 1),
                            "y2": float(int(ys.max()) + 1),
                            "label": lbl,
                            "score": round(score, 4),
                            "source_model": "sam3",
                        }
                        nb, m_b64 = _attach_mask_to_box(
                            base_box,
                            mask_bin,
                            w,
                            h,
                            mask_score=score,
                            tighten=tighten,
                            overlay=overlay,
                            color_idx=len(out_boxes),
                        )
                        masks_b64.append(m_b64)
                        out_boxes.append(nb)
            else:
                # Performance fix: batch all bboxes into a single Ultralytics SAM predict call!
                drop_invalid = bool(eff.get("drop_invalid_mask", False))
                split_components = bool(eff.get("split_components", False))
                fallback_input_mask = bool(eff.get("fallback_to_input_mask", False))
                min_area = _param_int(eff, "min_area", 40)
                res = self.model.predict(
                    source=bgr, bboxes=all_bboxes, device=self.device, verbose=False
                )
                m_data = (
                    res[0].masks.data.detach().cpu().numpy()
                    if (res and getattr(res[0], "masks", None) is not None)
                    else []
                )
                b_data = getattr(res[0], "boxes", None) if res else None
                confs = (
                    b_data.conf.detach().cpu().numpy()
                    if (b_data is not None and getattr(b_data, "conf", None) is not None)
                    else None
                )
                for idx, box in enumerate(active_boxes):
                    mask_bin = None
                    if idx < len(m_data):
                        m_r = cv2.resize(
                            m_data[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                        )
                        mask_bin = (m_r > 0.5).astype(np.uint8)
                    mask_score = (
                        float(confs[idx]) if (confs is not None and idx < len(confs)) else 1.0
                    )
                    in_mask_bin = _decode_box_input_mask(box, w, h) if fallback_input_mask else None
                    if drop_invalid or split_components or fallback_input_mask:
                        r_boxes, r_masks = industrial_ops.refine_sam_mask_boxes(
                            box,
                            mask_bin,
                            w,
                            h,
                            mask_score=mask_score,
                            conf_thresh=conf_thresh,
                            tighten=tighten,
                            drop_invalid_mask=drop_invalid,
                            split_components=split_components,
                            fallback_to_input_mask=fallback_input_mask,
                            input_mask_bin=in_mask_bin,
                            min_area=min_area,
                            attach_fn=_attach_mask_to_box,
                            overlay=overlay,
                            color_offset=len(out_boxes),
                        )
                        out_boxes.extend(r_boxes)
                        masks_b64.extend(r_masks)
                    else:
                        nb, m_b64 = _attach_mask_to_box(
                            box,
                            mask_bin,
                            w,
                            h,
                            mask_score=mask_score,
                            tighten=tighten,
                            overlay=overlay,
                            color_idx=idx,
                        )
                        masks_b64.append(m_b64)
                        out_boxes.append(nb)

        if bool(eff.get("union_masks", False)) and out_boxes:
            out_boxes, masks_b64 = industrial_ops.union_sam_masks_to_boxes(
                out_boxes,
                masks_b64,
                w,
                h,
                min_area=_param_int(eff, "min_area", 40),
                source_model="sam3",
            )

        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": out_boxes,
            "masks_b64": masks_b64,
            "mask_overlay_b64": _encode_png_b64(overlay),
        }


# ---------------------------------------------------------------------------
# Runner Builder & JSON-Lines Worker Protocol


def build_runner(spec: dict[str, Any]) -> Any:
    model_key = str(spec.get("model", ""))
    models_dir = Path(str(spec.get("models_dir", "/data/prelabel/models")))
    params = spec.get("params") or {}
    ok_paths = list(spec.get("ok_paths") or [])
    device = spec.get("device")
    if model_key == "dinov2":
        return DINOv2Runner(models_dir, params, ok_paths, device=device)
    if model_key == "anomalib":
        return AnomalibRunner(models_dir, params, ok_paths, device=device)
    if model_key == "musc":
        return MuScRunner(models_dir, params, ok_paths, device=device)
    if model_key == "llmdet":
        return LLMDetRunner(models_dir, params, device=device)
    if model_key == "groundingdino":
        return GroundingDINORunner(models_dir, params, device=device)
    if model_key == "yoloe26":
        return YOLOE26Runner(models_dir, params, device=device)
    if model_key == "wevisone":
        return WeVisOneRunner(models_dir, params, device=device)
    if model_key == "locateanything":
        return LocateAnythingRunner(models_dir, params, device=device)
    if model_key == "sam2":
        return SAM2Runner(models_dir, params, device=device)
    if model_key == "sam3":
        return SAM3Runner(models_dir, params, device=device)
    if model_key == "opencv":
        from .opencv_runner import OpenCVRunner

        return OpenCVRunner(
            params,
            ok_paths,
            ok_reference_path=spec.get("ok_reference_path"),
            device="cpu",
        )
    raise ValueError(f"不支持的本地预标注模型：{model_key}")


def _invoke_runner_infer(
    runner: Any,
    img_path: str,
    input_boxes: list[dict[str, Any]],
    *,
    params: dict[str, Any] | None,
    ok_paths: list[str] | None,
    points: list[list[float]] | None,
    ok_reference_path: str | None = None,
    mask_paths: list[str] | None = None,
    heatmap_path: str | None = None,
    input_coord_transform: dict[str, Any] | None = None,
    role: str | None = None,
    image_id: Any = None,
) -> dict[str, Any]:
    sig = inspect.signature(runner.infer)
    kwargs: dict[str, Any] = {
        "params": params,
        "ok_paths": ok_paths,
    }
    if "points" in sig.parameters:
        kwargs["points"] = points
    if "ok_reference_path" in sig.parameters and ok_reference_path is not None:
        kwargs["ok_reference_path"] = ok_reference_path
    if "mask_paths" in sig.parameters and mask_paths is not None:
        kwargs["mask_paths"] = mask_paths
    if "heatmap_path" in sig.parameters and heatmap_path is not None:
        kwargs["heatmap_path"] = heatmap_path
    if "input_coord_transform" in sig.parameters and input_coord_transform is not None:
        kwargs["input_coord_transform"] = input_coord_transform
    if "role" in sig.parameters and role is not None:
        kwargs["role"] = role
    if "image_id" in sig.parameters and image_id is not None:
        kwargs["image_id"] = image_id
    return runner.infer(img_path, input_boxes, **kwargs)


def serve(spec_text: str, stdin: IO[bytes], out: IO[str]) -> int:
    def emit(msg: dict[str, Any]) -> None:
        out.write(json.dumps(msg, ensure_ascii=False) + "\n")
        out.flush()

    def fail(error: str, detail: str | None = None) -> int:
        emit({"ok": False, "error": error, "detail": detail})
        return 1

    try:
        spec = json.loads(spec_text)
        started = time.monotonic()
        runner = build_runner(spec)
    except Exception as exc:
        return fail(f"加载预标注模型失败：{exc}", traceback.format_exc()[-4000:])

    ready_payload: dict[str, Any] = {
        "ready": True,
        "model": spec.get("model"),
        "device": getattr(runner, "device", "cpu"),
        "memory_bank_size": int(getattr(runner, "ok_sample_count", 0)),
        "fit_ms": int((time.monotonic() - started) * 1000),
    }
    if getattr(runner, "calibration", None) is not None:
        ready_payload["calibration"] = runner.calibration
    if getattr(runner, "setup_logs", ""):
        ready_payload["setup_logs"] = runner.setup_logs
    emit(ready_payload)

    while True:
        line = stdin.readline()
        if not line.strip():
            return 0
        try:
            req = json.loads(line)
            item_id = req.get("id")
        except Exception as exc:
            return fail(f"推理请求格式无效：{exc}")

        cmd = req.get("cmd")
        if cmd == "fit_ok":
            try:
                if not hasattr(runner, "fit_ok"):
                    raise RuntimeError("当前模型不支持 OK 特征记忆库操作")
                count = int(runner.fit_ok(list(req.get("ok_paths") or [])))
                fit_resp: dict[str, Any] = {"id": item_id, "ok": True, "memory_bank_size": count}
                if getattr(runner, "calibration", None) is not None:
                    fit_resp["calibration"] = runner.calibration
                emit(fit_resp)
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"构建 OK 记忆库失败：{exc}"})
            continue
        if cmd == "clear_ok":
            try:
                if hasattr(runner, "clear_ok"):
                    runner.clear_ok()
                emit({"id": item_id, "ok": True, "memory_bank_size": 0})
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"清空 OK 记忆库失败：{exc}"})
            continue
        if cmd == "infer_batch":
            try:
                items = list(req.get("items") or [])
                req_params = req.get("params") if isinstance(req.get("params"), dict) else None
                if hasattr(runner, "infer_batch"):
                    results = runner.infer_batch(items, params=req_params)
                else:
                    results = []
                    for it in items:
                        try:
                            r = _invoke_runner_infer(
                                runner,
                                str(it["path"]),
                                it.get("boxes") or [],
                                params=it.get("params")
                                if isinstance(it.get("params"), dict)
                                else req_params,
                                ok_paths=it.get("ok_paths")
                                if isinstance(it.get("ok_paths"), list)
                                else None,
                                points=it.get("points")
                                if isinstance(it.get("points"), list)
                                else None,
                                ok_reference_path=it.get("ok_reference_path"),
                                mask_paths=it.get("mask_paths")
                                if isinstance(it.get("mask_paths"), list)
                                else None,
                                heatmap_path=it.get("heatmap_path"),
                                input_coord_transform=it.get("input_coord_transform")
                                if isinstance(it.get("input_coord_transform"), dict)
                                else None,
                                role=it.get("role"),
                                image_id=it.get("id"),
                            )
                            r["id"] = it.get("id")
                            results.append(r)
                        except Exception as exc:
                            results.append({"id": it.get("id"), "ok": False, "error": str(exc)})
                emit({"id": item_id, "ok": True, "results": results})
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"批量推理失败：{exc}"})
            continue

        try:
            img_path = req["path"]
            input_boxes = req.get("boxes") or []
            input_points = req.get("points") if isinstance(req.get("points"), list) else None
            req_params = req.get("params") if isinstance(req.get("params"), dict) else None
            req_ok_paths = req.get("ok_paths") if isinstance(req.get("ok_paths"), list) else None
            req_ok_ref = req.get("ok_reference_path")
            req_mask_paths = (
                req.get("mask_paths") if isinstance(req.get("mask_paths"), list) else None
            )
            req_heatmap_path = req.get("heatmap_path")
            req_input_tf = (
                req.get("input_coord_transform")
                if isinstance(req.get("input_coord_transform"), dict)
                else None
            )
            req_role = req.get("role")
        except Exception as exc:
            return fail(f"推理请求格式无效：{exc}")
        try:
            res = _invoke_runner_infer(
                runner,
                img_path,
                input_boxes,
                params=req_params,
                ok_paths=req_ok_paths,
                points=input_points,
                ok_reference_path=str(req_ok_ref) if req_ok_ref else None,
                mask_paths=req_mask_paths,
                heatmap_path=str(req_heatmap_path) if req_heatmap_path else None,
                input_coord_transform=req_input_tf,
                role=str(req_role) if req_role else None,
                image_id=item_id,
            )
            res["id"] = item_id
            emit(res)
        except Exception as exc:
            emit({"id": item_id, "ok": False, "error": f"推理失败：{exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trainmaster_trainer.prelabel.worker")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec", help="JSON spec")
    group.add_argument("--spec-file", help="Path to JSON spec file")
    args = parser.parse_args(argv)
    spec_text = (
        Path(args.spec_file).read_text(encoding="utf-8") if args.spec_file else str(args.spec or "")
    )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    sys.stdout.flush()
    json_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    with contextlib.redirect_stdout(sys.stderr):
        return serve(spec_text, sys.stdin.buffer, json_out)


if __name__ == "__main__":
    raise SystemExit(main())
