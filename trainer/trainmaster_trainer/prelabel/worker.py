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
from collections.abc import Mapping, Sequence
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
    if mode == "p95":
        return "p95"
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


def _musc_score_batch_cuda(
    patch_grids: Sequence[Any],
    cls_feats: Any | None,
    *,
    degrees: list[int],
    msm_percent: float,
    rscin_k: int,
    device: str,
) -> list[Any]:
    """GPU-accelerated MuSc LNAMD + MSM + RsCIN using fp16 Tensor Core matmul."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    b = len(patch_grids)
    g_h, g_w, d = patch_grids[0].shape
    n_patches = g_h * g_w
    grids_t = torch.from_numpy(np.stack(patch_grids, axis=0).astype(np.float32)).to(device)

    def _lnamd_cuda(x: Any, r: int) -> Any:
        # x: (B, G_h, G_w, D) -> (B, N, D) L2-normalized
        if r <= 1:
            flat = x.reshape(b, n_patches, d)
        else:
            x_nchw = x.permute(0, 3, 1, 2)
            pad_l = r // 2
            pad_r = max(0, r - 1 - pad_l)
            padded = F.pad(x_nchw, (pad_l, pad_r, pad_l, pad_r), mode="replicate")
            agg = F.avg_pool2d(padded, kernel_size=r, stride=1)
            flat = agg.permute(0, 2, 3, 1).reshape(b, n_patches, d)
        return F.normalize(flat, dim=-1, eps=1e-6)

    with torch.no_grad():
        if b == 1:
            accum = torch.zeros((n_patches,), dtype=torch.float32, device=device)
            yy = torch.arange(g_h, device=device)
            xx = torch.arange(g_w, device=device)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1).float()
            dist2 = torch.cdist(coords, coords, p=2.0).pow(2)
            for r in degrees:
                feats = _lnamd_cuda(grids_t, r)[0]
                sim = torch.mm(feats, feats.T)
                excl = max(r, 2)
                sim = sim.masked_fill(dist2 <= float(excl * excl), -1.0)
                k = min(5, max(1, n_patches - 1))
                topk = torch.topk(sim, k=k, dim=-1).values
                accum += (1.0 - topk.mean(dim=-1)).clamp(0.0, 1.0)
            return [
                (accum / float(len(degrees))).reshape(g_h, g_w).cpu().numpy().astype(np.float32)
            ]

        accum_maps = torch.zeros((b, n_patches), dtype=torch.float32, device=device)
        keep_peers = max(1, int(math.ceil(max(0.05, min(1.0, float(msm_percent))) * (b - 1))))
        use_fp16 = device.startswith("cuda")
        peer_chunk = 16

        for r in degrees:
            scale_feats = _lnamd_cuda(grids_t, r)
            if use_fp16:
                scale_feats = scale_feats.half()
            for i in range(b):
                fi = scale_feats[i]  # (N, D)
                peer_indices = [j for j in range(b) if j != i]
                peer_dists = torch.empty(
                    (n_patches, len(peer_indices)), dtype=torch.float32, device=device
                )
                col = 0
                for start in range(0, len(peer_indices), peer_chunk):
                    chunk_ids = peer_indices[start : start + peer_chunk]
                    c_len = len(chunk_ids)
                    peers = scale_feats[chunk_ids].reshape(c_len * n_patches, d)
                    sim = torch.mm(fi, peers.T).view(n_patches, c_len, n_patches)
                    max_sim = sim.max(dim=-1).values.float()
                    peer_dists[:, col : col + c_len] = (1.0 - max_sim).clamp(0.0, 1.0)
                    col += c_len
                if keep_peers < b - 1:
                    lowest = torch.topk(peer_dists, k=keep_peers, dim=-1, largest=False).values
                else:
                    lowest = peer_dists
                accum_maps[i] += lowest.mean(dim=-1)

        maps_np = (
            (accum_maps / float(len(degrees))).reshape(b, g_h, g_w).cpu().numpy().astype(np.float32)
        )

    maps = [maps_np[i] for i in range(b)]
    return _musc_apply_rscin(maps, cls_feats, rscin_k=rscin_k)


def _musc_apply_rscin(maps: list[Any], cls_feats: Any | None, *, rscin_k: int = 3) -> list[Any]:
    """RsCIN: refine image-level scaling via constrained image-level neighborhood."""
    import numpy as np

    b = len(maps)
    if cls_feats is None or b < 3:
        return maps
    cls = np.asarray(cls_feats, dtype=np.float32)
    if cls.shape[0] != b:
        return maps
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
    return refined


def _linear_percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Pure-Python linear-interpolated percentile matching numpy.percentile."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(float(n - 1), (float(q) / 100.0) * float(n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _compute_musc_fallback_threshold(
    peaks: Sequence[float],
    params: Mapping[str, Any] | None = None,
    *,
    score_maps: Sequence[Any] | None = None,
) -> float:
    """Compute adaptive MuSc fallback threshold anchored to batch distribution.

    Two modes are supported via ``musc_threshold_mode``:
    - ``"peak"`` (default, backward-compatible): uses image-level peak distribution
      ``max(p80, p50 * 1.25, min_floor)`` when >= 2 images exist, else ``score_threshold``.
    - ``"patch"``: uses flattened patch-level distribution across all score maps
      ``max(p_hi, p95 * p95_mult, min_floor)`` (defaults: p99.5, p95*1.5, min_floor=0.12).
      Because >=95% of patches remain normal surface even on an all-NG batch (or even a
      single image under intra-image spatial MuSc), patch-level calibration stays robust
      when >50% of images in the small Bucket-C batch are defective.
    """
    eff = dict(params) if params else {}
    thr_mode = str(eff.get("musc_threshold_mode", "peak") or "peak").strip().lower()
    if thr_mode == "patch" and score_maps:
        patch_pct = max(50.0, min(99.99, _param_float(eff, "musc_patch_percentile", 99.5)))
        p95_mult = max(0.0, _param_float(eff, "musc_patch_p95_mult", 1.5))
        min_floor = max(1e-4, _param_float(eff, "musc_min_threshold", 0.12))
        try:
            import numpy as np

            arrays = []
            for m in score_maps:
                arr = np.asarray(m, dtype=np.float64).ravel()
                arr = arr[np.isfinite(arr)]
                if arr.size > 0:
                    arrays.append(arr)
            if arrays:
                all_vals = np.concatenate(arrays, axis=0)
                p95 = float(np.percentile(all_vals, 95.0))
                p_hi = float(np.percentile(all_vals, patch_pct))
                return max(p_hi, p95 * p95_mult, min_floor)
        except Exception:
            flat: list[float] = []
            for m in score_maps:
                if hasattr(m, "ravel"):
                    seq = m.ravel().tolist()
                elif isinstance(m, (list, tuple)):
                    seq = [
                        float(v)
                        for row in m
                        for v in (row if isinstance(row, (list, tuple)) else [row])
                    ]
                else:
                    seq = []
                for v in seq:
                    fv = float(v)
                    if math.isfinite(fv):
                        flat.append(fv)
            if flat:
                flat.sort()
                p95 = _linear_percentile(flat, 95.0)
                p_hi = _linear_percentile(flat, patch_pct)
                return max(p_hi, p95 * p95_mult, min_floor)

    finite_peaks = sorted(float(p) for p in peaks if math.isfinite(float(p)))
    if len(finite_peaks) >= 2:
        p50 = _linear_percentile(finite_peaks, 50.0)
        p80 = _linear_percentile(finite_peaks, 80.0)
        min_floor = max(1e-4, _param_float(eff, "musc_min_threshold", 0.0))
        return max(p80, p50 * 1.25, min_floor)
    return max(1e-4, _param_float(eff, "score_threshold", 0.45))


def musc_score_batch(
    patch_grids: Sequence[Any],
    cls_feats: Any | None = None,
    *,
    r_list: Sequence[int] = (1, 3, 5),
    msm_percent: float = 0.3,
    rscin_k: int = 3,
    device: str | None = None,
) -> list[Any]:
    """Compute MuSc (ICLR 2024 / TPAMI 2026) zero-shot anomaly score maps for a batch.

    Implements LNAMD + Mutual Scoring Mechanism (MSM) + Re-scoring with Constrained
    Image-level Neighborhood (RsCIN) over a list of spatial patch grids (G, G, D).
    Automatically accelerates LNAMD + MSM via PyTorch CUDA fp16 matmul when `device`
    points to a CUDA GPU, with exact CPU NumPy fallback.
    """
    import numpy as np

    b = len(patch_grids)
    if b == 0:
        return []
    degrees = [max(1, int(r)) for r in r_list if int(r) >= 1] or [1, 3, 5]

    if device and str(device).strip().lower().startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return _musc_score_batch_cuda(
                    patch_grids,
                    cls_feats,
                    degrees=degrees,
                    msm_percent=msm_percent,
                    rscin_k=rscin_k,
                    device=str(device),
                )
        except Exception as exc:
            log.warning("MuSc CUDA acceleration failed, falling back to CPU NumPy: %s", exc)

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
    return _musc_apply_rscin(maps, cls_feats, rscin_k=rscin_k)


def _infer_pos_embed_grid(
    num_tokens: int,
    *,
    grid_size: Any = None,
    num_prefix_tokens: int | None = None,
) -> tuple[int, int, int] | None:
    """Infer (grid_h, grid_w, prefix_tokens) for a 1D sequence of ViT pos_embed tokens."""
    if num_tokens <= 0:
        return None
    if isinstance(grid_size, (tuple, list)) and len(grid_size) == 2:
        try:
            gh, gw = int(grid_size[0]), int(grid_size[1])
        except (TypeError, ValueError):
            gh, gw = 0, 0
        if gh > 0 and gw > 0 and gh * gw <= num_tokens:
            return gh, gw, num_tokens - gh * gw
    if isinstance(num_prefix_tokens, int) and 0 <= num_prefix_tokens < num_tokens:
        rem = num_tokens - num_prefix_tokens
        g = math.isqrt(rem)
        if g > 0 and g * g == rem:
            return g, g, num_prefix_tokens
    g = math.isqrt(num_tokens)
    prefix = num_tokens - g * g
    if g > 0 and 0 <= prefix <= 32:
        return g, g, prefix
    return None


def _load_state_dict_with_pos_embed(model: Any, state: Mapping[str, Any]) -> Any:
    """Load ViT checkpoint state_dict, resampling 2D spatial pos_embed on resolution mismatch.

    DINOv2 pretrain checkpoints ship with 518px pos_embed (37x37 + prefix tokens, e.g. [1, 1370, D]).
    PyTorch raises RuntimeError on shape mismatch even when strict=False, so whenever the target
    model is built at a different img_size (e.g. 224px -> [1, 257, D] or 336px -> [1, 577, D]),
    we resample the 2D patch grid while preserving CLS / register prefix tokens.
    """
    raw_state: Mapping[str, Any] = state
    if isinstance(raw_state, Mapping) and isinstance(raw_state.get("state_dict"), Mapping):
        raw_state = raw_state["state_dict"]
    adjusted: dict[str, Any] = dict(raw_state)

    model_state = model.state_dict() if callable(getattr(model, "state_dict", None)) else {}
    if "pos_embed" in adjusted and "pos_embed" in model_state:
        src_pos = adjusted["pos_embed"]
        dst_pos = model_state["pos_embed"]
        src_shape = tuple(getattr(src_pos, "shape", ()))
        dst_shape = tuple(getattr(dst_pos, "shape", ()))
        if (
            src_shape != dst_shape
            and len(src_shape) == 3
            and len(dst_shape) == 3
            and src_shape[0] == dst_shape[0]
            and src_shape[2] == dst_shape[2]
        ):
            batch, src_tokens, dim = src_shape
            dst_tokens = dst_shape[1]
            patch_embed = getattr(model, "patch_embed", None)
            dst_grid = _infer_pos_embed_grid(
                dst_tokens,
                grid_size=getattr(patch_embed, "grid_size", None),
                num_prefix_tokens=getattr(model, "num_prefix_tokens", None),
            )
            src_grid: tuple[int, int, int] | None = None
            if dst_grid is not None:
                new_h, new_w, dst_prefix = dst_grid
                src_grid = _infer_pos_embed_grid(src_tokens, num_prefix_tokens=dst_prefix)
                if src_grid is None:
                    src_grid = _infer_pos_embed_grid(src_tokens)

            if dst_grid is not None and src_grid is not None:
                import torch
                import torch.nn.functional as F

                new_h, new_w, dst_prefix = dst_grid
                old_h, old_w, src_prefix = src_grid
                orig_dtype = getattr(src_pos, "dtype", None)

                def _cast_dtype(tensor: Any) -> Any:
                    if orig_dtype is not None and getattr(tensor, "dtype", None) != orig_dtype:
                        return tensor.to(dtype=orig_dtype)
                    return tensor

                def _attach_prefix(patch_out: Any) -> Any:
                    patch_cast = _cast_dtype(patch_out)
                    if dst_prefix == 0:
                        return patch_cast
                    parts: list[Any] = []
                    keep_src = min(src_prefix, dst_prefix)
                    if keep_src > 0:
                        parts.append(_cast_dtype(src_pos[:, :keep_src, :]))
                    if dst_prefix > keep_src:
                        pad = dst_pos[:, keep_src:dst_prefix, :]
                        src_dev = getattr(src_pos, "device", None)
                        dst_dev = getattr(dst_pos, "device", None)
                        if src_dev is not None and dst_dev is not None and src_dev != dst_dev:
                            pad = pad.to(device=src_dev, dtype=orig_dtype)
                        else:
                            pad = _cast_dtype(pad)
                        parts.append(pad)
                    parts.append(patch_cast)
                    return torch.cat(parts, dim=1)

                try:
                    from timm.layers.pos_embed import resample_abs_pos_embed
                except Exception:
                    resample_abs_pos_embed = None

                no_grad_ctx = getattr(torch, "no_grad", None)
                grad_guard = no_grad_ctx() if callable(no_grad_ctx) else contextlib.nullcontext()
                resampled: Any = None
                with grad_guard:
                    if resample_abs_pos_embed is not None:
                        try:
                            if src_prefix == dst_prefix:
                                resampled = resample_abs_pos_embed(
                                    src_pos,
                                    new_size=[new_h, new_w],
                                    old_size=[old_h, old_w],
                                    num_prefix_tokens=src_prefix,
                                )
                            else:
                                patch_only = resample_abs_pos_embed(
                                    src_pos[:, src_prefix:, :],
                                    new_size=[new_h, new_w],
                                    old_size=[old_h, old_w],
                                    num_prefix_tokens=0,
                                )
                                resampled = _attach_prefix(patch_only)
                        except Exception as exc:
                            log.debug(
                                "resample_abs_pos_embed failed (%s), falling back to bicubic F.interpolate",
                                exc,
                            )
                            resampled = None

                    if resampled is None:
                        patch = (
                            src_pos[:, src_prefix:, :]
                            .float()
                            .reshape(batch, old_h, old_w, dim)
                            .permute(0, 3, 1, 2)
                        )
                        patch = F.interpolate(
                            patch,
                            size=(new_h, new_w),
                            mode="bicubic",
                            align_corners=False,
                        )
                        patch = patch.permute(0, 2, 3, 1).reshape(batch, new_h * new_w, dim)
                        resampled = _attach_prefix(patch)

                    resampled = _cast_dtype(resampled)
                if tuple(getattr(resampled, "shape", ())) == dst_shape:
                    adjusted["pos_embed"] = resampled
                    log.debug(
                        "Resampled pos_embed %s (%dx%d, prefix=%d) -> %s (%dx%d, prefix=%d)",
                        src_shape,
                        old_h,
                        old_w,
                        src_prefix,
                        dst_shape,
                        new_h,
                        new_w,
                        dst_prefix,
                    )

    return model.load_state_dict(adjusted, strict=False)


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
    _load_state_dict_with_pos_embed(model, state)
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


def _build_de_reflection_mask(bgr: Any, grid: int) -> Any:
    """Detect dark bottom glass-table reflection rows and return a (grid, grid) suppression multiplier.

    Side-view cameras over dark glass tables often capture mirror reflections below the workpiece.
    Rows in the bottom 35% of the frame whose 75th-percentile luminance falls below the dark table
    threshold are attenuated (0.15x) so reflections do not trigger false defect boxes while bright
    bottom-edge cameras remain untouched.
    """
    import cv2
    import numpy as np

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if getattr(bgr, "ndim", 2) == 3 else bgr
    h = int(gray.shape[0])
    mask = np.ones((grid, grid), dtype=np.float32)
    if h <= 0 or grid <= 2:
        return mask
    max_dark_rows = max(1, int(round(grid * 0.35)))
    row_h = max(1.0, float(h) / float(grid))
    suppress_from = grid
    for gr in range(grid - 1, grid - 1 - max_dark_rows, -1):
        y0 = int(round(gr * row_h))
        y1 = min(h, max(y0 + 1, int(round((gr + 1) * row_h))))
        p75 = float(np.percentile(gray[y0:y1, :], 75))
        if p75 < 55.0:
            suppress_from = gr
        else:
            break
    if suppress_from < grid:
        mask[suppress_from:, :] = 0.15
    return mask


class DINOv2Runner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        ok_paths: list[str],
        *,
        device: str | None = None,
        source_model: str = "dinov2",
    ) -> None:
        from . import backbones

        self.device = _pick_device(device)
        self.params = dict(params or {})
        self.source_model = source_model
        default_backbone = "dinov3_vits16" if source_model == "dinov3" else "dinov2_vits14"
        backbone_key = backbones.normalize_backbone_key(
            self.params.get("backbone"), default=default_backbone
        )
        self.backbone_key = backbone_key
        default_resize = "letterbox" if source_model == "dinov3" else "stretch"
        self.resize_mode = str(self.params.get("resize_mode") or default_resize).strip().lower()
        if self.resize_mode not in ("letterbox", "stretch"):
            self.resize_mode = default_resize

        req_size_raw = self.params.get("image_size") or self.params.get("img_size")
        req_size = int(req_size_raw) if req_size_raw else None
        self.model, bspec, self.img_size, self.weight_path = backbones.load_dino_backbone(
            models_dir,
            backbone_key,
            img_size=req_size,
            device=self.device,
        )
        self.patch_size = bspec.patch_size
        self.memory_bank: Any = None
        self.memory_bank_token_orig_indices: Any = None
        self.subspace: dict[str, Any] | None = None
        self.ok_sample_count: int = 0
        self.ok_global_feats: Any = None
        self.ok_orig_indices: list[int] = []
        self.ok_kept_paths: list[str] = []
        self.calibration: dict[str, Any] | None = None
        if ok_paths:
            self.fit_ok(ok_paths)

    def _extract_tokens_with_geom(self, bgr: Any) -> tuple[Any, int, dict[str, Any]]:
        from . import backbones

        return backbones.extract_patch_tokens(
            self.model,
            bgr,
            img_size=self.img_size,
            patch_size=self.patch_size,
            device=self.device,
            resize_mode=self.resize_mode,
        )

    def _extract_tokens(self, bgr: Any) -> tuple[Any, int]:
        patches, grid, _ = self._extract_tokens_with_geom(bgr)
        return patches, grid

    def _extract_tokens_compat(self, bgr: Any) -> tuple[Any, int, dict[str, Any]]:
        """提取 patch token 与几何元数据；兼容单测中通过 monkeypatch 覆写 _extract_tokens 的场景。"""
        resize_mode = getattr(self, "resize_mode", "stretch")
        if "_extract_tokens" in self.__dict__ or resize_mode != "letterbox":
            patches, grid = self._extract_tokens(bgr)
            h0, w0 = int(bgr.shape[0]), int(bgr.shape[1])
            return (
                patches,
                grid,
                {
                    "mode": "stretch",
                    "orig_h": h0,
                    "orig_w": w0,
                    "img_size": int(getattr(self, "img_size", 518)),
                },
            )
        return self._extract_tokens_with_geom(bgr)

    def _valid_mask_2d(self, grid: int, geom: Mapping[str, Any]) -> Any:
        if getattr(self, "resize_mode", "stretch") != "letterbox":
            return None
        from . import backbones

        return backbones.letterbox_valid_patch_mask(grid, geom)

    def _finalize_score_map(
        self,
        dist: Any,
        grid: int,
        geom: Mapping[str, Any],
        bgr_proc: Any,
        de_reflection: bool,
    ) -> Any:
        if getattr(self, "resize_mode", "stretch") == "letterbox":
            from . import backbones

            valid_mask = backbones.letterbox_valid_patch_mask(grid, geom)
            dist = dist * valid_mask.astype(dist.dtype)
            dist = backbones.unmap_heatmap_to_orig(dist, geom)
        if de_reflection:
            refl_mask = _build_de_reflection_mask(bgr_proc, grid)
            if dist.shape[0] == refl_mask.shape[0] and dist.shape[1] == refl_mask.shape[1]:
                dist = dist * refl_mask
            else:
                import cv2

                refl_resized = cv2.resize(
                    refl_mask,
                    (dist.shape[1], dist.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                dist = dist * refl_resized
        return dist

    def _match_nearest_ok(
        self,
        patches: Any,
        ok_globals: Any,
        ok_orig_indices: Sequence[int],
        *,
        exclude_orig_idx: int | None = None,
        valid_mask_1d: Any = None,
    ) -> tuple[int | None, float | None, int | None]:
        """返回 (在原 ok_paths 中的索引, 余弦相似度, 在去重后 ok_kept_paths 中的位置)。"""
        import numpy as np

        if ok_globals is None or len(ok_orig_indices) == 0:
            return None, None, None
        p_np = patches.detach().cpu().numpy().astype(np.float32)
        if valid_mask_1d is not None and bool(np.any(valid_mask_1d)):
            g = p_np[valid_mask_1d].mean(axis=0).astype(np.float32)
        else:
            g = p_np.mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(g))
        if n > 1e-6:
            g = g / n
        sims = np.asarray(ok_globals @ g, dtype=np.float32).copy()
        if exclude_orig_idx is not None:
            for pos, oi in enumerate(ok_orig_indices):
                if int(oi) == int(exclude_orig_idx):
                    sims[pos] = -2.0
            if float(np.max(sims)) <= -1.5:
                return None, None, None
        best_pos = int(np.argmax(sims))
        best_score = round(float(sims[best_pos]), 4)
        return int(ok_orig_indices[best_pos]), best_score, best_pos

    def _build_bank_and_subspace(self, ok_paths: list[str], pca_ev: float) -> dict[str, Any]:
        import numpy as np
        import torch

        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        use_de_refl = bool(self.params.get("de_reflection", False))
        unique_paths, orig_indices, dedup_removed = industrial_ops.dedupe_ok_paths(ok_paths)

        banks: list[Any] = []
        bank_token_ids: list[Any] = []
        per_ok_patches: list[Any] = []
        per_ok_valid_patches: list[Any] = []
        per_ok_geoms: list[dict[str, Any]] = []
        per_ok_bgrs: list[Any] = []
        global_vecs: list[Any] = []
        kept_orig_indices: list[int] = []
        kept_paths: list[str] = []
        grid_last = self.img_size // self.patch_size
        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid_last, geom = self._extract_tokens_compat(bgr_f)
                p_cpu = patches.cpu()
                p_np = p_cpu.numpy()
                vm_2d = self._valid_mask_2d(grid_last, geom)
                if vm_2d is not None:
                    vm_1d = vm_2d.reshape(-1)
                    valid_cpu = p_cpu[torch.from_numpy(vm_1d)]
                    valid_np = p_np[vm_1d]
                else:
                    valid_cpu = p_cpu
                    valid_np = p_np
                banks.append(valid_cpu)
                bank_token_ids.append(
                    torch.full((valid_cpu.shape[0],), int(orig_idx), dtype=torch.long)
                )
                per_ok_patches.append(p_np)
                per_ok_valid_patches.append(valid_np)
                per_ok_geoms.append(geom)
                per_ok_bgrs.append(bgr_f if use_de_refl else None)
                gv = valid_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                global_vecs.append(gv / gn if gn > 1e-6 else gv)
                kept_orig_indices.append(orig_idx)
                kept_paths.append(p)
            except Exception as exc:
                log.warning(
                    "%s skipping unreadable OK sample %s: %s",
                    getattr(self, "source_model", "dinov2"),
                    p,
                    exc,
                )
        if not banks:
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 DINOv2 / SubspaceAD 特征库")
        bank = torch.cat(banks, dim=0)
        bank_tok_orig = torch.cat(bank_token_ids, dim=0)
        max_bank = int(self.params.get("max_memory_tokens", 12000))
        if bank.shape[0] > max_bank:
            idx = torch.linspace(0, bank.shape[0] - 1, max_bank).long()
            bank = bank[idx]
            bank_tok_orig = bank_tok_orig[idx]
        subspace = fit_subspacead_pca(bank.numpy(), pca_ev=pca_ev)
        bank_dev = bank.to(self.device)
        bank_tok_orig_dev = bank_tok_orig.to(self.device)
        ok_globals = np.stack(global_vecs, axis=0).astype(np.float32)

        # Leave-one-out / in-distribution OK peak calibration (Spec Stage 2.2)
        method = str(self.params.get("method", "subspacead")).strip().lower()
        cal_mode = _resolve_calibration_mode(self.params)
        thr_mult = _param_float(self.params, "threshold_multiplier", 1.0)
        fallback_thr = _param_float(self.params, "score_threshold", 0.45)

        ok_peaks: list[float] = []
        loo_unavailable = method != "subspacead" and len(per_ok_patches) <= 1
        if not loo_unavailable:
            with torch.no_grad():
                for idx_i, p_np in enumerate(per_ok_patches):
                    if method == "subspacead":
                        s_map = score_subspacead_pca(p_np, subspace).reshape(grid_last, grid_last)
                    else:
                        # Leave-one-out against other OK valid patches aligned with inference bank size & device.
                        others = [
                            per_ok_valid_patches[j]
                            for j in range(len(per_ok_valid_patches))
                            if j != idx_i
                        ]
                        other_mat = np.concatenate(others, axis=0)
                        if other_mat.shape[0] > max_bank:
                            sel = np.linspace(0, other_mat.shape[0] - 1, max_bank).astype(np.int64)
                            other_mat = other_mat[sel]
                        q_t = torch.from_numpy(p_np).to(self.device)
                        b_t = torch.from_numpy(other_mat).to(self.device)
                        sim = torch.matmul(q_t, b_t.T)
                        s_map = (
                            (1.0 - sim.max(dim=-1).values)
                            .clamp(0.0, 2.0)
                            .reshape(grid_last, grid_last)
                            .cpu()
                            .numpy()
                        )
                    s_map = self._finalize_score_map(
                        s_map, grid_last, per_ok_geoms[idx_i], per_ok_bgrs[idx_i], use_de_refl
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
            model=getattr(self, "source_model", "dinov2"),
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
            "bank_token_orig_indices": bank_tok_orig_dev,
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
        self.memory_bank_token_orig_indices = fitted["bank_token_orig_indices"]
        self.subspace = fitted["subspace"]
        self.ok_sample_count = int(fitted["ok_used"])
        self.ok_global_feats = fitted["ok_globals"]
        self.ok_orig_indices = list(fitted["ok_orig_indices"])
        self.ok_kept_paths = list(fitted["ok_kept_paths"])
        self.calibration = fitted["calibration"]
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.memory_bank_token_orig_indices = None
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
        *,
        bank_token_orig_indices: Any = None,
        exclude_orig_idx: int | None = None,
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
            if exclude_orig_idx is not None and bank_token_orig_indices is not None:
                self_mask = bank_token_orig_indices == int(exclude_orig_idx)
                if bool(self_mask.any()) and not bool(self_mask.all()):
                    sim = sim.masked_fill(self_mask.unsqueeze(0), -2.0)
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
        bank_tok_orig = getattr(self, "memory_bank_token_orig_indices", None)
        subspace = self.subspace
        ok_globals = self.ok_global_feats
        ok_orig_indices = self.ok_orig_indices
        ok_kept_paths = self.ok_kept_paths
        calib = self.calibration
        if ok_paths:
            fitted = self._build_bank_and_subspace(ok_paths, float(eff.get("pca_ev", 0.99)))
            bank = fitted["bank"]
            bank_tok_orig = fitted["bank_token_orig_indices"]
            subspace = fitted["subspace"]
            ok_globals = fitted["ok_globals"]
            ok_orig_indices = fitted["ok_orig_indices"]
            ok_kept_paths = fitted["ok_kept_paths"]
            calib = fitted["calibration"]

        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = _param_int(eff, "aug_filter_kernel", 3)
        bgr_proc = industrial_ops.apply_aug_filter(bgr_orig, aug_filter, aug_kernel)
        patches_init, grid, geom = self._extract_tokens_compat(bgr_proc)
        init_vm_2d = self._valid_mask_2d(grid, geom)
        exclude_ok_idx = eff.get("_exclude_ok_index")
        if not isinstance(exclude_ok_idx, int):
            exclude_ok_idx = None
        nearest_ok_idx, nearest_ok_score, nearest_pos = self._match_nearest_ok(
            patches_init,
            ok_globals,
            ok_orig_indices,
            exclude_orig_idx=exclude_ok_idx,
            valid_mask_1d=init_vm_2d.reshape(-1) if init_vm_2d is not None else None,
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
                    patches, grid, geom = self._extract_tokens_compat(
                        industrial_ops.apply_aug_filter(aligned_bgr, aug_filter, aug_kernel)
                    )
            except Exception:
                affine_m = None
                did_align = False

        dist = self._score_from_patches(
            patches,
            grid,
            eff,
            bank,
            subspace,
            bank_token_orig_indices=bank_tok_orig,
            exclude_orig_idx=exclude_ok_idx,
        )
        dist = self._finalize_score_map(
            dist, grid, geom, bgr_proc, bool(eff.get("de_reflection", False))
        )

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
            source_model=getattr(self, "source_model", "dinov2"),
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
            "scalars": {"effective_threshold": round(float(eff_thr), 6)},
        }
        if nearest_ok_idx is not None:
            res["nearest_ok_index"] = nearest_ok_idx
            res["nearest_ok_score"] = nearest_ok_score
        return res

    def bootstrap_ok(
        self,
        candidate_paths: list[str],
        *,
        keep_ratio: float = 0.70,
        max_ok: int = 60,
        pca_ev: float | None = None,
    ) -> dict[str, Any]:
        """Pseudo-OK bootstrapper: purify a 0-box candidate pool via SubspaceAD Bottom-K% and fit_ok."""
        import numpy as np

        if not candidate_paths:
            raise RuntimeError("没有可用于自举伪 OK 池的候选图像")
        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        use_de_refl = bool(self.params.get("de_reflection", False))
        unique_paths, orig_indices, _ = industrial_ops.dedupe_ok_paths(candidate_paths)

        extracted: list[tuple[int, str, Any, int, dict[str, Any], Any | None]] = []
        all_patches: list[Any] = []
        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid, geom = self._extract_tokens_compat(bgr_f)
                p_np = patches.cpu().numpy()
                vm_2d = self._valid_mask_2d(grid, geom)
                valid_np = p_np[vm_2d.reshape(-1)] if vm_2d is not None else p_np
                extracted.append((orig_idx, p, p_np, grid, geom, bgr_f if use_de_refl else None))
                all_patches.append(valid_np)
            except Exception as exc:
                log.warning(
                    "%s bootstrap_ok skipping %s: %s",
                    getattr(self, "source_model", "dinov2"),
                    p,
                    exc,
                )
        if not extracted:
            raise RuntimeError("伪 OK 自举池中没有可读图像")

        stacked = np.concatenate(all_patches, axis=0)
        if stacked.shape[0] > 16000:
            sel = np.linspace(0, stacked.shape[0] - 1, 16000).astype(np.int64)
            stacked = stacked[sel]
        ev = float(pca_ev if pca_ev is not None else self.params.get("pca_ev", 0.99))
        sub = fit_subspacead_pca(stacked, pca_ev=ev)
        scored: list[tuple[float, int, str]] = []
        for orig_idx, p, p_np, grid, geom, bgr_f in extracted:
            s_map = score_subspacead_pca(p_np, sub).reshape(grid, grid)
            s_map = self._finalize_score_map(s_map, grid, geom, bgr_f, use_de_refl)
            peak = float(np.max(s_map))
            scored.append((peak, orig_idx, p))
        scored.sort(key=lambda item: item[0])

        ratio = max(0.10, min(1.0, float(keep_ratio)))
        cap = max(1, int(max_ok))
        n_keep = max(1, min(cap, int(math.floor(len(scored) * ratio))))
        if len(scored) >= 2 and n_keep < 2:
            n_keep = 2
        chosen = scored[:n_keep]
        selected_indices = [item[1] for item in chosen]
        selected_paths = [item[2] for item in chosen]
        fitted_count = self.fit_ok(selected_paths)
        return {
            "selected_indices": selected_indices,
            "selected_paths": selected_paths,
            "memory_bank_size": fitted_count,
            "candidate_count": len(extracted),
            "calibration": self.calibration,
        }

    def infer_musc_fallback(
        self,
        items: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Zero-OK MuSc mutual-scoring fallback reusing the already-loaded DINOv2 backbone."""
        import numpy as np

        eff = _merge_params(self.params, params)
        if not items:
            return []
        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = _param_int(eff, "aug_filter_kernel", 3)
        r_list = eff.get("r_list") or [1, 3, 5]

        valid_entries: list[
            tuple[int, dict[str, Any], int, int, Any, Any, Any, int, dict[str, Any]]
        ] = []
        errors: dict[int, str] = {}
        for idx, it in enumerate(items):
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid, geom = self._extract_tokens_compat(bgr_f)
                p_np = patches.cpu().numpy()
                vm_2d = self._valid_mask_2d(grid, geom)
                valid_np = p_np[vm_2d.reshape(-1)] if vm_2d is not None else p_np
                gv = valid_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                cls_f = gv / gn if gn > 1e-6 else gv
                valid_entries.append(
                    (idx, it, w, h, p_np.reshape(grid, grid, -1), cls_f, bgr_f, grid, geom)
                )
            except Exception as exc:
                errors[idx] = str(exc)

        score_maps: dict[int, Any] = {}
        adaptive_thr = max(1e-4, _param_float(eff, "score_threshold", 0.45))
        if valid_entries:
            grids = [e[4] for e in valid_entries]
            clss = np.stack([e[5] for e in valid_entries], axis=0)
            maps = musc_score_batch(grids, clss, r_list=r_list, device=self.device)
            peaks: list[float] = []
            valid_maps: list[Any] = []
            use_de_refl = bool(eff.get("de_reflection", False))
            for pos, entry in enumerate(valid_entries):
                m = self._finalize_score_map(maps[pos], entry[7], entry[8], entry[6], use_de_refl)
                score_maps[entry[0]] = m
                valid_maps.append(m)
                peaks.append(float(np.max(m)))
            adaptive_thr = _compute_musc_fallback_threshold(peaks, eff, score_maps=valid_maps)

        calibration_degraded = len(valid_entries) < 2
        results: list[dict[str, Any]] = []
        valid_by_idx = {e[0]: e for e in valid_entries}
        for idx, it in enumerate(items):
            if idx in errors:
                results.append({"id": it.get("id"), "ok": False, "error": errors[idx]})
                continue
            _, _, w, h, _, _, _, _, _ = valid_by_idx[idx]
            item_eff = _merge_params(eff, it.get("params"))
            boxes, masks_b64, heatmap_b64, max_score = (
                industrial_ops.extract_boxes_from_raw_heatmap(
                    score_maps[idx],
                    w,
                    h,
                    threshold=adaptive_thr,
                    peak_window=_param_int(item_eff, "peak_window", 3),
                    box_source=str(item_eff.get("box_source", "heat")),
                    heat_ratio=_param_float(item_eff, "heat_ratio", 0.55),
                    min_core_ratio=_param_float(item_eff, "min_core_ratio", 0.0),
                    min_area=_param_int(item_eff, "min_area", 120),
                    min_box_frac=_param_float(item_eff, "min_box_frac", 0.0002),
                    max_box_frac=_param_float(item_eff, "max_box_frac", 0.70),
                    nms_iou=_param_float(item_eff, "nms_iou", 0.40),
                    contain_thr=_param_float(item_eff, "contain_thr", 0.85),
                    max_boxes=_param_int(item_eff, "max_boxes", 10),
                    default_label=str(item_eff.get("default_label", "defect")),
                    source_model="musc",
                )
            )
            raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(score_maps[idx])
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "masks_b64": masks_b64,
                    "heatmap_b64": heatmap_b64,
                    "raw_heatmap_b64": raw_hm_b64,
                    "raw_heatmap_shape": raw_hm_shape,
                    "max_score": max_score,
                    "fallback": "musc",
                    "scalars": {
                        "effective_threshold": round(float(adaptive_thr), 6),
                        "calibration_degraded": calibration_degraded,
                        "musc_batch_size": len(valid_entries),
                    },
                }
            )
        return results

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

        extracted: list[
            tuple[dict[str, Any], int, int, Any, int, dict[str, Any]] | tuple[dict[str, Any], str]
        ] = []
        all_patches: list[Any] = []
        for it in items:
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                patches, grid, geom = self._extract_tokens_compat(bgr)
                p_np = patches.detach().cpu().numpy()
                vm_2d = self._valid_mask_2d(grid, geom)
                valid_np = p_np[vm_2d.reshape(-1)] if vm_2d is not None else p_np
                extracted.append((it, w, h, p_np, grid, geom))
                all_patches.append(valid_np)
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
            it, w, h, p_np, grid, geom = rec
            item_eff = _merge_params(eff, it.get("params"))
            assert subspace is not None
            dist = score_subspacead_pca(p_np, subspace).reshape(grid, grid)
            dist = self._finalize_score_map(dist, grid, geom, None, False)
            boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
                dist,
                w,
                h,
                score_threshold=_param_float(item_eff, "score_threshold", 0.45),
                min_area=_param_int(item_eff, "min_area", 120),
                max_boxes=_param_int(item_eff, "max_boxes", 3),
                default_label=str(item_eff.get("default_label", "defect")),
                source_model=getattr(self, "source_model", "dinov2"),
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
        req_size = int(params.get("image_size") or params.get("img_size") or 518)
        self.img_size = max(224, (req_size // 14) * 14)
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
        maps = musc_score_batch(all_grids, all_cls, r_list=r_list, device=self.device)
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
            maps = musc_score_batch(grids, clss, r_list=r_list, device=self.device)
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
        self.memory_bank_token_orig_indices: Any = None
        self.anomalydino_bank: Any = None
        self.anomalydino_token_orig_indices: Any = None
        self.dinomaly_subspace: dict[str, Any] | None = None
        self.cfa_center: Any = None
        self.cfa_radius: float = 0.2
        self.ok_sample_count: int = 0
        self.ok_global_feats: Any = None
        self.ok_orig_indices: list[int] = []
        self.ok_kept_paths: list[str] = []
        self.calibration: dict[str, Any] | None = None
        self._fitted_algorithm: str | None = None
        self._fitted_ok_paths: list[str] = []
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
        self,
        patches: Any,
        ok_globals: Any,
        ok_orig_indices: Sequence[int],
        *,
        exclude_orig_idx: int | None = None,
    ) -> tuple[int | None, float | None, int | None]:
        import numpy as np

        if ok_globals is None or len(ok_orig_indices) == 0:
            return None, None, None
        g = patches.detach().cpu().numpy().mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(g))
        if n > 1e-6:
            g = g / n
        sims = np.asarray(ok_globals @ g, dtype=np.float32).copy()
        if exclude_orig_idx is not None:
            for pos, oi in enumerate(ok_orig_indices):
                if int(oi) == int(exclude_orig_idx):
                    sims[pos] = -2.0
            if float(np.max(sims)) <= -1.5:
                return None, None, None
        best_pos = int(np.argmax(sims))
        best_score = round(float(sims[best_pos]), 4)
        return int(ok_orig_indices[best_pos]), best_score, best_pos

    def _fit_all_structures(
        self,
        ok_paths: list[str],
        *,
        algorithm: str | None = None,
    ) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch

        target_alg = self._normalize_algorithm(algorithm or self.algorithm)
        need_multi = target_alg in ("dinomaly", "anomalyvfm")
        need_anomalydino = target_alg == "anomalydino"
        need_pc_bank = target_alg in ("patchcore", "cfa", "winclip")
        need_cfa = target_alg == "cfa"

        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        use_de_refl = bool(self.params.get("de_reflection", False))
        unique_paths, orig_indices, dedup_removed = industrial_ops.dedupe_ok_paths(ok_paths)

        single_banks: list[Any] = []
        multi_banks: list[Any] = []
        dino_fg_per_ok: list[Any] = []
        per_ok_refl_masks: list[Any] = []
        global_vecs: list[Any] = []
        kept_orig_indices: list[int] = []
        kept_paths: list[str] = []
        grid_last = self.img_size // 14

        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                if need_multi:
                    p_single, p_multi, grid_last = self._extract_single_and_multi(bgr_f)
                    p_single_np = p_single.cpu().numpy()
                    multi_banks.append(p_multi.cpu().numpy())
                else:
                    p_single, grid_last = self._extract_tokens(bgr_f, multi_layer=False)
                    p_single_np = p_single.cpu().numpy()
                single_banks.append(p_single_np)
                if use_de_refl:
                    per_ok_refl_masks.append(_build_de_reflection_mask(bgr_f, grid_last))

                gv = p_single_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                global_vecs.append(gv / gn if gn > 1e-6 else gv)
                kept_orig_indices.append(orig_idx)
                kept_paths.append(p)

                # AnomalyDINO only: foreground-masked + horizontal-flip multi-view augmentation.
                if need_anomalydino:
                    fg = _pca_foreground_mask(p_single_np, grid_last)
                    flipped = cv2.flip(bgr_f, 1)
                    p_flip, _ = self._extract_tokens(flipped, multi_layer=False)
                    p_flip_np = p_flip.cpu().numpy()
                    fg_flip = _pca_foreground_mask(p_flip_np, grid_last)
                    dino_fg_per_ok.append(
                        np.concatenate([p_single_np[fg], p_flip_np[fg_flip]], axis=0)
                    )
            except Exception as exc:
                log.warning("Anomalib skipping unreadable OK sample %s: %s", p, exc)

        if not single_banks:
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 Anomalib 模板")

        max_bank = int(self.params.get("coreset_size", 15000))
        pc_bank: Any = None
        pc_tok_orig: Any = None
        ad_bank: Any = None
        ad_tok_orig: Any = None
        dinomaly_sub: dict[str, Any] | None = None
        cfa_center: Any = None
        center_norm: Any = None
        radius = 0.2

        if need_pc_bank or need_cfa:
            full_single = np.concatenate(single_banks, axis=0)
            full_single_ids = np.concatenate(
                [
                    np.full((sb.shape[0],), int(oi), dtype=np.int64)
                    for sb, oi in zip(single_banks, kept_orig_indices, strict=True)
                ],
                axis=0,
            )
            if need_pc_bank:
                core_idx = _greedy_coreset_indices(full_single, min(max_bank, full_single.shape[0]))
                pc_bank = torch.from_numpy(full_single[core_idx]).to(self.device)
                pc_tok_orig = torch.from_numpy(full_single_ids[core_idx]).to(self.device)
            if need_cfa:
                center_np = full_single.mean(axis=0, keepdims=True)
                center_norm = center_np / np.maximum(
                    np.linalg.norm(center_np, axis=-1, keepdims=True), 1e-6
                )
                dists_to_c = np.linalg.norm(full_single - center_norm, axis=-1)
                radius = float(np.percentile(dists_to_c, 90))
                cfa_center = torch.from_numpy(center_norm.astype(np.float32)).to(self.device)

        if need_anomalydino and dino_fg_per_ok:
            full_fg = np.concatenate(dino_fg_per_ok, axis=0)
            full_fg_ids = np.concatenate(
                [
                    np.full((fg_arr.shape[0],), int(oi), dtype=np.int64)
                    for fg_arr, oi in zip(dino_fg_per_ok, kept_orig_indices, strict=True)
                ],
                axis=0,
            )
            if full_fg.shape[0] > max_bank:
                fg_idx = np.linspace(0, full_fg.shape[0] - 1, max_bank).astype(np.int64)
                full_fg = full_fg[fg_idx]
                full_fg_ids = full_fg_ids[fg_idx]
            ad_bank = torch.from_numpy(full_fg).to(self.device)
            ad_tok_orig = torch.from_numpy(full_fg_ids).to(self.device)

        if need_multi and multi_banks:
            full_multi = np.concatenate(multi_banks, axis=0)
            if full_multi.shape[0] > max_bank:
                m_idx = np.linspace(0, full_multi.shape[0] - 1, max_bank).astype(np.int64)
                full_multi = full_multi[m_idx]
            dinomaly_sub = fit_subspacead_pca(
                full_multi, pca_ev=float(self.params.get("pca_ev", 0.985))
            )

        ok_globals = np.stack(global_vecs, axis=0).astype(np.float32)

        # Leave-one-out OK auto-calibration aligned with inference bank size & device.
        cal_mode = _resolve_calibration_mode(self.params)
        thr_mult = _param_float(self.params, "threshold_multiplier", 1.0)
        fallback_thr = _param_float(self.params, "score_threshold", 0.50)

        ok_peaks: list[float] = []
        n_ok = len(single_banks)
        loo_unavailable = target_alg not in ("dinomaly", "anomalyvfm") and n_ok <= 1
        if not loo_unavailable:
            with torch.no_grad():
                for idx_i in range(n_ok):
                    if target_alg in ("dinomaly", "anomalyvfm"):
                        assert dinomaly_sub is not None
                        s_map = score_subspacead_pca(multi_banks[idx_i], dinomaly_sub).reshape(
                            grid_last, grid_last
                        )
                    elif target_alg == "anomalydino":
                        others_fg = [dino_fg_per_ok[j] for j in range(n_ok) if j != idx_i]
                        other_mat = np.concatenate(others_fg, axis=0)
                        if other_mat.shape[0] > max_bank:
                            sel = np.linspace(0, other_mat.shape[0] - 1, max_bank).astype(np.int64)
                            other_mat = other_mat[sel]
                        q_t = torch.from_numpy(single_banks[idx_i]).to(self.device)
                        b_t = torch.from_numpy(other_mat).to(self.device)
                        sim = torch.matmul(q_t, b_t.T)
                        k = min(3, int(b_t.shape[0]))
                        topk = torch.topk(sim, k=k, dim=-1).values
                        d = (1.0 - topk.mean(dim=-1)).clamp(0.0, 2.0).cpu().numpy()
                        fg_i = _pca_foreground_mask(single_banks[idx_i], grid_last)
                        s_map = np.where(fg_i, d, d * 0.35).reshape(grid_last, grid_last)
                    else:
                        others = [single_banks[j] for j in range(n_ok) if j != idx_i]
                        other_mat = np.concatenate(others, axis=0)
                        if other_mat.shape[0] > max_bank:
                            # Stratified subsample matching max_bank avoids O(n_ok * 256) greedy CPU passes in LOO.
                            sel = np.linspace(0, other_mat.shape[0] - 1, max_bank).astype(np.int64)
                            other_mat = other_mat[sel]
                        q_t = torch.from_numpy(single_banks[idx_i]).to(self.device)
                        b_t = torch.from_numpy(other_mat).to(self.device)
                        sim = torch.matmul(q_t, b_t.T)
                        if target_alg == "cfa":
                            c_dist = torch.norm(q_t - cfa_center, dim=-1)
                            eff_r = max(radius, 0.1)
                            excess = torch.clamp((c_dist - eff_r) / max(eff_r, 0.15), 0.0, 2.0)
                            nn_dist = (1.0 - sim.max(dim=-1).values).clamp(0.0, 2.0)
                            s_map = (
                                (0.5 * excess + 0.5 * nn_dist)
                                .reshape(grid_last, grid_last)
                                .cpu()
                                .numpy()
                            )
                        elif target_alg == "winclip":
                            k = min(3, int(b_t.shape[0]))
                            topk_sim = torch.topk(sim, k=k, dim=-1).values
                            ref_map = (
                                (1.0 - topk_sim.mean(dim=-1))
                                .clamp(0.0, 2.0)
                                .reshape(grid_last, grid_last)
                                .cpu()
                                .numpy()
                            )
                            local_map = musc_score_batch(
                                [single_banks[idx_i].reshape(grid_last, grid_last, -1)],
                                r_list=(1, 3, 5),
                                device=self.device,
                            )[0]
                            s_map = (0.55 * ref_map + 0.45 * local_map).astype(np.float32)
                        else:
                            # PatchCore soft-reweighted k=5 neighborhood dispersion (matches _score_by_algorithm).
                            k = min(5, int(b_t.shape[0]))
                            topk_sim = torch.topk(sim, k=k, dim=-1).values
                            dists = (1.0 - topk_sim).clamp(0.0, 2.0)
                            nearest = dists[:, 0]
                            weights = torch.softmax(dists * 4.0, dim=-1)[:, 0]
                            s_map = (
                                (nearest * (1.0 - 0.35 * weights) + 0.35 * dists.mean(dim=-1))
                                .clamp(0.0, 2.0)
                                .reshape(grid_last, grid_last)
                                .cpu()
                                .numpy()
                            )
                    if use_de_refl and idx_i < len(per_ok_refl_masks):
                        s_map = s_map * per_ok_refl_masks[idx_i]
                    ok_peaks.append(float(np.max(s_map)))

        eff_cal_mode = "manual" if (cal_mode == "manual" or loo_unavailable) else cal_mode
        user_thr_f = fallback_thr if eff_cal_mode == "manual" else None
        calib = industrial_ops.calibrate_ok_threshold(
            ok_peaks,
            mode=eff_cal_mode,
            multiplier=thr_mult,
            user_threshold=user_thr_f,
            ok_dedup_removed=dedup_removed,
            model=f"anomalib:{target_alg}",
            algorithm=target_alg,
            backbone="dinov2_vitb14",
            image_size=self.img_size,
            aug_filter=aug_filter,
            aug_filter_kernel=aug_kernel if aug_filter not in ("", "none", "off") else 0,
            align_impl=str(self.params.get("align_impl", "none")),
        )
        if loo_unavailable:
            calib["ok_count"] = n_ok

        return {
            "algorithm": target_alg,
            "memory_bank": pc_bank,
            "memory_bank_token_orig_indices": pc_tok_orig,
            "anomalydino_bank": ad_bank,
            "anomalydino_token_orig_indices": ad_tok_orig,
            "dinomaly_subspace": dinomaly_sub,
            "cfa_center": cfa_center,
            "cfa_radius": max(radius, 0.1),
            "ok_used": n_ok,
            "ok_globals": ok_globals,
            "ok_orig_indices": kept_orig_indices,
            "ok_kept_paths": kept_paths,
            "calibration": calib,
        }

    def fit_ok(self, ok_paths: list[str], *, algorithm: str | None = None) -> int:
        fitted = self._fit_all_structures(ok_paths, algorithm=algorithm)
        self.memory_bank = fitted["memory_bank"]
        self.memory_bank_token_orig_indices = fitted["memory_bank_token_orig_indices"]
        self.anomalydino_bank = fitted["anomalydino_bank"]
        self.anomalydino_token_orig_indices = fitted["anomalydino_token_orig_indices"]
        self.dinomaly_subspace = fitted["dinomaly_subspace"]
        self.cfa_center = fitted["cfa_center"]
        self.cfa_radius = fitted["cfa_radius"]
        self.ok_sample_count = int(fitted["ok_used"])
        self.ok_global_feats = fitted["ok_globals"]
        self.ok_orig_indices = list(fitted["ok_orig_indices"])
        self.ok_kept_paths = list(fitted["ok_kept_paths"])
        self.calibration = fitted["calibration"]
        self._fitted_algorithm = str(fitted["algorithm"])
        self._fitted_ok_paths = list(ok_paths)
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.memory_bank_token_orig_indices = None
        self.anomalydino_bank = None
        self.anomalydino_token_orig_indices = None
        self.dinomaly_subspace = None
        self.cfa_center = None
        self.cfa_radius = 0.2
        self.ok_sample_count = 0
        self.ok_global_feats = None
        self.ok_orig_indices = []
        self.ok_kept_paths = []
        self.calibration = None
        self._fitted_algorithm = None
        self._fitted_ok_paths = []

    def bootstrap_ok(
        self,
        candidate_paths: list[str],
        *,
        keep_ratio: float = 0.70,
        max_ok: int = 60,
        pca_ev: float | None = None,
    ) -> dict[str, Any]:
        """Pseudo-OK bootstrapper for Anomalib: SubspaceAD Bottom-K% purification + fit_ok."""
        import numpy as np

        if not candidate_paths:
            raise RuntimeError("没有可用于自举伪 OK 池的候选图像")
        aug_filter = str(self.params.get("aug_filter", "none"))
        aug_kernel = int(self.params.get("aug_filter_kernel", 3) or 3)
        use_de_refl = bool(self.params.get("de_reflection", False))
        unique_paths, orig_indices, _ = industrial_ops.dedupe_ok_paths(candidate_paths)

        extracted: list[tuple[int, str, Any, int, Any | None]] = []
        all_patches: list[Any] = []
        for p, orig_idx in zip(unique_paths, orig_indices, strict=True):
            try:
                bgr = _read_bgr(p)
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid = self._extract_tokens(bgr_f, multi_layer=False)
                p_np = patches.cpu().numpy()
                refl_mask = _build_de_reflection_mask(bgr_f, grid) if use_de_refl else None
                extracted.append((orig_idx, p, p_np, grid, refl_mask))
                all_patches.append(p_np)
            except Exception as exc:
                log.warning("Anomalib bootstrap_ok skipping %s: %s", p, exc)
        if not extracted:
            raise RuntimeError("伪 OK 自举池中没有可读图像")

        stacked = np.concatenate(all_patches, axis=0)
        if stacked.shape[0] > 16000:
            sel = np.linspace(0, stacked.shape[0] - 1, 16000).astype(np.int64)
            stacked = stacked[sel]
        ev = float(pca_ev if pca_ev is not None else self.params.get("pca_ev", 0.985))
        sub = fit_subspacead_pca(stacked, pca_ev=ev)
        scored: list[tuple[float, int, str]] = []
        for orig_idx, p, p_np, grid, refl_mask in extracted:
            s_map = score_subspacead_pca(p_np, sub).reshape(grid, grid)
            if refl_mask is not None:
                s_map = s_map * refl_mask
            scored.append((float(np.max(s_map)), orig_idx, p))
        scored.sort(key=lambda item: item[0])
        ratio = max(0.10, min(1.0, float(keep_ratio)))
        cap = max(1, int(max_ok))
        n_keep = max(1, min(cap, int(math.floor(len(scored) * ratio))))
        if len(scored) >= 2 and n_keep < 2:
            n_keep = 2
        chosen = scored[:n_keep]
        selected_indices = [item[1] for item in chosen]
        selected_paths = [item[2] for item in chosen]
        fitted_count = self.fit_ok(selected_paths)
        return {
            "selected_indices": selected_indices,
            "selected_paths": selected_paths,
            "memory_bank_size": fitted_count,
            "candidate_count": len(extracted),
            "calibration": self.calibration,
        }

    def infer_musc_fallback(
        self,
        items: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Zero-OK MuSc mutual-scoring fallback reusing Anomalib's DINOv2 ViT-B/14 backbone."""
        import numpy as np

        eff = _merge_params(self.params, params)
        if not items:
            return []
        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = _param_int(eff, "aug_filter_kernel", 3)
        r_list = eff.get("r_list") or [1, 3, 5]

        valid_entries: list[tuple[int, dict[str, Any], int, int, Any, Any, Any]] = []
        errors: dict[int, str] = {}
        for idx, it in enumerate(items):
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                bgr_f = industrial_ops.apply_aug_filter(bgr, aug_filter, aug_kernel)
                patches, grid = self._extract_tokens(bgr_f, multi_layer=True)
                p_np = patches.cpu().numpy()
                gv = p_np.mean(axis=0).astype(np.float32)
                gn = float(np.linalg.norm(gv))
                cls_f = gv / gn if gn > 1e-6 else gv
                valid_entries.append((idx, it, w, h, p_np.reshape(grid, grid, -1), cls_f, bgr_f))
            except Exception as exc:
                errors[idx] = str(exc)

        score_maps: dict[int, Any] = {}
        adaptive_thr = max(1e-4, _param_float(eff, "score_threshold", 0.45))
        if valid_entries:
            grids = [e[4] for e in valid_entries]
            clss = np.stack([e[5] for e in valid_entries], axis=0)
            maps = musc_score_batch(grids, clss, r_list=r_list, device=self.device)
            peaks: list[float] = []
            valid_maps: list[Any] = []
            for pos, entry in enumerate(valid_entries):
                m = maps[pos]
                if bool(eff.get("de_reflection", False)):
                    m = m * _build_de_reflection_mask(entry[6], m.shape[0])
                score_maps[entry[0]] = m
                valid_maps.append(m)
                peaks.append(float(np.max(m)))
            adaptive_thr = _compute_musc_fallback_threshold(peaks, eff, score_maps=valid_maps)

        calibration_degraded = len(valid_entries) < 2
        results: list[dict[str, Any]] = []
        valid_by_idx = {e[0]: e for e in valid_entries}
        for idx, it in enumerate(items):
            if idx in errors:
                results.append({"id": it.get("id"), "ok": False, "error": errors[idx]})
                continue
            _, _, w, h, _, _, _ = valid_by_idx[idx]
            item_eff = _merge_params(eff, it.get("params"))
            boxes, masks_b64, heatmap_b64, max_score = (
                industrial_ops.extract_boxes_from_raw_heatmap(
                    score_maps[idx],
                    w,
                    h,
                    threshold=adaptive_thr,
                    peak_window=_param_int(item_eff, "peak_window", 3),
                    box_source=str(item_eff.get("box_source", "mask")),
                    heat_ratio=_param_float(item_eff, "heat_ratio", 0.55),
                    min_core_ratio=_param_float(item_eff, "min_core_ratio", 0.0),
                    min_area=_param_int(item_eff, "min_area", 120),
                    min_box_frac=_param_float(item_eff, "min_box_frac", 0.0002),
                    max_box_frac=_param_float(item_eff, "max_box_frac", 0.70),
                    nms_iou=_param_float(item_eff, "nms_iou", 0.40),
                    contain_thr=_param_float(item_eff, "contain_thr", 0.85),
                    max_boxes=_param_int(item_eff, "max_boxes", 10),
                    default_label=str(item_eff.get("default_label", "defect")),
                    source_model="musc",
                )
            )
            raw_hm_b64, raw_hm_shape = industrial_ops.encode_raw_heatmap_b64(score_maps[idx])
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "masks_b64": masks_b64,
                    "heatmap_b64": heatmap_b64,
                    "raw_heatmap_b64": raw_hm_b64,
                    "raw_heatmap_shape": raw_hm_shape,
                    "max_score": max_score,
                    "fallback": "musc",
                    "scalars": {
                        "effective_threshold": round(float(adaptive_thr), 6),
                        "calibration_degraded": calibration_degraded,
                        "musc_batch_size": len(valid_entries),
                    },
                }
            )
        return results

    def _score_by_algorithm(
        self,
        algorithm: str,
        bgr: Any,
        state: dict[str, Any],
        *,
        exclude_orig_idx: int | None = None,
    ) -> Any:
        import numpy as np
        import torch

        def _mask_self_sim(sim: Any, tok_ids: Any, k_want: int) -> tuple[Any, int]:
            n_cols = int(sim.shape[-1])
            if exclude_orig_idx is not None and tok_ids is not None:
                self_mask = tok_ids == int(exclude_orig_idx)
                valid_cnt = int((~self_mask).sum().item())
                if valid_cnt > 0 and valid_cnt < n_cols:
                    return sim.masked_fill(self_mask.unsqueeze(0), -2.0), min(k_want, valid_cnt)
            return sim, min(k_want, n_cols)

        alg = self._normalize_algorithm(algorithm)

        if alg == "winclip":
            # WinCLIP: multi-scale windowed local contrast (works zero-shot or fused with OK bank).
            patches, grid = self._extract_tokens(bgr, multi_layer=True)
            grid_np = patches.cpu().numpy().reshape(grid, grid, -1)
            local_map = musc_score_batch([grid_np], r_list=(1, 3, 5), device=self.device)[0]
            bank = state.get("memory_bank")
            if bank is not None:
                with torch.no_grad():
                    sim = torch.matmul(patches, bank.T)
                    sim, k = _mask_self_sim(sim, state.get("memory_bank_token_orig_indices"), 3)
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

        if alg in ("dinomaly", "anomalyvfm"):
            if state.get("dinomaly_subspace") is None:
                raise RuntimeError(
                    f"Anomalib ({alg}) 模板尚未初始化，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
                )
            patches, grid = self._extract_tokens(bgr, multi_layer=True)
            sub = state["dinomaly_subspace"]
            scores = score_subspacead_pca(patches.cpu().numpy(), sub)
            return scores.reshape(grid, grid)

        if alg == "anomalydino":
            if state.get("anomalydino_bank") is None:
                raise RuntimeError(
                    f"Anomalib ({alg}) 模板尚未初始化，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
                )
            patches, grid = self._extract_tokens(bgr, multi_layer=False)
            p_np = patches.cpu().numpy()
            fg_mask = _pca_foreground_mask(p_np, grid)
            bank = state["anomalydino_bank"]
            with torch.no_grad():
                sim = torch.matmul(patches, bank.T)
                sim, k = _mask_self_sim(sim, state.get("anomalydino_token_orig_indices"), 3)
                topk_sim, _ = torch.topk(sim, k=k, dim=-1)
                dist = (1.0 - topk_sim.mean(dim=-1)).clamp(0.0, 2.0).cpu().numpy()
            # Dampen background noise outside foreground object mask.
            dist = np.where(fg_mask, dist, dist * 0.35)
            return dist.reshape(grid, grid).astype(np.float32)

        if state.get("memory_bank") is None:
            raise RuntimeError(
                f"Anomalib ({alg}) 模板尚未初始化，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
            )

        if alg == "cfa":
            patches, grid = self._extract_tokens(bgr, multi_layer=False)
            center = state["cfa_center"]
            radius = float(state["cfa_radius"])
            bank = state["memory_bank"]
            with torch.no_grad():
                c_dist = torch.norm(patches - center, dim=-1)
                excess = torch.clamp((c_dist - radius) / max(radius, 0.15), 0.0, 2.0)
                sim = torch.matmul(patches, bank.T)
                sim, _ = _mask_self_sim(sim, state.get("memory_bank_token_orig_indices"), 1)
                nn_dist = (1.0 - sim.max(dim=-1).values).clamp(0.0, 2.0)
                combined = (0.5 * excess + 0.5 * nn_dist).reshape(grid, grid).cpu().numpy()
            return combined.astype(np.float32)

        # Default: PatchCore greedy coreset kNN with soft neighborhood reweighting.
        patches, grid = self._extract_tokens(bgr, multi_layer=False)
        bank = state["memory_bank"]
        with torch.no_grad():
            sim = torch.matmul(patches, bank.T)
            sim, k = _mask_self_sim(sim, state.get("memory_bank_token_orig_indices"), 5)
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
            "memory_bank_token_orig_indices": getattr(self, "memory_bank_token_orig_indices", None),
            "anomalydino_bank": self.anomalydino_bank,
            "anomalydino_token_orig_indices": getattr(self, "anomalydino_token_orig_indices", None),
            "dinomaly_subspace": self.dinomaly_subspace,
            "cfa_center": self.cfa_center,
            "cfa_radius": self.cfa_radius,
            "ok_globals": self.ok_global_feats,
            "ok_orig_indices": self.ok_orig_indices,
            "ok_kept_paths": self.ok_kept_paths,
            "calibration": self.calibration,
        }
        if ok_paths:
            state = self._fit_all_structures(ok_paths, algorithm=alg)
        elif self._fitted_ok_paths and self._fitted_algorithm != alg:
            # Lazily fit on demand if caller switches algorithm after initial fit_ok().
            self.fit_ok(self._fitted_ok_paths, algorithm=alg)
            state = {
                "memory_bank": self.memory_bank,
                "memory_bank_token_orig_indices": getattr(
                    self, "memory_bank_token_orig_indices", None
                ),
                "anomalydino_bank": self.anomalydino_bank,
                "anomalydino_token_orig_indices": getattr(
                    self, "anomalydino_token_orig_indices", None
                ),
                "dinomaly_subspace": self.dinomaly_subspace,
                "cfa_center": self.cfa_center,
                "cfa_radius": self.cfa_radius,
                "ok_globals": self.ok_global_feats,
                "ok_orig_indices": self.ok_orig_indices,
                "ok_kept_paths": self.ok_kept_paths,
                "calibration": self.calibration,
            }

        aug_filter = str(eff.get("aug_filter", "none"))
        aug_kernel = int(eff.get("aug_filter_kernel", 3) or 3)
        bgr_proc = industrial_ops.apply_aug_filter(bgr_orig, aug_filter, aug_kernel)

        # Match nearest OK reference once per NG image via DINOv2 global embeddings.
        exclude_ok_idx = eff.get("_exclude_ok_index")
        if not isinstance(exclude_ok_idx, int):
            exclude_ok_idx = None
        nearest_ok_idx = None
        nearest_ok_score = None
        nearest_pos = None
        if state.get("ok_globals") is not None and len(state.get("ok_orig_indices") or []) > 0:
            p_init, _ = self._extract_tokens(bgr_proc, multi_layer=False)
            nearest_ok_idx, nearest_ok_score, nearest_pos = self._match_nearest_ok(
                p_init,
                state["ok_globals"],
                state["ok_orig_indices"],
                exclude_orig_idx=exclude_ok_idx,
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

        dist = self._score_by_algorithm(alg, score_bgr, state, exclude_orig_idx=exclude_ok_idx)
        if bool(eff.get("de_reflection", False)):
            dist = dist * _build_de_reflection_mask(score_bgr, dist.shape[0])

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
            "scalars": {"effective_threshold": round(float(eff_thr), 6)},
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
# ---------------------------------------------------------------------------
# 11. DomainGroup 自动工况分组（纯 Python/NumPy 聚类 + DINOv2-S/14 全局视觉向量）


def extract_folder_key(file_name: str, mode: str = "full") -> str:
    """从数据集图像相对路径中提取规范化目录键。

    - mode="full"（默认）：保留完整父目录（如 NG/camera_14_train/a.jpg -> NG/camera_14_train）
    - mode="leaf"：仅取末级父目录名（如 2026-10-29-11/NG/camera_14_train/a.jpg -> camera_14_train），
      适用于按日期/小时分目录但相机机位名位于末级目录的工业采样集，避免同一相机被时段目录切碎。
    """
    norm = str(file_name or "").replace("\\", "/").strip("/")
    if not norm or "/" not in norm:
        return "root"
    parent = norm.rsplit("/", 1)[0].strip("/")
    if not parent:
        return "root"
    norm_mode = str(mode or "full").strip().lower()
    if norm_mode in ("leaf", "last", "last_dir"):
        leaf = parent.rsplit("/", 1)[-1].strip()
        return leaf or "root"
    return parent


def _l2_normalize_vec(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm <= 1e-8:
        return [float(v) for v in vec]
    inv = 1.0 / norm
    return [float(v) * inv for v in vec]


def kmeans_cluster(
    vectors: Sequence[Sequence[float]],
    k: int,
    *,
    max_iter: int = 30,
) -> list[int]:
    """Deterministic furthest-first K-means over L2-normalized vectors (works with or without NumPy)."""
    n = len(vectors)
    if n == 0:
        return []
    k = max(1, min(int(k), n))
    if k == 1:
        return [0] * n

    normed = [_l2_normalize_vec(v) for v in vectors]
    dim = len(normed[0]) if normed else 0
    if dim == 0:
        return [0] * n

    try:
        import numpy as np

        mat = np.asarray(normed, dtype=np.float32)
        centroids = np.empty((k, dim), dtype=np.float32)
        centroids[0] = mat[0]
        min_dist = np.full(n, np.inf, dtype=np.float32)
        for ci in range(1, k):
            d = 1.0 - (mat @ centroids[ci - 1])
            min_dist = np.minimum(min_dist, d)
            centroids[ci] = mat[int(np.argmax(min_dist))]

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(max_iter):
            sims = mat @ centroids.T
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(k):
                members = mat[labels == ci]
                if members.shape[0] > 0:
                    c = members.mean(axis=0)
                    cn = float(np.linalg.norm(c))
                    centroids[ci] = c / cn if cn > 1e-8 else c
        raw_labels = [int(x) for x in labels.tolist()]
    except ImportError:
        # Pure-Python deterministic fallback (used in lightweight test environments without numpy).
        def dot(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b, strict=False))

        centroids_py: list[list[float]] = [list(normed[0])]
        min_d = [float("inf")] * n
        for _ in range(1, k):
            last_c = centroids_py[-1]
            best_i = 0
            best_val = -1.0
            for idx, v in enumerate(normed):
                d = 1.0 - dot(v, last_c)
                if d < min_d[idx]:
                    min_d[idx] = d
                if min_d[idx] > best_val:
                    best_val = min_d[idx]
                    best_i = idx
            centroids_py.append(list(normed[best_i]))

        raw_labels = [0] * n
        for _ in range(max_iter):
            changed = False
            for idx, v in enumerate(normed):
                best_c = 0
                best_s = -2.0
                for ci, c in enumerate(centroids_py):
                    s = dot(v, c)
                    if s > best_s:
                        best_s = s
                        best_c = ci
                if raw_labels[idx] != best_c:
                    raw_labels[idx] = best_c
                    changed = True
            if not changed:
                break
            for ci in range(k):
                sums = [0.0] * dim
                cnt = 0
                for idx, lbl in enumerate(raw_labels):
                    if lbl == ci:
                        cnt += 1
                        v = normed[idx]
                        for d_i in range(dim):
                            sums[d_i] += v[d_i]
                if cnt > 0:
                    centroids_py[ci] = _l2_normalize_vec([s / cnt for s in sums])

    # Canonicalize cluster IDs in deterministic first-appearance order.
    remap: dict[int, int] = {}
    out: list[int] = []
    for lbl in raw_labels:
        if lbl not in remap:
            remap[lbl] = len(remap)
        out.append(remap[lbl])
    return out


def _normalize_domain_group_mode(mode: Any) -> str:
    norm = str(mode or "folder_and_visual").strip().lower()
    if norm in ("hybrid", "folder_and_visual"):
        return "folder_and_visual"
    if norm in ("visual_kmeans", "auto_visual"):
        return "auto_visual"
    if norm == "folder":
        return "folder"
    return "folder_and_visual"


def _item_rel_path(it: Mapping[str, Any]) -> str:
    return str(it.get("rel_path") or it.get("file_name") or it.get("path") or "")


def assign_domain_groups(
    items: Sequence[Mapping[str, Any]],
    *,
    mode: str = "folder_and_visual",
    folder_key_mode: str = "full",
    clusters_per_folder: int = 3,
    max_clusters: int = 24,
    min_cluster_size: int = 12,
    size_weight: float = 0.35,
    split_dispersion_threshold: float = 0.035,
) -> dict[Any, str]:
    """根据目录结构、图像尺寸和视觉嵌入为全量数据集分配稳定的 domain_group 标签。"""
    norm_mode = _normalize_domain_group_mode(mode)

    if not items:
        return {}

    if norm_mode == "folder":
        return {
            it["id"]: extract_folder_key(_item_rel_path(it), mode=folder_key_mode) for it in items
        }

    def build_features(sub_items: Sequence[Mapping[str, Any]]) -> list[list[float]]:
        ws = [math.log(max(1.0, float(it.get("width") or 1))) for it in sub_items]
        hs = [math.log(max(1.0, float(it.get("height") or 1))) for it in sub_items]
        ars = [
            math.log(max(1.0, float(it.get("width") or 1)) / max(1.0, float(it.get("height") or 1)))
            for it in sub_items
        ]

        def zscores(vals: list[float]) -> list[float]:
            m = sum(vals) / max(1, len(vals))
            var = sum((x - m) ** 2 for x in vals) / max(1, len(vals))
            std = math.sqrt(var)
            if std < 1e-4:
                return [0.0] * len(vals)
            return [max(-3.0, min(3.0, (x - m) / std)) for x in vals]

        zw, zh, zar = zscores(ws), zscores(hs), zscores(ars)
        sw = max(0.0, float(size_weight))
        feats: list[list[float]] = []
        for idx, it in enumerate(sub_items):
            emb = it.get("embedding")
            vis = (
                _l2_normalize_vec([float(x) for x in emb])
                if isinstance(emb, (list, tuple)) and emb
                else []
            )
            size_part = [zw[idx] * sw, zh[idx] * sw, zar[idx] * sw]
            if vis:
                feats.append(_l2_normalize_vec([*vis, *size_part]))
            else:
                feats.append(_l2_normalize_vec(size_part or [1.0]))
        return feats

    def avg_cosine_dispersion(feats: list[list[float]]) -> float:
        if len(feats) <= 1:
            return 0.0
        dim = len(feats[0])
        mean = [sum(v[d] for v in feats) / len(feats) for d in range(dim)]
        mean_n = _l2_normalize_vec(mean)
        return sum(1.0 - sum(v[d] * mean_n[d] for d in range(dim)) for v in feats) / len(feats)

    min_sz = max(2, int(min_cluster_size))
    cap_total = max(1, int(max_clusters))
    cpf = max(1, int(clusters_per_folder))

    if norm_mode == "auto_visual":
        feats = build_features(items)
        k = min(cap_total, max(1, len(items) // min_sz))
        if k > 1 and avg_cosine_dispersion(feats) < float(split_dispersion_threshold):
            k = 1
        labels = kmeans_cluster(feats, k)
        return {it["id"]: f"visual_c{lbl:02d}" for it, lbl in zip(items, labels, strict=True)}

    # folder_and_visual: partition by folder first, then cluster distinct specs within each folder.
    by_folder: dict[str, list[Mapping[str, Any]]] = {}
    for it in items:
        fk = extract_folder_key(_item_rel_path(it), mode=folder_key_mode)
        by_folder.setdefault(fk, []).append(it)

    n_folders = max(1, len(by_folder))
    per_folder_cap = max(1, min(cpf, max(1, cap_total // n_folders)))
    assignments: dict[Any, str] = {}
    for fk, sub_items in sorted(by_folder.items()):
        if per_folder_cap <= 1 or len(sub_items) < min_sz * 2:
            for it in sub_items:
                assignments[it["id"]] = fk
            continue
        feats = build_features(sub_items)
        if avg_cosine_dispersion(feats) < float(split_dispersion_threshold):
            for it in sub_items:
                assignments[it["id"]] = fk
            continue
        k = min(per_folder_cap, max(1, len(sub_items) // min_sz))
        labels = kmeans_cluster(feats, k)
        for it, lbl in zip(sub_items, labels, strict=True):
            assignments[it["id"]] = f"{fk}__c{lbl}"
    return assignments


class DomainGroupRunner:
    """自动工况分组 Runner：使用 DINOv2-S/14 全局特征（或轻量色彩直方图回退）+ 图像尺寸聚类子域。"""

    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.params = params
        self.mode = _normalize_domain_group_mode(params.get("mode", "folder_and_visual"))
        req_size = int(params.get("image_size") or 224)
        self.img_size = max(112, (req_size // 14) * 14)
        self.model: Any = None
        if self.mode != "folder":
            ckpt = models_dir / "dinov2_vits14_pretrain.pth"
            if ckpt.is_file():
                try:
                    import timm
                    import torch

                    model = timm.create_model(
                        "vit_small_patch14_dinov2.lvd142m",
                        pretrained=False,
                        num_classes=0,
                        img_size=self.img_size,
                    )
                    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
                    if isinstance(state, dict) and "state_dict" in state:
                        state = state["state_dict"]
                    _load_state_dict_with_pos_embed(model, state)
                    self.model = model.eval().to(self.device)
                except Exception as exc:
                    log.warning(
                        "DomainGroupRunner DINOv2 load failed, using visual histogram fallback: %s",
                        exc,
                    )
                    self.model = None

    def _extract_embedding(self, bgr: Any) -> list[float]:
        import cv2
        import numpy as np

        if self.model is not None:
            import torch
            import torch.nn.functional as F

            tensor = _preprocess_imagenet_tensor(bgr, self.img_size, self.device)
            with torch.no_grad():
                feats = self.model.forward_features(tensor)
                vec = (
                    feats[:, 0, :].squeeze(0).float()
                    if feats.ndim == 3
                    else feats.squeeze(0).float()
                )
                vec = F.normalize(vec, dim=-1)
            return [round(float(x), 5) for x in vec.cpu().numpy().tolist()]

        # Lightweight deterministic visual histogram fallback when DINOv2 weights are absent.
        small = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hists = [cv2.calcHist([hsv], [ch], None, [16], [0, 256]).ravel() for ch in range(3)]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        row_prof = gray.mean(axis=1)[::4]
        vec_np = np.concatenate([*hists, row_prof]).astype(np.float32)
        n = float(np.linalg.norm(vec_np))
        if n > 1e-6:
            vec_np = vec_np / n
        return [round(float(x), 5) for x in vec_np.tolist()]

    def extract_embeddings(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for it in items:
            item_id = it.get("id")
            try:
                bgr = _read_bgr(str(it["path"]))
                h, w = int(bgr.shape[0]), int(bgr.shape[1])
                emb = [] if self.mode == "folder" else self._extract_embedding(bgr)
                out.append({"id": item_id, "ok": True, "width": w, "height": h, "embedding": emb})
            except Exception as exc:
                out.append({"id": item_id, "ok": False, "error": str(exc)})
        return out

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del params, ok_paths, points
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        dg = extract_folder_key(path)
        return {"ok": True, "width": w, "height": h, "boxes": [], "domain_group": dg}

    def infer_batch(
        self,
        items: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        eff = _merge_params(self.params, params)
        extracted = self.extract_embeddings(items)
        valid = []
        by_id: dict[Any, dict[str, Any]] = {}
        for it, ex in zip(items, extracted, strict=True):
            by_id[it.get("id")] = ex
            if ex.get("ok"):
                valid.append(
                    {
                        "id": it.get("id"),
                        "rel_path": _item_rel_path(it),
                        "file_name": it.get("file_name") or it.get("path") or "",
                        "width": ex["width"],
                        "height": ex["height"],
                        "embedding": ex.get("embedding") or [],
                    }
                )
        groups = assign_domain_groups(
            valid,
            mode=str(eff.get("mode", self.mode)),
            clusters_per_folder=_param_int(eff, "clusters_per_folder", 3),
            max_clusters=_param_int(eff, "max_clusters", 24),
            min_cluster_size=_param_int(eff, "min_cluster_size", 12),
            size_weight=_param_float(eff, "size_weight", 0.35),
        )
        results: list[dict[str, Any]] = []
        for it in items:
            item_id = it.get("id")
            ex = by_id[item_id]
            if not ex.get("ok"):
                results.append(
                    {"id": item_id, "ok": False, "error": ex.get("error", "特征提取失败")}
                )
                continue
            results.append(
                {
                    "id": item_id,
                    "ok": True,
                    "width": ex["width"],
                    "height": ex["height"],
                    "boxes": [],
                    "domain_group": groups.get(item_id, "root"),
                }
            )
        return results


# ---------------------------------------------------------------------------
# 12. YOLORunner（模型仓库权重批量推理节点，复用 review_inference 的安全加载器）


def _yolo_box_area_xyxy(box: Mapping[str, Any]) -> float:
    w = max(0.0, float(box.get("x2", 0.0)) - float(box.get("x1", 0.0)))
    h = max(0.0, float(box.get("y2", 0.0)) - float(box.get("y1", 0.0)))
    return w * h


def _yolo_box_iou_and_ioa_xyxy(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, float]:
    ix1 = max(float(a.get("x1", 0.0)), float(b.get("x1", 0.0)))
    iy1 = max(float(a.get("y1", 0.0)), float(b.get("y1", 0.0)))
    ix2 = min(float(a.get("x2", 0.0)), float(b.get("x2", 0.0)))
    iy2 = min(float(a.get("y2", 0.0)), float(b.get("y2", 0.0)))
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0, 0.0
    inter = iw * ih
    area_a = _yolo_box_area_xyxy(a)
    area_b = _yolo_box_area_xyxy(b)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    ioa = inter / min(area_a, area_b)
    return iou, ioa


def _coerce_opt_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return None


def _should_dedup_end2end(use_end2end: bool, conf: float, params: Mapping[str, Any]) -> bool:
    """Decide whether to apply class-agnostic NMS + containment suppression on YOLO outputs.

    End-to-end YOLO26 heads (`nms=False`) suppress duplicates cleanly around standard thresholds,
    but at low recall thresholds (< 0.25) multiple one-to-one queries often fire on the exact same
    defect with slightly different classes or nested boxes.
    """
    explicit = _coerce_opt_bool(params.get("end2end_dedup"))
    if explicit is not None:
        return explicit
    if not use_end2end:
        return False
    if _coerce_opt_bool(params.get("agnostic_nms")) is True:
        return True
    return conf < 0.25


def _dedup_end2end_boxes(
    boxes: list[dict[str, Any]],
    masks_b64: list[str] | None = None,
    *,
    iou_thr: float = 0.45,
    contain_thr: float = 0.80,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Class-agnostic NMS + high-containment (IoA >= contain_thr) suppression keeping masks aligned."""
    if not boxes:
        return [], []
    if len(boxes) == 1:
        if _yolo_box_area_xyxy(boxes[0]) <= 0.0:
            return [], []
        src_masks = masks_b64 or []
        return [boxes[0]], ([src_masks[0]] if src_masks else [])

    eff_iou = iou_thr if 0.0 < iou_thr <= 1.0 else 0.45
    eff_contain = contain_thr if 0.0 < contain_thr <= 1.0 else 0.0

    order = sorted(
        range(len(boxes)),
        key=lambda i: (float(boxes[i].get("score", 0.0)), _yolo_box_area_xyxy(boxes[i])),
        reverse=True,
    )
    kept_indices: list[int] = []
    for idx in order:
        cand = boxes[idx]
        if _yolo_box_area_xyxy(cand) <= 0.0:
            continue
        suppressed = False
        for kidx in kept_indices:
            iou, ioa = _yolo_box_iou_and_ioa_xyxy(cand, boxes[kidx])
            if iou >= eff_iou or (eff_contain > 0.0 and ioa >= eff_contain):
                suppressed = True
                break
        if not suppressed:
            kept_indices.append(idx)

    kept_boxes = [boxes[i] for i in kept_indices]
    src_masks = masks_b64 or []
    kept_masks = (
        [src_masks[i] if i < len(src_masks) else "" for i in kept_indices] if src_masks else []
    )
    return kept_boxes, kept_masks


def _normalize_yolo_imgsz(raw: Any) -> int | list[int] | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        v = int(raw)
        return v if v >= 32 else None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace("x", ",").replace("X", ",").split(",") if p.strip()]
        if len(parts) == 1:
            with contextlib.suppress(ValueError):
                v = int(float(parts[0]))
                return v if v >= 32 else None
        elif len(parts) == 2:
            with contextlib.suppress(ValueError):
                h, w = int(float(parts[0])), int(float(parts[1]))
                if h >= 32 and w >= 32:
                    return [h, w]
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) == 1 and not isinstance(raw[0], bool):
            with contextlib.suppress(TypeError, ValueError):
                v = int(raw[0])
                return v if v >= 32 else None
        if len(raw) == 2 and not isinstance(raw[0], bool) and not isinstance(raw[1], bool):
            with contextlib.suppress(TypeError, ValueError):
                h, w = int(raw[0]), int(raw[1])
                if h >= 32 and w >= 32:
                    return [h, w]
    return None


class YOLORunner:
    """加载 TrainMaster 模型仓库中的 .pt 权重执行检测/分割推理，输出标准框与 max_conf 标量。"""

    def __init__(
        self,
        params: dict[str, Any],
        *,
        model_path: str | None = None,
        device: str | None = None,
    ) -> None:
        from ..model_export import (
            NMS_TASKS,
            ExportSpec,
            require_safe_load,
            should_use_end2end_inference,
            translate_load_error,
        )
        from ..review_inference import remember_pillow_open

        self.params = params
        self.device = _pick_device(device)
        weights = str(model_path or params.get("_model_path") or "").strip()
        if not weights or not Path(weights).is_file():
            raise RuntimeError(f"找不到 YOLO 仓库权重文件：{weights or '<未指定>'}")

        remember_pillow_open()
        import ultralytics

        node_version = str(getattr(ultralytics, "__version__", "")) or "unknown"
        require_safe_load(node_version)
        task_hint = str(params.get("_model_task") or "").strip() or None
        try:
            model = ultralytics.YOLO(weights, task=task_hint)
        except Exception as exc:
            load_spec = ExportSpec(
                weights=weights,
                yolo_version=str(params.get("_yolo_version") or "").strip() or None,
            )
            raise RuntimeError(translate_load_error(exc, load_spec, node_version)) from exc

        model_task = str(getattr(model, "task", "") or task_hint or "detect")
        if model_task not in NMS_TASKS:
            raise RuntimeError(f"模型任务类型 {model_task} 不产生检测框，不能用于预标注节点")

        raw_names = getattr(model, "names", None) or {}
        if isinstance(raw_names, (list, tuple)):
            raw_names = dict(enumerate(raw_names))
        self.names: dict[int, str] = {}
        for k, v in dict(raw_names).items():
            with contextlib.suppress(TypeError, ValueError):
                self.names[int(k)] = str(v)

        self.model = model
        self.task = model_task
        self.use_end2end = should_use_end2end_inference(model)

        # Warm up once on a tiny dummy frame to surface CUDA / weight errors at startup.
        import numpy as np

        warm_kwargs: dict[str, Any] = {
            "conf": _param_float(params, "conf", 0.05),
            "iou": _param_float(params, "iou", 0.45),
            "max_det": max(1, _param_int(params, "max_det", 300)),
            "device": self.device,
            "verbose": False,
        }
        if self.use_end2end:
            warm_kwargs["nms"] = False
        imgsz = _normalize_yolo_imgsz(params.get("imgsz"))
        if imgsz is not None:
            warm_kwargs["imgsz"] = imgsz
        rect_flag = _coerce_opt_bool(params.get("rect"))
        if rect_flag is not None:
            warm_kwargs["rect"] = rect_flag
        self.model.predict(source=np.zeros((320, 320, 3), dtype=np.uint8), **warm_kwargs)

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        del _input_boxes, ok_paths, points
        import cv2
        import numpy as np

        from ..review_inference import read_image

        eff = _merge_params(self.params, params)
        bgr = read_image(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])

        conf = _param_float(eff, "conf", _param_float(eff, "confidence", 0.05))
        iou = _param_float(eff, "iou", 0.45)
        max_det = max(1, _param_int(eff, "max_det", 300))
        predict_kwargs: dict[str, Any] = {
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "device": self.device,
            "verbose": False,
        }
        if self.use_end2end:
            predict_kwargs["nms"] = False
        imgsz = _normalize_yolo_imgsz(eff.get("imgsz"))
        if imgsz is not None:
            predict_kwargs["imgsz"] = imgsz
        rect_flag = _coerce_opt_bool(eff.get("rect"))
        if rect_flag is not None:
            predict_kwargs["rect"] = rect_flag
        classes_filter = eff.get("classes")
        if isinstance(classes_filter, list) and classes_filter:
            predict_kwargs["classes"] = [int(c) for c in classes_filter]

        results = self.model.predict(source=bgr, **predict_kwargs)
        result = results[0] if results else None
        boxes: list[dict[str, Any]] = []
        masks_b64: list[str] = []
        if result is not None:
            data = getattr(result, "obb", None)
            if data is None:
                data = getattr(result, "boxes", None)
            raw_masks = getattr(result, "masks", None)
            mask_tensors = getattr(raw_masks, "data", None) if raw_masks is not None else None
            if data is not None and len(data) > 0:
                xyxy_list = data.xyxy.tolist()
                conf_list = data.conf.tolist()
                cls_list = data.cls.tolist()
                for idx, ((x1, y1, x2, y2), score, cls_id) in enumerate(
                    zip(xyxy_list, conf_list, cls_list, strict=False)
                ):
                    ci = int(cls_id)
                    label = self.names.get(ci, str(ci))
                    boxes.append(
                        {
                            "x1": round(max(0.0, min(float(w), float(x1))), 2),
                            "y1": round(max(0.0, min(float(h), float(y1))), 2),
                            "x2": round(max(0.0, min(float(w), float(x2))), 2),
                            "y2": round(max(0.0, min(float(h), float(y2))), 2),
                            "label": label,
                            "score": round(float(score), 4),
                            "source_model": "yolo",
                        }
                    )
                    if mask_tensors is not None and idx < len(mask_tensors):
                        m_np = (mask_tensors[idx].detach().cpu().numpy() > 0.5).astype(
                            np.uint8
                        ) * 255
                        if m_np.shape != (h, w):
                            m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                        ok_enc, png = cv2.imencode(".png", m_np)
                        masks_b64.append(
                            base64.b64encode(png.tobytes()).decode("ascii") if ok_enc else ""
                        )

        if _should_dedup_end2end(self.use_end2end, conf, eff):
            contain_thr = _param_float(eff, "contain_thr", 0.80)
            boxes, masks_b64 = _dedup_end2end_boxes(
                boxes,
                masks_b64 if masks_b64 else None,
                iou_thr=iou,
                contain_thr=contain_thr,
            )

        max_conf = max((float(b["score"]) for b in boxes), default=0.0)
        res: dict[str, Any] = {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "max_score": round(max_conf, 4),
            "scalars": {
                "box_count": len(boxes),
                "max_conf": round(max_conf, 4),
            },
        }
        if any(masks_b64):
            res["masks_b64"] = masks_b64
        return res


# ---------------------------------------------------------------------------
# Runner Builder & JSON-Lines Worker Protocol


def build_runner(spec: dict[str, Any]) -> Any:
    model_key = str(spec.get("model", ""))
    models_dir = Path(str(spec.get("models_dir", "/data/prelabel/models")))
    params = spec.get("params") or {}
    ok_paths = list(spec.get("ok_paths") or [])
    device = spec.get("device")
    if model_key == "dinov2":
        return DINOv2Runner(models_dir, params, ok_paths, device=device, source_model="dinov2")
    if model_key == "dinov3":
        merged = dict(params)
        merged.setdefault("backbone", "dinov3_vits16")
        merged.setdefault("resize_mode", "letterbox")
        return DINOv2Runner(models_dir, merged, ok_paths, device=device, source_model="dinov3")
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
    if model_key == "yolo":
        return YOLORunner(params, model_path=spec.get("model_path"), device=device)
    if model_key == "domain_group":
        return DomainGroupRunner(models_dir, params, device=device)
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
    rel_path: str | None = None,
    file_name: str | None = None,
    domain_group: str | None = None,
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
    if "rel_path" in sig.parameters and rel_path is not None:
        kwargs["rel_path"] = rel_path
    if "file_name" in sig.parameters and file_name is not None:
        kwargs["file_name"] = file_name
    if "domain_group" in sig.parameters and domain_group is not None:
        kwargs["domain_group"] = domain_group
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
        if cmd == "bootstrap_ok":
            try:
                if not hasattr(runner, "bootstrap_ok"):
                    raise RuntimeError("当前模型不支持伪 OK 自举建库")
                boot = runner.bootstrap_ok(
                    list(req.get("candidate_paths") or []),
                    keep_ratio=float(req.get("keep_ratio", 0.70) or 0.70),
                    max_ok=int(req.get("max_ok", 60) or 60),
                    pca_ev=req.get("pca_ev"),
                )
                emit({"id": item_id, "ok": True, **boot})
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"自举伪 OK 池失败：{exc}"})
            continue
        if cmd == "infer_musc_fallback":
            try:
                if not hasattr(runner, "infer_musc_fallback"):
                    raise RuntimeError("当前模型不支持零 OK MuSc 降级推理")
                items = list(req.get("items") or [])
                req_params = req.get("params") if isinstance(req.get("params"), dict) else None
                results = runner.infer_musc_fallback(items, params=req_params)
                emit({"id": item_id, "ok": True, "results": results})
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"零 OK MuSc 降级推理失败：{exc}"})
            continue
        if cmd == "extract_embeddings":
            try:
                if not hasattr(runner, "extract_embeddings"):
                    raise RuntimeError("当前模型不支持全局特征提取")
                items = list(req.get("items") or [])
                results = runner.extract_embeddings(items)
                emit({"id": item_id, "ok": True, "results": results})
            except Exception as exc:
                emit({"id": item_id, "ok": False, "error": f"提取全局视觉特征失败：{exc}"})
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
                                rel_path=it.get("rel_path"),
                                file_name=it.get("file_name"),
                                domain_group=it.get("domain_group"),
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
            req_rel_path = req.get("rel_path")
            req_file_name = req.get("file_name")
            req_domain_group = req.get("domain_group")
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
                rel_path=str(req_rel_path) if req_rel_path else None,
                file_name=str(req_file_name) if req_file_name else None,
                domain_group=str(req_domain_group) if req_domain_group else None,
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
    for _env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_env_key, "4")
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    sys.stdout.flush()
    json_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    with contextlib.redirect_stdout(sys.stderr):
        return serve(spec_text, sys.stdin.buffer, json_out)


if __name__ == "__main__":
    raise SystemExit(main())
