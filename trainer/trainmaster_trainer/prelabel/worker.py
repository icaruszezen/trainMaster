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


def _encode_rle(mask_u8: Any) -> dict[str, Any] | None:
    """将二值 uint8 mask (0/1 或 0/255) 编码为 COCO RLE。"""
    import numpy as np

    binary = np.asfortranarray((mask_u8 > 0).astype(np.uint8))
    h, w = int(binary.shape[0]), int(binary.shape[1])
    try:
        from pycocotools import mask as mask_utils

        rle = mask_utils.encode(binary)
        counts = rle["counts"]
        if isinstance(counts, bytes):
            counts = counts.decode("ascii")
        return {"size": [h, w], "counts": counts}
    except Exception:
        # Pure-Python uncompressed COCO RLE fallback when pycocotools is absent.
        flat = binary.ravel(order="F")
        counts_list: list[int] = []
        prev = 0
        run = 0
        for val in flat:
            v = int(val)
            if v == prev:
                run += 1
            else:
                counts_list.append(run)
                run = 1
                prev = v
        counts_list.append(run)
        return {"size": [h, w], "counts": ",".join(str(x) for x in counts_list)}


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
        items = [p.strip() for p in re.split(r"[,\n;；.。]+", text) if p.strip()]
    return items or [default]


def _postprocess_grounded_od(
    processor: Any,
    outputs: Any,
    input_ids: Any,
    *,
    box_threshold: float,
    text_threshold: float,
    target_sizes: list[tuple[int, int]],
) -> dict[str, Any]:
    """Call HF post_process_grounded_object_detection across transformers 4.49–5.x signatures."""
    fn = processor.post_process_grounded_object_detection
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {
        "text_threshold": text_threshold,
        "target_sizes": target_sizes,
    }
    if "threshold" in sig.parameters:
        kwargs["threshold"] = box_threshold
    else:
        kwargs["box_threshold"] = box_threshold
    return fn(outputs, input_ids, **kwargs)[0]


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
        req_size = int(params.get("img_size", 518 if patch_size == 14 else 512))
        self.img_size = max(224, (req_size // patch_size) * patch_size)

        try:
            self.model = timm.create_model(
                timm_name, pretrained=False, num_classes=0, img_size=self.img_size
            )
        except Exception:
            self.model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                img_size=(self.img_size // 14) * 14,
            )
            self.patch_size = 14
            self.img_size = (self.img_size // 14) * 14

        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.model.load_state_dict(state, strict=False)
        self.model.eval().to(self.device)
        self.memory_bank: Any = None
        self.subspace: dict[str, Any] | None = None
        self.ok_sample_count: int = 0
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

    def _build_bank_and_subspace(
        self, ok_paths: list[str], pca_ev: float
    ) -> tuple[Any, dict[str, Any], int]:
        import torch

        banks = []
        ok_used = 0
        for p in ok_paths:
            try:
                bgr = _read_bgr(p)
                patches, _ = self._extract_tokens(bgr)
                banks.append(patches.cpu())
                ok_used += 1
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
        return bank.to(self.device), subspace, ok_used

    def fit_ok(self, ok_paths: list[str]) -> int:
        pca_ev = float(self.params.get("pca_ev", 0.99))
        bank, subspace, ok_used = self._build_bank_and_subspace(ok_paths, pca_ev)
        self.memory_bank = bank
        self.subspace = subspace
        self.ok_sample_count = ok_used
        return ok_used

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.subspace = None
        self.ok_sample_count = 0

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
            return (1.0 - max_sim).clamp(0.0, 1.0).reshape(grid, grid).cpu().numpy()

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
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        patches, grid = self._extract_tokens(bgr)
        bank = self.memory_bank
        subspace = self.subspace
        if ok_paths:
            bank, subspace, _ = self._build_bank_and_subspace(
                ok_paths, float(eff.get("pca_ev", 0.99))
            )
        dist = self._score_from_patches(patches, grid, eff, bank, subspace)
        boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
            dist,
            w,
            h,
            score_threshold=float(eff.get("score_threshold", 0.45)),
            min_area=int(eff.get("min_area", 120)),
            max_boxes=int(eff.get("max_boxes", 3)),
            default_label=str(eff.get("default_label", "defect")),
            source_model="dinov2",
        )
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "heatmap_b64": heatmap_b64,
            "max_score": max_score,
        }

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
        if self.subspace is not None or not bool(eff.get("batch_zero_shot", False)):
            return [
                {
                    **self.infer(
                        str(it["path"]),
                        it.get("boxes") or [],
                        params=_merge_params(eff, it.get("params")),
                    ),
                    "id": it.get("id"),
                }
                for it in items
            ]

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
                score_threshold=float(item_eff.get("score_threshold", 0.45)),
                min_area=int(item_eff.get("min_area", 120)),
                max_boxes=int(item_eff.get("max_boxes", 3)),
                default_label=str(item_eff.get("default_label", "defect")),
                source_model="dinov2",
            )
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "heatmap_b64": heatmap_b64,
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
            if hasattr(self.model, "get_intermediate_layers"):
                try:
                    layers = self.model.get_intermediate_layers(tensor, n=[5, 8, 11], reshape=False)
                    stacked = torch.stack(
                        [F.normalize(layer[:, -n_patches:, :].float(), dim=-1) for layer in layers],
                        dim=0,
                    )
                    patches = F.normalize(stacked.mean(dim=0).squeeze(0), dim=-1)
                except Exception:
                    feats = self.model.forward_features(tensor)
                    patches = F.normalize(feats[:, -n_patches:, :].squeeze(0).float(), dim=-1)
            else:
                feats = self.model.forward_features(tensor)
                patches = F.normalize(feats[:, -n_patches:, :].squeeze(0).float(), dim=-1)
            full_feats = self.model.forward_features(tensor)
            cls_tok = F.normalize(full_feats[:, 0, :].squeeze(0).float(), dim=-1)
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
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes,
            "heatmap_b64": heatmap_b64,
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
                score_threshold=float(item_eff.get("score_threshold", 0.45)),
                min_area=int(item_eff.get("min_area", 120)),
                max_boxes=int(item_eff.get("max_boxes", 3)),
                default_label=str(item_eff.get("default_label", "defect")),
                source_model="musc",
            )
            results.append(
                {
                    "id": it.get("id"),
                    "ok": True,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                    "heatmap_b64": heatmap_b64,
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
        self.img_size = 518
        self.model = _load_dinov2_vitb14_backbone(models_dir, self.img_size, self.device)
        self.memory_bank: Any = None
        self.anomalydino_bank: Any = None
        self.dinomaly_subspace: dict[str, Any] | None = None
        self.cfa_center: Any = None
        self.cfa_radius: float = 0.2
        self.ok_sample_count: int = 0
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

    def _fit_all_structures(self, ok_paths: list[str]) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch

        single_banks: list[Any] = []
        multi_banks: list[Any] = []
        dino_fg_banks: list[Any] = []
        ok_used = 0

        for p in ok_paths:
            try:
                bgr = _read_bgr(p)
                p_single, grid = self._extract_tokens(bgr, multi_layer=False)
                p_multi, _ = self._extract_tokens(bgr, multi_layer=True)
                p_single_np = p_single.cpu().numpy()
                single_banks.append(p_single_np)
                multi_banks.append(p_multi.cpu().numpy())

                # AnomalyDINO: foreground-masked + horizontal-flip multi-view augmentation.
                fg = _pca_foreground_mask(p_single_np, grid)
                dino_fg_banks.append(p_single_np[fg])
                flipped = cv2.flip(bgr, 1)
                p_flip, _ = self._extract_tokens(flipped, multi_layer=False)
                p_flip_np = p_flip.cpu().numpy()
                fg_flip = _pca_foreground_mask(p_flip_np, grid)
                dino_fg_banks.append(p_flip_np[fg_flip])
                ok_used += 1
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

        return {
            "memory_bank": pc_bank,
            "anomalydino_bank": ad_bank,
            "dinomaly_subspace": dinomaly_sub,
            "cfa_center": cfa_center,
            "cfa_radius": max(radius, 0.1),
            "ok_used": ok_used,
        }

    def fit_ok(self, ok_paths: list[str]) -> int:
        fitted = self._fit_all_structures(ok_paths)
        self.memory_bank = fitted["memory_bank"]
        self.anomalydino_bank = fitted["anomalydino_bank"]
        self.dinomaly_subspace = fitted["dinomaly_subspace"]
        self.cfa_center = fitted["cfa_center"]
        self.cfa_radius = fitted["cfa_radius"]
        self.ok_sample_count = int(fitted["ok_used"])
        return self.ok_sample_count

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.anomalydino_bank = None
        self.dinomaly_subspace = None
        self.cfa_center = None
        self.cfa_radius = 0.2
        self.ok_sample_count = 0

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
                        .clamp(0.0, 1.0)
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
                dist = (1.0 - topk_sim.mean(dim=-1)).clamp(0.0, 1.0).cpu().numpy()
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
                excess = torch.clamp((c_dist - radius) / max(radius, 0.15), 0.0, 1.0)
                sim = torch.matmul(patches, bank.T)
                nn_dist = (1.0 - sim.max(dim=-1).values).clamp(0.0, 1.0)
                combined = (0.5 * excess + 0.5 * nn_dist).reshape(grid, grid).cpu().numpy()
            return combined.astype(np.float32)

        # Default: PatchCore greedy coreset kNN with soft neighborhood reweighting.
        patches, grid = self._extract_tokens(bgr, multi_layer=False)
        bank = state["memory_bank"]
        with torch.no_grad():
            sim = torch.matmul(patches, bank.T)
            k = min(5, int(bank.shape[0]))
            topk_sim, _ = torch.topk(sim, k=k, dim=-1)
            dists = (1.0 - topk_sim).clamp(0.0, 1.0)
            nearest = dists[:, 0]
            # PatchCore soft reweighting by k-nearest dispersion.
            weights = torch.softmax(dists * 4.0, dim=-1)[:, 0]
            score = (nearest * (1.0 - 0.35 * weights) + 0.35 * dists.mean(dim=-1)).clamp(0.0, 1.0)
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
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])

        state = {
            "memory_bank": self.memory_bank,
            "anomalydino_bank": self.anomalydino_bank,
            "dinomaly_subspace": self.dinomaly_subspace,
            "cfa_center": self.cfa_center,
            "cfa_radius": self.cfa_radius,
        }
        if ok_paths:
            state = self._fit_all_structures(ok_paths)

        dist = self._score_by_algorithm(alg, bgr, state)
        boxes, heatmap_b64, max_score = _heatmap_to_boxes_and_png(
            dist,
            w,
            h,
            score_threshold=float(eff.get("score_threshold", 0.50)),
            min_area=int(eff.get("min_area", 120)),
            max_boxes=int(eff.get("max_boxes", 3)),
            default_label=str(eff.get("default_label", "defect")),
            source_model="anomalib",
        )
        return {
            "ok": True,
            "width": w,
            "height": h,
            "algorithm": alg,
            "boxes": boxes,
            "heatmap_b64": heatmap_b64,
            "max_score": max_score,
        }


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
            inputs.input_ids,
            box_threshold=box_thresh,
            text_threshold=text_thresh,
            target_sizes=[(h, w)],
        )
        out_labels = post.get("text_labels") or post.get("labels") or []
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
                    "label": str(label).strip() or labels[0],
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
                inputs.input_ids,
                box_threshold=box_thresh,
                text_threshold=text_thresh,
                target_sizes=[(h, w)],
            )
            labels = post.get("text_labels") or post.get("labels") or []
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
                        "label": str(label).strip() or "object",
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

        prompt_mode = str(params.get("prompt_mode", "text")).strip().lower()
        self._ensure_model(prompt_mode)

    def _ensure_model(self, prompt_mode: str) -> None:
        want = (
            self.pf_ckpt
            if (prompt_mode == "prompt_free" and self.pf_ckpt.is_file())
            else self.main_ckpt
        )
        if not want.is_file():
            want = self.pf_ckpt
        if self.model is not None and self._active_ckpt == want:
            return
        self.model = self._cls(str(want))
        self._active_ckpt = want
        self._last_classes = None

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
            exemplars = list(input_boxes or eff.get("exemplar_boxes") or [])
            if not exemplars:
                return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}
            bboxes = np.array(
                [
                    [float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])]
                    for b in exemplars
                ],
                dtype=np.float32,
            )
            cls_ids = np.arange(len(exemplars), dtype=np.int32)
            label_map = {i: str(b.get("label") or f"exemplar_{i}") for i, b in enumerate(exemplars)}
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
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        # Prefer official wevisone_vl package if installed; otherwise load via HuggingFace AutoModel.
        try:
            import wevisone_vl

            if hasattr(wevisone_vl, "WeVisOnePipeline"):
                self.model = wevisone_vl.WeVisOnePipeline.from_pretrained(
                    str(model_dir), device=self.device, torch_dtype=dtype
                )
                self.backend = "wevisone_vl"
                return
        except ImportError:
            pass

        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True
        )
        try:
            self.model = AutoModel.from_pretrained(
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(self.device)
        except Exception:
            from transformers import AutoModelForVision2Seq

            self.model = AutoModelForVision2Seq.from_pretrained(
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(self.device)
        self.model.eval()

    @staticmethod
    def _build_prompt(task: str, query: str) -> str:
        q = query.strip() or "defect"
        if task == "referring":
            return f"Locate the referred target: {q}. Return None if absent."
        if task == "segmentation":
            return f"Segment all instances of: {q}. Return None if absent."
        if task == "matting":
            return f"Matte the foreground object: {q}."
        if task == "point":
            return f"Point to all instances of: {q}. Return None if absent."
        if task == "count_box":
            return f"Count and localize all instances of: {q} with bounding boxes."
        if task == "ocr":
            return "Detect and recognize all text regions in bounding box format."
        return f"Detect all instances of: {q}. Return bounding boxes in JSON or None if absent."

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

        task = str(eff.get("task", "detection")).strip().lower()
        query = str(eff.get("query") or eff.get("caption") or "defect").strip()
        max_boxes = int(eff.get("max_boxes", 30))
        tighten = bool(eff.get("tighten_boxes", True))
        mask_thresh = float(eff.get("mask_threshold", 0.5))

        raw_masks: list[Any] = []
        boxes: list[dict[str, Any]] = []
        out_points: list[list[float]] = []

        if self.backend == "wevisone_vl":
            pred = self.model(pil, task=task, query=query)
            if isinstance(pred, dict):
                if pred.get("text"):
                    boxes, out_points = _parse_wevisone_output(
                        str(pred["text"]), w, h, default_label=query or "defect"
                    )
                for b in pred.get("boxes") or []:
                    if isinstance(b, dict):
                        boxes.append({**b, "source_model": "wevisone"})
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
            with torch.no_grad():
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
                    decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            if decoded:
                boxes, out_points = _parse_wevisone_output(
                    decoded, w, h, default_label=_split_labels(query)[0]
                )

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
                    "label": _split_labels(query)[0],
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


def _parse_locate_output(
    text: str,
    width: int,
    height: int,
    *,
    default_label: str,
    source_model: str = "locateanything",
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """解析 LocateAnything-3B 官方 <box><x1><y1><x2><y2></box> / <box><x><y></box> 及 JSON 框/点位输出。"""
    boxes: list[dict[str, Any]] = []
    points: list[list[float]] = []

    # 1. Official LocateAnything-3B tag format:
    #    [optional label:] <box><120><240><500><600></box> or <box><120><240></box>
    tag_pattern = re.compile(
        r"(?:([A-Za-z0-9_\-\u4e00-\u9fff ]{1,40})\s*[:：]?\s*)?"
        r"<box>\s*<([0-9.]+)>\s*<([0-9.]+)>"
        r"(?:\s*<([0-9.]+)>\s*<([0-9.]+)>)?\s*</box>",
        re.I,
    )
    for m in tag_pattern.finditer(text):
        raw_lbl = (m.group(1) or "").strip()
        # Strip structural boilerplate prefixes if matched.
        if raw_lbl.lower() in ("box", "boxes", "point", "points", "object", "detect"):
            raw_lbl = ""
        lbl = raw_lbl or default_label
        v1, v2 = float(m.group(2)), float(m.group(3))
        if m.group(4) is not None and m.group(5) is not None:
            v3, v4 = float(m.group(4)), float(m.group(5))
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
        else:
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
        return boxes, points

    # 2. JSON array / object fallback (0-1, 0-1000, or pixel coordinates).
    match = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if match:
        with contextlib.suppress(Exception):
            parsed = json.loads(match.group(1))
            items = (
                parsed
                if isinstance(parsed, list)
                else parsed.get("boxes", parsed.get("objects", parsed.get("points", [])))
            )
            for it in items:
                if not isinstance(it, dict):
                    continue
                bbox = it.get("bbox_2d") or it.get("box_2d") or it.get("bbox") or it.get("box")
                if isinstance(bbox, list) and len(bbox) == 4:
                    x1, y1, x2, y2 = (float(v) for v in bbox)
                    max_v = max(x1, y1, x2, y2)
                    if max_v <= 1.0:
                        x1, x2 = x1 * width, x2 * width
                        y1, y2 = y1 * height, y2 * height
                    elif max_v <= 1000.0 and (width > 1000 or height > 1000):
                        x1, x2 = x1 / 1000.0 * width, x2 / 1000.0 * width
                        y1, y2 = y1 / 1000.0 * height, y2 / 1000.0 * height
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
                    px, py = float(pt[0]), float(pt[1])
                    if max(px, py) <= 1.0:
                        px, py = px * width, py * height
                    elif max(px, py) <= 1000.0 and (width > 1000 or height > 1000):
                        px, py = px / 1000.0 * width, py / 1000.0 * height
                    points.append([round(px, 2), round(py, 2)])
    return boxes, points


class LocateAnythingRunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        import torch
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
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        try:
            self.model = AutoModel.from_pretrained(
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(self.device)
        except Exception:
            from transformers import AutoModelForVision2Seq

            self.model = AutoModelForVision2Seq.from_pretrained(
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(self.device)
        self.model.eval()

    @staticmethod
    def _build_official_prompt(mode: str, categories: list[str], phrase: str) -> str:
        if mode == "detect_text":
            return "Detect all the text in box format."
        if mode == "point":
            target = phrase or ", ".join(categories) or "defect"
            return f"Point to: {target}"
        if mode == "ground":
            target = phrase or ", ".join(categories) or "defect"
            return f"Locate: {target}"
        # Official open-vocab detection prompt using `</c>` category separator.
        cats = categories if categories else ([phrase] if phrase else ["defect"])
        return "Detect: " + "</c>".join(cats)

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
        with contextlib.suppress(ImportError):
            from qwen_vl_utils import process_vision_info

            image_inputs, _ = process_vision_info(messages)
            if image_inputs:
                images_arg = image_inputs

        inputs = self.processor(text=[text], images=images_arg, return_tensors="pt").to(self.device)
        gen_kwargs: dict[str, Any] = {"max_new_tokens": 1024, "do_sample": False}
        gen_sig = inspect.signature(self.model.generate)
        if "generation_mode" in gen_sig.parameters:
            gen_kwargs["generation_mode"] = generation_mode
        if "threshold" in gen_sig.parameters and eff.get("threshold") is not None:
            gen_kwargs["threshold"] = float(eff["threshold"])

        with torch.no_grad():
            gen = self.model.generate(**inputs, **gen_kwargs)
        trimmed = gen[:, inputs["input_ids"].shape[1] :]
        decoder = self.tokenizer or self.processor
        decoded = decoder.batch_decode(trimmed, skip_special_tokens=False)[0]
        boxes, out_points = _parse_locate_output(
            decoded, w, h, default_label=phrase or (categories[0] if categories else "object")
        )
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes[: max(1, max_boxes)],
            "points": out_points,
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
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "sam2"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 SAM 2.1 权重目录：{model_dir}")
        self.processor = Sam2Processor.from_pretrained(str(model_dir), local_files_only=True)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = Sam2Model.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

    def _select_mask(
        self, masks_np: Any, scores_np: Any, mask_mode: str, conf_thresh: float
    ) -> tuple[Any, float]:
        import numpy as np

        if masks_np.ndim == 2:
            return (masks_np > 0.5).astype(np.uint8), float(scores_np[0]) if len(scores_np) else 1.0
        if mask_mode == "union":
            sel = masks_np[scores_np >= conf_thresh]
            if len(sel) == 0:
                sel = masks_np[:1]
            return np.any(sel > 0.5, axis=0).astype(np.uint8), float(np.max(scores_np))
        if mask_mode == "best":
            idx = int(np.argmax(scores_np))
            return (masks_np[idx] > 0.5).astype(np.uint8), float(scores_np[idx])
        areas = [int(np.sum(m > 0.5)) for m in masks_np]
        idx = int(np.argmax(areas))
        return (masks_np[idx] > 0.5).astype(np.uint8), float(scores_np[idx])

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
        conf_thresh = float(eff.get("confidence_threshold", 0.50))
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
        with torch.no_grad():
            if hasattr(self.model, "get_image_embeddings") and "pixel_values" in inputs:
                img_emb = self.model.get_image_embeddings(inputs["pixel_values"])
                call_inputs = {k: v for k, v in inputs.items() if k != "pixel_values"}
                call_inputs["image_embeddings"] = img_emb
                outputs = self.model(**call_inputs, multimask_output=True)
            else:
                outputs = self.model(**inputs, multimask_output=True)

        post_masks = self.processor.post_process_masks(
            outputs.pred_masks.detach().float().cpu(),
            inputs["original_sizes"].cpu(),
        )[0]
        scores_all = (
            outputs.iou_scores.detach().float().cpu().numpy()[0]
            if getattr(outputs, "iou_scores", None) is not None
            else np.ones((len(prompt_boxes), 1), dtype=np.float32)
        )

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

        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": out_boxes,
            "masks_b64": masks_b64,
            "mask_overlay_b64": _encode_png_b64(overlay),
        }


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
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.startswith("cuda")
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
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
                        if len(out_boxes) >= max_boxes:
                            break
                    if len(out_boxes) >= max_boxes:
                        break
        else:
            # Ultralytics SAM3SemanticPredictor fallback for text concept prompts.
            try:
                from ultralytics.models.sam import SAM3SemanticPredictor

                predictor = SAM3SemanticPredictor(
                    overrides={
                        "model": str(self.ckpt),
                        "conf": conf_thresh,
                        "device": self.device,
                        "verbose": False,
                    }
                )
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
                    if b_data is not None
                    else np.ones(len(m_data))
                )
                for idx, m in enumerate(m_data[: max(1, max_boxes)]):
                    m_resized = cv2.resize(
                        m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                    )
                    mask_bin = (m_resized > 0.5).astype(np.uint8)
                    ys, xs = np.where(mask_bin > 0)
                    if len(xs) == 0:
                        continue
                    score = float(confs[idx]) if idx < len(confs) else 0.9
                    base_box = {
                        "x1": float(int(xs.min())),
                        "y1": float(int(ys.min())),
                        "x2": float(int(xs.max()) + 1),
                        "y2": float(int(ys.max()) + 1),
                        "label": prompts[0],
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
        conf_thresh = float(eff.get("confidence_threshold", 0.50))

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
                amp_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if self.device.startswith("cuda")
                    else contextlib.nullcontext()
                )
                with torch.no_grad(), amp_ctx:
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

        if not input_boxes:
            return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}

        out_boxes = []
        masks_b64 = []
        overlay = bgr.copy()

        if self.backend == "sam3":
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.startswith("cuda")
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                # Performance fix: hoist set_image(pil) OUTSIDE the per-box loop!
                state = self.processor.set_image(pil)
                if prompt_mode == "exemplar":
                    # Visual exemplar PCS: feed exemplar box(es) and keep ALL matched instances.
                    if hasattr(self.processor, "reset_all_prompts"):
                        self.processor.reset_all_prompts(state)
                    out: dict[str, Any] = {}
                    for box in input_boxes:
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
                        lbl = str(input_boxes[0].get("label") or "object")
                        for idx in np.argsort(scores_np)[::-1]:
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
                    for idx, box in enumerate(input_boxes):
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
            # Performance fix: batch all bboxes into a single Ultralytics SAM predict call!
            all_bboxes = [
                [
                    float(b.get("x1", 0)),
                    float(b.get("y1", 0)),
                    float(b.get("x2", w)),
                    float(b.get("y2", h)),
                ]
                for b in input_boxes
            ]
            res = self.model.predict(
                source=bgr, bboxes=all_bboxes, device=self.device, verbose=False
            )
            m_data = (
                res[0].masks.data.detach().cpu().numpy()
                if (res and getattr(res[0], "masks", None) is not None)
                else []
            )
            for idx, box in enumerate(input_boxes):
                mask_bin = None
                if idx < len(m_data):
                    m_r = cv2.resize(
                        m_data[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                    )
                    mask_bin = (m_r > 0.5).astype(np.uint8)
                nb, m_b64 = _attach_mask_to_box(
                    box,
                    mask_bin,
                    w,
                    h,
                    mask_score=float(box.get("score", 1.0)),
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
    raise ValueError(f"不支持的本地预标注模型：{model_key}")


def _invoke_runner_infer(
    runner: Any,
    img_path: str,
    input_boxes: list[dict[str, Any]],
    *,
    params: dict[str, Any] | None,
    ok_paths: list[str] | None,
    points: list[list[float]] | None,
) -> dict[str, Any]:
    sig = inspect.signature(runner.infer)
    kwargs: dict[str, Any] = {
        "params": params,
        "ok_paths": ok_paths,
    }
    if "points" in sig.parameters:
        kwargs["points"] = points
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

    emit(
        {
            "ready": True,
            "model": spec.get("model"),
            "device": getattr(runner, "device", "cpu"),
            "memory_bank_size": int(getattr(runner, "ok_sample_count", 0)),
            "fit_ms": int((time.monotonic() - started) * 1000),
        }
    )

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
                emit({"id": item_id, "ok": True, "memory_bank_size": count})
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
            )
            res["id"] = item_id
            emit(res)
        except Exception as exc:
            emit({"id": item_id, "ok": False, "error": f"推理失败：{exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trainmaster_trainer.prelabel.worker")
    parser.add_argument("--spec", required=True, help="JSON spec")
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    sys.stdout.flush()
    json_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    with contextlib.redirect_stdout(sys.stderr):
        return serve(args.spec, sys.stdin.buffer, json_out)


if __name__ == "__main__":
    raise SystemExit(main())
