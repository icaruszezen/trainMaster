"""工业缺陷预标注核心算法模块（纯 NumPy / OpenCV 实现，无 Torch 依赖）。

实现 AUTOLABEL_PIPELINE_SPEC.md 阶段 ②③④ 全部确定性原语：
- TMHM 原始 float32 异常热图二进制编解码（与 Go 后端 postprocess.go 字节级对齐）
- OK 正样本 SHA-256 去重与预处理增强滤波（none / mean / gaussian / bilateral）
- 图像自动对齐（none / contour / sift）与框 / 热图 / 掩码逆映射回原图坐标（失败自动回退）
- OK 样本留一法自动阈值校准（P50 / P95 / P99 / mean+3σ）与 OK 复检误报统计
- 原始异常热图局部峰值检测（3×3 / 5×5）、8-连通域提取、热核收缩掩码（heat 模式）
- 确定性框后处理（面积 / 占比过滤、小框包含剔除、NMS 去重、单图上限）
- SAM 掩码精修（无效掩码丢弃 drop_invalid_mask、连通域拆框 split_components）
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import math
import struct
from collections.abc import Sequence
from typing import Any

RAW_HEATMAP_MAGIC = b"TMHM"


def encode_raw_heatmap_b64(score_map: Any) -> tuple[str, list[int]]:
    """将 H×W float32 原始异常热图编码为 gzip+base64 TMHM 二进制（与 Go 后端一致）。"""
    import cv2
    import numpy as np

    arr = np.asarray(score_map, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return "", [0, 0]
    h, w = int(arr.shape[0]), int(arr.shape[1])
    # Cap stored raw grid to <= 256 on longest side so DB/disk stays compact while preserving detail.
    max_side = 256
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        h, w = nh, nw
    arr_le = np.ascontiguousarray(arr, dtype="<f4")
    payload = RAW_HEATMAP_MAGIC + struct.pack("<II", h, w) + arr_le.tobytes()
    compressed = gzip.compress(payload, compresslevel=6)
    return base64.b64encode(compressed).decode("ascii"), [h, w]


def decode_raw_heatmap_b64(encoded: str) -> Any:
    """解码 gzip+base64 TMHM 原始异常热图为 (H, W) float32 数组。"""
    import numpy as np

    raw = base64.b64decode(encoded)
    payload = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    if len(payload) < 12 or payload[:4] != RAW_HEATMAP_MAGIC:
        raise ValueError("无效的 TMHM 原始热图头")
    h, w = struct.unpack("<II", payload[4:12])
    expected = 12 + h * w * 4
    if len(payload) < expected:
        raise ValueError(f"TMHM 热图数据截断：got {len(payload)}, want {expected}")
    return np.frombuffer(payload[12:expected], dtype="<f4").reshape(h, w).astype(np.float32)


def dedupe_ok_paths(ok_paths: Sequence[str]) -> tuple[list[str], list[int], int]:
    """按文件字节 SHA-256 对 OK 正样本去重，返回 (去重后路径, 保留原索引, 移除重复数)。"""
    seen: set[str] = set()
    kept_paths: list[str] = []
    kept_indices: list[int] = []
    removed = 0
    for idx, p in enumerate(ok_paths):
        try:
            with open(p, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            kept_paths.append(p)
            kept_indices.append(idx)
            continue
        if digest in seen:
            removed += 1
            continue
        seen.add(digest)
        kept_paths.append(p)
        kept_indices.append(idx)
    return kept_paths, kept_indices, removed


def apply_aug_filter(bgr: Any, aug_filter: str = "none", kernel: int = 3) -> Any:
    """对图像应用可选预处理平滑滤波（用于轻微噪声/纹理抖动场景，OK 与 NG 保持一致处理）。"""
    mode = str(aug_filter or "none").strip().lower()
    if mode in ("", "none", "off"):
        return bgr
    import cv2

    k = max(3, int(kernel or 3))
    if k % 2 == 0:
        k += 1
    k = min(k, 15)
    if mode == "mean":
        return cv2.blur(bgr, (k, k))
    if mode == "gaussian":
        return cv2.GaussianBlur(bgr, (k, k), 0)
    if mode == "bilateral":
        return cv2.bilateralFilter(bgr, k, 50.0, 50.0)
    return bgr


def align_image_to_reference(
    test_bgr: Any,
    ref_bgr: Any | None,
    impl: str = "none",
) -> tuple[Any, Any | None, bool]:
    """将待检图按 contour / sift 刚性+缩放仿射对齐至最相似 OK 参考图；失败自动安全回退原图。"""
    mode = str(impl or "none").strip().lower()
    if mode in ("", "none", "off") or ref_bgr is None:
        return test_bgr, None, False
    import cv2
    import numpy as np

    th, tw = test_bgr.shape[:2]
    rh, rw = ref_bgr.shape[:2]
    if th < 16 or tw < 16 or rh < 16 or rw < 16:
        return test_bgr, None, False

    ref_resized = ref_bgr if (rh == th and rw == tw) else cv2.resize(ref_bgr, (tw, th))
    try:
        if mode == "contour":
            m = _estimate_contour_affine(test_bgr, ref_resized)
        elif mode == "sift":
            m = _estimate_sift_affine(test_bgr, ref_resized)
        else:
            return test_bgr, None, False
    except Exception:
        return test_bgr, None, False

    if m is None:
        return test_bgr, None, False

    # Guard against degenerate or wildly distorted transforms (scale outside [0.7, 1.4] or huge shift).
    sx = float(math.hypot(m[0, 0], m[1, 0]))
    sy = float(math.hypot(m[0, 1], m[1, 1]))
    if not (0.7 <= sx <= 1.4 and 0.7 <= sy <= 1.4):
        return test_bgr, None, False

    aligned = cv2.warpAffine(
        test_bgr,
        m.astype(np.float32),
        (tw, th),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, m.astype(np.float32), True


def _largest_contour_rect(
    bgr: Any,
) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ensure foreground is the smaller / object polarity if background dominates border.
    border_mean = float(
        np.mean(np.concatenate([thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]]))
    )
    if border_mean > 127.0:
        thresh = 255 - thresh
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    img_area = float(bgr.shape[0] * bgr.shape[1])
    if area < 0.02 * img_area or area > 0.96 * img_area:
        return None
    return cv2.minAreaRect(largest)


def _estimate_contour_affine(test_bgr: Any, ref_bgr: Any) -> Any | None:
    import cv2
    import numpy as np

    r_test = _largest_contour_rect(test_bgr)
    r_ref = _largest_contour_rect(ref_bgr)
    if r_test is None or r_ref is None:
        return None
    (tcx, tcy), (tw, th), tang = r_test
    (rcx, rcy), (rw, rh), rang = r_ref
    if min(tw, th, rw, rh) < 8.0:
        return None
    # Normalize angle convention so width is the longer side.
    if tw < th:
        tw, th = th, tw
        tang += 90.0
    if rw < rh:
        rw, rh = rh, rw
        rang += 90.0
    d_angle = rang - tang
    while d_angle > 90.0:
        d_angle -= 180.0
    while d_angle < -90.0:
        d_angle += 180.0
    if abs(d_angle) > 45.0:
        return None
    # Rotate around test center, then translate to ref center.
    rot = cv2.getRotationMatrix2D((tcx, tcy), -d_angle, 1.0)
    rot[0, 2] += rcx - tcx
    rot[1, 2] += rcy - tcy
    return rot.astype(np.float32)


def _estimate_sift_affine(test_bgr: Any, ref_bgr: Any) -> Any | None:
    import cv2
    import numpy as np

    if not hasattr(cv2, "SIFT_create"):
        return None
    g_test = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)
    g_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1200)
    kp1, des1 = sift.detectAndCompute(g_test, None)
    kp2, des2 = sift.detectAndCompute(g_ref, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [
        m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance
    ]
    if len(good) < 8:
        return None
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    m, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )
    if m is None or inliers is None or int(np.sum(inliers)) < 8:
        return None
    return m.astype(np.float32)


def invert_aligned_map_and_boxes(
    score_map: Any,
    boxes: list[dict[str, Any]],
    masks_b64: list[str],
    affine_m: Any | None,
    orig_w: int,
    orig_h: int,
) -> tuple[Any, list[dict[str, Any]], list[str]]:
    """将对齐坐标系下的异常热图、候选框及掩码 PNG 逆映射回原图坐标系。"""
    if affine_m is None:
        return score_map, boxes, masks_b64
    import cv2
    import numpy as np

    inv = cv2.invertAffineTransform(affine_m.astype(np.float32))
    if not np.all(np.isfinite(inv)):
        return score_map, boxes, masks_b64

    # Warp full-resolution score map back to original coordinates, then downsample back to grid size.
    sh, sw = score_map.shape[:2]
    full_map = cv2.resize(
        score_map.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
    )
    inv_full = cv2.warpAffine(
        full_map,
        inv,
        (orig_w, orig_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    inv_score_map = cv2.resize(inv_full, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    inv_boxes: list[dict[str, Any]] = []
    inv_masks: list[str] = []
    for idx, b in enumerate(boxes):
        x1, y1 = float(b.get("x1", 0)), float(b.get("y1", 0))
        x2, y2 = float(b.get("x2", 0)), float(b.get("y2", 0))
        corners = np.array(
            [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32
        )
        mapped = corners @ inv.T
        nx1 = max(0.0, min(float(orig_w - 1), float(np.min(mapped[:, 0]))))
        ny1 = max(0.0, min(float(orig_h - 1), float(np.min(mapped[:, 1]))))
        nx2 = max(nx1 + 1.0, min(float(orig_w), float(np.max(mapped[:, 0]))))
        ny2 = max(ny1 + 1.0, min(float(orig_h), float(np.max(mapped[:, 1]))))
        nb = dict(b)
        nb["x1"], nb["y1"], nb["x2"], nb["y2"] = (
            round(nx1, 2),
            round(ny1, 2),
            round(nx2, 2),
            round(ny2, 2),
        )

        m_b64 = masks_b64[idx] if idx < len(masks_b64) else ""
        if m_b64:
            try:
                raw_png = base64.b64decode(m_b64)
                m_u8 = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if m_u8 is not None:
                    warped_m = cv2.warpAffine(
                        m_u8,
                        inv,
                        (orig_w, orig_h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    bin_m = (warped_m > 127).astype(np.uint8)
                    area_m = int(np.sum(bin_m))
                    nb["mask_area"] = float(area_m)
                    if area_m > 0:
                        nb["mask_rle"] = _encode_rle_pure(bin_m)
                        ok_enc, buf = cv2.imencode(".png", bin_m * 255)
                        if ok_enc:
                            m_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    else:
                        nb.pop("mask_rle", None)
                        m_b64 = ""
            except Exception:
                pass
        inv_boxes.append(nb)
        inv_masks.append(m_b64)

    return inv_score_map, inv_boxes, inv_masks


def calibrate_ok_threshold(
    ok_peak_scores: Sequence[float],
    *,
    mode: str = "p99",
    multiplier: float = 1.0,
    user_threshold: float | None = None,
    ok_dedup_removed: int = 0,
    model: str = "",
    algorithm: str = "",
    backbone: str = "",
    image_size: int = 0,
    aug_filter: str = "",
    aug_filter_kernel: int = 0,
    align_impl: str = "",
    raw_score_scale: bool = True,
    ok_recheck_box_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """根据 OK 正样本峰值分布自动校准阈值（P99 或 mean+3σ）并统计 OK 复检误报数。"""
    import numpy as np

    arr = np.asarray(
        [float(x) for x in ok_peak_scores if math.isfinite(float(x))], dtype=np.float64
    )
    cal_mode = str(mode or "p99").strip().lower()
    if cal_mode == "fixed":
        cal_mode = "manual"
    if cal_mode not in ("p99", "p95", "mean_sigma", "manual"):
        cal_mode = "p99"
    mult = float(multiplier if multiplier and multiplier > 0 else 1.0)

    common_meta: dict[str, Any] = {
        "model": model,
        "algorithm": algorithm,
        "backbone": backbone,
        "image_size": int(image_size),
        "raw_score_scale": bool(raw_score_scale),
        "aug_filter": str(aug_filter or ""),
        "aug_filter_kernel": int(aug_filter_kernel or 0),
        "align_impl": str(align_impl or ""),
    }

    if arr.size == 0:
        base_thr = float(user_threshold) if (user_threshold and user_threshold > 0) else 0.50
        eff_thr = (
            base_thr if (cal_mode == "manual" or user_threshold) else max(base_thr * mult, 1e-4)
        )
        return {
            "method": cal_mode,
            "ok_count": 0,
            "ok_dedup_removed": int(ok_dedup_removed),
            "ok_peak_p50": 0.0,
            "ok_peak_p95": 0.0,
            "ok_peak_p99": 0.0,
            "ok_mean": 0.0,
            "ok_std": 0.0,
            "threshold": round(base_thr, 6),
            "multiplier": round(mult, 3),
            "effective_threshold": round(eff_thr, 6),
            "ok_recheck_fp_images": 0,
            "ok_recheck_fp_boxes": 0,
            "ok_recheck_rate": 0.0,
            **common_meta,
        }

    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))
    std = float(np.std(arr))

    if cal_mode == "mean_sigma":
        base_thr = max(mean + 3.0 * std, 1e-4)
    elif cal_mode == "p95":
        base_thr = max(p95, 1e-4)
    elif cal_mode == "manual" and user_threshold is not None and user_threshold > 0:
        base_thr = float(user_threshold)
    else:
        base_thr = max(p99, 1e-4)

    eff_thr = (
        float(user_threshold)
        if (cal_mode == "manual" and user_threshold is not None and user_threshold > 0)
        else max(base_thr * mult, 1e-4)
    )

    if ok_recheck_box_counts is not None:
        fp_imgs = sum(1 for c in ok_recheck_box_counts if int(c) > 0)
        fp_boxes = sum(int(c) for c in ok_recheck_box_counts)
    else:
        fp_imgs = int(np.sum(arr >= eff_thr))
        fp_boxes = fp_imgs

    return {
        "method": cal_mode,
        "ok_count": int(arr.size),
        "ok_dedup_removed": int(ok_dedup_removed),
        "ok_peak_p50": round(p50, 6),
        "ok_peak_p95": round(p95, 6),
        "ok_peak_p99": round(p99, 6),
        "ok_mean": round(mean, 6),
        "ok_std": round(std, 6),
        "threshold": round(base_thr, 6),
        "multiplier": round(mult, 3),
        "effective_threshold": round(eff_thr, 6),
        "ok_recheck_fp_images": int(fp_imgs),
        "ok_recheck_fp_boxes": int(fp_boxes),
        "ok_recheck_rate": round(float(fp_imgs) / float(arr.size), 4),
        **common_meta,
    }


def _box_area(b: dict[str, Any]) -> float:
    return max(0.0, float(b.get("x2", 0.0)) - float(b.get("x1", 0.0))) * max(
        0.0, float(b.get("y2", 0.0)) - float(b.get("y1", 0.0))
    )


def _box_inter(a: dict[str, Any], b: dict[str, Any]) -> float:
    x1 = max(float(a.get("x1", 0.0)), float(b.get("x1", 0.0)))
    y1 = max(float(a.get("y1", 0.0)), float(b.get("y1", 0.0)))
    x2 = min(float(a.get("x2", 0.0)), float(b.get("x2", 0.0)))
    y2 = min(float(a.get("y2", 0.0)), float(b.get("y2", 0.0)))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def filter_and_postprocess_boxes(
    boxes: Sequence[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    min_area: float = 120.0,
    min_box_frac: float = 0.0002,
    max_box_frac: float = 0.70,
    nms_iou: float = 0.40,
    contain_thr: float = 0.85,
    max_boxes: int = 10,
) -> tuple[list[dict[str, Any]], list[int]]:
    """确定性框后处理（与 Go 后端 FilterAndPostprocessBoxes 规则一致），同时返回保留原索引以同步掩码。"""
    img_area = float(max(0, img_w) * max(0, img_h))
    indexed: list[tuple[int, dict[str, Any]]] = []
    for idx, b in enumerate(boxes):
        area = _box_area(b)
        if area <= 0:
            continue
        if min_area > 0 and area < min_area:
            continue
        if img_area > 0:
            frac = area / img_area
            if min_box_frac > 0 and frac < min_box_frac:
                continue
            if max_box_frac > 0 and frac > max_box_frac:
                continue
        indexed.append((idx, b))

    def _rank_key(pair: tuple[int, dict[str, Any]]) -> tuple[float, float]:
        b = pair[1]
        hs = b.get("heat_stats")
        primary = (
            float(hs["max"])
            if isinstance(hs, dict) and hs.get("max") is not None
            else float(b.get("score", 0.0))
        )
        return (primary, _box_area(b))

    indexed.sort(key=_rank_key, reverse=True)

    # Containment filtering: iterate largest area first so a suppressed box never suppresses others.
    if contain_thr > 0 and len(indexed) > 1:
        area_order = sorted(
            range(len(indexed)),
            key=lambda pos: (_box_area(indexed[pos][1]), -pos),
            reverse=True,
        )
        dropped_pos: set[int] = set()
        for a_idx, pos_i in enumerate(area_order):
            if pos_i in dropped_pos:
                continue
            box_i = indexed[pos_i][1]
            for pos_j in area_order[a_idx + 1 :]:
                if pos_j in dropped_pos:
                    continue
                box_j = indexed[pos_j][1]
                aj = _box_area(box_j)
                if aj <= 0:
                    continue
                inter = _box_inter(box_i, box_j)
                if inter > 0 and (inter / aj) >= contain_thr:
                    dropped_pos.add(pos_j)
        indexed = [pair for pos, pair in enumerate(indexed) if pos not in dropped_pos]

    # Greedy NMS
    kept_pairs: list[tuple[int, dict[str, Any]]] = []
    for pair in indexed:
        b = pair[1]
        suppressed = False
        if nms_iou > 0:
            ab = _box_area(b)
            for _, kb in kept_pairs:
                inter = _box_inter(b, kb)
                if inter <= 0:
                    continue
                union = ab + _box_area(kb) - inter
                if union > 0 and (inter / union) >= nms_iou:
                    suppressed = True
                    break
        if not suppressed:
            kept_pairs.append(pair)
            if max_boxes > 0 and len(kept_pairs) >= max_boxes:
                break

    return [p[1] for p in kept_pairs], [p[0] for p in kept_pairs]


def _coco_rle_leb128_encode(counts: Sequence[int]) -> str:
    """将 COCO 列优先游程编码为 pycocotools 兼容的标准 LEB128 压缩 ASCII 字符串。"""
    out: list[int] = []
    for i, raw_cnt in enumerate(counts):
        x = int(raw_cnt)
        if i > 2:
            x -= int(counts[i - 2])
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(c + 48)
    return bytes(out).decode("ascii")


def _encode_rle_pure(mask_bin: Any) -> dict[str, Any]:
    import numpy as np

    binary = np.asfortranarray((mask_bin > 0).astype(np.uint8))
    h, w = int(binary.shape[0]), int(binary.shape[1])
    try:
        from pycocotools import mask as mask_utils

        rle = mask_utils.encode(binary)
        counts = rle["counts"]
        if isinstance(counts, bytes):
            counts = counts.decode("ascii")
        return {"size": [h, w], "counts": counts}
    except Exception:
        flat = binary.ravel(order="F")
        n = int(flat.size)
        if n == 0:
            return {"size": [h, w], "counts": ""}
        change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [n]))
        lengths = (ends - starts).tolist()
        if int(flat[0]) == 1:
            lengths.insert(0, 0)
        return {"size": [h, w], "counts": _coco_rle_leb128_encode(lengths)}


def render_heatmap_png_b64(
    score_map: Any,
    width: int,
    height: int,
    threshold: float,
) -> tuple[str, float]:
    """将原始浮点异常分数图按阈值锚定渲染为伪彩 PNG（base64）并返回全图最高分。"""
    import cv2
    import numpy as np

    raw = np.nan_to_num(np.asarray(score_map, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if raw.size == 0 or width <= 0 or height <= 0:
        return "", 0.0
    resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    max_score = float(np.max(resized))
    thr = max(float(threshold), 1e-6)
    vis_hi = max(max_score, thr * 2.5, 1e-4)
    vis_lo = min(float(np.min(resized)), 0.0)
    vis_norm = np.clip((resized - vis_lo) / max(vis_hi - vis_lo, 1e-6), 0.0, 1.0)
    heat_color = cv2.applyColorMap((vis_norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    ok_hm, hm_buf = cv2.imencode(".png", heat_color)
    heatmap_b64 = base64.b64encode(hm_buf.tobytes()).decode("ascii") if ok_hm else ""
    return heatmap_b64, round(max_score, 6)


def extract_boxes_from_raw_heatmap(
    score_map: Any,
    width: int,
    height: int,
    *,
    threshold: float,
    peak_window: int = 3,
    box_source: str = "heat",
    heat_ratio: float = 0.55,
    min_core_ratio: float = 0.0,
    min_area: int = 120,
    min_box_frac: float = 0.0002,
    max_box_frac: float = 0.70,
    nms_iou: float = 0.40,
    contain_thr: float = 0.85,
    max_boxes: int = 10,
    default_label: str = "defect",
    source_model: str = "anomalib",
) -> tuple[list[dict[str, Any]], list[str], str, float]:
    """基于原始未归一化 float32 异常热图提取候选框（支持局部峰值 + 8-连通域 + 热核收缩掩码）。"""
    import cv2
    import numpy as np

    raw = np.nan_to_num(np.asarray(score_map, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if raw.size == 0 or width <= 0 or height <= 0:
        return [], [], "", 0.0

    # Upsample raw float32 heatmap WITHOUT premature [0,1] clamping or cubic ringing overshoot!
    resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    max_score = float(np.max(resized))
    thr = max(float(threshold), 1e-6)

    # Visualization colormap anchored around calibrated threshold so normal stays cool blue.
    vis_hi = max(max_score, thr * 2.5, 1e-4)
    vis_lo = min(float(np.min(resized)), 0.0)
    vis_norm = np.clip((resized - vis_lo) / max(vis_hi - vis_lo, 1e-6), 0.0, 1.0)
    heat_color = cv2.applyColorMap((vis_norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    ok_hm, hm_buf = cv2.imencode(".png", heat_color)
    heatmap_b64 = base64.b64encode(hm_buf.tobytes()).decode("ascii") if ok_hm else ""

    # Peak detection on native grid to confirm true local maxima >= threshold.
    pwin = 5 if int(peak_window or 3) >= 5 else 3
    dil_kernel = np.ones((pwin, pwin), dtype=np.uint8)
    local_max = cv2.dilate(raw, dil_kernel)
    peak_mask_grid = (raw >= thr) & (raw >= local_max - 1e-7)
    if not np.any(peak_mask_grid):
        return [], [], heatmap_b64, round(max_score, 6)

    # Map native grid local peaks to image coordinates so we verify each component has a real peak.
    gh, gw = int(raw.shape[0]), int(raw.shape[1])
    peak_ys_g, peak_xs_g = np.where(peak_mask_grid)
    peak_xs_img = np.clip(
        np.round((peak_xs_g.astype(np.float64) + 0.5) * (width / float(gw))).astype(np.int32),
        0,
        width - 1,
    )
    peak_ys_img = np.clip(
        np.round((peak_ys_g.astype(np.float64) + 0.5) * (height / float(gh))).astype(np.int32),
        0,
        height - 1,
    )

    binary = (resized >= thr).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    peak_cids = {int(labels[py, px]) for py, px in zip(peak_ys_img, peak_xs_img, strict=True)}
    peak_cids.discard(0)

    use_heat_core = str(box_source or "heat").strip().lower() == "heat"
    ratio = min(0.99, max(0.01, float(heat_ratio if heat_ratio is not None else 0.55)))
    min_core = min(0.99, max(0.0, float(min_core_ratio or 0.0)))

    raw_boxes: list[dict[str, Any]] = []
    # Defer expensive full-res mask RLE/PNG encoding until after post-processing filtering!
    raw_core_specs: list[tuple[int, int, int, int, Any] | None] = []

    for cid in range(1, num_labels):
        if peak_cids and cid not in peak_cids:
            continue
        x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
        if area < max(16, int(min_area)) or bw <= 1 or bh <= 1:
            continue
        comp_mask = labels[y : y + bh, x : x + bw] == cid
        comp_vals = resized[y : y + bh, x : x + bw][comp_mask]
        if comp_vals.size == 0:
            continue
        c_max = float(np.max(comp_vals))
        if c_max < thr:
            continue
        c_min = float(np.min(comp_vals))
        c_mean = float(np.mean(comp_vals))

        # Normalized [0, 1] display confidence derived monotonically from threshold multiple.
        norm_conf = round(min(1.0, max(0.0, c_max / max(thr * 2.0, 1e-6))), 4)
        bx1, by1, bx2, by2 = float(x), float(y), float(x + bw), float(y + bh)
        core_spec: tuple[int, int, int, int, Any] | None = None
        mask_area = 0.0

        if use_heat_core:
            core_thr = max(thr, c_max * ratio)
            core_local = comp_mask & (resized[y : y + bh, x : x + bw] >= core_thr)
            ys_l, xs_l = np.where(core_local)
            if xs_l.size == 0:
                continue
            if min_core > 0.0 and (float(xs_l.size) / float(max(1, area))) < min_core:
                continue
            bx1 = float(x + int(xs_l.min()))
            by1 = float(y + int(ys_l.min()))
            bx2 = float(x + int(xs_l.max()) + 1)
            by2 = float(y + int(ys_l.max()) + 1)
            mask_area = float(int(xs_l.size))
            core_spec = (x, y, bw, bh, core_local)

        box_obj: dict[str, Any] = {
            "x1": bx1,
            "y1": by1,
            "x2": bx2,
            "y2": by2,
            "label": default_label or "defect",
            "score": norm_conf,
            "source_model": source_model,
            "heat_stats": {
                "min": round(c_min, 6),
                "mean": round(c_mean, 6),
                "max": round(c_max, 6),
            },
        }
        if core_spec is not None:
            box_obj["mask_area"] = mask_area
            box_obj["mask_score"] = norm_conf
        raw_boxes.append(box_obj)
        raw_core_specs.append(core_spec)

    kept_boxes, kept_idx = filter_and_postprocess_boxes(
        raw_boxes,
        width,
        height,
        min_area=float(min_area),
        min_box_frac=float(min_box_frac),
        max_box_frac=float(max_box_frac),
        nms_iou=float(nms_iou),
        contain_thr=float(contain_thr),
        max_boxes=int(max_boxes),
    )

    kept_masks: list[str] = []
    for box_obj, orig_i in zip(kept_boxes, kept_idx, strict=True):
        spec = raw_core_specs[orig_i]
        m_b64 = ""
        if spec is not None:
            sx, sy, sbw, sbh, core_local = spec
            full_mask = np.zeros((height, width), dtype=np.uint8)
            full_mask[sy : sy + sbh, sx : sx + sbw][core_local] = 1
            box_obj["mask_rle"] = _encode_rle_pure(full_mask)
            ok_m, m_buf = cv2.imencode(".png", full_mask * 255)
            if ok_m:
                m_b64 = base64.b64encode(m_buf.tobytes()).decode("ascii")
        kept_masks.append(m_b64)

    return kept_boxes, kept_masks, heatmap_b64, round(max_score, 6)


def extract_vis_boxes_from_raw_heatmap(
    score_map: Any,
    width: int,
    height: int,
    *,
    vis_thr: int = 200,
    min_area: int = 120,
    max_boxes: int = 10,
    default_label: str = "defect",
    source_model: str = "vis",
) -> tuple[list[dict[str, Any]], list[Any], float]:
    """vis 模式（整图 0~255 min-max 归一化 + vis_thr 二值化 + 8-连通域出框与掩码）。"""
    import cv2
    import numpy as np

    raw = np.nan_to_num(np.asarray(score_map, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if raw.size == 0 or width <= 0 or height <= 0:
        return [], [], 0.0

    resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    hi = float(np.max(resized))
    lo = float(np.min(resized))
    if hi - lo < 1e-8:
        return [], [], round(hi, 6)

    thr_u8 = max(0, min(255, int(round(vis_thr))))
    norm_u8 = np.clip((resized - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    binary = (norm_u8 >= thr_u8).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cands: list[tuple[float, dict[str, Any], Any]] = []
    for cid in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
        if area < max(16, int(min_area)) or bw <= 1 or bh <= 1:
            continue
        comp_local = labels[y : y + bh, x : x + bw] == cid
        vals = resized[y : y + bh, x : x + bw][comp_local]
        if vals.size == 0:
            continue
        c_max = float(np.max(vals))
        c_min = float(np.min(vals))
        c_mean = float(np.mean(vals))
        norm_conf = round(min(1.0, max(0.0, (c_max - lo) / max(hi - lo, 1e-6))), 4)
        full_mask = np.zeros((height, width), dtype=np.uint8)
        full_mask[y : y + bh, x : x + bw][comp_local] = 255
        box_obj: dict[str, Any] = {
            "x1": float(x),
            "y1": float(y),
            "x2": float(x + bw),
            "y2": float(y + bh),
            "label": default_label or "defect",
            "score": norm_conf,
            "source_model": source_model,
            "mask_area": float(area),
            "mask_score": norm_conf,
            "heat_stats": {
                "min": round(c_min, 6),
                "mean": round(c_mean, 6),
                "max": round(c_max, 6),
            },
        }
        cands.append((c_max, box_obj, full_mask))

    cands.sort(key=lambda item: (item[0], float(item[1].get("mask_area", 0.0))), reverse=True)
    if max_boxes > 0:
        cands = cands[: int(max_boxes)]

    return [c[1] for c in cands], [c[2] for c in cands], round(hi, 6)


def refine_sam_mask_boxes(
    box: dict[str, Any],
    mask_bin: Any | None,
    w: int,
    h: int,
    *,
    mask_score: float,
    conf_thresh: float,
    tighten: bool,
    drop_invalid_mask: bool,
    split_components: bool,
    fallback_to_input_mask: bool = False,
    input_mask_bin: Any | None = None,
    min_area: int = 40,
    attach_fn: Any = None,
    overlay: Any = None,
    color_offset: int = 0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """对单框 SAM 输出掩码执行工业级有效性检查、失败热核兜底与连通域拆框。"""
    import cv2
    import numpy as np

    def _emit_fallback() -> tuple[list[dict[str, Any]], list[str]]:
        if fallback_to_input_mask and input_mask_bin is not None:
            fb = (np.asarray(input_mask_bin) > 0).astype(np.uint8)
            if fb.shape != (h, w):
                fb = cv2.resize(fb, (w, h), interpolation=cv2.INTER_NEAREST)
            fb_area = int(np.sum(fb))
            if fb_area > 0:
                fb_box = dict(box)
                srcs = list(fb_box.get("sources") or [])
                if "heat_fallback" not in srcs:
                    srcs.append("heat_fallback")
                fb_box["sources"] = srcs
                fb_score = float(fb_box.get("mask_score") or fb_box.get("score") or 0.5)
                if attach_fn is not None:
                    nb, m_b64 = attach_fn(
                        fb_box,
                        fb,
                        w,
                        h,
                        mask_score=fb_score,
                        tighten=tighten,
                        overlay=overlay,
                        color_idx=color_offset,
                    )
                    return [nb], [m_b64]
                ys, xs = np.where(fb > 0)
                if tighten and xs.size > 0:
                    fb_box["x1"] = float(int(xs.min()))
                    fb_box["y1"] = float(int(ys.min()))
                    fb_box["x2"] = float(int(xs.max()) + 1)
                    fb_box["y2"] = float(int(ys.max()) + 1)
                fb_box["mask_area"] = float(fb_area)
                fb_box["mask_score"] = round(fb_score, 4)
                fb_box["mask_rle"] = _encode_rle_pure(fb)
                ok_enc, buf = cv2.imencode(".png", fb * 255)
                return [fb_box], [base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""]
        if drop_invalid_mask:
            return [], []
        return [dict(box)], [""]

    if mask_bin is None:
        return _emit_fallback()

    m = (mask_bin > 0).astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    area = int(np.sum(m))
    if (drop_invalid_mask or fallback_to_input_mask) and (
        area < max(16, int(min_area)) or float(mask_score) < float(conf_thresh)
    ):
        return _emit_fallback()
    if area <= 0:
        return _emit_fallback()

    components: list[np.ndarray] = []
    if split_components:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for cid in range(1, num_labels):
            c_area = int(stats[cid, cv2.CC_STAT_AREA])
            if c_area < max(16, int(min_area)):
                continue
            components.append((labels == cid).astype(np.uint8))
        if not components:
            if fallback_to_input_mask and input_mask_bin is not None:
                return _emit_fallback()
            if drop_invalid_mask:
                return [], []
            components = [m]
    else:
        components = [m]

    out_boxes: list[dict[str, Any]] = []
    out_masks: list[str] = []
    for ci, comp in enumerate(components):
        if attach_fn is not None:
            nb, m_b64 = attach_fn(
                box,
                comp,
                w,
                h,
                mask_score=mask_score,
                tighten=tighten or split_components,
                overlay=overlay,
                color_idx=color_offset + ci,
            )
            out_boxes.append(nb)
            out_masks.append(m_b64)
        else:
            nb = dict(box)
            ys, xs = np.where(comp > 0)
            if (tighten or split_components) and xs.size > 0:
                nb["x1"] = float(int(xs.min()))
                nb["y1"] = float(int(ys.min()))
                nb["x2"] = float(int(xs.max()) + 1)
                nb["y2"] = float(int(ys.max()) + 1)
            nb["mask_area"] = float(int(np.sum(comp)))
            nb["mask_score"] = round(float(mask_score), 4)
            nb["mask_rle"] = _encode_rle_pure(comp)
            ok_enc, buf = cv2.imencode(".png", comp * 255)
            out_boxes.append(nb)
            out_masks.append(base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else "")
    return out_boxes, out_masks


def union_sam_masks_to_boxes(
    boxes: Sequence[dict[str, Any]],
    masks_b64: Sequence[str],
    w: int,
    h: int,
    *,
    min_area: int = 40,
    default_label: str = "defect",
    source_model: str = "sam3",
) -> tuple[list[dict[str, Any]], list[str]]:
    """将所有框对应的分割掩码先取并集，再按 8-连通域拆分为统一像素掩码与外接框（规范 4.2(1)）。"""
    import cv2
    import numpy as np

    if not boxes or w <= 0 or h <= 0:
        return list(boxes), list(masks_b64)

    union_mask = np.zeros((h, w), dtype=np.uint8)
    decoded_pairs: list[tuple[dict[str, Any], Any]] = []
    for idx, b in enumerate(boxes):
        m_item: Any = masks_b64[idx] if idx < len(masks_b64) else ""
        arr = None
        if isinstance(m_item, str):
            if m_item:
                try:
                    raw = base64.b64decode(m_item)
                    g = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if g is not None:
                        if g.shape != (h, w):
                            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)
                        arr = (g > 0).astype(np.uint8)
                except Exception:
                    arr = None
        elif m_item is not None:
            g = np.asarray(m_item)
            if g.ndim == 2 and g.size > 0:
                if g.shape != (h, w):
                    g = cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                arr = (g > 0).astype(np.uint8)
        if arr is not None and np.any(arr):
            union_mask |= arr
            decoded_pairs.append((b, arr))

    if not np.any(union_mask):
        return list(boxes), list(masks_b64)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(union_mask, connectivity=8)
    out_boxes: list[dict[str, Any]] = []
    out_masks: list[str] = []
    for cid in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
        if area < max(16, int(min_area)) or bw <= 0 or bh <= 0:
            continue
        comp = (labels == cid).astype(np.uint8)
        best_box: dict[str, Any] | None = None
        best_overlap = -1
        for src_b, src_m in decoded_pairs:
            ov = int(np.count_nonzero(comp & src_m))
            if ov > best_overlap:
                best_overlap = ov
                best_box = src_b
        nb = dict(best_box) if best_box is not None else {"label": default_label, "score": 0.8}
        nb["x1"] = float(x)
        nb["y1"] = float(y)
        nb["x2"] = float(x + bw)
        nb["y2"] = float(y + bh)
        nb["label"] = str(nb.get("label") or default_label or "defect")
        nb["source_model"] = str(nb.get("source_model") or source_model)
        nb["mask_area"] = float(area)
        nb["mask_rle"] = _encode_rle_pure(comp)
        ok_enc, buf = cv2.imencode(".png", comp * 255)
        out_boxes.append(nb)
        out_masks.append(base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else "")
    return out_boxes, out_masks
