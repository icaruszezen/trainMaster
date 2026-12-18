package prelabel

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Shared built-in OpenCV Python scripts aligned with AUTOLABEL_PIPELINE_NEW.md.
// Exported so both prelabel workflow presets and visual pipeline builtins stay in exact sync.
const (
	// PlaneMultiModalVLMContext provides industrial domain context for multi-modal plane +
	// long-side galvanized magnet inspection (including bright-field plane, dark-field blue-light
	// plane, white-background silhouette long-side, and white-background double-strip mirror
	// reflection views where both the workpiece strip and mirror strip are annotated).
	PlaneMultiModalVLMContext = "工业镀锌磁材多模态检测图像（含明场大平面、暗场蓝光晶粒平面、白底剪影长侧及白底镜面反射双条长侧）。注意：白底双条长侧图像中上条为本体、下条为玻璃镜面倒影，两条中出现的真实崩缺/裂纹/脏污均属于有效缺陷；正常的镀锌晶粒纹理、均匀反光、倒角细黑边框及纯白背景边缘不属于缺陷。请结合同域正常对照图严格区分真实缺陷（边缘崩缺/磕伤、表面划痕、裂纹、整面氧化脏污、暗斑凹坑、碎块或双片重叠）与正常反光/纹理。"

	// IndustrialPlaneCam8RoiPreprocessPyCode intercepts pure-black trigger-failure frames
	// (emitting scalars.is_black_frame=True) and automatically detects large top pure-white
	// background silhouette views (e.g. camera_8 1280x555) to tightly crop the bottom workpiece
	// strip via tm_cv.roi_crop (automatic inverse coordinate mapping). Tilted one-sided dark
	// base tables and border-touching edge shadows/wedges are excluded from horizontal extent
	// estimation so crops stay tightly centered on the magnet bar. Other camera views pass
	// through without emitting an intermediate PNG to avoid unnecessary disk/network I/O.
	IndustrialPlaneCam8RoiPreprocessPyCode = `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """平面/多模态前处理：拦截纯黑触发失败帧 + 自动裁出大白背景长侧（如 camera_8）紧致 ROI。"""
    img = inputs["image"]
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    black_thr = _p_float(params, "black_frame_luma_thresh", 15.0)
    if mean_luma < black_thr:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {
                "is_black_frame": True,
                "roi_applied": False,
                "mean_luma": round(mean_luma, 2),
                "top_white_frac": 0.0,
            },
        }

    white_luma = _p_int(params, "white_luma_thresh", 235)
    white_row_frac = _p_float(params, "white_row_frac", 0.98)
    min_top_white = _p_float(params, "min_top_white_frac", 0.55)
    min_trigger_h = _p_int(params, "min_roi_trigger_height", 200)
    edge_dark_frac = _p_float(params, "edge_dark_frac", 0.15)
    pad_x = max(0, _p_int(params, "pad_x", 24))
    pad_top = max(0, _p_int(params, "pad_top", 18))
    pad_bottom = max(0, _p_int(params, "pad_bottom", 28))
    min_roi_w = max(16, _p_int(params, "min_roi_w", 64))
    min_roi_h = max(16, _p_int(params, "min_roi_h", 32))

    row_white = np.mean(gray >= white_luma, axis=1) >= white_row_frac
    top_non_white = h
    consec = 0
    for y in range(h):
        if not bool(row_white[y]):
            consec += 1
            if consec >= 3:
                top_non_white = y - 2
                break
        else:
            consec = 0
    top_white_ratio = float(top_non_white) / float(max(1, h))

    if h >= min_trigger_h and top_white_ratio >= min_top_white and top_non_white < h - 8:
        non_white = gray < white_luma
        sub = non_white[top_non_white:h, :]
        row_dark_frac = np.mean(sub, axis=1)
        edge_w = min(w, max(4, min(16, w // 20)))
        left_edge_frac = np.mean(sub[:, :edge_w], axis=1)
        right_edge_frac = np.mean(sub[:, w - edge_w :], axis=1)
        full_base = (row_dark_frac > 0.90) | (
            (left_edge_frac > 0.50) & (right_edge_frac > 0.50) & (row_dark_frac > 0.78)
        )
        base_start = sub.shape[0]
        base_consec = 0
        for r_i in range(sub.shape[0]):
            if bool(full_base[r_i]):
                base_consec += 1
                if base_consec >= 2:
                    base_start = r_i - 1
                    break
            else:
                base_consec = 0

        if base_start > 0:
            rdf_above = row_dark_frac[:base_start]
            fb_above = full_base[:base_start]
            edge_touch = (left_edge_frac[:base_start] > edge_dark_frac) | (
                right_edge_frac[:base_start] > edge_dark_frac
            )
            non_base_rows = np.where((rdf_above >= 0.02) & (~fb_above))[0]
            clean_rows = np.where((rdf_above >= 0.02) & (~fb_above) & (~edge_touch))[0]
        else:
            non_base_rows = np.where(row_dark_frac < 0.0)[0]
            clean_rows = non_base_rows

        min_clean = max(3, min(10, non_base_rows.size // 3))
        if clean_rows.size >= min_clean:
            part_rows = clean_rows
        else:
            part_rows = non_base_rows

        if part_rows.size >= 3:
            last_part_y = top_non_white + int(non_base_rows[-1])
            col_counts = np.sum(sub[part_rows, :], axis=0)
            col_thr = max(2, int(part_rows.size * 0.25))
            active_cols = np.where(col_counts >= col_thr)[0]
            if active_cols.size >= 8:
                gap_merge = max(4, min(8, w // 128))
                border_margin = min(w // 4, edge_w + 4)
                segs: list[tuple[int, int]] = []
                seg_start = int(active_cols[0])
                prev_c = seg_start
                for c_idx in range(1, active_cols.size):
                    cur_c = int(active_cols[c_idx])
                    if cur_c > prev_c + gap_merge:
                        segs.append((seg_start, prev_c))
                        seg_start = cur_c
                    prev_c = cur_c
                segs.append((seg_start, prev_c))
                interior = [
                    s for s in segs if s[0] >= border_margin and s[1] < (w - border_margin)
                ]
                border_segs = [
                    s for s in segs if s[0] < border_margin or s[1] >= (w - border_margin)
                ]
                int_w = sum(s[1] - s[0] + 1 for s in interior)
                max_border_w = max(
                    (s[1] - s[0] + 1 for s in border_segs), default=0
                )
                min_int_vs_border = max(24, w // 32)
                use_interior = bool(interior) and int_w >= 8 and (
                    not border_segs
                    or int_w >= min_int_vs_border
                    or int_w * 4 >= max_border_w
                )
                if use_interior:
                    x1 = max(0, interior[0][0] - pad_x)
                    x2 = min(w, interior[-1][1] + 1 + pad_x)
                else:
                    x1 = max(0, int(active_cols[0]) - pad_x)
                    x2 = min(w, int(active_cols[-1]) + 1 + pad_x)
            else:
                x1, x2 = 0, w
            y1 = max(0, top_non_white - pad_top)
            y2 = min(h, last_part_y + 1 + pad_bottom)
        else:
            x1, x2 = 0, w
            y1 = max(0, top_non_white - pad_top)
            y2 = h

        if (x2 - x1) < min_roi_w and w >= min_roi_w:
            cx = (x1 + x2) // 2
            x1 = max(0, min(w - min_roi_w, cx - min_roi_w // 2))
            x2 = x1 + min_roi_w
        if (y2 - y1) < min_roi_h and h >= min_roi_h:
            cy = (y1 + y2) // 2
            y1 = max(0, min(h - min_roi_h, cy - min_roi_h // 2))
            y2 = y1 + min_roi_h

        rw, rh = x2 - x1, y2 - y1
        if rw >= min_roi_w and rh >= min_roi_h and (rw * rh) < int(0.85 * w * h):
            cropped, coord_tf = tm_cv.roi_crop(img, x1, y1, x2, y2)
            return {
                "image": cropped,
                "coord_transform": coord_tf,
                "boxes": [],
                "max_score": 0.0,
                "scalars": {
                    "is_black_frame": False,
                    "roi_applied": True,
                    "mean_luma": round(mean_luma, 2),
                    "top_white_frac": round(top_white_ratio, 4),
                    "roi_w": int(cropped.shape[1]),
                    "roi_h": int(cropped.shape[0]),
                },
            }

    return {
        "boxes": [],
        "max_score": 0.0,
        "scalars": {
            "is_black_frame": False,
            "roi_applied": False,
            "mean_luma": round(mean_luma, 2),
            "top_white_frac": round(top_white_ratio, 4),
        },
    }
`

	// IndustrialWhiteBgBoxFilterPyCode drops candidate boxes falling overwhelmingly inside
	// pure-white empty background margins (white pixel ratio > 88% for gray > 235,
	// grayscale std < 18, AND foreground contour mask overlap < 15%), while protecting
	// bright overexposed workpiece interiors enclosed by a dark perimeter border (e.g.
	// camera_2/camera_3) and preserving all surviving box metadata verbatim.
	IndustrialWhiteBgBoxFilterPyCode = `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def _box_float(box: dict, key: str, default: float = 0.0) -> float:
    val = box.get(key)
    if val is None or val == "":
        return default
    return float(val)


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """纯白背景偏移框后滤：仅丢弃同时满足纯白低方差且落在工件外轮廓前景掩码之外的空背景误报框。"""
    img = inputs["image"]
    boxes = list(inputs.get("boxes") or [])
    if not boxes:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {"kept_count": 0, "dropped_white_bg": 0},
        }

    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    luma_thr = _p_float(params, "white_luma_thresh", 235.0)
    frac_thr = _p_float(params, "white_frac_thresh", 0.88)
    std_thr = _p_float(params, "std_thresh", 18.0)
    fg_luma_thr = _p_float(params, "fg_luma_thresh", 220.0)
    max_fg_overlap = _p_float(params, "max_fg_overlap", 0.15)
    close_ksize = _p_int(params, "close_ksize", 9)

    part_mask = None
    kept: list[dict] = []
    dropped = 0
    for b in boxes:
        bx1 = _box_float(b, "x1", 0.0)
        by1 = _box_float(b, "y1", 0.0)
        bx2 = _box_float(b, "x2", 0.0)
        by2 = _box_float(b, "y2", 0.0)
        if bx1 > bx2:
            bx1, bx2 = bx2, bx1
        if by1 > by2:
            by1, by2 = by2, by1
        x1 = max(0, min(w - 1, int(round(bx1))))
        y1 = max(0, min(h - 1, int(round(by1))))
        x2 = max(x1 + 1, min(w, int(round(bx2))))
        y2 = max(y1 + 1, min(h, int(round(by2))))
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            dropped += 1
            continue
        white_frac = float(np.mean(patch > luma_thr))
        luma_std = float(np.std(patch))
        if white_frac > frac_thr and luma_std < std_thr:
            if part_mask is None:
                fg_bin = (gray < fg_luma_thr).astype(np.uint8) * 255
                if close_ksize >= 3:
                    k = close_ksize | 1
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
                    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, kernel)
                found = cv2.findContours(
                    fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                contours = found[0] if len(found) == 2 else found[1]
                part_mask = np.zeros((h, w), dtype=np.uint8)
                min_area = max(16, int(0.0005 * h * w))
                valid = [c for c in contours if cv2.contourArea(c) >= min_area]
                if valid:
                    cv2.drawContours(part_mask, valid, -1, 255, thickness=cv2.FILLED)
            fg_overlap = float(np.mean(part_mask[y1:y2, x1:x2] > 0))
            if fg_overlap < max_fg_overlap:
                dropped += 1
                continue
        kept.append(dict(b))

    max_sc = max((_box_float(b, "score", 0.0) for b in kept), default=0.0)
    return {
        "boxes": kept,
        "max_score": round(max_sc, 4),
        "scalars": {
            "kept_count": len(kept),
            "dropped_white_bg": dropped,
        },
    }
`

	// IndustrialSideEdgeBlackhatPyCode detects side-view edge chipping/indentation and dark
	// surface defects (cracks, pits, stains) via contour concavity + morphological black-hat,
	// while filtering out wide horizontal chamfer grooves and bottom dark-margin artifacts.
	IndustrialSideEdgeBlackhatPyCode = `import cv2
import numpy as np
import tm_cv


def _nms_boxes(boxes: list[dict], iou_thr: float = 0.45) -> list[dict]:
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: float(b.get("score", 0.0)), reverse=True)
    kept: list[dict] = []
    for b in ordered:
        bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        dup = False
        for k in kept:
            ix1, iy1 = max(bx1, k["x1"]), max(by1, k["y1"])
            ix2, iy2 = min(bx2, k["x2"]), min(by2, k["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ka = max(0.0, k["x2"] - k["x1"]) * max(0.0, k["y2"] - k["y1"])
            if inter / max(ba + ka - inter, 1e-6) >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """侧面工件边缘崩缺 + 表面黑帽缺陷检出（自动过滤超宽水平倒角沟与底部暗边伪影）。"""
    img = inputs["image"]
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    bh_kernel = max(5, int(params.get("blackhat_kernel", 15) or 15) | 1)
    bh_thresh = int(params.get("blackhat_thresh", 34) or 34)
    min_area = max(8, int(params.get("min_area", 28) or 28))
    max_aspect = float(params.get("max_aspect_ratio", 6.0) or 6.0)
    bottom_exclude = float(params.get("bottom_chamfer_exclude_frac", 0.08) or 0.08)
    max_boxes = max(1, int(params.get("max_boxes", 5) or 5))
    label = str(params.get("label", "Other") or "Other")

    # 1. Foreground workpiece mask (suppresses dark glass table reflection below part).
    _, fg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_mean = float(np.mean(np.concatenate([fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1]])))
    if border_mean > 127.0:
        fg = 255 - fg
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    part_mask = np.zeros((h, w), dtype=np.uint8)
    main_cnt = None
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        if float(cv2.contourArea(main_cnt)) >= 0.05 * float(h * w):
            cv2.drawContours(part_mask, [main_cnt], -1, 255, thickness=-1)
    if int(np.count_nonzero(part_mask)) == 0:
        part_mask[:, :] = 255

    candidates: list[dict] = []

    # 2. Edge concavity / chipping detection (difference between convex hull and workpiece mask).
    if main_cnt is not None and int(np.count_nonzero(part_mask)) < int(h * w * 0.98):
        hull = cv2.convexHull(main_cnt)
        hull_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
        concavity = cv2.subtract(hull_mask, part_mask)
        concavity = cv2.morphologyEx(
            concavity, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        num_c, _, stats_c, _ = cv2.connectedComponentsWithStats(concavity, connectivity=8)
        for cid in range(1, num_c):
            x, y, bw, bh, area = [int(v) for v in stats_c[cid]]
            if area < min_area or bw < 4 or bh < 4:
                continue
            aspect = float(bw) / float(max(1, bh))
            if aspect > max_aspect:
                continue
            yc = (y + 0.5 * bh) / float(max(1, h))
            if yc > (1.0 - bottom_exclude) and aspect > 3.0:
                continue
            score = min(0.95, 0.45 + min(0.50, float(area) / 400.0))
            pad = 4
            candidates.append(
                {
                    "x1": max(0.0, float(x - pad)),
                    "y1": max(0.0, float(y - pad)),
                    "x2": min(float(w), float(x + bw + pad)),
                    "y2": min(float(h), float(y + bh + pad)),
                    "label": label,
                    "score": round(score, 4),
                    "source_model": "opencv",
                }
            )

    # 3. Surface black-hat detection (dark cracks, pits, stains, chips inside part ROI).
    eroded = cv2.erode(part_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    roi_mask = eroded if int(np.count_nonzero(eroded)) > 100 else part_mask
    bh_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_kernel, bh_kernel))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, bh_se)
    blackhat = cv2.bitwise_and(blackhat, blackhat, mask=roi_mask)
    _, bh_bin = cv2.threshold(blackhat, bh_thresh, 255, cv2.THRESH_BINARY)
    bh_bin = cv2.morphologyEx(
        bh_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    bh_bin = cv2.dilate(bh_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num_b, _, stats_b, _ = cv2.connectedComponentsWithStats(bh_bin, connectivity=8)
    for cid in range(1, num_b):
        x, y, bw, bh, area = [int(v) for v in stats_b[cid]]
        if area < min_area or bw < 4 or bh < 4:
            continue
        if bw * bh > int(0.35 * h * w):
            continue
        aspect = float(bw) / float(max(1, bh))
        # Filter wide horizontal chamfer grooves (w/h > max_aspect) & lower dark chamfer strips.
        if aspect > max_aspect:
            continue
        yc = (y + 0.5 * bh) / float(max(1, h))
        if yc > (1.0 - bottom_exclude) and aspect > 3.0:
            continue
        peak_val = float(np.max(blackhat[y : y + bh, x : x + bw]))
        score = min(0.95, 0.40 + min(0.55, peak_val / 140.0))
        pad = 4
        candidates.append(
            {
                "x1": max(0.0, float(x - pad)),
                "y1": max(0.0, float(y - pad)),
                "x2": min(float(w), float(x + bw + pad)),
                "y2": min(float(h), float(y + bh + pad)),
                "label": label,
                "score": round(score, 4),
                "source_model": "opencv",
            }
        )

    final_boxes = _nms_boxes(candidates, iou_thr=0.45)[:max_boxes]
    max_sc = max((float(b["score"]) for b in final_boxes), default=0.0)
    return {
        "boxes": final_boxes,
        "max_score": round(max_sc, 4),
        "scalars": {
            "box_count": len(final_boxes),
            "edge_blackhat_candidates": len(candidates),
        },
    }
`

	// IndustrialPreprocessPyCode implements optional denoising filter (mean/gaussian/bilateral)
	// and workpiece alignment (contour/sift) with automatic inverse coordinate transform.
	IndustrialPreprocessPyCode = `import cv2
import numpy as np
import tm_cv


def _apply_filter(bgr: np.ndarray, mode: str, k: int) -> np.ndarray:
    m = str(mode or "none").strip().lower()
    if m in ("", "none", "off"):
        return bgr
    k = max(3, int(k or 3) | 1)
    k = min(k, 15)
    if m == "mean":
        return cv2.blur(bgr, (k, k))
    if m == "gaussian":
        return cv2.GaussianBlur(bgr, (k, k), 0)
    if m == "bilateral":
        return cv2.bilateralFilter(bgr, k, 50.0, 50.0)
    return bgr


def _main_contour_rect(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_mean = float(np.mean(np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]])))
    if border_mean > 127.0:
        th = 255 - th
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    img_area = float(bgr.shape[0] * bgr.shape[1])
    if area < 0.02 * img_area or area > 0.96 * img_area:
        return None
    return cv2.minAreaRect(largest)


def _align_contour(img: np.ndarray, ref: np.ndarray, max_deg: float):
    r_cur = _main_contour_rect(img)
    r_ref = _main_contour_rect(ref)
    if r_cur is None or r_ref is None:
        return None
    (cx, cy), (w1, h1), ang1 = r_cur
    (rcx, rcy), (w2, h2), ang2 = r_ref
    if min(w1, h1, w2, h2) < 8.0:
        return None
    if w1 < h1:
        ang1 += 90.0
    if w2 < h2:
        ang2 += 90.0
    d_ang = ang2 - ang1
    while d_ang > 90.0:
        d_ang -= 180.0
    while d_ang < -90.0:
        d_ang += 180.0
    if abs(d_ang) > max_deg:
        return None
    m = cv2.getRotationMatrix2D((cx, cy), -d_ang, 1.0)
    m[0, 2] += rcx - cx
    m[1, 2] += rcy - cy
    return m.astype(np.float32)


def _align_sift(img: np.ndarray, ref: np.ndarray):
    if not hasattr(cv2, "SIFT_create"):
        return None
    g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1200)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    m, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if m is None or inliers is None or int(np.sum(inliers)) < 8:
        return None
    return m.astype(np.float32)


def setup(params: dict, ctx: tm_cv.Context) -> None:
    if ctx.ok_reference_path:
        try:
            ctx.state["ref_img"] = ctx.read_image(ctx.ok_reference_path)
        except Exception:
            pass


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """阶段 ①② 前处理：可选平滑去噪（mean/gaussian/bilateral）与轮廓/SIFT 对齐，失败自动回退原图。"""
    img = inputs["image"]
    filter_mode = str(params.get("filter_mode", "none") or "none").strip().lower()
    filter_kernel = int(params.get("filter_kernel", 3) or 3)
    align_mode = str(params.get("align_mode", "none") or "none").strip().lower()
    max_deg = float(params.get("max_angle_deg", 45.0) or 45.0)

    out_img = _apply_filter(img, filter_mode, filter_kernel)
    coord_tf = None
    aligned = False

    if align_mode in ("contour", "sift") and ctx.role != "ok_sample":
        ref = ctx.state.get("ref_img")
        if ref is None:
            ref = inputs.get("ok_reference")
        if ref is not None:
            if ref.shape[:2] != out_img.shape[:2]:
                ref = cv2.resize(ref, (out_img.shape[1], out_img.shape[0]))
            m = _align_contour(out_img, ref, max_deg) if align_mode == "contour" else _align_sift(out_img, ref)
            if m is not None:
                sx = float(np.hypot(m[0, 0], m[1, 0]))
                sy = float(np.hypot(m[0, 1], m[1, 1]))
                if 0.7 <= sx <= 1.4 and 0.7 <= sy <= 1.4:
                    out_img, coord_tf = tm_cv.warp_affine(out_img, m)
                    aligned = True

    res = {
        "image": out_img,
        "scalars": {
            "filter_mode": filter_mode,
            "align_mode": align_mode,
            "aligned": aligned,
        },
    }
    if coord_tf is not None:
        res["coord_transform"] = coord_tf
    return res
`

	// IndustrialHeatSAMPromptPyCode extracts heat-core SAM prompt boxes & fallback masks from raw anomaly heatmap.
	IndustrialHeatSAMPromptPyCode = `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """分支 1（mask 前置）：从原始异常热图按 sam_ratio / min_core_ratio 提取热核 SAM 提示框与兜底掩码。"""
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    thr = tm_cv.get_calibrated_threshold(params, ctx, default=0.50)
    sam_ratio = float(params.get("sam_ratio", 0.80))
    min_core_ratio = float(params.get("min_core_ratio", 0.20))
    peak_window = int(params.get("peak_window", 3))
    min_area = int(params.get("min_area", 120))
    max_boxes = int(params.get("max_boxes", 2))
    label = str(params.get("label", "defect") or "defect")

    boxes, masks, max_score = tm_cv.extract_heat_cores(
        hm,
        w,
        h,
        threshold=thr,
        ratio=sam_ratio,
        min_core_ratio=min_core_ratio,
        peak_window=peak_window,
        min_area=min_area,
        max_boxes=max_boxes,
        label=label,
        source_model="sam_prompt",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {
            "effective_threshold": round(thr, 6),
            "sam_prompt_count": len(boxes),
        },
    }
`

	// IndustrialHeatCorePyCode implements Branch 2 (heat): fast heat-core mask & box extraction without SAM.
	IndustrialHeatCorePyCode = `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """分支 2（heat 热核直出）：从原始异常热图按局部峰值与 heat_ratio / min_core_ratio 直接产出热核掩码与框。"""
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    thr = tm_cv.get_calibrated_threshold(params, ctx, default=0.50)
    heat_ratio = float(params.get("heat_ratio", 0.80))
    min_core_ratio = float(params.get("min_core_ratio", 0.20))
    peak_window = int(params.get("peak_window", 3))
    min_area = int(params.get("min_area", 120))
    max_boxes = int(params.get("max_boxes", 2))
    label = str(params.get("label", "defect") or "defect")

    boxes, masks, max_score = tm_cv.extract_heat_cores(
        hm,
        w,
        h,
        threshold=thr,
        ratio=heat_ratio,
        min_core_ratio=min_core_ratio,
        peak_window=peak_window,
        min_area=min_area,
        max_boxes=max_boxes,
        label=label,
        source_model="heat",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {
            "effective_threshold": round(thr, 6),
            "heat_box_count": len(boxes),
        },
    }
`

	// IndustrialVisThresholdPyCode implements Branch 3 (vis): whole-image min-max 0..255 + vis_thr binarization.
	IndustrialVisThresholdPyCode = `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """分支 3（vis 整图阈值二值化）：将原始异常热图 min-max 归一化至 0~255 后按 vis_thr 二值化并出框与掩码。"""
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    vis_thr = int(params.get("vis_thr", 200))
    min_area = int(params.get("min_area", 120))
    max_boxes = int(params.get("max_boxes", 2))
    label = str(params.get("label", "defect") or "defect")

    boxes, masks, max_score = tm_cv.extract_vis_mask(
        hm,
        w,
        h,
        vis_thr=vis_thr,
        min_area=min_area,
        max_boxes=max_boxes,
        label=label,
        source_model="vis",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {
            "vis_thr": vis_thr,
            "vis_box_count": len(boxes),
        },
    }
`
)

// ResultMergeDefaultParams returns default parameters for an executable result_merge step.
func ResultMergeDefaultParams() map[string]any {
	return map[string]any{
		"strategy":       "mask_union",
		"iou_threshold":  0.50,
		"label_conflict": "highest_score",
		"min_area":       40,
		"default_label":  "defect",
		"enabled_inputs": map[string]bool{},
		"branch_labels":  map[string]string{},
	}
}

// ParseEnabledMergeBranches determines which merge branch indices [0..branchCount-1] are enabled
// from step params (`enabled_inputs` map keyed by "boxes_1", "boxes_2", ... or `disabled_inputs` slice).
// Unspecified keys default to enabled (true).
func ParseEnabledMergeBranches(params map[string]any, branchCount int) []bool {
	enabled := make([]bool, branchCount)
	for i := range enabled {
		enabled[i] = true
	}
	if params == nil || branchCount <= 0 {
		return enabled
	}
	if raw, ok := params["enabled_inputs"]; ok && raw != nil {
		switch m := raw.(type) {
		case map[string]bool:
			for i := 0; i < branchCount; i++ {
				key := fmt.Sprintf("boxes_%d", i+1)
				if v, exists := m[key]; exists {
					enabled[i] = v
				}
			}
		case map[string]any:
			for i := 0; i < branchCount; i++ {
				key := fmt.Sprintf("boxes_%d", i+1)
				if v, exists := m[key]; exists {
					enabled[i] = anyToBool(v, true)
				}
			}
		}
	}
	if disabledList := strSliceParam(params, "disabled_inputs"); len(disabledList) > 0 {
		disSet := make(map[string]bool, len(disabledList))
		for _, d := range disabledList {
			disSet[strings.TrimSpace(d)] = true
		}
		for i := 0; i < branchCount; i++ {
			key := fmt.Sprintf("boxes_%d", i+1)
			if disSet[key] {
				enabled[i] = false
			}
		}
	}
	return enabled
}

func anyToBool(v any, def bool) bool {
	if v == nil {
		return def
	}
	switch x := v.(type) {
	case bool:
		return x
	case float64:
		return x != 0
	case int:
		return x != 0
	case string:
		s := strings.ToLower(strings.TrimSpace(x))
		if s == "false" || s == "0" || s == "no" || s == "off" {
			return false
		}
		if s == "true" || s == "1" || s == "yes" || s == "on" {
			return true
		}
	}
	return def
}

// ResolveDisabledDAGSteps marks steps that exclusively feed disabled result_merge branches
// as Disabled=true, while keeping all steps required by the final step and enabled branches active.
func ResolveDisabledDAGSteps(steps []PipelineStep) {
	n := len(steps)
	if n == 0 {
		return
	}
	hasMerge := false
	for i := range steps {
		if steps[i].Model == ModelResultMerge && len(steps[i].MergeSourceSteps) > 0 {
			hasMerge = true
			break
		}
	}
	if !hasMerge {
		return
	}

	// Build active reverse dependency graph starting from the final step (and any non-merge sinks).
	needed := make([]bool, n)
	var markNeeded func(idx int)
	markNeeded = func(idx int) {
		if idx < 0 || idx >= n || needed[idx] {
			return
		}
		needed[idx] = true
		st := steps[idx]
		if st.ImageSourceStep != nil && *st.ImageSourceStep >= 0 && *st.ImageSourceStep < idx {
			markNeeded(*st.ImageSourceStep)
		}
		if st.OKSamplesSourceStep != nil && *st.OKSamplesSourceStep >= 0 && *st.OKSamplesSourceStep < idx {
			markNeeded(*st.OKSamplesSourceStep)
		}
		if st.BoxesSourceStep != nil && *st.BoxesSourceStep >= 0 && *st.BoxesSourceStep < idx {
			markNeeded(*st.BoxesSourceStep)
		}
		if st.MasksSourceStep != nil && *st.MasksSourceStep >= 0 && *st.MasksSourceStep < idx {
			markNeeded(*st.MasksSourceStep)
		}
		if st.HeatmapSourceStep != nil && *st.HeatmapSourceStep >= 0 && *st.HeatmapSourceStep < idx {
			markNeeded(*st.HeatmapSourceStep)
		}
		if st.PointsSourceStep != nil && *st.PointsSourceStep >= 0 && *st.PointsSourceStep < idx {
			markNeeded(*st.PointsSourceStep)
		}
		for _, rg := range st.RouteGuards {
			if rg.IfStepIndex >= 0 && rg.IfStepIndex < idx {
				markNeeded(rg.IfStepIndex)
			}
		}
		if st.Model == ModelIfElse {
			for _, cond := range ExtractCompiledConditions(st.Params) {
				if cond.SourceStepIndex >= 0 && cond.SourceStepIndex < idx {
					markNeeded(cond.SourceStepIndex)
				}
			}
		}
		if st.Model == ModelResultMerge && len(st.MergeSourceSteps) > 0 {
			enabled := ParseEnabledMergeBranches(st.Params, len(st.MergeSourceSteps))
			for bi, src := range st.MergeSourceSteps {
				if bi < len(enabled) && enabled[bi] && src >= 0 && src < idx {
					markNeeded(src)
				}
			}
			return
		}
		// Linear fallback: if a step has no explicit DAG source refs, depend on previous step.
		if idx > 0 && st.ImageSourceStep == nil && st.OKSamplesSourceStep == nil &&
			st.BoxesSourceStep == nil && st.MasksSourceStep == nil &&
			st.HeatmapSourceStep == nil && st.PointsSourceStep == nil &&
			len(st.RouteGuards) == 0 && st.Model != ModelIfElse {
			markNeeded(idx - 1)
		}
	}

	// Find steps consumed by anything downstream so we identify true sink steps (typically len-1).
	consumed := make([]bool, n)
	for i, st := range steps {
		markRef := func(ref *int) {
			if ref != nil && *ref >= 0 && *ref < i {
				consumed[*ref] = true
			}
		}
		markRef(st.ImageSourceStep)
		markRef(st.OKSamplesSourceStep)
		markRef(st.BoxesSourceStep)
		markRef(st.MasksSourceStep)
		markRef(st.HeatmapSourceStep)
		markRef(st.PointsSourceStep)
		for _, rg := range st.RouteGuards {
			if rg.IfStepIndex >= 0 && rg.IfStepIndex < i {
				consumed[rg.IfStepIndex] = true
			}
		}
		if st.Model == ModelIfElse {
			for _, cond := range ExtractCompiledConditions(st.Params) {
				if cond.SourceStepIndex >= 0 && cond.SourceStepIndex < i {
					consumed[cond.SourceStepIndex] = true
				}
			}
		}
		for _, src := range st.MergeSourceSteps {
			if src >= 0 && src < i {
				consumed[src] = true
			}
		}
	}
	markNeeded(n - 1)
	for i := 0; i < n-1; i++ {
		if !consumed[i] {
			markNeeded(i)
		}
	}
	for i := range steps {
		steps[i].Disabled = !needed[i]
	}
}

// extractStepBoxes returns the boxes slice persisted by step srcStep in step_outputs.
func extractStepBoxes(stepOuts map[string]json.RawMessage, srcStep int) ([]Box, bool) {
	if srcStep < 0 || len(stepOuts) == 0 {
		return nil, false
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return nil, false
	}
	var snap struct {
		Boxes []Box `json:"boxes"`
	}
	if err := json.Unmarshal(raw, &snap); err != nil {
		return nil, false
	}
	if snap.Boxes == nil {
		return []Box{}, true
	}
	return snap.Boxes, true
}

// extractStepRawHeatmap returns the raw_heatmap_path persisted by step srcStep in step_outputs.
func extractStepRawHeatmap(stepOuts map[string]json.RawMessage, srcStep int) string {
	if srcStep < 0 || len(stepOuts) == 0 {
		return ""
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return ""
	}
	var snap struct {
		RawHeatmapPath string `json:"raw_heatmap_path"`
	}
	if json.Unmarshal(raw, &snap) == nil {
		return strings.TrimSpace(snap.RawHeatmapPath)
	}
	return ""
}

// extractStepPoints returns points persisted by step srcStep in step_outputs.
func extractStepPoints(stepOuts map[string]json.RawMessage, srcStep int) [][2]float64 {
	if srcStep < 0 || len(stepOuts) == 0 {
		return nil
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return nil
	}
	var snap struct {
		Points [][2]float64 `json:"points"`
	}
	if json.Unmarshal(raw, &snap) == nil && len(snap.Points) > 0 {
		return snap.Points
	}
	return nil
}

// ExtractVisMaskFromRawHeatmap implements Stage 4.2(3) vis mode:
// min-max normalize raw float32 heatmap to 0..255 and binarize with visThr (0..255).
func ExtractVisMaskFromRawHeatmap(hm RawHeatmap, imgW, imgH int, visThr int) ([]uint8, error) {
	if hm.Height <= 0 || hm.Width <= 0 || len(hm.Values) != hm.Height*hm.Width {
		return nil, fmt.Errorf("invalid raw heatmap")
	}
	if imgW <= 0 || imgH <= 0 {
		imgW, imgH = hm.Width, hm.Height
	}
	if visThr < 0 {
		visThr = 0
	}
	if visThr > 255 {
		visThr = 255
	}
	grid := upsampleBilinearFloat32(hm, imgW, imgH)
	lo := float32(math.MaxFloat32)
	hi := float32(-math.MaxFloat32)
	for _, v := range grid {
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	mask := make([]uint8, imgW*imgH)
	span := float64(hi - lo)
	if span < 1e-8 {
		return mask, nil
	}
	thrF := float64(visThr)
	for i, v := range grid {
		norm := ((float64(v) - float64(lo)) / span) * 255.0
		if norm >= thrF {
			mask[i] = 1
		}
	}
	return mask, nil
}

// DecodeBoxMaskToGrid decodes a box's pixel mask (preferring MaskRLE, then MaskPath PNG,
// finally falling back to the filled bounding box rectangle) into a row-major 0/1 mask of size imgW*imgH.
func DecodeBoxMaskToGrid(b Box, masksDir string, imgW, imgH int) []uint8 {
	if imgW <= 0 || imgH <= 0 {
		return nil
	}
	if b.MaskRLE != nil && b.MaskRLE.Size[0] > 0 && b.MaskRLE.Size[1] > 0 {
		if decoded, err := DecodeMaskRLE(b.MaskRLE); err == nil && len(decoded) == b.MaskRLE.Size[0]*b.MaskRLE.Size[1] {
			if b.MaskRLE.Size[0] == imgH && b.MaskRLE.Size[1] == imgW {
				return decoded
			}
			return resizeBinaryMaskNN(decoded, b.MaskRLE.Size[1], b.MaskRLE.Size[0], imgW, imgH)
		}
	}
	if b.MaskPath != "" && masksDir != "" {
		if raw, err := os.ReadFile(filepath.Join(masksDir, path.Base(b.MaskPath))); err == nil && len(raw) > 0 {
			if img, err := png.Decode(bytes.NewReader(raw)); err == nil {
				return imageToBinaryMask(img, imgW, imgH)
			}
		}
	}
	// Fallback: rasterize bounding box rectangle so mask-less boxes can still merge cleanly.
	grid := make([]uint8, imgW*imgH)
	x1 := max(0, min(imgW, int(math.Floor(b.X1))))
	y1 := max(0, min(imgH, int(math.Floor(b.Y1))))
	x2 := max(x1, min(imgW, int(math.Ceil(b.X2))))
	y2 := max(y1, min(imgH, int(math.Ceil(b.Y2))))
	for y := y1; y < y2; y++ {
		row := y * imgW
		for x := x1; x < x2; x++ {
			grid[row+x] = 1
		}
	}
	return grid
}

func resizeBinaryMaskNN(src []uint8, srcW, srcH, dstW, dstH int) []uint8 {
	dst := make([]uint8, dstW*dstH)
	if srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 {
		return dst
	}
	for y := 0; y < dstH; y++ {
		sy := min(srcH-1, int(float64(y)*float64(srcH)/float64(dstH)))
		sRow := sy * srcW
		dRow := y * dstW
		for x := 0; x < dstW; x++ {
			sx := min(srcW-1, int(float64(x)*float64(srcW)/float64(dstW)))
			if src[sRow+sx] > 0 {
				dst[dRow+x] = 1
			}
		}
	}
	return dst
}

func imageToBinaryMask(img image.Image, dstW, dstH int) []uint8 {
	b := img.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return make([]uint8, dstW*dstH)
	}
	src := make([]uint8, sw*sh)
	for y := 0; y < sh; y++ {
		row := y * sw
		for x := 0; x < sw; x++ {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			if r > 0x7fff || g > 0x7fff || bl > 0x7fff {
				src[row+x] = 1
			}
		}
	}
	if sw == dstW && sh == dstH {
		return src
	}
	return resizeBinaryMaskNN(src, sw, sh, dstW, dstH)
}

// UnionBoxesToBinaryMask unions all boxes' pixel masks into a single binary grid (imgW * imgH).
func UnionBoxesToBinaryMask(boxes []Box, masksDir string, imgW, imgH int) []uint8 {
	out := make([]uint8, imgW*imgH)
	for _, b := range boxes {
		if b.Rejected {
			continue
		}
		g := DecodeBoxMaskToGrid(b, masksDir, imgW, imgH)
		if len(g) != len(out) {
			continue
		}
		for i, v := range g {
			if v > 0 {
				out[i] = 1
			}
		}
	}
	return out
}

// CombineBinaryMasks combines multiple row-major 0/1 masks via pixel-level union (OR) or intersection (AND).
func CombineBinaryMasks(masks [][]uint8, w, h int, mode string) []uint8 {
	total := w * h
	out := make([]uint8, total)
	if total <= 0 || len(masks) == 0 {
		return out
	}
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "intersection" || m == "mask_intersection" {
		for i := 0; i < total; i++ {
			out[i] = 1
		}
		for _, g := range masks {
			if len(g) != total {
				return make([]uint8, total)
			}
			for i := 0; i < total; i++ {
				if g[i] == 0 {
					out[i] = 0
				}
			}
		}
		return out
	}
	// Default: union (bitwise OR).
	for _, g := range masks {
		if len(g) != total {
			continue
		}
		for i, v := range g {
			if v > 0 {
				out[i] = 1
			}
		}
	}
	return out
}

// ExtractBoxesFromBinaryMask converts a combined binary mask into 8-connected components,
// producing tight bounding boxes, per-component Mask PNGs, standard COCO RLEs, and optional heat_stats.
func ExtractBoxesFromBinaryMask(
	mask []uint8,
	w, h int,
	hm *RawHeatmap,
	threshold float64,
	minArea int,
	defaultLabel, sourceModel string,
	sources []string,
	refBoxes []Box,
) ([]Box, [][]byte) {
	if w <= 0 || h <= 0 || len(mask) < w*h {
		return []Box{}, [][]byte{}
	}
	if minArea < 1 {
		minArea = 16
	}
	if strings.TrimSpace(defaultLabel) == "" {
		defaultLabel = "defect"
	}
	if strings.TrimSpace(sourceModel) == "" {
		sourceModel = ModelResultMerge
	}

	var heatGrid []float32
	if hm != nil && hm.Width > 0 && hm.Height > 0 && len(hm.Values) == hm.Width*hm.Height {
		heatGrid = upsampleBilinearFloat32(*hm, w, h)
	}
	scoreDenom := math.Max(threshold*2.0, 1e-6)

	compID := make([]int, w*h)
	dirs := [8][2]int{{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}}
	queue := make([]int, 0, 256)

	type compResult struct {
		box     Box
		pngData []byte
		rank    float64
	}
	results := make([]compResult, 0)

	cid := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			start := y*w + x
			if mask[start] == 0 || compID[start] != 0 {
				continue
			}
			cid++
			compID[start] = cid
			queue = append(queue[:0], start)
			pixels := make([]int, 0, 64)
			minX, minY := x, y
			maxX, maxY := x, y

			for len(queue) > 0 {
				cur := queue[0]
				queue = queue[1:]
				pixels = append(pixels, cur)
				cy, cx := cur/w, cur%w
				if cx < minX {
					minX = cx
				}
				if cx > maxX {
					maxX = cx
				}
				if cy < minY {
					minY = cy
				}
				if cy > maxY {
					maxY = cy
				}
				for _, d := range dirs {
					nx, ny := cx+d[0], cy+d[1]
					if nx < 0 || nx >= w || ny < 0 || ny >= h {
						continue
					}
					nIdx := ny*w + nx
					if mask[nIdx] > 0 && compID[nIdx] == 0 {
						compID[nIdx] = cid
						queue = append(queue, nIdx)
					}
				}
			}

			if len(pixels) < minArea {
				continue
			}
			compMask := make([]uint8, w*h)
			var hMin float32 = math.MaxFloat32
			var hMax float32 = -math.MaxFloat32
			var hSum float64
			for _, p := range pixels {
				compMask[p] = 1
				if heatGrid != nil {
					v := heatGrid[p]
					if v < hMin {
						hMin = v
					}
					if v > hMax {
						hMax = v
					}
					hSum += float64(v)
				}
			}

			b := Box{
				X1:          float64(minX),
				Y1:          float64(minY),
				X2:          float64(maxX + 1),
				Y2:          float64(maxY + 1),
				Label:       defaultLabel,
				Score:       0.8,
				SourceModel: sourceModel,
				Sources:     append([]string(nil), sources...),
				MaskArea:    float64(len(pixels)),
				MaskRLE:     EncodeMaskRLE(compMask, w, h),
			}

			// Inherit label/score from highest-overlapping reference box when available.
			bestOverlap := 0.0
			bestRefScore := -1.0
			for _, rb := range refBoxes {
				ov := boxIntersection(b, rb)
				if ov > bestOverlap || (ov > 0 && ov == bestOverlap && rb.Score > bestRefScore) {
					bestOverlap = ov
					bestRefScore = rb.Score
					if strings.TrimSpace(rb.Label) != "" {
						b.Label = rb.Label
					}
					if rb.Score > 0 {
						b.Score = rb.Score
					}
				}
			}

			rank := b.Score
			if heatGrid != nil && len(pixels) > 0 {
				b.HeatStats = &HeatStats{
					Min:  math.Round(float64(hMin)*10000) / 10000,
					Mean: math.Round((hSum/float64(len(pixels)))*10000) / 10000,
					Max:  math.Round(float64(hMax)*10000) / 10000,
				}
				conf := clampFloat(float64(hMax)/scoreDenom, 0, 1)
				b.Score = math.Round(conf*10000) / 10000
				b.MaskScore = b.Score
				rank = float64(hMax)
			} else {
				b.MaskScore = b.Score
			}

			pngBytes, _ := EncodeBinaryMaskPNG(compMask, w, h)
			results = append(results, compResult{box: b, pngData: pngBytes, rank: rank})
		}
	}

	sort.Slice(results, func(i, j int) bool {
		if results[i].rank != results[j].rank {
			return results[i].rank > results[j].rank
		}
		return results[i].box.MaskArea > results[j].box.MaskArea
	})

	boxes := make([]Box, len(results))
	pngs := make([][]byte, len(results))
	for i, r := range results {
		boxes[i] = r.box
		pngs[i] = r.pngData
	}
	return boxes, pngs
}

// MergeMultiBranchResults merges boxes/masks from multiple parallel branches using the
// configured strategy: mask_union, mask_intersection, nms, wbf, or concat.
func MergeMultiBranchResults(
	branches [][]Box,
	branchNames []string,
	masksDir string,
	hm *RawHeatmap,
	threshold float64,
	imgW, imgH int,
	params map[string]any,
) ([]Box, [][]byte) {
	enabled := ParseEnabledMergeBranches(params, len(branches))
	activeBranches := make([][]Box, 0, len(branches))
	activeNames := make([]string, 0, len(branches))
	allRefBoxes := make([]Box, 0)
	for i, br := range branches {
		if i < len(enabled) && !enabled[i] {
			continue
		}
		name := fmt.Sprintf("branch_%d", i+1)
		if i < len(branchNames) && strings.TrimSpace(branchNames[i]) != "" {
			name = strings.TrimSpace(branchNames[i])
		}
		clean := make([]Box, 0, len(br))
		for _, b := range br {
			if !b.Rejected {
				clean = append(clean, b)
				allRefBoxes = append(allRefBoxes, b)
			}
		}
		activeBranches = append(activeBranches, clean)
		activeNames = append(activeNames, name)
	}
	if len(activeBranches) == 0 {
		return []Box{}, [][]byte{}
	}

	strategy := strings.ToLower(strings.TrimSpace(strParam(params, "strategy", "mask_union")))
	switch strategy {
	case "mask_union", "mask_intersection", "union", "intersection":
		if imgW <= 0 || imgH <= 0 {
			// Infer canvas extent from boxes when image dimensions are unavailable.
			for _, b := range allRefBoxes {
				if int(math.Ceil(b.X2)) > imgW {
					imgW = int(math.Ceil(b.X2))
				}
				if int(math.Ceil(b.Y2)) > imgH {
					imgH = int(math.Ceil(b.Y2))
				}
			}
		}
		if imgW <= 0 || imgH <= 0 {
			return []Box{}, [][]byte{}
		}
		branchMasks := make([][]uint8, len(activeBranches))
		for i, br := range activeBranches {
			branchMasks[i] = UnionBoxesToBinaryMask(br, masksDir, imgW, imgH)
		}
		combineMode := "union"
		if strategy == "mask_intersection" || strategy == "intersection" {
			combineMode = "intersection"
		}
		combined := CombineBinaryMasks(branchMasks, imgW, imgH, combineMode)
		minArea := intParam(params, "min_area", 40)
		defLabel := strParam(params, "default_label", "defect")
		return ExtractBoxesFromBinaryMask(
			combined,
			imgW,
			imgH,
			hm,
			threshold,
			minArea,
			defLabel,
			ModelResultMerge,
			activeNames,
			allRefBoxes,
		)

	case "concat", "triage_merge":
		out := make([]Box, 0, len(allRefBoxes))
		for i, br := range activeBranches {
			for _, b := range br {
				nb := b
				nb.Sources = mergeBoxSources(slices.Clone(nb.Sources), activeNames[i])
				out = append(out, nb)
			}
		}
		isTriage := strategy == "triage_merge" || boolParam(params, "triage_merge", false)
		if iouThr, containThr := resolveTriageDedupThresholds(params, isTriage); iouThr > 0 || containThr > 0 {
			out = DedupTriageBoxes(out, iouThr, containThr)
		}
		return out, make([][]byte, len(out))

	case "wbf":
		iouThr := floatParamVal(params, "iou_threshold", 0.50)
		if iouThr <= 0 || iouThr > 1 {
			iouThr = 0.50
		}
		labelConflict := strings.ToLower(strings.TrimSpace(strParam(params, "label_conflict", "highest_score")))
		out := mergeBoxesWBF(activeBranches, activeNames, iouThr, labelConflict)
		return out, make([][]byte, len(out))

	default: // "nms", "prefer_consensus"
		iouThr := floatParamVal(params, "iou_threshold", 0.50)
		if iouThr <= 0 || iouThr > 1 {
			iouThr = 0.50
		}
		labelConflict := strings.ToLower(strings.TrimSpace(strParam(params, "label_conflict", "highest_score")))
		preferConsensus := strategy == "prefer_consensus" || boolParam(params, "prefer_consensus", false)
		out := mergeBoxesNMS(activeBranches, activeNames, iouThr, labelConflict, preferConsensus)
		return out, make([][]byte, len(out))
	}
}

func boxContainmentIoA(a, b Box) float64 {
	inter := boxIntersection(a, b)
	if inter <= 0 {
		return 0
	}
	minArea := math.Min(boxArea(a), boxArea(b))
	if minArea <= 0 {
		return 0
	}
	return inter / minArea
}

func triageBoxPriority(b Box) int {
	if b.Rejected || b.ReviewStatus == ReviewStatusVLMDropped {
		return 0
	}
	if b.ReviewStatus == ReviewStatusVLMConflict ||
		(b.VLM != nil && !b.VLM.IsDefect && b.ReviewStatus != ReviewStatusNeedsReview && b.VLM.ReviewStatus != ReviewStatusNeedsReview) {
		return 1
	}
	if b.VLM != nil && b.VLM.IsDefect {
		return 3
	}
	return 2
}

// resolveTriageDedupThresholds resolves (iouThr, containThr) for concat / triage_merge.
// Triage merges default to (0.50, 0.80) unless explicitly disabled (iou_threshold <= 0
// with no explicit contain_thr); plain concat only deduplicates when an explicit positive
// threshold is configured.
func resolveTriageDedupThresholds(params map[string]any, isTriage bool) (float64, float64) {
	rawIoU, hasIoU := params["iou_threshold"]
	hasIoU = hasIoU && rawIoU != nil
	rawContain, hasContain := params["contain_thr"]
	hasContain = hasContain && rawContain != nil

	if !isTriage && !hasIoU && !hasContain {
		return 0, 0
	}
	iouThr := 0.0
	if hasIoU {
		iouThr = floatParamVal(params, "iou_threshold", 0)
	} else if isTriage {
		iouThr = 0.50
	}
	containThr := 0.0
	if hasContain {
		containThr = floatParamVal(params, "contain_thr", 0)
	} else if isTriage && iouThr > 0 {
		containThr = 0.80
	}
	if iouThr < 0 {
		iouThr = 0
	}
	if containThr < 0 {
		containThr = 0
	}
	return iouThr, containThr
}

// DedupTriageBoxes performs class-agnostic intra-image NMS (iouThr) and
// high-containment nested-box suppression (containThr) while preserving
// triage branch provenance tags across suppressed duplicates. Rejected or
// VLM-conflict boxes never inject their model/branch provenance onto active
// higher-priority boxes.
func DedupTriageBoxes(boxes []Box, iouThr, containThr float64) []Box {
	if len(boxes) <= 1 || (iouThr <= 0 && containThr <= 0) {
		out := make([]Box, len(boxes))
		copy(out, boxes)
		return out
	}
	ranked := make([]Box, len(boxes))
	for i, b := range boxes {
		nb := b
		nb.Sources = slices.Clone(b.Sources)
		ranked[i] = nb
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		pi, pj := triageBoxPriority(ranked[i]), triageBoxPriority(ranked[j])
		if pi != pj {
			return pi > pj
		}
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		return boxArea(ranked[i]) > boxArea(ranked[j])
	})

	kept := make([]Box, 0, len(ranked))
	for _, cand := range ranked {
		candPrio := triageBoxPriority(cand)
		suppressed := false
		for ki := range kept {
			iouHit := iouThr > 0 && boxIoU(cand, kept[ki]) >= iouThr
			containHit := containThr > 0 && boxContainmentIoA(cand, kept[ki]) >= containThr
			if iouHit || containHit {
				if candPrio >= 2 || triageBoxPriority(kept[ki]) <= 1 {
					for _, src := range cand.Sources {
						kept[ki].Sources = mergeBoxSources(kept[ki].Sources, src)
					}
					if strings.TrimSpace(cand.SourceModel) != "" {
						kept[ki].Sources = mergeBoxSources(kept[ki].Sources, cand.SourceModel)
					}
				}
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cand)
		}
	}
	return kept
}

func mergeBoxesNMS(branches [][]Box, branchNames []string, iouThr float64, labelConflict string, preferConsensus bool) []Box {
	type pooledItem struct {
		box       Box
		branchIdx int
	}
	pooled := make([]pooledItem, 0)
	for i, br := range branches {
		for _, b := range br {
			nb := b
			nb.Sources = mergeBoxSources(nb.Sources, branchNames[i])
			pooled = append(pooled, pooledItem{box: nb, branchIdx: i})
		}
	}
	sort.SliceStable(pooled, func(i, j int) bool {
		if pooled[i].box.Score != pooled[j].box.Score {
			return pooled[i].box.Score > pooled[j].box.Score
		}
		return boxArea(pooled[i].box) > boxArea(pooled[j].box)
	})
	perClass := labelConflict == "keep_all"
	type keptItem struct {
		box       Box
		branchSet map[int]bool
	}
	kept := make([]keptItem, 0, len(pooled))
	for _, item := range pooled {
		suppressed := false
		for ki := range kept {
			if perClass && !strings.EqualFold(kept[ki].box.Label, item.box.Label) {
				continue
			}
			if boxIoU(item.box, kept[ki].box) >= iouThr {
				for _, s := range item.box.Sources {
					kept[ki].box.Sources = mergeBoxSources(kept[ki].box.Sources, s)
				}
				kept[ki].branchSet[item.branchIdx] = true
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, keptItem{
				box:       item.box,
				branchSet: map[int]bool{item.branchIdx: true},
			})
		}
	}
	if preferConsensus && len(kept) > 1 {
		sort.SliceStable(kept, func(i, j int) bool {
			ci := len(kept[i].branchSet) >= 2
			cj := len(kept[j].branchSet) >= 2
			if ci != cj {
				return ci
			}
			if len(kept[i].branchSet) != len(kept[j].branchSet) {
				return len(kept[i].branchSet) > len(kept[j].branchSet)
			}
			return kept[i].box.Score > kept[j].box.Score
		})
	}
	out := make([]Box, len(kept))
	for i := range kept {
		out[i] = kept[i].box
	}
	return out
}

func mergeBoxesWBF(branches [][]Box, branchNames []string, iouThr float64, labelConflict string) []Box {
	type tagged struct {
		box Box
	}
	pooled := make([]tagged, 0)
	for i, br := range branches {
		for _, b := range br {
			nb := b
			nb.Sources = mergeBoxSources(nb.Sources, branchNames[i])
			pooled = append(pooled, tagged{box: nb})
		}
	}
	sort.SliceStable(pooled, func(i, j int) bool {
		return pooled[i].box.Score > pooled[j].box.Score
	})
	perClass := labelConflict == "keep_all"
	type cluster struct {
		members []Box
		fused   Box
	}
	clusters := make([]cluster, 0)
	for _, item := range pooled {
		b := item.box
		bestIdx := -1
		bestIoU := iouThr
		for ci := range clusters {
			if perClass && !strings.EqualFold(clusters[ci].fused.Label, b.Label) {
				continue
			}
			iou := boxIoU(b, clusters[ci].fused)
			if iou >= bestIoU {
				bestIoU = iou
				bestIdx = ci
			}
		}
		if bestIdx < 0 {
			clusters = append(clusters, cluster{members: []Box{b}, fused: b})
			continue
		}
		cl := &clusters[bestIdx]
		cl.members = append(cl.members, b)
		var wSum, x1, y1, x2, y2 float64
		best := cl.members[0]
		sources := append([]string(nil), best.Sources...)
		for _, m := range cl.members {
			w := math.Max(m.Score, 0.01)
			wSum += w
			x1 += m.X1 * w
			y1 += m.Y1 * w
			x2 += m.X2 * w
			y2 += m.Y2 * w
			if m.Score > best.Score {
				best = m
			}
			for _, s := range m.Sources {
				sources = mergeBoxSources(sources, s)
			}
		}
		fused := best
		fused.X1 = math.Round((x1/wSum)*100) / 100
		fused.Y1 = math.Round((y1/wSum)*100) / 100
		fused.X2 = math.Round((x2/wSum)*100) / 100
		fused.Y2 = math.Round((y2/wSum)*100) / 100
		fused.Score = math.Round((wSum/float64(len(branches)))*10000) / 10000
		if fused.Score > 1.0 {
			fused.Score = 1.0
		}
		fused.Sources = sources
		cl.fused = fused
	}
	out := make([]Box, len(clusters))
	for i, cl := range clusters {
		out[i] = cl.fused
	}
	sort.SliceStable(out, func(i, j int) bool {
		return out[i].Score > out[j].Score
	})
	return out
}

func (s *Service) launchResultMergeStep(jobID int64, stepIdx int) {
	s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
		s.runResultMergeStep(ctx, jobID, stepIdx, release)
	})
}

// runResultMergeStep executes a deterministic server-side multi-branch result_merge step
// across all target images (pixel mask union/intersection or NMS/WBF/concat).
func (s *Service) runResultMergeStep(ctx context.Context, jobID int64, stepIdx int, release func()) {
	started := time.Now()
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled || stepIdx >= len(j.Pipeline) {
		return
	}
	step := j.Pipeline[stepIdx]

	if _, err := s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = 'merging', started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx); err != nil {
		s.failJob(jobID, "更新多路汇总任务状态失败："+err.Error(), "")
		return
	}

	if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, step); err != nil {
		s.failJob(jobID, "处理多路汇总分支路由失败："+err.Error(), "")
		return
	}

	var preDone int
	_ = s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index >= $2`, jobID, stepIdx).Scan(&preDone)

	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, width, height, boxes, step_outputs, raw_heatmap_path
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待汇总图片失败："+err.Error(), "")
		return
	}
	type item struct {
		id             int64
		datasetID      int64
		imageID        int64
		w, h           *int
		boxes          []Box
		stepOutputs    map[string]json.RawMessage
		rawHeatmapPath string
	}
	var items []item
	for rows.Next() {
		var it item
		if rows.Scan(&it.id, &it.datasetID, &it.imageID, &it.w, &it.h, &it.boxes, &it.stepOutputs, &it.rawHeatmapPath) == nil {
			items = append(items, it)
		}
	}
	rows.Close()

	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	rawDir := filepath.Join(s.jobDir(jobID), "raw_heatmaps")
	effThr := 0.5
	if j.Calibration != nil {
		if j.Calibration.EffectiveThreshold > 0 {
			effThr = j.Calibration.EffectiveThreshold
		} else if j.Calibration.Threshold > 0 {
			effThr = j.Calibration.Threshold
		}
	}

	srcSteps := step.MergeSourceSteps
	if len(srcSteps) == 0 && stepIdx > 0 {
		srcSteps = []int{stepIdx - 1}
	}
	branchLabels := make([]string, len(srcSteps))
	for bi, srcIdx := range srcSteps {
		lbl := ""
		if bi < len(step.MergeSourceLabels) {
			lbl = strings.TrimSpace(step.MergeSourceLabels[bi])
		}
		if lbl == "" && step.Params != nil {
			if rawMap, ok := step.Params["branch_labels"].(map[string]any); ok {
				if v, exists := rawMap[fmt.Sprintf("boxes_%d", bi+1)]; exists && v != nil {
					lbl = strings.TrimSpace(fmt.Sprint(v))
				}
			} else if rawMap, ok := step.Params["branch_labels"].(map[string]string); ok {
				lbl = strings.TrimSpace(rawMap[fmt.Sprintf("boxes_%d", bi+1)])
			}
		}
		if lbl == "" && srcIdx >= 0 && srcIdx < len(j.Pipeline) {
			if strings.TrimSpace(j.Pipeline[srcIdx].Title) != "" {
				lbl = j.Pipeline[srcIdx].Title
			} else {
				lbl = j.Pipeline[srcIdx].Model
			}
		}
		if lbl == "" {
			lbl = fmt.Sprintf("branch_%d", bi+1)
		}
		branchLabels[bi] = lbl
	}

	enabledMask := ParseEnabledMergeBranches(step.Params, len(srcSteps))
	inputTotal := 0
	outputTotal := 0
	masksGenerated := 0

	for idx, it := range items {
		if ctx.Err() != nil {
			return
		}
		iw, ih := 0, 0
		if it.w != nil {
			iw = *it.w
		}
		if it.h != nil {
			ih = *it.h
		}
		if iw <= 0 || ih <= 0 {
			if rawImg, rerr := s.readDatasetImageBytes(ctx, it.datasetID, it.imageID); rerr == nil {
				if cfg, _, cerr := image.DecodeConfig(bytes.NewReader(rawImg)); cerr == nil && cfg.Width > 0 && cfg.Height > 0 {
					iw, ih = cfg.Width, cfg.Height
				}
			}
		}

		branches := make([][]Box, len(srcSteps))
		branchCounts := make(map[string]int, len(srcSteps))
		nonSkippedCount := 0
		singleNonSkippedIdx := -1
		for bi, srcIdx := range srcSteps {
			if isStepSnapshotSkipped(it.stepOutputs, srcIdx) {
				branches[bi] = nil
				branchCounts[branchLabels[bi]] = 0
				continue
			}
			var bList []Box
			if bs, ok := extractStepBoxes(it.stepOutputs, srcIdx); ok {
				bList = bs
			} else if srcIdx == stepIdx-1 {
				bList = it.boxes
			}
			branches[bi] = bList
			branchCounts[branchLabels[bi]] = len(bList)
			if bi < len(enabledMask) && enabledMask[bi] {
				inputTotal += len(bList)
				nonSkippedCount++
				singleNonSkippedIdx = bi
			}
		}

		var merged []Box
		var pngs [][]byte
		strat := strings.ToLower(strings.TrimSpace(strParam(step.Params, "strategy", "mask_union")))
		isMaskMerge := strat == "mask_union" || strat == "mask_intersection" || strat == "union" || strat == "intersection"
		if nonSkippedCount == 1 && singleNonSkippedIdx >= 0 && (strat == "concat" || strat == "triage_merge" || boolParam(step.Params, "triage_merge", false)) {
			// Single active branch after mutually exclusive if_else routing: preserve boxes
			// (including VLM verdicts, vlm_conflict flags, labels, scores, masks, and heat_stats),
			// attach branch provenance, and apply triage intra-image dedup when enabled.
			srcBoxes := branches[singleNonSkippedIdx]
			merged = make([]Box, len(srcBoxes))
			for bi, sb := range srcBoxes {
				nb := sb
				nb.Sources = mergeBoxSources(slices.Clone(nb.Sources), branchLabels[singleNonSkippedIdx])
				merged[bi] = nb
			}
			isTriage := strat == "triage_merge" || boolParam(step.Params, "triage_merge", false)
			if iouThr, containThr := resolveTriageDedupThresholds(step.Params, isTriage); iouThr > 0 || containThr > 0 {
				merged = DedupTriageBoxes(merged, iouThr, containThr)
			}
			pngs = make([][]byte, len(merged))
		} else {
			var rawHM *RawHeatmap
			if isMaskMerge {
				hmPath := it.rawHeatmapPath
				if step.HeatmapSourceStep != nil && *step.HeatmapSourceStep >= 0 {
					if sp := extractStepRawHeatmap(it.stepOutputs, *step.HeatmapSourceStep); sp != "" {
						hmPath = sp
					}
				}
				if hmPath != "" {
					if rawBytes, rerr := os.ReadFile(filepath.Join(rawDir, path.Base(hmPath))); rerr == nil {
						if decoded, derr := DecodeRawHeatmap(rawBytes); derr == nil {
							rawHM = &decoded
						}
					}
				}
			}
			merged, pngs = MergeMultiBranchResults(branches, branchLabels, masksDir, rawHM, effThr, iw, ih, step.Params)
		}
		for bi := range merged {
			if bi < len(pngs) && len(pngs[bi]) > 0 {
				if os.MkdirAll(masksDir, 0o755) == nil {
					fname := fmt.Sprintf("img_%d_step_%d_box_%d.png", it.id, stepIdx, bi)
					if os.WriteFile(filepath.Join(masksDir, fname), pngs[bi], 0o644) == nil {
						merged[bi].MaskPath = fname
						masksGenerated++
					}
				}
			}
		}
		outputTotal += len(merged)

		stepSnap, _ := json.Marshal(map[string]any{
			"model":         ModelResultMerge,
			"strategy":      strParam(step.Params, "strategy", "mask_union"),
			"boxes":         merged,
			"branch_counts": branchCounts,
		})
		if _, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
			SET status = 'done', last_step_index = $2, error = '', boxes = $3,
				step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
				updated_at = now()
			WHERE id = $1 AND job_id = $6`,
			it.id, stepIdx, merged, strconv.Itoa(stepIdx), stepSnap, jobID); err != nil {
			s.failJob(jobID, "写入多路汇总结果失败："+err.Error(), "")
			return
		}
		s.updateJobProgress(jobID, preDone+idx+1)
	}

	summary := StepSummary{
		StepIndex:      stepIdx,
		Model:          ModelResultMerge,
		Status:         StatusSucceeded,
		InputBoxes:     inputTotal,
		OutputBoxes:    outputTotal,
		MasksGenerated: masksGenerated,
		ElapsedSeconds: time.Since(started).Seconds(),
	}
	release()
	s.advanceStep(context.Background(), jobID, stepIdx, summary)
}
