"""TrainMaster OpenCV 节点标准化运行时工具库与输入输出契约校验器（零 Torch 依赖）。

用户在 AI 流水线的 OpenCV 节点中可通过 `import tm_cv` 使用本模块：
- Context：提供 image_id / rel_path / file_name / domain_group / width / height / role / ok_paths /
  ok_reference_path / state 与便捷读图方法
- 坐标变换助手：roi_crop / resize / warp_affine / warp_perspective / rotate / compose_transforms
  均返回标准 coord_transform（3×3 前向齐次矩阵），使下游 AI 节点的框/点/掩码/热图自动逆映射回原图坐标系
- 视觉标注助手：make_box / boxes_from_mask / boxes_from_contours / read_image / draw_boxes
- 宽容归一化 + 严格结构校验：normalize_opencv_output
"""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import industrial_ops

_MASK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (220, 180, 40),
    (80, 210, 120),
    (90, 120, 240),
    (230, 120, 210),
    (60, 200, 230),
    (160, 230, 80),
)

STANDARD_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "image",
        "boxes",
        "masks",
        "heatmap",
        "points",
        "max_score",
        "box_count",
        "coord_transform",
        "scalars",
    }
)


@dataclass
class Context:
    """OpenCV 节点运行上下文（单批次内 setup() 与 run() 共享 state 字典）。"""

    image_id: Any = None
    width: int = 0
    height: int = 0
    role: str = "target"  # "target" | "ok_sample" | "setup"
    ok_paths: list[str] = field(default_factory=list)
    ok_reference_path: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] | None = None
    rel_path: str = ""
    file_name: str = ""
    domain_group: str = ""

    def read_image(self, path: str) -> Any:
        """读取任意本地路径图片为 BGR uint8 NumPy 数组。"""
        return read_image(path)


def read_image(path: str) -> Any:
    """读取图片文件为标准 OpenCV BGR uint8 数组（兼容中文路径与无 EXIF 旋转）。"""
    import cv2
    import numpy as np

    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError(f"图片文件为空：{path}")
    img = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if img is not None:
        return img
    from PIL import Image

    with Image.open(io.BytesIO(data)) as pil:
        rgb = pil.convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def encode_png_b64(img_array: Any) -> str:
    import cv2

    ok, buf = cv2.imencode(".png", img_array)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_mask_png_b64(encoded: str) -> Any:
    """解码 Base64 PNG 掩码为 uint8 (H, W) 二值数组（0/255）。"""
    import cv2
    import numpy as np

    raw = base64.b64decode(encoded)
    arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError("无法解码输入掩码 PNG")
    return ((arr > 0).astype(np.uint8)) * 255


def decode_mask_rle(rle: Mapping[str, Any]) -> Any:
    """将标准 COCO RLE（支持未压缩 counts 列表、逗号分隔计数或 LEB128 压缩字符串）解码为 uint8 (H, W) 0/255 数组。"""
    import numpy as np

    size = rle.get("size")
    counts = rle.get("counts")
    if isinstance(size, np.ndarray):
        size = size.tolist()
    if not isinstance(size, Sequence) or isinstance(size, (str, bytes)) or len(size) != 2:
        raise ValueError("无效的 mask_rle.size")
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        raise ValueError("无效的 mask_rle 尺寸")

    if isinstance(counts, np.ndarray):
        counts = counts.tolist()
    if isinstance(counts, list):
        runs = [int(x) for x in counts]
    elif isinstance(counts, (str, bytes)):
        if isinstance(counts, str) and "," in counts:
            runs = [int(tok.strip()) for tok in counts.split(",") if tok.strip()]
        else:
            s = counts.encode("ascii") if isinstance(counts, str) else counts
            runs = []
            p = 0
            m = 0
            n = len(s)
            while p < n:
                x = 0
                k = 0
                more = True
                while more:
                    if p >= n:
                        raise ValueError("mask_rle.counts 压缩数据截断")
                    c = s[p] - 48
                    if c < 0:
                        raise ValueError(f"mask_rle.counts 包含非法字节：{s[p]}")
                    x |= (c & 0x1F) << (5 * k)
                    more = bool(c & 0x20)
                    p += 1
                    k += 1
                    if not more and (c & 0x10):
                        x |= -1 << (5 * k)
                if m > 2:
                    x += runs[m - 2]
                if x < 0:
                    raise ValueError(f"mask_rle.counts 解码得到负游程：{x}")
                runs.append(x)
                m += 1
    else:
        raise ValueError("无效的 mask_rle.counts")

    flat = np.zeros(h * w, dtype=np.uint8)
    idx = 0
    val = 0
    for run in runs:
        if run < 0:
            break
        end = min(h * w, idx + run)
        if val == 1 and end > idx:
            flat[idx:end] = 255
        idx = end
        val = 1 - val
    return flat.reshape((w, h)).T


# ---------------------------------------------------------------------------
# Coordinate Transform Helpers (Forward 3x3 Homogeneous Matrix: orig -> output)


def _matrix_to_list(mat: Any) -> list[list[float]]:
    return [[float(mat[r][c]) for c in range(3)] for r in range(3)]


def _as_seq(val: Any) -> Sequence[Any] | None:
    import numpy as np

    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return val
    return None


def identity_transform(width: int, height: int) -> dict[str, Any]:
    return {
        "type": "identity",
        "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "src_size": [int(width), int(height)],
        "dst_size": [int(width), int(height)],
    }


def roi_crop(
    img: Any,
    x1: int | float,
    y1: int | float,
    x2: int | float,
    y2: int | float,
) -> tuple[Any, dict[str, Any]]:
    """按像素坐标裁剪 ROI 区域，并返回 (裁剪后图像, 标准 coord_transform)。"""
    h, w = int(img.shape[0]), int(img.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"roi_crop 输入图像尺寸无效：{(h, w)}")
    ix1 = max(0, min(w - 1, int(round(min(x1, x2)))))
    iy1 = max(0, min(h - 1, int(round(min(y1, y2)))))
    ix2 = max(ix1 + 1, min(w, int(round(max(x1, x2)))))
    iy2 = max(iy1 + 1, min(h, int(round(max(y1, y2)))))
    cropped = img[iy1:iy2, ix1:ix2].copy()
    ch, cw = int(cropped.shape[0]), int(cropped.shape[1])
    tf = {
        "type": "roi",
        "matrix": [
            [1.0, 0.0, float(-ix1)],
            [0.0, 1.0, float(-iy1)],
            [0.0, 0.0, 1.0],
        ],
        "src_size": [w, h],
        "dst_size": [cw, ch],
    }
    return cropped, tf


def resize(
    img: Any,
    width: int,
    height: int,
    *,
    interpolation: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """按目标宽高缩放图像，并返回 (缩放后图像, 标准 coord_transform)。"""
    import cv2

    sh, sw = int(img.shape[0]), int(img.shape[1])
    if sh <= 0 or sw <= 0:
        raise ValueError(f"resize 输入图像尺寸无效：{(sh, sw)}")
    dw = max(1, int(round(width)))
    dh = max(1, int(round(height)))
    interp = (
        interpolation
        if interpolation is not None
        else (cv2.INTER_AREA if (dw < sw or dh < sh) else cv2.INTER_LINEAR)
    )
    out = cv2.resize(img, (dw, dh), interpolation=interp)
    tf = {
        "type": "resize",
        "matrix": [
            [float(dw) / float(sw), 0.0, 0.0],
            [0.0, float(dh) / float(sh), 0.0],
            [0.0, 0.0, 1.0],
        ],
        "src_size": [sw, sh],
        "dst_size": [dw, dh],
    }
    return out, tf


def warp_affine(
    img: Any,
    matrix: Any,
    dsize: tuple[int, int] | None = None,
    *,
    flags: int | None = None,
    border_mode: int | None = None,
    border_value: int | tuple[int, ...] = 0,
) -> tuple[Any, dict[str, Any]]:
    """执行 2×3 仿射变换并返回 (变换后图像, 标准 coord_transform)。"""
    import cv2
    import numpy as np

    sh, sw = int(img.shape[0]), int(img.shape[1])
    if sh <= 0 or sw <= 0:
        raise ValueError(f"warp_affine 输入图像尺寸无效：{(sh, sw)}")
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape == (3, 3):
        if abs(float(m[2, 2])) < 1e-12:
            raise ValueError("warp_affine 3×3 矩阵末行无效（m[2,2] 接近 0）")
        m_norm = m / float(m[2, 2])
        if abs(float(m_norm[2, 0])) > 1e-7 or abs(float(m_norm[2, 1])) > 1e-7:
            raise ValueError(
                "warp_affine 仅支持仿射矩阵（末行须为 [0, 0, 1]）；透视变换请使用 tm_cv.warp_perspective"
            )
        m23 = m_norm[:2, :]
    elif m.shape == (2, 3):
        m23 = m
    else:
        raise ValueError(f"warp_affine 需要 2×3 或 3×3 矩阵，当前形状：{m.shape}")
    dw, dh = (int(dsize[0]), int(dsize[1])) if dsize is not None else (sw, sh)
    dw, dh = max(1, dw), max(1, dh)
    eff_flags = flags if flags is not None else cv2.INTER_LINEAR
    warped = cv2.warpAffine(
        img,
        m23.astype(np.float32),
        (dw, dh),
        flags=eff_flags,
        borderMode=border_mode if border_mode is not None else cv2.BORDER_REPLICATE,
        borderValue=border_value,
    )
    mat3 = np.array(
        [
            [float(m23[0, 0]), float(m23[0, 1]), float(m23[0, 2])],
            [float(m23[1, 0]), float(m23[1, 1]), float(m23[1, 2])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if eff_flags & cv2.WARP_INVERSE_MAP:
        det = float(np.linalg.det(mat3))
        if not math.isfinite(det) or abs(det) < 1e-12:
            raise ValueError("warp_affine 传入了 WARP_INVERSE_MAP，但矩阵奇异无法求逆")
        mat3 = np.linalg.inv(mat3)
    tf = normalize_coord_transform(
        {"type": "affine", "matrix": _matrix_to_list(mat3)}, sw, sh, dw, dh
    )
    return warped, tf


def warp_perspective(
    img: Any,
    matrix: Any,
    dsize: tuple[int, int] | None = None,
    *,
    flags: int | None = None,
    border_mode: int | None = None,
    border_value: int | tuple[int, ...] = 0,
) -> tuple[Any, dict[str, Any]]:
    """执行 3×3 透视单应变换并返回 (变换后图像, 标准 coord_transform)。"""
    import cv2
    import numpy as np

    sh, sw = int(img.shape[0]), int(img.shape[1])
    if sh <= 0 or sw <= 0:
        raise ValueError(f"warp_perspective 输入图像尺寸无效：{(sh, sw)}")
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"warp_perspective 需要 3×3 矩阵，当前形状：{m.shape}")
    dw, dh = (int(dsize[0]), int(dsize[1])) if dsize is not None else (sw, sh)
    dw, dh = max(1, dw), max(1, dh)
    eff_flags = flags if flags is not None else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(
        img,
        m,
        (dw, dh),
        flags=eff_flags,
        borderMode=border_mode if border_mode is not None else cv2.BORDER_REPLICATE,
        borderValue=border_value,
    )
    fwd_m = m
    if eff_flags & cv2.WARP_INVERSE_MAP:
        det = float(np.linalg.det(m))
        if not math.isfinite(det) or abs(det) < 1e-12:
            raise ValueError("warp_perspective 传入了 WARP_INVERSE_MAP，但矩阵奇异无法求逆")
        fwd_m = np.linalg.inv(m)
    tf = normalize_coord_transform(
        {"type": "homography", "matrix": _matrix_to_list(fwd_m)}, sw, sh, dw, dh
    )
    return warped, tf


def rotate(
    img: Any,
    angle_deg: float,
    *,
    center: tuple[float, float] | None = None,
    scale: float = 1.0,
    keep_bounds: bool = False,
    border_value: int | tuple[int, ...] = 0,
) -> tuple[Any, dict[str, Any]]:
    """旋转图像并返回 (旋转后图像, 标准 coord_transform)。"""
    import cv2
    import numpy as np

    sh, sw = int(img.shape[0]), int(img.shape[1])
    if sh <= 0 or sw <= 0:
        raise ValueError(f"rotate 输入图像尺寸无效：{(sh, sw)}")
    cx, cy = center if center is not None else (sw / 2.0, sh / 2.0)
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), float(scale))
    dw, dh = sw, sh
    if keep_bounds:
        # Compute exact bounding box of all 4 rotated image corners so arbitrary center/scale never clips.
        corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [float(sw), 0.0, 1.0],
                [float(sw), float(sh), 1.0],
                [0.0, float(sh), 1.0],
            ],
            dtype=np.float64,
        )
        transformed = corners @ m.T
        min_x = float(np.min(transformed[:, 0]))
        max_x = float(np.max(transformed[:, 0]))
        min_y = float(np.min(transformed[:, 1]))
        max_y = float(np.max(transformed[:, 1]))
        dw = max(1, int(math.ceil(max_x - min_x)))
        dh = max(1, int(math.ceil(max_y - min_y)))
        m[0, 2] -= min_x
        m[1, 2] -= min_y
    return warp_affine(img, m, dsize=(dw, dh), border_value=border_value)


def compose_transforms(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """复合两个顺序坐标变换（先 first 后 second）：M_total = M_second @ M_first。"""
    import numpy as np

    m1 = np.asarray(first["matrix"], dtype=np.float64)
    m2 = np.asarray(second["matrix"], dtype=np.float64)
    mt = m2 @ m1
    if abs(float(mt[2, 2])) > 1e-12:
        mt = mt / float(mt[2, 2])
    src_size = list(first.get("src_size") or [0, 0])
    dst_size = list(second.get("dst_size") or [0, 0])
    return normalize_coord_transform(
        {"type": "homography", "matrix": _matrix_to_list(mt)},
        int(src_size[0]) if len(src_size) == 2 else 0,
        int(src_size[1]) if len(src_size) == 2 else 0,
        int(dst_size[0]) if len(dst_size) == 2 else 0,
        int(dst_size[1]) if len(dst_size) == 2 else 0,
    )


def normalize_coord_transform(
    raw: Any,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> dict[str, Any]:
    """校验并归一化 coord_transform 为标准 3×3 齐次矩阵结构，并验证矩阵可逆。"""
    import numpy as np

    tf_type = "homography"
    mat3: Any = None

    if isinstance(raw, Mapping):
        tf_type = str(raw.get("type") or "").strip().lower() or "homography"
        if "matrix" in raw and raw["matrix"] is not None:
            arr = np.asarray(raw["matrix"], dtype=np.float64)
            if arr.shape == (2, 3):
                mat3 = np.vstack([arr, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
                if tf_type == "homography":
                    tf_type = "affine"
            elif arr.shape == (3, 3):
                mat3 = arr
            else:
                raise ValueError(
                    f"coord_transform.matrix 必须为 2×3 或 3×3 数值矩阵，当前形状：{arr.shape}"
                )
        elif tf_type == "identity":
            mat3 = np.eye(3, dtype=np.float64)
        elif tf_type == "roi":
            offset_seq = _as_seq(raw.get("offset"))
            if offset_seq is not None and len(offset_seq) >= 2:
                ox, oy = float(offset_seq[0]), float(offset_seq[1])
            elif "x1" in raw and "y1" in raw:
                ox, oy = float(raw["x1"]), float(raw["y1"])
            else:
                raise ValueError("coord_transform (roi) 缺少 offset=[x, y] 或 x1/y1 字段")
            sx, sy = 1.0, 1.0
            scale_seq = _as_seq(raw.get("scale"))
            if scale_seq is not None and len(scale_seq) >= 2:
                sx, sy = float(scale_seq[0]), float(scale_seq[1])
            mat3 = np.array(
                [[sx, 0.0, -ox * sx], [0.0, sy, -oy * sy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        elif tf_type == "resize":
            scale_seq = _as_seq(raw.get("scale"))
            if scale_seq is not None and len(scale_seq) >= 2:
                sx, sy = float(scale_seq[0]), float(scale_seq[1])
            elif src_w > 0 and src_h > 0 and dst_w > 0 and dst_h > 0:
                sx, sy = float(dst_w) / float(src_w), float(dst_h) / float(src_h)
            else:
                raise ValueError("coord_transform (resize) 无法确定缩放比例")
            mat3 = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            raise ValueError(
                "coord_transform 缺少有效的 matrix 字段或支持的 type（roi/resize/affine/homography/identity）"
            )
        src_seq = _as_seq(raw.get("src_size"))
        if src_seq is not None and len(src_seq) == 2:
            sw, sh = int(src_seq[0]), int(src_seq[1])
            if sw > 0 and sh > 0:
                src_w, src_h = sw, sh
        dst_seq = _as_seq(raw.get("dst_size"))
        if dst_seq is not None and len(dst_seq) == 2:
            dw, dh = int(dst_seq[0]), int(dst_seq[1])
            if dw > 0 and dh > 0:
                dst_w, dst_h = dw, dh
    else:
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"coord_transform 格式无效：{exc}") from exc
        if arr.shape == (2, 3):
            mat3 = np.vstack([arr, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
            tf_type = "affine"
        elif arr.shape == (3, 3):
            mat3 = arr
            tf_type = "homography"
        else:
            raise ValueError(f"coord_transform 必须为字典或 2×3/3×3 矩阵，当前形状：{arr.shape}")

    if not np.all(np.isfinite(mat3)):
        raise ValueError("coord_transform.matrix 包含 NaN 或 Inf 非法数值")
    det = float(np.linalg.det(mat3))
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("coord_transform.matrix 奇异（行列式接近 0），无法逆映射回原图坐标系")

    return {
        "type": tf_type,
        "matrix": _matrix_to_list(mat3),
        "src_size": [int(src_w), int(src_h)],
        "dst_size": [int(dst_w), int(dst_h)],
    }


# ---------------------------------------------------------------------------
# Box / Mask / Contour Helpers


def make_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "defect",
    score: float = 1.0,
    **extra: Any,
) -> dict[str, Any]:
    """构造标准 TrainMaster 检测框字典。"""
    box: dict[str, Any] = {
        "x1": float(min(x1, x2)),
        "y1": float(min(y1, y2)),
        "x2": float(max(x1, x2)),
        "y2": float(max(y1, y2)),
        "label": str(label or "defect"),
        "score": float(score),
        "source_model": "opencv",
    }
    box.update(extra)
    return box


def boxes_from_mask(
    mask: Any,
    *,
    label: str = "defect",
    min_area: int = 20,
    score_map: Any | None = None,
    max_boxes: int = 50,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """将二值掩码按 8-连通域拆分为标准检测框列表及一一对应的二值掩码列表。"""
    import cv2
    import numpy as np

    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"boxes_from_mask 需要 2D 掩码，当前维度：{arr.ndim}")
    bin_u8 = (arr > 0).astype(np.uint8)
    h, w = int(bin_u8.shape[0]), int(bin_u8.shape[1])
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)

    score_grid = None
    if score_map is not None:
        sm = np.asarray(score_map, dtype=np.float32)
        if sm.ndim == 2 and sm.size > 0:
            score_grid = (
                sm if sm.shape == (h, w) else cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            )

    candidates: list[tuple[float, dict[str, Any], Any]] = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < max(1, int(min_area)):
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        comp_mask = (labels == cid).astype(np.uint8) * 255
        if score_grid is not None:
            sc = float(np.max(score_grid[labels == cid]))
            if not math.isfinite(sc):
                sc = 1.0
        else:
            sc = 1.0
        box = make_box(x, y, x + bw, y + bh, label=label, score=round(sc, 4))
        candidates.append((sc if score_grid is not None else float(area), box, comp_mask))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if max_boxes > 0:
        candidates = candidates[: int(max_boxes)]

    return [c[1] for c in candidates], [c[2] for c in candidates]


def boxes_from_contours(
    contours: Sequence[Any],
    *,
    label: str = "defect",
    min_area: float = 20.0,
    max_boxes: int = 50,
    image_shape: tuple[int, int] | tuple[int, int, int] | None = None,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """将 cv2.findContours 输出的轮廓转为标准检测框列表（传入 image_shape 时同步生成掩码）。"""
    import cv2
    import numpy as np

    h = int(image_shape[0]) if image_shape is not None else 0
    w = int(image_shape[1]) if image_shape is not None else 0
    items: list[tuple[float, dict[str, Any], Any | None]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < float(min_area):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 0 or bh <= 0:
            continue
        m = None
        if h > 0 and w > 0:
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(m, [cnt], -1, 255, thickness=-1)
        box = make_box(x, y, x + bw, y + bh, label=label, score=1.0)
        items.append((area, box, m))

    items.sort(key=lambda it: it[0], reverse=True)
    if max_boxes > 0:
        items = items[: int(max_boxes)]
    boxes = [it[1] for it in items]
    masks = [it[2] for it in items if it[2] is not None]
    return boxes, masks


def get_calibrated_threshold(
    params: Mapping[str, Any] | None,
    ctx: Context | None,
    default: float = 0.5,
) -> float:
    """解析有效异常阈值：优先 params.threshold_override，其次上游 OK 校准阈值 × 倍率，最后回退 default。"""
    p = params or {}
    override = p.get("threshold_override")
    if override is not None and str(override).strip() != "":
        try:
            v = float(override)
            if math.isfinite(v) and v > 0:
                return v
        except (TypeError, ValueError):
            pass

    mult = 1.0
    raw_mult = p.get("threshold_multiplier")
    if raw_mult is not None and str(raw_mult).strip() != "":
        try:
            m = float(raw_mult)
            if math.isfinite(m) and m > 0:
                mult = m
        except (TypeError, ValueError):
            pass

    cal = ctx.calibration if (ctx is not None and isinstance(ctx.calibration, Mapping)) else None
    if cal:
        for key in ("effective_threshold", "threshold"):
            raw_v = cal.get(key)
            if raw_v is not None:
                try:
                    base = float(raw_v)
                    if math.isfinite(base) and base > 0:
                        if key == "effective_threshold":
                            return base * mult
                        return base * mult
                except (TypeError, ValueError):
                    pass

    raw_def = p.get("threshold", default)
    try:
        v = float(raw_def)
        if math.isfinite(v) and v > 0:
            return v * mult
    except (TypeError, ValueError):
        pass
    return float(default) * mult


def extract_heat_cores(
    heatmap: Any,
    width: int,
    height: int,
    *,
    threshold: float,
    ratio: float = 0.80,
    min_core_ratio: float = 0.20,
    peak_window: int = 3,
    min_area: int = 120,
    max_boxes: int = 2,
    label: str = "defect",
    source_model: str = "heat",
) -> tuple[list[dict[str, Any]], list[Any], float]:
    """从原始 float32 异常热图提取局部峰值热核掩码与候选框（兼容 mask 提示框与 heat 分支）。"""
    import numpy as np

    boxes, masks_b64, _, max_score = industrial_ops.extract_boxes_from_raw_heatmap(
        heatmap,
        width,
        height,
        threshold=float(threshold),
        peak_window=int(peak_window or 3),
        box_source="heat",
        heat_ratio=float(ratio),
        min_core_ratio=float(min_core_ratio),
        min_area=int(min_area),
        min_box_frac=0.0,
        max_box_frac=1.0,
        nms_iou=0.0,
        contain_thr=0.0,
        max_boxes=int(max_boxes),
        default_label=label,
        source_model=source_model,
    )
    masks_arr: list[Any] = []
    for mb in masks_b64:
        if mb:
            masks_arr.append(decode_mask_png_b64(mb))
        else:
            masks_arr.append(np.zeros((height, width), dtype=np.uint8))
    return boxes, masks_arr, float(max_score)


def extract_vis_mask(
    heatmap: Any,
    width: int,
    height: int,
    *,
    vis_thr: int = 200,
    min_area: int = 120,
    max_boxes: int = 2,
    label: str = "defect",
    source_model: str = "vis",
) -> tuple[list[dict[str, Any]], list[Any], float]:
    """vis 模式：将原始异常热图 min-max 归一化至 0~255 后按 vis_thr 二值化并提取连通域掩码与框。"""
    return industrial_ops.extract_vis_boxes_from_raw_heatmap(
        heatmap,
        width,
        height,
        vis_thr=int(vis_thr),
        min_area=int(min_area),
        max_boxes=int(max_boxes),
        default_label=label,
        source_model=source_model,
    )


def draw_boxes(
    img: Any,
    boxes: Sequence[Mapping[str, Any]],
    *,
    color: tuple[int, int, int] = (0, 220, 0),
    thickness: int = 2,
) -> Any:
    """在图像副本上绘制标准检测框及标签文本。"""
    import cv2

    canvas = img.copy()
    for b in boxes:
        x1 = int(round(float(b.get("x1", 0))))
        y1 = int(round(float(b.get("y1", 0))))
        x2 = int(round(float(b.get("x2", 0))))
        y2 = int(round(float(b.get("y2", 0))))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        lbl = str(b.get("label", ""))
        sc = b.get("score")
        txt = f"{lbl} {float(sc):.2f}" if isinstance(sc, (int, float)) else lbl
        if txt:
            cv2.putText(
                canvas,
                txt,
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


# ---------------------------------------------------------------------------
# Standardized Output Normalizer & Strict Structural Validator


def _normalize_image_array(arr: Any) -> Any:
    """将用户返回的图像宽容归一化为 uint8 BGR (H, W, 3)，对非法类型/维度/NaN 严格报错。"""
    import cv2
    import numpy as np

    if not isinstance(arr, np.ndarray):
        raise ValueError(f"输出字段 image 必须为 numpy.ndarray，当前类型：{type(arr).__name__}")
    if arr.ndim not in (2, 3):
        raise ValueError(f"输出字段 image 必须为 2D 灰度或 3D 彩色数组，当前维度：{arr.ndim}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"输出字段 image 尺寸无效：{arr.shape}")

    if arr.dtype == np.bool_:
        u8 = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("输出字段 image 包含 NaN 或 Inf 像素值")
        max_v = float(np.max(arr))
        min_v = float(np.min(arr))
        if min_v >= 0.0 and max_v <= 1.0:
            u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    elif arr.dtype == np.uint8:
        u8 = arr
    elif arr.dtype == np.uint16:
        max_v = int(np.max(arr))
        u8 = (arr >> 8).astype(np.uint8) if max_v > 255 else arr.astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.integer):
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"输出字段 image 数据类型不支持：{arr.dtype}")

    if u8.ndim == 2:
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    ch = int(u8.shape[2])
    if ch == 3:
        return np.ascontiguousarray(u8)
    if ch == 1:
        return cv2.cvtColor(u8[:, :, 0], cv2.COLOR_GRAY2BGR)
    if ch == 4:
        return cv2.cvtColor(u8, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"输出字段 image 通道数必须为 1、3 或 4，当前为：{ch}")


def _normalize_single_mask(mask: Any, target_w: int, target_h: int, idx: int) -> Any:
    import cv2
    import numpy as np

    if not isinstance(mask, np.ndarray):
        raise ValueError(
            f"输出字段 masks[{idx}] 必须为 numpy.ndarray，当前类型：{type(mask).__name__}"
        )
    arr = mask
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"输出字段 masks[{idx}] 必须为非空 2D 数组，当前形状：{arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"输出字段 masks[{idx}] 包含 NaN 或 Inf")
    bin_u8 = (arr > 0).astype(np.uint8)
    if bin_u8.shape != (target_h, target_w):
        bin_u8 = cv2.resize(bin_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return bin_u8


def _normalize_single_box(
    raw_box: Any,
    idx: int,
    max_w: int,
    max_h: int,
    default_label: str,
) -> dict[str, Any]:
    seq = _as_seq(raw_box)
    if seq is not None:
        if len(seq) < 4:
            raise ValueError(f"输出字段 boxes[{idx}] 坐标序列至少需要 4 个数值 [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3]))
        label = str(seq[4]) if len(seq) >= 5 and seq[4] else default_label
        score = float(seq[5]) if len(seq) >= 6 and seq[5] is not None else 1.0
        extra: dict[str, Any] = {}
    elif isinstance(raw_box, Mapping):
        xyxy_seq = _as_seq(raw_box.get("xyxy"))
        bbox_seq = _as_seq(raw_box.get("bbox"))
        if all(k in raw_box for k in ("x1", "y1", "x2", "y2")):
            x1 = float(raw_box["x1"])
            y1 = float(raw_box["y1"])
            x2 = float(raw_box["x2"])
            y2 = float(raw_box["y2"])
        elif xyxy_seq is not None and len(xyxy_seq) >= 4:
            x1, y1, x2, y2 = (
                float(xyxy_seq[0]),
                float(xyxy_seq[1]),
                float(xyxy_seq[2]),
                float(xyxy_seq[3]),
            )
        elif bbox_seq is not None and len(bbox_seq) >= 4:
            # COCO [x, y, w, h] shorthand
            bx, by, bw, bh = (
                float(bbox_seq[0]),
                float(bbox_seq[1]),
                float(bbox_seq[2]),
                float(bbox_seq[3]),
            )
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        else:
            raise ValueError(f"输出字段 boxes[{idx}] 缺少标准坐标键 (x1, y1, x2, y2) 或 bbox/xyxy")
        label = str(raw_box.get("label") or default_label or "defect")
        raw_sc = raw_box.get("score")
        score = float(raw_sc) if raw_sc is not None else 1.0
        extra = {}
        for keep_k in (
            "source_model",
            "sources",
            "review_status",
            "rejected",
            "mask_path",
            "mask_rle",
            "mask_area",
            "mask_score",
            "heat_stats",
            "vlm",
        ):
            if keep_k in raw_box and raw_box[keep_k] is not None:
                extra[keep_k] = raw_box[keep_k]
    else:
        raise ValueError(
            f"输出字段 boxes[{idx}] 必须为字典或 [x1, y1, x2, y2] 列表，当前类型：{type(raw_box).__name__}"
        )

    for cname, val in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2), ("score", score)):
        if not math.isfinite(val):
            raise ValueError(f"输出字段 boxes[{idx}].{cname} 不是有效有限数值：{val}")

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    if max_w > 0:
        x1 = max(0.0, min(float(max_w), x1))
        x2 = max(0.0, min(float(max_w), x2))
    if max_h > 0:
        y1 = max(0.0, min(float(max_h), y1))
        y2 = max(0.0, min(float(max_h), y2))

    out = {
        "x1": round(x1, 2),
        "y1": round(y1, 2),
        "x2": round(x2, 2),
        "y2": round(y2, 2),
        "label": label,
        "score": round(score, 4),
        "source_model": str(extra.pop("source_model", "") or "opencv"),
    }
    out.update(extra)
    return out


def _to_json_scalar(val: Any, key: str) -> int | float | str | bool:
    import numpy as np

    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"标量输出字段 {key} 包含非有限浮点值：{val}")
        return fv
    if isinstance(val, str):
        return val
    raise ValueError(
        f"标量输出字段 {key} 必须为 number / text / boolean 类型，当前类型：{type(val).__name__}"
    )


def _render_heatmap_b64(score_map: Any, base_bgr: Any) -> tuple[str, str, list[int], float]:
    import cv2
    import numpy as np

    arr = np.asarray(score_map, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"输出字段 heatmap 必须为非空 2D 数值数组，当前形状：{arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("输出字段 heatmap 包含 NaN 或 Inf")

    h, w = int(base_bgr.shape[0]), int(base_bgr.shape[1])
    max_score = float(np.max(arr))
    min_score = float(np.min(arr))

    resized = arr if arr.shape == (h, w) else cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)
    if min_score >= 0.0 and max_score <= 1.0:
        norm = np.clip(resized, 0.0, 1.0)
    elif max_score > min_score:
        norm = np.clip((resized - min_score) / (max_score - min_score), 0.0, 1.0)
    elif max_score > 0.0:
        norm = np.ones_like(resized, dtype=np.float32)
    else:
        norm = np.zeros_like(resized, dtype=np.float32)

    heat_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    # Emit pure JET pseudocolor PNG matching DINOv2/Anomalib/MuSc for PrelabelCanvas blending.
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heatmap_b64 = encode_png_b64(heat_color)
    raw_b64, raw_shape = industrial_ops.encode_raw_heatmap_b64(arr)
    return heatmap_b64, raw_b64, raw_shape, max_score


def normalize_opencv_output(
    raw_out: Any,
    *,
    orig_bgr: Any,
    input_boxes: list[dict[str, Any]],
    default_label: str = "defect",
    include_output_image: bool = True,
) -> dict[str, Any]:
    """对用户 run() 返回结果执行宽容归一化与严格结构校验，输出标准 TrainMaster Worker 响应字典。"""
    import numpy as np

    orig_h, orig_w = int(orig_bgr.shape[0]), int(orig_bgr.shape[1])
    if raw_out is None:
        raw_out = {}
    if not isinstance(raw_out, Mapping):
        raise ValueError(
            f"OpenCV 脚本的 run() 必须返回字典 (dict)，当前类型：{type(raw_out).__name__}"
        )

    # 1. Optional output image
    out_bgr = orig_bgr
    has_output_image = False
    if "image" in raw_out and raw_out["image"] is not None:
        out_bgr = _normalize_image_array(raw_out["image"])
        has_output_image = True
    out_h, out_w = int(out_bgr.shape[0]), int(out_bgr.shape[1])

    # 2. Optional coord_transform
    coord_transform: dict[str, Any] | None = None
    if "coord_transform" in raw_out and raw_out["coord_transform"] is not None:
        coord_transform = normalize_coord_transform(
            raw_out["coord_transform"], orig_w, orig_h, out_w, out_h
        )

    # 3. Optional heatmap
    heatmap_b64 = ""
    raw_heatmap_b64 = ""
    raw_heatmap_shape: list[int] | None = None
    heatmap_max: float | None = None
    if "heatmap" in raw_out and raw_out["heatmap"] is not None:
        heatmap_b64, raw_heatmap_b64, raw_heatmap_shape, heatmap_max = _render_heatmap_b64(
            raw_out["heatmap"], out_bgr
        )

    # 4. Optional masks (single 2D ndarray, 3D (N, H, W) stack, OR list of 2D ndarrays)
    raw_masks = raw_out.get("masks")
    single_mask_passed = False
    norm_masks: list[Any] = []
    if raw_masks is not None:
        if isinstance(raw_masks, np.ndarray):
            if raw_masks.ndim == 3 and raw_masks.shape[2] != 1:
                for mi in range(int(raw_masks.shape[0])):
                    norm_masks.append(_normalize_single_mask(raw_masks[mi], out_w, out_h, mi))
            else:
                single_mask_passed = True
                norm_masks = [_normalize_single_mask(raw_masks, out_w, out_h, 0)]
        elif isinstance(raw_masks, Sequence) and not isinstance(raw_masks, (str, bytes)):
            for mi, m in enumerate(raw_masks):
                if m is None:
                    norm_masks.append(None)
                else:
                    norm_masks.append(_normalize_single_mask(m, out_w, out_h, mi))
        else:
            raise ValueError(
                f"输出字段 masks 必须为 2D/3D numpy.ndarray 或其列表，当前类型：{type(raw_masks).__name__}"
            )

    # 5. Boxes (explicit OR derived from masks OR pass-through from inputs["boxes"])
    boxes: list[dict[str, Any]] = []
    aligned_masks: list[Any | None] = []
    boxes_passthrough = False
    if "boxes" in raw_out:
        raw_boxes = raw_out["boxes"]
        if raw_boxes is None:
            boxes = []
        else:
            box_seq = _as_seq(raw_boxes)
            if box_seq is None:
                raise ValueError(
                    f"输出字段 boxes 必须为列表或二维坐标数组，当前类型：{type(raw_boxes).__name__}"
                )
            for bi, rb in enumerate(box_seq):
                nb = _normalize_single_box(rb, bi, out_w, out_h, default_label)
                if nb["x2"] > nb["x1"] and nb["y2"] > nb["y1"]:
                    boxes.append(nb)
                    if single_mask_passed and len(box_seq) > 1:
                        # Crop a shared semantic mask per box rather than assigning it only to box 0.
                        cropped_m = np.zeros((out_h, out_w), dtype=np.uint8)
                        ix1 = max(0, min(out_w, int(math.floor(nb["x1"]))))
                        iy1 = max(0, min(out_h, int(math.floor(nb["y1"]))))
                        ix2 = max(ix1, min(out_w, int(math.ceil(nb["x2"]))))
                        iy2 = max(iy1, min(out_h, int(math.ceil(nb["y2"]))))
                        if ix2 > ix1 and iy2 > iy1:
                            cropped_m[iy1:iy2, ix1:ix2] = norm_masks[0][iy1:iy2, ix1:ix2]
                        aligned_masks.append(cropped_m if np.any(cropped_m > 0) else None)
                    elif bi < len(norm_masks):
                        aligned_masks.append(norm_masks[bi])
                    else:
                        aligned_masks.append(None)
    elif norm_masks:
        # User returned masks without boxes -> automatically derive tight boxes!
        if single_mask_passed:
            derived_boxes, derived_masks = boxes_from_mask(
                norm_masks[0],
                label=default_label or "defect",
                min_area=1,
                score_map=raw_out.get("heatmap"),
            )
            boxes = derived_boxes
            aligned_masks = [(m > 0).astype(np.uint8) for m in derived_masks]
        else:
            for _mi, m_bin in enumerate(norm_masks):
                if m_bin is None or not np.any(m_bin > 0):
                    continue
                ys, xs = np.where(m_bin > 0)
                boxes.append(
                    make_box(
                        float(int(xs.min())),
                        float(int(ys.min())),
                        float(int(xs.max()) + 1),
                        float(int(ys.max()) + 1),
                        label=default_label or "defect",
                        score=1.0,
                    )
                )
                aligned_masks.append(m_bin)
    else:
        # Pass-through upstream boxes unchanged in INPUT (orig_w x orig_h) coordinates.
        # Mark boxes_passthrough so the backend never double-inverts them by this step's coord_transform.
        boxes_passthrough = True
        for bi, rb in enumerate(input_boxes or []):
            nb = _normalize_single_box(rb, bi, orig_w, orig_h, default_label)
            if nb["x2"] > nb["x1"] and nb["y2"] > nb["y1"]:
                boxes.append(nb)
                aligned_masks.append(None)

    # Encode per-box masks & overlay when masks exist.
    masks_b64: list[str] = []
    mask_overlay_b64 = ""
    has_any_mask = any(m is not None and bool(np.any(m > 0)) for m in aligned_masks)
    if has_any_mask:
        overlay = out_bgr.copy()
        for bi, box in enumerate(boxes):
            m_bin = aligned_masks[bi] if bi < len(aligned_masks) else None
            if m_bin is None or not np.any(m_bin > 0):
                masks_b64.append("")
                continue
            area = int(np.sum(m_bin > 0))
            box["mask_area"] = float(area)
            box["mask_score"] = round(float(box.get("score", 1.0)), 4)
            box["mask_rle"] = industrial_ops._encode_rle_pure(m_bin)
            masks_b64.append(encode_png_b64(m_bin * 255))
            color = np.array(_MASK_PALETTE_BGR[bi % len(_MASK_PALETTE_BGR)], dtype=np.float32)
            fg = m_bin > 0
            overlay[fg] = (overlay[fg].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)
        mask_overlay_b64 = encode_png_b64(overlay)

    # 6. Optional points (supports list of [x, y] OR NumPy (N, 2) ndarray)
    points: list[list[float]] = []
    if "points" in raw_out and raw_out["points"] is not None:
        raw_pts = raw_out["points"]
        pts_seq = _as_seq(raw_pts)
        if pts_seq is None:
            raise ValueError(
                f"输出字段 points 必须为 [[x, y], ...] 列表或 (N, 2) 数组，当前类型：{type(raw_pts).__name__}"
            )
        for pi, pt in enumerate(pts_seq):
            pt_seq = _as_seq(pt)
            if pt_seq is None or len(pt_seq) < 2:
                raise ValueError(f"输出字段 points[{pi}] 必须为二元坐标 [x, y]")
            px, py = float(pt_seq[0]), float(pt_seq[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                raise ValueError(f"输出字段 points[{pi}] 包含非法数值")
            points.append(
                [
                    round(max(0.0, min(float(out_w), px)), 2),
                    round(max(0.0, min(float(out_h), py)), 2),
                ]
            )

    # 7. max_score
    max_score: float | None = None
    if "max_score" in raw_out and raw_out["max_score"] is not None:
        ms = float(raw_out["max_score"])
        if not math.isfinite(ms):
            raise ValueError(f"输出字段 max_score 不是有效数值：{raw_out['max_score']}")
        max_score = round(ms, 6)
    elif heatmap_max is not None:
        max_score = round(heatmap_max, 6)
    elif boxes:
        max_score = round(max(float(b.get("score", 0.0)) for b in boxes), 6)
    else:
        max_score = 0.0

    # 8. Custom scalars (explicit scalars dict + extra primitive top-level keys)
    scalars: dict[str, int | float | str | bool] = {"box_count": len(boxes)}
    raw_scalars = raw_out.get("scalars")
    if raw_scalars is not None:
        if not isinstance(raw_scalars, Mapping):
            raise ValueError(
                f"输出字段 scalars 必须为字典 (dict)，当前类型：{type(raw_scalars).__name__}"
            )
        for sk, sv in raw_scalars.items():
            key_s = str(sk).strip()
            if not key_s or sv is None:
                continue
            scalars[key_s] = _to_json_scalar(sv, f"scalars.{key_s}")
    for k, v in raw_out.items():
        ks = str(k).strip()
        if not ks or ks in STANDARD_OUTPUT_KEYS or v is None:
            continue
        scalars[ks] = _to_json_scalar(v, ks)

    res: dict[str, Any] = {
        "ok": True,
        "width": out_w,
        "height": out_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "boxes": boxes,
        "box_count": len(boxes),
        "max_score": max_score,
        "scalars": scalars,
    }
    if boxes_passthrough:
        res["boxes_passthrough"] = True
    if points:
        res["points"] = points
    if masks_b64:
        res["masks_b64"] = masks_b64
    if mask_overlay_b64:
        res["mask_overlay_b64"] = mask_overlay_b64
    if heatmap_b64:
        res["heatmap_b64"] = heatmap_b64
    if raw_heatmap_b64:
        res["raw_heatmap_b64"] = raw_heatmap_b64
        if raw_heatmap_shape:
            res["raw_heatmap_shape"] = raw_heatmap_shape
    if coord_transform is not None:
        res["coord_transform"] = coord_transform
    if has_output_image and include_output_image:
        res["output_image_b64"] = encode_png_b64(out_bgr)
    return res
