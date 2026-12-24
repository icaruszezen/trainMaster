"""统一的 DINOv2 / DINOv3 离线骨干加载器与几何一致性预处理工具。

设计要点：
- 同时兼容目录型 safetensors（如 dinov3-vits16/model.safetensors、dinov2_vitb14_timm/model.safetensors）
  与单文件 .pth（如 dinov2_vits14_pretrain.pth）。
- 显式指定骨干而本地缺少权重时直接报清晰中文错误，禁止静默回退为其它骨干导致口径漂移。
- 统一提供 letterbox（保纵横比灰边填充）与 stretch（直接拉伸）两种前处理，并附带热力图逆映射函数，
  确保窄长条工业工件（3:1 ~ 8:1）的热力图与坐标严格对齐原图。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_PAD_VALUE = 114


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    timm_name: str
    patch_size: int
    default_img_size: int
    candidate_paths: tuple[str, ...]
    label: str


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "dinov2_vits14": BackboneSpec(
        key="dinov2_vits14",
        timm_name="vit_small_patch14_dinov2.lvd142m",
        patch_size=14,
        default_img_size=518,
        candidate_paths=(
            "dinov2_vits14_pretrain.pth",
            "dinov2_vits14_timm/model.safetensors",
            "dinov2-vits14/model.safetensors",
        ),
        label="DINOv2 ViT-S/14",
    ),
    "dinov2_vitb14": BackboneSpec(
        key="dinov2_vitb14",
        timm_name="vit_base_patch14_dinov2.lvd142m",
        patch_size=14,
        default_img_size=518,
        candidate_paths=(
            "dinov2_vitb14_timm/model.safetensors",
            "dinov2_vitb14_timm/pytorch_model.bin",
            "dinov2_vitb14_timm/model.pth",
            "dinov2_vitb14_pretrain.pth",
        ),
        label="DINOv2 ViT-B/14",
    ),
    "dinov3_vits16": BackboneSpec(
        key="dinov3_vits16",
        timm_name="vit_small_patch16_dinov3.lvd1689m",
        patch_size=16,
        default_img_size=512,
        candidate_paths=(
            "dinov3-vits16/model.safetensors",
            "dinov3_vits16_timm/model.safetensors",
            "dinov3-vits16/pytorch_model.bin",
            "dinov3_vits16_timm/pytorch_model.bin",
            "dinov3_vits16_pretrain.pth",
        ),
        label="DINOv3 ViT-S/16",
    ),
    "dinov3_vitb16": BackboneSpec(
        key="dinov3_vitb16",
        timm_name="vit_base_patch16_dinov3.lvd1689m",
        patch_size=16,
        default_img_size=512,
        candidate_paths=(
            "dinov3-vitb16/model.safetensors",
            "dinov3_vitb16_timm/model.safetensors",
            "dinov3-vitb16/pytorch_model.bin",
            "dinov3_vitb16_timm/pytorch_model.bin",
            "dinov3_vitb16_pretrain.pth",
        ),
        label="DINOv3 ViT-B/16",
    ),
}

SUPPORTED_BACKBONES = tuple(BACKBONE_SPECS.keys())


def normalize_backbone_key(raw: str | None, default: str = "dinov2_vits14") -> str:
    key = str(raw or "").strip().lower().replace("-", "_")
    aliases = {
        "dinov2": "dinov2_vits14",
        "dinov2_s": "dinov2_vits14",
        "dinov2_b": "dinov2_vitb14",
        "dinov3": "dinov3_vits16",
        "dinov3_s": "dinov3_vits16",
        "dinov3_b": "dinov3_vitb16",
    }
    key = aliases.get(key, key)
    if not key:
        return default
    if key not in BACKBONE_SPECS:
        raise ValueError(f"不支持的 DINO 骨干 {raw!r}，可选：{', '.join(SUPPORTED_BACKBONES)}")
    return key


def resolve_backbone_weight(models_dir: Path, backbone_key: str) -> tuple[BackboneSpec, Path]:
    """定位骨干本地权重文件（支持 .safetensors 与 .pth），不存在时抛出明确错误。"""
    key = normalize_backbone_key(backbone_key)
    spec = BACKBONE_SPECS[key]
    for rel in spec.candidate_paths:
        cand = models_dir / rel
        if cand.is_file() and cand.stat().st_size > 0:
            return spec, cand
    expected = " 或 ".join(str(models_dir / p) for p in spec.candidate_paths[:2])
    raise RuntimeError(f"缺少 {spec.label} 离线权重文件，请放置到：{expected}")


def load_state_dict_file(weight_path: Path) -> dict[str, Any]:
    """从 .safetensors 或 .pth/.bin 加载权重字典（不依赖联网）。"""
    if weight_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(weight_path))
    else:
        import torch

        state = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        if "state_dict" in state and isinstance(state["state_dict"], Mapping):
            return dict(state["state_dict"])
        if "model" in state and isinstance(state["model"], Mapping):
            return dict(state["model"])
        return dict(state)
    raise RuntimeError(f"权重文件格式无效：{weight_path}")


def _interpolate_pos_embed_if_needed(model: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    """兼容不同分辨率权重中的 pos_embed 尺寸插值（支持带/不带 CLS token）。"""
    import math

    import torch
    import torch.nn.functional as F

    adjusted = dict(state)
    model_state = model.state_dict() if callable(getattr(model, "state_dict", None)) else {}
    if "pos_embed" not in adjusted or "pos_embed" not in model_state:
        return adjusted
    src = adjusted["pos_embed"]
    dst = model_state["pos_embed"]
    src_shape = tuple(getattr(src, "shape", ()))
    dst_shape = tuple(getattr(dst, "shape", ()))
    if (
        src_shape == dst_shape
        or len(src_shape) != 3
        or len(dst_shape) != 3
        or src_shape[2] != dst_shape[2]
    ):
        return adjusted

    def _split_prefix(n_tokens: int) -> tuple[int, int] | None:
        for prefix in (0, 1, 4, 5):
            rem = n_tokens - prefix
            if rem > 0:
                g = int(round(math.isqrt(rem)))
                if g * g == rem:
                    return prefix, g
        return None

    sp = _split_prefix(int(src_shape[1]))
    dp = _split_prefix(int(dst_shape[1]))
    if sp is None or dp is None:
        return adjusted
    src_prefix, sg = sp
    dst_prefix, dg = dp
    dim = int(src_shape[2])
    dst_dtype = getattr(dst, "dtype", None)

    def _cast(t: Any) -> Any:
        if dst_dtype is not None and getattr(t, "dtype", None) != dst_dtype and hasattr(t, "to"):
            return t.to(dtype=dst_dtype)
        return t

    patch_pos = src[:, src_prefix:, :].float().reshape(1, sg, sg, dim).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(dg, dg), mode="bicubic", align_corners=False)
    patch_pos = _cast(patch_pos.permute(0, 2, 3, 1).reshape(1, dg * dg, dim))
    if dst_prefix > 0:
        parts: list[Any] = []
        keep_src = min(src_prefix, dst_prefix)
        if keep_src > 0:
            parts.append(_cast(src[:, :keep_src, :]))
        if dst_prefix > keep_src:
            parts.append(_cast(dst[:, keep_src:dst_prefix, :]))
        parts.append(patch_pos)
        adjusted["pos_embed"] = torch.cat(parts, dim=1)
    else:
        adjusted["pos_embed"] = patch_pos
    return adjusted


def load_dino_backbone(
    models_dir: Path,
    backbone_key: str,
    *,
    img_size: int | None = None,
    device: str = "cpu",
) -> tuple[Any, BackboneSpec, int, Path]:
    """离线加载指定 DINOv2/DINOv3 骨干并返回 (model, spec, resolved_img_size, weight_path)。"""
    import timm

    spec, weight_path = resolve_backbone_weight(models_dir, backbone_key)
    req_size = int(img_size or spec.default_img_size)
    resolved_size = max(spec.patch_size * 8, (req_size // spec.patch_size) * spec.patch_size)
    try:
        model = timm.create_model(
            spec.timm_name,
            pretrained=False,
            num_classes=0,
            img_size=resolved_size,
        )
    except Exception as exc:
        raise RuntimeError(
            f"当前 timm 环境不支持创建骨干 {spec.timm_name}（{spec.label}）：{exc}"
        ) from exc

    state = load_state_dict_file(weight_path)
    adjusted = _interpolate_pos_embed_if_needed(model, state)
    model.load_state_dict(adjusted, strict=False)
    model.eval().to(device)
    return model, spec, resolved_size, weight_path


def letterbox_rgb(
    rgb: Any,
    img_size: int,
    *,
    pad_value: int = DEFAULT_PAD_VALUE,
) -> tuple[Any, dict[str, Any]]:
    """保纵横比缩放并居中灰边填充，返回 (canvas_rgb, geom_meta)。"""
    import cv2
    import numpy as np

    h0, w0 = int(rgb.shape[0]), int(rgb.shape[1])
    if h0 <= 0 or w0 <= 0:
        raise ValueError(f"无效图像尺寸：{w0}x{h0}")
    scale = float(img_size) / float(max(h0, w0))
    nw = max(1, min(img_size, int(round(w0 * scale))))
    nh = max(1, min(img_size, int(round(h0 * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((img_size, img_size, 3), int(pad_value), dtype=np.uint8)
    pad_left = (img_size - nw) // 2
    pad_top = (img_size - nh) // 2
    canvas[pad_top : pad_top + nh, pad_left : pad_left + nw] = resized
    geom = {
        "mode": "letterbox",
        "orig_h": h0,
        "orig_w": w0,
        "img_size": int(img_size),
        "scale": scale,
        "pad_top": int(pad_top),
        "pad_left": int(pad_left),
        "resized_h": int(nh),
        "resized_w": int(nw),
        "pad_value": int(pad_value),
    }
    return canvas, geom


def preprocess_bgr_tensor(
    bgr: Any,
    img_size: int,
    device: str,
    *,
    resize_mode: str = "stretch",
    pad_value: int = DEFAULT_PAD_VALUE,
) -> tuple[Any, dict[str, Any]]:
    """将 BGR 图像转为 ImageNet 归一化张量，返回 (tensor[1,3,H,W], geom_meta)。"""
    import cv2
    import numpy as np
    import torch

    mode = str(resize_mode or "stretch").strip().lower()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = int(rgb.shape[0]), int(rgb.shape[1])
    if mode == "letterbox":
        canvas, geom = letterbox_rgb(rgb, img_size, pad_value=pad_value)
    else:
        canvas = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        geom = {
            "mode": "stretch",
            "orig_h": h0,
            "orig_w": w0,
            "img_size": int(img_size),
        }
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (canvas.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor, geom


def unmap_heatmap_to_orig(grid_map: Any, geom: Mapping[str, Any]) -> Any:
    """将 (grid, grid) 特征异常图按前处理几何信息精确逆映射回原图 (orig_h, orig_w)。"""
    import cv2
    import numpy as np

    h0 = int(geom["orig_h"])
    w0 = int(geom["orig_w"])
    arr = np.asarray(grid_map, dtype=np.float32)
    if str(geom.get("mode", "stretch")) == "letterbox":
        img_size = int(geom["img_size"])
        up = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        y0 = int(geom["pad_top"])
        x0 = int(geom["pad_left"])
        nh = int(geom["resized_h"])
        nw = int(geom["resized_w"])
        cropped = up[y0 : y0 + nh, x0 : x0 + nw]
        return cv2.resize(cropped, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(arr, (w0, h0), interpolation=cv2.INTER_LINEAR)


def letterbox_valid_patch_mask(grid: int, geom: Mapping[str, Any]) -> Any:
    """返回 (grid, grid) 布尔掩码，标记 letterbox 下位于有效图像区域（非灰边）的 patch。"""
    import numpy as np

    mask = np.ones((grid, grid), dtype=bool)
    if str(geom.get("mode", "stretch")) != "letterbox":
        return mask
    img_size = float(geom["img_size"])
    if img_size <= 0 or grid <= 0:
        return mask
    patch_px = img_size / float(grid)
    y0 = float(geom["pad_top"])
    y1 = y0 + float(geom["resized_h"])
    x0 = float(geom["pad_left"])
    x1 = x0 + float(geom["resized_w"])
    centers = (np.arange(grid, dtype=np.float32) + 0.5) * patch_px
    valid_y = (centers >= y0) & (centers <= y1)
    valid_x = (centers >= x0) & (centers <= x1)
    valid = np.outer(valid_y, valid_x)
    if not np.any(valid):
        return mask
    return valid


def extract_patch_tokens(
    model: Any,
    bgr: Any,
    *,
    img_size: int,
    patch_size: int,
    device: str,
    resize_mode: str = "stretch",
    pad_value: int = DEFAULT_PAD_VALUE,
) -> tuple[Any, int, dict[str, Any]]:
    """提取 L2 归一化 patch token 矩阵 (grid*grid, dim)，自动剥离 CLS 与 DINOv3 register token。"""
    import torch
    import torch.nn.functional as F

    tensor, geom = preprocess_bgr_tensor(
        bgr,
        img_size,
        device,
        resize_mode=resize_mode,
        pad_value=pad_value,
    )
    grid = img_size // patch_size
    n_patches = grid * grid
    with torch.no_grad():
        feats = model.forward_features(tensor)
        patches = feats[:, -n_patches:, :].squeeze(0)
        patches = F.normalize(patches.float(), dim=-1)
    return patches, grid, geom
