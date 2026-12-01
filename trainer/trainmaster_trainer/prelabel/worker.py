"""预标注模型子进程执行器：统一 JSON-lines 协议，在各自隔离的 venv 中按需懒加载 5 个本地模型。

协议：
- 启动命令：python -m trainmaster_trainer.prelabel.worker --spec <JSON>
  spec = {
    "model": "dinov2" | "groundingdino" | "sam3" | "locateanything" | "anomalib",
    "models_dir": "/data/prelabel/models",
    "params": {...},
    "ok_paths": ["/tmp/.../ok1.jpg", ...]
  }
- 模型加载（以及异常检测的 OK 记忆库拟合）完成后输出一行：
  {"ready": true, "model": "...", "device": "cuda:0"|"cpu", "fit_ms": 120}
- 之后 stdin 每行读一条请求：
  {"id": 123, "path": "/abs/img.jpg", "boxes": [...]}
- stdout 每行输出一条响应：
  {"id": 123, "ok": true, "width": W, "height": H, "boxes": [...],
   "masks_b64": [...], "heatmap_b64": "...", "max_score": 0.8}
- 读到空行或 EOF 正常退出并释放显存。
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import logging
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import IO, Any

log = logging.getLogger(__name__)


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
        return base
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

    # Render colorized heatmap PNG.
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


# ---------------------------------------------------------------------------
# 1. DINOv2 ViT-S/14 特征记忆库与异常热图候选框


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
        ckpt = models_dir / "dinov2_vits14_pretrain.pth"
        if not ckpt.is_file():
            raise RuntimeError(f"缺少 DINOv2 权重文件：{ckpt}")

        self.img_size = int(params.get("img_size", 518))
        # Ensure multiple of 14 for ViT-S/14 patch grid.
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
        self.ok_sample_count: int = 0
        if ok_paths:
            self.fit_ok(ok_paths)

    def _extract_tokens(self, bgr: Any) -> tuple[Any, int]:
        import cv2
        import numpy as np
        import torch
        import torch.nn.functional as F

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.model.forward_features(tensor)
            # Drop CLS (and optional register) tokens to keep spatial grid.
            grid = self.img_size // 14
            n_patches = grid * grid
            patches = feats[:, -n_patches:, :].squeeze(0)
            patches = F.normalize(patches.float(), dim=-1)
        return patches, grid

    def _build_bank(self, ok_paths: list[str]) -> tuple[Any, int]:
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
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 DINOv2 特征记忆库")
        bank = torch.cat(banks, dim=0)
        # Subsample memory bank if very large to keep kNN search fast on GPU/CPU.
        max_bank = int(self.params.get("max_memory_tokens", 12000))
        if bank.shape[0] > max_bank:
            idx = torch.linspace(0, bank.shape[0] - 1, max_bank).long()
            bank = bank[idx]
        return bank.to(self.device), ok_used

    def fit_ok(self, ok_paths: list[str]) -> int:
        bank, ok_used = self._build_bank(ok_paths)
        self.memory_bank = bank
        self.ok_sample_count = ok_used
        return ok_used

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.ok_sample_count = 0

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        import torch

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        patches, grid = self._extract_tokens(bgr)
        bank = self.memory_bank
        if ok_paths:
            bank, _ = self._build_bank(ok_paths)
        if bank is None:
            raise RuntimeError(
                "DINOv2 尚未构建 OK 正常特征记忆库，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
            )
        with torch.no_grad():
            # Cosine distance to nearest normal patch in memory bank.
            sim = torch.matmul(patches, bank.T)
            max_sim, _ = sim.max(dim=-1)
            dist = (1.0 - max_sim).clamp(0.0, 1.0).reshape(grid, grid).cpu().numpy()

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


# ---------------------------------------------------------------------------
# 2. GroundingDINO 开放词表检测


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
        # Try installed groundingdino package first; patch transformers 5.x compatibility if needed.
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

                pkg_cfg = (
                    Path(groundingdino.__file__).parent / "config" / "GroundingDINO_SwinT_OGC.py"
                )
                cfg_path = pkg_cfg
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
    ) -> dict[str, Any]:
        del ok_paths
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
            post = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_thresh,
                text_threshold=text_thresh,
                target_sizes=[(h, w)],
            )[0]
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
# 3. SAM 3 框 → 像素级 mask（PNG + COCO RLE）+ 外接框收紧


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
        if not ckpt.is_file():
            raise RuntimeError(f"缺少 SAM 3 权重文件：{ckpt}")
        self.ckpt = ckpt
        self.backend = ""
        self.model: Any = None
        self.processor: Any = None

        # Prefer official SAM 3 package per 预标注.md (note exact "cuda" + explicit .to() + bf16 autocast).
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

        # Fallback: Ultralytics SAM predictor when sam3 package is unavailable.
        try:
            from ultralytics import SAM

            self.model = SAM(str(ckpt))
            self.backend = "ultralytics_sam"
        except Exception as exc:
            raise RuntimeError(f"加载 SAM 3 失败：{exc}") from exc

    def infer(
        self,
        path: str,
        input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        del ok_paths
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        if not input_boxes:
            return {"ok": True, "width": w, "height": h, "boxes": [], "masks_b64": []}

        tighten = bool(eff.get("tighten_boxes", True))
        mask_mode = str(eff.get("mask_mode", "largest"))
        conf_thresh = float(eff.get("confidence_threshold", 0.50))

        out_boxes: list[dict[str, Any]] = []
        masks_b64: list[str] = []
        overlay = bgr.copy()

        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        for box in input_boxes:
            x1 = float(box.get("x1", 0))
            y1 = float(box.get("y1", 0))
            x2 = float(box.get("x2", w))
            y2 = float(box.get("y2", h))
            mask_bin: Any = None
            mask_score = float(box.get("score", 1.0))

            if self.backend == "sam3":
                amp_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if self.device.startswith("cuda")
                    else contextlib.nullcontext()
                )
                with torch.no_grad(), amp_ctx:
                    state = self.processor.set_image(pil)
                    cx = ((x1 + x2) / 2.0) / max(w, 1)
                    cy = ((y1 + y2) / 2.0) / max(h, 1)
                    bw = max(1.0, x2 - x1) / max(w, 1)
                    bh = max(1.0, y2 - y1) / max(h, 1)
                    out = self.processor.add_geometric_prompt(
                        box=[cx, cy, bw, bh], label=True, state=state
                    )
                    masks_t = out.get("masks")
                    scores_t = out.get("scores")
                    if masks_t is not None and len(masks_t) > 0:
                        masks_np = masks_t.detach().float().cpu().numpy()
                        if masks_np.ndim == 4:
                            masks_np = masks_np[:, 0]
                        scores_np = (
                            scores_t.detach().float().cpu().numpy().reshape(-1)
                            if scores_t is not None
                            else np.ones(len(masks_np))
                        )
                        if mask_mode == "union":
                            sel = masks_np[scores_np >= conf_thresh]
                            if len(sel) == 0:
                                sel = masks_np[:1]
                            mask_bin = (np.any(sel > 0.5, axis=0)).astype(np.uint8)
                            mask_score = float(np.max(scores_np))
                        elif mask_mode == "best":
                            idx = int(np.argmax(scores_np))
                            mask_bin = (masks_np[idx] > 0.5).astype(np.uint8)
                            mask_score = float(scores_np[idx])
                        else:
                            areas = [int(np.sum(m > 0.5)) for m in masks_np]
                            idx = int(np.argmax(areas))
                            mask_bin = (masks_np[idx] > 0.5).astype(np.uint8)
                            mask_score = float(scores_np[idx])
            else:
                res = self.model.predict(
                    source=bgr, bboxes=[[x1, y1, x2, y2]], device=self.device, verbose=False
                )
                if (
                    res
                    and getattr(res[0], "masks", None) is not None
                    and len(res[0].masks.data) > 0
                ):
                    m = res[0].masks.data[0].detach().cpu().numpy()
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                    mask_bin = (m > 0.5).astype(np.uint8)

            nb = dict(box)
            if mask_bin is not None:
                if mask_bin.shape != (h, w):
                    mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                area = int(np.sum(mask_bin > 0))
                if area > 0:
                    nb["mask_area"] = float(area)
                    nb["mask_score"] = round(mask_score, 4)
                    nb["mask_rle"] = _encode_rle(mask_bin)
                    masks_b64.append(_encode_png_b64(mask_bin * 255))
                    # Paint semi-transparent cyan overlay for playground visualization.
                    overlay[mask_bin > 0] = (
                        overlay[mask_bin > 0].astype(np.float32) * 0.55
                        + np.array([220, 180, 40], dtype=np.float32) * 0.45
                    ).astype(np.uint8)
                    if tighten:
                        ys, xs = np.where(mask_bin > 0)
                        nb["x1"] = float(int(xs.min()))
                        nb["y1"] = float(int(ys.min()))
                        nb["x2"] = float(int(xs.max()) + 1)
                        nb["y2"] = float(int(ys.max()) + 1)
                else:
                    masks_b64.append("")
            else:
                masks_b64.append("")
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
# 4. LocateAnything-3B（独立 venv: transformers==4.57.1）


class LocateAnythingRunner:
    def __init__(
        self,
        models_dir: Path,
        params: dict[str, Any],
        *,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device = _pick_device(device)
        self.params = params
        model_dir = models_dir / "locateanything"
        if not model_dir.is_dir():
            raise RuntimeError(f"缺少 LocateAnything-3B 权重目录：{model_dir}")
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True
        )
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForVision2Seq.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        del ok_paths
        import cv2
        import torch
        from PIL import Image

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        mode = str(eff.get("mode", "detect"))
        categories = eff.get("categories") or []
        if isinstance(categories, str):
            categories = [c.strip() for c in categories.split(",") if c.strip()]
        phrase = str(eff.get("phrase", "")).strip()
        max_boxes = int(eff.get("max_boxes", 30))

        if mode == "ground":
            prompt = (
                f"Locate all instances of: {phrase or 'defect'}. Return bounding boxes in JSON."
            )
        elif mode == "point":
            prompt = f"Point to all instances of: {phrase or ', '.join(categories) or 'defect'}. Return points in JSON."
        else:
            cats = ", ".join(categories) if categories else (phrase or "defect")
            prompt = f"Detect all objects of categories [{cats}] and output bounding boxes as JSON."

        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[pil], return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        trimmed = gen[:, inputs["input_ids"].shape[1] :]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        boxes, points = _parse_locate_output(
            decoded, w, h, default_label=phrase or (categories[0] if categories else "object")
        )
        return {
            "ok": True,
            "width": w,
            "height": h,
            "boxes": boxes[: max(1, max_boxes)],
            "points": points,
        }


def _parse_locate_output(
    text: str, width: int, height: int, *, default_label: str
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """解析 LocateAnything-3B 输出中的 JSON 框/点位（兼容 0–1000 归一化或像素坐标）。"""
    boxes: list[dict[str, Any]] = []
    points: list[list[float]] = []

    # Try JSON array/object extraction first.
    match = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if match:
        with contextlib.suppress(Exception):
            parsed = json.loads(match.group(1))
            items = (
                parsed
                if isinstance(parsed, list)
                else parsed.get("boxes", parsed.get("objects", []))
            )
            for it in items:
                if not isinstance(it, dict):
                    continue
                bbox = it.get("bbox_2d") or it.get("bbox") or it.get("box")
                if isinstance(bbox, list) and len(bbox) == 4:
                    x1, y1, x2, y2 = (float(v) for v in bbox)
                    if max(x1, y1, x2, y2) <= 1.0:
                        x1, x2 = x1 * width, x2 * width
                        y1, y2 = y1 * height, y2 * height
                    elif max(x1, y1, x2, y2) <= 1000.0 and (width > 1000 or height > 1000):
                        x1, x2 = x1 / 1000.0 * width, x2 / 1000.0 * width
                        y1, y2 = y1 / 1000.0 * height, y2 / 1000.0 * height
                    boxes.append(
                        {
                            "x1": round(max(0.0, min(float(width), x1)), 2),
                            "y1": round(max(0.0, min(float(height), y1)), 2),
                            "x2": round(max(0.0, min(float(width), x2)), 2),
                            "y2": round(max(0.0, min(float(height), y2)), 2),
                            "label": str(it.get("label") or it.get("category") or default_label),
                            "score": round(float(it.get("score", 0.9)), 4),
                            "source_model": "locateanything",
                        }
                    )
                pt = it.get("point_2d") or it.get("point")
                if isinstance(pt, list) and len(pt) == 2:
                    px, py = float(pt[0]), float(pt[1])
                    if max(px, py) <= 1.0:
                        px, py = px * width, py * height
                    points.append([round(px, 2), round(py, 2)])
    return boxes, points


# ---------------------------------------------------------------------------
# 5. Anomalib 工业级异常检测（PatchCore / CFA / AnomalyDINO）


class AnomalibRunner:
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
        self.algorithm = str(params.get("algorithm", "patchcore")).lower()
        backbone_dir = models_dir / "dinov2_vitb14_timm"
        if not backbone_dir.is_dir():
            raise RuntimeError(f"缺少 Anomalib 骨干权重目录：{backbone_dir}")

        self.img_size = 518
        # Load local offline ViT-B/14 DINOv2 backbone for PatchCore / AnomalyDINO feature extraction.
        self.model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
            img_size=self.img_size,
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
        self.model.load_state_dict(state, strict=False)
        self.model.eval().to(self.device)
        self.memory_bank: Any = None
        self.ok_sample_count: int = 0
        if ok_paths:
            self.fit_ok(ok_paths)

    def _extract_tokens(self, bgr: Any) -> tuple[Any, int]:
        import cv2
        import numpy as np
        import torch
        import torch.nn.functional as F

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = (
            resized.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)
        ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.model.forward_features(tensor)
            grid = self.img_size // 14
            patches = feats[:, -(grid * grid) :, :].squeeze(0)
            patches = F.normalize(patches.float(), dim=-1)
        return patches, grid

    def _build_bank(self, ok_paths: list[str]) -> tuple[Any, int]:
        import torch

        banks = []
        ok_used = 0
        for p in ok_paths:
            try:
                patches, _ = self._extract_tokens(_read_bgr(p))
                banks.append(patches.cpu())
                ok_used += 1
            except Exception as exc:
                log.warning("Anomalib skipping unreadable OK sample %s: %s", p, exc)
        if not banks:
            raise RuntimeError("没有可用的 OK 正样本图片用于构建 Anomalib 模板")
        bank = torch.cat(banks, dim=0)
        # Coreset subsampling (PatchCore style) for compact memory bank.
        max_bank = int(self.params.get("coreset_size", 15000))
        if bank.shape[0] > max_bank:
            idx = torch.linspace(0, bank.shape[0] - 1, max_bank).long()
            bank = bank[idx]
        return bank.to(self.device), ok_used

    def fit_ok(self, ok_paths: list[str]) -> int:
        bank, ok_used = self._build_bank(ok_paths)
        self.memory_bank = bank
        self.ok_sample_count = ok_used
        return ok_used

    def clear_ok(self) -> None:
        self.memory_bank = None
        self.ok_sample_count = 0

    def infer(
        self,
        path: str,
        _input_boxes: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        import torch

        eff = _merge_params(self.params, params)
        bgr = _read_bgr(path)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        patches, grid = self._extract_tokens(bgr)
        bank = self.memory_bank
        if ok_paths:
            bank, _ = self._build_bank(ok_paths)
        if bank is None:
            raise RuntimeError(
                "Anomalib 模板尚未初始化，请先通过 /memory-bank 上传 OK 正样本或在请求中附带 ok_images_b64"
            )
        with torch.no_grad():
            # k-NN (k=3) PatchCore anomaly score map.
            sim = torch.matmul(patches, bank.T)
            k = min(3, int(bank.shape[0]))
            topk_sim, _ = torch.topk(sim, k=k, dim=-1)
            dist = (1.0 - topk_sim.mean(dim=-1)).clamp(0.0, 1.0).reshape(grid, grid).cpu().numpy()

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
            "boxes": boxes,
            "heatmap_b64": heatmap_b64,
            "max_score": max_score,
        }


def build_runner(spec: dict[str, Any]) -> Any:
    model_key = str(spec.get("model", ""))
    models_dir = Path(str(spec.get("models_dir", "/data/prelabel/models")))
    params = spec.get("params") or {}
    ok_paths = list(spec.get("ok_paths") or [])
    device = spec.get("device")
    if model_key == "dinov2":
        return DINOv2Runner(models_dir, params, ok_paths, device=device)
    if model_key == "groundingdino":
        return GroundingDINORunner(models_dir, params, device=device)
    if model_key == "sam3":
        return SAM3Runner(models_dir, params, device=device)
    if model_key == "locateanything":
        return LocateAnythingRunner(models_dir, params, device=device)
    if model_key == "anomalib":
        return AnomalibRunner(models_dir, params, ok_paths, device=device)
    raise ValueError(f"不支持的本地预标注模型：{model_key}")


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

        try:
            img_path = req["path"]
            input_boxes = req.get("boxes") or []
            req_params = req.get("params")
            req_ok_paths = req.get("ok_paths")
        except Exception as exc:
            return fail(f"推理请求格式无效：{exc}")
        try:
            res = runner.infer(
                img_path,
                input_boxes,
                params=req_params if isinstance(req_params, dict) else None,
                ok_paths=req_ok_paths if isinstance(req_ok_paths, list) else None,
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
