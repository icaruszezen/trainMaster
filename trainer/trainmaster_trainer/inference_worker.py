"""交互式在线推理测试工作线程与隔离热驻留子进程（inference_worker）。

设计要点：
- 独立于 TaskWorker：作为独立守护线程运行，训练 / 评估 / 审图任务运行期间不会阻塞在线推理测试；
  训练节点主动长轮询平台（POST /api/v1/compute/agent/inference/poll），无需开放额外端口，兼容 Docker、
  NAT 内网与 Windows 裸机节点。
- 严格遵循常驻进程不导入 torch 原则：PyTorch / Ultralytics / OpenCV 仅在隔离的子进程
  （python -m trainmaster_trainer.inference_worker --spec <json>）中导入，使用 ULTRALYTICS_SAFE_LOAD=1
  与最小化环境变量（export_env）。
- 模型热驻留与显存自动回收：首次推理加载 .pt 并预热，后续同模型单图推理 <100ms；本地维护轻量权重 LRU 缓存
  （按 sha256 校验，默认保留最近 3 个模型）；空闲满 idle_ttl_seconds（默认 600s）或收到 unload 指令时立即
  关闭子进程回收 GPU 显存。
- 全 YOLO 任务兼容：detect / segment（简化多边形轮廓）/ obb（旋转四顶点与角度）/ pose（关键点）/ classify（Top-K）。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from . import procs
from .backoff import Backoff
from .client import ApiError, Client, TransportError, json_safe
from .environment import _kill, summarize_exception
from .model_export import (
    MAX_DETAIL,
    NMS_TASKS,
    SAFE_LOAD_ENV,
    TRANSFER_TIMEOUT,
    ExportSpec,
    _clean_message,
    _is_out_of_memory,
    _join_detail,
    has_end2end_head,
    has_one2many_head,
    require_safe_load,
    should_use_end2end_inference,
    translate_load_error,
    verify_download,
)
from .review_inference import (
    CLOSE_TIMEOUT,
    MAX_STDERR,
    MIN_STARTUP_TIMEOUT,
    ImageReadError,
    _is_gpu_failure,
    inference_env,
    pick_device,
)

log = logging.getLogger(__name__)

CHILD_MODULE = "trainmaster_trainer.inference_worker"
POLL_PATH = "/api/v1/compute/agent/inference/poll"
POLL_WAIT = 25.0
POLL_TIMEOUT_MARGIN = 15.0
CAPABILITY_RECHECK = 300.0
UNSUPPORTED_RETRY = 300.0
REGISTRATION_POLL = 1.0
STOP_JOIN_TIMEOUT = 10.0
DEFAULT_IDLE_TTL = 600.0
MAX_CACHED_MODELS = 3
MAX_POLYGON_POINTS = 120
MAX_CLASSIFY_TOP_K = 20
MODEL_CACHE_DIR = "inference-models"
REQ_WORK_DIR = "inference-req"


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _round4(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return round(float(v), 4)


def _round2(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return round(float(v), 2)


def _normalize_device_hint(raw: Any) -> str | None:
    s = str(raw or "").strip().lower()
    if not s or s == "auto":
        return None
    if s == "cpu":
        return "cpu"
    if s.isdigit():
        return f"cuda:{int(s)}"
    if s.startswith("cuda:") and s[5:].isdigit():
        return f"cuda:{int(s[5:])}"
    return None


def _resolve_child_cuda_env(
    requested_device: str | None,
    existing_visible: str | None = None,
) -> tuple[str | None, str | None]:
    """根据请求设备计算子进程 (CUDA_VISIBLE_DEVICES, spec_device)，隔离显卡并兼容裸机 CUDA_VISIBLE_DEVICES。"""
    norm = _normalize_device_hint(requested_device)
    if norm is None:
        return None, None
    if norm == "cpu":
        return "", "cpu"
    idx = int(norm.partition(":")[2])
    if existing_visible is not None:
        entries = [e.strip() for e in existing_visible.split(",") if e.strip()]
        if not entries:
            raise WarmProcessError(
                f"当前节点已通过 CUDA_VISIBLE_DEVICES 禁用 GPU，无法使用 {norm}", fatal=True
            )
        if str(idx) in entries:
            return str(idx), "cuda:0"
        if 0 <= idx < len(entries):
            return entries[idx], "cuda:0"
        raise WarmProcessError(
            f"显卡 {norm} 未在当前节点的 CUDA_VISIBLE_DEVICES（{existing_visible}）中启用",
            fatal=True,
        )
    return str(idx), "cuda:0"


# Pillow 原生 Image.open：在导入 ultralytics 之前捕获，避免 Ultralytics 的 patch 在离线环境触发 pi-heif 安装。
_pillow_open: Callable[..., Any] | None = None


def _remember_pillow_open() -> None:
    global _pillow_open
    if _pillow_open is None:
        with contextlib.suppress(Exception):
            from PIL import Image

            _pillow_open = Image.open


def read_image_oriented(path: str) -> Any:
    """按与浏览器 <img>/<canvas> 一致的 EXIF 方向读取图片为 BGR 数组（高 × 宽 × 3，uint8）。"""
    import cv2
    import numpy as np

    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        raise ImageReadError("文件不存在") from None
    except (OSError, ValueError) as exc:
        raise ImageReadError(f"无法打开文件：{_clean_message(exc)}") from None
    if not data:
        raise ImageReadError("文件是空的")
    try:
        # 不传 IMREAD_IGNORE_ORIENTATION，让 OpenCV 与浏览器同样按 EXIF 方向旋转像素。
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as exc:
        print(f"OpenCV cannot decode {path}: {_clean_message(exc)}", file=sys.stderr)
        image = None
    if image is not None:
        return image
    return _read_oriented_with_pillow(data, cv2, np)


def _read_oriented_with_pillow(data: bytes, cv2: Any, np: Any) -> Any:
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        raise ImageReadError("不是 OpenCV 能读取的格式，训练节点也没有安装 Pillow") from None
    opener = _pillow_open or Image.open
    try:
        with opener(io.BytesIO(data)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
    except UnidentifiedImageError:
        raise ImageReadError("文件已损坏，或不是支持的图片格式") from None
    except Exception as exc:
        raise ImageReadError(f"文件已损坏或不完整：{_clean_message(exc)}") from None
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _simplify_polygon(pts: Any, w: int, h: int) -> list[list[float]]:
    """将掩码轮廓点转为紧凑且平滑的像素坐标多边形，点数过高时做轻微 Douglas-Peucker 简化。"""
    if pts is None or len(pts) < 3:
        return []
    arr = pts
    try:
        if len(arr) > MAX_POLYGON_POINTS:
            import cv2
            import numpy as np

            poly_np = np.asarray(arr, dtype=np.float32).reshape(-1, 1, 2)
            peri = float(cv2.arcLength(poly_np, True))
            eps = max(1.0, peri * 0.0025)
            approx = cv2.approxPolyDP(poly_np, eps, True)
            if len(approx) >= 3:
                arr = approx.reshape(-1, 2)
        if len(arr) > MAX_POLYGON_POINTS:
            step = max(1, len(arr) // MAX_POLYGON_POINTS)
            arr = arr[::step]
        out: list[list[float]] = []
        for p in arr:
            x = max(0.0, min(float(w), float(p[0])))
            y = max(0.0, min(float(h), float(p[1])))
            out.append([_round2(x), _round2(y)])
        return out if len(out) >= 3 else []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Child Subprocess (imports torch / ultralytics / cv2 only here)


@dataclass(frozen=True)
class ChildSpec:
    weights: str
    task: str | None = None
    yolo_version: str | None = None
    device: str | None = None

    @classmethod
    def from_json(cls, data: Any) -> ChildSpec:
        if not isinstance(data, dict):
            raise ValueError("spec 应为 JSON 对象")
        weights = data.get("weights")
        if not isinstance(weights, str) or not weights:
            raise ValueError("缺少 weights 路径")
        task = data.get("task")
        yolo_version = data.get("yolo_version")
        device = data.get("device")
        return cls(
            weights=weights,
            task=str(task) if task else None,
            yolo_version=str(yolo_version) if yolo_version else None,
            device=_normalize_device_hint(device),
        )


def _extract_names_list(raw_names: Any) -> tuple[dict[int, str], list[str]]:
    if isinstance(raw_names, (list, tuple)):
        mapping = {i: str(v) for i, v in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        mapping = {}
        for k, v in raw_names.items():
            with contextlib.suppress(TypeError, ValueError):
                mapping[int(k)] = str(v)
    else:
        mapping = {}
    if not mapping:
        return {}, []
    max_id = max(mapping)
    names_list = [mapping.get(i, str(i)) for i in range(max_id + 1)]
    return mapping, names_list


def _resolve_model_imgsz(model: Any) -> list[int]:
    with contextlib.suppress(Exception):
        arg_sz = getattr(getattr(model, "overrides", None), "get", lambda *_: None)("imgsz")
        if isinstance(arg_sz, int) and arg_sz > 0:
            return [arg_sz, arg_sz]
        if isinstance(arg_sz, (list, tuple)) and len(arg_sz) == 2:
            return [int(arg_sz[0]), int(arg_sz[1])]
    return [640, 640]


def _extract_result(
    result: Any,
    *,
    task: str,
    names_map: dict[int, str],
    names_list: list[str],
    w: int,
    h: int,
    max_det: int,
    device: str,
    device_name: str,
    used_end2end: bool,
    imgsz: list[int],
    wall_ms: float,
) -> dict[str, Any]:
    detections: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []
    truncated = False

    if result is not None:
        has_probs_only = (
            getattr(result, "probs", None) is not None
            and getattr(result, "boxes", None) is None
            and getattr(result, "obb", None) is None
        )
        if task == "classify" or has_probs_only:
            probs = getattr(result, "probs", None)
            if probs is not None:
                data_t = getattr(probs, "data", None)
                if data_t is not None:
                    scores = data_t.detach().cpu().tolist()
                    ranked = sorted(enumerate(scores), key=lambda kv: -float(kv[1]))[
                        :MAX_CLASSIFY_TOP_K
                    ]
                    for cid, sc in ranked:
                        classifications.append(
                            {
                                "class_id": int(cid),
                                "label": names_map.get(int(cid), str(cid)),
                                "confidence": _round4(float(sc)),
                            }
                        )
                else:
                    top5 = getattr(probs, "top5", None) or []
                    top5conf = getattr(probs, "top5conf", None)
                    confs = top5conf.detach().cpu().tolist() if top5conf is not None else []
                    for cid, sc in zip(top5, confs, strict=False):
                        classifications.append(
                            {
                                "class_id": int(cid),
                                "label": names_map.get(int(cid), str(cid)),
                                "confidence": _round4(float(sc)),
                            }
                        )
        else:
            obb_data = getattr(result, "obb", None)
            box_data = obb_data if obb_data is not None else getattr(result, "boxes", None)
            masks_obj = getattr(result, "masks", None)
            masks_xy = getattr(masks_obj, "xy", None) if masks_obj is not None else None
            kpts_obj = getattr(result, "keypoints", None)
            kpts_data = getattr(kpts_obj, "data", None) if kpts_obj is not None else None
            kpts_list = kpts_data.detach().cpu().tolist() if kpts_data is not None else None

            if box_data is not None and len(box_data) > 0:
                xyxy_list = box_data.xyxy.detach().cpu().tolist()
                conf_list = box_data.conf.detach().cpu().tolist()
                cls_list = box_data.cls.detach().cpu().tolist()
                obb_corners = (
                    obb_data.xyxyxyxy.detach().cpu().tolist()
                    if obb_data is not None and getattr(obb_data, "xyxyxyxy", None) is not None
                    else None
                )
                obb_angles = (
                    obb_data.xywhr[:, 4].detach().cpu().tolist()
                    if obb_data is not None and getattr(obb_data, "xywhr", None) is not None
                    else None
                )

                for idx, ((x1, y1, x2, y2), sc, cid_raw) in enumerate(
                    zip(xyxy_list, conf_list, cls_list, strict=False)
                ):
                    cid = int(cid_raw)
                    det: dict[str, Any] = {
                        "class_id": cid,
                        "label": names_map.get(cid, str(cid)),
                        "confidence": _round4(float(sc)),
                        "bbox": [
                            _round2(max(0.0, min(float(w), float(x1)))),
                            _round2(max(0.0, min(float(h), float(y1)))),
                            _round2(max(0.0, min(float(w), float(x2)))),
                            _round2(max(0.0, min(float(h), float(y2)))),
                        ],
                    }
                    if obb_corners is not None and idx < len(obb_corners):
                        pts = obb_corners[idx]
                        det["obb"] = [
                            [
                                _round2(max(0.0, min(float(w), float(pt[0])))),
                                _round2(max(0.0, min(float(h), float(pt[1])))),
                            ]
                            for pt in pts
                        ]
                    if obb_angles is not None and idx < len(obb_angles):
                        det["angle"] = _round4(float(obb_angles[idx]))
                    if masks_xy is not None and idx < len(masks_xy):
                        poly = _simplify_polygon(masks_xy[idx], w, h)
                        if poly:
                            det["polygons"] = [poly]
                    if kpts_list is not None and idx < len(kpts_list):
                        raw_kp = kpts_list[idx]
                        kps: list[list[float]] = []
                        for kp in raw_kp:
                            kx = _round2(max(0.0, min(float(w), float(kp[0]))))
                            ky = _round2(max(0.0, min(float(h), float(kp[1]))))
                            kc = _round4(float(kp[2])) if len(kp) >= 3 else 1.0
                            kps.append([kx, ky, kc])
                        if kps:
                            det["keypoints"] = kps
                    detections.append(det)

            detections.sort(key=lambda d: -float(d["confidence"]))
            if len(detections) >= max_det:
                truncated = True
                detections = detections[:max_det]

    speed_raw = getattr(result, "speed", None) if result is not None else None
    pre_ms = (
        _round2(float(speed_raw.get("preprocess", 0.0))) if isinstance(speed_raw, dict) else 0.0
    )
    inf_ms = _round2(float(speed_raw.get("inference", 0.0))) if isinstance(speed_raw, dict) else 0.0
    post_ms = (
        _round2(float(speed_raw.get("postprocess", 0.0))) if isinstance(speed_raw, dict) else 0.0
    )
    total_ms = _round2(max(wall_ms, pre_ms + inf_ms + post_ms))

    return {
        "task": task,
        "device": device,
        "device_name": device_name,
        "cold_start": False,
        "used_end2end": used_end2end,
        "imgsz": imgsz,
        "width": w,
        "height": h,
        "class_names": names_list,
        "detections": detections,
        "classifications": classifications,
        "speed": {
            "preprocess_ms": pre_ms,
            "inference_ms": inf_ms,
            "postprocess_ms": post_ms,
            "total_ms": total_ms,
            "model_load_ms": 0.0,
        },
        "truncated": truncated,
    }


def _run_child(spec_path: Path, out: IO[str] | None = None) -> int:
    """子进程入口：加载模型预热一次后，循环处理 stdin 的 JSON-lines 推理请求。"""
    stream = out if out is not None else sys.stdout

    def emit(payload: dict[str, Any]) -> None:
        stream.write(json.dumps(json_safe(payload), ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()

    try:
        raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec = ChildSpec.from_json(raw_spec)
    except Exception as exc:
        emit({"ok": False, "error": f"无效的推理参数：{exc}"})
        return 1

    try:
        load_started = time.monotonic()
        _remember_pillow_open()
        import numpy as np
        import torch
        import ultralytics

        node_version = str(getattr(ultralytics, "__version__", "")) or "unknown"
        require_safe_load(node_version)
        try:
            model = ultralytics.YOLO(spec.weights, task=spec.task)
        except Exception as exc:
            load_spec = ExportSpec(weights=spec.weights, yolo_version=spec.yolo_version)
            emit(
                {
                    "ok": False,
                    "error": translate_load_error(exc, load_spec, node_version),
                    "detail": summarize_exception(exc, MAX_DETAIL),
                }
            )
            return 1

        task = str(getattr(model, "task", "") or spec.task or "detect")
        device = spec.device or pick_device(torch)
        device_name = "CPU"
        if device.startswith("cuda"):
            try:
                if not torch.cuda.is_available():
                    device = "cpu"
                else:
                    idx = int(device.partition(":")[2] or 0)
                    device_name = str(torch.cuda.get_device_name(idx))
            except Exception as exc:
                emit(
                    {
                        "ok": False,
                        "error": f"初始化显卡 {device} 失败：{_clean_message(exc)}",
                        "detail": summarize_exception(exc, MAX_DETAIL),
                    }
                )
                return 1

        names_map, names_list = _extract_names_list(getattr(model, "names", None))
        default_e2e = should_use_end2end_inference(model) if task in NMS_TASKS else False
        can_e2e = has_end2end_head(model) if task in NMS_TASKS else False
        can_o2m = has_one2many_head(model) if task in NMS_TASKS else False
        default_imgsz = _resolve_model_imgsz(model)

        # Warm up on a small dummy frame so CUDA kernels are ready and device errors surface early.
        # Pass the exact same `nms` key shape as real predict calls so Ultralytics' PREDICTOR_SETUP_KEYS
        # check does not rebuild AutoBackend on the first real image.
        warm_kwargs: dict[str, Any] = {
            "device": device,
            "verbose": False,
            "imgsz": default_imgsz,
        }
        if task in NMS_TASKS:
            warm_kwargs["conf"] = 0.25
            warm_kwargs["iou"] = 0.7
            warm_kwargs["max_det"] = 10
            if can_e2e and can_o2m:
                warm_kwargs["nms"] = not default_e2e
            elif default_e2e:
                warm_kwargs["nms"] = False
        model.predict(source=np.zeros((320, 320, 3), dtype=np.uint8), **warm_kwargs)
        model_load_ms = _round2((time.monotonic() - load_started) * 1000.0)

        emit(
            {
                "ready": True,
                "task": task,
                "device": device,
                "device_name": device_name,
                "names": names_list,
                "default_end2end": default_e2e,
                "model_load_ms": model_load_ms,
            }
        )
    except Exception as exc:
        msg = (
            "显存不足，无法加载该模型，请切换其它空闲显卡或使用 CPU"
            if _is_out_of_memory(exc)
            else f"加载模型失败：{_clean_message(exc)}"
        )
        emit({"ok": False, "error": msg, "detail": summarize_exception(exc, MAX_DETAIL)})
        return 1

    # Main stdin request loop.
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            break
        req_id = ""
        try:
            req = json.loads(line)
            req_id = str(req.get("id") or "")
            img_path = str(req.get("path") or "")
            conf = float(req.get("conf", 0.01))
            iou = float(req.get("iou", 0.7))
            max_det = max(1, min(1000, int(req.get("max_det", 300))))
            postprocess = str(req.get("postprocess") or "auto").strip().lower()
            raw_imgsz = req.get("imgsz")
            if isinstance(raw_imgsz, list) and len(raw_imgsz) == 2:
                imgsz = [int(raw_imgsz[0]), int(raw_imgsz[1])]
            elif isinstance(raw_imgsz, int) and raw_imgsz > 0:
                imgsz = [raw_imgsz, raw_imgsz]
            else:
                imgsz = list(default_imgsz)

            try:
                bgr = read_image_oriented(img_path)
            except ImageReadError as exc:
                emit({"id": req_id, "ok": False, "error": f"无法读取图片：{exc.message}"})
                continue
            except Exception as exc:
                emit({"id": req_id, "ok": False, "error": f"无法读取图片：{_clean_message(exc)}"})
                continue

            h, w = int(bgr.shape[0]), int(bgr.shape[1])

            if task in NMS_TASKS:
                if postprocess == "end2end" and can_e2e:
                    use_e2e = True
                elif postprocess == "nms" and can_o2m:
                    use_e2e = False
                else:
                    use_e2e = default_e2e
            else:
                use_e2e = False

            predict_kwargs: dict[str, Any] = {
                "device": device,
                "imgsz": imgsz,
                "verbose": False,
            }
            if task in NMS_TASKS:
                predict_kwargs["conf"] = conf
                predict_kwargs["iou"] = iou
                predict_kwargs["max_det"] = max_det
                if can_e2e and can_o2m:
                    predict_kwargs["nms"] = not use_e2e
                elif use_e2e:
                    predict_kwargs["nms"] = False

            t0 = time.monotonic()
            results = model.predict(source=bgr, **predict_kwargs)
            wall_ms = (time.monotonic() - t0) * 1000.0
            first = results[0] if results else None

            out_payload = _extract_result(
                first,
                task=task,
                names_map=names_map,
                names_list=names_list,
                w=w,
                h=h,
                max_det=max_det,
                device=device,
                device_name=device_name,
                used_end2end=use_e2e,
                imgsz=imgsz,
                wall_ms=wall_ms,
            )
            emit({"id": req_id, "ok": True, "result": out_payload})
        except Exception as exc:
            if _is_out_of_memory(exc):
                emit(
                    {
                        "id": req_id,
                        "ok": False,
                        "fatal": True,
                        "error": "推理时显存不足（CUDA OOM），请减小输入尺寸或切换空闲显卡",
                        "detail": summarize_exception(exc, MAX_DETAIL),
                    }
                )
                return 1
            if device.startswith("cuda") and _is_gpu_failure(exc):
                emit(
                    {
                        "id": req_id,
                        "ok": False,
                        "fatal": True,
                        "error": f"显卡执行出错（{_clean_message(exc)}），推理进程将自动重建",
                        "detail": summarize_exception(exc, MAX_DETAIL),
                    }
                )
                return 1
            emit(
                {
                    "id": req_id,
                    "ok": False,
                    "error": f"推理执行出错：{_clean_message(exc)}",
                    "detail": traceback.format_exc()[-MAX_DETAIL:],
                }
            )
    return 0


# ---------------------------------------------------------------------------
# Parent Process: Warm Subprocess Wrapper & Model LRU Cache


class WarmProcessError(Exception):
    def __init__(self, message: str, detail: str = "", *, fatal: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.fatal = fatal


class ModelWeightCache:
    """轻量权重 LRU 缓存（state_dir/inference-models/），按 sha256 校验，超限淘汰最旧文件。"""

    def __init__(self, cache_dir: Path, max_models: int = MAX_CACHED_MODELS) -> None:
        self.cache_dir = cache_dir
        self.max_models = max(1, max_models)

    def ensure(
        self,
        *,
        client: Client,
        node_key: str,
        model_id: int,
        sha256: str,
        size_bytes: int,
        download_url: str,
    ) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tag = sha256[:12] if sha256 else "nosha"
        target = self.cache_dir / f"model_{model_id}_{tag}.pt"
        if target.is_file() and self._matches(target, sha256, size_bytes):
            with contextlib.suppress(OSError):
                os.utime(target, None)
            return target

        tmp = self.cache_dir / f".dl_{model_id}_{os.getpid()}_{time.monotonic_ns()}.part"
        try:
            transfer = client.download(
                download_url,
                tmp,
                headers={"X-Node-Key": node_key},
                timeout=TRANSFER_TIMEOUT,
            )
            if sha256:
                verify_download(transfer, size_bytes, sha256)
            tmp.replace(target)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
        self._evict(keep=target)
        return target

    @staticmethod
    def _matches(path: Path, sha256: str, size_bytes: int) -> bool:
        try:
            st = path.stat()
            if size_bytes > 0 and st.st_size != size_bytes:
                return False
            if not sha256:
                return True
            h = hashlib.sha256()
            with path.open("rb") as f:
                while chunk := f.read(1 << 20):
                    h.update(chunk)
            return h.hexdigest().lower() == sha256.lower()
        except OSError:
            return False

    def _evict(self, keep: Path) -> None:
        def _mtime_ns(p: Path) -> int:
            try:
                return p.stat().st_mtime_ns
            except OSError:
                return 0

        entries = sorted(
            (p for p in self.cache_dir.glob("model_*.pt") if p.is_file()),
            key=_mtime_ns,
            reverse=True,
        )
        for old in entries[self.max_models :]:
            if old == keep:
                continue
            with contextlib.suppress(OSError):
                old.unlink()


def _stderr_tail(stderr_file: Any, limit: int = MAX_STDERR) -> str:
    if stderr_file is None:
        return ""
    try:
        stderr_file.flush()
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - limit))
        raw = stderr_file.read(limit)
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace").strip()
        return str(raw).strip()
    except OSError:
        return ""


class WarmInferenceProcess:
    """管理单个热驻留推理子进程的生命周期与 JSON-lines 通信。"""

    def __init__(
        self,
        *,
        model_id: int,
        sha256: str,
        weights_path: Path,
        task: str | None,
        yolo_version: str | None,
        device: str | None,
        state_dir: Path,
        work_dir: Path,
        command: Sequence[str] | None = None,
        image_timeout: float = 120.0,
    ) -> None:
        self.model_id = model_id
        self.sha256 = sha256
        self.requested_device = device
        self.work_dir = work_dir
        self.image_timeout = image_timeout
        self._spec_path = work_dir / f"spec_{model_id}_{time.monotonic_ns()}.json"
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_file: Any = None
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._stdout_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._closed = False

        self.task: str = task or ""
        self.device: str = device or "cpu"
        self.device_name: str = ""
        self.model_load_ms: float = 0.0
        self.loaded_at: float = 0.0
        self.last_used_at: float = 0.0

        work_dir.mkdir(parents=True, exist_ok=True)
        env = inference_env(state_dir)
        cuda_vis, child_dev = _resolve_child_cuda_env(device, env.get("CUDA_VISIBLE_DEVICES"))
        if cuda_vis is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_vis
        spec_obj = {
            "weights": str(weights_path),
            "task": task,
            "yolo_version": yolo_version,
            "device": child_dev if child_dev is not None else device,
        }
        self._spec_path.write_text(json.dumps(spec_obj, ensure_ascii=False), encoding="utf-8")

        cmd = (
            list(command)
            if command is not None
            else [sys.executable, "-m", CHILD_MODULE, "--spec", str(self._spec_path)]
        )
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            env=env,
            **procs.popen_kwargs(),
        )
        procs.attach(self._proc)
        assert self._proc.stdout is not None
        self._stdout_thread = threading.Thread(
            target=self._pump_stdout,
            args=(self._proc.stdout,),
            name=f"inference-stdout-{model_id}",
            daemon=True,
        )
        self._stdout_thread.start()
        try:
            self._wait_ready()
        except Exception:
            self.close()
            raise

    def _pump_stdout(self, stream: Any) -> None:
        try:
            for line in stream:
                self._stdout_queue.put(line)
        except OSError:
            pass
        finally:
            self._stdout_queue.put(None)

    def _next_line(self, timeout: float) -> bytes | None:
        try:
            return self._stdout_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _stderr_snapshot(self) -> str:
        with self._lock:
            return _stderr_tail(self._stderr_file, MAX_STDERR)

    def _wait_ready(self) -> None:
        timeout = max(MIN_STARTUP_TIMEOUT, self.image_timeout)
        line = self._next_line(timeout)
        if line is None:
            detail = self._stderr_snapshot()
            raise WarmProcessError("加载推理模型超时或子进程意外退出", detail, fatal=True)
        try:
            msg = json.loads(line.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            detail = _join_detail(line.decode("utf-8", errors="replace"), self._stderr_snapshot())
            raise WarmProcessError(f"推理进程启动输出异常：{exc}", detail, fatal=True) from exc
        if not msg.get("ready"):
            err = str(msg.get("error") or "加载推理模型失败")
            detail = _join_detail(str(msg.get("detail") or ""), self._stderr_snapshot())
            raise WarmProcessError(err, detail, fatal=True)
        self.task = str(msg.get("task") or self.task or "detect")
        reported_device = str(msg.get("device") or "")
        # Preserve the logical/physical requested GPU (e.g. cuda:2) when isolated via CUDA_VISIBLE_DEVICES.
        if reported_device == "cpu" or not self.requested_device:
            self.device = reported_device or self.device
        else:
            self.device = self.requested_device
        self.device_name = str(msg.get("device_name") or "")
        self.model_load_ms = float(msg.get("model_load_ms") or 0.0)
        now = time.time()
        self.loaded_at = now
        self.last_used_at = now

    @property
    def alive(self) -> bool:
        with self._lock:
            return not self._closed and self._proc is not None and self._proc.poll() is None

    def matches(self, model_id: int, sha256: str, target_device: str | None) -> bool:
        if not self.alive:
            return False
        if self.model_id != model_id:
            return False
        if sha256 and self.sha256 and self.sha256.lower() != sha256.lower():
            return False
        return target_device is None or target_device.lower() == self.device.lower()

    def predict(self, request_payload: dict[str, Any]) -> dict[str, Any]:
        # _io_lock serializes predict requests without blocking close() from killing a hung child.
        with self._io_lock:
            with self._lock:
                if self._closed or self._proc is None or self._proc.poll() is not None:
                    raise WarmProcessError("热驻留推理进程已退出", fatal=True)
                stdin = self._proc.stdin
                if stdin is None:
                    raise WarmProcessError("热驻留推理进程已退出", fatal=True)
            raw = (json.dumps(request_payload, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                stdin.write(raw)
                stdin.flush()
            except OSError as exc:
                raise WarmProcessError(f"写入推理子进程失败：{exc}", fatal=True) from exc

            line = self._next_line(self.image_timeout)
            if line is None:
                detail = self._stderr_snapshot()
                raise WarmProcessError("单图推理超时或子进程意外中断", detail, fatal=True)
            try:
                msg = json.loads(line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raw_text = line.decode("utf-8", errors="replace")
                detail = _join_detail(raw_text, self._stderr_snapshot())
                raise WarmProcessError(f"解析推理结果失败：{exc}", detail, fatal=True) from exc

            with self._lock:
                self.last_used_at = time.time()
            if not msg.get("ok"):
                raise WarmProcessError(
                    str(msg.get("error") or "推理失败"),
                    str(msg.get("detail") or ""),
                    fatal=bool(msg.get("fatal")),
                )
            res = msg.get("result")
            if not isinstance(res, dict):
                raise WarmProcessError("推理进程返回格式异常", fatal=True)
            if self.device != "cpu" and str(res.get("device") or "") != "cpu":
                res["device"] = self.device
            return res

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            self._proc = None
        if proc is not None:
            with contextlib.suppress(OSError):
                if proc.stdin is not None:
                    proc.stdin.close()
            if proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=min(CLOSE_TIMEOUT, 3.0))
            if proc.poll() is None:
                _kill(proc)
        with self._lock:
            stderr_file = self._stderr_file
            self._stderr_file = None
        if stderr_file is not None:
            with contextlib.suppress(OSError):
                stderr_file.close()
        with contextlib.suppress(OSError):
            self._spec_path.unlink()


# ---------------------------------------------------------------------------
# Background Daemon Thread: InferenceWorker


class InferenceWorker:
    """独立后台线程：长轮询平台在线推理测试指令，按需维护热驻留模型并在空闲时自动释放显存。"""

    def __init__(
        self,
        *,
        client: Client,
        node_key: str,
        registration: Any,
        state_dir: Path,
        idle_ttl_seconds: float = DEFAULT_IDLE_TTL,
        image_timeout: float = 120.0,
        device_selector: Callable[[], str | None] | None = None,
        find_spec: Callable[[str], Any] = importlib.util.find_spec,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        child_command: Sequence[str] | None = None,
    ) -> None:
        self.client = client
        self.node_key = node_key
        self.registration = registration
        self.state_dir = state_dir
        self.idle_ttl_seconds = max(30.0, float(idle_ttl_seconds))
        self.image_timeout = max(10.0, float(image_timeout))
        self._device_selector = device_selector
        self._find_spec = find_spec
        self._clock = clock
        self._wall_clock = wall_clock
        self._child_command = list(child_command) if child_command else None

        self._cache = ModelWeightCache(state_dir / MODEL_CACHE_DIR)
        self._work_dir = state_dir / "work" / REQ_WORK_DIR
        self._backoff = Backoff()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._warm: WarmInferenceProcess | None = None
        self._warm_monotonic: float = 0.0
        self._busy = False
        self._caps: dict[str, bool] | None = None
        self._caps_checked_at: float = 0.0
        self._unsupported = False

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None:
                return False
            self._thread = threading.Thread(target=self._run, name="inference-worker", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self._unload_warm(reason="shutdown")

    def join(self, timeout: float = STOP_JOIN_TIMEOUT) -> None:
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        with self._lock:
            busy = self._busy
        thread.join(timeout if busy else min(timeout, 0.3))

    def _check_capabilities(self) -> dict[str, bool]:
        now = self._clock()
        if self._caps is not None and (now - self._caps_checked_at) < CAPABILITY_RECHECK:
            return self._caps
        importlib.invalidate_caches()
        caps = {}
        for mod in ("torch", "ultralytics"):
            try:
                caps[mod] = self._find_spec(mod) is not None
            except (ImportError, ValueError):
                caps[mod] = False
        self._caps = caps
        self._caps_checked_at = now
        return caps

    def _current_warm_state(self) -> dict[str, Any]:
        with self._lock:
            warm = self._warm
            if warm is None or not warm.alive:
                return {"state": "idle"}
            return {
                "state": "ready",
                "model_id": warm.model_id,
                "sha256": warm.sha256,
                "task": warm.task,
                "device": warm.device,
                "device_name": warm.device_name,
                "loaded_at": _utc_iso(warm.loaded_at),
                "last_used_at": _utc_iso(warm.last_used_at),
                "idle_ttl_seconds": int(self.idle_ttl_seconds),
            }

    def _unload_warm(self, *, reason: str) -> bool:
        with self._lock:
            warm = self._warm
            self._warm = None
            self._warm_monotonic = 0.0
        if warm is None:
            return False
        log.info(
            "unloading warm inference model #%s on %s (%s)",
            warm.model_id,
            warm.device,
            reason,
        )
        warm.close()
        return True

    def _maybe_evict_idle(self) -> float | None:
        """若热驻留模型已空闲超时则释放显存；否则返回距超时的剩余秒数（无模型时返回 None）。"""
        with self._lock:
            warm = self._warm
            last_used = self._warm_monotonic
        if warm is None:
            return None
        if not warm.alive:
            self._unload_warm(reason="process_exited")
            return None
        elapsed = self._clock() - last_used
        remaining = self.idle_ttl_seconds - elapsed
        if remaining <= 0:
            self._unload_warm(reason=f"idle_{int(self.idle_ttl_seconds)}s")
            return None
        return remaining

    def _run(self) -> None:
        # Clean leftover temporary request files from an abrupt prior crash.
        shutil.rmtree(self._work_dir, ignore_errors=True)
        log.debug("inference worker started")
        try:
            while not self._stop.is_set():
                epoch = self.registration.wait_registered(REGISTRATION_POLL)
                if epoch is None:
                    self._maybe_evict_idle()
                    continue

                caps = self._check_capabilities()
                if not (caps.get("torch") and caps.get("ultralytics")):
                    self._stop.wait(min(CAPABILITY_RECHECK, 30.0))
                    continue

                rem_idle = self._maybe_evict_idle()
                wait_seconds = POLL_WAIT
                if rem_idle is not None:
                    wait_seconds = max(1.0, min(POLL_WAIT, rem_idle))

                payload = {
                    "node_key": self.node_key,
                    "wait_seconds": round(wait_seconds, 1),
                    "capabilities": caps,
                    "busy": False,
                    "warm_state": self._current_warm_state(),
                }
                try:
                    resp = self.client.post(
                        POLL_PATH,
                        payload,
                        headers={"X-Node-Key": self.node_key},
                        timeout=wait_seconds + POLL_TIMEOUT_MARGIN,
                    )
                except ApiError as exc:
                    if exc.status == 404 and exc.code == "unknown_node":
                        self.registration.registration_lost(epoch)
                        self._stop.wait(1.0)
                        continue
                    if exc.status in (404, 405):
                        if not self._unsupported:
                            log.info(
                                "server does not expose interactive inference endpoint yet (%s)",
                                exc.status,
                            )
                            self._unsupported = True
                        self._stop.wait(UNSUPPORTED_RETRY)
                        continue
                    log.warning("inference poll failed: %s", exc)
                    self._stop.wait(self._backoff.next())
                    continue
                except TransportError as exc:
                    log.warning("inference poll transport error: %s", exc)
                    self._stop.wait(self._backoff.next())
                    continue
                except Exception:
                    log.exception("unexpected error in inference poll")
                    self._stop.wait(self._backoff.next())
                    continue

                self._unsupported = False
                self._backoff.reset()
                cmd = resp.get("command") if isinstance(resp, dict) else None
                if not isinstance(cmd, dict):
                    continue

                self._handle_command(cmd, epoch)
        finally:
            self._unload_warm(reason="worker_exit")
            shutil.rmtree(self._work_dir, ignore_errors=True)

    def _handle_command(self, cmd: dict[str, Any], epoch: int | None = None) -> None:
        kind = str(cmd.get("kind") or "")
        req_id = str(cmd.get("request_id") or "")
        result_url = str(cmd.get("result_url") or "")
        if not req_id or not result_url:
            return

        with self._lock:
            self._busy = True
        try:
            if kind == "unload":
                self._unload_warm(reason="manual_unload")
                self._report_result(
                    result_url, {"ok": True, "warm_state": self._current_warm_state()}, epoch=epoch
                )
                return
            if kind == "infer":
                self._execute_infer(cmd, req_id, result_url, epoch=epoch)
                return
            self._report_result(
                result_url,
                {
                    "ok": False,
                    "error": f"不支持的推理指令类型：{kind}",
                    "warm_state": self._current_warm_state(),
                },
                epoch=epoch,
            )
        finally:
            with self._lock:
                self._busy = False

    def _resolve_device_for_infer(
        self, model_id: int, sha256: str, requested_device: str | None
    ) -> str | None:
        if requested_device is not None:
            return requested_device
        # If the exact model is already warm-loaded, keep using its current device to avoid reload churn.
        with self._lock:
            warm = self._warm
            if warm is not None and warm.matches(model_id, sha256, None):
                return warm.device
        if self._device_selector is not None:
            with contextlib.suppress(Exception):
                picked = _normalize_device_hint(self._device_selector())
                if picked is not None:
                    return picked
        return None

    def _ensure_warm_process(
        self,
        *,
        model_id: int,
        sha256: str,
        weights_path: Path,
        task: str | None,
        yolo_version: str | None,
        target_device: str | None,
    ) -> tuple[WarmInferenceProcess, bool]:
        with self._lock:
            warm = self._warm
            if warm is not None and warm.matches(model_id, sha256, target_device):
                return warm, False

        self._unload_warm(reason="model_or_device_switch")
        proc = WarmInferenceProcess(
            model_id=model_id,
            sha256=sha256,
            weights_path=weights_path,
            task=task,
            yolo_version=yolo_version,
            device=target_device,
            state_dir=self.state_dir,
            work_dir=self._work_dir,
            command=self._child_command,
            image_timeout=self.image_timeout,
        )
        with self._lock:
            if self._stop.is_set():
                proc.close()
                raise WarmProcessError("训练节点正在停止", fatal=True)
            self._warm = proc
            self._warm_monotonic = self._clock()
        return proc, True

    def _execute_infer(
        self, cmd: dict[str, Any], req_id: str, result_url: str, *, epoch: int | None = None
    ) -> None:
        model_info = cmd.get("model") or {}
        options = cmd.get("options") or {}
        image_url = str(cmd.get("image_url") or "")

        model_id = int(model_info.get("id") or 0)
        sha256 = str(model_info.get("sha256") or "")
        size_bytes = int(model_info.get("size_bytes") or 0)
        download_url = str(model_info.get("download_url") or "")
        task = str(model_info.get("task") or "") or None
        yolo_version = str(model_info.get("yolo_version") or "") or None
        requested_device = _normalize_device_hint(options.get("device"))

        img_path: Path | None = None
        try:
            # Fetch the small image first: fails fast if the browser canceled before downloading weights.
            self._work_dir.mkdir(parents=True, exist_ok=True)
            img_path = self._work_dir / f"req_{req_id}.img"
            try:
                self.client.download(
                    image_url,
                    img_path,
                    headers={"X-Node-Key": self.node_key},
                    timeout=60.0,
                )
            except ApiError as exc:
                if exc.status == 404 and exc.code == "unknown_node":
                    if epoch is not None:
                        self.registration.registration_lost(epoch)
                    return
                if exc.status in (404, 409):
                    log.debug(
                        "inference request %s gone (%s), skipping result report", req_id, exc.status
                    )
                    return
                raise

            weights_path = self._cache.ensure(
                client=self.client,
                node_key=self.node_key,
                model_id=model_id,
                sha256=sha256,
                size_bytes=size_bytes,
                download_url=download_url,
            )

            target_device = self._resolve_device_for_infer(model_id, sha256, requested_device)
            proc, cold_start = self._ensure_warm_process(
                model_id=model_id,
                sha256=sha256,
                weights_path=weights_path,
                task=task,
                yolo_version=yolo_version,
                target_device=target_device,
            )

            req_payload = {
                "id": req_id,
                "path": str(img_path),
                "conf": float(options.get("conf", 0.01)),
                "iou": float(options.get("iou", 0.7)),
                "imgsz": options.get("imgsz"),
                "max_det": int(options.get("max_det", 300)),
                "postprocess": str(options.get("postprocess") or "auto"),
            }
            try:
                res = proc.predict(req_payload)
            except WarmProcessError as first_err:
                if not cold_start and first_err.fatal and not self._stop.is_set():
                    # A previously warm child process may have crashed silently; restart once cleanly.
                    self._unload_warm(reason="crash_recovery")
                    proc, cold_start = self._ensure_warm_process(
                        model_id=model_id,
                        sha256=sha256,
                        weights_path=weights_path,
                        task=task,
                        yolo_version=yolo_version,
                        target_device=target_device,
                    )
                    try:
                        res = proc.predict(req_payload)
                    except WarmProcessError as second_err:
                        if second_err.fatal:
                            self._unload_warm(reason="fatal_error")
                        raise
                else:
                    if first_err.fatal:
                        self._unload_warm(reason="fatal_error")
                    raise

            with self._lock:
                self._warm_monotonic = self._clock()
            res["cold_start"] = cold_start
            if isinstance(res.get("speed"), dict):
                res["speed"]["model_load_ms"] = proc.model_load_ms if cold_start else 0.0

            self._report_result(
                result_url,
                {
                    "ok": True,
                    "result": res,
                    "warm_state": self._current_warm_state(),
                },
                epoch=epoch,
            )
        except WarmProcessError as exc:
            self._report_result(
                result_url,
                {
                    "ok": False,
                    "error": exc.message,
                    "detail": exc.detail,
                    "warm_state": self._current_warm_state(),
                },
                epoch=epoch,
            )
        except ApiError as exc:
            if exc.status == 404 and exc.code == "unknown_node":
                if epoch is not None:
                    self.registration.registration_lost(epoch)
                return
            self._report_result(
                result_url,
                {
                    "ok": False,
                    "error": f"拉取模型或图片失败：{exc}",
                    "warm_state": self._current_warm_state(),
                },
                epoch=epoch,
            )
        except Exception as exc:
            log.exception("inference request %s failed unexpectedly", req_id)
            self._report_result(
                result_url,
                {
                    "ok": False,
                    "error": f"推理执行失败：{_clean_message(exc)}",
                    "detail": summarize_exception(exc, MAX_DETAIL),
                    "warm_state": self._current_warm_state(),
                },
                epoch=epoch,
            )
        finally:
            if img_path is not None:
                with contextlib.suppress(OSError):
                    img_path.unlink()

    def _report_result(
        self, result_url: str, body: dict[str, Any], *, epoch: int | None = None
    ) -> None:
        try:
            self.client.post(
                result_url,
                body,
                headers={"X-Node-Key": self.node_key},
                timeout=30.0,
            )
        except ApiError as exc:
            if exc.status == 404 and exc.code == "unknown_node":
                if epoch is not None:
                    self.registration.registration_lost(epoch)
                return
            if exc.status in (404, 409):
                return
            log.warning("reporting inference result failed: %s", exc)
        except TransportError as exc:
            log.warning("reporting inference result transport error: %s", exc)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="trainMaster interactive inference child worker")
    parser.add_argument("--spec", required=True, help="JSON spec file path")
    args = parser.parse_args(argv)
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ[SAFE_LOAD_ENV] = "1"
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

    sys.stdout.flush()
    json_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(
        2, 1
    )  # Redirect fd 1 to stderr so C/Ultralytics prints never corrupt the JSON-lines channel.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return _run_child(Path(args.spec), out=json_out)
    finally:
        with contextlib.suppress(OSError):
            json_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
