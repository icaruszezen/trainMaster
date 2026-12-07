"""训练节点预标注任务执行器：
- PrelabelStepTask：执行批量预标注流水线中的一个本地视觉模型步骤
  （DINOv2 / GroundingDINO / SAM 3 / LocateAnything-3B / Anomalib）
- PrelabelInvokeTask：执行单图独立模型调用（API 与前端单图试跑面板）
- PrelabelWeightDownloadTask：有网环境下按模型定义拉取权重到本地 / 共享模型目录
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import procs
from ..client import ApiError, Client
from ..environment import _kill
from ..model_export import (
    PROGRESS_INTERVAL,
    TaskFailed,
    fail_url_of,
    report_failure,
)
from ..review_inference import inference_env
from .registry import (
    MODEL_SPECS,
    check_weights_present,
    probe_capabilities,
    report_capabilities,
    resolve_models_dir,
    resolve_python_for_model,
)

log = logging.getLogger(__name__)

KIND_INVOKE = "prelabel_invoke"
KIND_STEP = "prelabel_step"
KIND_WEIGHT_DOWNLOAD = "prelabel_weight_download"
WORK_DIR_PREFIX = "prelabel-"

CHILD_MODULE = "trainmaster_trainer.prelabel.worker"
DEFAULT_STARTUP_TIMEOUT = 300.0
DEFAULT_IMAGE_TIMEOUT = 300.0
FLUSH_COUNT = 8
FLUSH_INTERVAL = 5.0
# Keep HTTP result batch payloads safely below backend maxPrelabelPayloadBytes (32 MiB).
MAX_FLUSH_BYTES = 12 * 1024 * 1024
_INLINE_SPEC_MAX_BYTES = 8192


def _estimate_item_bytes(item: Mapping[str, Any]) -> int:
    total = 512
    for key in (
        "output_image_b64",
        "heatmap_b64",
        "raw_heatmap_b64",
        "mask_overlay_b64",
        "logs",
        "error",
    ):
        val = item.get(key)
        if isinstance(val, str):
            total += len(val)
    masks = item.get("masks_b64")
    if isinstance(masks, list):
        for m in masks:
            if isinstance(m, str):
                total += len(m)
    boxes = item.get("boxes")
    if isinstance(boxes, list):
        total += len(boxes) * 512
    return total


def resolve_cuda_visible_devices(
    requested_device: str | None,
    existing_visible: str | None = None,
) -> tuple[str | None, str | None]:
    """根据用户请求的逻辑设备（cpu / cuda:N）计算子进程所需的 (CUDA_VISIBLE_DEVICES, spec_device)。"""
    req = (requested_device or "").strip().lower()
    if not req:
        return None, None
    if req == "cpu":
        return "", "cpu"
    idx_str = req.split(":", 1)[1] if req.startswith("cuda:") else req
    if not idx_str.isdigit():
        return None, req
    idx = int(idx_str)
    if existing_visible:
        entries = [e.strip() for e in existing_visible.split(",") if e.strip()]
        if 0 <= idx < len(entries):
            return entries[idx], "cuda:0"
    return str(idx), "cuda:0"


def _download_file(
    client: Client,
    node_key: str,
    url_path: str,
    dest: Path,
    *,
    timeout: float = 120.0,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        client.download(url_path, tmp, headers={"X-Node-Key": node_key}, timeout=timeout)
        tmp.replace(dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _sync_weights_if_needed(
    client: Client,
    node_key: str,
    model_key: str,
    weights_url: str,
    models_dir: Path,
    state_dir: Path,
) -> Path:
    """若本机 models_dir 已具备该模型权重则零拷贝直接使用；否则尝试从平台 HTTP 同步到节点本地缓存目录。"""
    spec = MODEL_SPECS.get(model_key)
    if spec is None:
        return models_dir
    cache_dir = state_dir / "prelabel-models"
    ready, _ = check_weights_present(models_dir, spec)
    if ready and models_dir != cache_dir:
        return models_dir
    if ready and all(
        any((models_dir / rel).exists() for rel in (req.path, *req.alternatives))
        for req in spec.weight_paths
    ):
        return models_dir

    # Remote trainer node fallback: sync weights from platform /weights/{model} endpoint into state_dir/prelabel-models.
    try:
        listing = client.get(weights_url, headers={"X-Node-Key": node_key}, timeout=30.0)
    except Exception as exc:
        log.warning("could not query platform weight listing for %s: %s", model_key, exc)
        return models_dir

    items = listing.get("items") or []
    if not items:
        return models_dir

    for entry in items:
        rel_path = str(entry.get("path", "")).strip()
        expected_size = int(entry.get("size_bytes", 0))
        if not rel_path or ".." in rel_path.split("/"):
            continue
        dst = cache_dir / rel_path
        if dst.is_file() and expected_size > 0 and dst.stat().st_size == expected_size:
            continue
        q = urllib.parse.urlencode({"path": rel_path})
        _download_file(client, node_key, f"{weights_url}/file?{q}", dst, timeout=600.0)
    return cache_dir


class PrelabelWorkerProcess:
    """管理单个预标注模型子进程（按模型自动选择隔离 venv 的 Python 解释器，并按指定显卡隔离）。"""

    def __init__(
        self,
        *,
        model_key: str,
        state_dir: Path,
        device: str | None = None,
        command: Sequence[str] | None = None,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        image_timeout: float = DEFAULT_IMAGE_TIMEOUT,
    ) -> None:
        self.model_key = model_key
        self.state_dir = state_dir
        self.device = device
        self.command = (
            list(command)
            if command is not None
            else [resolve_python_for_model(model_key), "-m", CHILD_MODULE]
        )
        self.startup_timeout = startup_timeout
        self.image_timeout = image_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._spec_file: Path | None = None
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._cancelled = False
        self._messages: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stderr_chunks: list[bytes] = []

    @property
    def alive(self) -> bool:
        with self._lock:
            proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is not None:
            _kill(proc)

    def stderr_tail(self) -> str:
        raw = b"".join(self._stderr_chunks)[-8192:]
        return raw.decode("utf-8", "replace").strip()

    def _cleanup_spec_file(self) -> None:
        sf = self._spec_file
        self._spec_file = None
        if sf is not None:
            with contextlib.suppress(OSError):
                sf.unlink()

    def start(self, spec: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._cancelled:
                raise RuntimeError("任务已取消")
            env = inference_env(self.state_dir)
            # Apply explicit GPU / CPU isolation via CUDA_VISIBLE_DEVICES.
            cuda_vis, child_dev = resolve_cuda_visible_devices(
                self.device, env.get("CUDA_VISIBLE_DEVICES")
            )
            if cuda_vis is not None:
                env["CUDA_VISIBLE_DEVICES"] = cuda_vis
            run_spec = dict(spec)
            if child_dev is not None:
                run_spec["device"] = child_dev
            # Ensure trainmaster_trainer package is importable even from an isolated venv.
            pkg_root = str(Path(__file__).resolve().parents[2])
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
            spec_json = json.dumps(run_spec, ensure_ascii=False)
            if len(spec_json.encode("utf-8")) > _INLINE_SPEC_MAX_BYTES:
                tmp_dir = self.state_dir / "work"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    prefix="prelabel-spec-", suffix=".json", dir=tmp_dir
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(spec_json)
                except Exception:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    raise
                self._spec_file = Path(tmp_name)
                cli_args = [*self.command, "--spec-file", tmp_name]
            else:
                cli_args = [*self.command, "--spec", spec_json]
            self._proc = subprocess.Popen(
                cli_args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **procs.popen_kwargs(),
            )
            procs.attach(self._proc)
            proc = self._proc

        assert proc.stdout is not None and proc.stderr is not None
        threading.Thread(target=self._read_stdout, args=(proc.stdout,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(proc.stderr,), daemon=True).start()

        try:
            kind, payload = self._messages.get(timeout=self.startup_timeout)
        except queue.Empty:
            self.cancel()
            self._cleanup_spec_file()
            raise RuntimeError(
                f"加载模型 {self.model_key} 超时（{int(self.startup_timeout)} 秒）"
            ) from None
        if kind != "msg":
            self._cleanup_spec_file()
            raise RuntimeError(f"预标注子进程异常退出：{self.stderr_tail() or '无输出'}")
        if payload.get("ready") is not True:
            self._cleanup_spec_file()
            err = str(payload.get("error") or "模型启动失败")
            detail = str(payload.get("detail") or self.stderr_tail() or "").strip() or None
            raise TaskFailed(err, detail=detail, retryable=False)
        return payload

    def _roundtrip(self, req: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        with self._io_lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                raise RuntimeError(f"预标注子进程未运行：{self.stderr_tail() or '进程已退出'}")
            line = json.dumps(req, ensure_ascii=False) + "\n"
            try:
                proc.stdin.write(line.encode("utf-8"))
                proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(f"写入预标注子进程失败：{exc}") from exc
            try:
                kind, payload = self._messages.get(timeout=timeout)
            except queue.Empty:
                self.cancel()
                raise RuntimeError(f"预标注子进程响应超时（{int(timeout)} 秒）") from None
            if kind != "msg":
                raise RuntimeError(f"预标注子进程崩溃：{self.stderr_tail() or '进程意外退出'}")
            return payload

    def infer(
        self,
        item_id: Any,
        path: str,
        boxes: list[dict[str, Any]] | None = None,
        *,
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
        ok_reference_path: str | None = None,
        mask_paths: list[str] | None = None,
        heatmap_path: str | None = None,
        input_coord_transform: Mapping[str, Any] | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"id": item_id, "path": path, "boxes": boxes or []}
        if points:
            req["points"] = points
        if params:
            req["params"] = params
        if ok_paths:
            req["ok_paths"] = ok_paths
        if ok_reference_path:
            req["ok_reference_path"] = ok_reference_path
        if mask_paths:
            req["mask_paths"] = mask_paths
        if heatmap_path:
            req["heatmap_path"] = heatmap_path
        if input_coord_transform is not None:
            req["input_coord_transform"] = dict(input_coord_transform)
        if role:
            req["role"] = role
        return self._roundtrip(req, timeout=self.image_timeout)

    def infer_batch(
        self,
        items: list[dict[str, Any]],
        *,
        params: dict[str, Any] | None = None,
        item_id: Any = "infer_batch",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"cmd": "infer_batch", "id": item_id, "items": items}
        if params:
            req["params"] = params
        timeout = max(self.image_timeout, self.image_timeout * min(4.0, max(1.0, len(items) / 4.0)))
        return self._roundtrip(req, timeout=timeout)

    def fit_ok(self, ok_paths: list[str], *, item_id: Any = "fit_ok") -> dict[str, Any]:
        return self._roundtrip(
            {"cmd": "fit_ok", "id": item_id, "ok_paths": list(ok_paths)},
            timeout=self.startup_timeout,
        )

    def clear_ok(self, *, item_id: Any = "clear_ok") -> dict[str, Any]:
        return self._roundtrip(
            {"cmd": "clear_ok", "id": item_id},
            timeout=30.0,
        )

    def close(self) -> None:
        proc = self._proc
        try:
            if proc is None:
                return
            with contextlib.suppress(Exception):
                if proc.stdin:
                    proc.stdin.write(b"\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                _kill(proc)
        finally:
            self._cleanup_spec_file()

    def _read_stdout(self, stream: Any) -> None:
        try:
            for raw in stream:
                text = raw.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    self._messages.put(("msg", json.loads(text)))
                except json.JSONDecodeError:
                    log.debug("ignoring non-JSON stdout from prelabel worker: %s", text[:200])
        finally:
            self._messages.put(("eof", None))

    def _read_stderr(self, stream: Any) -> None:
        while chunk := stream.read(4096):
            self._stderr_chunks.append(chunk)
            if len(self._stderr_chunks) > 64:
                del self._stderr_chunks[:32]


class PrelabelStepTask:
    """执行平台下发的批量预标注步骤（prelabel_step）。"""

    def __init__(
        self,
        task: Mapping[str, Any],
        *,
        client: Client,
        node_key: str,
        state_dir: Path,
        data_dir: Path | None = None,
        command: Sequence[str] | None = None,
        progress_interval: float = PROGRESS_INTERVAL,
        device_selector: Callable[[], str | None] | None = None,
    ) -> None:
        self.task = dict(task)
        self.client = client
        self.node_key = node_key
        self.state_dir = state_dir
        self.data_dir = data_dir
        self.command = list(command) if command is not None else None
        self.progress_interval = progress_interval
        self.device_selector = device_selector
        self._cancel = threading.Event()
        self._worker: PrelabelWorkerProcess | None = None

    def cancel(self) -> None:
        self._cancel.set()
        if self._worker is not None:
            self._worker.cancel()

    def _headers(self) -> dict[str, str]:
        return {"X-Node-Key": self.node_key}

    def _heartbeat(self, stage: str) -> None:
        url = str(self.task.get("progress_url", ""))
        if not url:
            return
        with contextlib.suppress(Exception):
            self.client.post(url, {"stage": stage}, headers=self._headers(), timeout=15.0)

    def run(self) -> str:
        job_id = self.task.get("id")
        step_index = int(self.task.get("step_index", 0))
        model_key = str(self.task.get("model", ""))
        params = dict(self.task.get("params") or {})
        work_dir = self.state_dir / "work" / f"{WORK_DIR_PREFIX}step-{job_id}-{step_index}"
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        try:
            self._heartbeat("syncing_weights")
            models_dir = resolve_models_dir(self.data_dir, self.state_dir)
            weights_url = str(self.task.get("weights_url", ""))
            if weights_url:
                models_dir = _sync_weights_if_needed(
                    self.client, self.node_key, model_key, weights_url, models_dir, self.state_dir
                )

            ok_dir = work_dir / "ok"
            ok_paths: list[str] = []
            ok_meta: list[dict[str, Any]] = []
            ok_reference_path: str | None = None
            for idx, ok_item in enumerate(self.task.get("ok_images") or []):
                if self._cancel.is_set():
                    raise TaskFailed("训练节点正在停止，预标注已中断", retryable=True)
                url = str(ok_item.get("url", ""))
                fname = Path(str(ok_item.get("file_name") or f"ok_{idx}.jpg")).name
                dst = ok_dir / f"{idx:04d}_{fname}"
                _download_file(self.client, self.node_key, url, dst)
                ok_paths.append(str(dst))
                if ok_item.get("role") == "ok_reference" and ok_reference_path is None:
                    ok_reference_path = str(dst)
                ok_meta.append(
                    {
                        "id": ok_item.get("id"),
                        "dataset_id": ok_item.get("dataset_id"),
                        "image_id": ok_item.get("image_id"),
                        "path": str(dst),
                    }
                )
            if ok_reference_path is None and ok_paths:
                ok_reference_path = ok_paths[0]

            def enrich_nearest_ok(res_item: dict[str, Any]) -> dict[str, Any]:
                nidx = res_item.get("nearest_ok_index")
                if isinstance(nidx, int) and 0 <= nidx < len(ok_meta):
                    meta = ok_meta[nidx]
                    if meta.get("dataset_id") is not None:
                        res_item["nearest_ok_dataset_id"] = meta["dataset_id"]
                    if meta.get("image_id") is not None:
                        res_item["nearest_ok_image_id"] = meta["image_id"]
                return res_item

            self._heartbeat("loading_model")
            requested_device = str(self.task.get("device") or "").strip() or None
            if model_key == "opencv":
                requested_device = requested_device or "cpu"
            elif requested_device is None and self.device_selector is not None:
                requested_device = self.device_selector()

            image_timeout = DEFAULT_IMAGE_TIMEOUT
            startup_timeout = DEFAULT_STARTUP_TIMEOUT
            if model_key == "opencv":
                try:
                    t_sec = float(params.get("timeout_seconds", 30.0) or 30.0)
                except (TypeError, ValueError):
                    t_sec = 30.0
                image_timeout = max(1.0, min(120.0, t_sec))
                startup_timeout = max(15.0, min(120.0, image_timeout * 2.0))

            worker_params = dict(params)
            if model_key == "opencv" and isinstance(self.task.get("calibration"), dict):
                worker_params["_calibration"] = self.task["calibration"]

            worker_spec: dict[str, Any] = {
                "model": model_key,
                "models_dir": str(models_dir),
                "params": worker_params,
                "ok_paths": ok_paths,
            }
            if ok_reference_path:
                worker_spec["ok_reference_path"] = ok_reference_path

            def start_worker() -> tuple[PrelabelWorkerProcess, dict[str, Any]]:
                w = PrelabelWorkerProcess(
                    model_key=model_key,
                    state_dir=self.state_dir,
                    device=requested_device,
                    command=self.command,
                    startup_timeout=startup_timeout,
                    image_timeout=image_timeout,
                )
                self._worker = w
                r = w.start(worker_spec)
                return w, r

            worker, ready = start_worker()

            images_url = str(self.task["images_url"])
            results_url = str(self.task["results_url"])
            batch: list[dict[str, Any]] = []
            batch_bytes = 0
            last_flush = time.monotonic()
            last_hb = time.monotonic()
            input_boxes_total = 0
            output_boxes_total = 0
            masks_total = 0

            def flush_batch() -> None:
                nonlocal last_flush, batch_bytes
                if not batch:
                    return
                self.client.post(
                    results_url,
                    {"results": list(batch)},
                    headers=self._headers(),
                    timeout=120.0,
                )
                batch.clear()
                batch_bytes = 0
                last_flush = time.monotonic()

            use_batch_mode = model_key == "musc" or (
                model_key == "dinov2"
                and str(params.get("method", "subspacead")).strip().lower() != "memory_bank"
                and bool(params.get("batch_zero_shot"))
                and not ok_paths
            )
            chunk_size = max(2, min(64, int(params.get("batch_size") or 16)))

            try:
                # Optional OK sample preprocessing for OpenCV nodes wired to downstream anomaly models.
                if (
                    model_key == "opencv"
                    and self.task.get("process_ok_samples")
                    and ok_meta
                    and self.task.get("ok_results_url")
                ):
                    self._heartbeat("preprocessing_ok")
                    ok_results_url = str(self.task["ok_results_url"])
                    ok_batch: list[dict[str, Any]] = []
                    ok_batch_bytes = 0
                    ok_succeeded = 0
                    ok_last_hb = time.monotonic()

                    def flush_ok_batch() -> None:
                        nonlocal ok_batch_bytes
                        if not ok_batch:
                            return
                        self.client.post(
                            ok_results_url,
                            {"results": list(ok_batch)},
                            headers=self._headers(),
                            timeout=120.0,
                        )
                        ok_batch.clear()
                        ok_batch_bytes = 0

                    for om in ok_meta:
                        if self._cancel.is_set():
                            raise TaskFailed("训练节点正在停止，预标注已中断", retryable=True)
                        ok_id = om.get("id")
                        ok_p = str(om["path"])
                        try:
                            ok_res = worker.infer(
                                f"ok_{ok_id}",
                                ok_p,
                                [],
                                ok_reference_path=ok_reference_path,
                                role="ok_sample",
                            )
                        except Exception as exc:
                            ok_res = {"ok": False, "error": str(exc)}
                            if (not worker.alive or worker.cancelled) and not self._cancel.is_set():
                                worker.close()
                                worker, _ = start_worker()
                        if ok_res.get("ok"):
                            if not ok_res.get("output_image_b64"):
                                raise TaskFailed(
                                    "OpenCV 节点已启用 OK 正样本同步预处理，但脚本未返回处理后图像（image 字段）",
                                    retryable=False,
                                )
                            ok_succeeded += 1
                        ok_entry = {
                            "id": ok_id,
                            "ok": bool(ok_res.get("ok")),
                            "output_image_b64": ok_res.get("output_image_b64") or "",
                            "error": ok_res.get("error") or "",
                        }
                        entry_bytes = _estimate_item_bytes(ok_entry)
                        if ok_batch and ok_batch_bytes + entry_bytes > MAX_FLUSH_BYTES:
                            flush_ok_batch()
                        ok_batch.append(ok_entry)
                        ok_batch_bytes += entry_bytes
                        if len(ok_batch) >= FLUSH_COUNT or ok_batch_bytes >= MAX_FLUSH_BYTES:
                            flush_ok_batch()
                        now_ok = time.monotonic()
                        if now_ok - ok_last_hb >= self.progress_interval:
                            self._heartbeat("preprocessing_ok")
                            ok_last_hb = now_ok
                    flush_ok_batch()
                    if ok_succeeded == 0:
                        raise TaskFailed(
                            "OpenCV 节点对全部 OK 正样本的同步预处理均失败，请检查脚本逻辑",
                            retryable=False,
                        )

                self._heartbeat("inferring")
                last_hb = time.monotonic()
                after = 0
                img_dir = work_dir / "targets"
                img_dir.mkdir(parents=True, exist_ok=True)
                while not self._cancel.is_set():
                    sep = "&" if "?" in images_url else "?"
                    page = self.client.get(
                        f"{images_url}{sep}after={after}&limit=100",
                        headers=self._headers(),
                        timeout=30.0,
                    )
                    items = page.get("items") or []
                    if not items:
                        break
                    if use_batch_mode:
                        chunks = [
                            items[offset : offset + chunk_size]
                            for offset in range(0, len(items), chunk_size)
                        ]
                        # Avoid a degenerate 1-image trailing chunk (which breaks MuSc / zero-shot PCA
                        # cross-image mutual scoring) by rebalancing the final two chunks when possible.
                        if len(chunks) >= 2 and len(chunks[-1]) == 1 and chunk_size >= 3:
                            merged = chunks[-2] + chunks[-1]
                            mid = (len(merged) + 1) // 2
                            chunks[-2] = merged[:mid]
                            chunks[-1] = merged[mid:]
                        for chunk in chunks:
                            if self._cancel.is_set():
                                raise TaskFailed("训练节点正在停止，预标注已中断", retryable=True)
                            req_items: list[dict[str, Any]] = []
                            local_files: list[Path] = []
                            failed_early: list[dict[str, Any]] = []
                            for item in chunk:
                                item_id = int(item["id"])
                                after = max(after, item_id)
                                fname = Path(str(item.get("file_name") or f"{item_id}.jpg")).name
                                local_img = img_dir / f"{item_id}_{fname}"
                                in_boxes = item.get("boxes") or []
                                in_points = item.get("points") or []
                                input_boxes_total += len(in_boxes)
                                try:
                                    _download_file(
                                        self.client, self.node_key, str(item["url"]), local_img
                                    )
                                    local_files.append(local_img)
                                    req_items.append(
                                        {
                                            "id": item_id,
                                            "path": str(local_img),
                                            "boxes": in_boxes,
                                            "points": in_points,
                                        }
                                    )
                                except Exception as exc:
                                    failed_early.append(
                                        {"id": item_id, "ok": False, "error": str(exc)}
                                    )
                            try:
                                if req_items:
                                    resp = worker.infer_batch(req_items, item_id=f"batch-{after}")
                                    if resp.get("ok"):
                                        chunk_results = list(resp.get("results") or [])
                                    else:
                                        err_msg = str(resp.get("error") or "批量推理失败")
                                        chunk_results = [
                                            {"id": ri["id"], "ok": False, "error": err_msg}
                                            for ri in req_items
                                        ]
                                else:
                                    chunk_results = []
                            finally:
                                for lf in local_files:
                                    with contextlib.suppress(OSError):
                                        lf.unlink()

                            for res in failed_early + chunk_results:
                                if res.get("ok"):
                                    enrich_nearest_ok(res)
                                    output_boxes_total += len(res.get("boxes") or [])
                                    masks_total += sum(1 for m in (res.get("masks_b64") or []) if m)
                                item_bytes = _estimate_item_bytes(res)
                                if batch and batch_bytes + item_bytes > MAX_FLUSH_BYTES:
                                    flush_batch()
                                batch.append(res)
                                batch_bytes += item_bytes
                            flush_batch()
                            now = time.monotonic()
                            if now - last_hb >= self.progress_interval:
                                self._heartbeat("inferring")
                                last_hb = now
                    else:
                        for item in items:
                            if self._cancel.is_set():
                                raise TaskFailed("训练节点正在停止，预标注已中断", retryable=True)
                            item_id = int(item["id"])
                            after = max(after, item_id)
                            fname = Path(str(item.get("file_name") or f"{item_id}.jpg")).name
                            local_img = img_dir / f"{item_id}_{fname}"
                            in_boxes = item.get("boxes") or []
                            in_points = item.get("points") or []
                            input_boxes_total += len(in_boxes)
                            aux_files: list[Path] = []
                            local_hm_path: str | None = None
                            local_mask_paths: list[str] | None = None
                            input_tf = (
                                item.get("input_coord_transform")
                                if isinstance(item.get("input_coord_transform"), dict)
                                else None
                            )
                            try:
                                _download_file(
                                    self.client, self.node_key, str(item["url"]), local_img
                                )
                                if model_key == "opencv":
                                    raw_hm_url = str(item.get("raw_heatmap_url") or "").strip()
                                    if raw_hm_url:
                                        hm_dst = img_dir / f"{item_id}_raw.tmhm.gz"
                                        with contextlib.suppress(Exception):
                                            _download_file(
                                                self.client, self.node_key, raw_hm_url, hm_dst
                                            )
                                            aux_files.append(hm_dst)
                                            local_hm_path = str(hm_dst)
                                    m_urls = item.get("mask_urls") or []
                                    if isinstance(m_urls, list) and any(m_urls):
                                        local_mask_paths = []
                                        for mi, mu in enumerate(m_urls):
                                            if not mu:
                                                local_mask_paths.append("")
                                                continue
                                            mdst = img_dir / f"{item_id}_m{mi}.png"
                                            try:
                                                _download_file(
                                                    self.client, self.node_key, str(mu), mdst
                                                )
                                                aux_files.append(mdst)
                                                local_mask_paths.append(str(mdst))
                                            except Exception:
                                                local_mask_paths.append("")
                                res = worker.infer(
                                    item_id,
                                    str(local_img),
                                    in_boxes,
                                    points=in_points or None,
                                    ok_reference_path=ok_reference_path
                                    if model_key == "opencv"
                                    else None,
                                    mask_paths=local_mask_paths,
                                    heatmap_path=local_hm_path,
                                    input_coord_transform=input_tf
                                    if model_key == "opencv"
                                    else None,
                                    role="target" if model_key == "opencv" else None,
                                )
                            except Exception as exc:
                                res = {"id": item_id, "ok": False, "error": str(exc)}
                                if (
                                    model_key == "opencv"
                                    and (not worker.alive or worker.cancelled)
                                    and not self._cancel.is_set()
                                ):
                                    # Single-image timeout or crash: respawn clean worker so remaining images proceed.
                                    worker.close()
                                    worker, _ = start_worker()
                            finally:
                                with contextlib.suppress(OSError):
                                    local_img.unlink()
                                for af in aux_files:
                                    with contextlib.suppress(OSError):
                                        af.unlink()

                            if res.get("ok"):
                                enrich_nearest_ok(res)
                                output_boxes_total += len(res.get("boxes") or [])
                                masks_total += sum(1 for m in (res.get("masks_b64") or []) if m)
                            elif model_key == "opencv" and res.get("detail"):
                                # Keep traceback context on per-image failure.
                                err_txt = str(res.get("error") or "OpenCV 执行失败")
                                detail_txt = str(res.get("detail") or "").strip()
                                if detail_txt and detail_txt not in err_txt:
                                    res["error"] = f"{err_txt}\n{detail_txt}"
                            item_bytes = _estimate_item_bytes(res)
                            if batch and batch_bytes + item_bytes > MAX_FLUSH_BYTES:
                                flush_batch()
                            batch.append(res)
                            batch_bytes += item_bytes

                            now = time.monotonic()
                            if (
                                len(batch) >= FLUSH_COUNT
                                or batch_bytes >= MAX_FLUSH_BYTES
                                or now - last_flush >= FLUSH_INTERVAL
                            ):
                                flush_batch()
                            if now - last_hb >= self.progress_interval:
                                self._heartbeat("inferring")
                                last_hb = now
                flush_batch()
            finally:
                worker.close()
                self._worker = None

            summary: dict[str, Any] = {
                "step_index": step_index,
                "model": model_key,
                "device": requested_device or str(ready.get("device") or "cpu"),
                "input_boxes": input_boxes_total,
                "output_boxes": output_boxes_total,
                "masks_generated": masks_total,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
            if ready.get("calibration") is not None:
                summary["calibration"] = ready["calibration"]
            self.client.post(
                str(self.task["complete_url"]),
                summary,
                headers=self._headers(),
                timeout=60.0,
            )
            return "succeeded"
        except TaskFailed as exc:
            url = fail_url_of(self.task)
            if url:
                report_failure(self.client, self.node_key, url, exc, attempts=1)
            return "failed"
        except ApiError as exc:
            if exc.status in (404, 409):
                log.info(
                    "prelabel step %s abandoned (HTTP %s: %s)", job_id, exc.status, exc.message
                )
                return "abandoned"
            url = fail_url_of(self.task)
            if url:
                report_failure(
                    self.client,
                    self.node_key,
                    url,
                    TaskFailed(f"预标注上报失败：{exc.message}", retryable=exc.status >= 500),
                    attempts=1,
                )
            return "failed"
        except Exception as exc:
            url = fail_url_of(self.task)
            if url:
                report_failure(
                    self.client,
                    self.node_key,
                    url,
                    TaskFailed(
                        str(exc), detail=self._worker.stderr_tail() if self._worker else None
                    ),
                    attempts=1,
                )
            return "failed"
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


class PrelabelInvokeTask:
    """执行单模型单图独立调用任务（prelabel_invoke）。"""

    def __init__(
        self,
        task: Mapping[str, Any],
        *,
        client: Client,
        node_key: str,
        state_dir: Path,
        data_dir: Path | None = None,
        command: Sequence[str] | None = None,
        device_selector: Callable[[], str | None] | None = None,
    ) -> None:
        self.task = dict(task)
        self.client = client
        self.node_key = node_key
        self.state_dir = state_dir
        self.data_dir = data_dir
        self.command = list(command) if command is not None else None
        self.device_selector = device_selector
        self._worker: PrelabelWorkerProcess | None = None

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def run(self) -> str:
        inv_id = self.task.get("id")
        model_key = str(self.task.get("model", ""))
        params = dict(self.task.get("params") or {})
        work_dir = self.state_dir / "work" / f"{WORK_DIR_PREFIX}invoke-{inv_id}"
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        try:
            models_dir = resolve_models_dir(self.data_dir, self.state_dir)
            weights_url = str(self.task.get("weights_url", ""))
            if weights_url:
                models_dir = _sync_weights_if_needed(
                    self.client, self.node_key, model_key, weights_url, models_dir, self.state_dir
                )

            target_path = work_dir / "target.img"
            image_b64 = str(self.task.get("image_b64") or "")
            if image_b64:
                if image_b64.startswith("data:") and "," in image_b64:
                    image_b64 = image_b64.split(",", 1)[1]
                target_path.write_bytes(base64.b64decode(image_b64))
            else:
                _download_file(self.client, self.node_key, str(self.task["image_url"]), target_path)

            ok_paths: list[str] = []
            for idx, ok_item in enumerate(self.task.get("ok_images") or []):
                dst = work_dir / f"ok_{idx:04d}.img"
                _download_file(self.client, self.node_key, str(ok_item["url"]), dst)
                ok_paths.append(str(dst))

            ok_reference_path: str | None = None
            ref_b64 = str(self.task.get("reference_b64") or "")
            ref_url = str(self.task.get("reference_url") or "")
            if ref_b64:
                if ref_b64.startswith("data:") and "," in ref_b64:
                    ref_b64 = ref_b64.split(",", 1)[1]
                ref_path = work_dir / "reference.img"
                ref_path.write_bytes(base64.b64decode(ref_b64))
                ok_reference_path = str(ref_path)
            elif ref_url:
                ref_path = work_dir / "reference.img"
                _download_file(self.client, self.node_key, ref_url, ref_path)
                ok_reference_path = str(ref_path)
            elif ok_paths:
                ok_reference_path = ok_paths[0]

            requested_device = str(self.task.get("device") or "").strip() or None
            if model_key == "opencv":
                requested_device = requested_device or "cpu"
            elif requested_device is None and self.device_selector is not None:
                requested_device = self.device_selector()

            image_timeout = DEFAULT_IMAGE_TIMEOUT
            startup_timeout = DEFAULT_STARTUP_TIMEOUT
            if model_key == "opencv":
                try:
                    t_sec = float(params.get("timeout_seconds", 30.0) or 30.0)
                except (TypeError, ValueError):
                    t_sec = 30.0
                image_timeout = max(1.0, min(120.0, t_sec))
                startup_timeout = max(15.0, min(120.0, image_timeout * 2.0))

            worker = PrelabelWorkerProcess(
                model_key=model_key,
                state_dir=self.state_dir,
                device=requested_device,
                command=self.command,
                startup_timeout=startup_timeout,
                image_timeout=image_timeout,
            )
            self._worker = worker
            try:
                spec: dict[str, Any] = {
                    "model": model_key,
                    "models_dir": str(models_dir),
                    "params": params,
                    "ok_paths": ok_paths,
                }
                if ok_reference_path:
                    spec["ok_reference_path"] = ok_reference_path
                ready = worker.start(spec)
                out = worker.infer(
                    inv_id,
                    str(target_path),
                    self.task.get("boxes") or [],
                    points=self.task.get("points") or None,
                    ok_reference_path=ok_reference_path if model_key == "opencv" else None,
                    role="target" if model_key == "opencv" else None,
                )
            finally:
                worker.close()
                self._worker = None

            if not out.get("ok"):
                detail_parts: list[str] = []
                if out.get("logs"):
                    detail_parts.append(f"--- stdout/stderr ---\n{out['logs']}")
                if out.get("detail"):
                    detail_parts.append(str(out["detail"]))
                raise TaskFailed(
                    str(out.get("error") or "单图推理失败"),
                    detail="\n\n".join(detail_parts) or None,
                    retryable=False,
                )

            result_payload: dict[str, Any] = {
                "model": model_key,
                "width": int(out.get("width", 0)),
                "height": int(out.get("height", 0)),
                "boxes": out.get("boxes") or [],
                "points": out.get("points") or [],
                "max_score": out.get("max_score"),
                "heatmap_b64": out.get("heatmap_b64") or "",
                "mask_overlay_b64": out.get("mask_overlay_b64") or "",
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "device": requested_device or str(ready.get("device") or "cpu"),
            }
            if out.get("output_image_b64"):
                result_payload["output_image_b64"] = out["output_image_b64"]
            if out.get("coord_transform") is not None:
                result_payload["coord_transform"] = out["coord_transform"]
            if out.get("scalars") is not None:
                result_payload["scalars"] = out["scalars"]
            if out.get("logs"):
                result_payload["logs"] = out["logs"]
            self.client.post(
                str(self.task["complete_url"]),
                result_payload,
                headers={"X-Node-Key": self.node_key},
                timeout=60.0,
            )
            return "succeeded"
        except TaskFailed as exc:
            url = fail_url_of(self.task)
            if url:
                report_failure(self.client, self.node_key, url, exc, attempts=1)
            return "failed"
        except Exception as exc:
            url = fail_url_of(self.task)
            if url:
                report_failure(
                    self.client,
                    self.node_key,
                    url,
                    TaskFailed(
                        str(exc), detail=self._worker.stderr_tail() if self._worker else None
                    ),
                    attempts=1,
                )
            return "failed"
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


class PrelabelWeightDownloadTask:
    """在有网络访问的训练节点上在线拉取指定模型权重到 models_dir。"""

    def __init__(
        self,
        task: Mapping[str, Any],
        *,
        client: Client,
        node_key: str,
        state_dir: Path,
        data_dir: Path | None = None,
    ) -> None:
        self.task = dict(task)
        self.client = client
        self.node_key = node_key
        self.state_dir = state_dir
        self.data_dir = data_dir
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _progress(self, stage: str, message: str, done: int = 0, total: int = 0) -> None:
        url = str(self.task.get("progress_url", ""))
        if not url:
            return
        with contextlib.suppress(Exception):
            self.client.post(
                url,
                {
                    "stage": stage,
                    "message": message,
                    "progress_bytes": done,
                    "total_bytes": total,
                },
                headers={"X-Node-Key": self.node_key},
                timeout=15.0,
            )

    def _download_single_weight(
        self, model_key: str, source: str, models_dir: Path, wf: Mapping[str, Any]
    ) -> None:
        rel = str(wf.get("path", "")).strip()
        dest = models_dir / rel
        dl_url = str(wf.get("download_url") or "")
        hf_repo = str(wf.get("hf_repo") or "")
        ms_repo = str(wf.get("ms_repo") or "")

        if dl_url:
            self._progress("downloading", f"正在下载 {rel}...")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                with (
                    urllib.request.urlopen(dl_url, timeout=600) as resp,
                    open(tmp, "wb") as out,
                ):
                    total = int(resp.headers.get("Content-Length") or 0)
                    got = 0
                    last_rep = time.monotonic()
                    while chunk := resp.read(1 << 20):
                        if self._cancel.is_set():
                            raise TaskFailed("下载已取消", retryable=True)
                        out.write(chunk)
                        got += len(chunk)
                        if time.monotonic() - last_rep >= 3.0:
                            self._progress("downloading", f"正在下载 {rel}", got, total)
                            last_rep = time.monotonic()
                tmp.replace(dest)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
            return

        prefer_hf = source in ("mirror", "official") or not ms_repo
        if ms_repo and not prefer_hf:
            self._progress("downloading", f"正在从 ModelScope 拉取 {ms_repo}...")
            target_dir = dest if wf.get("is_dir") else dest.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            py = resolve_python_for_model(model_key)
            proc = subprocess.run(
                [
                    py,
                    "-c",
                    "from modelscope.hub.snapshot_download import snapshot_download; "
                    "import sys; snapshot_download(sys.argv[1], local_dir=sys.argv[2])",
                    ms_repo,
                    str(target_dir),
                ],
                capture_output=True,
                text=True,
                timeout=3600,
                check=False,
            )
            if proc.returncode == 0:
                return
            if not hf_repo:
                raise RuntimeError(f"ModelScope 拉取 {ms_repo} 失败：{proc.stderr[-1000:]}")
            log.warning(
                "ModelScope download failed for %s, falling back to HF: %s", ms_repo, hf_repo
            )

        if hf_repo:
            self._progress("downloading", f"正在从 HuggingFace 拉取 {hf_repo}...")
            target_dir = dest if wf.get("is_dir") else dest.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            py = resolve_python_for_model(model_key)
            env = dict(os.environ)
            env.pop("HF_HUB_OFFLINE", None)
            env.pop("TRANSFORMERS_OFFLINE", None)
            if source in ("auto", "mirror"):
                env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            proc = subprocess.run(
                [
                    py,
                    "-c",
                    "from huggingface_hub import snapshot_download; "
                    "import sys; snapshot_download(sys.argv[1], local_dir=sys.argv[2])",
                    hf_repo,
                    str(target_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"HuggingFace 拉取 {hf_repo} 失败：{proc.stderr[-1000:]}")

    def run(self) -> str:
        model_key = str(self.task.get("model", ""))
        source = str(self.task.get("source", "auto"))
        files = list(self.task.get("files") or [])
        models_dir = resolve_models_dir(self.data_dir, self.state_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        try:
            for wf in files:
                if self._cancel.is_set():
                    raise TaskFailed("下载被节点停止中断", retryable=True)
                is_optional = bool(wf.get("optional"))
                try:
                    self._download_single_weight(model_key, source, models_dir, wf)
                except TaskFailed:
                    raise
                except Exception as exc:
                    if is_optional:
                        rel = str(wf.get("path", "")).strip()
                        log.warning("Optional weight %s download skipped: %s", rel, exc)
                        self._progress("downloading", f"可选权重 {rel} 跳过（{exc}）")
                        continue
                    raise

            # Refresh capabilities immediately after download completes.
            caps = probe_capabilities(models_dir)
            report_capabilities(self.client, self.node_key, models_dir, caps)

            self.client.post(
                str(self.task["complete_url"]),
                {"message": f"{model_key} 权重下载完成，已保存至 {models_dir}"},
                headers={"X-Node-Key": self.node_key},
                timeout=30.0,
            )
            return "succeeded"
        except Exception as exc:
            url = fail_url_of(self.task)
            if url:
                report_failure(
                    self.client,
                    self.node_key,
                    url,
                    TaskFailed(str(exc)),
                    attempts=1,
                )
            return "failed"
