"""训练节点预标注任务执行器：
- PrelabelStepTask：执行批量预标注流水线中的一个本地视觉模型步骤
  （DINOv2 / GroundingDINO / SAM 3 / LocateAnything-3B / Anomalib）
- PrelabelInvokeTask：执行单图独立模型调用（API 与前端单图试跑面板）
- PrelabelWeightDownloadTask：有网环境下按模型定义拉取权重到本地 / 共享模型目录
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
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
from collections.abc import Callable, Iterator, Mapping, Sequence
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
from .worker import assign_domain_groups, extract_folder_key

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


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("0", "false", "no", "off", ""):
        return False
    if s in ("1", "true", "yes", "on"):
        return True
    return default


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
            for _thread_key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                env.setdefault(_thread_key, "4")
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
        rel_path: str | None = None,
        file_name: str | None = None,
        domain_group: str | None = None,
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
        if rel_path:
            req["rel_path"] = str(rel_path)
        if file_name:
            req["file_name"] = str(file_name)
        if domain_group:
            req["domain_group"] = str(domain_group)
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

    def bootstrap_ok(
        self,
        candidate_paths: list[str],
        *,
        keep_ratio: float = 0.70,
        max_ok: int = 60,
        pca_ev: float | None = None,
        item_id: Any = "bootstrap_ok",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "cmd": "bootstrap_ok",
            "id": item_id,
            "candidate_paths": list(candidate_paths),
            "keep_ratio": float(keep_ratio),
            "max_ok": int(max_ok),
        }
        if pca_ev is not None:
            req["pca_ev"] = float(pca_ev)
        return self._roundtrip(req, timeout=max(self.startup_timeout, 300.0))

    def infer_musc_fallback(
        self,
        items: list[dict[str, Any]],
        *,
        params: dict[str, Any] | None = None,
        item_id: Any = "infer_musc_fallback",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"cmd": "infer_musc_fallback", "id": item_id, "items": items}
        if params:
            req["params"] = params
        timeout = max(self.image_timeout, self.image_timeout * min(4.0, max(1.0, len(items) / 4.0)))
        return self._roundtrip(req, timeout=timeout)

    def extract_embeddings(
        self,
        items: list[dict[str, Any]],
        *,
        item_id: Any = "extract_embeddings",
    ) -> dict[str, Any]:
        timeout = max(self.image_timeout, self.image_timeout * min(4.0, max(1.0, len(items) / 8.0)))
        return self._roundtrip(
            {"cmd": "extract_embeddings", "id": item_id, "items": items},
            timeout=timeout,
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

    @contextlib.contextmanager
    def _heartbeat_keepalive(self, stage: str) -> Iterator[None]:
        """Keep renewing step lease in a background daemon thread during long blocking RPCs."""
        interval = float(self.progress_interval or 0.0)
        if interval <= 0.0 or not str(self.task.get("progress_url", "")):
            yield
            return
        stop = threading.Event()

        def _loop() -> None:
            while not stop.wait(interval):
                if self._cancel.is_set():
                    break
                self._heartbeat(stage)

        thread = threading.Thread(target=_loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1.0)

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

            warehouse_model_path: str | None = None
            if model_key == "yolo":
                model_url = str(self.task.get("model_url") or "").strip()
                wm = (
                    self.task.get("warehouse_model")
                    if isinstance(self.task.get("warehouse_model"), dict)
                    else {}
                )
                if not model_url:
                    raise TaskFailed(
                        "YOLO 预标注步骤缺少仓库模型下载地址（model_url）", retryable=False
                    )
                fname = Path(str(wm.get("file_name") or "model.pt")).name or "model.pt"
                model_dst = work_dir / "model" / fname
                _download_file(self.client, self.node_key, model_url, model_dst, timeout=600.0)
                exp_size = wm.get("size_bytes")
                exp_sha = str(wm.get("sha256") or "").strip().lower()
                if exp_size:
                    actual_size = model_dst.stat().st_size
                    if actual_size != int(exp_size):
                        raise TaskFailed(
                            f"下载的模型文件大小不一致（收到 {actual_size} 字节，应为 {int(exp_size)} 字节）",
                            retryable=True,
                        )
                if exp_sha:
                    h = hashlib.sha256()
                    with open(model_dst, "rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    actual_sha = h.hexdigest().lower()
                    if actual_sha != exp_sha:
                        raise TaskFailed(
                            "下载的模型文件校验失败（sha256 不一致），可能是传输出错",
                            detail=f"expected {exp_sha}, got {actual_sha}",
                            retryable=True,
                        )
                warehouse_model_path = str(model_dst)
                params["_model_path"] = warehouse_model_path
                if wm.get("task"):
                    params["_model_task"] = str(wm["task"])
                if wm.get("yolo_version"):
                    params["_yolo_version"] = str(wm["yolo_version"])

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
                        "rel_path": str(ok_item.get("rel_path") or ""),
                        "file_name": ok_item.get("file_name") or "",
                        "domain_group": str(ok_item.get("domain_group") or "").strip(),
                        "path": str(dst),
                    }
                )
            if ok_reference_path is None and ok_paths:
                ok_reference_path = ok_paths[0]

            active_ok_meta: list[dict[str, Any]] = ok_meta

            def enrich_nearest_ok(
                res_item: dict[str, Any],
                target_dataset_id: Any = None,
                target_image_id: Any = None,
            ) -> dict[str, Any]:
                nidx = res_item.get("nearest_ok_index")
                if isinstance(nidx, int) and 0 <= nidx < len(active_ok_meta):
                    meta = active_ok_meta[nidx]
                    # Never link a target image to itself as its own OK reference.
                    if (
                        target_image_id is not None
                        and meta.get("image_id") == target_image_id
                        and (
                            target_dataset_id is None or meta.get("dataset_id") == target_dataset_id
                        )
                    ):
                        res_item.pop("nearest_ok_index", None)
                        res_item.pop("nearest_ok_score", None)
                        return res_item
                    if meta.get("dataset_id") is not None:
                        res_item["nearest_ok_dataset_id"] = meta["dataset_id"]
                    if meta.get("image_id") is not None:
                        res_item["nearest_ok_image_id"] = meta["image_id"]
                return res_item

            group_by = str(params.get("group_by", "none") or "none").strip().lower()
            auto_bootstrap_ok = bool(params.get("auto_bootstrap_ok", False))
            use_grouped_anomaly_mode = model_key in ("dinov2", "dinov3", "anomalib") and (
                group_by not in ("", "none") or auto_bootstrap_ok
            )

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

            # In grouped / auto_bootstrap_ok mode, fit_ok is called per subdomain rather than
            # upfront on a mixed pool.
            initial_ok_paths = [] if use_grouped_anomaly_mode else ok_paths
            worker_spec: dict[str, Any] = {
                "model": model_key,
                "models_dir": str(models_dir),
                "params": worker_params,
                "ok_paths": initial_ok_paths,
            }
            if warehouse_model_path:
                worker_spec["model_path"] = warehouse_model_path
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
                model_key in ("dinov2", "dinov3")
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
                                rel_path=str(om.get("rel_path") or "") or None,
                                file_name=str(om.get("file_name") or "") or None,
                                domain_group=str(om.get("domain_group") or "") or None,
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
                grouped_summary_extra: dict[str, Any] = {}
                handled_special = False

                if model_key == "domain_group":
                    handled_special = True
                    # Two-pass global clustering: stream embeddings in small chunks, then cluster
                    # across the full dataset so subdomain IDs are globally consistent.
                    dg_mode = (
                        str(params.get("mode", "folder_and_visual") or "folder_and_visual")
                        .strip()
                        .lower()
                    )
                    collected: list[dict[str, Any]] = []
                    failed_dg: list[dict[str, Any]] = []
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
                        if dg_mode == "folder":
                            for item in items:
                                item_id = int(item["id"])
                                after = max(after, item_id)
                                collected.append(
                                    {
                                        "id": item_id,
                                        "rel_path": str(
                                            item.get("rel_path") or item.get("file_name") or ""
                                        ),
                                        "file_name": str(item.get("file_name") or ""),
                                        "width": int(item.get("width") or 0),
                                        "height": int(item.get("height") or 0),
                                        "embedding": [],
                                    }
                                )
                            continue
                        for offset in range(0, len(items), 32):
                            chunk = items[offset : offset + 32]
                            req_items = []
                            local_files: list[Path] = []
                            item_meta_map: dict[int, dict[str, Any]] = {}
                            for item in chunk:
                                if self._cancel.is_set():
                                    raise TaskFailed(
                                        "训练节点正在停止，预标注已中断", retryable=True
                                    )
                                item_id = int(item["id"])
                                after = max(after, item_id)
                                fname = Path(str(item.get("file_name") or f"{item_id}.jpg")).name
                                local_img = img_dir / f"{item_id}_{fname}"
                                try:
                                    _download_file(
                                        self.client, self.node_key, str(item["url"]), local_img
                                    )
                                    local_files.append(local_img)
                                    req_items.append({"id": item_id, "path": str(local_img)})
                                    item_meta_map[item_id] = item
                                except Exception as exc:
                                    failed_dg.append(
                                        {"id": item_id, "ok": False, "error": str(exc)}
                                    )
                            try:
                                if req_items:
                                    resp = worker.extract_embeddings(
                                        req_items, item_id=f"emb-{after}"
                                    )
                                    if resp.get("ok"):
                                        for ex in resp.get("results") or []:
                                            eid = ex.get("id")
                                            if ex.get("ok"):
                                                meta_it = item_meta_map.get(int(eid), {})
                                                collected.append(
                                                    {
                                                        "id": eid,
                                                        "rel_path": str(
                                                            meta_it.get("rel_path")
                                                            or meta_it.get("file_name")
                                                            or ""
                                                        ),
                                                        "file_name": str(
                                                            meta_it.get("file_name") or ""
                                                        ),
                                                        "width": int(ex.get("width") or 0),
                                                        "height": int(ex.get("height") or 0),
                                                        "embedding": ex.get("embedding") or [],
                                                    }
                                                )
                                            else:
                                                failed_dg.append(
                                                    {
                                                        "id": eid,
                                                        "ok": False,
                                                        "error": str(
                                                            ex.get("error") or "特征提取失败"
                                                        ),
                                                    }
                                                )
                                    else:
                                        err_msg = str(resp.get("error") or "特征提取失败")
                                        for ri in req_items:
                                            failed_dg.append(
                                                {"id": ri["id"], "ok": False, "error": err_msg}
                                            )
                            finally:
                                for lf in local_files:
                                    with contextlib.suppress(OSError):
                                        lf.unlink()
                            now = time.monotonic()
                            if now - last_hb >= self.progress_interval:
                                self._heartbeat("inferring")
                                last_hb = now

                    assignments = assign_domain_groups(
                        collected,
                        mode=dg_mode,
                        folder_key_mode=str(params.get("folder_key_mode") or "full"),
                        clusters_per_folder=int(params.get("clusters_per_folder") or 3),
                        max_clusters=int(params.get("max_clusters") or 24),
                        min_cluster_size=int(params.get("min_cluster_size") or 12),
                        size_weight=float(params.get("size_weight") or 0.35),
                    )
                    group_counts: dict[str, int] = {}
                    for entry in collected:
                        dg = assignments.get(entry["id"], "root")
                        group_counts[dg] = group_counts.get(dg, 0) + 1
                        batch.append(
                            {
                                "id": entry["id"],
                                "ok": True,
                                "width": entry["width"],
                                "height": entry["height"],
                                "boxes": [],
                                "domain_group": dg,
                            }
                        )
                        if len(batch) >= 64:
                            flush_batch()
                    for ferr in failed_dg:
                        batch.append(ferr)
                        if len(batch) >= 64:
                            flush_batch()
                    flush_batch()
                    grouped_summary_extra["domain_groups"] = group_counts
                elif use_grouped_anomaly_mode:
                    handled_special = True
                    # Multi-subdomain calibration & optional Pseudo-OK bootstrapping (with zero-OK MuSc fallback).
                    all_items: list[dict[str, Any]] = []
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
                        for item in items:
                            after = max(after, int(item["id"]))
                            all_items.append(item)

                    folder_key_mode = str(params.get("folder_key_mode") or "full")

                    def _group_key_of(it: Mapping[str, Any]) -> str:
                        if group_by in ("", "none"):
                            return "all"
                        rel_or_name = str(it.get("rel_path") or it.get("file_name") or "")
                        if group_by == "folder":
                            return extract_folder_key(rel_or_name, mode=folder_key_mode)
                        dg_val = str(it.get("domain_group") or "").strip()
                        if dg_val:
                            return dg_val
                        return extract_folder_key(rel_or_name, mode=folder_key_mode)

                    groups: dict[str, list[dict[str, Any]]] = {}
                    for it in all_items:
                        groups.setdefault(_group_key_of(it), []).append(it)

                    ext_ok_by_group: dict[str, list[dict[str, Any]]] = {}
                    for om in ok_meta:
                        ogk = om.get("domain_group") or extract_folder_key(
                            str(om.get("rel_path") or om.get("file_name") or ""),
                            mode=folder_key_mode,
                        )
                        ext_ok_by_group.setdefault(ogk, []).append(om)

                    min_ok = max(2, int(params.get("bootstrap_min_ok") or 20))
                    max_ok = max(min_ok, int(params.get("bootstrap_max_ok") or 60))
                    keep_ratio = float(params.get("bootstrap_keep_ratio") or 0.70)
                    fallback_mode = (
                        str(params.get("bootstrap_fallback", "musc") or "musc").strip().lower()
                    )
                    group_reports: dict[str, dict[str, Any]] = {}

                    for g_idx, (g_key, g_items) in enumerate(sorted(groups.items())):
                        if self._cancel.is_set():
                            raise TaskFailed("训练节点正在停止，预标注已中断", retryable=True)
                        self._heartbeat("calibrating")
                        last_hb = time.monotonic()
                        boot_dir = work_dir / f"boot_{g_idx}"
                        matched_ext_ok = ext_ok_by_group.get(g_key) or []
                        use_musc = False
                        use_skip = False
                        group_mode = "external_ok"
                        boot_cal: Any = None
                        boot_used = 0
                        active_fit_paths: list[str] = []

                        try:
                            if not auto_bootstrap_ok:
                                chosen_ext = matched_ext_ok or ok_meta
                                if chosen_ext:
                                    active_ok_meta = chosen_ext
                                    active_fit_paths = [str(m["path"]) for m in chosen_ext]
                                    with self._heartbeat_keepalive("calibrating"):
                                        fit_resp = worker.fit_ok(
                                            active_fit_paths,
                                            item_id=f"fit-{g_idx}",
                                        )
                                    last_hb = time.monotonic()
                                    if not fit_resp.get("ok"):
                                        raise TaskFailed(
                                            f"子域 {g_key} 拟合 OK 记忆库失败：{fit_resp.get('error')}",
                                            retryable=False,
                                        )
                                    group_mode = "external_ok"
                                    boot_used = int(
                                        fit_resp.get("memory_bank_size") or len(chosen_ext)
                                    )
                                    boot_cal = fit_resp.get("calibration")
                                elif fallback_mode == "skip":
                                    use_skip = True
                                    group_mode = "skip"
                                else:
                                    use_musc = True
                                    group_mode = "musc_fallback"
                            elif len(g_items) >= min_ok:
                                cand_limit = min(len(g_items), max(max_ok * 2, 120))
                                if len(g_items) > cand_limit:
                                    step = len(g_items) / float(cand_limit)
                                    cands = [g_items[int(i * step)] for i in range(cand_limit)]
                                else:
                                    cands = list(g_items)
                                boot_dir.mkdir(parents=True, exist_ok=True)
                                cand_paths: list[str] = []
                                cand_meta: list[dict[str, Any]] = []
                                for ci, cit in enumerate(cands):
                                    if self._cancel.is_set():
                                        raise TaskFailed(
                                            "训练节点正在停止，预标注已中断", retryable=True
                                        )
                                    cid = int(cit["id"])
                                    cfname = Path(str(cit.get("file_name") or f"{cid}.jpg")).name
                                    cdst = boot_dir / f"{ci:04d}_{cid}_{cfname}"
                                    try:
                                        _download_file(
                                            self.client, self.node_key, str(cit["url"]), cdst
                                        )
                                        cand_paths.append(str(cdst))
                                        cand_meta.append(
                                            {
                                                "id": cid,
                                                "dataset_id": cit.get("dataset_id"),
                                                "image_id": cit.get("image_id"),
                                                "path": str(cdst),
                                            }
                                        )
                                    except Exception:
                                        continue
                                    finally:
                                        now_cal = time.monotonic()
                                        if now_cal - last_hb >= self.progress_interval:
                                            self._heartbeat("calibrating")
                                            last_hb = now_cal
                                if len(cand_paths) >= 2:
                                    self._heartbeat("calibrating")
                                    last_hb = time.monotonic()
                                    with self._heartbeat_keepalive("calibrating"):
                                        boot_resp = worker.bootstrap_ok(
                                            cand_paths,
                                            keep_ratio=keep_ratio,
                                            max_ok=max_ok,
                                            item_id=f"boot-{g_idx}",
                                        )
                                    last_hb = time.monotonic()
                                    if not boot_resp.get("ok"):
                                        raise TaskFailed(
                                            f"子域 {g_key} 伪 OK 自举失败：{boot_resp.get('error')}",
                                            retryable=False,
                                        )
                                    sel_indices = boot_resp.get("selected_indices") or []
                                    active_ok_meta = [
                                        cand_meta[si]
                                        for si in sel_indices
                                        if isinstance(si, int) and 0 <= si < len(cand_meta)
                                    ]
                                    active_fit_paths = [str(m["path"]) for m in active_ok_meta]
                                    group_mode = "bootstrap_ok"
                                    boot_used = int(
                                        boot_resp.get("memory_bank_size") or len(active_ok_meta)
                                    )
                                    boot_cal = boot_resp.get("calibration")
                                elif fallback_mode == "skip":
                                    use_skip = True
                                    group_mode = "skip"
                                else:
                                    use_musc = True
                                    group_mode = "musc_fallback"
                            elif fallback_mode == "skip":
                                use_skip = True
                                group_mode = "skip"
                            else:
                                chosen_ext = matched_ext_ok or (
                                    ok_meta if fallback_mode == "external_ok" else []
                                )
                                if chosen_ext:
                                    active_ok_meta = chosen_ext
                                    active_fit_paths = [str(m["path"]) for m in chosen_ext]
                                    with self._heartbeat_keepalive("calibrating"):
                                        fit_resp = worker.fit_ok(
                                            active_fit_paths,
                                            item_id=f"fit-ext-{g_idx}",
                                        )
                                    last_hb = time.monotonic()
                                    if fit_resp.get("ok"):
                                        group_mode = "external_ok"
                                        boot_used = int(
                                            fit_resp.get("memory_bank_size") or len(chosen_ext)
                                        )
                                        boot_cal = fit_resp.get("calibration")
                                    else:
                                        use_musc = True
                                        group_mode = "musc_fallback"
                                else:
                                    use_musc = True
                                    group_mode = "musc_fallback"

                            group_reports[g_key] = {
                                "count": len(g_items),
                                "mode": group_mode,
                                "ok_used": boot_used,
                                "threshold": (
                                    boot_cal.get("threshold")
                                    if isinstance(boot_cal, dict)
                                    else None
                                ),
                            }

                            if use_skip:
                                active_ok_meta = []
                                for item in g_items:
                                    batch.append(
                                        {
                                            "id": int(item["id"]),
                                            "ok": True,
                                            "boxes": [],
                                            "fallback": "skip",
                                        }
                                    )
                                    if len(batch) >= FLUSH_COUNT:
                                        flush_batch()
                                flush_batch()
                            elif use_musc:
                                active_ok_meta = []
                                musc_chunk = max(chunk_size, min(64, min_ok))
                                m_chunks = [
                                    g_items[offset : offset + musc_chunk]
                                    for offset in range(0, len(g_items), musc_chunk)
                                ]
                                if (
                                    len(m_chunks) >= 2
                                    and len(m_chunks[-1]) == 1
                                    and musc_chunk >= 3
                                ):
                                    m_chunks[-1].insert(0, m_chunks[-2].pop())
                                for c_i, chunk in enumerate(m_chunks):
                                    req_items = []
                                    local_files: list[Path] = []
                                    failed_early: list[dict[str, Any]] = []
                                    for item in chunk:
                                        if self._cancel.is_set():
                                            raise TaskFailed(
                                                "训练节点正在停止，预标注已中断", retryable=True
                                            )
                                        item_id = int(item["id"])
                                        fname = Path(
                                            str(item.get("file_name") or f"{item_id}.jpg")
                                        ).name
                                        local_img = img_dir / f"{item_id}_{fname}"
                                        in_boxes = item.get("boxes") or []
                                        input_boxes_total += len(in_boxes)
                                        try:
                                            _download_file(
                                                self.client,
                                                self.node_key,
                                                str(item["url"]),
                                                local_img,
                                            )
                                            local_files.append(local_img)
                                            req_items.append(
                                                {
                                                    "id": item_id,
                                                    "path": str(local_img),
                                                    "boxes": in_boxes,
                                                }
                                            )
                                        except Exception as exc:
                                            failed_early.append(
                                                {"id": item_id, "ok": False, "error": str(exc)}
                                            )
                                    try:
                                        if req_items:
                                            mresp = worker.infer_musc_fallback(
                                                req_items, item_id=f"musc-{g_idx}-{c_i}"
                                            )
                                            if mresp.get("ok"):
                                                chunk_results = list(mresp.get("results") or [])
                                            else:
                                                err_msg = str(
                                                    mresp.get("error") or "零 OK MuSc 降级推理失败"
                                                )
                                                chunk_results = [
                                                    {
                                                        "id": ri["id"],
                                                        "ok": False,
                                                        "error": err_msg,
                                                    }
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
                                            output_boxes_total += len(res.get("boxes") or [])
                                            masks_total += sum(
                                                1 for m in (res.get("masks_b64") or []) if m
                                            )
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
                                # Map (dataset_id, image_id) -> index in active_ok_meta so an image
                                # bootstrapped into the pseudo-OK bank never selects itself as OK ref.
                                ok_self_index: dict[tuple[Any, Any], int] = {}
                                for ok_pos, om in enumerate(active_ok_meta):
                                    if om.get("image_id") is not None:
                                        ok_self_index[
                                            (om.get("dataset_id"), om.get("image_id"))
                                        ] = ok_pos
                                for item in g_items:
                                    if self._cancel.is_set():
                                        raise TaskFailed(
                                            "训练节点正在停止，预标注已中断", retryable=True
                                        )
                                    item_id = int(item["id"])
                                    fname = Path(
                                        str(item.get("file_name") or f"{item_id}.jpg")
                                    ).name
                                    local_img = img_dir / f"{item_id}_{fname}"
                                    in_boxes = item.get("boxes") or []
                                    in_points = item.get("points") or []
                                    input_boxes_total += len(in_boxes)
                                    self_idx = ok_self_index.get(
                                        (item.get("dataset_id"), item.get("image_id"))
                                    )
                                    infer_params = (
                                        {"_exclude_ok_index": self_idx}
                                        if self_idx is not None
                                        else None
                                    )
                                    try:
                                        _download_file(
                                            self.client, self.node_key, str(item["url"]), local_img
                                        )
                                        res = worker.infer(
                                            item_id,
                                            str(local_img),
                                            in_boxes,
                                            params=infer_params,
                                            points=in_points or None,
                                        )
                                    except Exception as exc:
                                        res = {"id": item_id, "ok": False, "error": str(exc)}
                                        if (
                                            not worker.alive or worker.cancelled
                                        ) and not self._cancel.is_set():
                                            worker.close()
                                            worker, _ = start_worker()
                                            if active_fit_paths:
                                                worker.fit_ok(
                                                    active_fit_paths,
                                                    item_id=f"refit-{g_idx}",
                                                )
                                    finally:
                                        with contextlib.suppress(OSError):
                                            local_img.unlink()
                                    if res.get("ok"):
                                        enrich_nearest_ok(
                                            res,
                                            item.get("dataset_id"),
                                            item.get("image_id"),
                                        )
                                        output_boxes_total += len(res.get("boxes") or [])
                                        masks_total += sum(
                                            1 for m in (res.get("masks_b64") or []) if m
                                        )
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
                            shutil.rmtree(boot_dir, ignore_errors=True)
                    grouped_summary_extra["groups"] = group_reports

                while not handled_special and not self._cancel.is_set():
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
                            if (
                                model_key == "opencv"
                                and _as_bool(params.get("skip_if_no_boxes"), False)
                                and not in_boxes
                            ):
                                res = {
                                    "id": item_id,
                                    "ok": True,
                                    "boxes": [],
                                    "max_score": 0.0,
                                    "scalars": {
                                        "box_count": 0,
                                        "skipped_empty_boxes": True,
                                    },
                                }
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
                                continue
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
                                    rel_path=(
                                        str(item.get("rel_path") or "") or None
                                        if model_key == "opencv"
                                        else None
                                    ),
                                    file_name=(
                                        str(item.get("file_name") or "") or None
                                        if model_key == "opencv"
                                        else None
                                    ),
                                    domain_group=(
                                        str(item.get("domain_group") or "") or None
                                        if model_key == "opencv"
                                        else None
                                    ),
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
            if grouped_summary_extra:
                summary.update(grouped_summary_extra)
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

            invoke_model_path: str | None = None
            if model_key == "yolo":
                model_url = str(self.task.get("model_url") or "").strip()
                wm = (
                    self.task.get("warehouse_model")
                    if isinstance(self.task.get("warehouse_model"), dict)
                    else {}
                )
                if not model_url:
                    raise TaskFailed(
                        "YOLO 单图调用缺少仓库模型下载地址（model_url）", retryable=False
                    )
                fname = Path(str(wm.get("file_name") or "model.pt")).name or "model.pt"
                model_dst = work_dir / "model" / fname
                _download_file(self.client, self.node_key, model_url, model_dst, timeout=600.0)
                invoke_model_path = str(model_dst)
                params["_model_path"] = invoke_model_path
                if wm.get("task"):
                    params["_model_task"] = str(wm["task"])
                if wm.get("yolo_version"):
                    params["_yolo_version"] = str(wm["yolo_version"])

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
                if invoke_model_path:
                    spec["model_path"] = invoke_model_path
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
                    rel_path=(
                        str(self.task.get("rel_path") or "") or None
                        if model_key == "opencv"
                        else None
                    ),
                    file_name=(
                        str(self.task.get("file_name") or "") or None
                        if model_key == "opencv"
                        else None
                    ),
                    domain_group=(
                        str(self.task.get("domain_group") or "") or None
                        if model_key == "opencv"
                        else None
                    ),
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
