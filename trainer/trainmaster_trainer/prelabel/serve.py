"""预标注常驻模型服务管理器：将指定预标注模型常驻在指定 GPU（或 CPU）上，
并通过独立开放的 HTTP 端口直接对外提供推理 API（兼容 JSON 与 multipart/form-data）。

设计要点：
- 零额外第三方依赖：基于 Python 标准库 ThreadingHTTPServer 与 email.parser 实现，
  兼容现有训练节点 Docker 镜像与 Linux/Windows 裸机节点。
- 严格遵守常驻进程不导入 torch 原则：每个模型实例在各自的隔离 venv 子进程
  （PrelabelWorkerProcess）中加载，通过 CUDA_VISIBLE_DEVICES 精确隔离到用户选定的显卡。
- 独立于 TaskWorker：作为后台守护线程运行，不阻塞 YOLO 训练、审图推理、评估与导出任务，
  同时通过 occupied_gpu_indices() 让未指定卡的预标注任务自动避开已被常驻服务占用的显卡。
"""

from __future__ import annotations

import base64
import contextlib
import email.parser
import email.policy
import hmac
import html
import json
import logging
import shutil
import socket
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..backoff import Backoff
from ..client import ApiError, Client, TransportError
from .registry import MODEL_SPECS, resolve_models_dir
from .tasks import PrelabelWorkerProcess, _download_file, _sync_weights_if_needed

log = logging.getLogger(__name__)

DESIRED_SERVICES_PATH = "/api/v1/compute/agent/prelabel/services/desired"
STATUS_SERVICES_PATH = "/api/v1/compute/agent/prelabel/services/status"
DESIRED_WAIT_SECONDS = 15
DESIRED_TIMEOUT_MARGIN = 15.0
STATUS_REPORT_INTERVAL = 10.0
WATCHDOG_INTERVAL = 2.0
MAX_CRASH_RETRIES = 3
RETRY_BACKOFFS = (2.0, 5.0, 10.0)
MAX_HTTP_BODY_BYTES = 64 << 20  # 64 MiB
UNSUPPORTED_RETRY = 300.0
SERVE_WORK_PREFIX = "prelabel-serve-"


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def parse_multipart_form_data(
    content_type: str, body: bytes
) -> tuple[dict[str, list[str]], dict[str, list[tuple[str, bytes]]]]:
    """使用标准库 email.parser 解析 RFC 7578 multipart/form-data（兼容 Python 3.12+）。"""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header + body)
    fields: dict[str, list[str]] = {}
    files: dict[str, list[tuple[str, bytes]]] = {}
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        if filename is not None:
            files.setdefault(str(name), []).append((str(filename), bytes(payload)))
        else:
            charset = part.get_content_charset() or "utf-8"
            text = bytes(payload).decode(charset, errors="replace")
            fields.setdefault(str(name), []).append(text)
    return fields, files


def _decode_b64_bytes(raw: str) -> bytes:
    s = raw.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def _extract_cuda_index(device: str) -> int | None:
    d = (device or "").strip().lower()
    if d.startswith("cuda:"):
        tail = d.split(":", 1)[1]
        if tail.isdigit():
            return int(tail)
    elif d.isdigit():
        return int(d)
    return None


def _render_docs_html(info: dict[str, Any]) -> str:
    name = html.escape(str(info.get("name") or info.get("model") or "Prelabel Service"))
    model = html.escape(str(info.get("model") or ""))
    device = html.escape(str(info.get("device") or "cpu"))
    port = int(info.get("port") or 0)
    auth_enabled = bool(info.get("auth_enabled"))
    auth_hdr = " \\\n  -H 'Authorization: Bearer <API_KEY>'" if auth_enabled else ""
    needs_ok = model in ("dinov2", "dinov3", "anomalib", "musc")
    ok_section = ""
    if needs_ok:
        ok_section = f"""
<h2>OK 正样本记忆库接口（{model} 专属）</h2>
<pre><code># 上传 OK 正样本图并刷新特征记忆库
curl -X POST http://&lt;节点IP&gt;:{port}/memory-bank{auth_hdr} \\
  -F "files=@ok_01.jpg" \\
  -F "files=@ok_02.jpg"

# 清空当前记忆库
curl -X DELETE http://&lt;节点IP&gt;:{port}/memory-bank{auth_hdr}</code></pre>
"""
    ok_rows = (
        "<tr><td><code>POST /memory-bank</code></td>"
        "<td>上传 OK 正样本并刷新特征记忆库（multipart 或 JSON）</td></tr>\n"
        "    <tr><td><code>DELETE /memory-bank</code></td>"
        "<td>清空当前特征记忆库</td></tr>"
        if needs_ok
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{name} · API 文档</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    max-width: 860px; margin: 32px auto; padding: 0 20px; color: #1f2937; line-height: 1.6;
  }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  h2 {{ font-size: 16px; margin-top: 28px; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
  .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 20px; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 12px; background: #eef2ff; color: #3730a3; margin-right: 6px;
  }}
  pre {{
    background: #111827; color: #f9fafb; padding: 14px 16px;
    border-radius: 8px; overflow-x: auto; font-size: 13px;
  }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; }}
  th {{ background: #f9fafb; }}
</style>
</head>
<body>
  <h1>{name}</h1>
  <div class="meta">
    <span class="badge">模型: {model}</span>
    <span class="badge">设备: {device}</span>
    <span class="badge">端口: {port}</span>
    <span class="badge">鉴权: {"Bearer / X-API-Key" if auth_enabled else "未开启"}</span>
  </div>
  <h2>接口列表</h2>
  <table>
    <tr><th>方法与路径</th><th>说明</th></tr>
    <tr><td><code>GET /health</code></td><td>健康检查、就绪状态与累计调用统计</td></tr>
    <tr><td><code>GET /info</code></td><td>查询模型配置、默认参数与接口元信息</td></tr>
    <tr>
      <td><code>POST /predict</code>（或 <code>/v1/predict</code>）</td>
      <td>执行单图推理，支持 <code>multipart/form-data</code> 文件直传与
      <code>application/json</code>（<code>image_b64</code>）</td>
    </tr>
    {ok_rows}
  </table>
  <h2>cURL 调用示例（文件直传）</h2>
  <pre><code>curl -X POST http://&lt;节点IP&gt;:{port}/predict{auth_hdr} \\
  -F "file=@sample.jpg" \\
  -F 'params={html.escape(json.dumps(info.get("default_params") or {}, ensure_ascii=False))}'</code></pre>
  <h2>cURL 调用示例（JSON Base64）</h2>
  <pre><code>curl -X POST http://&lt;节点IP&gt;:{port}/predict{auth_hdr} \\
  -H "Content-Type: application/json" \\
  -d '{{"image_b64":"&lt;BASE64_IMAGE&gt;","params":{{}}}}'</code></pre>
  {ok_section}
</body>
</html>
"""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class ServedModelInstance:
    """管理单个对外开放端口的常驻预标注模型服务实例。"""

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        client: Client,
        node_key: str,
        state_dir: Path,
        data_dir: Path | None,
        serve_host: str | None = None,
        on_change: Callable[[], None] | None = None,
        worker_command: Sequence[str] | None = None,
        bind_host: str = "0.0.0.0",
        startup_timeout: float = 300.0,
        image_timeout: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.spec = dict(spec)
        self.id = int(spec["id"])
        self.config_version = int(spec.get("config_version", 1))
        self.model = str(spec["model"])
        self.name = str(spec.get("name") or self.model)
        self.device = str(spec.get("device") or "cuda:0")
        self.port = int(spec["port"])
        self.idle_timeout_minutes = int(spec.get("idle_timeout_minutes") or 0)
        self.default_params = dict(spec.get("default_params") or {})
        self.auth_enabled = bool(spec.get("auth_enabled"))
        self.api_key = str(spec.get("api_key") or "")

        self.client = client
        self.node_key = node_key
        self.state_dir = state_dir
        self.data_dir = data_dir
        self.serve_host = serve_host or ""
        self._on_change = on_change
        self.worker_command = list(worker_command) if worker_command is not None else None
        self.bind_host = bind_host
        self.startup_timeout = startup_timeout
        self.image_timeout = image_timeout
        self._clock = clock
        self._wall_clock = wall_clock

        self.work_dir = state_dir / "work" / f"{SERVE_WORK_PREFIX}{self.id}-{self.config_version}"
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._http_thread: threading.Thread | None = None
        self._server: _ReusableThreadingHTTPServer | None = None
        self._worker: PrelabelWorkerProcess | None = None

        self.status = "starting"
        self.actual_device = ""
        self.memory_bank_size = 0
        self.requests_total = 0
        self._total_latency_ms = 0.0
        self.last_request_at: str | None = None
        self.restart_count = 0
        self.idle_stopped = False
        self.error = ""
        self.error_detail = ""
        self.log_tail = ""
        self._started_mono = self._clock()
        self._last_activity_mono = self._clock()
        self._models_dir: Path | None = None
        self._ok_paths: list[str] = []

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name=f"prelabel-serve-{self.id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._shutdown_http()
        self._shutdown_worker()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10.0)
        shutil.rmtree(self.work_dir, ignore_errors=True)
        with self._lock:
            if self.status not in ("stopped", "failed"):
                self.status = "stopped"

    @property
    def active(self) -> bool:
        with self._lock:
            return self.status in ("starting", "syncing_weights", "loading", "running")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = (
                round(self._total_latency_ms / self.requests_total, 2)
                if self.requests_total > 0
                else 0.0
            )
            tail = self.log_tail
            worker = self._worker
            if worker is not None:
                live_tail = worker.stderr_tail()
                if live_tail:
                    tail = live_tail
            return {
                "id": self.id,
                "config_version": self.config_version,
                "status": self.status,
                "actual_device": self.actual_device,
                "advertised_host": self.serve_host,
                "memory_bank_size": self.memory_bank_size,
                "requests_total": self.requests_total,
                "avg_latency_ms": avg_ms,
                "last_request_at": self.last_request_at,
                "restart_count": self.restart_count,
                "idle_stopped": self.idle_stopped,
                "error": self.error,
                "error_detail": self.error_detail,
                "log_tail": tail[-12000:] if tail else "",
            }

    def _set_state(
        self,
        status: str,
        *,
        error: str = "",
        error_detail: str = "",
        idle_stopped: bool = False,
    ) -> None:
        with self._lock:
            self.status = status
            self.error = error
            self.error_detail = error_detail
            if idle_stopped:
                self.idle_stopped = True
            if self._worker is not None:
                live_tail = self._worker.stderr_tail()
                if live_tail:
                    self.log_tail = live_tail
        if self._on_change is not None:
            with contextlib.suppress(Exception):
                self._on_change()

    def _run(self) -> None:
        try:
            shutil.rmtree(self.work_dir, ignore_errors=True)
            self.work_dir.mkdir(parents=True, exist_ok=True)

            # 1. Sync weights if not already present locally.
            self._set_state("syncing_weights")
            models_dir = resolve_models_dir(self.data_dir, self.state_dir)
            weights_url = str(self.spec.get("weights_url") or "")
            if weights_url:
                models_dir = _sync_weights_if_needed(
                    self.client,
                    self.node_key,
                    self.model,
                    weights_url,
                    models_dir,
                    self.state_dir,
                )
            self._models_dir = models_dir

            if self._stop.is_set():
                return

            # 2. Download optional pre-bound OK reference samples.
            ok_dir = self.work_dir / "ok_bank"
            ok_paths: list[str] = []
            for idx, ok_item in enumerate(self.spec.get("ok_images") or []):
                if self._stop.is_set():
                    return
                url = str(ok_item.get("url") or "")
                if not url:
                    continue
                fname = Path(str(ok_item.get("file_name") or f"ok_{idx}.jpg")).name
                dst = ok_dir / f"{idx:04d}_{fname}"
                _download_file(self.client, self.node_key, url, dst)
                ok_paths.append(str(dst))
            self._ok_paths = ok_paths

            # 3. Load model worker process (with bounded retries).
            if not self._start_worker_with_retries():
                return

            if self._stop.is_set():
                return

            # 4. Bind and serve HTTP port.
            self._start_http()
            self._started_mono = self._clock()
            self._last_activity_mono = self._clock()
            self._set_state("running")
            log.info(
                "prelabel model service #%d (%s) listening on %s:%d (device=%s)",
                self.id,
                self.model,
                self.bind_host,
                self.port,
                self.actual_device or self.device,
            )

            # 5. Watchdog loop: detect unexpected worker crashes & idle timeout.
            while not self._stop.wait(WATCHDOG_INTERVAL):
                if self._check_idle_timeout():
                    return
                worker = self._worker
                if worker is None or not worker.alive:
                    if self._stop.is_set():
                        return
                    log.warning("prelabel model service #%d worker exited unexpectedly", self.id)
                    if not self._recover_worker():
                        return
        except OSError as exc:
            log.error("prelabel model service #%d bind/io error: %s", self.id, exc)
            self._shutdown_http()
            self._shutdown_worker()
            self._set_state("failed", error=f"监听端口 {self.port} 失败：{exc}")
        except Exception as exc:
            log.exception("prelabel model service #%d failed", self.id)
            tail = self._worker.stderr_tail() if self._worker else ""
            self._shutdown_http()
            self._shutdown_worker()
            self._set_state("failed", error=str(exc), error_detail=tail)

    def _spawn_worker_once(self) -> None:
        self._set_state("loading")
        worker = PrelabelWorkerProcess(
            model_key=self.model,
            state_dir=self.state_dir,
            device=self.device,
            command=self.worker_command,
            startup_timeout=self.startup_timeout,
            image_timeout=self.image_timeout,
        )
        with self._lock:
            self._worker = worker
        ready = worker.start(
            {
                "model": self.model,
                "models_dir": str(
                    self._models_dir or resolve_models_dir(self.data_dir, self.state_dir)
                ),
                "params": self.default_params,
                "ok_paths": list(self._ok_paths),
            }
        )
        with self._lock:
            # Show logical requested GPU (e.g. cuda:1) when isolated via CUDA_VISIBLE_DEVICES,
            # or fall back to what the worker reported (e.g. cpu).
            reported_dev = str(ready.get("device") or "")
            if reported_dev == "cpu" or not self.device:
                self.actual_device = reported_dev or self.device
            else:
                self.actual_device = self.device
            self.memory_bank_size = int(ready.get("memory_bank_size") or len(self._ok_paths))

    def _start_worker_with_retries(self) -> bool:
        last_err = ""
        last_detail = ""
        for attempt in range(MAX_CRASH_RETRIES + 1):
            if self._stop.is_set():
                return False
            try:
                self._spawn_worker_once()
                return True
            except Exception as exc:
                last_err = str(exc)
                last_detail = self._worker.stderr_tail() if self._worker else ""
                self._shutdown_worker()
                if attempt >= MAX_CRASH_RETRIES:
                    break
                with self._lock:
                    self.restart_count += 1
                delay = RETRY_BACKOFFS[min(attempt, len(RETRY_BACKOFFS) - 1)]
                log.warning(
                    "prelabel service #%d failed to load (attempt %d/%d): %s; retrying in %.1fs",
                    self.id,
                    attempt + 1,
                    MAX_CRASH_RETRIES + 1,
                    last_err,
                    delay,
                )
                if self._stop.wait(delay):
                    return False
        self._set_state("failed", error=last_err, error_detail=last_detail)
        return False

    def _recover_worker(self) -> bool:
        with self._infer_lock:
            if self._worker is not None and self._worker.alive:
                return True
            self._shutdown_worker()
            while self.restart_count < MAX_CRASH_RETRIES and not self._stop.is_set():
                with self._lock:
                    self.restart_count += 1
                    attempt = self.restart_count
                delay = RETRY_BACKOFFS[min(attempt - 1, len(RETRY_BACKOFFS) - 1)]
                self._set_state("loading", error=f"推理进程意外退出，正在第 {attempt} 次自动恢复…")
                if self._stop.wait(delay):
                    return False
                try:
                    self._spawn_worker_once()
                    self._set_state("running")
                    return True
                except Exception as exc:
                    tail = self._worker.stderr_tail() if self._worker else ""
                    self._shutdown_worker()
                    if attempt >= MAX_CRASH_RETRIES:
                        self._shutdown_http()
                        self._set_state(
                            "failed",
                            error=f"推理进程连续崩溃 {MAX_CRASH_RETRIES} 次，已停止恢复：{exc}",
                            error_detail=tail,
                        )
                        return False
            self._shutdown_http()
            self._set_state("failed", error=f"推理进程崩溃次数已达上限（{MAX_CRASH_RETRIES} 次）")
            return False

    def _check_idle_timeout(self) -> bool:
        if self.idle_timeout_minutes <= 0:
            return False
        idle_sec = self._clock() - self._last_activity_mono
        if idle_sec < self.idle_timeout_minutes * 60:
            return False
        log.info(
            "prelabel model service #%d reached idle timeout (%d min), shutting down",
            self.id,
            self.idle_timeout_minutes,
        )
        self._shutdown_http()
        self._shutdown_worker()
        self._set_state("stopped", idle_stopped=True)
        return True

    def _start_http(self) -> None:
        instance = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                log.debug("serve #%d: " + format, instance.id, *args)

            def _send_cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key"
                )

            def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_html(self, code: int, body: str) -> None:
                raw = body.encode("utf-8")
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                if not instance.auth_enabled or not instance.api_key:
                    return True
                auth = (self.headers.get("Authorization") or "").strip()
                token = ""
                if auth.lower().startswith("bearer "):
                    token = auth[7:].strip()
                if not token:
                    token = (self.headers.get("X-API-Key") or "").strip()
                if token and hmac.compare_digest(token, instance.api_key):
                    return True
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {
                        "ok": False,
                        "error": "未授权：请提供正确的 Authorization: Bearer <key> 或 X-API-Key 请求头",
                    },
                )
                return False

            def _read_body(self) -> bytes | None:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks = bytearray()
                    while True:
                        size_line = self.rfile.readline(64)
                        if not size_line:
                            break
                        size_token = size_line.split(b";", 1)[0].strip()
                        try:
                            chunk_size = int(size_token, 16)
                        except ValueError:
                            self._send_json(
                                HTTPStatus.BAD_REQUEST,
                                {"ok": False, "error": "分块传输格式无效"},
                            )
                            return None
                        if chunk_size == 0:
                            while True:
                                trailer = self.rfile.readline(4096)
                                if not trailer or trailer in (b"\r\n", b"\n"):
                                    break
                            break
                        if len(chunks) + chunk_size > MAX_HTTP_BODY_BYTES:
                            self._send_json(
                                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                {
                                    "ok": False,
                                    "error": f"请求体过大（上限 {MAX_HTTP_BODY_BYTES // (1 << 20)} MiB）",
                                },
                            )
                            return None
                        chunks.extend(self.rfile.read(chunk_size))
                        self.rfile.readline(4)
                    return bytes(chunks)

                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    return b""
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Content-Length 无效"}
                    )
                    return None
                if length < 0 or length > MAX_HTTP_BODY_BYTES:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {
                            "ok": False,
                            "error": f"请求体过大（上限 {MAX_HTTP_BODY_BYTES // (1 << 20)} MiB）",
                        },
                    )
                    return None
                return self.rfile.read(length)

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path.rstrip("/") or "/"
                if path in ("/", "/docs"):
                    self._send_html(HTTPStatus.OK, _render_docs_html(instance._info_payload()))
                    return
                if path == "/health":
                    payload = instance._health_payload()
                    code = HTTPStatus.OK if payload["ready"] else HTTPStatus.SERVICE_UNAVAILABLE
                    self._send_json(code, payload)
                    return
                if path == "/info":
                    self._send_json(HTTPStatus.OK, instance._info_payload())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路径：{path}"})

            def do_POST(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path.rstrip("/")
                if path in ("/predict", "/v1/predict"):
                    if not self._check_auth():
                        return
                    body = self._read_body()
                    if body is None:
                        return
                    code, resp = instance.handle_predict(
                        self.headers.get("Content-Type") or "", body
                    )
                    self._send_json(code, resp)
                    return
                if path == "/memory-bank":
                    if not self._check_auth():
                        return
                    body = self._read_body()
                    if body is None:
                        return
                    code, resp = instance.handle_memory_bank_set(
                        self.headers.get("Content-Type") or "", body
                    )
                    self._send_json(code, resp)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路径：{path}"})

            def do_DELETE(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path.rstrip("/")
                if path == "/memory-bank":
                    if not self._check_auth():
                        return
                    code, resp = instance.handle_memory_bank_clear()
                    self._send_json(code, resp)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路径：{path}"})

        server = _ReusableThreadingHTTPServer((self.bind_host, self.port), Handler)
        self._server = server
        self._http_thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.5},
            name=f"prelabel-http-{self.id}",
            daemon=True,
        )
        self._http_thread.start()

    def _shutdown_http(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            with contextlib.suppress(Exception):
                server.shutdown()
            with contextlib.suppress(Exception):
                server.server_close()

    def _shutdown_worker(self) -> None:
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is not None:
            tail = worker.stderr_tail()
            if tail:
                with self._lock:
                    self.log_tail = tail
            with contextlib.suppress(Exception):
                worker.close()

    def _health_payload(self) -> dict[str, Any]:
        snap = self.snapshot()
        ready = snap["status"] == "running" and self._worker is not None and self._worker.alive
        return {
            "ok": ready,
            "ready": ready,
            "status": snap["status"],
            "id": self.id,
            "name": self.name,
            "model": self.model,
            "device": snap["actual_device"] or self.device,
            "port": self.port,
            "auth_enabled": self.auth_enabled,
            "memory_bank_size": snap["memory_bank_size"],
            "uptime_seconds": round(max(0.0, self._clock() - self._started_mono), 1),
            "requests_total": snap["requests_total"],
            "avg_latency_ms": snap["avg_latency_ms"],
        }

    def _info_payload(self) -> dict[str, Any]:
        endpoints = [
            "GET /health",
            "GET /info",
            "GET /docs",
            "POST /predict",
            "POST /v1/predict",
        ]
        if self.model in ("dinov2", "dinov3", "anomalib", "musc"):
            endpoints.extend(["POST /memory-bank", "DELETE /memory-bank"])
        return {
            "id": self.id,
            "name": self.name,
            "model": self.model,
            "device": self.actual_device or self.device,
            "port": self.port,
            "auth_enabled": self.auth_enabled,
            "default_params": self.default_params,
            "memory_bank_size": self.memory_bank_size,
            "endpoints": endpoints,
        }

    def handle_predict(self, content_type: str, body: bytes) -> tuple[int, dict[str, Any]]:
        self._last_activity_mono = self._clock()
        started = self._clock()
        ct_lower = content_type.lower()

        img_bytes: bytes | None = None
        boxes: list[dict[str, Any]] = []
        points: list[list[float]] = []
        params: dict[str, Any] = {}
        ok_bytes_list: list[bytes] = []

        try:
            if "multipart/form-data" in ct_lower:
                fields, files = parse_multipart_form_data(content_type, body)
                file_entries = files.get("file") or files.get("image") or []
                if file_entries:
                    img_bytes = file_entries[0][1]
                elif fields.get("image_b64"):
                    img_bytes = _decode_b64_bytes(fields["image_b64"][0])
                if fields.get("params") and fields["params"][0].strip():
                    parsed_p = json.loads(fields["params"][0])
                    if isinstance(parsed_p, dict):
                        params = parsed_p
                if fields.get("boxes") and fields["boxes"][0].strip():
                    parsed_b = json.loads(fields["boxes"][0])
                    if isinstance(parsed_b, list):
                        boxes = parsed_b
                if fields.get("points") and fields["points"][0].strip():
                    parsed_pt = json.loads(fields["points"][0])
                    if isinstance(parsed_pt, list):
                        points = parsed_pt
                for key in ("ok_files", "ok_images", "ok_file"):
                    for _, raw in files.get(key) or []:
                        if raw:
                            ok_bytes_list.append(raw)
            else:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON 请求体必须为对象"}
                raw_b64 = str(data.get("image_b64") or "")
                if raw_b64:
                    img_bytes = _decode_b64_bytes(raw_b64)
                if isinstance(data.get("params"), dict):
                    params = data["params"]
                if isinstance(data.get("boxes"), list):
                    boxes = data["boxes"]
                if isinstance(data.get("points"), list):
                    points = data["points"]
                if isinstance(data.get("ok_images_b64"), list):
                    for item in data["ok_images_b64"]:
                        if isinstance(item, str) and item.strip():
                            ok_bytes_list.append(_decode_b64_bytes(item))
        except Exception as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"解析请求失败：{exc}"}

        if not img_bytes:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": "请通过 multipart 字段 file（或 JSON 字段 image_b64）上传待检测图片",
            }

        req_dir = self.work_dir / f"req-{uuid.uuid4().hex[:12]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            target_path = req_dir / "target.img"
            target_path.write_bytes(img_bytes)
            ok_paths: list[str] = []
            for idx, ok_raw in enumerate(ok_bytes_list):
                p = req_dir / f"ok_{idx:03d}.img"
                p.write_bytes(ok_raw)
                ok_paths.append(str(p))

            with self._infer_lock:
                worker = self._worker
                if worker is None or not worker.alive:
                    return HTTPStatus.SERVICE_UNAVAILABLE, {
                        "ok": False,
                        "error": "模型推理进程正在加载或恢复中，请稍后重试",
                    }
                out = worker.infer(
                    uuid.uuid4().hex[:8],
                    str(target_path),
                    boxes,
                    params=params or None,
                    ok_paths=ok_paths or None,
                    points=points or None,
                )

            elapsed = max(0.0, self._clock() - started)
            self._last_activity_mono = self._clock()
            if not out.get("ok"):
                return HTTPStatus.UNPROCESSABLE_ENTITY, {
                    "ok": False,
                    "error": str(out.get("error") or "推理失败"),
                }

            with self._lock:
                self.requests_total += 1
                self._total_latency_ms += elapsed * 1000.0
                self.last_request_at = _utc_iso(self._wall_clock())

            payload: dict[str, Any] = {
                "ok": True,
                "model": self.model,
                "device": self.actual_device or self.device,
                "width": int(out.get("width", 0)),
                "height": int(out.get("height", 0)),
                "boxes": out.get("boxes") or [],
                "points": out.get("points") or [],
                "masks_b64": out.get("masks_b64") or [],
                "max_score": out.get("max_score"),
                "heatmap_b64": out.get("heatmap_b64") or "",
                "mask_overlay_b64": out.get("mask_overlay_b64") or "",
                "elapsed_seconds": round(elapsed, 4),
            }
            if out.get("raw_heatmap_b64"):
                payload["raw_heatmap_b64"] = out["raw_heatmap_b64"]
                if out.get("raw_heatmap_shape"):
                    payload["raw_heatmap_shape"] = out["raw_heatmap_shape"]
            if out.get("nearest_ok_index") is not None:
                payload["nearest_ok_index"] = out["nearest_ok_index"]
            if out.get("nearest_ok_score") is not None:
                payload["nearest_ok_score"] = out["nearest_ok_score"]
            if out.get("aligned") is not None:
                payload["aligned"] = bool(out["aligned"])
            if out.get("scalars") is not None:
                payload["scalars"] = out["scalars"]
            return HTTPStatus.OK, payload
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"推理执行异常：{exc}"}
        finally:
            shutil.rmtree(req_dir, ignore_errors=True)

    def handle_memory_bank_set(self, content_type: str, body: bytes) -> tuple[int, dict[str, Any]]:
        if self.model not in ("dinov2", "dinov3", "anomalib", "musc"):
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": f"模型 {self.model} 不需要 OK 特征记忆库",
            }
        self._last_activity_mono = self._clock()
        ok_raw_list: list[bytes] = []
        try:
            if "multipart/form-data" in content_type.lower():
                _, files = parse_multipart_form_data(content_type, body)
                for key in ("files", "file", "ok_files", "images"):
                    for _, raw in files.get(key) or []:
                        if raw:
                            ok_raw_list.append(raw)
            else:
                data = json.loads(body.decode("utf-8") or "{}")
                for item in data.get("ok_images_b64") or data.get("images_b64") or []:
                    if isinstance(item, str) and item.strip():
                        ok_raw_list.append(_decode_b64_bytes(item))
        except Exception as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"解析 OK 样本请求失败：{exc}"}

        if not ok_raw_list:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": "请至少上传 1 张 OK 正常样本图（multipart 字段 files 或 JSON 字段 ok_images_b64）",
            }

        ok_dir = self.work_dir / "ok_bank"
        shutil.rmtree(ok_dir, ignore_errors=True)
        ok_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for idx, raw in enumerate(ok_raw_list):
            p = ok_dir / f"ok_{idx:04d}.img"
            p.write_bytes(raw)
            paths.append(str(p))

        try:
            with self._infer_lock:
                worker = self._worker
                if worker is None or not worker.alive:
                    return HTTPStatus.SERVICE_UNAVAILABLE, {
                        "ok": False,
                        "error": "模型服务尚未就绪",
                    }
                res = worker.fit_ok(paths)
            if not res.get("ok"):
                return HTTPStatus.UNPROCESSABLE_ENTITY, {
                    "ok": False,
                    "error": str(res.get("error") or "构建 OK 记忆库失败"),
                }
            count = int(res.get("memory_bank_size") or len(paths))
            with self._lock:
                self._ok_paths = paths
                self.memory_bank_size = count
            if self._on_change is not None:
                with contextlib.suppress(Exception):
                    self._on_change()
            resp_payload: dict[str, Any] = {"ok": True, "memory_bank_size": count}
            if res.get("calibration") is not None:
                resp_payload["calibration"] = res["calibration"]
            return HTTPStatus.OK, resp_payload
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)}

    def handle_memory_bank_clear(self) -> tuple[int, dict[str, Any]]:
        if self.model not in ("dinov2", "dinov3", "anomalib", "musc"):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"模型 {self.model} 不支持记忆库"}
        self._last_activity_mono = self._clock()
        try:
            with self._infer_lock:
                worker = self._worker
                if worker is None or not worker.alive:
                    return HTTPStatus.SERVICE_UNAVAILABLE, {
                        "ok": False,
                        "error": "模型服务尚未就绪",
                    }
                res = worker.clear_ok()
            if not res.get("ok"):
                return HTTPStatus.INTERNAL_SERVER_ERROR, {
                    "ok": False,
                    "error": str(res.get("error") or "清空失败"),
                }
            with self._lock:
                self._ok_paths = []
                self.memory_bank_size = 0
            if self._on_change is not None:
                with contextlib.suppress(Exception):
                    self._on_change()
            return HTTPStatus.OK, {"ok": True, "memory_bank_size": 0}
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)}


class PrelabelServeManager:
    """后台守护管理器：同步平台期望的模型部署列表、维护常驻服务进程与开放端口，并定时回报实时状态。"""

    def __init__(
        self,
        *,
        client: Client,
        node_key: str,
        registration: Any,
        state_dir: Path,
        data_dir: Path | None = None,
        serve_host: str | None = None,
        serve_port_min: int = 18100,
        serve_port_max: int = 18199,
        worker_command: Sequence[str] | None = None,
        gpu_metrics_provider: Callable[[], list[dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.node_key = node_key
        self.registration = registration
        self.state_dir = state_dir
        self.data_dir = data_dir
        self.serve_host = serve_host or ""
        self.serve_port_min = serve_port_min
        self.serve_port_max = serve_port_max
        self.worker_command = list(worker_command) if worker_command is not None else None
        self._gpu_metrics_provider = gpu_metrics_provider
        self._clock = clock
        self._wall_clock = wall_clock

        self._stop = threading.Event()
        self._report_dirty = threading.Event()
        self._lock = threading.Lock()
        self._instances: dict[int, ServedModelInstance] = {}
        self._thread: threading.Thread | None = None
        self._reporter_thread: threading.Thread | None = None
        self._backoff = Backoff()
        self._boot_synced = False
        self._unsupported = False

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None:
                return False
            self._thread = threading.Thread(
                target=self._run, name="prelabel-serve-sync", daemon=True
            )
            self._reporter_thread = threading.Thread(
                target=self._report_loop, name="prelabel-serve-report", daemon=True
            )
        self._thread.start()
        self._reporter_thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self._report_dirty.set()
        with self._lock:
            instances = list(self._instances.values())
            self._instances.clear()
        for inst in instances:
            with contextlib.suppress(Exception):
                inst.stop()

    def join(self, timeout: float = 10.0) -> None:
        for t in (self._thread, self._reporter_thread):
            if t is not None and t.is_alive():
                t.join(timeout=min(timeout, 2.0))

    def occupied_gpu_indices(self) -> set[int]:
        """返回当前正在运行/启动中的常驻预标注模型服务所占用的物理 GPU 序号集合。"""
        out: set[int] = set()
        with self._lock:
            instances = list(self._instances.values())
        for inst in instances:
            if not inst.active:
                continue
            idx = _extract_cuda_index(inst.device)
            if idx is not None:
                out.add(idx)
        return out

    def pick_preferred_device(self) -> str | None:
        """为未指定显卡的按需预标注任务挑选最合适的 GPU：优先避开被常驻服务占用的显卡，其次选剩余显存最大的卡。"""
        if self._gpu_metrics_provider is None:
            return None
        try:
            gpus = self._gpu_metrics_provider() or []
        except Exception:
            return None
        if not gpus:
            return None
        occupied = self.occupied_gpu_indices()
        if not occupied and len(gpus) == 1:
            return None

        def _free_bytes(g: Mapping[str, Any]) -> int:
            total = g.get("memory_total_bytes")
            used = g.get("memory_used_bytes")
            if isinstance(total, (int, float)) and isinstance(used, (int, float)):
                return max(0, int(total - used))
            return 0

        candidates = [g for g in gpus if isinstance(g.get("index"), int)]
        if not candidates:
            return None
        unoccupied = [g for g in candidates if int(g["index"]) not in occupied]
        pool = unoccupied if unoccupied else candidates
        best = max(pool, key=lambda g: (_free_bytes(g), -int(g["index"])))
        return f"cuda:{int(best['index'])}"

    def _mark_dirty(self) -> None:
        self._report_dirty.set()

    def _run(self) -> None:
        log.debug("prelabel serve manager started")
        while not self._stop.is_set():
            try:
                epoch = self.registration.wait_registered(1.0)
                if epoch is None:
                    continue
                if self._boot_synced:
                    path = f"{DESIRED_SERVICES_PATH}?wait_seconds={DESIRED_WAIT_SECONDS}"
                    timeout = DESIRED_WAIT_SECONDS + DESIRED_TIMEOUT_MARGIN
                else:
                    path = f"{DESIRED_SERVICES_PATH}?boot=1"
                    timeout = 30.0
                resp = self.client.get(path, headers={"X-Node-Key": self.node_key}, timeout=timeout)
                self._boot_synced = True
                self._unsupported = False
                self._backoff.reset()
                items = resp.get("items") or []
                self.reconcile(items)
                self._mark_dirty()
            except ApiError as exc:
                if exc.status == 404 and exc.code == "unknown_node":
                    self.registration.registration_lost(epoch)
                    continue
                if exc.status in (404, 405, 501):
                    if not self._unsupported:
                        log.debug("platform does not support prelabel model serving endpoints yet")
                        self._unsupported = True
                    self._stop.wait(UNSUPPORTED_RETRY)
                    continue
                log.debug(
                    "sync desired prelabel services failed: HTTP %s %s", exc.status, exc.message
                )
                self._stop.wait(self._backoff.next())
            except TransportError as exc:
                log.debug("sync desired prelabel services transport error: %s", exc)
                self._stop.wait(self._backoff.next())
            except Exception:
                log.exception("unexpected error in prelabel serve manager")
                self._stop.wait(self._backoff.next())
        log.debug("prelabel serve manager stopped")

    def reconcile(self, desired_list: Sequence[Mapping[str, Any]]) -> None:
        desired_by_id: dict[int, Mapping[str, Any]] = {}
        for item in desired_list:
            sid = int(item["id"])
            desired_by_id[sid] = item

        to_stop: list[ServedModelInstance] = []
        to_start: list[ServedModelInstance] = []
        stopped_reports: list[dict[str, Any]] = []

        with self._lock:
            # 1. Tear down instances removed from DB or changed to desired_state != running or config_version changed.
            for sid in list(self._instances.keys()):
                inst = self._instances[sid]
                spec = desired_by_id.get(sid)
                if spec is None:
                    to_stop.append(self._instances.pop(sid))
                    continue
                want_running = str(spec.get("desired_state") or "") == "running"
                want_ver = int(spec.get("config_version", 1))
                if not want_running or inst.config_version != want_ver:
                    to_stop.append(self._instances.pop(sid))
                    if not want_running:
                        stopped_reports.append(
                            {
                                "id": sid,
                                "config_version": want_ver,
                                "status": "stopped",
                                "actual_device": inst.actual_device,
                                "advertised_host": self.serve_host,
                                "memory_bank_size": 0,
                                "requests_total": inst.requests_total,
                                "avg_latency_ms": 0.0,
                                "restart_count": inst.restart_count,
                            }
                        )

            # 2. Spawn new desired-running instances.
            for sid, spec in desired_by_id.items():
                if str(spec.get("desired_state") or "") != "running":
                    continue
                if sid in self._instances:
                    continue
                if str(spec.get("model") or "") not in MODEL_SPECS:
                    continue
                inst = ServedModelInstance(
                    spec,
                    client=self.client,
                    node_key=self.node_key,
                    state_dir=self.state_dir,
                    data_dir=self.data_dir,
                    serve_host=self.serve_host,
                    on_change=self._mark_dirty,
                    worker_command=self.worker_command,
                    clock=self._clock,
                    wall_clock=self._wall_clock,
                )
                self._instances[sid] = inst
                to_start.append(inst)

        # Stop old instances BEFORE starting replacements so port rebinds cleanly.
        for inst in to_stop:
            with contextlib.suppress(Exception):
                inst.stop()
        if stopped_reports:
            self._post_status(stopped_reports)
        for inst in to_start:
            inst.start()

    def _report_loop(self) -> None:
        while not self._stop.is_set():
            self._report_dirty.wait(timeout=STATUS_REPORT_INTERVAL)
            self._report_dirty.clear()
            if self._stop.is_set():
                break
            if self.registration.wait_registered(0.0) is None:
                continue
            with self._lock:
                reports = [inst.snapshot() for inst in self._instances.values()]
            if not reports and not self._boot_synced:
                continue
            self._post_status(reports)

    def _post_status(self, reports: list[dict[str, Any]]) -> None:
        payload = {
            "serve_host": self.serve_host,
            "serve_port_min": self.serve_port_min,
            "serve_port_max": self.serve_port_max,
            "services": reports,
        }
        try:
            self.client.post(
                STATUS_SERVICES_PATH,
                payload,
                headers={"X-Node-Key": self.node_key},
                timeout=15.0,
            )
        except (ApiError, TransportError) as exc:
            log.debug("report prelabel services status failed: %s", exc)
        except Exception:
            log.debug("report prelabel services status error", exc_info=True)


def check_port_available(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False
