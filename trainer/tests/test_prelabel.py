"""智能预标注训练节点模块测试：虚拟环境路由、能力探测、批量步骤与单图调用子进程协议。"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

from trainmaster_trainer import prelabel
from trainmaster_trainer.prelabel import registry, worker
from trainmaster_trainer.prelabel import tasks as prelabel_tasks


class _DummyClient:
    def __init__(
        self,
        *,
        pages: list[dict[str, Any]] | None = None,
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.pages = list(pages or [])
        self.files = dict(files or {})
        self.posts: list[tuple[str, Any]] = []
        self.gets: list[str] = []

    def get(
        self, path: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0
    ) -> Any:
        self.gets.append(path)
        if "/images" in path:
            return self.pages.pop(0) if self.pages else {"items": [], "remaining": 0}
        if "/weights/" in path:
            return {"items": [], "total": 0}
        return {}

    def post(
        self,
        path: str,
        payload: Any,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        self.posts.append((path, payload))
        return {"ok": True, "lease_seconds": 90}

    def download(
        self,
        path: str,
        dest: Path,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> None:
        dest.write_bytes(self.files.get(path, b"fake-image-bytes"))


def _fake_worker_script(tmp_path: Path) -> list[str]:
    script_path = tmp_path / "fake_prelabel_worker.py"
    script_path.write_text(
        """
import json, os, sys

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
ok_count = len(spec.get("ok_paths") or [])
sys.stdout.write(json.dumps({
    "ready": True,
    "model": spec["model"],
    "device": spec.get("device") or "cpu",
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "ok_count": ok_count,
}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    cmd = req.get("cmd")
    if cmd == "fit_ok":
        ok_count = len(req.get("ok_paths") or [])
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "ok_count": ok_count}) + "\\n")
        sys.stdout.flush()
        continue
    if cmd == "clear_ok":
        ok_count = 0
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "ok_count": 0}) + "\\n")
        sys.stdout.flush()
        continue
    out = {
        "id": req["id"],
        "ok": True,
        "width": 640,
        "height": 480,
        "boxes": [
            {
                "x1": 10.0,
                "y1": 20.0,
                "x2": 110.0,
                "y2": 120.0,
                "label": (req.get("params") or spec.get("params") or {}).get("caption") or "defect",
                "score": 0.91,
                "source_model": spec["model"],
            }
        ],
        "max_score": 0.91,
        "meta": {"ok_count": ok_count, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
    }
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return [sys.executable, str(script_path)]


def test_resolve_models_dir_and_venv(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    data_dir.mkdir()
    state_dir.mkdir()

    assert (
        registry.resolve_models_dir(data_dir, state_dir, env={}) == data_dir / "prelabel" / "models"
    )
    custom = tmp_path / "custom-models"
    assert (
        registry.resolve_models_dir(
            data_dir, state_dir, env={"TM_PRELABEL_MODELS_DIR": str(custom)}
        )
        == custom
    )

    venvs = tmp_path / "venvs"
    locate_py = venvs / "prelabel-locate" / "bin" / "python"
    locate_py.parent.mkdir(parents=True)
    locate_py.write_text("#!/bin/sh\n", encoding="utf-8")

    assert registry.resolve_python_for_model("locateanything", venvs_dir=venvs) == str(locate_py)
    assert (
        registry.resolve_python_for_model("dinov2", venvs_dir=venvs, fallback="/usr/bin/py")
        == "/usr/bin/py"
    )


def test_probe_capabilities(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "dinov2_vits14_pretrain.pth").write_bytes(b"weights")

    def fake_probe(_py: str, mods: tuple[str, ...]) -> list[str]:
        return [m for m in mods if m == "anomalib"]

    caps = registry.probe_capabilities(
        models_dir, venvs_dir=tmp_path / "no-venvs", module_probe=fake_probe
    )
    assert set(caps.keys()) == {"dinov2", "groundingdino", "sam3", "locateanything", "anomalib"}
    assert caps["dinov2"]["runtime_ready"] is True
    assert caps["dinov2"]["weights_ready"] is True
    assert caps["sam3"]["runtime_ready"] is True
    assert caps["sam3"]["weights_ready"] is False
    assert caps["anomalib"]["runtime_ready"] is False
    assert "anomalib" in caps["anomalib"]["missing"]


def test_parse_locate_output() -> None:
    raw = (
        '```json\n[{"bbox_2d": [0.1, 0.2, 0.5, 0.6], "label": "scratch", "score": 0.88}, '
        '{"point_2d": [0.25, 0.75]}]\n```'
    )
    boxes, points = worker._parse_locate_output(raw, 1000, 500, default_label="defect")
    assert len(boxes) == 1
    assert boxes[0]["x1"] == 100.0
    assert boxes[0]["y1"] == 100.0
    assert boxes[0]["x2"] == 500.0
    assert boxes[0]["y2"] == 300.0
    assert boxes[0]["label"] == "scratch"
    assert points == [[250.0, 375.0]]


def test_prelabel_step_task_end_to_end(tmp_path: Path) -> None:
    models_dir = tmp_path / "data" / "prelabel" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "dinov2_vits14_pretrain.pth").write_bytes(b"weights")

    client = _DummyClient(
        pages=[
            {
                "items": [
                    {
                        "id": 101,
                        "file_name": "ng_1.jpg",
                        "url": "/img/101",
                        "boxes": [],
                    },
                    {
                        "id": 102,
                        "file_name": "ng_2.jpg",
                        "url": "/img/102",
                        "boxes": [],
                    },
                ],
                "remaining": 2,
            },
            {"items": [], "remaining": 0},
        ]
    )
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 7,
        "step_index": 0,
        "model": "dinov2",
        "params": {"max_boxes": 2},
        "ok_images": [{"id": 1, "file_name": "ok_1.jpg", "url": "/ok/1"}],
        "images_url": "/api/v1/compute/agent/prelabel/jobs/7/steps/0/images",
        "weights_url": "/api/v1/compute/agent/prelabel/weights/dinov2",
        "progress_url": "/api/v1/compute/agent/prelabel/jobs/7/steps/0/progress",
        "results_url": "/api/v1/compute/agent/prelabel/jobs/7/steps/0/results",
        "complete_url": "/api/v1/compute/agent/prelabel/jobs/7/steps/0/complete",
        "fail_url": "/api/v1/compute/agent/prelabel/jobs/7/steps/0/fail",
    }

    runner = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="nk-1",
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        command=_fake_worker_script(tmp_path),
    )
    status = runner.run()
    assert status == "succeeded"

    results_posts = [p for path, p in client.posts if path.endswith("/results")]
    assert len(results_posts) == 1
    assert len(results_posts[0]["results"]) == 2
    assert results_posts[0]["results"][0]["boxes"][0]["label"] == "defect"

    complete_posts = [p for path, p in client.posts if path.endswith("/complete")]
    assert len(complete_posts) == 1
    assert complete_posts[0]["output_boxes"] == 2
    assert not (tmp_path / "state" / "work" / "prelabel-step-7-0").exists()


def test_prelabel_invoke_task_end_to_end(tmp_path: Path) -> None:
    models_dir = tmp_path / "data" / "prelabel" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "groundingdino_swint_ogc.pth").write_bytes(b"weights")
    (models_dir / "bert-base-uncased").mkdir()
    (models_dir / "bert-base-uncased" / "config.json").write_text("{}", encoding="utf-8")

    client = _DummyClient()
    task = {
        "kind": prelabel.KIND_INVOKE,
        "id": 99,
        "model": "groundingdino",
        "params": {"caption": "scratch . dent"},
        "image_b64": base64.b64encode(b"fake-jpg").decode("ascii"),
        "weights_url": "/api/v1/compute/agent/prelabel/weights/groundingdino",
        "complete_url": "/api/v1/compute/agent/prelabel/invocations/99/complete",
        "fail_url": "/api/v1/compute/agent/prelabel/invocations/99/fail",
    }

    runner = prelabel_tasks.PrelabelInvokeTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="nk-1",
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        command=_fake_worker_script(tmp_path),
    )
    assert runner.run() == "succeeded"
    complete_posts = [p for path, p in client.posts if path.endswith("/complete")]
    assert len(complete_posts) == 1
    assert complete_posts[0]["model"] == "groundingdino"
    assert complete_posts[0]["boxes"][0]["label"] == "scratch . dent"


def test_device_isolation_and_port_range_parsing() -> None:
    import pytest

    from trainmaster_trainer.config import parse_port_range

    assert parse_port_range("18100-18120") == (18100, 18120)
    assert parse_port_range("18200") == (18200, 18200)
    with pytest.raises(ValueError):
        parse_port_range("invalid")

    assert prelabel_tasks.resolve_cuda_visible_devices("cuda:1", None) == ("1", "cuda:0")
    assert prelabel_tasks.resolve_cuda_visible_devices("2", "0,2,3") == (
        "3",
        "cuda:0",
    )
    assert prelabel_tasks.resolve_cuda_visible_devices("cpu", None) == ("", "cpu")
    assert prelabel_tasks.resolve_cuda_visible_devices("", None) == (None, None)


def test_parse_multipart_form_data() -> None:
    from trainmaster_trainer.prelabel.serve import parse_multipart_form_data

    boundary = "----TestBoundary123"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="params"\r\n\r\n'
        '{"caption":"scratch"}\r\n'
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="test.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
        "PNGDATA\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    fields, files = parse_multipart_form_data(f"multipart/form-data; boundary={boundary}", body)
    assert fields["params"] == ['{"caption":"scratch"}']
    assert len(files["file"]) == 1
    assert files["file"][0] == ("test.png", b"PNGDATA")


def _pick_free_local_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_served_model_instance_http_api_and_auth(tmp_path: Path) -> None:
    import json
    import time
    import urllib.error
    import urllib.request

    from trainmaster_trainer.prelabel.serve import ServedModelInstance

    models_dir = tmp_path / "data" / "prelabel" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "dinov2_vits14_pretrain.pth").write_bytes(b"weights")

    port = _pick_free_local_port()
    spec = {
        "id": 42,
        "name": "DINOv2 Test Service",
        "model": "dinov2",
        "device": "cpu",
        "port": port,
        "config_version": 1,
        "idle_timeout_minutes": 0,
        "default_params": {"caption": "default_defect"},
        "ok_images": [],
        "weights_url": "/api/v1/compute/agent/prelabel/weights/dinov2",
        "auth_enabled": True,
        "api_key": "tm_pl_test_secret",
    }

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    inst = ServedModelInstance(
        spec,
        client=_DummyClient(),  # type: ignore[arg-type]
        node_key="nk-serve",
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        worker_command=_fake_worker_script(tmp_path),
        bind_host="127.0.0.1",
    )
    inst.start()
    try:
        # Wait until running (max 5s).
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and inst.status != "running":
            time.sleep(0.05)
        assert inst.status == "running", f"instance failed to start: {inst.error}"

        base = f"http://127.0.0.1:{port}"

        # 1. GET /health (no auth required)
        with opener.open(f"{base}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "running" and health["ready"] is True

        # 2. GET /info & /docs
        with opener.open(f"{base}/info", timeout=5) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        assert info["model"] == "dinov2" and info["port"] == port and info["auth_enabled"] is True

        with opener.open(f"{base}/docs", timeout=5) as resp:
            docs_html = resp.read().decode("utf-8")
        assert "POST /predict" in docs_html

        # 3. POST /predict without API key -> 401
        req_unauth = urllib.request.Request(
            f"{base}/predict",
            data=json.dumps({"image_b64": base64.b64encode(b"img").decode("ascii")}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener.open(req_unauth, timeout=5)
            raise AssertionError("expected HTTP 401 without API key")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # 4. POST /predict JSON with Bearer token & per-request params override
        req_json = urllib.request.Request(
            f"{base}/predict",
            data=json.dumps(
                {
                    "image_b64": base64.b64encode(b"img").decode("ascii"),
                    "params": {"caption": "edge_chip"},
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer tm_pl_test_secret",
            },
            method="POST",
        )
        with opener.open(req_json, timeout=5) as resp:
            pred = json.loads(resp.read().decode("utf-8"))
        assert pred["ok"] is True
        assert pred["boxes"][0]["label"] == "edge_chip"

        # 5. POST /v1/predict multipart/form-data with X-API-Key
        boundary = "----ServBoundary"
        mp_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="sample.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
            "FAKEPNG\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        req_mp = urllib.request.Request(
            f"{base}/v1/predict",
            data=mp_body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "X-API-Key": "tm_pl_test_secret",
            },
            method="POST",
        )
        with opener.open(req_mp, timeout=5) as resp:
            pred_mp = json.loads(resp.read().decode("utf-8"))
        assert pred_mp["ok"] is True
        assert pred_mp["boxes"][0]["label"] == "default_defect"

        # 6. POST /memory-bank & DELETE /memory-bank
        req_mb = urllib.request.Request(
            f"{base}/memory-bank",
            data=json.dumps(
                {
                    "ok_images_b64": [
                        base64.b64encode(b"ok1").decode("ascii"),
                        base64.b64encode(b"ok2").decode("ascii"),
                    ]
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer tm_pl_test_secret",
            },
            method="POST",
        )
        with opener.open(req_mb, timeout=5) as resp:
            mb_res = json.loads(resp.read().decode("utf-8"))
        assert mb_res["ok"] is True and mb_res["memory_bank_size"] == 2
        assert inst.snapshot()["memory_bank_size"] == 2

        req_del = urllib.request.Request(
            f"{base}/memory-bank",
            headers={"X-API-Key": "tm_pl_test_secret"},
            method="DELETE",
        )
        with opener.open(req_del, timeout=5) as resp:
            del_res = json.loads(resp.read().decode("utf-8"))
        assert del_res["ok"] is True and del_res["memory_bank_size"] == 0
        assert inst.snapshot()["memory_bank_size"] == 0
        assert inst.snapshot()["requests_total"] == 2
    finally:
        inst.stop()
        assert inst.status == "stopped"


def test_serve_manager_gpu_avoidance(tmp_path: Path) -> None:
    from trainmaster_trainer.prelabel.serve import PrelabelServeManager

    class _FakeInst:
        def __init__(self, device: str, active: bool) -> None:
            self.device = device
            self.active = active

    gpus_metrics = [
        {"index": 0, "memory_total_bytes": 24 << 30, "memory_used_bytes": 2 << 30},
        {"index": 1, "memory_total_bytes": 24 << 30, "memory_used_bytes": 6 << 30},
    ]
    mgr = PrelabelServeManager(
        client=_DummyClient(),  # type: ignore[arg-type]
        node_key="nk-1",
        registration=object(),
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        gpu_metrics_provider=lambda: gpus_metrics,
    )
    mgr._instances = {  # noqa: SLF001
        1: _FakeInst("cuda:0", True),  # type: ignore[dict-item]
        2: _FakeInst("cuda:1", False),  # type: ignore[dict-item]
    }
    assert mgr.occupied_gpu_indices() == {0}

    # Prefer non-occupied GPU #1 over occupied GPU #0 even if #0 has slightly more free VRAM.
    assert mgr.pick_preferred_device() == "cuda:1"

    # If all GPUs are occupied, pick the one with most free VRAM.
    mgr._instances[2] = _FakeInst("cuda:1", True)  # type: ignore[assignment]
    assert mgr.pick_preferred_device() == "cuda:0"
