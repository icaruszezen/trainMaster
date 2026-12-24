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

def _make_item_out(req_id, params_override=None, batch_size=1):
    p = params_override or spec.get("params") or {}
    return {
        "id": req_id,
        "ok": True,
        "width": 640,
        "height": 480,
        "boxes": [
            {
                "x1": 10.0,
                "y1": 20.0,
                "x2": 110.0,
                "y2": 120.0,
                "label": p.get("caption") or "defect",
                "score": 0.91,
                "source_model": spec["model"],
            }
        ],
        "max_score": 0.91,
        "meta": {
            "ok_count": ok_count,
            "batch_size": batch_size,
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
    }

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
    if cmd == "infer_batch":
        items = req.get("items") or []
        results = [_make_item_out(it["id"], it.get("params"), batch_size=len(items)) for it in items]
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "results": results}) + "\\n")
        sys.stdout.flush()
        continue
    out = _make_item_out(req["id"], req.get("params"))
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

    core_py = venvs / "prelabel-core" / "bin" / "python"
    core_py.parent.mkdir(parents=True)
    core_py.write_text("#!/bin/sh\n", encoding="utf-8")

    def always_ok(_p: str, _m: tuple[str, ...]) -> list[str]:
        return []

    assert registry.resolve_python_for_model(
        "locateanything", venvs_dir=venvs, module_probe=always_ok
    ) == str(locate_py)
    # wevisone falls back to prelabel-core when prelabel-vlm is absent.
    assert registry.resolve_python_for_model(
        "wevisone", venvs_dir=venvs, module_probe=always_ok
    ) == str(core_py)
    assert (
        registry.resolve_python_for_model(
            "anomalib", venvs_dir=venvs, fallback="/usr/bin/py", module_probe=always_ok
        )
        == "/usr/bin/py"
    )
    # When prelabel-core exists on disk but lacks cv2, opencv must skip it and pick the working fallback.
    assert (
        registry.resolve_python_for_model(
            "opencv",
            venvs_dir=venvs,
            fallback="/usr/bin/py-cv",
            module_probe=lambda py, mods: [] if py == "/usr/bin/py-cv" else list(mods),
        )
        == "/usr/bin/py-cv"
    )


def test_probe_capabilities(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "dinov2_vits14_pretrain.pth").write_bytes(b"weights")
    # Alternative SAM 3.1 weight makes sam3 ready.
    (models_dir / "sam3").mkdir()
    (models_dir / "sam3" / "sam3.1_multiplex.pt").write_bytes(b"sam31")
    # Primary YOLOE-26 weight alone makes yoloe26 ready (optional weights absent).
    (models_dir / "yoloe26").mkdir()
    (models_dir / "yoloe26" / "yoloe-26s-seg.pt").write_bytes(b"yoloe26")

    def fake_probe(_py: str, mods: tuple[str, ...]) -> list[str]:
        return [m for m in mods if m == "anomalib"]

    caps = registry.probe_capabilities(
        models_dir, venvs_dir=tmp_path / "no-venvs", module_probe=fake_probe
    )
    assert set(caps.keys()) == {
        "dinov2",
        "dinov3",
        "anomalib",
        "musc",
        "llmdet",
        "groundingdino",
        "yoloe26",
        "wevisone",
        "locateanything",
        "sam2",
        "sam3",
        "opencv",
        "yolo",
        "domain_group",
    }
    assert caps["dinov2"]["runtime_ready"] is True
    assert caps["dinov2"]["weights_ready"] is True
    assert caps["opencv"]["runtime_ready"] is True
    assert caps["opencv"]["weights_ready"] is True
    assert caps["yolo"]["runtime_ready"] is True
    assert caps["yolo"]["weights_ready"] is True
    assert caps["domain_group"]["runtime_ready"] is True
    assert caps["domain_group"]["weights_ready"] is True
    assert caps["sam3"]["runtime_ready"] is True
    assert caps["sam3"]["weights_ready"] is True
    assert caps["yoloe26"]["weights_ready"] is True
    assert caps["sam2"]["weights_ready"] is False
    assert caps["anomalib"]["runtime_ready"] is False
    assert "anomalib" in caps["anomalib"]["missing"]


def test_parse_locate_and_wevisone_output() -> None:
    # 1. Official LocateAnything-3B <box><x1><y1><x2><y2></box> and <box><x><y></box> format.
    official = "scratch: <box><100><200><500><600></box> pinhole: <box><250><750></box>"
    boxes, points = worker._parse_locate_output(official, 1000, 500, default_label="defect")
    assert len(boxes) == 1
    assert boxes[0]["x1"] == 100.0
    assert boxes[0]["y1"] == 100.0
    assert boxes[0]["x2"] == 500.0
    assert boxes[0]["y2"] == 300.0
    assert boxes[0]["label"] == "scratch"
    assert points == [[250.0, 375.0]]

    # 2. JSON fallback remains supported.
    raw = (
        '```json\n[{"bbox_2d": [0.1, 0.2, 0.5, 0.6], "label": "scratch", "score": 0.88}, '
        '{"point_2d": [0.25, 0.75]}]\n```'
    )
    boxes2, points2 = worker._parse_locate_output(raw, 1000, 500, default_label="defect")
    assert len(boxes2) == 1 and boxes2[0]["x1"] == 100.0 and boxes2[0]["y2"] == 300.0
    assert points2 == [[250.0, 375.0]]

    # 3. WeVisOne-VL clean None / <think> rejection.
    w_boxes, w_pts = worker._parse_wevisone_output(
        "<think>检查全图未见缺陷</think>\nNone", 1000, 500, default_label="scratch"
    )
    assert w_boxes == [] and w_pts == []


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


def test_prelabel_step_task_batch_mode_for_musc_and_subspacead(tmp_path: Path) -> None:
    models_dir = tmp_path / "data" / "prelabel" / "models"
    (models_dir / "dinov2_vitb14_timm").mkdir(parents=True)
    (models_dir / "dinov2_vitb14_timm" / "model.safetensors").write_bytes(b"weights")
    (models_dir / "dinov2_vits14_pretrain.pth").write_bytes(b"weights")

    for model_key, params in (
        ("musc", {"batch_size": 2}),
        ("dinov2", {"method": "subspacead", "batch_zero_shot": True, "batch_size": 2}),
    ):
        client = _DummyClient(
            pages=[
                {
                    "items": [
                        {"id": 201, "file_name": "a.jpg", "url": "/img/201", "boxes": []},
                        {"id": 202, "file_name": "b.jpg", "url": "/img/202", "boxes": []},
                        {"id": 203, "file_name": "c.jpg", "url": "/img/203", "boxes": []},
                    ],
                    "remaining": 3,
                },
                {"items": [], "remaining": 0},
            ]
        )
        task = {
            "kind": prelabel.KIND_STEP,
            "id": 11,
            "step_index": 0,
            "model": model_key,
            "params": params,
            "ok_images": [],
            "images_url": "/api/v1/compute/agent/prelabel/jobs/11/steps/0/images",
            "weights_url": f"/api/v1/compute/agent/prelabel/weights/{model_key}",
            "progress_url": "/api/v1/compute/agent/prelabel/jobs/11/steps/0/progress",
            "results_url": "/api/v1/compute/agent/prelabel/jobs/11/steps/0/results",
            "complete_url": "/api/v1/compute/agent/prelabel/jobs/11/steps/0/complete",
            "fail_url": "/api/v1/compute/agent/prelabel/jobs/11/steps/0/fail",
        }
        runner = prelabel_tasks.PrelabelStepTask(
            task,
            client=client,  # type: ignore[arg-type]
            node_key="nk-batch",
            state_dir=tmp_path / f"state-{model_key}",
            data_dir=tmp_path / "data",
            command=_fake_worker_script(tmp_path),
        )
        assert runner.run() == "succeeded"
        results_posts = [p for path, p in client.posts if path.endswith("/results")]
        # 3 items with batch_size=2 -> 2 batch chunks (size 2 and size 1).
        assert len(results_posts) == 2
        assert results_posts[0]["results"][0]["meta"]["batch_size"] == 2
        assert results_posts[1]["results"][0]["meta"]["batch_size"] == 1


def test_locate_prompts_and_anomalib_algorithms() -> None:
    assert (
        worker.LocateAnythingRunner._build_official_prompt("detect", ["scratch", "dent"], "")
        == "Locate all the instances that matches the following description: scratch</c>dent."
    )
    assert (
        worker.LocateAnythingRunner._build_official_prompt("ground", [], "broken pin")
        == "Locate all the instances that match the following description: broken pin."
    )
    assert (
        worker.LocateAnythingRunner._build_official_prompt("point", [], "pinhole")
        == "Point to: pinhole."
    )
    assert (
        worker.LocateAnythingRunner._build_official_prompt("detect_text", [], "")
        == "Detect all the text in box format."
    )
    assert (
        worker.WeVisOneRunner._build_prompt("detection", "scratch, dent")
        == "Locate all the instances that match the following description: scratch. dent."
    )
    assert worker.WeVisOneRunner._build_prompt("point", "pinhole") == "point to: pinhole"
    assert (
        worker.WeVisOneRunner._build_prompt("segmentation", "crack")
        == "Locate the instances that match the following description and provide the alpha mattes: crack"
    )
    for alg in ("patchcore", "anomalydino", "dinomaly", "anomalyvfm", "winclip", "cfa"):
        assert worker.AnomalibRunner._normalize_algorithm(alg) == alg
    assert worker.AnomalibRunner._normalize_algorithm("unknown_alg") == "patchcore"


def test_split_labels_postprocess_and_parsers() -> None:
    # Chinese separators + decimal preservation.
    assert worker._split_labels("划痕，污渍、3.5mm 裂纹; 油污") == [
        "划痕",
        "污渍",
        "3.5mm 裂纹",
        "油污",
    ]

    # _postprocess_grounded_od with MMGroundingDino signature (no input_ids, no text_threshold).
    seen_mm: dict[str, Any] = {}

    class _MMProc:
        def post_process_grounded_object_detection(
            self,
            outputs: Any,
            *,
            threshold: float = 0.25,
            target_sizes: Any = None,
            text_labels: Any = None,
        ) -> list[dict[str, Any]]:
            seen_mm.update(threshold=threshold, target_sizes=target_sizes, text_labels=text_labels)
            return [{"boxes": [], "scores": [], "labels": [0]}]

    res_mm = worker._postprocess_grounded_od(
        _MMProc(),
        outputs=object(),
        input_ids="ignored",
        box_threshold=0.35,
        text_threshold=0.25,
        target_sizes=[(480, 640)],
        text_labels=[["scratch", "dent"]],
    )
    assert res_mm["labels"] == [0]
    assert seen_mm["threshold"] == 0.35
    assert seen_mm["text_labels"] == [["scratch", "dent"]]
    assert worker._resolve_grounded_label(0, ["scratch", "dent"], "defect") == "scratch"
    assert worker._resolve_grounded_label(1, ["scratch", "dent"], "defect") == "dent"
    assert worker._resolve_grounded_label("crack", ["scratch"], "defect") == "crack"

    # WeVisOne <ref> + <OBJ> + multi-box + <point> parsing.
    wevis_text = (
        "<ref>scratch</ref><box><100><200><500><600><OBJ>,<600><200><900><600><OBJ></box> "
        "<ref>pin</ref><point><250><500>,<750><500></point>"
    )
    w_boxes, w_pts = worker._parse_wevisone_output(wevis_text, 1000, 500, default_label="defect")
    assert len(w_boxes) == 2
    assert (
        w_boxes[0]["label"] == "scratch" and w_boxes[0]["x1"] == 100.0 and w_boxes[0]["y2"] == 300.0
    )
    assert (
        w_boxes[1]["label"] == "scratch" and w_boxes[1]["x1"] == 600.0 and w_boxes[1]["x2"] == 900.0
    )
    assert w_pts == [[250.0, 250.0], [750.0, 250.0]]

    # JSON 0-1000 scaling on 640x480 image (with prose [1] citation and inverted coords).
    prose_json = (
        '参考图[1]检测到如下目标：{"bbox_2d": [500, 600, 100, 200], "label": "dent", "score": 0.82}'
    )
    j_boxes, _ = worker._parse_locate_output(prose_json, 640, 480, default_label="defect")
    assert len(j_boxes) == 1
    assert j_boxes[0]["x1"] == 64.0 and j_boxes[0]["y1"] == 96.0
    assert j_boxes[0]["x2"] == 320.0 and j_boxes[0]["y2"] == 288.0
    assert j_boxes[0]["label"] == "dent"

    # Exemplar normalization supports both dicts and [x1, y1, x2, y2] arrays.
    ex = worker._normalize_box_exemplars(
        [{"x1": 50, "y1": 60, "x2": 10, "y2": 20, "label": "scratch"}, [10, 20, 80, 90]],
        default_label="object",
    )
    assert len(ex) == 2
    assert ex[0] == {"x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 60.0, "label": "scratch"}
    assert ex[1] == {"x1": 10.0, "y1": 20.0, "x2": 80.0, "y2": 90.0, "label": "object"}


def test_batch_rebalance_registry_fallback_and_serve_docs(tmp_path: Path) -> None:
    from trainmaster_trainer.prelabel import serve as prelabel_serve

    # 1. Trailing-1 batch chunk rebalance: 5 items with batch_size=4 -> 3 + 2 (no size-1 orphan chunk).
    models_dir = tmp_path / "data" / "prelabel" / "models"
    (models_dir / "dinov2_vitb14_timm").mkdir(parents=True)
    (models_dir / "dinov2_vitb14_timm" / "model.safetensors").write_bytes(b"weights")
    client = _DummyClient(
        pages=[
            {
                "items": [
                    {
                        "id": 300 + i,
                        "file_name": f"img_{i}.jpg",
                        "url": f"/img/{300 + i}",
                        "boxes": [],
                    }
                    for i in range(5)
                ],
                "remaining": 5,
            },
            {"items": [], "remaining": 0},
        ]
    )
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 19,
        "step_index": 0,
        "model": "musc",
        "params": {"batch_size": 4},
        "ok_images": [],
        "images_url": "/api/v1/compute/agent/prelabel/jobs/19/steps/0/images",
        "weights_url": "/api/v1/compute/agent/prelabel/weights/musc",
        "progress_url": "/api/v1/compute/agent/prelabel/jobs/19/steps/0/progress",
        "results_url": "/api/v1/compute/agent/prelabel/jobs/19/steps/0/results",
        "complete_url": "/api/v1/compute/agent/prelabel/jobs/19/steps/0/complete",
        "fail_url": "/api/v1/compute/agent/prelabel/jobs/19/steps/0/fail",
    }
    runner = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="nk-rebalance",
        state_dir=tmp_path / "state-rebalance",
        data_dir=tmp_path / "data",
        command=_fake_worker_script(tmp_path),
    )
    assert runner.run() == "succeeded"
    results_posts = [p for path, p in client.posts if path.endswith("/results")]
    assert [p["results"][0]["meta"]["batch_size"] for p in results_posts] == [3, 2]

    # 2. Registry _path_ready rejects empty weight directories and probe_capabilities checks fallback venvs.
    empty_dir = tmp_path / "models_check" / "llmdet"
    empty_dir.mkdir(parents=True)
    assert registry._path_ready(empty_dir, is_dir=True) is False
    (empty_dir / "config.json").write_bytes(b"{}")
    assert registry._path_ready(empty_dir, is_dir=True) is True

    venvs = tmp_path / "venvs"
    vlm_py = venvs / "prelabel-vlm" / "bin" / "python"
    core_py = venvs / "prelabel-core" / "bin" / "python"
    vlm_py.parent.mkdir(parents=True)
    core_py.parent.mkdir(parents=True)
    vlm_py.write_text("#!/bin/sh\n", encoding="utf-8")
    core_py.write_text("#!/bin/sh\n", encoding="utf-8")

    def probe_only_core(py: str, mods: tuple[str, ...]) -> list[str]:
        return [] if py == str(core_py) else list(mods)

    caps = registry.probe_capabilities(
        tmp_path / "models_check", venvs_dir=venvs, module_probe=probe_only_core
    )
    assert caps["wevisone"]["runtime_ready"] is True
    assert caps["wevisone"]["venv_path"] == str(core_py)

    # 3. Serve docs HTML renders /memory-bank documentation for MuSc.
    docs_html = prelabel_serve._render_docs_html(
        {"model": "musc", "name": "MuSc-0", "device": "cuda:0", "port": 18100}
    )
    assert "/memory-bank" in docs_html


def test_subspacead_and_musc_math_kernels() -> None:
    import importlib.util

    if importlib.util.find_spec("numpy") is None:
        return
    import numpy as np

    rng = np.random.default_rng(42)
    # Normal patches lie strictly in a 2D subspace of 16D space.
    basis_true = np.eye(16, 2, dtype=np.float32)
    normal_coeffs = rng.normal(size=(200, 2)).astype(np.float32)
    normal_patches = normal_coeffs @ basis_true.T + rng.normal(scale=0.01, size=(200, 16)).astype(
        np.float32
    )
    normal_patches /= np.maximum(np.linalg.norm(normal_patches, axis=-1, keepdims=True), 1e-6)

    sub = worker.fit_subspacead_pca(normal_patches, pca_ev=0.98)
    assert sub["components"] < 16

    # Build a query with one strong out-of-subspace anomaly patch.
    query = normal_patches[:10].copy()
    anomaly = np.zeros(16, dtype=np.float32)
    anomaly[10] = 1.0
    query[5] = anomaly
    scores = worker.score_subspacead_pca(query, sub)
    assert float(scores[5]) > 0.7
    assert float(scores[5]) > float(np.max(np.delete(scores, 5))) + 0.3

    # MuSc batch mutual scoring: 4 images (4x4 grid, 8D), image 0 has a localized defect at (2, 2).
    base_grid = np.zeros((4, 4, 8), dtype=np.float32)
    base_grid[:, :, 0] = 1.0
    grids = [base_grid.copy() for _ in range(4)]
    grids[0][2, 2, :] = 0.0
    grids[0][2, 2, 5] = 1.0
    cls_feats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    maps = worker.musc_score_batch(grids, cls_feats, r_list=(1, 3))
    assert len(maps) == 4
    assert float(maps[0][2, 2]) > float(maps[1].max()) + 0.3
    # Single-image fallback works cleanly without crashing.
    single_maps = worker.musc_score_batch([grids[0]], r_list=(1, 3))
    assert len(single_maps) == 1 and float(single_maps[0][2, 2]) > float(np.median(single_maps[0]))


def test_groundingdino_capability_probe_classic_vs_hf(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "groundingdino_swint_ogc.pth").write_bytes(b"weights")
    bert_dir = models_dir / "bert-base-uncased"
    bert_dir.mkdir()
    (bert_dir / "config.json").write_bytes(b"{}")

    # Classic weights present, groundingdino package missing -> runtime_ready MUST be False.
    def probe_missing_gdino(_py: str, mods: tuple[str, ...]) -> list[str]:
        return [m for m in mods if m == "groundingdino"]

    caps_classic = registry.probe_capabilities(
        models_dir, venvs_dir=tmp_path / "no-venvs", module_probe=probe_missing_gdino
    )
    assert caps_classic["groundingdino"]["weights_ready"] is True
    assert caps_classic["groundingdino"]["runtime_ready"] is False
    assert "groundingdino" in caps_classic["groundingdino"]["missing"]
    assert "groundingdino-hf" in caps_classic["groundingdino"]["reason"]

    # Adding HuggingFace groundingdino-hf/ directory removes classic package requirement.
    hf_dir = models_dir / "groundingdino-hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_bytes(b"{}")
    caps_hf = registry.probe_capabilities(
        models_dir, venvs_dir=tmp_path / "no-venvs", module_probe=probe_missing_gdino
    )
    assert caps_hf["groundingdino"]["weights_ready"] is True
    assert caps_hf["groundingdino"]["runtime_ready"] is True
    assert caps_hf["groundingdino"]["missing"] == []


def test_domain_group_clustering_modes() -> None:
    assert worker.extract_folder_key("NG/camera_4_train/001.jpg") == "NG/camera_4_train"
    assert worker.extract_folder_key("single.jpg") == "root"

    # Build 2 camera folders using realistic Go ListStepImages shape: rel_path carries folders,
    # while file_name is only the basename (path.Base(rel_path)).
    items: list[dict[str, Any]] = []
    for i in range(12):
        items.append(
            {
                "id": 100 + i,
                "rel_path": f"NG/cam4/small_{i}.jpg",
                "file_name": f"small_{i}.jpg",
                "width": 400,
                "height": 340,
                "embedding": [1.0, 0.0, 0.0, 0.0],
            }
        )
    for i in range(12):
        items.append(
            {
                "id": 200 + i,
                "rel_path": f"NG/cam4/large_{i}.jpg",
                "file_name": f"large_{i}.jpg",
                "width": 520,
                "height": 500,
                "embedding": [0.0, 1.0, 0.0, 0.0],
            }
        )
    for i in range(16):
        items.append(
            {
                "id": 300 + i,
                "rel_path": f"NG/cam5/uni_{i}.jpg",
                "file_name": f"uni_{i}.jpg",
                "width": 450,
                "height": 420,
                "embedding": [0.0, 0.0, 1.0, 0.0],
            }
        )

    # 1. folder mode must use rel_path (NOT basename file_name which would collapse to "root").
    by_folder = worker.assign_domain_groups(items, mode="folder")
    assert by_folder[100] == "NG/cam4"
    assert by_folder[200] == "NG/cam4"
    assert by_folder[300] == "NG/cam5"

    # 2. folder_and_visual (and legacy alias "hybrid") splits cam4 into 2 pure clusters and keeps cam5 unsplit.
    for m in ("folder_and_visual", "hybrid"):
        mixed = worker.assign_domain_groups(
            items, mode=m, clusters_per_folder=3, min_cluster_size=8
        )
        cam4_small_groups = {mixed[100 + i] for i in range(12)}
        cam4_large_groups = {mixed[200 + i] for i in range(12)}
        cam5_groups = {mixed[300 + i] for i in range(16)}
        assert len(cam4_small_groups) == 1
        assert len(cam4_large_groups) == 1
        assert cam4_small_groups != cam4_large_groups
        assert cam5_groups == {"NG/cam5"}

    # 3. auto_visual (and legacy alias "visual_kmeans") separates all 3 specs cleanly.
    for m in ("auto_visual", "visual_kmeans"):
        vis = worker.assign_domain_groups(items, mode=m, max_clusters=3, min_cluster_size=8)
        assert len({vis[100], vis[200], vis[300]}) == 3


def test_prelabel_step_yolo_domain_group_and_bootstrap_ok(tmp_path: Path) -> None:
    # Build a fake worker that supports yolo, domain_group (extract_embeddings),
    # bootstrap_ok, infer_musc_fallback, and reports thread-cap env vars.
    fake_script = tmp_path / "fake_triage_worker.py"
    fake_script.write_text(
        """
import json, os, sys
from pathlib import Path

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
model = spec["model"]
sys.stdout.write(json.dumps({
    "ready": True,
    "model": model,
    "device": "cpu",
    "omp": os.environ.get("OMP_NUM_THREADS", ""),
    "openblas": os.environ.get("OPENBLAS_NUM_THREADS", ""),
    "model_path_exists": bool(spec.get("model_path") and Path(spec["model_path"]).is_file()),
}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    cmd = req.get("cmd")
    if cmd == "extract_embeddings":
        out = []
        for it in req.get("items") or []:
            emb = [1.0, 0.0, 0.0] if "small" in it["path"] else [0.0, 1.0, 0.0]
            out.append({"id": it["id"], "ok": True, "width": 400, "height": 350, "embedding": emb})
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "results": out}) + "\\n")
        sys.stdout.flush()
        continue
    if cmd == "bootstrap_ok":
        cands = req.get("candidate_paths") or []
        keep = max(1, int(len(cands) * float(req.get("keep_ratio", 0.7))))
        sys.stdout.write(json.dumps({
            "id": req["id"],
            "ok": True,
            "selected_indices": list(range(keep)),
            "memory_bank_size": keep,
            "calibration": {"method": "p99", "threshold": 0.42},
        }) + "\\n")
        sys.stdout.flush()
        continue
    if cmd == "infer_musc_fallback":
        out = []
        for it in req.get("items") or []:
            out.append({
                "id": it["id"],
                "ok": True,
                "width": 400,
                "height": 350,
                "boxes": [
                    {
                        "x1": 5,
                        "y1": 5,
                        "x2": 25,
                        "y2": 25,
                        "label": "defect",
                        "score": 0.61,
                        "source_model": "musc",
                    }
                ],
                "max_score": 0.61,
                "fallback": "musc",
            })
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "results": out}) + "\\n")
        sys.stdout.flush()
        continue
    excl = (req.get("params") or {}).get("_exclude_ok_index")
    nearest_idx = 1 if excl == 0 else 0
    sys.stdout.write(json.dumps({
        "id": req["id"],
        "ok": True,
        "width": 400,
        "height": 350,
        "boxes": [{"x1": 10, "y1": 10, "x2": 50, "y2": 50, "label": "KeShang", "score": 0.77, "source_model": model}],
        "max_score": 0.77,
        "nearest_ok_index": nearest_idx,
        "nearest_ok_score": 0.96,
        "scalars": {"box_count": 1, "max_conf": 0.77},
    }) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cmd = [sys.executable, str(fake_script)]

    # Verify thread env defaults on PrelabelWorkerProcess.start()
    wp = prelabel_tasks.PrelabelWorkerProcess(
        model_key="yolo", state_dir=tmp_path / "state-env", command=cmd
    )
    ready = wp.start({"model": "yolo", "params": {}})
    wp.close()
    assert ready["omp"] == "4"
    assert ready["openblas"] == "4"

    # 1. YOLO warehouse model step downloads model_url and forwards boxes
    yolo_bytes = b"fake-yolo-pt-bytes"
    client_yolo = _DummyClient(
        pages=[
            {
                "items": [{"id": 1, "file_name": "a.jpg", "url": "/img/1", "boxes": []}],
                "remaining": 1,
            },
            {"items": [], "remaining": 0},
        ],
        files={"/model/9/file": yolo_bytes},
    )
    yolo_task = {
        "kind": prelabel.KIND_STEP,
        "id": 11,
        "step_index": 0,
        "model": "yolo",
        "params": {"conf": 0.05},
        "model_url": "/model/9/file",
        "warehouse_model": {"id": 9, "file_name": "best.pt", "size_bytes": len(yolo_bytes)},
        "images_url": "/step/images",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }
    res_yolo = prelabel_tasks.PrelabelStepTask(
        yolo_task, client=client_yolo, node_key="k", state_dir=tmp_path / "st-yolo", command=cmd
    ).run()
    assert res_yolo == "succeeded"
    yolo_posts = [p for path, p in client_yolo.posts if path == "/step/results"]
    assert yolo_posts[0]["results"][0]["boxes"][0]["source_model"] == "yolo"

    # 2. DomainGroup two-pass global clustering step with realistic rel_path + basename file_name.
    dg_items = [
        {
            "id": i,
            "rel_path": f"NG/cam4/{'small' if i <= 6 else 'large'}_{i}.jpg",
            "file_name": f"{'small' if i <= 6 else 'large'}_{i}.jpg",
            "url": f"/img/{i}",
        }
        for i in range(1, 13)
    ] + [
        {
            "id": 100 + i,
            "rel_path": f"NG/cam5/uni_{i}.jpg",
            "file_name": f"uni_{i}.jpg",
            "url": f"/img/{100 + i}",
        }
        for i in range(1, 7)
    ]
    client_dg = _DummyClient(
        pages=[{"items": dg_items, "remaining": 18}, {"items": [], "remaining": 0}]
    )
    dg_task = {
        "kind": prelabel.KIND_STEP,
        "id": 12,
        "step_index": 0,
        "model": "domain_group",
        "params": {"mode": "folder_and_visual", "clusters_per_folder": 2, "min_cluster_size": 4},
        "images_url": "/step/images",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }
    res_dg = prelabel_tasks.PrelabelStepTask(
        dg_task, client=client_dg, node_key="k", state_dir=tmp_path / "st-dg", command=cmd
    ).run()
    assert res_dg == "succeeded"
    dg_results = [r for path, p in client_dg.posts if path == "/step/results" for r in p["results"]]
    assert len(dg_results) == 18
    cam4_small = {r["domain_group"] for r in dg_results if r["id"] <= 6}
    cam4_large = {r["domain_group"] for r in dg_results if 6 < r["id"] <= 12}
    cam5_all = {r["domain_group"] for r in dg_results if r["id"] > 100}
    assert cam4_small != cam4_large
    assert all(g.startswith("NG/cam4") for g in cam4_small | cam4_large)
    assert cam5_all == {"NG/cam5"}

    # 3. DINOv2 grouped + auto_bootstrap_ok: group A (>=4) bootstraps pseudo-OK & enriches nearest_ok
    # WITHOUT self-matching (item id=1 / image_id=1001 must NOT pick image_id=1001 as its own OK ref!);
    # group B (<4) automatically falls back to zero-OK MuSc.
    boot_items = [
        {
            "id": i,
            "dataset_id": 6,
            "image_id": 1000 + i,
            "rel_path": f"NG/cam4/a_{i}.jpg",
            "file_name": f"a_{i}.jpg",
            "domain_group": "cam4__c0",
            "url": f"/img/{i}",
        }
        for i in range(1, 6)
    ] + [
        {
            "id": 20 + i,
            "dataset_id": 6,
            "image_id": 2000 + i,
            "rel_path": f"NG/cam5/b_{i}.jpg",
            "file_name": f"b_{i}.jpg",
            "domain_group": "cam5__rare",
            "url": f"/img/{20 + i}",
        }
        for i in range(1, 3)
    ]
    client_boot = _DummyClient(
        pages=[{"items": boot_items, "remaining": 7}, {"items": [], "remaining": 0}]
    )
    boot_task = {
        "kind": prelabel.KIND_STEP,
        "id": 13,
        "step_index": 2,
        "model": "dinov2",
        "params": {
            "method": "memory_bank",
            "group_by": "domain_group",
            "auto_bootstrap_ok": True,
            "bootstrap_min_ok": 4,
            "bootstrap_max_ok": 10,
            "bootstrap_keep_ratio": 0.70,
            "bootstrap_fallback": "musc",
        },
        "images_url": "/step/images",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }
    res_boot = prelabel_tasks.PrelabelStepTask(
        boot_task, client=client_boot, node_key="k", state_dir=tmp_path / "st-boot", command=cmd
    ).run()
    assert res_boot == "succeeded"
    boot_results = {
        r["id"]: r for path, p in client_boot.posts if path == "/step/results" for r in p["results"]
    }
    assert len(boot_results) == 7
    # Item 1 (image_id=1001) was in active_ok_meta[0], so _exclude_ok_index=0 prevents self-match!
    assert boot_results[1]["nearest_ok_dataset_id"] == 6
    assert boot_results[1]["nearest_ok_image_id"] == 1002
    assert boot_results[2]["nearest_ok_image_id"] == 1001
    # Group B (< bootstrap_min_ok=4) fell back to zero-OK MuSc!
    assert boot_results[21]["fallback"] == "musc"
    assert boot_results[21]["boxes"][0]["source_model"] == "musc"
    complete_payload = [p for path, p in client_boot.posts if path == "/step/complete"][0]
    assert complete_payload["groups"]["cam4__c0"]["mode"] == "bootstrap_ok"
    assert complete_payload["groups"]["cam5__rare"]["mode"] == "musc_fallback"

    # 4. bootstrap_fallback="skip" skips under-populated subdomains cleanly.
    client_skip = _DummyClient(
        pages=[{"items": boot_items[5:], "remaining": 2}, {"items": [], "remaining": 0}]
    )
    skip_task = {
        **boot_task,
        "id": 14,
        "params": {**boot_task["params"], "bootstrap_fallback": "skip"},
    }
    res_skip = prelabel_tasks.PrelabelStepTask(
        skip_task, client=client_skip, node_key="k", state_dir=tmp_path / "st-skip", command=cmd
    ).run()
    assert res_skip == "succeeded"
    skip_results = [
        r for path, p in client_skip.posts if path == "/step/results" for r in p["results"]
    ]
    assert len(skip_results) == 2
    assert all(r["ok"] and r["boxes"] == [] and r["fallback"] == "skip" for r in skip_results)
    skip_complete = [p for path, p in client_skip.posts if path == "/step/complete"][0]
    assert skip_complete["groups"]["cam5__rare"]["mode"] == "skip"
