from __future__ import annotations

import hashlib
import json
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from trainmaster_trainer import config as config_mod
from trainmaster_trainer.client import ApiError, Transfer
from trainmaster_trainer.inference_worker import (
    InferenceWorker,
    ModelWeightCache,
    WarmInferenceProcess,
    WarmProcessError,
    _extract_result,
    _resolve_child_cuda_env,
)


class FakeClient:
    def __init__(self, weights_by_url: dict[str, bytes], images_by_url: dict[str, bytes]) -> None:
        self.weights_by_url = weights_by_url
        self.images_by_url = images_by_url
        self.downloads: list[str] = []
        self.posted: list[tuple[str, dict[str, Any]]] = []

    def download(
        self,
        path: str,
        dest: Path,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        max_bytes: int | None = None,
        abort: Any = None,
    ) -> Transfer:
        del headers, timeout, max_bytes, abort
        self.downloads.append(path)
        data = self.weights_by_url.get(path)
        if data is None:
            data = self.images_by_url[path]
        dest.write_bytes(data)
        return Transfer(size=len(data), sha256=hashlib.sha256(data).hexdigest())

    def post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        del headers, timeout
        self.posted.append((path, body))
        return {"ok": True}


class FakeRegistration:
    def wait_registered(self, timeout: float) -> int | None:
        del timeout
        return 1

    def registration_lost(self, epoch: int) -> None:
        del epoch


def _write_fake_child(tmp_path: Path) -> Path:
    script = tmp_path / "fake_child.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, os, sys

            print(json.dumps({
                "ready": True,
                "task": "detect",
                "device": "cuda:0",
                "device_name": "Fake GPU",
                "names": ["KeShang", "Zang"],
                "default_end2end": False,
                "model_load_ms": 123.4,
            }), flush=True)

            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    break
                req = json.loads(line)
                if req.get("id") == "crash-once" and os.environ.get("FAKE_CRASH_MARKER"):
                    marker = os.environ["FAKE_CRASH_MARKER"]
                    if not os.path.exists(marker):
                        with open(marker, "w") as f:
                            f.write("crashed")
                        sys.exit(2)
                print(json.dumps({
                    "id": req["id"],
                    "ok": True,
                    "result": {
                        "task": "detect",
                        "device": "cuda:0",
                        "device_name": f"Fake GPU pid={os.getpid()}",
                        "cold_start": False,
                        "used_end2end": req.get("postprocess") == "end2end",
                        "imgsz": req.get("imgsz") or [640, 640],
                        "width": 800,
                        "height": 600,
                        "class_names": ["KeShang", "Zang"],
                        "detections": [{
                            "class_id": 0,
                            "label": "KeShang",
                            "confidence": 0.91,
                            "bbox": [10.0, 20.0, 100.0, 120.0],
                        }],
                        "classifications": [],
                        "speed": {
                            "preprocess_ms": 1.0,
                            "inference_ms": 5.5,
                            "postprocess_ms": 0.5,
                            "total_ms": 7.0,
                            "model_load_ms": 0.0,
                        },
                        "truncated": False,
                    },
                }), flush=True)
            """
        ),
        encoding="utf-8",
    )
    return script


def test_model_weight_cache_hit_and_lru_eviction(tmp_path: Path) -> None:
    cache = ModelWeightCache(tmp_path / "cache", max_models=2)
    b1, b2, b3 = b"weights-v1", b"weights-v2", b"weights-v3"
    s1 = hashlib.sha256(b1).hexdigest()
    s2 = hashlib.sha256(b2).hexdigest()
    s3 = hashlib.sha256(b3).hexdigest()
    client = FakeClient(
        {"/m/1": b1, "/m/2": b2, "/m/3": b3},
        {},
    )

    p1 = cache.ensure(
        client=client, node_key="k", model_id=1, sha256=s1, size_bytes=len(b1), download_url="/m/1"
    )
    assert p1.read_bytes() == b1
    # Cache hit: should not re-download.
    p1_again = cache.ensure(
        client=client, node_key="k", model_id=1, sha256=s1, size_bytes=len(b1), download_url="/m/1"
    )
    assert p1_again == p1
    assert client.downloads == ["/m/1"]

    cache.ensure(
        client=client, node_key="k", model_id=2, sha256=s2, size_bytes=len(b2), download_url="/m/2"
    )
    cache.ensure(
        client=client, node_key="k", model_id=3, sha256=s3, size_bytes=len(b3), download_url="/m/3"
    )
    cached_files = list((tmp_path / "cache").glob("model_*.pt"))
    assert len(cached_files) == 2


def test_inference_worker_warm_reuse_unload_and_idle_eviction(tmp_path: Path) -> None:
    child_script = _write_fake_child(tmp_path)
    weights = b"dummy-pt-bytes"
    sha = hashlib.sha256(weights).hexdigest()
    client = FakeClient(
        {"/models/9/file": weights},
        {"/req/r1/image": b"img1", "/req/r2/image": b"img2"},
    )
    fake_now = [100.0]

    worker = InferenceWorker(
        client=client,  # type: ignore[arg-type]
        node_key="node-1",
        registration=FakeRegistration(),
        state_dir=tmp_path / "state",
        idle_ttl_seconds=60.0,
        clock=lambda: fake_now[0],
        child_command=[sys.executable, str(child_script)],
    )
    try:
        # 1. Cold start infer
        worker._handle_command(
            {
                "kind": "infer",
                "request_id": "r1",
                "image_url": "/req/r1/image",
                "result_url": "/req/r1/result",
                "model": {
                    "id": 9,
                    "sha256": sha,
                    "size_bytes": len(weights),
                    "task": "detect",
                    "download_url": "/models/9/file",
                },
                "options": {"conf": 0.01, "iou": 0.7, "imgsz": [640, 640], "max_det": 300},
            }
        )
        assert len(client.posted) == 1
        url1, body1 = client.posted[0]
        assert url1 == "/req/r1/result"
        assert body1["ok"] is True
        assert body1["result"]["cold_start"] is True
        assert body1["result"]["speed"]["model_load_ms"] == 123.4
        assert body1["warm_state"]["state"] == "ready"
        pid1 = body1["result"]["device_name"]

        # 2. Warm reuse infer (same PID, cold_start=False, model not re-downloaded)
        fake_now[0] = 110.0
        worker._handle_command(
            {
                "kind": "infer",
                "request_id": "r2",
                "image_url": "/req/r2/image",
                "result_url": "/req/r2/result",
                "model": {
                    "id": 9,
                    "sha256": sha,
                    "size_bytes": len(weights),
                    "task": "detect",
                    "download_url": "/models/9/file",
                },
                "options": {"conf": 0.01, "iou": 0.7, "imgsz": [640, 640], "max_det": 300},
            }
        )
        assert len(client.posted) == 2
        _, body2 = client.posted[1]
        assert body2["ok"] is True
        assert body2["result"]["cold_start"] is False
        assert body2["result"]["speed"]["model_load_ms"] == 0.0
        assert body2["result"]["device_name"] == pid1
        assert client.downloads.count("/models/9/file") == 1

        # 3. Idle eviction when clock advances beyond idle_ttl_seconds
        fake_now[0] = 175.0
        assert worker._maybe_evict_idle() is None
        assert worker._current_warm_state()["state"] == "idle"

        # 4. Reload and test explicit manual unload
        worker._handle_command(
            {
                "kind": "infer",
                "request_id": "r1",
                "image_url": "/req/r1/image",
                "result_url": "/req/r1/result",
                "model": {
                    "id": 9,
                    "sha256": sha,
                    "size_bytes": len(weights),
                    "task": "detect",
                    "download_url": "/models/9/file",
                },
                "options": {"conf": 0.01},
            }
        )
        assert worker._current_warm_state()["state"] == "ready"
        worker._handle_command(
            {"kind": "unload", "request_id": "u1", "result_url": "/req/u1/result"}
        )
        assert worker._current_warm_state()["state"] == "idle"
        assert client.posted[-1] == (
            "/req/u1/result",
            {"ok": True, "warm_state": {"state": "idle"}},
        )
    finally:
        worker.stop()


class _FakeTensor:
    def __init__(self, data: Any) -> None:
        self._data = data

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> Any:
        return self._data

    def __getitem__(self, item: Any) -> _FakeTensor:
        if isinstance(item, tuple) and len(item) == 2 and item[0] == slice(None):
            return _FakeTensor([row[item[1]] for row in self._data])
        return _FakeTensor(self._data[item])


def test_extract_result_all_tasks() -> None:
    # 1. Classify task
    class FakeProbs:
        data = _FakeTensor([0.1, 0.85, 0.05])

    class FakeClassifyRes:
        probs = FakeProbs()
        boxes = None
        obb = None
        speed = {"preprocess": 0.5, "inference": 2.0, "postprocess": 0.1}

    out_cls = _extract_result(
        FakeClassifyRes(),
        task="classify",
        names_map={0: "OK", 1: "NG", 2: "Other"},
        names_list=["OK", "NG", "Other"],
        w=640,
        h=480,
        max_det=300,
        device="cuda:0",
        device_name="L40",
        used_end2end=False,
        imgsz=[224, 224],
        wall_ms=3.2,
    )
    assert out_cls["task"] == "classify"
    assert [c["label"] for c in out_cls["classifications"]] == ["NG", "OK", "Other"]
    assert out_cls["classifications"][0]["confidence"] == 0.85

    # 2. Segment + Pose combined fields test
    class FakeBoxes:
        xyxy = _FakeTensor([[10.0, 20.0, 110.0, 120.0]])
        conf = _FakeTensor([0.93])
        cls = _FakeTensor([0.0])

        def __len__(self) -> int:
            return 1

    class FakeMasks:
        xy = [[[10.0, 20.0], [110.0, 20.0], [110.0, 120.0], [10.0, 120.0]]]

    class FakeKeypoints:
        data = _FakeTensor([[[50.0, 60.0, 0.99], [70.0, 80.0, 0.88]]])

    class FakeSegPoseRes:
        boxes = FakeBoxes()
        obb = None
        masks = FakeMasks()
        keypoints = FakeKeypoints()
        speed = {"preprocess": 1.0, "inference": 6.0, "postprocess": 1.0}

    out_seg = _extract_result(
        FakeSegPoseRes(),
        task="segment",
        names_map={0: "Scratch"},
        names_list=["Scratch"],
        w=640,
        h=480,
        max_det=300,
        device="cuda:0",
        device_name="L40",
        used_end2end=False,
        imgsz=[640, 640],
        wall_ms=8.5,
    )
    assert len(out_seg["detections"]) == 1
    det = out_seg["detections"][0]
    assert det["label"] == "Scratch"
    assert len(det["polygons"]) == 1 and len(det["polygons"][0]) == 4
    assert len(det["keypoints"]) == 2

    # 3. OBB task
    class FakeOBB:
        xyxy = _FakeTensor([[20.0, 30.0, 80.0, 90.0]])
        xyxyxyxy = _FakeTensor([[[20.0, 30.0], [80.0, 35.0], [75.0, 90.0], [18.0, 85.0]]])
        xywhr = _FakeTensor([[50.0, 60.0, 60.0, 55.0, 0.1234]])
        conf = _FakeTensor([0.77])
        cls = _FakeTensor([0.0])

        def __len__(self) -> int:
            return 1

    class FakeOBBRes:
        obb = FakeOBB()
        boxes = None
        masks = None
        keypoints = None
        speed = {"preprocess": 1.0, "inference": 4.0, "postprocess": 0.5}

    out_obb = _extract_result(
        FakeOBBRes(),
        task="obb",
        names_map={0: "Chip"},
        names_list=["Chip"],
        w=640,
        h=480,
        max_det=300,
        device="cuda:0",
        device_name="L40",
        used_end2end=False,
        imgsz=[640, 640],
        wall_ms=6.0,
    )
    assert len(out_obb["detections"]) == 1
    assert len(out_obb["detections"][0]["obb"]) == 4
    assert out_obb["detections"][0]["angle"] == 0.1234


def test_config_loads_inference_idle_seconds(tmp_path: Path) -> None:
    cfg = config_mod.load(
        {
            "TM_SERVER_URL": "http://127.0.0.1:8080",
            "TM_STATE_DIR": str(tmp_path),
            "TM_INFERENCE_IDLE_SECONDS": "15m",
        },
        require_server=True,
        create_state_dir=False,
    )
    assert cfg.inference_idle_seconds == 900.0


def test_resolve_child_cuda_env() -> None:
    assert _resolve_child_cuda_env(None, None) == (None, None)
    assert _resolve_child_cuda_env("auto", "0,2") == (None, None)
    assert _resolve_child_cuda_env("cpu", "0,2") == ("", "cpu")
    assert _resolve_child_cuda_env("cuda:2", None) == ("2", "cuda:0")
    assert _resolve_child_cuda_env("cuda:2", "0,2") == ("2", "cuda:0")
    assert _resolve_child_cuda_env("cuda:1", "2,3") == ("3", "cuda:0")
    with pytest.raises(WarmProcessError):
        _resolve_child_cuda_env("cuda:3", "0,2")
    with pytest.raises(WarmProcessError):
        _resolve_child_cuda_env("cuda:0", "")


def test_image_404_skips_model_download_while_model_404_reports_error(tmp_path: Path) -> None:
    class ErrorClient(FakeClient):
        def __init__(self, fail_url: str, status: int) -> None:
            super().__init__({"/models/9/file": b"weights"}, {"/req/r1/image": b"img"})
            self.fail_url = fail_url
            self.status = status

        def download(
            self,
            path: str,
            dest: Path,
            *,
            headers: dict[str, str] | None = None,
            timeout: float | None = None,
            max_bytes: int | None = None,
            abort: Any = None,
        ) -> Transfer:
            self.downloads.append(path)
            if path == self.fail_url:
                raise ApiError(self.status, "not_found", "not found")
            return super().download(
                path, dest, headers=headers, timeout=timeout, max_bytes=max_bytes, abort=abort
            )

    cmd = {
        "kind": "infer",
        "request_id": "r1",
        "image_url": "/req/r1/image",
        "result_url": "/req/r1/result",
        "model": {
            "id": 9,
            "sha256": hashlib.sha256(b"weights").hexdigest(),
            "size_bytes": len(b"weights"),
            "task": "detect",
            "download_url": "/models/9/file",
        },
        "options": {"conf": 0.01},
    }

    # 1. Image 404 (browser canceled): must NOT download model weights and must NOT post result.
    img_404_client = ErrorClient("/req/r1/image", 404)
    w1 = InferenceWorker(
        client=img_404_client,  # type: ignore[arg-type]
        node_key="k",
        registration=FakeRegistration(),
        state_dir=tmp_path / "s1",
    )
    w1._handle_command(cmd)
    assert img_404_client.downloads == ["/req/r1/image"]
    assert img_404_client.posted == []

    # 2. Model weights 404 (missing .pt on storage): MUST report error back to browser.
    model_404_client = ErrorClient("/models/9/file", 404)
    w2 = InferenceWorker(
        client=model_404_client,  # type: ignore[arg-type]
        node_key="k",
        registration=FakeRegistration(),
        state_dir=tmp_path / "s2",
    )
    w2._handle_command(cmd)
    assert len(model_404_client.posted) == 1
    _, body = model_404_client.posted[0]
    assert body["ok"] is False
    assert "拉取模型或图片失败" in body["error"]


def test_close_unblocks_blocked_predict_without_deadlock(tmp_path: Path) -> None:
    # Fake child that becomes ready then blocks forever on the first predict request.
    hang_script = tmp_path / "hang_child.py"
    hang_script.write_text(
        textwrap.dedent(
            """
            import json, sys, time
            print(json.dumps({"ready": True, "task": "detect", "device": "cpu", "device_name": "CPU"}), flush=True)
            for _ in sys.stdin:
                time.sleep(60)
            """
        ),
        encoding="utf-8",
    )
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"pt")
    proc = WarmInferenceProcess(
        model_id=1,
        sha256="abc",
        weights_path=weights,
        task="detect",
        yolo_version="yolo26",
        device="cpu",
        state_dir=tmp_path / "state",
        work_dir=tmp_path / "work",
        command=[sys.executable, str(hang_script)],
        image_timeout=30.0,
    )
    err_holder: list[Exception] = []

    def _run_predict() -> None:
        try:
            proc.predict({"id": "r-hang", "path": str(weights)})
        except Exception as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_run_predict)
    t.start()
    time.sleep(0.15)
    t0 = time.monotonic()
    proc.close()
    t.join(timeout=5.0)
    elapsed = time.monotonic() - t0
    assert not t.is_alive(), "predict() stayed blocked after close()"
    assert elapsed < 4.5, f"close() took too long ({elapsed:.2f}s), possible lock contention"
    assert err_holder and isinstance(err_holder[0], WarmProcessError)


def test_crash_recovery_double_fatal_unloads_warm_process(tmp_path: Path) -> None:
    # Child succeeds on first request, then returns fatal error on all subsequent requests.
    flaky_script = tmp_path / "flaky_child.py"
    flaky_script.write_text(
        textwrap.dedent(
            """
            import json, sys
            print(json.dumps({"ready": True, "task": "detect", "device": "cuda:0", "device_name": "GPU"}), flush=True)
            for raw in sys.stdin:
                req = json.loads(raw)
                if req["id"] == "ok1":
                    print(json.dumps({"id": "ok1", "ok": True, "result": {
                        "task": "detect", "device": "cuda:0", "device_name": "GPU",
                        "cold_start": False, "used_end2end": False, "imgsz": [640, 640],
                        "width": 100, "height": 100, "class_names": [], "detections": [],
                        "classifications": [],
                        "speed": {
                            "preprocess_ms": 1, "inference_ms": 1, "postprocess_ms": 1,
                            "total_ms": 3, "model_load_ms": 0,
                        },
                        "truncated": False,
                    }}), flush=True)
                else:
                    print(json.dumps({
                        "id": req["id"], "ok": False, "fatal": True, "error": "CUDA OOM",
                    }), flush=True)
                    sys.exit(1)
            """
        ),
        encoding="utf-8",
    )
    weights = b"weights-bytes"
    sha = hashlib.sha256(weights).hexdigest()
    client = FakeClient(
        {"/m/1": weights},
        {"/r/ok1/img": b"a", "/r/oom/img": b"b"},
    )
    worker = InferenceWorker(
        client=client,  # type: ignore[arg-type]
        node_key="k",
        registration=FakeRegistration(),
        state_dir=tmp_path / "state",
        child_command=[sys.executable, str(flaky_script)],
    )
    try:
        base_model = {
            "id": 1,
            "sha256": sha,
            "size_bytes": len(weights),
            "task": "detect",
            "download_url": "/m/1",
        }
        worker._handle_command(
            {
                "kind": "infer",
                "request_id": "ok1",
                "image_url": "/r/ok1/img",
                "result_url": "/r/ok1/res",
                "model": base_model,
                "options": {"device": "cuda:0"},
            }
        )
        assert worker._current_warm_state()["state"] == "ready"

        worker._handle_command(
            {
                "kind": "infer",
                "request_id": "oom",
                "image_url": "/r/oom/img",
                "result_url": "/r/oom/res",
                "model": base_model,
                "options": {"device": "cuda:0"},
            }
        )
        # After retry also fails fatally, warm process must be unloaded (idle), not leaked.
        assert worker._current_warm_state()["state"] == "idle"
        assert client.posted[-1][1]["ok"] is False
        assert client.posted[-1][1]["warm_state"]["state"] == "idle"
    finally:
        worker.stop()


def test_child_main_redirects_noisy_stdout_to_stderr(tmp_path: Path) -> None:
    """Verify fd-level stdout redirection isolates protocol JSON from stray stdout prints."""
    import subprocess

    spec_path = tmp_path / "bad_spec.json"
    spec_path.write_text(json.dumps({"not_weights": 1}), encoding="utf-8")
    # Invoke python -c that writes noisy stdout before calling inference_worker.main()
    code = textwrap.dedent(
        """
        import sys
        from trainmaster_trainer import inference_worker

        orig_run = inference_worker._run_child
        def noisy_run(spec_path, out=None):
            print("NOISY ULTRALYTICS STDOUT BANNER", flush=True)
            return orig_run(spec_path, out=out)

        inference_worker._run_child = noisy_run
        raise SystemExit(inference_worker.main(["--spec", sys.argv[1]]))
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", code, str(spec_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert res.returncode == 1
    assert "NOISY ULTRALYTICS STDOUT BANNER" in res.stderr
    assert "NOISY ULTRALYTICS STDOUT BANNER" not in res.stdout
    parsed = json.loads(res.stdout.strip())
    assert parsed["ok"] is False
