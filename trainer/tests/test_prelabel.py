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
import json, sys

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
sys.stdout.write(json.dumps({
    "ready": True,
    "model": spec["model"],
    "device": "cpu",
    "ok_count": len(spec.get("ok_paths") or []),
}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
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
                "label": "defect",
                "score": 0.91,
                "source_model": spec["model"],
            }
        ],
        "max_score": 0.91,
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
    assert complete_posts[0]["boxes"][0]["label"] == "defect"
