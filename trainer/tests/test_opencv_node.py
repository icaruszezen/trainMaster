"""OpenCV 自定义视觉节点全链路测试：tm_cv 契约归一化、OpenCVRunner、真实子进程协议与单图超时重启。"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from trainmaster_trainer.prelabel import opencv_runner, registry, tm_cv
from trainmaster_trainer.prelabel import tasks as prelabel_tasks


def _make_png_bytes(w: int = 120, h: int = 80, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    cv2.rectangle(img, (30, 20), (70, 50), (240, 240, 240), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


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
        dest.write_bytes(self.files[path])


def test_registry_has_opencv_zero_weight_spec() -> None:
    spec = registry.MODEL_SPECS["opencv"]
    assert spec.venv == "prelabel-core"
    assert spec.weight_paths == ()
    assert "cv2" in spec.required_modules
    assert "numpy" in spec.required_modules


def test_tm_cv_coord_transforms_and_box_helpers() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cropped, tf1 = tm_cv.roi_crop(img, 40, 20, 140, 80)
    assert cropped.shape == (60, 100, 3)
    assert tf1["type"] == "roi"
    assert tf1["src_size"] == [200, 100]
    assert tf1["dst_size"] == [100, 60]
    assert tf1["matrix"] == [[1.0, 0.0, -40.0], [0.0, 1.0, -20.0], [0.0, 0.0, 1.0]]

    resized, tf2 = tm_cv.resize(cropped, 200, 120)
    assert resized.shape == (120, 200, 3)
    assert tf2["type"] == "resize"
    assert tf2["matrix"][0][0] == pytest.approx(2.0)
    assert tf2["matrix"][1][1] == pytest.approx(2.0)

    composed = tm_cv.compose_transforms(tf1, tf2)
    assert composed["src_size"] == [200, 100]
    assert composed["dst_size"] == [200, 120]
    m = np.array(composed["matrix"], dtype=np.float64)
    p = m @ np.array([50.0, 30.0, 1.0])
    assert p[0] / p[2] == pytest.approx(20.0)
    assert p[1] / p[2] == pytest.approx(20.0)

    rotated, tf_rot = tm_cv.rotate(img, 90)
    assert rotated.shape[0] > 0 and rotated.shape[1] > 0
    assert tf_rot["type"] == "affine"

    M_aff = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32)
    warped, tf_aff = tm_cv.warp_affine(img, M_aff, (200, 100))
    assert warped.shape == (100, 200, 3)
    assert tf_aff["matrix"][0][2] == pytest.approx(5.0)
    assert tf_aff["matrix"][1][2] == pytest.approx(-3.0)

    H = np.eye(3, dtype=np.float32)
    persp, tf_p = tm_cv.warp_perspective(img, H, (200, 100))
    assert persp.shape == (100, 200, 3)
    assert tf_p["type"] == "homography"

    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[10:30, 20:50] = 255
    mask[50:65, 70:95] = 255
    boxes, masks = tm_cv.boxes_from_mask(mask, label="stain", min_area=50)
    assert len(boxes) == 2 and len(masks) == 2
    assert all(b["label"] == "stain" for b in boxes)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_boxes = tm_cv.boxes_from_contours(cnts, label="contour", min_area=50)
    assert len(c_boxes) == 2


def test_normalize_opencv_output_tolerant_and_strict_contracts() -> None:
    orig = np.full((80, 120, 3), 100, dtype=np.uint8)

    # 1. Grayscale float image [0..1] + masks-only auto-derives tight boxes + RLE + heatmap + custom scalars.
    gray_f = np.full((80, 120), 0.5, dtype=np.float32)
    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[15:35, 25:55] = 255
    hm = np.zeros((80, 120), dtype=np.float32)
    hm[20:30, 30:40] = 0.85

    norm = tm_cv.normalize_opencv_output(
        {
            "image": gray_f,
            "masks": [mask],
            "heatmap": hm,
            "points": [(35, 25)],
            "blur_var": 142.5,
            "pass_qc": True,
            "note": "ok",
        },
        orig_bgr=orig,
        input_boxes=[],
        default_label="scratch",
    )
    assert norm["output_image_b64"]
    assert norm["width"] == 120 and norm["height"] == 80
    assert len(norm["boxes"]) == 1
    assert norm["boxes"][0]["label"] == "scratch"
    assert norm["boxes"][0]["mask_rle"]["size"] == [80, 120]
    assert len(norm["masks_b64"]) == 1 and norm["masks_b64"][0]
    assert norm["mask_overlay_b64"]
    assert norm["heatmap_b64"] and norm["raw_heatmap_b64"]
    assert norm["max_score"] == pytest.approx(0.85, abs=1e-2)
    assert norm["points"] == [[35.0, 25.0]]
    assert norm["scalars"]["blur_var"] == pytest.approx(142.5)
    assert norm["scalars"]["pass_qc"] is True
    assert norm["scalars"]["note"] == "ok"

    # 2. Omitting boxes passes through upstream boxes; shorthand [x1, y1, x2, y2] normalizes & clamps.
    upstream = [tm_cv.make_box(5, 5, 25, 25, label="up", score=0.7)]
    passthrough = tm_cv.normalize_opencv_output({}, orig_bgr=orig, input_boxes=upstream)
    assert len(passthrough["boxes"]) == 1 and passthrough["boxes"][0]["label"] == "up"

    shorthand = tm_cv.normalize_opencv_output(
        {"boxes": [[-10, 5, 200, 60]]}, orig_bgr=orig, input_boxes=[], default_label="dent"
    )
    assert shorthand["boxes"][0]["x1"] == 0.0
    assert shorthand["boxes"][0]["x2"] == 120.0
    assert shorthand["boxes"][0]["label"] == "dent"

    # 3. Strict contract errors.
    with pytest.raises(ValueError, match="dict"):
        tm_cv.normalize_opencv_output(["not-a-dict"], orig_bgr=orig, input_boxes=[])

    bad_hm = np.zeros((40, 40), dtype=np.float32)
    bad_hm[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        tm_cv.normalize_opencv_output({"heatmap": bad_hm}, orig_bgr=orig, input_boxes=[])

    with pytest.raises(ValueError, match="通道数"):
        tm_cv.normalize_opencv_output(
            {"image": np.zeros((10, 10, 5), dtype=np.uint8)}, orig_bgr=orig, input_boxes=[]
        )

    with pytest.raises(ValueError, match="coord_transform"):
        tm_cv.normalize_opencv_output(
            {"coord_transform": {"matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}},
            orig_bgr=orig,
            input_boxes=[],
        )


def test_opencv_runner_setup_state_logs_and_errors(tmp_path: Path) -> None:
    img_path = tmp_path / "target.png"
    ref_path = tmp_path / "ref.png"
    img_path.write_bytes(_make_png_bytes(120, 80, (40, 80, 120)))
    ref_path.write_bytes(_make_png_bytes(120, 80, (40, 80, 120)))

    # 1. Syntax error fails fast at init.
    with pytest.raises(ValueError, match="语法错误"):
        opencv_runner.OpenCVRunner({"code": "def run(inputs, params, ctx):\n    return {"})

    # 2. Missing run() fails fast at init.
    with pytest.raises(ValueError, match="def run"):
        opencv_runner.OpenCVRunner({"code": "x = 1\n"})

    # 3. setup() + run() shared state + stdout capture + ok_reference access.
    code = """
import cv2
import numpy as np
import tm_cv

def setup(params, ctx):
    print(f"setup ok_count={len(ctx.ok_paths)}")
    ctx.state["factor"] = float(params.get("factor", 2.0))

def run(inputs, params, ctx):
    img = inputs["image"]
    ref = inputs["ok_reference"]
    cropped, tf = tm_cv.roi_crop(img, 10, 10, 110, 70)
    print(f"run role={ctx.role} has_ref={ref is not None}")
    return {
        "image": cropped,
        "coord_transform": tf,
        "boxes": [tm_cv.make_box(5, 5, 40, 30, label="roi_box", score=0.92)],
        "area_score": float(ctx.state["factor"] * 10),
    }
"""
    runner = opencv_runner.OpenCVRunner(
        {"code": code, "user_params": {"factor": 3.5}},
        ok_paths=[str(ref_path)],
        ok_reference_path=str(ref_path),
    )
    assert "setup ok_count=1" in runner.setup_logs
    out = runner.infer(str(img_path), role="target", image_id=101)
    assert out["width"] == 100 and out["height"] == 60
    assert out["coord_transform"]["type"] == "roi"
    assert out["scalars"]["area_score"] == pytest.approx(35.0)
    assert "run role=target has_ref=True" in out["logs"]
    assert out["output_image_b64"]

    # 4. Runtime exception returns structured ok=False with formatted traceback and captured logs.
    err_runner = opencv_runner.OpenCVRunner(
        {"code": "def run(inputs, params, ctx):\n    print('about to divide')\n    return {'x': 1 / 0}\n"}
    )
    err_out = err_runner.infer(str(img_path))
    assert err_out["ok"] is False
    assert "ZeroDivisionError" in err_out["error"]
    assert "ZeroDivisionError" in err_out["detail"]
    assert "about to divide" in err_out["logs"]


def test_real_worker_invoke_and_batch_ok_and_timeout_respawn(tmp_path: Path) -> None:
    worker_cmd = [sys.executable, "-m", "trainmaster_trainer.prelabel.worker"]

    png_a = _make_png_bytes(100, 80, (30, 60, 90))
    png_b = _make_png_bytes(100, 80, (30, 60, 90))
    ok_png = _make_png_bytes(100, 80, (20, 50, 80))

    # 1. Real worker PrelabelInvokeTask with reference_b64, coord_transform, scalars, logs.
    invoke_code = """
import tm_cv

def run(inputs, params, ctx):
    cropped, tf = tm_cv.roi_crop(inputs["image"], 20, 10, 80, 60)
    print("invoke_ok", inputs["ok_reference"] is not None, inputs["prompt"])
    return {
        "image": cropped,
        "coord_transform": tf,
        "boxes": [tm_cv.make_box(4, 4, 24, 24, label="defect", score=0.88)],
        "custom_metric": 42.0,
    }
"""
    inv_client = _DummyClient(files={"/img": png_a})
    inv_task = prelabel_tasks.PrelabelInvokeTask(
        {
            "id": 9,
            "model": "opencv",
            "params": {"code": invoke_code, "prompt": "hello"},
            "image_b64": base64.b64encode(png_a).decode("ascii"),
            "reference_b64": base64.b64encode(ok_png).decode("ascii"),
            "weights_url": "/weights/opencv",
            "complete_url": "/inv/9/complete",
            "fail_url": "/inv/9/fail",
        },
        client=inv_client,  # type: ignore[arg-type]
        node_key="nk-1",
        state_dir=tmp_path / "inv_state",
        data_dir=tmp_path / "inv_data",
        command=worker_cmd,
    )
    assert inv_task.run() == "succeeded"
    complete_posts = [p for path, p in inv_client.posts if path == "/inv/9/complete"]
    assert len(complete_posts) == 1
    res = complete_posts[0]
    assert res["width"] == 60 and res["height"] == 50
    assert res["coord_transform"]["type"] == "roi"
    assert res["scalars"]["custom_metric"] == 42.0
    assert "invoke_ok True hello" in res["logs"]
    assert res["output_image_b64"]

    # 2. Real worker PrelabelStepTask: process_ok_samples=True + single-image timeout respawn!
    # Image 1 succeeds, Image 2 sleeps past timeout_seconds=1 (worker killed & respawned), Image 3 succeeds.
    step_code = """
import time
import tm_cv

def run(inputs, params, ctx):
    if ctx.image_id == 2:
        time.sleep(3.0)
    cropped, tf = tm_cv.roi_crop(inputs["image"], 10, 10, 90, 70)
    print(f"processed role={ctx.role} id={ctx.image_id}")
    return {
        "image": cropped,
        "coord_transform": tf,
        "boxes": [tm_cv.make_box(5, 5, 25, 25, label="ok_det", score=0.9)],
    }
"""
    step_client = _DummyClient(
        pages=[
            {
                "items": [
                    {"id": 1, "image_id": 1, "file_name": "a.png", "url": "/img1", "boxes": []},
                    {"id": 2, "image_id": 2, "file_name": "b.png", "url": "/img2", "boxes": []},
                    {"id": 3, "image_id": 3, "file_name": "c.png", "url": "/img3", "boxes": []},
                ],
                "remaining": 3,
            },
            {"items": [], "remaining": 0},
        ],
        files={
            "/ok1": ok_png,
            "/img1": png_a,
            "/img2": png_b,
            "/img3": png_a,
        },
    )
    step_task = prelabel_tasks.PrelabelStepTask(
        {
            "id": 77,
            "step_index": 0,
            "model": "opencv",
            "params": {"code": step_code, "timeout_seconds": 1},
            "process_ok_samples": True,
            "ok_images": [{"id": 501, "file_name": "ok1.png", "url": "/ok1"}],
            "images_url": "/jobs/77/steps/0/images",
            "weights_url": "/weights/opencv",
            "progress_url": "/jobs/77/steps/0/progress",
            "results_url": "/jobs/77/steps/0/results",
            "ok_results_url": "/jobs/77/steps/0/ok-results",
            "complete_url": "/jobs/77/steps/0/complete",
            "fail_url": "/jobs/77/steps/0/fail",
        },
        client=step_client,  # type: ignore[arg-type]
        node_key="nk-1",
        state_dir=tmp_path / "step_state",
        data_dir=tmp_path / "step_data",
        command=worker_cmd,
    )
    assert step_task.run() == "succeeded"

    ok_posts = [p for path, p in step_client.posts if path == "/jobs/77/steps/0/ok-results"]
    assert len(ok_posts) == 1
    assert len(ok_posts[0]["results"]) == 1
    assert ok_posts[0]["results"][0]["id"] == 501
    assert ok_posts[0]["results"][0]["ok"] is True
    assert ok_posts[0]["results"][0]["output_image_b64"]

    res_posts = [p for path, p in step_client.posts if path == "/jobs/77/steps/0/results"]
    all_items = [it for post in res_posts for it in post["results"]]
    by_id = {it["id"]: it for it in all_items}
    assert set(by_id.keys()) == {1, 2, 3}
    assert not by_id[1].get("error") and by_id[1]["coord_transform"]["type"] == "roi"
    assert "超时" in by_id[2].get("error", "")
    assert not by_id[3].get("error") and by_id[3]["output_image_b64"]

    complete_posts = [p for path, p in step_client.posts if path == "/jobs/77/steps/0/complete"]
    assert len(complete_posts) == 1

