"""OpenCV 自定义视觉节点全链路测试：tm_cv 契约归一化、OpenCVRunner、真实子进程协议与单图超时重启。"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

import pytest

from trainmaster_trainer.prelabel import industrial_ops, opencv_runner, registry, tm_cv
from trainmaster_trainer.prelabel import tasks as prelabel_tasks

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def _make_png_bytes(
    w: int = 120, h: int = 80, color: tuple[int, int, int] = (40, 80, 120)
) -> bytes:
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
    c_boxes, c_masks = tm_cv.boxes_from_contours(
        cnts, label="contour", min_area=50, image_shape=mask.shape
    )
    assert len(c_boxes) == 2
    assert len(c_masks) == 2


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
        {
            "code": "def run(inputs, params, ctx):\n    print('about to divide')\n    return {'x': 1 / 0}\n"
        }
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


def test_tm_cv_transforms_inverse_flags_and_offcenter_rotate() -> None:
    img = np.zeros((60, 100, 3), dtype=np.uint8)
    img[10:20, 20:40] = (0, 255, 0)

    # 1. Off-center rotate with keep_bounds=True and scale=1.5 keeps all 4 corners inside output bounds.
    rotated, tf_rot = tm_cv.rotate(img, 35.0, center=(0.0, 0.0), scale=1.5, keep_bounds=True)
    m_rot = np.array(tf_rot["matrix"], dtype=np.float64)
    dst_w, dst_h = tf_rot["dst_size"]
    assert rotated.shape[:2] == (dst_h, dst_w)
    for cx, cy in ((0.0, 0.0), (100.0, 0.0), (100.0, 60.0), (0.0, 60.0)):
        px, py, _ = m_rot @ np.array([cx, cy, 1.0])
        assert -1e-6 <= px <= dst_w + 1e-6
        assert -1e-6 <= py <= dst_h + 1e-6

    # 2. warp_affine with WARP_INVERSE_MAP records the forward src->dst matrix (inverse of passed M).
    M_inv = np.array([[1.0, 0.0, -12.0], [0.0, 1.0, 7.0]], dtype=np.float64)
    _, tf_inv = tm_cv.warp_affine(
        img, M_inv, (100, 60), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    assert tf_inv["matrix"][0][2] == pytest.approx(12.0, abs=1e-5)
    assert tf_inv["matrix"][1][2] == pytest.approx(-7.0, abs=1e-5)

    # 3. warp_affine rejects non-affine 3x3 perspective matrix and normalizes scaled affine last row.
    with pytest.raises(ValueError, match="仿射"):
        tm_cv.warp_affine(
            img,
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.002, 0.0, 1.0]], dtype=np.float64),
            (100, 60),
        )
    _, tf_scaled = tm_cv.warp_affine(
        img,
        np.array([[2.0, 0.0, 10.0], [0.0, 2.0, -6.0], [0.0, 0.0, 2.0]], dtype=np.float64),
        (100, 60),
    )
    assert tf_scaled["matrix"][0][2] == pytest.approx(5.0, abs=1e-5)
    assert tf_scaled["matrix"][1][2] == pytest.approx(-3.0, abs=1e-5)

    # 4. warp_perspective with WARP_INVERSE_MAP records forward src->dst homography.
    H_inv = np.array([[1.0, 0.0, -8.0], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    _, tf_pinv = tm_cv.warp_perspective(
        img, H_inv, (100, 60), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    assert tf_pinv["matrix"][0][2] == pytest.approx(8.0, abs=1e-5)
    assert tf_pinv["matrix"][1][2] == pytest.approx(4.0, abs=1e-5)


def test_tm_cv_ndarray_inputs_passthrough_and_multi_box_mask_crop() -> None:
    orig = np.full((100, 160, 3), 90, dtype=np.uint8)
    cropped, tf = tm_cv.roi_crop(orig, 40, 20, 120, 80)

    # 1. Pass-through boxes when emitting a cropped image clamp to orig_w/orig_h and flag boxes_passthrough.
    upstream = [
        {
            "x1": 100.0,
            "y1": 70.0,
            "x2": 150.0,
            "y2": 95.0,
            "label": "up",
            "score": 0.9,
            "mask_path": "masks/1_0.png",
        }
    ]
    pt = tm_cv.normalize_opencv_output(
        {"image": cropped, "coord_transform": tf}, orig_bgr=orig, input_boxes=upstream
    )
    assert pt["boxes_passthrough"] is True
    assert pt["orig_width"] == 160 and pt["orig_height"] == 100
    assert pt["boxes"][0]["x2"] == 150.0 and pt["boxes"][0]["y2"] == 95.0
    assert pt["boxes"][0]["mask_path"] == "masks/1_0.png"

    # 2. NumPy ndarray for boxes, points, and 3D masks stack.
    masks_stack = np.zeros((2, 100, 160), dtype=np.uint8)
    masks_stack[0, 10:30, 10:40] = 255
    masks_stack[1, 50:70, 80:110] = 255
    arr_norm = tm_cv.normalize_opencv_output(
        {
            "boxes": np.array([[10, 10, 40, 30], [80, 50, 110, 70]], dtype=np.float32),
            "masks": masks_stack,
            "points": np.array([[25.0, 20.0], [95.0, 60.0]], dtype=np.float32),
        },
        orig_bgr=orig,
        input_boxes=[],
    )
    assert len(arr_norm["boxes"]) == 2
    assert len(arr_norm["masks_b64"]) == 2 and all(arr_norm["masks_b64"])
    assert arr_norm["points"] == [[25.0, 20.0], [95.0, 60.0]]

    # 3. Single 2D mask paired with multiple boxes crops the mask per box instead of dumping everything into box 0.
    union_mask = np.zeros((100, 160), dtype=np.uint8)
    union_mask[10:25, 10:30] = 255
    union_mask[60:80, 100:130] = 255
    multi = tm_cv.normalize_opencv_output(
        {
            "boxes": [[10, 10, 30, 25], [100, 60, 130, 80]],
            "masks": union_mask,
        },
        orig_bgr=orig,
        input_boxes=[],
    )
    assert len(multi["boxes"]) == 2
    assert multi["boxes"][0]["mask_area"] == 15 * 20
    assert multi["boxes"][1]["mask_area"] == 20 * 30
    assert len(multi["masks_b64"]) == 2 and all(multi["masks_b64"])

    # 4. Constant positive heatmap > 1.0 renders non-black pure COLORMAP_JET PNG (no source-image grey blending).
    hm_const = np.full((100, 160), 5.0, dtype=np.float32)
    hm_norm = tm_cv.normalize_opencv_output({"heatmap": hm_const}, orig_bgr=orig, input_boxes=[])
    assert hm_norm["heatmap_b64"]
    hm_img = cv2.imdecode(
        np.frombuffer(base64.b64decode(hm_norm["heatmap_b64"]), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    expected_jet_max = cv2.applyColorMap(np.array([[255]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0]
    assert np.array_equal(hm_img[0, 0], expected_jet_max)


def test_opencv_runner_setup_logs_once_ok_isolation_and_input_warp(tmp_path: Path) -> None:
    orig = np.full((80, 120, 3), 50, dtype=np.uint8)
    cropped, tf = tm_cv.roi_crop(orig, 20, 10, 100, 70)
    crop_path = tmp_path / "crop.png"
    ok_path = tmp_path / "ok.png"
    cv2.imwrite(str(crop_path), cropped)
    cv2.imwrite(str(ok_path), orig)

    # Original-space mask at (30..50, 20..40) -> in cropped space (offset -20, -10) should land at (10..30, 10..30).
    orig_mask = np.zeros((80, 120), dtype=np.uint8)
    orig_mask[20:40, 30:50] = 255
    mask_path = tmp_path / "mask0.png"
    cv2.imwrite(str(mask_path), orig_mask)

    # Original-space raw heatmap peak at (x=45, y=35) -> in cropped space at (x=25, y=25).
    orig_hm = np.zeros((80, 120), dtype=np.float32)
    orig_hm[30:40, 40:50] = 0.9
    hm_b64, _ = industrial_ops.encode_raw_heatmap_b64(orig_hm)
    hm_path = tmp_path / "raw.tmhm.gz"
    hm_path.write_bytes(base64.b64decode(hm_b64))

    # 1. setup() exception includes captured setup stdout.
    bad_setup = (
        "def setup(params, ctx):\n"
        "    print('setup_marker')\n"
        "    raise KeyError('boom')\n"
        "def run(inputs, params, ctx):\n"
        "    return {}\n"
    )
    with pytest.raises(RuntimeError, match="setup_marker"):
        opencv_runner.OpenCVRunner({"code": bad_setup})

    # 2. setup_logs emitted once; emit_output_image="false" respected for target, forced True for ok_sample;
    #    ok_paths=[] does not leak self.ok_reference_path; input_coord_transform warps masks & heatmap.
    code = """
import numpy as np

def setup(params, ctx):
    print("init_once")

def run(inputs, params, ctx):
    m = inputs["masks"][0]
    hm = inputs["heatmap"]
    ys, xs = np.where(m > 0)
    hm_peak = float(hm[25, 25]) if hm is not None else -1.0
    return {
        "image": inputs["image"],
        "mask_x1": int(xs.min()) if len(xs) else -1,
        "mask_y1": int(ys.min()) if len(ys) else -1,
        "hm_peak": hm_peak,
        "has_ref": inputs["ok_reference"] is not None,
    }
"""
    runner = opencv_runner.OpenCVRunner(
        {"code": code, "emit_output_image": "false"},
        ok_paths=[str(ok_path)],
        ok_reference_path=str(ok_path),
    )
    out_ok = runner.infer(
        str(crop_path),
        input_boxes=[{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "label": "d"}],
        mask_paths=[str(mask_path)],
        heatmap_path=str(hm_path),
        input_coord_transform=tf,
        role="ok_sample",
    )
    assert out_ok["ok"] is True
    assert out_ok.get(
        "output_image_b64"
    )  # Forced True for ok_sample even when emit_output_image="false"
    assert "init_once" not in out_ok.get("logs", "")

    out1 = runner.infer(
        str(crop_path),
        input_boxes=[{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "label": "d"}],
        mask_paths=[str(mask_path)],
        heatmap_path=str(hm_path),
        input_coord_transform=tf,
        role="target",
    )
    assert out1["ok"] is True
    assert not out1.get("output_image_b64")  # "false" string parsed as False
    assert "init_once" in out1.get("logs", "")
    assert out1["scalars"]["mask_x1"] == 10
    assert out1["scalars"]["mask_y1"] == 10
    assert out1["scalars"]["hm_peak"] == pytest.approx(0.9, abs=1e-2)
    assert out1["scalars"]["has_ref"] is True

    # Second target run does NOT duplicate setup logs, and explicit ok_paths=[] drops ok_reference.
    out2 = runner.infer(
        str(crop_path),
        input_boxes=[{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "label": "d"}],
        mask_paths=[str(mask_path)],
        heatmap_path=str(hm_path),
        input_coord_transform=tf,
        ok_paths=[],
        role="target",
    )
    assert out2["ok"] is True
    assert "init_once" not in out2.get("logs", "")
    assert out2["scalars"]["has_ref"] is False


def test_large_spec_file_and_ok_preprocess_fail_fast(tmp_path: Path) -> None:
    worker_cmd = [sys.executable, "-m", "trainmaster_trainer.prelabel.worker"]
    png = _make_png_bytes(80, 60)

    # 1. Large (>10KB) OpenCV script uses --spec-file seamlessly in PrelabelInvokeTask.
    big_comment = "# " + ("x" * 12000) + "\n"
    big_code = (
        big_comment + "def run(inputs, params, ctx):\n    return {'boxes': [], 'ok_flag': True}\n"
    )
    inv_client = _DummyClient()
    inv_task = prelabel_tasks.PrelabelInvokeTask(
        {
            "id": 99,
            "model": "opencv",
            "params": {"code": big_code},
            "image_b64": base64.b64encode(png).decode("ascii"),
            "complete_url": "/inv/99/complete",
            "fail_url": "/inv/99/fail",
        },
        client=inv_client,  # type: ignore[arg-type]
        node_key="nk-big",
        state_dir=tmp_path / "big_state",
        data_dir=tmp_path / "big_data",
        command=worker_cmd,
    )
    assert inv_task.run() == "succeeded"
    res = [p for path, p in inv_client.posts if path == "/inv/99/complete"][0]
    assert res["scalars"]["ok_flag"] is True

    # 2. PrelabelStepTask with process_ok_samples=True fails fast if user script omits output "image".
    no_img_client = _DummyClient(pages=[{"items": [], "remaining": 0}], files={"/ok1": png})
    no_img_task = prelabel_tasks.PrelabelStepTask(
        {
            "id": 88,
            "step_index": 0,
            "model": "opencv",
            "params": {"code": "def run(inputs, params, ctx):\n    return {'boxes': []}\n"},
            "process_ok_samples": True,
            "ok_images": [{"id": 601, "file_name": "ok1.png", "url": "/ok1"}],
            "images_url": "/jobs/88/steps/0/images",
            "progress_url": "/jobs/88/steps/0/progress",
            "results_url": "/jobs/88/steps/0/results",
            "ok_results_url": "/jobs/88/steps/0/ok-results",
            "complete_url": "/jobs/88/steps/0/complete",
            "fail_url": "/jobs/88/steps/0/fail",
        },
        client=no_img_client,  # type: ignore[arg-type]
        node_key="nk-noimg",
        state_dir=tmp_path / "noimg_state",
        data_dir=tmp_path / "noimg_data",
        command=worker_cmd,
    )
    assert no_img_task.run() == "failed"
    fail_posts = [p for path, p in no_img_client.posts if path == "/jobs/88/steps/0/fail"]
    assert len(fail_posts) == 1
    assert "OK" in fail_posts[0]["error"]


def test_opencv_calibration_context_and_industrial_branch_helpers(tmp_path: Path) -> None:
    from trainmaster_trainer.prelabel import industrial_ops

    img = np.full((80, 80, 3), 120, dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), img)

    # Create a TMHM raw heatmap with a bright hotspot at [20..36, 24..40] (score=9.0).
    raw = np.zeros((40, 40), dtype=np.float32)
    raw[10:18, 12:20] = 9.0
    b64, _ = industrial_ops.encode_raw_heatmap_b64(raw)
    hm_path = tmp_path / "sample.tmhm.gz"
    hm_path.write_bytes(base64.b64decode(b64))

    # 1. Verify ctx.calibration & tm_cv.extract_heat_cores
    code_heat = """
import tm_cv

def run(inputs, params, ctx):
    h, w = inputs["image"].shape[:2]
    thr = tm_cv.get_calibrated_threshold(params, ctx, default=0.5)
    boxes, masks, max_score = tm_cv.extract_heat_cores(
        inputs["heatmap"],
        w,
        h,
        threshold=thr,
        ratio=float(params.get("heat_ratio", 0.80)),
        min_core_ratio=float(params.get("min_core_ratio", 0.20)),
        min_area=int(params.get("min_area", 20)),
    )
    return {"boxes": boxes, "masks": masks, "max_score": max_score, "scalars": {"cal_thr": float(thr)}}
"""
    runner_heat = opencv_runner.OpenCVRunner(
        {
            "code": code_heat,
            "user_params": {"heat_ratio": 0.80, "min_core_ratio": 0.20, "min_area": 20},
            "_calibration": {"threshold": 5.0, "effective_threshold": 4.5},
        }
    )
    res_heat = runner_heat.infer(str(img_path), heatmap_path=str(hm_path))
    assert res_heat["ok"] is True, res_heat
    assert res_heat["scalars"]["cal_thr"] == pytest.approx(4.5, abs=1e-4)
    assert len(res_heat["boxes"]) == 1
    assert len(res_heat["masks_b64"]) == 1 and res_heat["masks_b64"][0]

    # 2. Verify tm_cv.extract_vis_mask
    code_vis = """
import tm_cv

def run(inputs, params, ctx):
    h, w = inputs["image"].shape[:2]
    boxes, masks, max_score = tm_cv.extract_vis_mask(
        inputs["heatmap"],
        w,
        h,
        vis_thr=int(params.get("vis_thr", 200)),
        min_area=int(params.get("min_area", 20)),
    )
    return {"boxes": boxes, "masks": masks, "max_score": max_score}
"""
    runner_vis = opencv_runner.OpenCVRunner(
        {"code": code_vis, "user_params": {"vis_thr": 200, "min_area": 20}}
    )
    res_vis = runner_vis.infer(str(img_path), heatmap_path=str(hm_path))
    assert res_vis["ok"] is True, res_vis
    assert len(res_vis["boxes"]) == 1
    assert len(res_vis["masks_b64"]) == 1 and res_vis["masks_b64"][0]
