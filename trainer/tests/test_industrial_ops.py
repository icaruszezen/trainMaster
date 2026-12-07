"""纯 NumPy / OpenCV 工业预标注流水线核心原语单元测试（不依赖 GPU/Torch）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from trainmaster_trainer.prelabel import industrial_ops

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def test_tmhm_raw_heatmap_roundtrip() -> None:
    arr = np.linspace(0.0, 18.5, 32 * 48, dtype=np.float32).reshape(32, 48)
    b64, shape = industrial_ops.encode_raw_heatmap_b64(arr)
    assert shape == [32, 48]
    assert b64
    decoded = industrial_ops.decode_raw_heatmap_b64(b64)
    assert decoded.shape == (32, 48)
    assert np.allclose(decoded, arr, atol=1e-6)


def test_dedupe_ok_paths(tmp_path: Path) -> None:
    p1 = tmp_path / "ok1.bin"
    p2 = tmp_path / "ok2.bin"
    p3 = tmp_path / "ok1_dup.bin"
    p1.write_bytes(b"same-image-bytes")
    p2.write_bytes(b"different-image-bytes")
    p3.write_bytes(b"same-image-bytes")
    kept, idxs, removed = industrial_ops.dedupe_ok_paths([str(p1), str(p2), str(p3)])
    assert len(kept) == 2
    assert idxs == [0, 1]
    assert removed == 1


def test_apply_aug_filter_modes() -> None:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[16, 16] = [255, 255, 255]
    assert np.array_equal(industrial_ops.apply_aug_filter(img, "none", 3), img)
    for mode in ("mean", "gaussian", "bilateral"):
        out = industrial_ops.apply_aug_filter(img, mode, 4)  # even kernel auto-rounded to odd
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_calibrate_ok_threshold_and_recheck() -> None:
    peaks = [0.20, 0.22, 0.25, 0.28, 0.30, 0.31, 0.33, 0.35, 0.36, 0.40]
    cal = industrial_ops.calibrate_ok_threshold(
        peaks,
        mode="p99",
        multiplier=1.0,
        ok_dedup_removed=2,
        model="anomalib:patchcore",
        image_size=518,
    )
    assert cal["ok_count"] == 10
    assert cal["ok_dedup_removed"] == 2
    assert cal["threshold"] == pytest.approx(float(np.percentile(peaks, 99)), rel=1e-4)
    assert cal["ok_recheck_fp_images"] == 1  # only 0.40 >= p99(0.3964)

    cal_sig = industrial_ops.calibrate_ok_threshold(peaks, mode="mean_sigma", multiplier=1.2)
    expected_base = float(np.mean(peaks) + 3.0 * np.std(peaks))
    assert cal_sig["threshold"] == pytest.approx(expected_base, rel=1e-4)
    assert cal_sig["effective_threshold"] == pytest.approx(expected_base * 1.2, rel=1e-4)


def test_extract_boxes_from_raw_heatmap_and_heat_core() -> None:
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w]
    # Unnormalized raw anomaly map with peaks at 12.0 and 8.5 (> 1.0!)
    raw = (
        12.0 * np.exp(-((yy - 10) ** 2 + (xx - 10) ** 2) / 8.0)
        + 8.5 * np.exp(-((yy - 28) ** 2 + (xx - 28) ** 2) / 8.0)
    ).astype(np.float32)

    boxes, masks, hm_b64, max_score = industrial_ops.extract_boxes_from_raw_heatmap(
        raw,
        400,
        400,
        threshold=5.0,
        peak_window=3,
        box_source="heat",
        heat_ratio=0.55,
        min_area=100,
        max_boxes=10,
        source_model="anomalib",
    )
    assert hm_b64
    assert max_score >= 11.5
    assert len(boxes) == 2
    assert len(masks) == 2 and all(masks)
    assert boxes[0]["heat_stats"]["max"] > boxes[1]["heat_stats"]["max"]
    assert boxes[0]["mask_rle"]["size"] == [400, 400]


def test_align_contour_and_inverse_map() -> None:
    ref = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(ref, (50, 60), (150, 140), (220, 220, 220), -1)

    # Shift test object by (+15, -10)
    test = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(test, (65, 50), (165, 130), (220, 220, 220), -1)

    aligned, m, did = industrial_ops.align_image_to_reference(test, ref, "contour")
    assert did is True
    assert m is not None
    assert aligned.shape == test.shape

    # Box at reference center (90..110, 90..110) should invert back near (105..125, 80..100)
    smap = np.zeros((20, 20), dtype=np.float32)
    smap[10, 10] = 5.0
    inv_map, inv_boxes, _ = industrial_ops.invert_aligned_map_and_boxes(
        smap,
        [{"x1": 90.0, "y1": 90.0, "x2": 110.0, "y2": 110.0, "score": 0.9}],
        [""],
        m,
        200,
        200,
    )
    assert inv_map.shape == (20, 20)
    cx = (inv_boxes[0]["x1"] + inv_boxes[0]["x2"]) / 2.0
    cy = (inv_boxes[0]["y1"] + inv_boxes[0]["y2"]) / 2.0
    assert abs(cx - 115.0) < 6.0
    assert abs(cy - 90.0) < 6.0


def test_refine_sam_mask_boxes_drop_invalid_and_split() -> None:
    base_box = {"x1": 0.0, "y1": 0.0, "x2": 200.0, "y2": 200.0, "label": "defect", "score": 0.9}

    # Invalid low-score mask gets dropped when drop_invalid_mask=True
    m_small = np.zeros((200, 200), dtype=np.uint8)
    m_small[10:20, 10:20] = 1
    b_drop, _ = industrial_ops.refine_sam_mask_boxes(
        base_box,
        m_small,
        200,
        200,
        mask_score=0.2,
        conf_thresh=0.5,
        tighten=True,
        drop_invalid_mask=True,
        split_components=True,
        min_area=50,
    )
    assert b_drop == []

    # Multi-component valid mask splits into 2 tightened boxes
    m_two = np.zeros((200, 200), dtype=np.uint8)
    m_two[10:30, 10:30] = 1
    m_two[120:150, 130:160] = 1
    b_split, m_split = industrial_ops.refine_sam_mask_boxes(
        base_box,
        m_two,
        200,
        200,
        mask_score=0.9,
        conf_thresh=0.5,
        tighten=True,
        drop_invalid_mask=True,
        split_components=True,
        min_area=50,
    )
    assert len(b_split) == 2
    assert len(m_split) == 2 and all(m_split)


def _decode_coco_leb128_rle(counts: str, h: int, w: int) -> np.ndarray:
    """Standard COCO compressed RLE decoder (matching pycocotools maskApi.c rleFrString)."""
    cnts: list[int] = []
    p = 0
    n = len(counts)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -(1 << (5 * k))
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for run in cnts:
        if val:
            flat[pos : pos + run] = 1
        pos += run
        val ^= 1
    assert pos == h * w
    return flat.reshape((h, w), order="F")


def test_coco_rle_leb128_roundtrip_and_worker_parity() -> None:
    from trainmaster_trainer.prelabel import worker

    mask = np.zeros((37, 53), dtype=np.uint8)
    mask[0:4, 0:2] = 1
    mask[10:25, 15:40] = 1
    mask[36, 52] = 1

    rle = industrial_ops._encode_rle_pure(mask)
    assert rle["size"] == [37, 53]
    assert isinstance(rle["counts"], str)
    assert "," not in rle["counts"]
    decoded = _decode_coco_leb128_rle(rle["counts"], 37, 53)
    assert np.array_equal(decoded, mask)

    # All-zero and all-one edge cases
    empty = np.zeros((16, 12), dtype=np.uint8)
    assert np.array_equal(
        _decode_coco_leb128_rle(industrial_ops._encode_rle_pure(empty)["counts"], 16, 12),
        empty,
    )
    full = np.ones((16, 12), dtype=np.uint8)
    assert np.array_equal(
        _decode_coco_leb128_rle(industrial_ops._encode_rle_pure(full)["counts"], 16, 12),
        full,
    )

    # worker._encode_rle must match industrial_ops._encode_rle_pure
    assert worker._encode_rle(mask) == rle


def test_calibrate_ok_threshold_canonical_go_schema() -> None:
    peaks = [0.20, 0.25, 0.30, 0.35, 0.40]
    cal = industrial_ops.calibrate_ok_threshold(
        peaks,
        mode="fixed",
        multiplier=1.0,
        user_threshold=0.33,
        ok_dedup_removed=1,
        model="anomalib:patchcore",
        algorithm="patchcore",
        aug_filter="bilateral",
        aug_filter_kernel=5,
        align_impl="contour",
        image_size=518,
    )
    assert cal["method"] == "manual"
    assert cal["ok_peak_p50"] == pytest.approx(0.30, rel=1e-4)
    assert cal["ok_peak_p95"] == pytest.approx(float(np.percentile(peaks, 95)), rel=1e-4)
    assert cal["ok_peak_p99"] == pytest.approx(float(np.percentile(peaks, 99)), rel=1e-4)
    assert cal["ok_recheck_fp_images"] == 2
    assert cal["ok_recheck_rate"] == pytest.approx(0.4, rel=1e-4)
    assert cal["raw_score_scale"] is True
    assert cal["algorithm"] == "patchcore"
    assert cal["aug_filter"] == "bilateral"
    assert cal["aug_filter_kernel"] == 5
    assert cal["align_impl"] == "contour"


def test_invert_aligned_map_updates_mask_rle() -> None:
    import base64

    ref = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.rectangle(ref, (30, 30), (90, 90), (220, 220, 220), -1)
    test = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.rectangle(test, (45, 25), (105, 85), (220, 220, 220), -1)

    _, m, did = industrial_ops.align_image_to_reference(test, ref, "contour")
    assert did and m is not None

    mask_aligned = np.zeros((120, 120), dtype=np.uint8)
    mask_aligned[50:70, 50:70] = 255
    ok, buf = cv2.imencode(".png", mask_aligned)
    assert ok
    mask_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    box = {
        "x1": 50.0,
        "y1": 50.0,
        "x2": 70.0,
        "y2": 70.0,
        "score": 0.9,
        "mask_rle": industrial_ops._encode_rle_pure((mask_aligned > 0).astype(np.uint8)),
    }
    _, inv_boxes, inv_masks = industrial_ops.invert_aligned_map_and_boxes(
        np.ones((20, 20), dtype=np.float32), [box], [mask_b64], m, 120, 120
    )
    assert inv_masks[0]
    inv_rle = inv_boxes[0]["mask_rle"]
    decoded = _decode_coco_leb128_rle(inv_rle["counts"], 120, 120)
    ys, xs = np.where(decoded > 0)
    assert len(xs) > 0
    # Shifted back near x=[65..85], y=[45..65]
    assert abs(float(xs.mean()) - 75.0) < 6.0
    assert abs(float(ys.mean()) - 55.0) < 6.0


def test_filter_and_postprocess_containment_area_order() -> None:
    # A (area 12000) contains 90% of B (area 10000); B contains 100% of C (area 640),
    # while C sits in the 10% strip of B outside A.
    # Because B is suppressed by larger box A, B must NOT suppress C.
    box_a = {"x1": 0.0, "y1": 0.0, "x2": 120.0, "y2": 100.0, "score": 0.95}
    box_b = {"x1": 30.0, "y1": 0.0, "x2": 130.0, "y2": 100.0, "score": 0.80}
    box_c = {"x1": 121.0, "y1": 10.0, "x2": 129.0, "y2": 90.0, "score": 0.70}
    kept, _ = industrial_ops.filter_and_postprocess_boxes(
        [box_c, box_b, box_a],
        img_w=200,
        img_h=200,
        min_area=1,
        min_box_frac=0.0,
        max_box_frac=1.0,
        nms_iou=0.0,
        contain_thr=0.85,
        max_boxes=10,
    )
    # A (area 12000) keeps; A contains 90% of B -> suppresses B; B is suppressed so C survives!
    scores = sorted(round(float(b["score"]), 2) for b in kept)
    assert scores == [0.70, 0.95]


def test_extract_boxes_sanitizes_nan_and_inf() -> None:
    raw = np.zeros((32, 32), dtype=np.float32)
    raw[5, 5] = float("nan")
    raw[6, 6] = float("inf")
    raw[16:22, 16:22] = 6.0
    boxes, masks, hm_b64, max_score = industrial_ops.extract_boxes_from_raw_heatmap(
        raw, 160, 160, threshold=3.0, min_area=20, max_boxes=5
    )
    assert hm_b64
    assert np.isfinite(max_score)
    assert len(boxes) == 1
    assert len(masks) == 1 and masks[0]


def test_worker_param_helpers_preserve_zero_and_auto_calibrate() -> None:
    from trainmaster_trainer.prelabel import worker

    eff = {"min_area": 0, "nms_iou": 0.0, "contain_thr": 0.0, "auto_calibrate": False}
    assert worker._param_int(eff, "min_area", 120) == 0
    assert worker._param_float(eff, "nms_iou", 0.40) == 0.0
    assert worker._param_float(eff, "contain_thr", 0.85) == 0.0
    assert worker._resolve_calibration_mode(eff) == "manual"
    assert worker._resolve_calibration_mode({"calibration_mode": "fixed"}) == "manual"
    assert worker._resolve_calibration_mode({"calibration_mode": "mean_sigma"}) == "mean_sigma"


def test_min_core_ratio_and_vis_threshold_extraction() -> None:
    raw = np.zeros((40, 40), dtype=np.float32)
    # Region A: strong core covering 16/64 = 0.25 >= 0.20
    raw[6:14, 6:14] = 6.0
    raw[8:12, 8:12] = 10.0
    # Region B: tiny 1px spike inside broad 12x12 plateau (1/144 < 0.20)
    raw[22:34, 22:34] = 5.5
    raw[28, 28] = 10.0

    boxes, masks, _, _ = industrial_ops.extract_boxes_from_raw_heatmap(
        raw,
        400,
        400,
        threshold=5.0,
        peak_window=3,
        box_source="heat",
        heat_ratio=0.80,
        min_core_ratio=0.20,
        min_area=10,
        max_boxes=10,
    )
    assert len(boxes) == 1
    assert len(masks) == 1 and masks[0]
    assert boxes[0]["x1"] < 150 and boxes[0]["y1"] < 150

    vis_boxes, vis_masks, vis_max = industrial_ops.extract_vis_boxes_from_raw_heatmap(
        raw,
        400,
        400,
        vis_thr=200,
        min_area=100,
        max_boxes=10,
    )
    # At vis_thr=200, only >= 7.84 pixels survive (Region A 40x40=1600px^2; Region B 10x10=100px^2)
    assert vis_max == pytest.approx(10.0, abs=0.1)
    assert len(vis_boxes) >= 1
    assert len(vis_masks) == len(vis_boxes) and all(int(np.count_nonzero(m)) > 0 for m in vis_masks)
    assert vis_boxes[0]["heat_stats"]["max"] >= 9.5


def test_sam_fallback_to_input_mask_and_union_masks() -> None:
    base_box = {"x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0, "label": "defect", "score": 0.9}
    fallback_mask = np.zeros((100, 100), dtype=np.uint8)
    fallback_mask[15:45, 15:45] = 1

    # SAM fails (score=0.05 < conf=0.20) -> fallback_to_input_mask=True preserves heat-core mask!
    fb_boxes, fb_masks = industrial_ops.refine_sam_mask_boxes(
        base_box,
        None,
        100,
        100,
        mask_score=0.05,
        conf_thresh=0.20,
        tighten=True,
        drop_invalid_mask=True,
        split_components=True,
        min_area=10,
        fallback_to_input_mask=True,
        input_mask_bin=fallback_mask,
    )
    assert len(fb_boxes) == 1
    assert len(fb_masks) == 1 and fb_masks[0]
    assert fb_boxes[0]["mask_area"] == 900.0
    assert fb_boxes[0]["x1"] == pytest.approx(15.0, abs=1.0)

    # union_sam_masks_to_boxes merges overlapping masks into 1 connected component + keeps disjoint mask
    def _enc(arr: np.ndarray) -> str:
        import base64 as _b64

        import cv2 as _cv2

        ok, buf = _cv2.imencode(".png", arr * 255)
        assert ok
        return _b64.b64encode(buf.tobytes()).decode("ascii")

    m1 = np.zeros((100, 100), dtype=np.uint8)
    m1[10:30, 10:30] = 1
    m2 = np.zeros((100, 100), dtype=np.uint8)
    m2[10:30, 20:40] = 1
    m3 = np.zeros((100, 100), dtype=np.uint8)
    m3[70:85, 70:85] = 1
    u_boxes, u_masks = industrial_ops.union_sam_masks_to_boxes(
        [
            {"x1": 10.0, "y1": 10.0, "x2": 30.0, "y2": 30.0, "label": "defect", "score": 0.9},
            {"x1": 20.0, "y1": 10.0, "x2": 40.0, "y2": 30.0, "label": "defect", "score": 0.7},
            {"x1": 70.0, "y1": 70.0, "x2": 85.0, "y2": 85.0, "label": "scratch", "score": 0.8},
        ],
        [_enc(m1), _enc(m2), _enc(m3)],
        100,
        100,
        min_area=20,
        source_model="sam3",
    )
    assert len(u_boxes) == 2
    assert len(u_masks) == 2 and all(u_masks)
    areas = sorted(int(b["mask_area"]) for b in u_boxes)
    assert areas == [225, 600]
