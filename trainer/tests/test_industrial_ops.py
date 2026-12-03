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
