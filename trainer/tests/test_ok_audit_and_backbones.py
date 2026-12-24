"""Tests for unified DINOv2/DINOv3 offline backbone loader and OK sample pool audit engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from trainmaster_trainer.prelabel import backbones, ok_audit, registry


def test_normalize_backbone_key_and_aliases() -> None:
    assert backbones.normalize_backbone_key("dinov3") == "dinov3_vits16"
    assert backbones.normalize_backbone_key("dinov3-vits16") == "dinov3_vits16"
    assert backbones.normalize_backbone_key("dinov2") == "dinov2_vits14"
    assert backbones.normalize_backbone_key("dinov2-b") == "dinov2_vitb14"
    assert backbones.normalize_backbone_key(None, default="dinov3_vits16") == "dinov3_vits16"
    with pytest.raises(ValueError, match="不支持的 DINO 骨干"):
        backbones.normalize_backbone_key("unknown_vit")


def test_resolve_backbone_weight_supports_safetensors_and_forbids_silent_fallback(
    tmp_path: Path,
) -> None:
    # Even when dinov2_vits14 exists, requesting dinov3_vits16 must fail loudly (no silent fallback)
    (tmp_path / "dinov2_vits14_pretrain.pth").write_bytes(b"fake-dinov2")
    with pytest.raises(RuntimeError, match="缺少 DINOv3 ViT-S/16 离线权重文件"):
        backbones.resolve_backbone_weight(tmp_path, "dinov3_vits16")

    # Placing HuggingFace/timm safetensors directory unlocks dinov3_vits16 cleanly
    d3_dir = tmp_path / "dinov3-vits16"
    d3_dir.mkdir()
    sf = d3_dir / "model.safetensors"
    sf.write_bytes(b"fake-safetensors")
    spec, resolved = backbones.resolve_backbone_weight(tmp_path, "dinov3_vits16")
    assert spec.key == "dinov3_vits16"
    assert spec.patch_size == 16
    assert resolved == sf


def test_registry_dinov3_capability_probe(tmp_path: Path) -> None:
    spec = registry.MODEL_SPECS["dinov3"]
    ready, missing = registry.check_weights_present(tmp_path, spec)
    assert not ready
    assert missing == ["dinov3-vits16/model.safetensors"]

    (tmp_path / "dinov3-vits16").mkdir()
    (tmp_path / "dinov3-vits16" / "model.safetensors").write_bytes(b"weights")
    ready, missing = registry.check_weights_present(tmp_path, spec)
    assert ready
    assert missing == []


def test_letterbox_and_unmap_heatmap_preserves_geometry() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    # Simulate an industrial wide strip 600x150 (4:1 aspect ratio)
    rgb = np.zeros((150, 600, 3), dtype=np.uint8)
    canvas, geom = backbones.letterbox_rgb(rgb, 512, pad_value=114)
    assert canvas.shape == (512, 512, 3)
    assert geom["mode"] == "letterbox"
    assert geom["resized_w"] == 512
    assert geom["resized_h"] == 128
    assert geom["pad_left"] == 0
    assert geom["pad_top"] == (512 - 128) // 2

    # Valid patch mask must exclude top/bottom gray padding rows
    mask = backbones.letterbox_valid_patch_mask(32, geom)
    assert mask.shape == (32, 32)
    assert not mask[0, 16]
    assert not mask[31, 16]
    assert mask[16, 16]

    # Put a hotspot on the right half of the active strip in grid coords and verify unmapping
    grid_map = np.zeros((32, 32), dtype=np.float32)
    grid_map[14:18, 24:28] = 1.0
    orig_map = backbones.unmap_heatmap_to_orig(grid_map, geom)
    assert orig_map.shape == (150, 600)
    assert float(orig_map[:, 450:540].max()) > 0.7
    assert float(orig_map[:, 0:200].max()) < 0.05


def test_compute_domain_dedup_and_loo_flags_outlier_and_folds_duplicates() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    dim = 16
    n_patches = 9

    # Base normal feature prototype
    base_patches = rng.normal(size=(n_patches, dim)).astype(np.float32)
    base_patches /= np.linalg.norm(base_patches, axis=1, keepdims=True)

    # Create 5 normal images (items 0..4), with item 1 nearly identical to item 0 (duplicate),
    # plus 1 contaminated NG outlier (item 5) having a strong localized defect on patch 4.
    patch_list: list[np.ndarray] = []
    global_vecs: list[np.ndarray] = []

    for i in range(5):
        noise = 0.002 if i == 1 else 0.04
        p = base_patches + rng.normal(scale=noise, size=base_patches.shape).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        if i == 1:
            p = patch_list[0].copy()  # exact near-duplicate of item 0
        patch_list.append(p)
        g = p.mean(axis=0)
        global_vecs.append(g / np.linalg.norm(g))

    # Item 5: localized defect at patch 4 (opposite direction to normal prototype)
    ng_p = base_patches.copy()
    ng_p[4] = -base_patches[4]
    ng_p /= np.linalg.norm(ng_p, axis=1, keepdims=True)
    patch_list.append(ng_p)
    ng_g = ng_p.mean(axis=0)
    global_vecs.append(ng_g / np.linalg.norm(ng_g))

    metrics, maps = ok_audit.compute_domain_dedup_and_loo(
        np.stack(global_vecs, axis=0),
        patch_list,
        dedup_sim_threshold=0.992,
        knn_k=2,
        domain_key="camera_11_train",
    )
    assert len(metrics) == 6
    assert len(maps) == 6

    # Item 0 kept, Item 1 folded into same dedup cluster
    assert metrics[0]["is_dedup_kept"] is True
    assert metrics[1]["is_dedup_kept"] is False
    assert metrics[0]["dedup_cluster_id"] == metrics[1]["dedup_cluster_id"] != ""

    # Item 5 (NG outlier) must rank highest with 100th percentile and peak at patch 4
    outlier_score = metrics[5]["loo_score"]
    normal_max = max(metrics[i]["loo_score"] for i in range(5))
    assert outlier_score > normal_max * 2.0
    assert metrics[5]["loo_rank_pct"] == 100.0
    assert int(np.argmax(maps[5])) == 4


def test_compute_domain_dedup_and_loo_single_sample_edge_case() -> None:
    np = pytest.importorskip("numpy")
    p = np.ones((4, 8), dtype=np.float32)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    g = p.mean(axis=0, keepdims=True)
    metrics, maps = ok_audit.compute_domain_dedup_and_loo(g, [p], domain_key="solo")
    assert len(metrics) == 1
    assert metrics[0]["loo_score"] == 0.0
    assert metrics[0]["loo_rank_pct"] == 0.0
    assert metrics[0]["is_dedup_kept"] is True
    assert maps[0].shape == (4,)


def test_ok_pool_audit_task_runs_child_and_reports_complete(tmp_path: Path) -> None:
    posted: list[tuple[str, dict]] = []

    class FakeClient:
        def download(self, url: str, dest: Path, headers=None, timeout=None) -> None:
            dest.write_bytes(b"img-bytes")

        def post(self, url: str, payload: dict, headers=None, timeout=None) -> dict:
            posted.append((url, payload))
            return {"ok": True}

    fake_child = tmp_path / "fake_audit_child.py"
    fake_child.write_text(
        "\n".join(
            [
                "import argparse, json, sys",
                "p = argparse.ArgumentParser()",
                "p.add_argument('--spec-file', required=True)",
                "args = p.parse_args()",
                "spec = json.loads(open(args.spec_file, encoding='utf-8').read())",
                "print(json.dumps({'event': 'progress', 'stage': 'extracting', 'done': 1, 'total': 1}), flush=True)",
                "out_items = [",
                "    {'item_id': it['item_id'], 'domain_key': it['domain_key'], 'loo_score': 0.42,",
                "     'loo_rank_pct': 100.0, 'dedup_cluster_id': '', 'is_dedup_kept': True}",
                "    for it in spec['items']",
                "]",
                "done_msg = {'event': 'complete', 'ok': True, 'items': out_items,",
                "            'summary': {'total': len(out_items), 'dedup_dropped': 0}}",
                "print(json.dumps(done_msg), flush=True)",
            ]
        ),
        encoding="utf-8",
    )

    task = {
        "kind": ok_audit.KIND_OK_AUDIT,
        "id": 99,
        "options": {"backbone": "dinov3_vits16", "resize_mode": "letterbox"},
        "items": [
            {
                "item_id": 101,
                "domain_key": "camera_11_train",
                "rel_path": "camera_11_train/a.jpg",
                "url": "/api/v1/compute/agent/ok-audits/99/images/101/file",
            }
        ],
        "progress_url": "/api/v1/compute/agent/ok-audits/99/progress",
        "complete_url": "/api/v1/compute/agent/ok-audits/99/complete",
        "fail_url": "/api/v1/compute/agent/ok-audits/99/fail",
    }

    runner = ok_audit.OKPoolAuditTask(
        task,
        client=FakeClient(),  # type: ignore[arg-type]
        node_key="node-1",
        state_dir=tmp_path,
        command=[sys.executable, str(fake_child)],
        progress_interval=0.0,
    )
    status = runner.run()
    assert status == "succeeded"
    complete_calls = [p for url, p in posted if url.endswith("/complete")]
    assert len(complete_calls) == 1
    assert complete_calls[0]["items"][0]["item_id"] == 101
    assert complete_calls[0]["items"][0]["loo_score"] == 0.42


def test_unmap_heatmap_no_zero_bleed_on_edge_defect() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    rgb = np.zeros((150, 600, 3), dtype=np.uint8)
    _, geom = backbones.letterbox_rgb(rgb, 512, pad_value=114)
    mask = backbones.letterbox_valid_patch_mask(32, geom)
    # Uniform anomaly score 1.0 on ALL valid patches, 0.0 on padding rows.
    grid_map = np.where(mask, 1.0, 0.0).astype(np.float32)
    orig_map = backbones.unmap_heatmap_to_orig(grid_map, geom)
    assert orig_map.shape == (150, 600)
    # Top and bottom edges must NOT be attenuated toward 0 by adjacent padding rows.
    assert float(orig_map[0, :].min()) > 0.99
    assert float(orig_map[-1, :].min()) > 0.99


def test_validate_loaded_backbone_rejects_mismatched_keys(tmp_path: Path) -> None:
    from types import SimpleNamespace

    class FakeModel:
        def state_dict(self) -> dict[str, object]:
            return {
                "patch_embed.proj.weight": None,
                "blocks.0.attn.qkv.weight": None,
                "blocks.1.attn.qkv.weight": None,
                "norm.weight": None,
            }

    spec = backbones.BACKBONE_SPECS["dinov3_vits16"]
    bad = SimpleNamespace(
        missing_keys=["patch_embed.proj.weight", "blocks.0.attn.qkv.weight"],
        unexpected_keys=[],
    )
    with pytest.raises(RuntimeError, match="结构不匹配"):
        backbones._validate_loaded_backbone(FakeModel(), bad, spec, tmp_path / "model.safetensors")

    # Classifier head keys alone must NOT trigger an error.
    ok = SimpleNamespace(missing_keys=["head.weight", "fc_norm.bias"], unexpected_keys=[])
    backbones._validate_loaded_backbone(FakeModel(), ok, spec, tmp_path / "model.safetensors")

    # Common wrapper prefixes are stripped when matching target keys.
    stripped = backbones._strip_common_prefix(
        {"model.patch_embed.proj.weight": 1, "model.norm.weight": 2},
        set(FakeModel().state_dict().keys()),
    )
    assert "patch_embed.proj.weight" in stripped


def test_compute_domain_dedup_and_loo_respects_valid_mask() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    base = rng.normal(size=(9, 12)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    # Only middle 3 patches (3,4,5) are valid; padding patches (0..2, 6..8) differ wildly on item 2.
    vm = np.array([False, False, False, True, True, True, False, False, False], dtype=bool)
    patches = []
    globals_ = []
    for i in range(3):
        p = base.copy()
        if i == 2:
            p[~vm] = -base[~vm]  # wild difference ONLY in masked padding region
        patches.append(p)
        g = p[vm].mean(axis=0)
        globals_.append(g / np.linalg.norm(g))

    metrics, maps = ok_audit.compute_domain_dedup_and_loo(
        np.stack(globals_, axis=0),
        patches,
        valid_masks=[vm, vm, vm],
        dedup_sim_threshold=1.0,
        knn_k=1,
    )
    # Masked padding noise must yield 0.0 anomaly score on all 3 items.
    for m, mp in zip(metrics, maps, strict=True):
        assert m["loo_score"] < 1e-4
        assert float(np.max(mp[~vm])) == 0.0


def test_ok_pool_audit_task_skips_404_image_and_detects_remote_cancel_and_timeout(
    tmp_path: Path,
) -> None:
    from trainmaster_trainer.client import ApiError

    # 1. Single 404 image should be passed with path="" instead of aborting the whole audit.
    seen_items: list[dict] = []

    class ClientWith404:
        def download(self, url: str, dest: Path, headers=None, timeout=None) -> None:
            if "missing" in url:
                raise ApiError(404, "not_found", "not found")
            dest.write_bytes(b"img-bytes")

        def post(self, url: str, payload: dict, headers=None, timeout=None) -> dict:
            if url.endswith("/complete"):
                seen_items.extend(payload.get("items") or [])
            return {"ok": True}

    echo_child = tmp_path / "echo_child.py"
    echo_child.write_text(
        "\n".join(
            [
                "import argparse, json",
                "p = argparse.ArgumentParser()",
                "p.add_argument('--spec-file', required=True)",
                "spec = json.loads(open(p.parse_args().spec_file, encoding='utf-8').read())",
                "out = [",
                "    {'item_id': it['item_id'], 'domain_key': it['domain_key'],",
                "     'path': it['path'], 'is_dedup_kept': True}",
                "    for it in spec['items']",
                "]",
                "print(json.dumps({'event': 'complete', 'ok': True, 'items': out, 'summary': {}}), flush=True)",
            ]
        ),
        encoding="utf-8",
    )
    runner = ok_audit.OKPoolAuditTask(
        {
            "kind": ok_audit.KIND_OK_AUDIT,
            "id": 101,
            "options": {"backbone": "dinov3_vits16"},
            "items": [
                {"item_id": 1, "domain_key": "c1", "rel_path": "a.jpg", "url": "/ok/1"},
                {"item_id": 2, "domain_key": "c1", "rel_path": "b.jpg", "url": "/missing/2"},
            ],
            "progress_url": "/p",
            "complete_url": "/complete",
            "fail_url": "/fail",
        },
        client=ClientWith404(),  # type: ignore[arg-type]
        node_key="n1",
        state_dir=tmp_path,
        command=[sys.executable, str(echo_child)],
        progress_interval=0.5,
    )
    assert runner.run() == "succeeded"
    by_id = {it["item_id"]: it for it in seen_items}
    assert by_id[1]["path"] != ""
    assert by_id[2]["path"] == ""

    # 2. Timeout kills hanging child process cleanly.
    hang_child = tmp_path / "hang_child.py"
    hang_child.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    fails: list[dict] = []

    class SimpleClient:
        def download(self, url: str, dest: Path, headers=None, timeout=None) -> None:
            dest.write_bytes(b"x")

        def post(self, url: str, payload: dict, headers=None, timeout=None) -> dict:
            if url.endswith("/fail"):
                fails.append(payload)
            return {"ok": True}

    runner_to = ok_audit.OKPoolAuditTask(
        {
            "kind": ok_audit.KIND_OK_AUDIT,
            "id": 102,
            "options": {"backbone": "dinov3_vits16"},
            "items": [],
            "progress_url": "/p",
            "complete_url": "/complete",
            "fail_url": "/fail",
        },
        client=SimpleClient(),  # type: ignore[arg-type]
        node_key="n1",
        state_dir=tmp_path,
        command=[sys.executable, str(hang_child)],
        progress_interval=0.5,
        timeout=0.4,
    )
    assert runner_to.run() == "failed"
    assert len(fails) == 1 and "超时" in fails[0]["error"]

    # 3. Remote 409 on heartbeat cancels hanging child promptly without failing it.
    class CancelClient:
        def download(self, url: str, dest: Path, headers=None, timeout=None) -> None:
            dest.write_bytes(b"x")

        def post(self, url: str, payload: dict, headers=None, timeout=None) -> dict:
            if url.endswith("/p"):
                raise ApiError(409, "conflict", "canceled")
            return {"ok": True}

    runner_cancel = ok_audit.OKPoolAuditTask(
        {
            "kind": ok_audit.KIND_OK_AUDIT,
            "id": 103,
            "options": {"backbone": "dinov3_vits16"},
            "items": [],
            "progress_url": "/p",
            "complete_url": "/complete",
            "fail_url": "/fail",
        },
        client=CancelClient(),  # type: ignore[arg-type]
        node_key="n1",
        state_dir=tmp_path,
        command=[sys.executable, str(hang_child)],
        progress_interval=0.1,
        timeout=10.0,
    )
    assert runner_cancel.run() == "canceled"


def test_serve_dinov3_supports_memory_bank_endpoints(tmp_path: Path) -> None:
    from http import HTTPStatus

    from trainmaster_trainer.prelabel.serve import ServedModelInstance

    class _DummyClient:
        pass

    inst = ServedModelInstance(
        spec={
            "id": 7,
            "name": "dinov3-svc",
            "model": "dinov3",
            "port": 18105,
            "device": "cpu",
        },
        client=_DummyClient(),  # type: ignore[arg-type]
        node_key="n1",
        state_dir=tmp_path,
        data_dir=tmp_path,
    )
    info = inst._info_payload()
    assert "POST /memory-bank" in info["endpoints"]
    assert "DELETE /memory-bank" in info["endpoints"]
    # When worker is not started yet, memory-bank clear must return 503 (NOT 400 "不支持记忆库").
    status, payload = inst.handle_memory_bank_clear()
    assert status == HTTPStatus.SERVICE_UNAVAILABLE
    assert "不支持记忆库" not in payload["error"]
