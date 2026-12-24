"""YOLO 漏检挖掘与分域预标注训练节点单元测试：
- DINOv2 pos_embed 跨分辨率重采样（_load_state_dict_with_pos_embed）与三个加载器集成；
- 分域伪 OK 自举下载循环中的 calibrating 心跳续租。
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from trainmaster_trainer import prelabel
from trainmaster_trainer.prelabel import tasks as prelabel_tasks
from trainmaster_trainer.prelabel import worker


class _FakeTensor:
    """Minimal pure-Python 3D/4D tensor faithfully supporting shape, slicing, permute, reshape, and cat."""

    def __init__(
        self,
        data: list[float],
        shape: tuple[int, ...],
        *,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        expected = math.prod(shape) if shape else 1
        assert len(data) == expected, f"data len {len(data)} != shape {shape} ({expected})"
        self.data = list(data)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = device

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.data, self.shape, dtype="float32", device=self.device)

    def to(self, *, dtype: str | None = None, device: str | None = None) -> _FakeTensor:
        return _FakeTensor(
            self.data,
            self.shape,
            dtype=dtype or self.dtype,
            device=device or self.device,
        )

    def reshape(self, *shape: int) -> _FakeTensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(
            self.data, tuple(int(s) for s in shape), dtype=self.dtype, device=self.device
        )

    def permute(self, *dims: int) -> _FakeTensor:
        assert len(dims) == len(self.shape)
        new_shape = tuple(self.shape[d] for d in dims)
        old_strides = _strides(self.shape)
        new_strides = _strides(new_shape)
        total = math.prod(new_shape)
        out = [0.0] * total
        for flat_new in range(total):
            rem = flat_new
            new_idx = []
            for st in new_strides:
                q, rem = divmod(rem, st)
                new_idx.append(q)
            old_idx = [0] * len(self.shape)
            for new_pos, old_axis in enumerate(dims):
                old_idx[old_axis] = new_idx[new_pos]
            flat_old = sum(i * s for i, s in zip(old_idx, old_strides, strict=True))
            out[flat_new] = self.data[flat_old]
        return _FakeTensor(out, new_shape, dtype=self.dtype, device=self.device)

    def __getitem__(self, key: tuple[Any, ...]) -> _FakeTensor:
        assert isinstance(key, tuple) and len(key) == 3 and len(self.shape) == 3
        b_sl, n_sl, d_sl = key
        b_indices = range(*b_sl.indices(self.shape[0])) if isinstance(b_sl, slice) else [b_sl]
        n_indices = range(*n_sl.indices(self.shape[1])) if isinstance(n_sl, slice) else [n_sl]
        d_indices = range(*d_sl.indices(self.shape[2])) if isinstance(d_sl, slice) else [d_sl]
        s0, s1, s2 = _strides(self.shape)
        out: list[float] = []
        for bi in b_indices:
            for ni in n_indices:
                base = bi * s0 + ni * s1
                for di in d_indices:
                    out.append(self.data[base + di * s2])
        return _FakeTensor(
            out,
            (len(b_indices), len(n_indices), len(d_indices)),
            dtype=self.dtype,
            device=self.device,
        )

    def token(self, idx: int) -> list[float]:
        assert self.ndim == 3 and self.shape[0] == 1
        d = self.shape[2]
        start = idx * d
        return self.data[start : start + d]


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _fake_cat(tensors: list[_FakeTensor], dim: int = 1) -> _FakeTensor:
    assert dim == 1 and all(t.ndim == 3 for t in tensors)
    b = tensors[0].shape[0]
    d = tensors[0].shape[2]
    total_n = sum(t.shape[1] for t in tensors)
    out: list[float] = []
    for bi in range(b):
        for t in tensors:
            assert t.shape[0] == b and t.shape[2] == d
            chunk_len = t.shape[1] * d
            start = bi * chunk_len
            out.extend(t.data[start : start + chunk_len])
    return _FakeTensor(out, (b, total_n, d), dtype=tensors[0].dtype, device=tensors[0].device)


def _fake_interpolate(
    x: _FakeTensor,
    *,
    size: tuple[int, int],
    mode: str = "bicubic",
    align_corners: bool = False,
) -> _FakeTensor:
    assert mode == "bicubic" and align_corners is False
    assert x.ndim == 4
    b, c, oh, ow = x.shape
    nh, nw = int(size[0]), int(size[1])
    out: list[float] = []
    for bi in range(b):
        for ci in range(c):
            plane_off = (bi * c + ci) * oh * ow
            for y in range(nh):
                sy = min(oh - 1, max(0, int(((y + 0.5) * oh / nh) - 0.5)))
                for x_i in range(nw):
                    sx = min(ow - 1, max(0, int(((x_i + 0.5) * ow / nw) - 0.5)))
                    out.append(x.data[plane_off + sy * ow + sx])
    return _FakeTensor(out, (b, c, nh, nw), dtype=x.dtype, device=x.device)


def _install_fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    load_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Install a faithful fake torch + torch.nn.functional module into sys.modules."""
    calls: dict[str, Any] = {"interpolate_calls": [], "load_calls": []}

    def _interp(
        x: _FakeTensor,
        *,
        size: tuple[int, int],
        mode: str = "bicubic",
        align_corners: bool = False,
    ) -> _FakeTensor:
        calls["interpolate_calls"].append(
            {"in_shape": x.shape, "size": tuple(size), "mode": mode, "align_corners": align_corners}
        )
        return _fake_interpolate(x, size=size, mode=mode, align_corners=align_corners)

    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    f_mod.interpolate = _interp  # type: ignore[attr-defined]
    nn_mod.functional = f_mod  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.cat = _fake_cat  # type: ignore[attr-defined]
    calls["no_grad_entered"] = 0

    class _NoGrad:
        def __enter__(self) -> None:
            calls["no_grad_entered"] += 1

        def __exit__(self, *_exc: Any) -> None:
            return None

    torch_mod.no_grad = _NoGrad  # type: ignore[attr-defined]

    def _torch_load(path: str, **_kwargs: Any) -> Any:
        calls["load_calls"].append(path)
        return dict(load_state or {})

    torch_mod.load = _torch_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", f_mod)
    return calls


class _StrictShapeViT:
    """Mock timm VisionTransformer enforcing PyTorch's strict shape-match rule even with strict=False."""

    def __init__(
        self,
        *,
        grid_size: tuple[int, int],
        embed_dim: int = 384,
        num_prefix_tokens: int = 1,
        expose_patch_embed: bool = True,
        dtype: str = "float32",
    ) -> None:
        self.num_prefix_tokens = num_prefix_tokens
        if expose_patch_embed:
            self.patch_embed = types.SimpleNamespace(grid_size=grid_size)
        n_tokens = num_prefix_tokens + grid_size[0] * grid_size[1]
        # Distinct sentinel values for model-initialized prefix tokens so register padding is verifiable.
        data = [0.0] * (n_tokens * embed_dim)
        for p in range(num_prefix_tokens):
            for d in range(embed_dim):
                data[p * embed_dim + d] = float(-(p + 1) * 100 - d)
        self._state: dict[str, _FakeTensor] = {
            "pos_embed": _FakeTensor(data, (1, n_tokens, embed_dim), dtype=dtype),
            "cls_token": _FakeTensor([0.0] * embed_dim, (1, 1, embed_dim), dtype=dtype),
        }
        self.loaded_state: dict[str, Any] | None = None
        self.device = "cpu"
        self.is_eval = False

    def state_dict(self) -> dict[str, _FakeTensor]:
        return dict(self._state)

    def load_state_dict(
        self, state: dict[str, Any], strict: bool = True
    ) -> tuple[list[str], list[str]]:
        missing: list[str] = []
        unexpected: list[str] = []
        for k, v in state.items():
            if k not in self._state:
                unexpected.append(k)
                continue
            if tuple(v.shape) != tuple(self._state[k].shape):
                raise RuntimeError(
                    f"size mismatch for {k}: copying a param with shape {v.shape} "
                    f"from checkpoint, the shape in current model is {self._state[k].shape}."
                )
            self._state[k] = v
        for k in self._state:
            if k not in state:
                missing.append(k)
        if strict and (missing or unexpected):
            raise RuntimeError(f"strict mismatch: missing={missing} unexpected={unexpected}")
        self.loaded_state = dict(state)
        return missing, unexpected

    def eval(self) -> _StrictShapeViT:
        self.is_eval = True
        return self

    def to(self, device: str) -> _StrictShapeViT:
        self.device = device
        return self


def _make_checkpoint_pos_embed(
    grid: int,
    embed_dim: int,
    num_prefix: int,
    *,
    dtype: str = "float32",
) -> _FakeTensor:
    n_tokens = num_prefix + grid * grid
    data = [0.0] * (n_tokens * embed_dim)
    for p in range(num_prefix):
        for d in range(embed_dim):
            data[p * embed_dim + d] = float((p + 1) * 1000 + d)
    for idx in range(grid * grid):
        row, col = divmod(idx, grid)
        base = (num_prefix + idx) * embed_dim
        for d in range(embed_dim):
            data[base + d] = float(row * 0.1 + col * 0.01 + d * 0.001)
    return _FakeTensor(data, (1, n_tokens, embed_dim), dtype=dtype)


@pytest.mark.parametrize(
    ("img_size", "grid", "num_prefix", "expected_tokens"),
    [
        (224, 16, 1, 257),
        (336, 24, 1, 577),
        (518, 37, 1, 1370),
        (224, 16, 5, 261),
        (336, 24, 5, 581),
        (518, 37, 5, 1374),
    ],
)
def test_load_state_dict_with_pos_embed_bicubic_fallback(
    monkeypatch: pytest.MonkeyPatch,
    img_size: int,
    grid: int,
    num_prefix: int,
    expected_tokens: int,
) -> None:
    """518px checkpoint -> 224px / 336px / 518px passthrough via bicubic F.interpolate (CLS & register layouts)."""
    del img_size
    calls = _install_fake_torch(monkeypatch)
    # Ensure timm.layers.pos_embed is unavailable so the bicubic F.interpolate path is exercised.
    monkeypatch.setitem(sys.modules, "timm", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "timm.layers", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "timm.layers.pos_embed", None)  # type: ignore[arg-type]

    embed_dim = 384
    src_pos = _make_checkpoint_pos_embed(37, embed_dim, num_prefix, dtype="float16")
    cls_tok = _FakeTensor([7.0] * embed_dim, (1, 1, embed_dim), dtype="float16")
    ckpt = {"pos_embed": src_pos, "cls_token": cls_tok}
    model = _StrictShapeViT(
        grid_size=(grid, grid),
        embed_dim=embed_dim,
        num_prefix_tokens=num_prefix,
        dtype="float16",
    )

    worker._load_state_dict_with_pos_embed(model, ckpt)

    loaded_pos: _FakeTensor = model.state_dict()["pos_embed"]
    assert loaded_pos.shape == (1, expected_tokens, embed_dim)
    assert loaded_pos.dtype == "float16"
    # Caller's original checkpoint dict must not be mutated in place.
    assert ckpt["pos_embed"].shape == (1, 37 * 37 + num_prefix, embed_dim)

    # Every prefix token (CLS + any register tokens) must be preserved verbatim.
    for p in range(num_prefix):
        assert loaded_pos.token(p) == src_pos.token(p)

    if grid == 37:
        # 518px passthrough: zero interpolation calls, exact same tensor object preserved.
        assert calls["interpolate_calls"] == []
        assert calls["no_grad_entered"] == 0
        assert loaded_pos is src_pos
    else:
        assert calls["no_grad_entered"] == 1
        assert len(calls["interpolate_calls"]) == 1
        assert calls["interpolate_calls"][0] == {
            "in_shape": (1, embed_dim, 37, 37),
            "size": (grid, grid),
            "mode": "bicubic",
            "align_corners": False,
        }


def test_load_state_dict_with_pos_embed_uses_timm_resample_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When timm.layers.pos_embed.resample_abs_pos_embed is installed, prefer it for both CLS & register layouts."""
    calls = _install_fake_torch(monkeypatch)
    timm_calls: list[dict[str, Any]] = []

    def _fake_resample(
        posemb: _FakeTensor,
        new_size: list[int],
        old_size: list[int] | None = None,
        num_prefix_tokens: int = 1,
    ) -> _FakeTensor:
        timm_calls.append(
            {
                "in_shape": posemb.shape,
                "new_size": list(new_size),
                "old_size": list(old_size) if old_size is not None else None,
                "num_prefix_tokens": num_prefix_tokens,
            }
        )
        b, _, dim = posemb.shape
        oh, ow = old_size or (37, 37)
        nh, nw = new_size
        patch = posemb[:, num_prefix_tokens:, :].reshape(b, oh, ow, dim).permute(0, 3, 1, 2)
        patch = _fake_interpolate(patch, size=(nh, nw), mode="bicubic", align_corners=False)
        patch = patch.permute(0, 2, 3, 1).reshape(b, nh * nw, dim)
        if num_prefix_tokens > 0:
            return _fake_cat([posemb[:, :num_prefix_tokens, :], patch], dim=1)
        return patch

    timm_mod = types.ModuleType("timm")
    layers_mod = types.ModuleType("timm.layers")
    pos_mod = types.ModuleType("timm.layers.pos_embed")
    pos_mod.resample_abs_pos_embed = _fake_resample  # type: ignore[attr-defined]
    layers_mod.pos_embed = pos_mod  # type: ignore[attr-defined]
    timm_mod.layers = layers_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "timm", timm_mod)
    monkeypatch.setitem(sys.modules, "timm.layers", layers_mod)
    monkeypatch.setitem(sys.modules, "timm.layers.pos_embed", pos_mod)

    # 1) 1 CLS token: [1, 1370, 384] -> 224px [1, 257, 384]
    src_cls = _make_checkpoint_pos_embed(37, 384, 1)
    model_224 = _StrictShapeViT(grid_size=(16, 16), embed_dim=384, num_prefix_tokens=1)
    worker._load_state_dict_with_pos_embed(model_224, {"pos_embed": src_cls})
    assert model_224.state_dict()["pos_embed"].shape == (1, 257, 384)
    assert model_224.state_dict()["pos_embed"].token(0) == src_cls.token(0)

    # 2) Register-token layout (1 CLS + 4 registers): [1, 1374, 384] -> 336px [1, 581, 384]
    src_reg = _make_checkpoint_pos_embed(37, 384, 5)
    model_336_reg = _StrictShapeViT(
        grid_size=(24, 24),
        embed_dim=384,
        num_prefix_tokens=5,
        expose_patch_embed=False,
    )
    worker._load_state_dict_with_pos_embed(model_336_reg, {"pos_embed": src_reg})
    assert model_336_reg.state_dict()["pos_embed"].shape == (1, 581, 384)
    for p in range(5):
        assert model_336_reg.state_dict()["pos_embed"].token(p) == src_reg.token(p)

    # 3) Cross-prefix layout: 1-CLS checkpoint [1, 1370, 384] into 5-prefix register model [1, 261, 384]
    model_cross = _StrictShapeViT(grid_size=(16, 16), embed_dim=384, num_prefix_tokens=5)
    orig_reg_tokens = [model_cross.state_dict()["pos_embed"].token(p) for p in range(1, 5)]
    worker._load_state_dict_with_pos_embed(model_cross, {"pos_embed": src_cls})
    loaded_cross = model_cross.state_dict()["pos_embed"]
    assert loaded_cross.shape == (1, 261, 384)
    assert loaded_cross.token(0) == src_cls.token(0)
    for i, expected_reg in enumerate(orig_reg_tokens, start=1):
        assert loaded_cross.token(i) == expected_reg

    assert len(timm_calls) == 3
    assert timm_calls[0]["new_size"] == [16, 16] and timm_calls[0]["num_prefix_tokens"] == 1
    assert timm_calls[1]["new_size"] == [24, 24] and timm_calls[1]["num_prefix_tokens"] == 5
    assert timm_calls[2]["new_size"] == [16, 16] and timm_calls[2]["num_prefix_tokens"] == 0
    assert calls["interpolate_calls"] == []


def test_load_state_dict_with_pos_embed_rejects_embed_dim_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different embedding dimension (768 vs 384) must NOT be silently resampled."""
    _install_fake_torch(monkeypatch)
    src_vitb = _make_checkpoint_pos_embed(37, 768, 1)
    model_vits = _StrictShapeViT(grid_size=(16, 16), embed_dim=384, num_prefix_tokens=1)
    with pytest.raises(RuntimeError, match="size mismatch for pos_embed"):
        worker._load_state_dict_with_pos_embed(model_vits, {"pos_embed": src_vitb})


def test_all_three_dinov2_loaders_resample_pos_embed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All three DINOv2 loaders resample 518px checkpoints at 224px / 336px without crashing."""
    vits_ckpt = tmp_path / "dinov2_vits14_pretrain.pth"
    vits_ckpt.write_bytes(b"fake-vits-ckpt")
    vitb_dir = tmp_path / "dinov2_vitb14_timm"
    vitb_dir.mkdir()
    (vitb_dir / "pytorch_model.bin").write_bytes(b"fake-vitb-ckpt")

    states_by_path: dict[str, dict[str, Any]] = {
        str(vits_ckpt): {"pos_embed": _make_checkpoint_pos_embed(37, 384, 1)},
        str(vitb_dir / "pytorch_model.bin"): {
            "state_dict": {"pos_embed": _make_checkpoint_pos_embed(37, 768, 1)}
        },
    }

    _install_fake_torch(monkeypatch)
    sys.modules["torch"].load = lambda p, **_kw: dict(states_by_path[str(p)])  # type: ignore[attr-defined]

    timm_mod = types.ModuleType("timm")

    def _create_model(name: str, *, img_size: int = 518, **_kw: Any) -> _StrictShapeViT:
        grid = img_size // 14
        dim = 768 if "base" in name else 384
        return _StrictShapeViT(grid_size=(grid, grid), embed_dim=dim, num_prefix_tokens=1)

    timm_mod.create_model = _create_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "timm", timm_mod)
    monkeypatch.setitem(sys.modules, "timm.layers", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "timm.layers.pos_embed", None)  # type: ignore[arg-type]

    # 1. DomainGroupRunner default image_size=224 must NOT fall back to None / HSV histogram!
    dg = worker.DomainGroupRunner(tmp_path, {"mode": "folder_and_visual"}, device="cpu")
    assert dg.img_size == 224
    assert dg.model is not None
    assert dg.model.state_dict()["pos_embed"].shape == (1, 257, 384)

    # 2. DINOv2Runner at image_size=336 resamples [1, 1370, 384] -> [1, 577, 384]
    dino = worker.DINOv2Runner(tmp_path, {"image_size": 336}, [], device="cpu")
    assert dino.img_size == 336
    assert dino.model.state_dict()["pos_embed"].shape == (1, 577, 384)

    # 3. _load_dinov2_vitb14_backbone at img_size=224 resamples [1, 1370, 768] -> [1, 257, 768]
    vitb = worker._load_dinov2_vitb14_backbone(tmp_path, 224, "cpu")
    assert vitb.state_dict()["pos_embed"].shape == (1, 257, 768)


def test_grouped_bootstrap_download_loop_renews_calibrating_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Slow NAS candidate downloads in use_grouped_anomaly_mode must periodically renew _heartbeat('calibrating')."""
    fake_script = tmp_path / "fake_boot_worker.py"
    fake_script.write_text(
        """
import json, sys

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
sys.stdout.write(json.dumps({"ready": True, "model": spec["model"], "device": "cpu"}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    cmd = req.get("cmd")
    if cmd == "bootstrap_ok":
        cands = req.get("candidate_paths") or []
        sys.stdout.write(json.dumps({
            "id": req["id"],
            "ok": True,
            "selected_indices": [0, 1],
            "memory_bank_size": 2,
            "calibration": {"method": "p99", "threshold": 0.4},
        }) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({
        "id": req["id"],
        "ok": True,
        "width": 200,
        "height": 200,
        "boxes": [],
        "max_score": 0.15,
    }) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    clock = [100.0]

    class _SlowDownloadClient:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.pages = [{"items": items, "remaining": len(items)}, {"items": [], "remaining": 0}]
            self.posts: list[tuple[str, Any]] = []

        def get(
            self, path: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0
        ) -> Any:
            del headers, timeout
            if "/images" in path:
                return self.pages.pop(0) if self.pages else {"items": [], "remaining": 0}
            return {"items": [], "total": 0}

        def post(
            self,
            path: str,
            payload: Any,
            *,
            headers: dict[str, str] | None = None,
            timeout: float = 30.0,
        ) -> Any:
            del headers, timeout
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
            del path, headers, timeout
            # Simulate a slow NAS transfer of 12s per image against progress_interval=20s.
            clock[0] += 12.0
            dest.write_bytes(b"fake-img")

    monkeypatch.setattr(prelabel_tasks.time, "monotonic", lambda: clock[0])

    items = [
        {
            "id": i,
            "dataset_id": 6,
            "image_id": 500 + i,
            "rel_path": f"cam0/img_{i}.jpg",
            "file_name": f"img_{i}.jpg",
            "domain_group": "cam0",
            "url": f"/img/{i}",
        }
        for i in range(1, 7)
    ]
    client = _SlowDownloadClient(items)
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 99,
        "step_index": 5,
        "model": "dinov2",
        "params": {
            "method": "memory_bank",
            "group_by": "domain_group",
            "auto_bootstrap_ok": True,
            "bootstrap_min_ok": 4,
            "bootstrap_max_ok": 6,
            "bootstrap_keep_ratio": 0.70,
        },
        "images_url": "/step/images",
        "progress_url": "/step/progress",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }

    res = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="k",
        state_dir=tmp_path / "state",
        command=[sys.executable, str(fake_script)],
        progress_interval=20.0,
    ).run()
    assert res == "succeeded"

    calibrating_hbs = [
        payload
        for path, payload in client.posts
        if path == "/step/progress" and payload.get("stage") == "calibrating"
    ]
    # Initial calibrating heartbeat + >=3 periodic renewals during 6 x 12s downloads + pre-bootstrap refresh.
    assert len(calibrating_hbs) >= 4


def test_grouped_bootstrap_keepalive_renews_during_blocking_rpc_and_skip_omits_max_score(
    tmp_path: Path,
) -> None:
    """Blocking bootstrap_ok renews calibrating heartbeat via keepalive; fallback='skip' omits numeric max_score."""
    fake_script = tmp_path / "fake_slow_boot_worker.py"
    fake_script.write_text(
        """
import json, sys, time

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
sys.stdout.write(json.dumps({"ready": True, "model": spec["model"], "device": "cpu"}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    if req.get("cmd") == "bootstrap_ok":
        time.sleep(0.25)
        sys.stdout.write(json.dumps({
            "id": req["id"],
            "ok": True,
            "selected_indices": [0, 1],
            "memory_bank_size": 2,
            "calibration": {"method": "p99", "threshold": 0.4},
        }) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({
        "id": req["id"],
        "ok": True,
        "width": 200,
        "height": 200,
        "boxes": [],
        "max_score": 0.12,
    }) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    class _Client:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.pages = [{"items": items, "remaining": len(items)}, {"items": [], "remaining": 0}]
            self.posts: list[tuple[str, Any]] = []

        def get(
            self, path: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0
        ) -> Any:
            del headers, timeout
            if "/images" in path:
                return self.pages.pop(0) if self.pages else {"items": [], "remaining": 0}
            return {"items": [], "total": 0}

        def post(
            self,
            path: str,
            payload: Any,
            *,
            headers: dict[str, str] | None = None,
            timeout: float = 30.0,
        ) -> Any:
            del headers, timeout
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
            del path, headers, timeout
            dest.write_bytes(b"fake-img")

    # Group cam0 has 4 images (>= min_ok=4 -> runs slow bootstrap_ok); cam1 has 1 image (< min_ok -> fallback='skip').
    items = [
        {
            "id": i,
            "dataset_id": 6,
            "image_id": 700 + i,
            "rel_path": f"cam0/img_{i}.jpg",
            "file_name": f"img_{i}.jpg",
            "domain_group": "cam0",
            "url": f"/img/{i}",
        }
        for i in range(1, 5)
    ] + [
        {
            "id": 99,
            "dataset_id": 6,
            "image_id": 799,
            "rel_path": "cam1/rare.jpg",
            "file_name": "rare.jpg",
            "domain_group": "cam1",
            "url": "/img/99",
        }
    ]
    client = _Client(items)
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 100,
        "step_index": 5,
        "model": "dinov2",
        "params": {
            "method": "memory_bank",
            "group_by": "domain_group",
            "auto_bootstrap_ok": True,
            "bootstrap_min_ok": 4,
            "bootstrap_max_ok": 6,
            "bootstrap_fallback": "skip",
        },
        "images_url": "/step/images",
        "progress_url": "/step/progress",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }

    res = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="k",
        state_dir=tmp_path / "state-keepalive",
        command=[sys.executable, str(fake_script)],
        progress_interval=0.06,
    ).run()
    assert res == "succeeded"

    calibrating_hbs = [
        payload
        for path, payload in client.posts
        if path == "/step/progress" and payload.get("stage") == "calibrating"
    ]
    # Initial calibrating + pre-bootstrap + >=2 background keepalive ticks during 0.25s RPC + cam1 calibrating.
    assert len(calibrating_hbs) >= 5

    submitted = {
        int(r["id"]): r
        for path, payload in client.posts
        if path == "/step/results"
        for r in payload["results"]
    }
    assert submitted[99]["fallback"] == "skip"
    assert submitted[99].get("max_score") is None


def test_compute_musc_fallback_threshold_fixes_small_domain_low_scale_floor() -> None:
    """MuSc fallback threshold adapts to max(p80, p50*1.25) instead of hardcoded 0.35/0.45 floor."""
    # Real DINOv2-S/14 small-domain cosine-distance peaks (all < 0.35 -> previously 0% recall!).
    peaks = [0.12, 0.14, 0.15, 0.16, 0.24, 0.29]
    thr = worker._compute_musc_fallback_threshold(peaks, {"score_threshold": 0.45})
    assert thr < 0.29, (
        f"adaptive threshold {thr} must catch 0.29 outlier despite score_threshold=0.45"
    )
    assert thr >= 0.155 * 1.25 - 1e-9
    # Verify outlier 0.29 passes while clean median 0.15 stays below threshold.
    assert 0.29 >= thr > 0.16

    # All-clean small domain: tight distribution -> p50*1.25 lifts threshold above max peak -> 0 FP!
    clean_peaks = [0.14, 0.15, 0.15, 0.16, 0.17]
    thr_clean = worker._compute_musc_fallback_threshold(clean_peaks, {"score_threshold": 0.45})
    assert thr_clean == pytest.approx(0.15 * 1.25, rel=1e-6)
    assert all(p < thr_clean for p in clean_peaks)

    # Tiny 2-3 image domain also adapts instead of falling back to 0.45!
    thr_three = worker._compute_musc_fallback_threshold(
        [0.14, 0.15, 0.28], {"score_threshold": 0.45}
    )
    assert 0.15 < thr_three < 0.28

    # Degenerate all-zero identical frames stay protected by 1e-4 positive floor (no whole-image FP).
    thr_zero = worker._compute_musc_fallback_threshold([0.0, 0.0, 0.0, 0.0], {})
    assert thr_zero == pytest.approx(1e-4, rel=1e-6)

    # Explicit musc_min_threshold override is honored when configured.
    thr_override = worker._compute_musc_fallback_threshold(
        peaks, {"score_threshold": 0.45, "musc_min_threshold": 0.25}
    )
    assert thr_override == pytest.approx(0.25, rel=1e-6)

    # Single-image batch has no peers -> falls back to score_threshold.
    thr_single = worker._compute_musc_fallback_threshold([0.20], {"score_threshold": 0.42})
    assert thr_single == pytest.approx(0.42, rel=1e-6)

    # Non-finite values (NaN / Inf) are safely ignored.
    thr_nan = worker._compute_musc_fallback_threshold(
        [0.14, float("nan"), 0.16, float("inf"), 0.28], {"score_threshold": 0.45}
    )
    assert math.isfinite(thr_nan) and 0.16 < thr_nan < 0.28


def test_opencv_skip_if_no_boxes_avoids_nas_download_on_empty_bucket_c(
    tmp_path: Path,
) -> None:
    """OpenCV post-filter with skip_if_no_boxes=True skips downloading 0-box images while running boxed ones."""
    fake_script = tmp_path / "fake_cv_worker.py"
    fake_script.write_text(
        """
import json, sys

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
sys.stdout.write(json.dumps({"ready": True, "model": spec["model"], "device": "cpu"}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    boxes = req.get("boxes") or []
    sys.stdout.write(json.dumps({
        "id": req["id"],
        "ok": True,
        "width": 200,
        "height": 200,
        "boxes": boxes,
        "max_score": max((float(b.get("score", 0.0)) for b in boxes), default=0.0),
        "scalars": {"kept_count": len(boxes), "dropped_white_bg": 0},
    }) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    class _TrackingClient:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.pages = [{"items": items, "remaining": len(items)}, {"items": [], "remaining": 0}]
            self.downloaded: list[str] = []
            self.posts: list[tuple[str, Any]] = []

        def get(
            self, path: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0
        ) -> Any:
            del headers, timeout
            if "/images" in path:
                return self.pages.pop(0) if self.pages else {"items": [], "remaining": 0}
            return {"items": [], "total": 0}

        def post(
            self,
            path: str,
            payload: Any,
            *,
            headers: dict[str, str] | None = None,
            timeout: float = 30.0,
        ) -> Any:
            del headers, timeout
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
            del headers, timeout
            self.downloaded.append(path)
            dest.write_bytes(b"fake-img")

    items = [
        {"id": 1, "file_name": "clean_1.jpg", "url": "/img/1", "boxes": []},
        {"id": 2, "file_name": "clean_2.jpg", "url": "/img/2", "boxes": []},
        {
            "id": 3,
            "file_name": "hit_3.jpg",
            "url": "/img/3",
            "boxes": [{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "label": "Other", "score": 0.7}],
        },
    ]
    client = _TrackingClient(items)
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 201,
        "step_index": 11,
        "model": "opencv",
        "params": {
            "code": "def run(inputs, params, ctx):\n    return {'boxes': inputs['boxes']}\n",
            "skip_if_no_boxes": True,
        },
        "images_url": "/step/images",
        "progress_url": "/step/progress",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }

    res = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="k",
        state_dir=tmp_path / "state-skip-cv",
        command=[sys.executable, str(fake_script)],
    ).run()
    assert res == "succeeded"
    # Only image #3 (with boxes) was downloaded from NAS; #1 and #2 short-circuited!
    assert client.downloaded == ["/img/3"]
    submitted = {
        int(r["id"]): r
        for path, payload in client.posts
        if path == "/step/results"
        for r in payload["results"]
    }
    assert set(submitted.keys()) == {1, 2, 3}
    assert submitted[1]["boxes"] == [] and submitted[1]["scalars"] == {
        "box_count": 0,
        "skipped_empty_boxes": True,
    }
    assert submitted[2]["boxes"] == [] and submitted[2]["scalars"] == {
        "box_count": 0,
        "skipped_empty_boxes": True,
    }
    assert len(submitted[3]["boxes"]) == 1

    # String "false" must NOT trigger bool("false") == True skipping!
    client_false = _TrackingClient(items)
    task_false = {
        **task,
        "params": {
            "code": "def run(inputs, params, ctx):\n    return {'boxes': inputs['boxes']}\n",
            "skip_if_no_boxes": "false",
        },
    }
    res_false = prelabel_tasks.PrelabelStepTask(
        task_false,
        client=client_false,  # type: ignore[arg-type]
        node_key="k",
        state_dir=tmp_path / "state-skip-cv-false",
        command=[sys.executable, str(fake_script)],
    ).run()
    assert res_false == "succeeded"
    assert client_false.downloaded == ["/img/1", "/img/2", "/img/3"]


def test_grouped_musc_fallback_keeps_small_subdomain_in_single_chunk(tmp_path: Path) -> None:
    """Subdomain with 19 images (< bootstrap_min_ok=20) runs as one MuSc batch instead of splitting [16, 3]."""
    fake_script = tmp_path / "fake_musc_chunk_worker.py"
    fake_script.write_text(
        """
import json, sys

spec = json.loads(sys.argv[sys.argv.index("--spec") + 1])
sys.stdout.write(json.dumps({"ready": True, "model": spec["model"], "device": "cpu"}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    if not raw.strip():
        break
    req = json.loads(raw)
    if req.get("cmd") == "infer_musc_fallback":
        items = req.get("items") or []
        results = [
            {
                "id": it["id"],
                "ok": True,
                "width": 200,
                "height": 200,
                "boxes": [],
                "max_score": 0.18,
                "fallback": "musc",
                "scalars": {"effective_threshold": 0.22, "chunk_len": len(items)},
            }
            for it in items
        ]
        sys.stdout.write(json.dumps({"id": req["id"], "ok": True, "results": results}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({"id": req["id"], "ok": True}) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    class _Client:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.pages = [{"items": items, "remaining": len(items)}, {"items": [], "remaining": 0}]
            self.posts: list[tuple[str, Any]] = []

        def get(
            self, path: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0
        ) -> Any:
            del headers, timeout
            if "/images" in path:
                return self.pages.pop(0) if self.pages else {"items": [], "remaining": 0}
            return {"items": [], "total": 0}

        def post(
            self,
            path: str,
            payload: Any,
            *,
            headers: dict[str, str] | None = None,
            timeout: float = 30.0,
        ) -> Any:
            del headers, timeout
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
            del path, headers, timeout
            dest.write_bytes(b"fake-img")

    # 19 images (< bootstrap_min_ok=20) with default batch_size=16 -> must NOT split into [16, 3]!
    items = [
        {
            "id": i,
            "dataset_id": 7,
            "image_id": 1000 + i,
            "rel_path": f"cam8/img_{i}.jpg",
            "file_name": f"img_{i}.jpg",
            "domain_group": "cam8__small",
            "url": f"/img/{i}",
        }
        for i in range(1, 20)
    ]
    client = _Client(items)
    task = {
        "kind": prelabel.KIND_STEP,
        "id": 202,
        "step_index": 10,
        "model": "dinov2",
        "params": {
            "method": "memory_bank",
            "group_by": "domain_group",
            "auto_bootstrap_ok": True,
            "bootstrap_min_ok": 20,
            "bootstrap_max_ok": 60,
            "bootstrap_fallback": "musc",
        },
        "images_url": "/step/images",
        "progress_url": "/step/progress",
        "results_url": "/step/results",
        "complete_url": "/step/complete",
        "fail_url": "/step/fail",
    }

    res = prelabel_tasks.PrelabelStepTask(
        task,
        client=client,  # type: ignore[arg-type]
        node_key="k",
        state_dir=tmp_path / "state-musc-chunk",
        command=[sys.executable, str(fake_script)],
    ).run()
    assert res == "succeeded"
    submitted = [
        r for path, payload in client.posts if path == "/step/results" for r in payload["results"]
    ]
    assert len(submitted) == 19
    assert all(r["scalars"]["chunk_len"] == 19 for r in submitted)


def test_builtin_plane_opencv_scripts_parse_and_stay_synced_between_go_and_ts() -> None:
    """Verify plane_cam8_roi_preprocess and white_bg_box_filter parse cleanly and match Go/TS."""
    import ast
    import re

    repo_root = Path(__file__).resolve().parents[2]
    merge_go = (repo_root / "backend/internal/prelabel/merge.go").read_text(encoding="utf-8")
    ocv_ts = (
        repo_root / "frontend/src/features/prelabel/components/opencv-templates.ts"
    ).read_text(encoding="utf-8")

    pairs = [
        ("IndustrialPlaneCam8RoiPreprocessPyCode", "plane_cam8_roi_preprocess"),
        ("IndustrialWhiteBgBoxFilterPyCode", "white_bg_box_filter"),
        ("IndustrialBluedPlaneUncropPyCode", "blued_plane_uncrop_preprocess"),
        ("IndustrialBluedPlaneRectifyPyCode", "blued_plane_rectify"),
        ("IndustrialBluedPlaneBgBoxFilterPyCode", "blued_plane_bg_box_filter"),
    ]
    for go_const, ts_key in pairs:
        m_go = re.search(rf"{go_const}\s*=\s*`([^`]+)`", merge_go, re.S)
        assert m_go is not None, f"missing Go constant {go_const}"
        go_code = m_go.group(1)

        m_ts = re.search(rf'key:\s*"{ts_key}".*?code:\s*`([^`]+)`', ocv_ts, re.S)
        assert m_ts is not None, f"missing TS template {ts_key}"
        ts_code = m_ts.group(1)

        assert go_code == ts_code, f"Go {go_const} and TS {ts_key} scripts drifted out of sync!"
        tree = ast.parse(go_code)
        fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        assert "run" in fn_names, f"{go_const} must define run(inputs, params, ctx)"


def test_dinov2_and_anomalib_infer_musc_fallback_runtime_adaptive_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DINOv2Runner & AnomalibRunner infer_musc_fallback use adaptive threshold & emit effective_threshold."""

    class _FakeVec:
        def __init__(self, vals: list[float]) -> None:
            self.vals = [float(v) for v in vals]

        def astype(self, _dtype: Any) -> _FakeVec:
            return self

        def __truediv__(self, scalar: float) -> _FakeVec:
            return _FakeVec([v / scalar for v in self.vals])

    class _FakePatchMat:
        def __init__(self, grid: int, dim: int = 4) -> None:
            self.grid = grid
            self.dim = dim

        def mean(self, axis: int = 0) -> _FakeVec:
            assert axis == 0
            return _FakeVec([1.0] * self.dim)

        def reshape(self, g1: int, g2: int, _d: int) -> tuple[int, int, int]:
            return (g1, g2, self.dim)

    class _FakePatchesTensor:
        def __init__(self, grid: int) -> None:
            self.grid = grid

        def cpu(self) -> _FakePatchesTensor:
            return self

        def numpy(self) -> _FakePatchMat:
            return _FakePatchMat(self.grid)

    class _FakeBgr:
        shape = (120, 200, 3)

    class _FakeMap:
        def __init__(self, peak: float) -> None:
            self.peak = float(peak)
            self.shape = (4, 4)

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"  # type: ignore[attr-defined]
    fake_np.stack = lambda seq, axis=0: list(seq)  # type: ignore[attr-defined]
    fake_np.max = lambda m: float(m.peak)  # type: ignore[attr-defined]
    fake_np.linalg = types.SimpleNamespace(  # type: ignore[attr-defined]
        norm=lambda v: math.sqrt(sum(x * x for x in v.vals))
    )
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    peaks_by_path = {
        "/img/0.jpg": 0.12,
        "/img/1.jpg": 0.14,
        "/img/2.jpg": 0.15,
        "/img/3.jpg": 0.16,
        "/img/4.jpg": 0.24,
        "/img/5.jpg": 0.29,
    }

    def _fake_read_bgr(path: str) -> _FakeBgr:
        if path == "/img/bad.jpg":
            raise OSError("corrupt image")
        return _FakeBgr()

    seen_thresholds: list[float] = []

    def _fake_extract_boxes(
        score_map: _FakeMap,
        _w: int,
        _h: int,
        *,
        threshold: float,
        **_kw: Any,
    ) -> tuple[list[dict[str, Any]], list[str], str, float]:
        seen_thresholds.append(float(threshold))
        boxes = (
            [{"x1": 10.0, "y1": 10.0, "x2": 30.0, "y2": 30.0, "score": score_map.peak}]
            if score_map.peak >= threshold
            else []
        )
        return boxes, [], "", score_map.peak

    monkeypatch.setattr(worker, "_read_bgr", _fake_read_bgr)
    monkeypatch.setattr(worker.industrial_ops, "apply_aug_filter", lambda bgr, *_a, **_kw: bgr)
    monkeypatch.setattr(
        worker.industrial_ops, "extract_boxes_from_raw_heatmap", _fake_extract_boxes
    )
    monkeypatch.setattr(worker.industrial_ops, "encode_raw_heatmap_b64", lambda _m: ("", [4, 4]))
    monkeypatch.setattr(
        worker,
        "musc_score_batch",
        lambda grids, _clss, **_kw: [
            _FakeMap(peaks_by_path[f"/img/{i}.jpg"]) for i in range(len(grids))
        ],
    )

    items = [{"id": i, "path": f"/img/{i}.jpg"} for i in range(6)] + [
        {"id": 99, "path": "/img/bad.jpg"}
    ]
    expected_thr = worker._compute_musc_fallback_threshold(
        list(peaks_by_path.values()), {"score_threshold": 0.45}
    )
    assert 0.16 < expected_thr < 0.29

    # 1. DINOv2Runner.infer_musc_fallback
    dino = object.__new__(worker.DINOv2Runner)
    dino.device = "cpu"
    dino.params = {"score_threshold": 0.45, "de_reflection": False}
    dino._extract_tokens = lambda _bgr: (_FakePatchesTensor(4), 4)  # type: ignore[method-assign]

    seen_thresholds.clear()
    res_dino = dino.infer_musc_fallback(items)
    assert len(res_dino) == 7
    assert res_dino[6] == {"id": 99, "ok": False, "error": "corrupt image"}
    assert len(seen_thresholds) == 6
    assert all(math.isclose(thr, expected_thr, rel_tol=1e-6) for thr in seen_thresholds)
    assert len(res_dino[0]["boxes"]) == 0 and len(res_dino[3]["boxes"]) == 0
    assert (
        len(res_dino[5]["boxes"]) == 1
    )  # 0.29 outlier caught (previously missed under 0.35 floor!)
    assert res_dino[5]["fallback"] == "musc"
    assert math.isclose(res_dino[5]["scalars"]["effective_threshold"], expected_thr, abs_tol=1e-5)

    # 2. AnomalibRunner.infer_musc_fallback
    anom = object.__new__(worker.AnomalibRunner)
    anom.device = "cpu"
    anom.params = {"score_threshold": 0.45, "de_reflection": False}
    anom._extract_tokens = lambda _bgr, multi_layer=True: (_FakePatchesTensor(4), 4)  # type: ignore[method-assign]

    seen_thresholds.clear()
    res_anom = anom.infer_musc_fallback(items)
    assert len(res_anom) == 7
    assert res_anom[6] == {"id": 99, "ok": False, "error": "corrupt image"}
    assert len(seen_thresholds) == 6
    assert all(math.isclose(thr, expected_thr, rel_tol=1e-6) for thr in seen_thresholds)
    assert len(res_anom[0]["boxes"]) == 0 and len(res_anom[5]["boxes"]) == 1
    assert res_anom[5]["fallback"] == "musc"
    assert math.isclose(res_anom[5]["scalars"]["effective_threshold"], expected_thr, abs_tol=1e-5)


def test_plane_cam8_roi_and_white_bg_filter_scripts_execute_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute real Go-synced plane_cam8_roi_preprocess & white_bg_box_filter scripts across edge cases."""
    import re

    from trainmaster_trainer.prelabel import tm_cv

    class _FakeArray:
        """Minimal 1D/2D/3D pure-Python numeric/bool array faithfully backing the two OpenCV scripts."""

        def __init__(self, data: list[Any], shape: tuple[int, ...]) -> None:
            self.data = data
            self.shape = tuple(int(s) for s in shape)

        @property
        def size(self) -> int:
            return math.prod(self.shape) if self.shape else 0

        def copy(self) -> _FakeArray:
            if len(self.shape) == 1:
                return _FakeArray(list(self.data), self.shape)
            if len(self.shape) == 2:
                return _FakeArray([list(row) for row in self.data], self.shape)
            return _FakeArray([[list(px) for px in row] for row in self.data], self.shape)

        def _flat(self) -> list[Any]:
            if len(self.shape) == 1:
                return list(self.data)
            if len(self.shape) == 2:
                return [v for row in self.data for v in row]
            return [c for row in self.data for px in row for c in px]

        def _elem_op(self, other: Any, fn: Any) -> _FakeArray:
            if len(self.shape) == 1:
                if isinstance(other, _FakeArray):
                    return _FakeArray(
                        [fn(a, b) for a, b in zip(self.data, other.data, strict=True)],
                        self.shape,
                    )
                return _FakeArray([fn(a, other) for a in self.data], self.shape)
            assert len(self.shape) == 2
            if isinstance(other, _FakeArray):
                return _FakeArray(
                    [
                        [fn(a, b) for a, b in zip(r1, r2, strict=True)]
                        for r1, r2 in zip(self.data, other.data, strict=True)
                    ],
                    self.shape,
                )
            return _FakeArray([[fn(a, other) for a in row] for row in self.data], self.shape)

        def __ge__(self, other: Any) -> _FakeArray:
            return self._elem_op(other, lambda a, b: a >= b)

        def __gt__(self, other: Any) -> _FakeArray:
            return self._elem_op(other, lambda a, b: a > b)

        def __lt__(self, other: Any) -> _FakeArray:
            return self._elem_op(other, lambda a, b: a < b)

        def __and__(self, other: _FakeArray) -> _FakeArray:
            return self._elem_op(other, lambda a, b: bool(a) and bool(b))

        def __or__(self, other: _FakeArray) -> _FakeArray:
            return self._elem_op(other, lambda a, b: bool(a) or bool(b))

        def __invert__(self) -> _FakeArray:
            return self._elem_op(None, lambda a, _: not bool(a))

        def astype(self, _dtype: Any) -> _FakeArray:
            return self._elem_op(None, lambda a, _: int(bool(a)) if isinstance(a, bool) else int(a))

        def __mul__(self, other: Any) -> _FakeArray:
            return self._elem_op(other, lambda a, b: a * b)

        def __getitem__(self, key: Any) -> Any:
            if len(self.shape) == 1:
                if isinstance(key, slice):
                    sub = self.data[key]
                    return _FakeArray(sub, (len(sub),))
                return self.data[int(key)]
            if isinstance(key, tuple):
                r_key, c_key = key[0], key[1]
                if isinstance(r_key, _FakeArray):
                    rows = [self.data[int(i)] for i in r_key.data]
                elif isinstance(r_key, slice):
                    rows = self.data[r_key]
                else:
                    rows = [self.data[int(r_key)]]
                if isinstance(c_key, slice):
                    sliced = [row[c_key] for row in rows]
                else:
                    sliced = [[row[int(c_key)]] for row in rows]
                nh = len(sliced)
                nw = len(sliced[0]) if nh > 0 else 0
                if len(self.shape) == 3:
                    return _FakeArray(sliced, (nh, nw, self.shape[2]))
                return _FakeArray(sliced, (nh, nw))
            raise TypeError(f"unsupported index: {key!r}")

    def _np_mean(arr: _FakeArray, axis: int | None = None) -> Any:
        if axis is None:
            flat = [float(v) for v in arr._flat()]
            return sum(flat) / len(flat) if flat else 0.0
        assert len(arr.shape) == 2
        if axis == 1:
            return _FakeArray(
                [sum(float(v) for v in row) / max(1, len(row)) for row in arr.data],
                (arr.shape[0],),
            )
        assert axis == 0
        h, w = arr.shape
        return _FakeArray(
            [sum(float(arr.data[r][c]) for r in range(h)) / max(1, h) for c in range(w)],
            (w,),
        )

    def _np_sum(arr: _FakeArray, axis: int = 0) -> _FakeArray:
        assert len(arr.shape) == 2 and axis == 0
        h, w = arr.shape
        return _FakeArray(
            [sum(int(arr.data[r][c]) for r in range(h)) for c in range(w)],
            (w,),
        )

    def _np_std(arr: _FakeArray) -> float:
        flat = [float(v) for v in arr._flat()]
        if not flat:
            return 0.0
        mu = sum(flat) / len(flat)
        return math.sqrt(sum((v - mu) ** 2 for v in flat) / len(flat))

    def _np_where(cond: _FakeArray) -> tuple[_FakeArray]:
        assert len(cond.shape) == 1
        idxs = [i for i, v in enumerate(cond.data) if bool(v)]
        return (_FakeArray(idxs, (len(idxs),)),)

    def _np_zeros(shape: tuple[int, int], dtype: Any = None) -> _FakeArray:
        h, w = int(shape[0]), int(shape[1])
        return _FakeArray([[0] * w for _ in range(h)], (h, w))

    def _make_bgr(gray_rows: list[list[int]]) -> _FakeArray:
        h = len(gray_rows)
        w = len(gray_rows[0])
        return _FakeArray([[[v, v, v] for v in row] for row in gray_rows], (h, w, 3))

    def _cv2_get_structuring_element(shape: int, ksize: tuple[int, int]) -> list[tuple[int, int]]:
        kw, kh = int(ksize[0]), int(ksize[1])
        rx, ry = kw // 2, kh // 2
        offsets: list[tuple[int, int]] = []
        for dy in range(-ry, ry + 1):
            if (
                shape == 2 and rx > 0 and ry > 0
            ):  # MORPH_ELLIPSE (matches OpenCV cvRound half-width)
                max_dx = int(round(rx * math.sqrt(max(0.0, 1.0 - (dy * dy) / float(ry * ry)))))
            else:
                max_dx = rx
            for dx in range(-max_dx, max_dx + 1):
                offsets.append((dy, dx))
        return offsets

    def _cv2_morphology_ex(src: _FakeArray, op: int, kernel: list[tuple[int, int]]) -> _FakeArray:
        assert op == 3  # MORPH_CLOSE: dilate then erode
        h, w = src.shape
        dil = [[0] * w for _ in range(h)]
        for r in range(h):
            row = src.data[r]
            for c in range(w):
                if row[c] > 0:
                    for dy, dx in kernel:
                        nr, nc = r + dy, c + dx
                        if 0 <= nr < h and 0 <= nc < w:
                            dil[nr][nc] = 255
        out = [[0] * w for _ in range(h)]
        for r in range(h):
            drow = dil[r]
            for c in range(w):
                if drow[c] == 0:
                    continue
                ok = True
                for dy, dx in kernel:
                    nr, nc = r + dy, c + dx
                    if 0 <= nr < h and 0 <= nc < w and dil[nr][nc] == 0:
                        ok = False
                        break
                if ok:
                    out[r][c] = 255
        return _FakeArray(out, (h, w))

    def _cv2_find_contours(
        bin_img: _FakeArray, mode: int, _method: int
    ) -> tuple[list[list[tuple[int, int]]], None]:
        assert mode == 0  # RETR_EXTERNAL
        h, w = bin_img.shape
        # 4-connected flood-fill of exterior zero background from all frame borders.
        ext = [[False] * w for _ in range(h)]
        stack: list[tuple[int, int]] = []
        for c in range(w):
            if bin_img.data[0][c] == 0:
                ext[0][c] = True
                stack.append((0, c))
            if bin_img.data[h - 1][c] == 0 and not ext[h - 1][c]:
                ext[h - 1][c] = True
                stack.append((h - 1, c))
        for r in range(h):
            if bin_img.data[r][0] == 0 and not ext[r][0]:
                ext[r][0] = True
                stack.append((r, 0))
            if bin_img.data[r][w - 1] == 0 and not ext[r][w - 1]:
                ext[r][w - 1] = True
                stack.append((r, w - 1))
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and not ext[nr][nc] and bin_img.data[nr][nc] == 0:
                    ext[nr][nc] = True
                    stack.append((nr, nc))
        # Every non-exterior pixel belongs to a hole-filled external contour component (8-connected).
        vis = [[False] * w for _ in range(h)]
        contours: list[list[tuple[int, int]]] = []
        for r in range(h):
            for c in range(w):
                if ext[r][c] or vis[r][c]:
                    continue
                comp: list[tuple[int, int]] = []
                q = [(r, c)]
                vis[r][c] = True
                while q:
                    cr, cc = q.pop()
                    comp.append((cr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and not ext[nr][nc] and not vis[nr][nc]:
                                vis[nr][nc] = True
                                q.append((nr, nc))
                contours.append(comp)
        return contours, None

    def _cv2_contour_area(contour: list[tuple[int, int]]) -> float:
        return float(len(contour))

    def _cv2_draw_contours(
        dst: _FakeArray,
        contours: list[list[tuple[int, int]]],
        idx: int,
        color: int,
        thickness: int = -1,
    ) -> _FakeArray:
        assert thickness == -1
        targets = contours if idx < 0 else [contours[idx]]
        for comp in targets:
            for r, c in comp:
                dst.data[r][c] = int(color)
        return dst

    fake_np = types.ModuleType("numpy")
    fake_np.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_np.mean = _np_mean  # type: ignore[attr-defined]
    fake_np.sum = _np_sum  # type: ignore[attr-defined]
    fake_np.std = _np_std  # type: ignore[attr-defined]
    fake_np.where = _np_where  # type: ignore[attr-defined]
    fake_np.zeros = _np_zeros  # type: ignore[attr-defined]

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.COLOR_BGR2GRAY = 6  # type: ignore[attr-defined]
    fake_cv2.MORPH_RECT = 0  # type: ignore[attr-defined]
    fake_cv2.MORPH_ELLIPSE = 2  # type: ignore[attr-defined]
    fake_cv2.MORPH_CLOSE = 3  # type: ignore[attr-defined]
    fake_cv2.RETR_EXTERNAL = 0  # type: ignore[attr-defined]
    fake_cv2.CHAIN_APPROX_SIMPLE = 2  # type: ignore[attr-defined]
    fake_cv2.FILLED = -1  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda img, _code: _FakeArray(  # type: ignore[attr-defined]
        [[int(px[0]) for px in row] for row in img.data],
        (img.shape[0], img.shape[1]),
    )
    fake_cv2.getStructuringElement = _cv2_get_structuring_element  # type: ignore[attr-defined]
    fake_cv2.morphologyEx = _cv2_morphology_ex  # type: ignore[attr-defined]
    fake_cv2.findContours = _cv2_find_contours  # type: ignore[attr-defined]
    fake_cv2.contourArea = _cv2_contour_area  # type: ignore[attr-defined]
    fake_cv2.drawContours = _cv2_draw_contours  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "tm_cv", tm_cv)

    repo_root = Path(__file__).resolve().parents[2]
    merge_go = (repo_root / "backend/internal/prelabel/merge.go").read_text(encoding="utf-8")

    def _compile_go_script(const_name: str) -> Any:
        m = re.search(rf"{const_name}\s*=\s*`([^`]+)`", merge_go, re.S)
        assert m is not None, f"missing {const_name}"
        ns: dict[str, Any] = {}
        exec(compile(m.group(1), f"<{const_name}>", "exec"), ns)
        return ns["run"]

    run_pre = _compile_go_script("IndustrialPlaneCam8RoiPreprocessPyCode")
    run_filter = _compile_go_script("IndustrialWhiteBgBoxFilterPyCode")
    ctx = tm_cv.Context(image_id=1, width=400, height=240)

    # Case 1: Pure-black trigger failure frame -> intercepted, no intermediate PNG emitted.
    black_img = _make_bgr([[2] * 320 for _ in range(220)])
    out_black = run_pre({"image": black_img}, {}, ctx)
    assert out_black["scalars"]["is_black_frame"] is True
    assert out_black["scalars"]["roi_applied"] is False
    assert "image" not in out_black and "coord_transform" not in out_black

    # Case 2: camera_8 layout (400x240):
    # - top 65% pure white (y=0..155, luma=250), plus a single noisy dust row at y=40 (must be ignored!)
    # - centered workpiece strip at y=160..204, x=110..289 (width=180, luma=90)
    # - full-width dark fixture base at y=205..239, x=0..399 (luma=30, must NOT widen horizontal ROI!)
    cam8_rows = [[250] * 400 for _ in range(240)]
    for x in range(180, 210):
        cam8_rows[40][x] = 60  # 1-row dust speck (< 3 consecutive non-white rows)
    for y in range(160, 205):
        for x in range(110, 290):
            cam8_rows[y][x] = 90
    for y in range(205, 240):
        for x in range(400):
            cam8_rows[y][x] = 30
    cam8_img = _make_bgr(cam8_rows)
    out_cam8 = run_pre({"image": cam8_img}, {}, ctx)
    assert out_cam8["scalars"]["is_black_frame"] is False
    assert out_cam8["scalars"]["roi_applied"] is True
    assert "image" in out_cam8 and "coord_transform" in out_cam8
    tf = out_cam8["coord_transform"]
    assert tf["type"] == "roi" and tf["src_size"] == [400, 240]
    # Tight horizontal crop around [110-24, 290+24] = [86, 314] (width 228 << full width 400)!
    assert out_cam8["scalars"]["roi_w"] == 228
    assert tf["matrix"][0][2] == -86.0
    # Vertical crop starts at 160 - 18 = 142 and ends at min(240, 205 + 28) = 233 (height 91).
    assert out_cam8["scalars"]["roi_h"] == 91
    assert tf["matrix"][1][2] == -142.0

    # Case 2b (Issue A regression): Tilted dark base table higher on right edge than left edge.
    # Magnet bar sits at x=120..280, y=160..195; tilted right-side base touches ONLY right edge
    # on rows y=196..202 (plus a 1px edge transition row at y=195, x=396..399), before spanning
    # full width at y=203..239. Must NOT leak into active_cols or pull x2 to 400!
    tilted_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 203):
        for x in range(120, 280):
            tilted_rows[y][x] = 90
    for x in range(396, 400):
        tilted_rows[195][x] = 40  # 1px residual transition row right above tilted table
    for y in range(196, 203):
        start_x = 390 - (y - 196) * 14
        for x in range(start_x, 400):
            tilted_rows[y][x] = 35
    for y in range(203, 240):
        for x in range(400):
            tilted_rows[y][x] = 30
    out_tilted = run_pre({"image": _make_bgr(tilted_rows)}, {}, ctx)
    assert out_tilted["scalars"]["is_black_frame"] is False
    assert out_tilted["scalars"]["roi_applied"] is True
    # Tight horizontal crop around [120-24, 280+24] = [96, 304] (width 208 << 400)!
    assert out_tilted["scalars"]["roi_w"] == 208
    assert out_tilted["coord_transform"]["matrix"][0][2] == -96.0
    assert out_tilted["coord_transform"]["matrix"][1][2] == -142.0
    assert out_tilted["scalars"]["roi_h"] >= 70

    # Case 2c (Issue A regression): Tall right-edge fixture/corner shadow touching x=399 alongside
    # almost the entire magnet bar height (y=162..204, x=385..399) separated by a white gap from
    # the centered magnet bar (x=120..280, y=160..204). Must neither collapse to full width 400
    # nor clip the magnet bottom!
    shadow_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 205):
        for x in range(120, 280):
            shadow_rows[y][x] = 90
    for y in range(162, 205):
        for x in range(385, 400):
            shadow_rows[y][x] = 180
    for y in range(205, 240):
        for x in range(400):
            shadow_rows[y][x] = 30
    out_shadow = run_pre({"image": _make_bgr(shadow_rows)}, {}, ctx)
    assert out_shadow["scalars"]["roi_applied"] is True
    assert out_shadow["scalars"]["roi_w"] == 208
    assert out_shadow["coord_transform"]["matrix"][0][2] == -96.0
    assert out_shadow["scalars"]["roi_h"] == 91
    assert out_shadow["coord_transform"]["matrix"][1][2] == -142.0

    # Case 2d (Spec 2 + bilateral edge shadows): Wide Spec 2 magnet (~63% of width = 252px on
    # 400px canvas) + bilateral 12px dark edge shadows push row_dark_frac to 0.69 (> old 0.65).
    # Must NOT prematurely trigger full_base and collapse to full width 400!
    bilateral_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 205):
        for x in range(74, 326):  # 252px wide centered magnet
            bilateral_rows[y][x] = 90
        for x in range(12):
            bilateral_rows[y][x] = 150
        for x in range(388, 400):
            bilateral_rows[y][x] = 150
    for y in range(205, 240):
        for x in range(400):
            bilateral_rows[y][x] = 30
    out_bilat = run_pre({"image": _make_bgr(bilateral_rows)}, {}, ctx)
    assert out_bilat["scalars"]["roi_applied"] is True
    assert out_bilat["scalars"]["roi_w"] == 300  # [74-24, 326+24] = [50, 350]
    assert out_bilat["coord_transform"]["matrix"][0][2] == -50.0

    # Case 2e (Gap-merge welding regression): Wide magnet (x=74..326) separated by a clean 9px
    # white gap (x=326..334) from a tall right-edge shadow (x=335..399). Tighter gap_merge must
    # NOT weld the magnet to the border shadow!
    gap_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 205):
        for x in range(74, 326):
            gap_rows[y][x] = 90
        for x in range(335, 400):
            gap_rows[y][x] = 140
    for y in range(205, 240):
        for x in range(400):
            gap_rows[y][x] = 30
    out_gap = run_pre({"image": _make_bgr(gap_rows)}, {}, ctx)
    assert out_gap["scalars"]["roi_applied"] is True
    assert out_gap["scalars"]["roi_w"] == 300
    assert out_gap["coord_transform"]["matrix"][0][2] == -50.0

    # Case 2f (Off-center magnet + tiny interior speck regression): A real off-center magnet
    # touching the left edge (x=0..150) alongside a tiny 10px vertical speck (x=260..270) must
    # NOT discard the 150px magnet in favor of the 10px speck; and a magnet sitting at x=20..200
    # (outside border_margin=20) is treated directly as interior.
    edge_mag_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 205):
        for x in range(150):
            edge_mag_rows[y][x] = 90
        for x in range(260, 270):
            edge_mag_rows[y][x] = 160
    for y in range(205, 240):
        for x in range(400):
            edge_mag_rows[y][x] = 30
    out_edge_mag = run_pre({"image": _make_bgr(edge_mag_rows)}, {}, ctx)
    assert out_edge_mag["scalars"]["roi_applied"] is True
    assert out_edge_mag["coord_transform"]["matrix"][0][2] == 0.0
    assert out_edge_mag["scalars"]["roi_w"] >= 174

    # Case 2g (Residual edge-shadow shoulder just left of edge_w, as in real cam8 id=56218):
    # Clean rows exclude x>=384 (edge_w=16), leaving a shoulder segment at x=374..382 (just 2px
    # left of edge_w). border_margin=edge_w+4=20 still excludes the shoulder!
    shoulder_rows = [[250] * 400 for _ in range(240)]
    for y in range(160, 205):
        for x in range(120, 280):
            shoulder_rows[y][x] = 90
    for y in range(175, 205):
        for x in range(374, 383):
            shoulder_rows[y][x] = 170
    for y in range(195, 205):
        for x in range(384, 400):
            shoulder_rows[y][x] = 170
    for y in range(205, 240):
        for x in range(400):
            shoulder_rows[y][x] = 30
    out_shoulder = run_pre({"image": _make_bgr(shoulder_rows)}, {}, ctx)
    assert out_shoulder["scalars"]["roi_applied"] is True
    assert out_shoulder["scalars"]["roi_w"] == 208
    assert out_shoulder["coord_transform"]["matrix"][0][2] == -96.0

    # Case 3: Bright-field metallic plane (320x220, luma=175) -> zero-overhead passthrough.
    plane_img = _make_bgr([[175] * 320 for _ in range(220)])
    out_plane = run_pre({"image": plane_img}, {}, ctx)
    assert out_plane["scalars"]["is_black_frame"] is False
    assert out_plane["scalars"]["roi_applied"] is False
    assert "image" not in out_plane

    # Case 4: Short camera_9 (260x100 < min_roi_trigger_height=200) -> passthrough even with white top.
    cam9_rows = [[250] * 260 for _ in range(60)] + [[110] * 260 for _ in range(40)]
    out_cam9 = run_pre({"image": _make_bgr(cam9_rows)}, {}, ctx)
    assert out_cam9["scalars"]["roi_applied"] is False and "image" not in out_cam9

    # Case 5: Blank all-white frame -> passthrough (no empty crop crash).
    white_img = _make_bgr([[252] * 320 for _ in range(220)])
    out_white = run_pre({"image": white_img}, {}, ctx)
    assert out_white["scalars"]["is_black_frame"] is False
    assert out_white["scalars"]["roi_applied"] is False
    assert "image" not in out_white

    # Case 5b: Narrow broken chip (~2.7% width = 11px on 400px canvas) on camera_8 silhouette
    # MUST be detected at y=160 (aligned white_row_frac=0.98 <-> part_rows>=0.02), not clipped!
    chip_rows = [[250] * 400 for _ in range(220)]
    for y in range(160, 185):
        for x in range(195, 206):  # 11px / 400px = 2.75% dark (< old 4%, >= new 2%)
            chip_rows[y][x] = 85
    for y in range(185, 220):
        for x in range(400):
            chip_rows[y][x] = 35
    out_chip = run_pre({"image": _make_bgr(chip_rows)}, {}, ctx)
    assert out_chip["scalars"]["roi_applied"] is True
    # Top of ROI must start at or above y=160 - pad_top (142), preserving the narrow chip top!
    chip_ox = -out_chip["coord_transform"]["matrix"][0][2]
    chip_oy = -out_chip["coord_transform"]["matrix"][1][2]
    assert chip_oy <= 145 and chip_ox <= 195

    # Case 5c: Float-string / empty-string params and 2D grayscale image do not crash pre_roi.
    gray_cam8 = _FakeArray(cam8_rows, (240, 400))
    out_pre_robust = run_pre(
        {"image": gray_cam8},
        {"pad_x": "24.0", "edge_dark_frac": "", "white_luma_thresh": "235.0"},
        ctx,
    )
    assert out_pre_robust["scalars"]["roi_applied"] is True
    assert out_pre_robust["scalars"]["roi_w"] == 228

    # Case 6: white_bg_box_filter edge cases on a 100x100 canvas (top half white=250, bottom half metal=110,
    # plus a sharp dark edge chip (20) inside a white-dominant 10x10 patch at x=40..50, y=10..20).
    filt_rows = [[250] * 100 for _ in range(50)] + [[110] * 100 for _ in range(50)]
    # 10 dark pixels (10% of 10x10 = 90% white > 0.88) with luma=20 -> std ~ 69 >> 18 -> MUST KEEP!
    for x in range(40, 50):
        filt_rows[19][x] = 20
    filt_img = _make_bgr(filt_rows)

    out_empty = run_filter({"image": filt_img, "boxes": []}, {}, ctx)
    assert out_empty["boxes"] == [] and out_empty["scalars"] == {
        "kept_count": 0,
        "dropped_white_bg": 0,
    }

    in_boxes = [
        {
            "x1": 5,
            "y1": 5,
            "x2": 25,
            "y2": 25,
            "label": "Other",
            "score": 0.65,
            "source_model": "dinov2",
        },
        {
            "x1": 10,
            "y1": 60,
            "x2": 30,
            "y2": 80,
            "label": "Other",
            "score": 0.72,
            "source_model": "dinov2",
        },
        {
            "x1": 40,
            "y1": 10,
            "x2": 50,
            "y2": 20,
            "label": "Other",
            "score": 0.58,
            "source_model": "dinov2",
        },
        {
            "x1": -10,
            "y1": -5,
            "x2": 10,
            "y2": 10,
            "label": "Other",
            "score": 0.50,
            "source_model": "dinov2",
        },
        {
            # Swapped coords (x1 > x2, y1 > y2) over metal region -> MUST normalize & keep!
            "x1": 35,
            "y1": 85,
            "x2": 15,
            "y2": 65,
            "label": "Other",
            "score": 0.61,
            "source_model": "dinov2",
        },
    ]
    out_filt = run_filter({"image": filt_img, "boxes": in_boxes}, {}, ctx)
    # Boxes 0 & 3 (pure white / clamped) dropped;
    # Box 1 (metal), Box 2 (high-std chip), Box 4 (swapped metal) kept!
    assert out_filt["scalars"] == {"kept_count": 3, "dropped_white_bg": 2}
    assert [b["score"] for b in out_filt["boxes"]] == [0.72, 0.58, 0.61]
    assert out_filt["boxes"][0]["source_model"] == "dinov2"
    assert out_filt["max_score"] == 0.72

    # Case 6b (Issue B regression): Bright overexposed camera_2/camera_3 workpiece interior
    # (gray=252, std=0.0) enclosed by a dark perimeter ring (gray=90, 3px thick) with a 5px bright
    # glare break in the top border (bridged by morphological close), surrounded by an outer pure-white
    # margin (gray=250) with a tiny 2x2 dust speck.
    bright_rows = [[250] * 120 for _ in range(100)]
    # Dark perimeter ring x=20..99, y=15..84 (3px thick) enclosing overexposed interior (gray=252)
    for y in range(15, 85):
        for x in range(20, 100):
            if y < 18 or y >= 82 or x < 23 or x >= 97:
                bright_rows[y][x] = 90
            else:
                bright_rows[y][x] = 252
    # 5px glare break in top dark border (bridged by default close_ksize=9)
    for y in range(15, 18):
        for x in range(58, 63):
            bright_rows[y][x] = 250
    # Tiny 2x2 dust speck in outer white margin at x=106..107, y=4..5 (area 4 < min_area=16)
    for y in range(4, 6):
        for x in range(106, 108):
            bright_rows[y][x] = 150
    bright_img = _make_bgr(bright_rows)

    bright_boxes = [
        # 0: Dead-center overexposed interior (white_frac=1.0, std=0.0) -> MUST KEEP (fg_overlap=1.0)
        {"x1": 45, "y1": 35, "x2": 75, "y2": 65, "label": "Other", "score": 0.81},
        # 1: Upper-left overexposed interior -> MUST KEEP (fg_overlap=1.0)
        {"x1": 28, "y1": 22, "x2": 48, "y2": 42, "label": "Other", "score": 0.77},
        # 2: Outer top-left pure white margin -> MUST DROP (fg_overlap=0.0)
        {"x1": 0, "y1": 0, "x2": 16, "y2": 12, "label": "Other", "score": 0.68},
        # 3: Outer bottom-right pure white margin -> MUST DROP (fg_overlap=0.0)
        {"x1": 104, "y1": 88, "x2": 119, "y2": 99, "label": "Other", "score": 0.64},
        # 4: Outer white margin containing tiny 2x2 dust speck (4/192=2% non-white, std~14<18) -> MUST DROP
        {"x1": 102, "y1": 0, "x2": 118, "y2": 12, "label": "Other", "score": 0.62},
    ]
    out_bright = run_filter({"image": bright_img, "boxes": bright_boxes}, {}, ctx)
    assert out_bright["scalars"] == {"kept_count": 2, "dropped_white_bg": 3}
    assert [b["score"] for b in out_bright["boxes"]] == [0.81, 0.77]

    # Verify disabling morphological close (close_ksize=0) executes cleanly and no longer bridges
    # the 5px glare break (proving morphological closing is genuinely exercised).
    out_noclose = run_filter(
        {"image": bright_img, "boxes": [bright_boxes[0]]},
        {"close_ksize": 0},
        ctx,
    )
    assert out_noclose["scalars"] == {"kept_count": 0, "dropped_white_bg": 1}

    # Case 6c (Issue B regression): Double-strip mirror view (camera_12/13) with two dark-bordered
    # horizontal strips separated by a 30px pure-white gap. Both bright strip interiors MUST be kept
    # while a white box in the empty gap between the strips MUST be dropped!
    strip_rows = [[250] * 120 for _ in range(100)]
    for y0, y1 in ((12, 34), (66, 88)):
        for y in range(y0, y1):
            for x in range(15, 105):
                if y < y0 + 3 or y >= y1 - 3 or x < 18 or x >= 102:
                    strip_rows[y][x] = 85
                else:
                    strip_rows[y][x] = 252
    strip_img = _make_bgr(strip_rows)
    strip_boxes = [
        {"x1": 40, "y1": 17, "x2": 80, "y2": 29, "label": "Other", "score": 0.85},  # upper interior
        {"x1": 40, "y1": 71, "x2": 80, "y2": 83, "label": "Other", "score": 0.82},  # lower interior
        {
            "x1": 40,
            "y1": 42,
            "x2": 80,
            "y2": 58,
            "label": "Other",
            "score": 0.70,
        },  # middle white gap
    ]
    out_strip = run_filter({"image": strip_img, "boxes": strip_boxes}, {}, ctx)
    assert out_strip["scalars"] == {"kept_count": 2, "dropped_white_bg": 1}
    assert [b["score"] for b in out_strip["boxes"]] == [0.85, 0.82]

    # Case 6d: Completely blank pure-white frame (zero contours) -> drops white boxes without crashing.
    blank_img = _make_bgr([[252] * 60 for _ in range(60)])
    out_blank = run_filter(
        {"image": blank_img, "boxes": [{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "score": 0.55}]},
        {},
        ctx,
    )
    assert out_blank["scalars"] == {"kept_count": 0, "dropped_white_bg": 1}
    assert out_blank["boxes"] == [] and out_blank["max_score"] == 0.0

    # Case 6e: Float-string / empty-string params, score=None box, and 2D grayscale input do not crash.
    gray_bright = _FakeArray(bright_rows, (100, 120))
    out_flt_robust = run_filter(
        {
            "image": gray_bright,
            "boxes": [
                {"x1": 45, "y1": 35, "x2": 75, "y2": 65, "label": "Other", "score": None},
                {"x1": 0, "y1": 0, "x2": 16, "y2": 12, "label": "Other", "score": ""},
            ],
        },
        {"close_ksize": "9.0", "max_fg_overlap": "", "fg_luma_thresh": "220.0"},
        ctx,
    )
    assert out_flt_robust["scalars"] == {"kept_count": 1, "dropped_white_bg": 1}
    assert out_flt_robust["max_score"] == 0.0


def test_yolo_end2end_low_conf_dedup_and_imgsz_normalization() -> None:
    """End-to-end YOLO26 at low conf runs class-agnostic NMS + IoA>=0.80 containment suppression."""
    assert worker._should_dedup_end2end(True, 0.05, {}) is True
    assert worker._should_dedup_end2end(True, 0.24, {}) is True
    assert worker._should_dedup_end2end(True, 0.25, {}) is False
    assert worker._should_dedup_end2end(True, 0.25, {"agnostic_nms": True}) is True
    assert worker._should_dedup_end2end(True, 0.05, {"end2end_dedup": False}) is False
    assert worker._should_dedup_end2end(False, 0.05, {}) is False
    assert worker._should_dedup_end2end(False, 0.05, {"end2end_dedup": True}) is True

    boxes = [
        # Highest-score primary defect box
        {"x1": 100.0, "y1": 100.0, "x2": 160.0, "y2": 160.0, "label": "KeShang", "score": 0.21},
        # Overlapping cross-class duplicate at same location (IoU ~ 0.87 >= 0.45)
        {"x1": 102.0, "y1": 101.0, "x2": 158.0, "y2": 159.0, "label": "Zang", "score": 0.16},
        # Tightly nested sub-box inside primary (IoU ~ 0.11 < 0.45, but IoA = 1.0 >= 0.80!)
        {"x1": 120.0, "y1": 120.0, "x2": 140.0, "y2": 140.0, "label": "MaDian", "score": 0.14},
        # Separate distant genuine defect
        {"x1": 300.0, "y1": 200.0, "x2": 340.0, "y2": 240.0, "label": "LieWen", "score": 0.19},
        # Degenerate zero-area box
        {"x1": 50.0, "y1": 50.0, "x2": 50.0, "y2": 60.0, "label": "Other", "score": 0.99},
    ]
    masks = ["m_primary", "m_overlap", "m_nested", "m_distant", "m_zero"]

    kept_boxes, kept_masks = worker._dedup_end2end_boxes(
        boxes, masks, iou_thr=0.45, contain_thr=0.80
    )
    assert [b["label"] for b in kept_boxes] == ["KeShang", "LieWen"]
    assert kept_masks == ["m_primary", "m_distant"]

    # Edge cases: empty / single valid box / single zero-area degenerate box
    assert worker._dedup_end2end_boxes([], []) == ([], [])
    single_b, single_m = worker._dedup_end2end_boxes([boxes[0]], ["m0"])
    assert len(single_b) == 1 and single_m == ["m0"]
    assert worker._dedup_end2end_boxes([boxes[-1]], ["m_zero"]) == ([], [])

    # Rectangular / narrow-strip imgsz normalization
    assert worker._normalize_yolo_imgsz(640) == 640
    assert worker._normalize_yolo_imgsz([640]) == 640
    assert worker._normalize_yolo_imgsz([640, 1280]) == [640, 1280]
    assert worker._normalize_yolo_imgsz("640,1280") == [640, 1280]
    assert worker._normalize_yolo_imgsz("640x1280") == [640, 1280]
    assert worker._normalize_yolo_imgsz([True, 640]) is None
    assert worker._normalize_yolo_imgsz(16) is None
    assert worker._normalize_yolo_imgsz(True) is None
    assert worker._normalize_yolo_imgsz(None) is None


def test_tm_cv_context_receives_rel_path_file_name_and_domain_group(tmp_path: Path) -> None:
    """OpenCVRunner & worker._invoke_runner_infer propagate rel_path, file_name, and domain_group into tm_cv.Context."""
    from trainmaster_trainer.prelabel import tm_cv

    ctx_default = tm_cv.Context(image_id=1, width=100, height=50)
    assert ctx_default.rel_path == ""
    assert ctx_default.file_name == ""
    assert ctx_default.domain_group == ""

    ctx_meta = tm_cv.Context(
        image_id=2,
        width=100,
        height=50,
        rel_path="2026-10-29-11/NG/camera_12_train/Image_01.jpg",
        file_name="Image_01.jpg",
        domain_group="camera_12_train__c0",
    )
    assert ctx_meta.rel_path == "2026-10-29-11/NG/camera_12_train/Image_01.jpg"
    assert ctx_meta.file_name == "Image_01.jpg"
    assert ctx_meta.domain_group == "camera_12_train__c0"

    seen: dict[str, Any] = {}

    class _FakeRunner:
        def infer(
            self,
            img_path: str,
            input_boxes: list[dict[str, Any]] | None = None,
            *,
            params: dict[str, Any] | None = None,
            ok_paths: list[str] | None = None,
            points: list[list[float]] | None = None,
            role: str = "target",
            image_id: Any = None,
            rel_path: str = "",
            file_name: str = "",
            domain_group: str = "",
        ) -> dict[str, Any]:
            seen.update(
                {
                    "img_path": img_path,
                    "role": role,
                    "image_id": image_id,
                    "rel_path": rel_path,
                    "file_name": file_name,
                    "domain_group": domain_group,
                }
            )
            return {"ok": True, "boxes": []}

    out = worker._invoke_runner_infer(
        _FakeRunner(),
        str(tmp_path / "x.jpg"),
        [],
        params=None,
        ok_paths=None,
        points=None,
        role="target",
        image_id=99,
        rel_path="2026-10-29-14/NG/camera_14_train/img.jpg",
        file_name="img.jpg",
        domain_group="camera_14_train__c1",
    )
    assert out["ok"] is True
    assert seen["rel_path"] == "2026-10-29-14/NG/camera_14_train/img.jpg"
    assert seen["file_name"] == "img.jpg"
    assert seen["domain_group"] == "camera_14_train__c1"


def test_blued_plane_uncrop_rectify_and_bg_filter_end_to_end() -> None:
    """Verify folder-aware uncrop, 2D affine rectification, composed inverse mapping, and bimodal bg filter."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import re

    from trainmaster_trainer.prelabel import tm_cv

    repo_root = Path(__file__).resolve().parents[2]
    merge_go = (repo_root / "backend/internal/prelabel/merge.go").read_text(encoding="utf-8")

    def _compile_real(const_name: str):
        m = re.search(rf"{const_name}\s*=\s*`([^`]+)`", merge_go, re.S)
        assert m is not None, f"missing {const_name}"
        ns: dict[str, Any] = {"tm_cv": tm_cv}
        sys.modules["tm_cv"] = tm_cv
        exec(compile(m.group(1), f"<{const_name}>", "exec"), ns)  # noqa: S102
        return ns["run"]

    run_uncrop = _compile_real("IndustrialBluedPlaneUncropPyCode")
    run_rectify = _compile_real("IndustrialBluedPlaneRectifyPyCode")
    run_bg_filter = _compile_real("IndustrialBluedPlaneBgBoxFilterPyCode")

    # 1. Pure black trigger-failure frame -> intercepted with is_black_frame=True
    black = np.full((300, 900, 3), 3, dtype=np.uint8)
    out_blk = run_uncrop(
        {"image": black},
        {},
        tm_cv.Context(rel_path="2026-10-29-11/NG/camera_11_train/blk.jpg"),
    )
    assert out_blk["scalars"]["is_black_frame"] is True
    assert "image" not in out_blk

    # 2. Uncropped camera_12 dark-field image (1600x800) with tilted blue-rimmed magnet + glass scratch + left vignette
    cam12_full = np.full((800, 1600, 3), 24, dtype=np.uint8)
    # Left vertical vignette strip (bright gray, no blue rim)
    cam12_full[:, :120] = (42, 42, 42)
    # Thin bright curved glass scratch across top
    cv2.line(cam12_full, (0, 120), (1599, 105), (180, 180, 180), 2)
    # Tilted (-2.5 deg) magnet bar centered at (920, 560), size 820x250, dark gray body + bright bluish rim
    bar_canvas = np.zeros((800, 1600, 3), dtype=np.uint8)
    cv2.rectangle(bar_canvas, (510, 435), (1330, 685), (44, 42, 41), -1)
    cv2.rectangle(bar_canvas, (510, 435), (1330, 685), (170, 140, 115), 4)
    rot_m = cv2.getRotationMatrix2D((920.0, 560.0), 2.5, 1.0)
    bar_rot = cv2.warpAffine(bar_canvas, rot_m, (1600, 800))
    fg_mask = np.any(bar_rot > 0, axis=2)
    cam12_full[fg_mask] = bar_rot[fg_mask]

    ctx_c12 = tm_cv.Context(rel_path="2026-10-29-11/NG/camera_12_train/full.jpg")
    out_c12_crop = run_uncrop({"image": cam12_full}, {}, ctx_c12)
    assert out_c12_crop["scalars"]["is_black_frame"] is False
    assert out_c12_crop["scalars"]["roi_applied"] is True
    assert out_c12_crop["scalars"]["camera_hint"] == "camera_12"
    cropped_img = out_c12_crop["image"]
    assert cropped_img.shape[0] < 420 and cropped_img.shape[1] < 1050

    out_c12_rect = run_rectify({"image": cropped_img}, {"pad_px": 10}, ctx_c12)
    assert out_c12_rect["scalars"]["rectified"] is True
    assert abs(abs(out_c12_rect["scalars"]["tilt_deg"]) - 2.5) < 0.7
    total_tf = tm_cv.compose_transforms(
        out_c12_crop["coord_transform"], out_c12_rect["coord_transform"]
    )
    # Verify exact inverse mapping of center point from rectified space back to (920, 560) in original 1600x800 frame
    rh, rw = out_c12_rect["image"].shape[:2]
    inv_m = np.linalg.inv(np.asarray(total_tf["matrix"], dtype=np.float64))
    orig_pt = inv_m @ np.array([rw / 2.0, rh / 2.0, 1.0], dtype=np.float64)
    ox, oy = orig_pt[0] / orig_pt[2], orig_pt[1] / orig_pt[2]
    assert abs(ox - 920.0) < 8.0 and abs(oy - 560.0) < 8.0

    # 3. Tilted camera_14 bright-field cropped image (860x310): passthrough in uncrop, straightened in rectify
    cam14 = np.full((310, 860, 3), 255, dtype=np.uint8)
    box_pts = cv2.boxPoints(((430.0, 155.0), (800.0, 230.0), 3.2)).astype(np.int32)
    cv2.fillPoly(cam14, [box_pts], (88, 82, 76))
    ctx_c14 = tm_cv.Context(rel_path="2026-10-29-15/NG/camera_14_train/tilt.jpg")
    out_c14_pre = run_uncrop({"image": cam14}, {}, ctx_c14)
    assert out_c14_pre["scalars"]["roi_applied"] is False
    assert "image" not in out_c14_pre
    out_c14_rect = run_rectify({"image": cam14}, {"pad_px": 10}, ctx_c14)
    assert out_c14_rect["scalars"]["rectified"] is True
    assert abs(out_c14_rect["scalars"]["tilt_deg"] - 3.2) < 0.6

    # 4. Bimodal background box filter: drops empty glass-scratch/white-margin boxes, keeps interior boxes
    out_bg_dark = run_bg_filter(
        {
            "image": cam12_full,
            "boxes": [
                {"x1": 860, "y1": 520, "x2": 940, "y2": 580, "label": "Other", "score": 0.72},
                {"x1": 200, "y1": 90, "x2": 320, "y2": 140, "label": "Other", "score": 0.65},
            ],
        },
        {},
        ctx_c12,
    )
    assert out_bg_dark["scalars"]["kept_count"] == 1
    assert out_bg_dark["scalars"]["dropped_bg"] == 1
    assert out_bg_dark["boxes"][0]["x1"] == 860

    out_bg_bright = run_bg_filter(
        {
            "image": cam14,
            "boxes": [
                {"x1": 380, "y1": 120, "x2": 450, "y2": 180, "label": "Other", "score": 0.81},
                {"x1": 2, "y1": 2, "x2": 22, "y2": 18, "label": "Other", "score": 0.55},
            ],
        },
        {},
        ctx_c14,
    )
    assert out_bg_bright["scalars"]["kept_count"] == 1
    assert out_bg_bright["scalars"]["dropped_bg"] == 1
    assert out_bg_bright["boxes"][0]["x1"] == 380


def test_leaf_folder_key_merges_hourly_camera_folders() -> None:
    """folder_key_mode='leaf' merges hourly parent dirs (2026-10-29-11..17/NG/camera_14_train) by camera."""
    p1 = "2026-10-29-11/NG/camera_14_train/img1.jpg"
    p2 = "2026-10-29-16/NG/camera_14_train/img2.jpg"
    p3 = "2026-10-29-12/NG/camera_13_train/img3.jpg"
    assert worker.extract_folder_key(p1, mode="full") == "2026-10-29-11/NG/camera_14_train"
    assert worker.extract_folder_key(p1, mode="leaf") == "camera_14_train"
    assert worker.extract_folder_key(p2, mode="leaf") == "camera_14_train"
    assert worker.extract_folder_key(p3, mode="leaf") == "camera_13_train"
    assert worker.extract_folder_key("standalone.jpg", mode="leaf") == "root"

    items = [
        {"id": 1, "rel_path": p1, "width": 839, "height": 313, "embedding": [1.0, 0.0]},
        {"id": 2, "rel_path": p2, "width": 837, "height": 307, "embedding": [0.99, 0.01]},
        {"id": 3, "rel_path": p3, "width": 863, "height": 291, "embedding": [0.0, 1.0]},
    ]
    groups = worker.assign_domain_groups(
        items,
        mode="folder_and_visual",
        folder_key_mode="leaf",
        clusters_per_folder=2,
        max_clusters=16,
        min_cluster_size=25,
    )
    assert groups[1] == "camera_14_train"
    assert groups[2] == "camera_14_train"
    assert groups[3] == "camera_13_train"


def test_dinov2_memory_bank_token_level_loo_masks_self_tokens() -> None:
    """When a bootstrapped image is scored against memory_bank, exclude_orig_idx masks its own tokens."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "tensor"):
        pytest.skip("real PyTorch not installed")
    dino = object.__new__(worker.DINOv2Runner)
    dino.device = "cpu"
    dino.params = {"method": "memory_bank"}

    # 2 OK images in bank, 4 patches each (grid=2x2), dim=3.
    # Image 0 has a unique defect patch [0, 0, 1] at position 3; Image 1 has only normal patches [1, 0, 0].
    img0 = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    img1 = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    bank = torch.cat([img0, img1], dim=0)
    tok_orig = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

    # Without exclusion: img0 matches its own defect patch -> distance ~ 0!
    dist_leaky = dino._score_from_patches(
        img0,
        2,
        {"method": "memory_bank"},
        bank,
        None,
        bank_token_orig_indices=tok_orig,
        exclude_orig_idx=None,
    )
    assert float(dist_leaky.max()) < 1e-5

    # With token-level LOO (exclude_orig_idx=0): defect patch only compares against img1 -> distance == 1.0!
    dist_loo = dino._score_from_patches(
        img0,
        2,
        {"method": "memory_bank"},
        bank,
        None,
        bank_token_orig_indices=tok_orig,
        exclude_orig_idx=0,
    )
    assert float(dist_loo[1, 1]) == pytest.approx(1.0, abs=1e-5)
    assert float(dist_loo[0, 0]) == pytest.approx(0.0, abs=1e-5)


def test_musc_patch_threshold_mode_survives_all_ng_small_batch_and_singleton() -> None:
    """Patch-level MuSc threshold stays robust when >50% of images in a small Bucket-C batch are defective."""
    np = pytest.importorskip("numpy")
    # 5 images on realistic 37x37 DINOv2-S/14 grids (2 clean peaks 0.095-0.102, 3 defective peaks 0.165-0.178).
    clean1 = np.full((37, 37), 0.03, dtype=np.float32)
    clean1[0, 0] = 0.095
    clean2 = np.full((37, 37), 0.03, dtype=np.float32)
    clean2[0, 0] = 0.102
    ng1 = np.full((37, 37), 0.03, dtype=np.float32)
    ng1[2:4, 2:4] = 0.165
    ng2 = np.full((37, 37), 0.03, dtype=np.float32)
    ng2[5:7, 5:7] = 0.171
    ng3 = np.full((37, 37), 0.03, dtype=np.float32)
    ng3[1:3, 1:3] = 0.178
    maps = [clean1, clean2, ng1, ng2, ng3]
    peaks = [float(m.max()) for m in maps]

    # Legacy peak mode shoots above max peak (p50=0.165 -> 0.165*1.25=0.206 > 0.178 -> 0% recall!).
    thr_peak = worker._compute_musc_fallback_threshold(peaks, {"musc_threshold_mode": "peak"})
    assert thr_peak > max(peaks)

    # Patch mode cleanly separates the 3 NG defects (0.165-0.178) from the 2 clean images (0.095-0.102)!
    thr_patch = worker._compute_musc_fallback_threshold(
        peaks,
        {"musc_threshold_mode": "patch", "musc_patch_percentile": 99.5, "musc_min_threshold": 0.12},
        score_maps=maps,
    )
    assert 0.102 < thr_patch < 0.165

    # All-clean batch stays protected by min_threshold=0.12 -> 0 FP!
    thr_clean = worker._compute_musc_fallback_threshold(
        [0.095, 0.102],
        {"musc_threshold_mode": "patch", "musc_min_threshold": 0.12},
        score_maps=[clean1, clean2],
    )
    assert thr_clean == pytest.approx(0.12, abs=1e-6)
    assert max(0.095, 0.102) < thr_clean

    # Singleton intra-image map also uses patch distribution instead of hardcoded 0.45!
    thr_single = worker._compute_musc_fallback_threshold(
        [float(ng1.max())],
        {"musc_threshold_mode": "patch", "musc_min_threshold": 0.12, "score_threshold": 0.45},
        score_maps=[ng1],
    )
    assert thr_single < 0.165


def test_musc_patch_threshold_mode_pure_python_fallback() -> None:
    """Patch-level MuSc threshold works even with plain Python 2D lists (no numpy required)."""
    # 2 clean maps (peak ~0.10) + 3 defective maps (peaks 0.165-0.178 on 2/100 patches each).
    clean = [[0.03] * 10 for _ in range(10)]
    clean[0][0] = 0.098
    ng = [[0.03] * 10 for _ in range(10)]
    ng[0][0] = 0.172
    ng[0][1] = 0.168
    maps = [clean, clean, ng, ng, ng]
    peaks = [0.098, 0.098, 0.172, 0.172, 0.172]
    thr = worker._compute_musc_fallback_threshold(
        peaks,
        {"musc_threshold_mode": "patch", "musc_patch_percentile": 99.0, "musc_min_threshold": 0.12},
        score_maps=maps,
    )
    assert 0.098 < thr <= 0.172


def test_p95_calibration_mode_supported() -> None:
    """industrial_ops.calibrate_ok_threshold & _resolve_calibration_mode support mode='p95'."""
    from trainmaster_trainer.prelabel import industrial_ops

    assert worker._resolve_calibration_mode({"calibration_mode": "p95"}) == "p95"
    pytest.importorskip("numpy")
    peaks = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.45]
    cal_p95 = industrial_ops.calibrate_ok_threshold(peaks, mode="p95", multiplier=0.72)
    cal_p99 = industrial_ops.calibrate_ok_threshold(peaks, mode="p99", multiplier=0.72)
    assert cal_p95["method"] == "p95"
    assert cal_p95["threshold"] == pytest.approx(cal_p95["ok_peak_p95"], abs=1e-6)
    assert cal_p95["effective_threshold"] < cal_p99["effective_threshold"]
