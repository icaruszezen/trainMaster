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
