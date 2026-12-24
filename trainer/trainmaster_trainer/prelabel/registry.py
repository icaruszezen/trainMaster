"""预标注模型注册表、隔离虚拟环境定位与能力探测（常驻进程不导入 torch）。"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..client import ApiError, Client, TransportError

log = logging.getLogger(__name__)

CAPABILITIES_PATH = "/api/v1/compute/agent/prelabel/capabilities"
DEFAULT_VENVS_DIR = Path("/opt/trainmaster-trainer/venvs")


@dataclass(frozen=True)
class WeightRequirement:
    path: str
    is_dir: bool = False
    optional: bool = False
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalModelSpec:
    key: str
    venv: str
    required_modules: tuple[str, ...]
    weight_paths: tuple[WeightRequirement, ...]
    fallback_venvs: tuple[str, ...] = ()


MODEL_SPECS: dict[str, LocalModelSpec] = {
    "dinov2": LocalModelSpec(
        key="dinov2",
        venv="prelabel-core",
        required_modules=("torch", "timm", "cv2", "numpy"),
        weight_paths=(WeightRequirement("dinov2_vits14_pretrain.pth"),),
    ),
    "dinov3": LocalModelSpec(
        key="dinov3",
        venv="prelabel-core",
        required_modules=("torch", "timm", "safetensors", "cv2", "numpy"),
        weight_paths=(
            WeightRequirement(
                "dinov3-vits16/model.safetensors",
                alternatives=(
                    "dinov3_vits16_timm/model.safetensors",
                    "dinov3-vits16/pytorch_model.bin",
                    "dinov3_vits16_pretrain.pth",
                ),
            ),
            WeightRequirement(
                "dinov3-vitb16/model.safetensors",
                alternatives=(
                    "dinov3_vitb16_timm/model.safetensors",
                    "dinov3-vitb16/pytorch_model.bin",
                    "dinov3_vitb16_pretrain.pth",
                ),
                optional=True,
            ),
        ),
    ),
    "anomalib": LocalModelSpec(
        key="anomalib",
        venv="prelabel-anomalib",
        required_modules=("torch", "anomalib", "timm", "cv2", "numpy"),
        weight_paths=(WeightRequirement("dinov2_vitb14_timm", is_dir=True),),
    ),
    "musc": LocalModelSpec(
        key="musc",
        venv="prelabel-core",
        required_modules=("torch", "timm", "cv2", "numpy"),
        weight_paths=(WeightRequirement("dinov2_vitb14_timm", is_dir=True),),
    ),
    "llmdet": LocalModelSpec(
        key="llmdet",
        venv="prelabel-core",
        required_modules=("torch", "transformers", "PIL", "numpy"),
        weight_paths=(WeightRequirement("llmdet", is_dir=True),),
    ),
    "groundingdino": LocalModelSpec(
        key="groundingdino",
        venv="prelabel-core",
        required_modules=("torch", "transformers", "cv2", "numpy"),
        weight_paths=(
            WeightRequirement("groundingdino_swint_ogc.pth"),
            WeightRequirement("bert-base-uncased", is_dir=True),
        ),
    ),
    "yoloe26": LocalModelSpec(
        key="yoloe26",
        venv="prelabel-core",
        required_modules=("torch", "ultralytics", "cv2", "numpy"),
        weight_paths=(
            WeightRequirement("yoloe26/yoloe-26s-seg.pt"),
            WeightRequirement("yoloe26/mobileclip2_b.ts", optional=True),
            WeightRequirement("yoloe26/yoloe-26s-seg-pf.pt", optional=True),
        ),
    ),
    "wevisone": LocalModelSpec(
        key="wevisone",
        venv="prelabel-vlm",
        fallback_venvs=("prelabel-core",),
        required_modules=("torch", "transformers", "PIL", "numpy"),
        weight_paths=(WeightRequirement("wevisone", is_dir=True),),
    ),
    "locateanything": LocalModelSpec(
        key="locateanything",
        venv="prelabel-locate",
        required_modules=("torch", "transformers", "PIL", "numpy"),
        weight_paths=(WeightRequirement("locateanything", is_dir=True),),
    ),
    "sam2": LocalModelSpec(
        key="sam2",
        venv="prelabel-core",
        required_modules=("torch", "transformers", "cv2", "numpy"),
        weight_paths=(WeightRequirement("sam2", is_dir=True),),
    ),
    "sam3": LocalModelSpec(
        key="sam3",
        venv="prelabel-core",
        required_modules=("torch", "cv2", "numpy"),
        weight_paths=(
            WeightRequirement(
                "sam3/sam3.pt",
                alternatives=("sam3/sam3.1_multiplex.pt",),
            ),
        ),
    ),
    "opencv": LocalModelSpec(
        key="opencv",
        venv="prelabel-core",
        required_modules=("cv2", "numpy"),
        weight_paths=(),
    ),
    "yolo": LocalModelSpec(
        key="yolo",
        venv="prelabel-core",
        required_modules=("torch", "ultralytics", "cv2", "numpy"),
        weight_paths=(),
    ),
    "domain_group": LocalModelSpec(
        key="domain_group",
        venv="prelabel-core",
        required_modules=("torch", "timm", "cv2", "numpy"),
        weight_paths=(WeightRequirement("dinov2_vits14_pretrain.pth", optional=True),),
    ),
}

LOCAL_MODELS = tuple(MODEL_SPECS.keys())


def resolve_models_dir(
    data_dir: Path | None,
    state_dir: Path,
    env: Mapping[str, str] | None = None,
) -> Path:
    """按优先级解析预标注权重目录：
    TM_PRELABEL_MODELS_DIR → <data_dir>/prelabel/models → <state_dir>/prelabel-models。
    """
    source = os.environ if env is None else env
    raw = source.get("TM_PRELABEL_MODELS_DIR", "").strip()
    if raw:
        return Path(raw)
    if data_dir is not None and data_dir.is_dir():
        return data_dir / "prelabel" / "models"
    return state_dir / "prelabel-models"


def resolve_venvs_dir(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    raw = source.get("TM_PRELABEL_VENVS_DIR", "").strip()
    if raw:
        return Path(raw)
    return DEFAULT_VENVS_DIR


def resolve_python_for_model(
    model_key: str,
    *,
    venvs_dir: Path | None = None,
    fallback: str | None = None,
    module_probe: Any = None,
) -> str:
    """定位执行该模型子进程的 Python 解释器（优先选择具备依赖的隔离 venv，否则依次回退）。"""
    spec = MODEL_SPECS.get(model_key)
    if spec is None:
        return fallback or sys.executable
    candidates = _iter_candidate_pythons(spec, venvs_dir=venvs_dir, fallback=fallback)
    if len(candidates) <= 1:
        return candidates[0]
    probe_fn = module_probe or _probe_modules_in_python
    for cand in candidates:
        if not probe_fn(cand, spec.required_modules):
            return cand
    return candidates[0]


def _probe_modules_in_python(python_exe: str, modules: tuple[str, ...]) -> list[str]:
    """在目标 Python 解释器中用 importlib.util.find_spec 检查模块是否存在（不导入 torch）。"""
    if python_exe == sys.executable:
        import importlib.util

        importlib.invalidate_caches()
        missing: list[str] = []
        for mod in modules:
            try:
                found = importlib.util.find_spec(mod) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                missing.append(mod)
        return missing
    code = (
        "import importlib.util, json, sys; "
        "mods = sys.argv[1:]; "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(json.dumps(missing))"
    )
    try:
        proc = subprocess.run(
            [python_exe, "-c", code, *modules],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except Exception:
        return list(modules)
    if proc.returncode != 0:
        return list(modules)
    try:
        import json

        data = json.loads(proc.stdout.strip() or "[]")
        if isinstance(data, list):
            return [str(x) for x in data]
    except Exception:
        pass
    return list(modules)


def _path_ready(target: Path, is_dir: bool) -> bool:
    if is_dir:
        return target.is_dir() and any(
            p.is_file() and p.stat().st_size > 0 for p in target.rglob("*")
        )
    return target.is_file() and target.stat().st_size > 0


def check_weights_present(models_dir: Path, spec: LocalModelSpec) -> tuple[bool, list[str]]:
    """检查模型所需权重是否就绪（支持可选权重与替代权重路径）。"""
    # GroundingDINO supports HuggingFace format directory (groundingdino-hf/) as a
    # self-contained alternative to classic .pth + bert-base-uncased weights.
    if spec.key == "groundingdino" and _path_ready(models_dir / "groundingdino-hf", True):
        return True, []
    missing: list[str] = []
    for req in spec.weight_paths:
        if req.optional:
            continue
        candidates = (req.path, *req.alternatives)
        if not any(_path_ready(models_dir / rel, req.is_dir) for rel in candidates):
            missing.append(req.path)
    return len(missing) == 0, missing


# Backward-compatible alias for internal callers/tests.
_check_weights_present = check_weights_present


def _iter_candidate_pythons(
    spec: LocalModelSpec,
    *,
    venvs_dir: Path | None = None,
    fallback: str | None = None,
) -> list[str]:
    base = venvs_dir or resolve_venvs_dir()
    found: list[str] = []
    for venv_name in (spec.venv, *spec.fallback_venvs):
        for cand in (
            base / venv_name / "bin" / "python",
            base / venv_name / "Scripts" / "python.exe",
        ):
            if cand.is_file():
                s = str(cand)
                if s not in found:
                    found.append(s)
    fb = fallback or sys.executable
    if fb not in found:
        found.append(fb)
    return found


def probe_capabilities(
    models_dir: Path,
    *,
    venvs_dir: Path | None = None,
    module_probe: Any = None,
) -> dict[str, dict[str, Any]]:
    """探测本机所有本地预标注模型的运行环境与本地权重就绪状态。"""
    probe_fn = module_probe or _probe_modules_in_python
    result: dict[str, dict[str, Any]] = {}
    for key, spec in MODEL_SPECS.items():
        candidates = _iter_candidate_pythons(spec, venvs_dir=venvs_dir)
        py_exe = candidates[0]
        required_mods = spec.required_modules
        gdino_needs_classic_pkg = key == "groundingdino" and not _path_ready(
            models_dir / "groundingdino-hf", True
        )
        if gdino_needs_classic_pkg and "groundingdino" not in required_mods:
            required_mods = (*required_mods, "groundingdino")
        missing_mods = probe_fn(py_exe, required_mods)
        if missing_mods and len(candidates) > 1:
            for alt_py in candidates[1:]:
                alt_missing = probe_fn(alt_py, required_mods)
                if not alt_missing:
                    py_exe = alt_py
                    missing_mods = []
                    break
        weights_ok, missing_weights = check_weights_present(models_dir, spec)
        runtime_ok = len(missing_mods) == 0
        reason = ""
        if not runtime_ok:
            reason = f"缺少 Python 依赖：{', '.join(missing_mods)}"
            if gdino_needs_classic_pkg and "groundingdino" in missing_mods:
                reason += "（可安装 groundingdino 包或放置 HuggingFace 目录 groundingdino-hf/）"
        elif not weights_ok:
            reason = f"本地缺少权重：{', '.join(missing_weights)}（执行时若平台已存放将自动拉取）"
        result[key] = {
            "runtime_ready": runtime_ok,
            "weights_ready": weights_ok,
            "venv_path": py_exe,
            "missing": missing_mods + missing_weights,
            "reason": reason,
        }
    return result


def report_capabilities(
    client: Client,
    node_key: str,
    models_dir: Path,
    capabilities: dict[str, dict[str, Any]],
    *,
    serve_host: str | None = None,
    serve_port_min: int | None = None,
    serve_port_max: int | None = None,
) -> bool:
    """将预标注能力上报给平台。旧平台返回 404/405 时静默忽略。"""
    payload: dict[str, Any] = {"models_dir": str(models_dir), "capabilities": capabilities}
    if serve_host:
        payload["serve_host"] = serve_host
    if serve_port_min is not None and serve_port_max is not None:
        payload["serve_port_min"] = serve_port_min
        payload["serve_port_max"] = serve_port_max
    try:
        client.post(
            CAPABILITIES_PATH,
            payload,
            headers={"X-Node-Key": node_key},
            timeout=15.0,
        )
        return True
    except ApiError as exc:
        if exc.status in (404, 405, 501):
            log.debug("platform does not support prelabel capabilities endpoint yet")
            return False
        log.warning("report prelabel capabilities failed: HTTP %s %s", exc.status, exc.message)
        return False
    except TransportError as exc:
        log.debug("report prelabel capabilities transport error: %s", exc)
        return False
