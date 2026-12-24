"""OpenCV 自定义 Python 节点执行器（运行于 Trainer 独立子进程，内网信任模式）。

生命周期：
1. 启动期：编译用户脚本（语法错误立即失败），注册 `tm_cv`，若脚本定义 `setup(params, ctx)` 则执行一次。
2. 推理期：按标准契约组装 `inputs`（image / ok_reference / ok_samples / boxes / masks / heatmap / points / prompt），
   重定向捕获 `print()` 日志，调用 `run(inputs, params, ctx)` 并经 `tm_cv.normalize_opencv_output` 归一化与校验。
"""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import sys
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import industrial_ops, tm_cv

_RESERVED_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "code",
        "template_key",
        "user_params",
        "timeout_seconds",
        "default_label",
        "prompt",
        "apply_to_ok_samples",
        "emit_output_image",
        "skip_if_no_boxes",
        "_calibration",
    }
)

_MAX_LOG_CHARS = 16384


def _extract_user_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not params:
        return out
    raw_up = params.get("user_params")
    if isinstance(raw_up, Mapping):
        for k, v in raw_up.items():
            out[str(k)] = copy.deepcopy(v)
    for k, v in params.items():
        ks = str(k)
        if ks in _RESERVED_PARAM_KEYS:
            continue
        if ks not in out:
            out[ks] = copy.deepcopy(v)
    return out


def _truncate_logs(text: str) -> str:
    if len(text) <= _MAX_LOG_CHARS:
        return text
    return text[:_MAX_LOG_CHARS] + "\n... [日志已截断]"


def _as_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("0", "false", "no", "off", ""):
        return False
    if s in ("1", "true", "yes", "on"):
        return True
    return default


def _build_forward_warp_matrix(
    coord_transform: Mapping[str, Any] | None,
    src_arr_w: int,
    src_arr_h: int,
    target_w: int,
    target_h: int,
) -> Any | None:
    """Construct a 3x3 forward matrix mapping a (src_arr_w x src_arr_h) array in original image space
    into the current (target_w x target_h) transformed image space, or None if identity/unavailable."""
    import numpy as np

    if not isinstance(coord_transform, Mapping):
        return None
    raw_mat = coord_transform.get("matrix")
    if raw_mat is None:
        return None
    mat = np.asarray(raw_mat, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        return None
    if abs(float(mat[2, 2])) > 1e-12:
        mat = mat / float(mat[2, 2])
    src_size = coord_transform.get("src_size")
    dst_size = coord_transform.get("dst_size")
    src_w = (
        int(src_size[0])
        if isinstance(src_size, Sequence) and len(src_size) == 2 and int(src_size[0]) > 0
        else src_arr_w
    )
    src_h = (
        int(src_size[1])
        if isinstance(src_size, Sequence) and len(src_size) == 2 and int(src_size[1]) > 0
        else src_arr_h
    )
    dst_w = (
        int(dst_size[0])
        if isinstance(dst_size, Sequence) and len(dst_size) == 2 and int(dst_size[0]) > 0
        else target_w
    )
    dst_h = (
        int(dst_size[1])
        if isinstance(dst_size, Sequence) and len(dst_size) == 2 and int(dst_size[1]) > 0
        else target_h
    )
    if src_arr_w <= 0 or src_arr_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    if (
        np.allclose(mat, np.eye(3, dtype=np.float64), atol=1e-9)
        and src_w == dst_w
        and src_h == dst_h
    ):
        return None
    scale_in = np.diag([float(src_w) / float(src_arr_w), float(src_h) / float(src_arr_h), 1.0])
    scale_out = np.diag([float(target_w) / float(dst_w), float(target_h) / float(dst_h), 1.0])
    return scale_out @ mat @ scale_in


def _decode_raw_heatmap_file(
    path: str,
    *,
    width: int,
    height: int,
    input_coord_transform: Mapping[str, Any] | None = None,
) -> Any:
    import cv2

    raw = Path(path).read_bytes()
    if not raw:
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    hm = industrial_ops.decode_raw_heatmap_b64(b64)
    if hm is not None and input_coord_transform is not None:
        m = _build_forward_warp_matrix(
            input_coord_transform, int(hm.shape[1]), int(hm.shape[0]), width, height
        )
        if m is not None:
            hm = cv2.warpPerspective(
                hm,
                m,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
    return hm


def _align_loaded_mask(
    arr: Any,
    width: int,
    height: int,
    input_coord_transform: Mapping[str, Any] | None,
) -> Any:
    import cv2
    import numpy as np

    bin_u8 = ((arr > 0).astype(np.uint8)) * 255
    if input_coord_transform is not None:
        m = _build_forward_warp_matrix(
            input_coord_transform, int(bin_u8.shape[1]), int(bin_u8.shape[0]), width, height
        )
        if m is not None:
            warped = cv2.warpPerspective(
                bin_u8,
                m,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            return ((warped > 0).astype(np.uint8)) * 255
    if bin_u8.shape != (height, width):
        bin_u8 = cv2.resize(bin_u8, (width, height), interpolation=cv2.INTER_NEAREST)
    return ((bin_u8 > 0).astype(np.uint8)) * 255


def _load_input_masks(
    input_boxes: Sequence[Mapping[str, Any]],
    mask_paths: Sequence[str] | None,
    width: int,
    height: int,
    *,
    input_coord_transform: Mapping[str, Any] | None = None,
) -> list[Any]:
    import cv2
    import numpy as np

    masks: list[Any] = []
    if mask_paths:
        for p in mask_paths:
            if not p:
                masks.append(None)
                continue
            try:
                raw = Path(p).read_bytes()
            except OSError:
                masks.append(None)
                continue
            arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                masks.append(None)
            else:
                masks.append(_align_loaded_mask(arr, width, height, input_coord_transform))
        return masks

    # Fallback: decode mask_rle embedded inside input boxes when mask files were not separately downloaded.
    has_rle = any(isinstance(b.get("mask_rle"), Mapping) for b in input_boxes)
    if not has_rle:
        return []
    for b in input_boxes:
        rle = b.get("mask_rle")
        if isinstance(rle, Mapping):
            try:
                m = tm_cv.decode_mask_rle(rle)
                masks.append(_align_loaded_mask(m, width, height, input_coord_transform))
                continue
            except Exception:
                pass
        masks.append(None)
    return masks


class OpenCVRunner:
    """运行用户编写的 Python + OpenCV 标准化节点脚本。"""

    def __init__(
        self,
        params: Mapping[str, Any],
        ok_paths: Sequence[str] | None = None,
        *,
        ok_reference_path: str | None = None,
        device: str | None = None,
    ) -> None:
        self.device = "cpu"
        self.base_params = dict(params or {})
        self.ok_paths = [str(p) for p in (ok_paths or []) if str(p).strip()]
        self.ok_reference_path = (
            str(ok_reference_path).strip()
            if ok_reference_path
            else (self.ok_paths[0] if self.ok_paths else None)
        )
        self.ok_sample_count = len(self.ok_paths)
        self.default_label = (
            str(self.base_params.get("default_label") or "defect").strip() or "defect"
        )
        self.state: dict[str, Any] = {}
        raw_cal = self.base_params.get("_calibration")
        self.calibration: dict[str, Any] | None = (
            copy.deepcopy(dict(raw_cal)) if isinstance(raw_cal, Mapping) else None
        )
        self.setup_logs = ""
        self._setup_logs_emitted = False

        code = str(self.base_params.get("code") or "")
        if not code.strip():
            raise ValueError("OpenCV 节点缺少 Python 代码（params.code 不能为空）")

        # Register tm_cv globally so user code can write `import tm_cv` seamlessly.
        sys.modules["tm_cv"] = tm_cv

        # Compile upfront so syntax errors fail fast before processing images.
        try:
            compiled = compile(code, "<opencv_node>", "exec")
        except SyntaxError as exc:
            raise ValueError(
                f"OpenCV 脚本存在语法错误（第 {exc.lineno or '?'} 行）：{exc.msg}"
            ) from exc

        self.namespace: dict[str, Any] = {
            "__name__": "opencv_node",
            "__file__": "<opencv_node>",
            "tm_cv": tm_cv,
        }

        setup_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(setup_buf), contextlib.redirect_stderr(setup_buf):
                exec(compiled, self.namespace)  # noqa: S102 - trusted intranet OpenCV runner
        except Exception as exc:
            captured = _truncate_logs(setup_buf.getvalue().strip())
            log_note = f"\n--- setup stdout/stderr ---\n{captured}" if captured else ""
            raise RuntimeError(
                f"OpenCV 脚本顶层加载异常（{type(exc).__name__}）：{exc}{log_note}"
            ) from exc

        run_fn = self.namespace.get("run")
        if not callable(run_fn):
            raise ValueError(
                "OpenCV 脚本必须定义标准入口函数 `def run(inputs, params, ctx) -> dict:`"
            )
        self._run_fn = run_fn

        setup_fn = self.namespace.get("setup")
        if callable(setup_fn):
            user_params = _extract_user_params(self.base_params)
            setup_ctx = tm_cv.Context(
                image_id=None,
                width=0,
                height=0,
                role="setup",
                ok_paths=list(self.ok_paths),
                ok_reference_path=self.ok_reference_path,
                state=self.state,
                calibration=copy.deepcopy(self.calibration) if self.calibration else None,
            )
            try:
                with contextlib.redirect_stdout(setup_buf), contextlib.redirect_stderr(setup_buf):
                    setup_fn(user_params, setup_ctx)
            except Exception as exc:
                captured = _truncate_logs(setup_buf.getvalue().strip())
                log_note = f"\n--- setup stdout/stderr ---\n{captured}" if captured else ""
                raise RuntimeError(
                    f"OpenCV 脚本 setup() 执行异常（{type(exc).__name__}）：{exc}{log_note}"
                ) from exc
        self.setup_logs = _truncate_logs(setup_buf.getvalue().strip())

    def infer(
        self,
        img_path: str,
        input_boxes: list[dict[str, Any]] | None = None,
        *,
        params: dict[str, Any] | None = None,
        ok_paths: list[str] | None = None,
        points: list[list[float]] | None = None,
        ok_reference_path: str | None = None,
        mask_paths: list[str] | None = None,
        heatmap_path: str | None = None,
        input_coord_transform: Mapping[str, Any] | None = None,
        role: str = "target",
        image_id: Any = None,
        rel_path: str = "",
        file_name: str = "",
        domain_group: str = "",
    ) -> dict[str, Any]:
        merged = dict(self.base_params)
        if params:
            merged.update(params)
        user_params = _extract_user_params(merged)
        default_label = (
            str(merged.get("default_label") or self.default_label or "defect").strip() or "defect"
        )
        prompt = str(merged.get("prompt") or "")

        orig_bgr = tm_cv.read_image(img_path)
        h, w = int(orig_bgr.shape[0]), int(orig_bgr.shape[1])

        if ok_paths is not None:
            eff_ok_paths = list(ok_paths)
            ref_path = ok_reference_path or (eff_ok_paths[0] if eff_ok_paths else None)
        else:
            eff_ok_paths = list(self.ok_paths)
            ref_path = (
                ok_reference_path
                or self.ok_reference_path
                or (eff_ok_paths[0] if eff_ok_paths else None)
            )
        ok_ref_bgr = None
        if ref_path and Path(ref_path).is_file():
            try:
                ok_ref_bgr = tm_cv.read_image(ref_path)
            except Exception:
                ok_ref_bgr = None

        boxes_copy = [dict(b) for b in (input_boxes or [])]
        input_masks = _load_input_masks(
            boxes_copy,
            mask_paths,
            w,
            h,
            input_coord_transform=input_coord_transform,
        )

        input_heatmap = None
        if heatmap_path and Path(heatmap_path).is_file():
            try:
                input_heatmap = _decode_raw_heatmap_file(
                    heatmap_path,
                    width=w,
                    height=h,
                    input_coord_transform=input_coord_transform,
                )
            except Exception:
                input_heatmap = None

        input_points = [
            [float(pt[0]), float(pt[1])]
            for pt in (points or [])
            if isinstance(pt, Sequence) and len(pt) >= 2
        ]

        inputs: dict[str, Any] = {
            "image": orig_bgr.copy(),
            "ok_reference": ok_ref_bgr,
            "ok_samples": list(eff_ok_paths),
            "boxes": boxes_copy,
            "masks": input_masks,
            "heatmap": input_heatmap,
            "points": input_points,
            "prompt": prompt,
        }

        cal_payload = merged.get("_calibration")
        eff_cal = (
            copy.deepcopy(dict(cal_payload))
            if isinstance(cal_payload, Mapping)
            else (copy.deepcopy(self.calibration) if self.calibration else None)
        )

        ctx = tm_cv.Context(
            image_id=image_id,
            width=w,
            height=h,
            role=str(role or "target"),
            ok_paths=eff_ok_paths,
            ok_reference_path=ref_path,
            state=self.state,
            calibration=eff_cal,
            rel_path=str(rel_path or ""),
            file_name=str(file_name or ""),
            domain_group=str(domain_group or ""),
        )

        log_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(log_buf), contextlib.redirect_stderr(log_buf):
                raw_out = self._run_fn(inputs, user_params, ctx)
        except Exception as exc:
            captured = _truncate_logs(log_buf.getvalue().strip())
            tb = traceback.format_exc()[-4000:]
            err_msg = f"OpenCV 脚本执行异常（{type(exc).__name__}）：{exc}"
            return {
                "ok": False,
                "error": err_msg,
                "detail": tb,
                "logs": captured,
            }

        captured = _truncate_logs(log_buf.getvalue().strip())
        if self.setup_logs and role != "ok_sample" and not self._setup_logs_emitted:
            # Emit one-time setup logs only on the first target image (or single invoke) to avoid batch duplication.
            self._setup_logs_emitted = True
            combined_logs = (
                f"[setup]\n{self.setup_logs}\n[run]\n{captured}"
                if captured
                else f"[setup]\n{self.setup_logs}"
            )
        else:
            combined_logs = captured

        include_out_img = (
            True if role == "ok_sample" else _as_bool(merged.get("emit_output_image"), True)
        )

        try:
            res = tm_cv.normalize_opencv_output(
                raw_out,
                orig_bgr=orig_bgr,
                input_boxes=boxes_copy,
                default_label=default_label,
                include_output_image=include_out_img,
            )
        except Exception as exc:
            return {
                "ok": False,
                "error": f"OpenCV 输出契约校验失败：{exc}",
                "detail": traceback.format_exc()[-4000:],
                "logs": combined_logs,
            }

        if combined_logs:
            res["logs"] = combined_logs
        return res
