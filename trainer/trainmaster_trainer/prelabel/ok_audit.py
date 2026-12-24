"""OK 样本库净化体检执行器（近重复折叠 + 域内 DINO LOO 离群排序 + Top-K 高危热力图）。

包含两部分：
1. 纯计算与隔离 venv 子进程入口（`python -m trainmaster_trainer.prelabel.ok_audit`）：
   - 按 domain_key 独立处理每路相机/光学域，避免明暗场相互干扰。
   - 先基于全局余弦相似度（默认 >= 0.992）折叠近重复帧，避免连续相同帧稀释 LOO 评分。
   - 再对域内保留图执行 patch 级 Leave-One-Out (LOO) 异常打分（max + top5 池化，兼顾微小局部缺陷），
     并对高危 Top-K 图片渲染原图坐标系热力图叠加图，帮助人工快速筛出混入的真缺陷/异常帧。
2. 训练节点任务类 `OKPoolAuditTask`（供 TaskWorker 领取 `kind = "ok_pool_audit"` 任务）：
   - 严格遵守常驻进程不导入 torch 原则，所有模型推理在隔离 venv 子进程中执行。
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import procs
from ..client import ApiError, Client
from ..environment import _kill
from ..model_export import PROGRESS_INTERVAL, TaskFailed, fail_url_of, report_failure
from ..review_inference import inference_env
from .backbones import (
    extract_patch_tokens,
    letterbox_valid_patch_mask,
    load_dino_backbone,
    normalize_backbone_key,
    unmap_heatmap_to_orig,
)
from .registry import resolve_models_dir, resolve_python_for_model
from .tasks import _download_file, _sync_weights_if_needed, resolve_cuda_visible_devices

log = logging.getLogger(__name__)

KIND_OK_AUDIT = "ok_pool_audit"
OK_AUDIT_WORK_PREFIX = "ok-audit-"
CHILD_MODULE = "trainmaster_trainer.prelabel.ok_audit"
DEFAULT_AUDIT_TIMEOUT = 3600.0
# Keep total encoded heatmap bytes comfortably below backend maxOKAuditCompleteBytes (64 MiB).
MAX_TOTAL_HEATMAP_B64_BYTES = 36 * 1024 * 1024


def _pick_device(requested: str | None) -> str:
    import torch

    req = (requested or "").strip().lower()
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda") and torch.cuda.is_available():
        return req
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def compute_domain_dedup_and_loo(
    global_vecs: Any,
    patch_list: Sequence[Any],
    *,
    valid_masks: Sequence[Any] | None = None,
    dedup_sim_threshold: float = 0.992,
    knn_k: int = 3,
    max_memory_tokens: int = 12000,
    domain_key: str = "default",
    device: str = "cpu",
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """域内去重 + LOO patch 离群打分（默认纯 NumPy；当 device 为 cuda 时自动加速 matmul）。

    参数：
    - global_vecs: (N, D) float32 L2 归一化全局向量
    - patch_list: 长度 N 的列表，每项为 (P, D) float32 L2 归一化 patch 矩阵
    - valid_masks: 可选长度 N 的布尔一维掩码列表（标记非 letterbox 灰边的有效 patch）
    - device: "cpu" 或 "cuda:N"；CUDA 可用时用 GPU 加速 kNN 相似度矩阵计算
    - on_progress: 可选进度回调 (done, total)

    返回：(per_item_metrics, per_item_patch_maps_1d)
    """
    import numpy as np

    use_torch_cuda = False
    torch_mod: Any = None
    if str(device or "cpu").strip().lower().startswith("cuda"):
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                use_torch_cuda = True
                torch_mod = _torch
        except Exception:
            use_torch_cuda = False

    n = len(patch_list)
    if n == 0:
        return [], []

    g = np.asarray(global_vecs, dtype=np.float32)
    norms = np.linalg.norm(g, axis=1, keepdims=True)
    g = np.divide(g, np.maximum(norms, 1e-6))

    # 1. 贪心近重复折叠：余弦相似度 >= dedup_sim_threshold 归入首个代表图的簇。
    dedup_thr = float(dedup_sim_threshold)
    leader_indices: list[int] = []
    leader_vecs: list[Any] = []
    cluster_ids = [""] * n
    is_kept = [True] * n
    leader_of = list(range(n))
    cluster_members: dict[int, list[int]] = {}

    for i in range(n):
        vec = g[i]
        matched_leader: int | None = None
        if leader_vecs and dedup_thr < 1.0:
            sims = np.asarray(leader_vecs, dtype=np.float32) @ vec
            best_pos = int(np.argmax(sims))
            if float(sims[best_pos]) >= dedup_thr:
                matched_leader = leader_indices[best_pos]
        if matched_leader is None:
            leader_indices.append(i)
            leader_vecs.append(vec)
            leader_of[i] = i
            cluster_members[i] = [i]
            is_kept[i] = True
        else:
            leader_of[i] = matched_leader
            cluster_members[matched_leader].append(i)
            is_kept[i] = False

    cluster_seq = 0
    for _leader, members in cluster_members.items():
        if len(members) > 1:
            cluster_seq += 1
            cid = f"{domain_key}__dup_{cluster_seq}"
            for m in members:
                cluster_ids[m] = cid

    # 2. 对域内每张图做 Leave-One-Out（严格排除自身及同簇近重复图，防止重复帧掩盖缺陷）。
    scores: list[float] = []
    patch_maps: list[Any] = []
    k_eff = max(1, int(knn_k))
    max_tok = max(64, int(max_memory_tokens))

    # 预构建仅包含每个簇代表图的有效 patch 特征，按需过滤自身代表。
    kept_valid_patches: dict[int, Any] = {}
    for li in leader_indices:
        arr = np.asarray(patch_list[li], dtype=np.float32)
        if valid_masks is not None and valid_masks[li] is not None:
            vm = np.asarray(valid_masks[li], dtype=bool).reshape(-1)
            if vm.shape[0] == arr.shape[0] and np.any(vm):
                arr = arr[vm]
        kept_valid_patches[li] = arr

    # 缓存每个 leader 对应的 other_bank（同一簇内的重复帧共享同一份 other_bank）。
    bank_cache: dict[int, Any] = {}

    def _get_other_bank(my_leader: int) -> Any:
        if my_leader in bank_cache:
            return bank_cache[my_leader]
        other_leaders = [li for li in leader_indices if li != my_leader]
        if not other_leaders:
            bank_cache[my_leader] = None
            return None
        other_bank = np.concatenate([kept_valid_patches[li] for li in other_leaders], axis=0)
        if other_bank.shape[0] > max_tok:
            sel = np.linspace(0, other_bank.shape[0] - 1, max_tok).astype(np.int64)
            other_bank = other_bank[sel]
        # 只保留最近一份缓存以避免多簇占满内存；仅当簇内有重复图时受益。
        if len(cluster_members.get(my_leader, ())) > 1:
            if len(bank_cache) >= 4:
                bank_cache.clear()
            bank_cache[my_leader] = other_bank
        return other_bank

    for i in range(n):
        q = np.asarray(patch_list[i], dtype=np.float32)
        p_cnt = int(q.shape[0])
        vm = None
        if valid_masks is not None and valid_masks[i] is not None:
            cand_vm = np.asarray(valid_masks[i], dtype=bool).reshape(-1)
            if cand_vm.shape[0] == p_cnt and np.any(cand_vm):
                vm = cand_vm

        other_bank = _get_other_bank(leader_of[i])
        if other_bank is None:
            # 域内仅剩 1 张去重样本时无法做 LOO，分值置 0。
            scores.append(0.0)
            patch_maps.append(np.zeros((p_cnt,), dtype=np.float32))
            if on_progress is not None and ((i + 1) % 10 == 0 or i + 1 == n):
                on_progress(i + 1, n)
            continue

        # 仅对有效 patch 做相似度计算，letterbox 窄长图可跳过 50%~75% 灰边矩阵乘。
        q_eff = q[vm] if vm is not None else q
        kk = min(k_eff, int(other_bank.shape[0]))
        if use_torch_cuda and torch_mod is not None:
            with torch_mod.no_grad():
                q_t = torch_mod.from_numpy(q_eff).to(device)
                b_t = torch_mod.from_numpy(other_bank).to(device)
                sim_t = torch_mod.matmul(q_t, b_t.T)
                if kk == 1:
                    top_sim_t = sim_t.max(dim=1).values
                else:
                    top_sim_t = torch_mod.topk(
                        sim_t, k=kk, dim=1, largest=True, sorted=False
                    ).values.mean(dim=1)
                valid_d = (1.0 - top_sim_t).clamp(0.0, 2.0).cpu().numpy().astype(np.float32)
        else:
            sim = q_eff @ other_bank.T
            if kk == 1:
                top_sim = np.max(sim, axis=1)
            else:
                part = np.partition(sim, sim.shape[1] - kk, axis=1)[:, -kk:]
                top_sim = np.mean(part, axis=1)
            valid_d = np.clip(1.0 - top_sim, 0.0, 2.0).astype(np.float32)

        if vm is not None:
            dist_masked = np.zeros((p_cnt,), dtype=np.float32)
            dist_masked[vm] = valid_d
        else:
            dist_masked = valid_d

        if valid_d.size == 0:
            img_score = 0.0
        else:
            max_d = float(np.max(valid_d))
            top5_n = min(5, int(valid_d.size))
            top5_vals = np.partition(valid_d, valid_d.size - top5_n)[-top5_n:]
            img_score = 0.5 * max_d + 0.5 * float(np.mean(top5_vals))
        scores.append(round(float(img_score), 6))
        patch_maps.append(dist_masked)
        if on_progress is not None and ((i + 1) % 10 == 0 or i + 1 == n):
            on_progress(i + 1, n)

    # 3. 域内百分位排名（0~100，越高越可疑）
    score_arr = np.asarray(scores, dtype=np.float64)
    metrics: list[dict[str, Any]] = []
    for i in range(n):
        if n <= 1:
            pct = 0.0
        else:
            # 严格小于当前值的数量 + 0.5 * 等于当前值的其它项数量
            less = float(np.sum(score_arr < score_arr[i]))
            equal = float(np.sum(score_arr == score_arr[i])) - 1.0
            pct = round(100.0 * (less + 0.5 * max(0.0, equal)) / float(n - 1), 2)
        metrics.append(
            {
                "loo_score": scores[i],
                "loo_rank_pct": pct,
                "dedup_cluster_id": cluster_ids[i],
                "is_dedup_kept": bool(is_kept[i]),
            }
        )
    return metrics, patch_maps


def _render_heatmap_overlay_b64(bgr: Any, heat_orig: Any, *, max_width: int = 640) -> str:
    """将原图尺寸热力图渲染为紧凑 Jet 叠加 JPEG（Base64），控制体积方便回传与存储。"""
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    arr = np.asarray(heat_orig, dtype=np.float32)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo > 1e-6:
        norm = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
    else:
        norm = np.zeros((h, w), dtype=np.uint8)
    jet = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(bgr, 0.55, jet, 0.45, 0.0)
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        overlay = cv2.resize(overlay, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def run_audit_child(spec: Mapping[str, Any], emit: Callable[[dict[str, Any]], None]) -> int:
    """隔离 venv 子进程主流程：按域提取特征、去重与 LOO 离群打分，并渲染 Top-K 高危热力图。"""
    import cv2
    import numpy as np

    models_dir = Path(str(spec["models_dir"]))
    backbone_key = normalize_backbone_key(spec.get("backbone"), default="dinov3_vits16")
    device = _pick_device(spec.get("device"))
    resize_mode = str(spec.get("resize_mode") or "letterbox").strip().lower()
    dedup_thr = float(spec.get("dedup_sim_threshold", 0.992) or 0.992)
    knn_k = int(spec.get("knn_k", 3) or 3)
    max_tokens = int(spec.get("max_memory_tokens", 12000) or 12000)
    top_k_heatmaps = max(0, int(spec.get("top_k_heatmaps", 20)))
    req_img_size = spec.get("image_size")

    emit(
        {
            "event": "progress",
            "stage": "loading_model",
            "done": 0,
            "total": len(spec.get("items") or []),
        }
    )
    model, bspec, img_size, weight_path = load_dino_backbone(
        models_dir,
        backbone_key,
        img_size=int(req_img_size) if req_img_size else None,
        device=device,
    )

    items = list(spec.get("items") or [])
    total = len(items)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        dk = str(it.get("domain_key") or "default").strip() or "default"
        by_domain[dk].append(it)

    done = 0
    results: list[dict[str, Any]] = []
    per_domain_summary: dict[str, Any] = {}
    total_dedup_dropped = 0
    total_unreadable = 0
    total_heatmap_b64_bytes = 0
    # Split global heatmap byte budget evenly per domain so multi-domain pools never hit HTTP 413.
    num_domains = max(1, len(by_domain))
    per_domain_hm_budget = max(512 * 1024, MAX_TOTAL_HEATMAP_B64_BYTES // num_domains)

    for domain_key in sorted(by_domain.keys()):
        dom_items = by_domain[domain_key]
        valid_entries: list[dict[str, Any]] = []
        global_vecs: list[Any] = []
        patch_list: list[Any] = []
        valid_masks: list[Any] = []
        geoms: list[dict[str, Any]] = []
        grids: list[int] = []

        for it in dom_items:
            path = str(it.get("path") or "")
            bgr = cv2.imread(path, cv2.IMREAD_COLOR) if path else None
            if bgr is None:
                total_unreadable += 1
                results.append(
                    {
                        "item_id": int(it["item_id"]),
                        "domain_key": domain_key,
                        "loo_score": None,
                        "loo_rank_pct": None,
                        "dedup_cluster_id": "",
                        "is_dedup_kept": True,
                        "error": "图片无法读取或已损坏",
                    }
                )
                done += 1
                if done % 10 == 0 or done == total:
                    emit({"event": "progress", "stage": "extracting", "done": done, "total": total})
                continue

            patches, grid, geom = extract_patch_tokens(
                model,
                bgr,
                img_size=img_size,
                patch_size=bspec.patch_size,
                device=device,
                resize_mode=resize_mode,
            )
            p_np = patches.detach().cpu().numpy().astype(np.float32)
            vm_2d = letterbox_valid_patch_mask(grid, geom)
            vm_1d = vm_2d.reshape(-1)
            gv = p_np[vm_1d].mean(axis=0) if np.any(vm_1d) else p_np.mean(axis=0)
            gn = float(np.linalg.norm(gv))
            if gn > 1e-6:
                gv = gv / gn

            valid_entries.append(it)
            global_vecs.append(gv.astype(np.float32))
            patch_list.append(p_np)
            valid_masks.append(vm_1d)
            geoms.append(geom)
            grids.append(grid)
            done += 1
            if done % 10 == 0 or done == total:
                emit({"event": "progress", "stage": "extracting", "done": done, "total": total})

        if not valid_entries:
            per_domain_summary[domain_key] = {
                "total": len(dom_items),
                "kept": 0,
                "dedup_dropped": 0,
                "unreadable": len(dom_items),
            }
            continue

        emit({"event": "progress", "stage": f"scoring:{domain_key}", "done": done, "total": total})
        metrics, patch_maps = compute_domain_dedup_and_loo(
            np.stack(global_vecs, axis=0),
            patch_list,
            valid_masks=valid_masks,
            dedup_sim_threshold=dedup_thr,
            knn_k=knn_k,
            max_memory_tokens=max_tokens,
            domain_key=domain_key,
            device=device,
            on_progress=lambda _sd, _st, dk=domain_key, cur_done=done: emit(
                {"event": "progress", "stage": f"scoring:{dk}", "done": cur_done, "total": total}
            ),
        )

        # 选出本域内 Top-K 高危离群图渲染叠加热力图（按分数从高到低渲染并受总字节预算约束防 413）
        ranked_idx = sorted(
            range(len(valid_entries)),
            key=lambda idx: float(metrics[idx]["loo_score"]),
            reverse=True,
        )
        heatmap_b64_by_idx: dict[int, str] = {}
        dom_hm_bytes = 0
        if top_k_heatmaps > 0:
            for idx in ranked_idx[:top_k_heatmaps]:
                if (
                    dom_hm_bytes >= per_domain_hm_budget
                    or total_heatmap_b64_bytes >= MAX_TOTAL_HEATMAP_B64_BYTES
                ):
                    break
                it = valid_entries[idx]
                bgr = cv2.imread(str(it["path"]), cv2.IMREAD_COLOR)
                if bgr is not None:
                    grid = grids[idx]
                    heat_2d = patch_maps[idx].reshape(grid, grid)
                    heat_orig = unmap_heatmap_to_orig(heat_2d, geoms[idx])
                    b64 = _render_heatmap_overlay_b64(bgr, heat_orig)
                    if b64 and total_heatmap_b64_bytes + len(b64) <= MAX_TOTAL_HEATMAP_B64_BYTES:
                        heatmap_b64_by_idx[idx] = b64
                        dom_hm_bytes += len(b64)
                        total_heatmap_b64_bytes += len(b64)

        dom_scores: list[float] = []
        dom_dropped = 0
        for idx, it in enumerate(valid_entries):
            m = metrics[idx]
            dom_scores.append(float(m["loo_score"]))
            if not m["is_dedup_kept"]:
                dom_dropped += 1
            entry_out: dict[str, Any] = {
                "item_id": int(it["item_id"]),
                "domain_key": domain_key,
                "loo_score": m["loo_score"],
                "loo_rank_pct": m["loo_rank_pct"],
                "dedup_cluster_id": m["dedup_cluster_id"],
                "is_dedup_kept": m["is_dedup_kept"],
            }
            if idx in heatmap_b64_by_idx:
                entry_out["heatmap_b64"] = heatmap_b64_by_idx[idx]
            results.append(entry_out)

        total_dedup_dropped += dom_dropped
        s_arr = np.asarray(dom_scores, dtype=np.float64)
        per_domain_summary[domain_key] = {
            "total": len(dom_items),
            "evaluated": len(valid_entries),
            "kept": len(valid_entries) - dom_dropped,
            "dedup_dropped": dom_dropped,
            "p50": round(float(np.percentile(s_arr, 50)), 4),
            "p90": round(float(np.percentile(s_arr, 90)), 4),
            "p95": round(float(np.percentile(s_arr, 95)), 4),
            "p99": round(float(np.percentile(s_arr, 99)), 4),
            "max": round(float(np.max(s_arr)), 4),
        }

    emit(
        {
            "event": "complete",
            "ok": True,
            "items": results,
            "summary": {
                "backbone": bspec.key,
                "weight_file": weight_path.name,
                "image_size": img_size,
                "resize_mode": resize_mode,
                "total": total,
                "dedup_dropped": total_dedup_dropped,
                "unreadable": total_unreadable,
                "domains": per_domain_summary,
            },
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trainmaster_trainer.prelabel.ok_audit")
    parser.add_argument("--spec-file", required=True)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for _env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_env_key, "4")
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    sys.stdout.flush()
    json_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(msg: dict[str, Any]) -> None:
        json_out.write(json.dumps(msg, ensure_ascii=False) + "\n")
        json_out.flush()

    try:
        spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(sys.stderr):
            return run_audit_child(spec, emit)
    except Exception as exc:
        emit(
            {
                "event": "error",
                "ok": False,
                "error": f"OK 样本库净化体检失败：{exc}",
                "detail": traceback.format_exc()[-4000:],
            }
        )
        return 1


class OKPoolAuditTask:
    """训练节点执行器：领取 ok_pool_audit 任务，在隔离 venv 子进程运行体检并上报结果。"""

    def __init__(
        self,
        task: Mapping[str, Any],
        *,
        client: Client,
        node_key: str,
        state_dir: Path,
        data_dir: Path | None = None,
        command: Sequence[str] | None = None,
        progress_interval: float = PROGRESS_INTERVAL,
        device_selector: Callable[[], str | None] | None = None,
        timeout: float = DEFAULT_AUDIT_TIMEOUT,
    ) -> None:
        self.task = dict(task)
        self.client = client
        self.node_key = node_key
        self.state_dir = state_dir
        self.data_dir = data_dir
        self.command = list(command) if command is not None else None
        self.progress_interval = progress_interval
        self.device_selector = device_selector
        self.timeout = timeout

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._cancelled = False
        self._timed_out = False
        self._remote_cancelled = False
        self._stage = "claimed"
        self._done = 0
        self._total = 0
        self._last_hb_mono = time.monotonic()

    def _headers(self) -> dict[str, str]:
        return {"X-Node-Key": self.node_key}

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is not None:
            _kill(proc)

    def _heartbeat(self, stage: str, done: int = 0, total: int = 0) -> None:
        with self._lock:
            self._stage = stage
            self._done = done
            self._total = total
            self._last_hb_mono = time.monotonic()
        url = self.task.get("progress_url")
        if not isinstance(url, str) or not url:
            return
        try:
            self.client.post(
                url,
                {"stage": stage, "progress_done": done, "progress_total": total},
                headers=self._headers(),
                timeout=30.0,
            )
        except ApiError as exc:
            if exc.status in (404, 409):
                log.info(
                    "ok_audit task %s canceled or reassigned remotely (HTTP %s)",
                    self.task.get("id"),
                    exc.status,
                )
                with self._lock:
                    self._remote_cancelled = True
                self.cancel()
            else:
                log.debug("ok_audit progress report API error: %s", exc)
        except Exception:
            log.debug("ok_audit progress report failed", exc_info=True)

    def run(self) -> str:
        audit_id = self.task.get("id")
        fail_url = fail_url_of(self.task)
        complete_url = str(self.task.get("complete_url") or "")
        options = dict(self.task.get("options") or {})
        backbone = str(options.get("backbone") or "dinov3_vits16").strip().lower()
        model_key = (
            "dinov3"
            if backbone.startswith("dinov3")
            else ("anomalib" if backbone == "dinov2_vitb14" else "dinov2")
        )
        # dinov2_vitb14 runs cleanly in prelabel-core too (uses timm + safetensors, no anomalib needed)
        venv_model_key = "dinov3" if backbone.startswith("dinov3") else "dinov2"
        work_dir = Path(
            tempfile.mkdtemp(
                prefix=f"{OK_AUDIT_WORK_PREFIX}{audit_id}-",
                dir=str(self._ensure_work_root()),
            )
        )
        try:
            models_dir = resolve_models_dir(self.data_dir, self.state_dir)
            weights_url = str(self.task.get("weights_url") or "")
            if weights_url:
                models_dir = _sync_weights_if_needed(
                    self.client,
                    self.node_key,
                    model_key,
                    weights_url,
                    models_dir,
                    self.state_dir,
                )

            raw_items = list(self.task.get("items") or [])
            total = len(raw_items)
            self._heartbeat("downloading", 0, total)
            img_dir = work_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            child_items: list[dict[str, Any]] = []
            last_hb = time.monotonic()

            for idx, it in enumerate(raw_items, 1):
                if self._cancelled:
                    if self._remote_cancelled:
                        return "canceled"
                    raise TaskFailed("OK 样本库体检任务已取消", retryable=True)
                url = str(it.get("url") or "")
                suffix = Path(str(it.get("rel_path") or "img.jpg")).suffix or ".jpg"
                dest = img_dir / f"item_{int(it['item_id'])}{suffix}"
                item_path = ""
                if url:
                    try:
                        _download_file(self.client, self.node_key, url, dest, timeout=120.0)
                        item_path = str(dest)
                    except ApiError as exc:
                        if exc.status == 404:
                            log.warning(
                                "ok_audit task %s skipping missing image item %s (404)",
                                audit_id,
                                it.get("item_id"),
                            )
                        else:
                            raise
                child_items.append(
                    {
                        "item_id": int(it["item_id"]),
                        "domain_key": str(it.get("domain_key") or "default"),
                        "path": item_path,
                    }
                )
                now = time.monotonic()
                if now - last_hb >= self.progress_interval:
                    self._heartbeat("downloading", idx, total)
                    last_hb = now

            if self._cancelled:
                if self._remote_cancelled:
                    return "canceled"
                raise TaskFailed("OK 样本库体检任务已取消", retryable=True)

            requested_device = str(self.task.get("device") or "").strip() or None
            if requested_device is None and self.device_selector is not None:
                requested_device = self.device_selector()
            vis, spec_device = resolve_cuda_visible_devices(
                requested_device, os.environ.get("CUDA_VISIBLE_DEVICES")
            )

            spec = {
                "models_dir": str(models_dir),
                "backbone": backbone,
                "device": spec_device or requested_device or "cuda:0",
                "resize_mode": str(options.get("resize_mode") or "letterbox"),
                "image_size": options.get("image_size"),
                "dedup_sim_threshold": float(options.get("dedup_sim_threshold", 0.992) or 0.992),
                "knn_k": int(options.get("knn_k", 3) or 3),
                "max_memory_tokens": int(options.get("max_memory_tokens", 12000) or 12000),
                "top_k_heatmaps": int(options.get("top_k_heatmaps", 20)),
                "items": child_items,
            }
            spec_file = work_dir / "spec.json"
            spec_file.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

            cmd = (
                list(self.command)
                if self.command is not None
                else [resolve_python_for_model(venv_model_key), "-m", CHILD_MODULE]
            )
            cmd.extend(["--spec-file", str(spec_file)])
            env = inference_env(self.state_dir)
            if vis is not None:
                env["CUDA_VISIBLE_DEVICES"] = vis

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **procs.popen_kwargs(),
            )
            with self._lock:
                self._proc = proc
                if self._cancelled:
                    _kill(proc)

            stderr_chunks: list[bytes] = []

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for chunk in iter(lambda: proc.stderr.read(4096), b""):
                    stderr_chunks.append(chunk)
                    if sum(len(c) for c in stderr_chunks) > 64 * 1024:
                        stderr_chunks.pop(0)

            stderr_t = threading.Thread(target=_drain_stderr, daemon=True)
            stderr_t.start()

            # Keep the backend lease alive and detect remote cancel / timeout even when child is busy scoring.
            stop_hb = threading.Event()
            started_mono = time.monotonic()
            hb_period = max(0.5, min(float(self.progress_interval or 15.0), 30.0))
            poll_step = min(hb_period, 5.0)
            if self.timeout > 0:
                poll_step = min(poll_step, max(0.05, self.timeout / 4.0))

            def _keepalive_and_watchdog() -> None:
                while not stop_hb.wait(timeout=poll_step):
                    now_m = time.monotonic()
                    if self.timeout > 0 and (now_m - started_mono) >= self.timeout:
                        with self._lock:
                            self._timed_out = True
                        self.cancel()
                        return
                    with self._lock:
                        elapsed_since_hb = now_m - self._last_hb_mono
                        st, dn, tt = self._stage, self._done, self._total
                    if elapsed_since_hb >= hb_period:
                        self._heartbeat(st, dn, tt)

            hb_t = threading.Thread(target=_keepalive_and_watchdog, daemon=True)
            hb_t.start()

            complete_msg: dict[str, Any] | None = None
            error_msg: dict[str, Any] | None = None
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except Exception:
                        continue
                    ev = msg.get("event")
                    if ev == "progress":
                        st = str(msg.get("stage") or "running")
                        dn = int(msg.get("done") or 0)
                        tt = int(msg.get("total") or total)
                        with self._lock:
                            self._stage, self._done, self._total = st, dn, tt
                        now = time.monotonic()
                        if now - last_hb >= min(self.progress_interval, 5.0):
                            self._heartbeat(st, dn, tt)
                            last_hb = now
                    elif ev == "complete":
                        complete_msg = msg
                    elif ev == "error":
                        error_msg = msg
            finally:
                stop_hb.set()
                hb_t.join(timeout=2.0)

            rc = proc.wait(timeout=30.0)
            stderr_t.join(timeout=2.0)
            if self._timed_out:
                raise TaskFailed(
                    f"OK 样本库体检执行超时（超过 {int(self.timeout)} 秒）",
                    retryable=False,
                )
            if self._cancelled:
                if self._remote_cancelled:
                    return "canceled"
                raise TaskFailed("OK 样本库体检任务已取消", retryable=True)
            if error_msg is not None:
                raise TaskFailed(
                    str(error_msg.get("error") or "OK 样本库体检失败"),
                    detail=str(error_msg.get("detail") or ""),
                )
            if rc != 0 or complete_msg is None:
                stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")[-4000:]
                raise TaskFailed(
                    f"OK 样本库体检子进程异常退出（code={rc}）",
                    detail=stderr_text,
                )

            # 上报结果并完成任务
            self._heartbeat("uploading", total, total)
            if self._remote_cancelled:
                return "canceled"
            self.client.post(
                complete_url,
                {
                    "items": complete_msg.get("items") or [],
                    "summary": complete_msg.get("summary") or {},
                },
                headers=self._headers(),
                timeout=180.0,
            )
            return "succeeded"
        except TaskFailed as exc:
            if fail_url:
                report_failure(self.client, self.node_key, fail_url, exc, attempts=1)
            return "failed"
        except ApiError as exc:
            log.warning("ok_audit task %s API error: %s", audit_id, exc)
            if fail_url:
                report_failure(
                    self.client,
                    self.node_key,
                    fail_url,
                    TaskFailed(f"上报 OK 体检结果失败：{exc.message}"),
                    attempts=1,
                )
            return "failed"
        except Exception as exc:
            log.exception("ok_audit task %s failed unexpectedly", audit_id)
            if fail_url:
                report_failure(
                    self.client,
                    self.node_key,
                    fail_url,
                    TaskFailed(f"OK 样本库体检异常：{exc}", detail=traceback.format_exc()[-4000:]),
                    attempts=1,
                )
            return "failed"
        finally:
            with self._lock:
                self._proc = None
            with contextlib.suppress(OSError):
                import shutil

                shutil.rmtree(work_dir, ignore_errors=True)

    def _ensure_work_root(self) -> Path:
        root = self.state_dir / "work"
        root.mkdir(parents=True, exist_ok=True)
        return root


if __name__ == "__main__":
    raise SystemExit(main())
