"""训练节点预标注模块（prelabel）：复用现有训练节点 Docker，通过隔离 venv 子进程按需运行全部 5 个本地视觉模型。

模型清单：
- dinov2          (prelabel-core): DINOv2 ViT-S/14 正常记忆库 + 异常热图候选框
- groundingdino   (prelabel-core): GroundingDINO Swin-T 文本提示开放词表检测
- sam3            (prelabel-core): SAM 3 框 → 像素级 mask（PNG + COCO RLE）与紧致框
- locateanything  (prelabel-locate): LocateAnything-3B（独立 transformers==4.57.1）
- anomalib        (prelabel-anomalib): Anomalib 工业异常检测（PatchCore / CFA / AnomalyDINO）
"""

from .ok_audit import KIND_OK_AUDIT, OK_AUDIT_WORK_PREFIX, OKPoolAuditTask
from .registry import (
    LOCAL_MODELS,
    MODEL_SPECS,
    probe_capabilities,
    report_capabilities,
    resolve_models_dir,
    resolve_python_for_model,
)
from .serve import (
    SERVE_WORK_PREFIX,
    PrelabelServeManager,
    ServedModelInstance,
    parse_multipart_form_data,
)
from .tasks import (
    KIND_INVOKE,
    KIND_STEP,
    KIND_WEIGHT_DOWNLOAD,
    WORK_DIR_PREFIX,
    PrelabelInvokeTask,
    PrelabelStepTask,
    PrelabelWeightDownloadTask,
    resolve_cuda_visible_devices,
)

__all__ = [
    "KIND_INVOKE",
    "KIND_OK_AUDIT",
    "KIND_STEP",
    "KIND_WEIGHT_DOWNLOAD",
    "LOCAL_MODELS",
    "MODEL_SPECS",
    "OK_AUDIT_WORK_PREFIX",
    "OKPoolAuditTask",
    "SERVE_WORK_PREFIX",
    "WORK_DIR_PREFIX",
    "PrelabelInvokeTask",
    "PrelabelServeManager",
    "PrelabelStepTask",
    "PrelabelWeightDownloadTask",
    "ServedModelInstance",
    "parse_multipart_form_data",
    "probe_capabilities",
    "report_capabilities",
    "resolve_cuda_visible_devices",
    "resolve_models_dir",
    "resolve_python_for_model",
]
