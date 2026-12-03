# trainMaster 训练节点镜像：Python + 按 CUDA 版本选择的 PyTorch 变体 + Ultralytics。
# 构建上下文为 trainer/ 目录：
#
#   docker build --build-arg TORCH_VARIANT=cu130 -t trainmaster-trainer:latest-cu130 trainer
#
# 通常由 docker compose 构建（make setup 按本机驱动与显卡把 TM_TORCH_VARIANT 写入 .env），见 docs/deployment.md。
# CUDA 运行库随 PyTorch 的 pip 包安装，镜像里不需要 CUDA Toolkit；宿主机只需要 NVIDIA 驱动与
# NVIDIA Container Toolkit（容器启动时把驱动库与 /dev/nvidia* 设备挂载进来）。
#
# 国内网络可加速下载：
#   --build-arg DEBIAN_MIRROR=https://mirrors.aliyun.com/debian
#   --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
#   --build-arg TORCH_FIND_LINKS=https://mirrors.aliyun.com/pytorch-wheels
# 内网镜像仓库可替换基础镜像：--build-arg PYTHON_IMAGE=registry.example.com/python:3.12-slim-bookworm。

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

# libgl1、libglib2.0-0：OpenCV（ultralytics 依赖 opencv-python）运行时需要。
# 基础镜像已经包含这些库时（如内网中预先准备好的基础镜像、无法访问 Debian 软件源）跳过 apt。
ARG DEBIAN_MIRROR=
RUN set -eu; \
    if ldconfig -p | grep -q 'libGL\.so\.1 ' && ldconfig -p | grep -q 'libgthread-2\.0\.so\.0 ' \
       && [ -f /etc/ssl/certs/ca-certificates.crt ]; then \
      echo "基础镜像已包含 libGL、GLib 与 CA 证书，跳过 apt-get"; \
    else \
      if [ -n "${DEBIAN_MIRROR}" ]; then \
        for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
          if [ -f "$f" ]; then sed -i "s|https\{0,1\}://deb.debian.org/debian|${DEBIAN_MIRROR%/}|g" "$f"; fi; \
        done; \
      fi; \
      apt-get update; \
      apt-get install -y --no-install-recommends ca-certificates libgl1 libglib2.0-0; \
      rm -rf /var/lib/apt/lists/*; \
    fi

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /opt/trainmaster-trainer

# ---- 1. PyTorch（单独一层：变体不变时可复用缓存，体积最大）----
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_VARIANT=cu130
ARG TORCH_INDEX_URL=
ARG TORCH_FIND_LINKS=
COPY trainmaster_trainer/torch_variants.txt trainmaster_trainer/torch_variants.txt
COPY scripts/lib/torch-variant.sh scripts/lib/torch-variant.sh
COPY scripts/install-torch.sh scripts/install-torch.sh
# 去掉 Windows 检出可能带入的 CRLF。
RUN sed -i 's/\r$//' scripts/install-torch.sh scripts/lib/torch-variant.sh trainmaster_trainer/torch_variants.txt \
 && bash scripts/install-torch.sh "${TORCH_VARIANT}" --python python

# ---- 2. 其余运行依赖（ultralytics、nvidia-ml-py、psutil，ONNX 转换用的 onnx、onnxslim、onnxruntime）----
COPY requirements.txt ./
RUN python -m pip install -r requirements.txt

# ---- 2.5 智能预标注隔离虚拟环境（复用现有训练节点 Docker 与基础 PyTorch，解决 transformers / anomalib 冲突）----
# INSTALL_PRELABEL=false 时可跳过以构建极简 YOLO 训练节点镜像。
ARG INSTALL_PRELABEL=true
COPY requirements-prelabel-core.txt requirements-prelabel-locate.txt requirements-prelabel-anomalib.txt requirements-prelabel-vlm.txt ./
RUN set -eu; \
    if [ "${INSTALL_PRELABEL}" = "true" ]; then \
      mkdir -p /opt/trainmaster-trainer/venvs; \
      python -m venv --system-site-packages /opt/trainmaster-trainer/venvs/prelabel-core; \
      /opt/trainmaster-trainer/venvs/prelabel-core/bin/python -m pip install --index-url "${PIP_INDEX_URL}" -r requirements-prelabel-core.txt; \
      python -m venv --system-site-packages /opt/trainmaster-trainer/venvs/prelabel-locate; \
      /opt/trainmaster-trainer/venvs/prelabel-locate/bin/python -m pip install --index-url "${PIP_INDEX_URL}" -r requirements-prelabel-locate.txt; \
      python -m venv --system-site-packages /opt/trainmaster-trainer/venvs/prelabel-anomalib; \
      /opt/trainmaster-trainer/venvs/prelabel-anomalib/bin/python -m pip install --index-url "${PIP_INDEX_URL}" -r requirements-prelabel-anomalib.txt || \
        { rm -rf /opt/trainmaster-trainer/venvs/prelabel-anomalib; echo "warning: anomalib venv installation skipped (requires torch >= 2.10 on this variant)"; }; \
      python -m venv --system-site-packages /opt/trainmaster-trainer/venvs/prelabel-vlm; \
      /opt/trainmaster-trainer/venvs/prelabel-vlm/bin/python -m pip install --index-url "${PIP_INDEX_URL}" -r requirements-prelabel-vlm.txt || \
        { rm -rf /opt/trainmaster-trainer/venvs/prelabel-vlm; echo "warning: prelabel-vlm venv installation skipped (wevisone will fall back to prelabel-core)"; }; \
    fi

# ---- 3. 训练节点程序 ----
# 安装到 site-packages 后删除源码与构建产物，镜像中只有一份程序。
COPY pyproject.toml src/pyproject.toml
COPY trainmaster_trainer/ src/trainmaster_trainer/
RUN python -m pip install --no-deps ./src \
 && rm -rf src \
 && python -m pip check

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod 0755 /usr/local/bin/entrypoint.sh

# NVIDIA_DRIVER_CAPABILITIES：让 NVIDIA Container Toolkit 挂载 CUDA（compute）与 nvidia-smi / NVML（utility）。
# NVIDIA_VISIBLE_DEVICES 不在这里设置，由 compose 的 GPU 设备预留决定使用哪些显卡。
# HOME 指向状态目录：降权后的 PUID 在镜像中没有对应的用户与家目录。
# CUDA_DEVICE_ORDER：CUDA 默认把最快的显卡排在前面，按 PCI 总线顺序编号才与 nvidia-smi / NVML 的序号
# （页面上的“N 号”显卡、device_ids）一致。
ENV TM_TORCH_VARIANT=${TORCH_VARIANT} \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    YOLO_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TM_PRELABEL_VENVS_DIR=/opt/trainmaster-trainer/venvs \
    TM_PRELABEL_MODELS_DIR=/data/prelabel/models \
    TM_STATE_DIR=/var/lib/trainmaster \
    HOME=/var/lib/trainmaster

# 冒烟检查（构建时没有 GPU）：依赖能导入，CPU 上的 YOLO 前向推理正常；再离线做一次模型仓库的 ONNX 转换
# （YOLO26n 由配置构建、保存为临时的 pt，不下载权重；用与平台转换任务相同的子进程导出 320×320），
# 保证镜像中 onnx / onnxslim / onnxruntime 完整（ultralytics 离线时不会自动安装它们）。
# 状态写到临时目录，不留在镜像里。
RUN set -eu; \
    smoke=/tmp/trainmaster-smoke; \
    export HOME="$smoke" TM_STATE_DIR="$smoke" TM_DATA_DIR="$smoke" YOLO_CONFIG_DIR="$smoke/ultralytics"; \
    mkdir -p "$smoke"; \
    python -m trainmaster_trainer selftest; \
    python -c "import sys; from ultralytics import YOLO; YOLO('yolo26n.yaml').save(sys.argv[1])" "$smoke/yolo26n.pt"; \
    python -m trainmaster_trainer export --weights "$smoke/yolo26n.pt" --imgsz 320; \
    rm -rf "$smoke"

# 运行时的工作目录为状态目录（也是 HOME）。
WORKDIR /var/lib/trainmaster

# 启动时注册与第一次 CUDA 环境检测需要一些时间，留出 start-period。
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -m trainmaster_trainer healthcheck

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "trainmaster_trainer", "run"]
