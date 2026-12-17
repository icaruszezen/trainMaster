/**
 * 平台导航与功能模块的唯一配置源。
 *
 * 侧边栏、路由表、面包屑和功能占位页的文案都从这里读取。
 * 新增模块：在 ModuleId 中加入 id → 在下方分组中加一项 → 在
 * src/features/ 下新建页面文件 → 在 src/router.tsx 的 pages 中登记。
 */
import {
  BookOpen,
  Boxes,
  BrainCircuit,
  Database,
  FolderKanban,
  Gauge,
  HardDrive,
  Layers,
  LayoutDashboard,
  ListChecks,
  PenTool,
  RefreshCw,
  Rocket,
  ScanEye,
  ScanSearch,
  Server,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Tags,
  Trash2,
  Users,
  Workflow,
  type LucideIcon,
} from "lucide-react"

export type ModuleId =
  | "dashboard"
  | "projects"
  | "datasets"
  | "dataset-versions"
  | "annotation-tasks"
  | "annotation-workspace"
  | "labels"
  | "prelabel"
  | "ai-pipelines"
  | "model-cicd"
  | "ai-config"
  | "training-jobs"
  | "training-templates"
  | "compute"
  | "evaluations"
  | "models"
  | "reviews"
  | "inference"
  | "members"
  | "storage"
  | "recycle-bin"
  | "settings"
  | "guide"

export type NavItem = {
  id: ModuleId
  title: string
  path: string
  icon: LucideIcon
  description: string
  /** ready：已有真实页面；planned：功能占位页。 */
  status: "ready" | "planned"
  /** 规划中的模块：展示在占位页上的规划功能；已上线的模块：已有的主要能力。 */
  features: string[]
  /** 该模块的后端 API 路径前缀（规划中的模块返回 501）。 */
  apiPath?: string
}

export type NavGroup = {
  id: string
  title: string
  items: NavItem[]
}

export const navGroups: NavGroup[] = [
  {
    id: "overview",
    title: "概览",
    items: [
      {
        id: "dashboard",
        title: "工作台",
        path: "/",
        icon: LayoutDashboard,
        description: "平台概况、系统状态与常用流程入口。",
        status: "ready",
        features: [],
      },
    ],
  },
  {
    id: "project",
    title: "项目管理",
    items: [
      {
        id: "projects",
        title: "项目",
        path: "/projects",
        icon: FolderKanban,
        description:
          "按检测任务把数据集组织成项目，集中查看数据、标注与模型的进展。",
        status: "ready",
        apiPath: "/api/v1/projects",
        features: [
          "新建、修改、删除项目",
          "数据集可以纳入一个或多个项目，数据集页面可按项目筛选",
          "项目详情：所含数据集、图片与标注进度汇总",
          "项目的类别列表（训练时的 YOLO 类别顺序）与合计的标签分布",
          "项目的数据版本（冻结的训练数据）、训练任务与模型的版本迭代，可直接生成新数据版本、发起训练或上传新模型",
        ],
      },
    ],
  },
  {
    id: "data",
    title: "数据管理",
    items: [
      {
        id: "datasets",
        title: "数据集",
        path: "/datasets",
        icon: Database,
        description:
          "上传图片压缩包或文件夹、添加服务器上已有的目录，浏览图片与 VOC 标注。",
        status: "ready",
        apiPath: "/api/v1/datasets",
        features: [
          "上传压缩包（zip / tar / 7z / rar 等）或整个文件夹导入图片",
          "自动识别与图片同目录、同名的 VOC 标注",
          "把服务器数据目录下已有的文件夹添加为数据集",
          "缩略图浏览，按标注状态、标签筛选，查看标注框",
          "标签分布统计与导入记录",
          "审图版本（审图1.0、1.1…）：查看、修改备注、删除；下载时选择基础版本与审图版本叠加导出",
        ],
      },
      {
        id: "reviews",
        title: "模型审图",
        path: "/datasets/reviews",
        icon: ScanEye,
        description:
          "用模型识别一批数据集，逐张确认识别结果：标为已审核（识别正确）或需加样（参与后续训练），审图标注可以合并为数据集的审图版本。",
        status: "ready",
        apiPath: "/api/v1/reviews",
        features: [
          "选择模型与一个或多个数据集创建审图任务，由训练节点自动识别并生成只属于这次审图的 VOC 标注",
          "网页审图：S 已审核、X 需加样、U 待审核，标记后自动跳到下一张；框可以像标注工作台一样修改",
          "按审核状态、数据集、类别、已修改、无框、识别失败与文件名筛选图片",
          "下载审图包，用 Windows 本地审图程序离线审图后上传结果",
          "合并到数据集时生成审图版本（审图1.0、1.1…）并填写备注，不修改数据集的标注；下载数据集时可选版本叠加导出",
        ],
      },
      {
        id: "dataset-versions",
        title: "数据版本",
        path: "/datasets/versions",
        icon: Layers,
        description:
          "从项目的数据集生成冻结的训练数据：划分训练 / 验证 / 测试集，导出 YOLO / VOC / COCO。",
        status: "ready",
        apiPath: "/api/v1/data-versions",
        features: [
          "从项目的数据集生成数据版本（v1、v2…）：每个数据集选择基础标注与审图版本作为标注来源，冻结项目的类别列表",
          "按比例与固定随机种子划分训练 / 验证 / 测试集，可沿用 train / val 文件夹，同名图片总在同一划分中",
          "生成前预览各划分与各类别的数量、跳过的图片与原因，并与上一个数据版本对比",
          "可选的离线数据增强：翻转、旋转、亮度对比度、模糊与噪声",
          "生成后不再变化，每张图片记录来源；下载 YOLO / VOC / COCO 压缩包，删除后可在回收站中恢复",
        ],
      },
    ],
  },
  {
    id: "annotation",
    title: "标注",
    items: [
      {
        id: "annotation-tasks",
        title: "标注任务",
        path: "/annotation/tasks",
        icon: ListChecks,
        description: "按批次分发标注工作，跟踪进度并把控标注质量。",
        status: "planned",
        apiPath: "/api/v1/annotation/tasks",
        features: [
          "按批次创建标注任务并分配成员",
          "标注进度跟踪",
          "审核与返修流程",
          "标注质量抽检",
        ],
      },
      {
        id: "annotation-workspace",
        title: "标注工作台",
        path: "/annotation/workspace",
        icon: PenTool,
        description:
          "面向缺陷检测的在线矩形框标注：按固定顺序逐张标注，直接保存为数据集文件夹中的 VOC 文件。",
        status: "ready",
        apiPath: "/api/v1/datasets",
        features: [
          "矩形框：拖动或两次单击画框，拖动手柄调整，方向键逐像素微调",
          "画框后按项目的类别列表与数据集已有的标签提示类别，可搜索、可输入新类别",
          "LabelImg 风格快捷键，撤销 / 重做，复制粘贴框、沿用上一张",
          "滚轮 / 双指缩放到 32 倍，亮度、对比度调节",
          "自动保存为 VOC（.xml），多人同时修改时提示冲突",
        ],
      },
      {
        id: "labels",
        title: "标签体系",
        path: "/annotation/labels",
        icon: Tags,
        description:
          "按产品线、工艺或客户维护多套可复用缺陷/目标标签体系（树形层级、颜色、20 键位快捷键、别名与判定口径），支持项目软绑定、VLM 档案双向沉淀及数据版本别名自动归并。",
        status: "ready",
        apiPath: "/api/v1/annotation/labels",
        features: [
          "多套独立标签体系管理：1~4 级灵活树形层级（纯分组目录与可标注父/子类别）、规范名、中文显示名与停用归档",
          "类别颜色、20 个零冲突快捷键（1–9、0 及 Shift+1–9、Shift+0）、别名防冲突校验与缺陷定义/区分要点维护",
          "项目软绑定与增量同步：元数据实时继承，结构变更提示差异并手动增量同步，严格保护已有 YOLO 类别编号；支持与项目 VLM 视觉档案双向打通",
          "标注工作台与模型审图无缝联动：按别名检索自动归一化、可选严格标注模式、独立数据集快捷选用；数据版本与 YOLO 导出支持按别名非破坏性归并",
          "支持从现有项目一键提取（含类别、颜色与 VLM 档案）、完整 JSON 导入导出、classes.txt 导入导出与体系复制",
        ],
      },
    ],
  },
  {
    id: "ai",
    title: "AI",
    items: [
      {
        id: "prelabel",
        title: "智能预标注",
        path: "/ai/prelabel",
        icon: Sparkles,
        description:
          "结合 SubspaceAD / DINOv2、Anomalib、MuSc、LLMDet、GroundingDINO、YOLOE-26、WeVisOne-VL、LocateAnything-3B、SAM 2.1、SAM 3 PCS 与多模态 VLM，支持单模型独立试跑调参或自由编排推荐流程，完成后自动生成待复核的模型审图任务。",
        status: "ready",
        apiPath: "/api/v1/prelabel",
        features: [
          "多数据集批量预标注：勾选正常 OK 正样本（缩略图点选、整数据集或子目录前缀）或使用 MuSc / SubspaceAD 零 OK 模式",
          "11 大视觉模型均支持单图试跑与实时画布调参，满意后一键带入批量任务",
          "支持纯本地（无需 VLM）与多模态 VLM 直接定位/复核预设流程及自定义多步编排",
          "自动生成模型审图任务并携带 AI 判定理由、置信度与 SAM 2.1 / SAM 3 / YOLOE-26 / WeVisOne-VL 像素 Mask 及异常热力图",
          "支持导出 COCO JSON + RLE 掩码 + masks/*.png + summary.json 完整压缩包",
        ],
      },
      {
        id: "ai-pipelines",
        title: "AI流水线",
        path: "/ai/pipelines",
        icon: Workflow,
        description:
          "以 Dify 风格节点画布可视化编排 AI 流水线模板，配置 11 大视觉模型、模型仓库 YOLO 模型以及框过滤、多路合并与 IF/ELSE 分支的上下游输入输出映射，兼容模板可直接发起智能预标注。",
        status: "ready",
        apiPath: "/api/v1/pipelines",
        features: [
          "可视化节点画布：拖入开始、结束（支持多结束节点）、11 大 AI 视觉模型、YOLO 模型仓库节点以及过滤/合并/IF-ELSE 控制节点",
          "强类型输入输出变量映射：连线时按端口类型智能绑定上游输出，支持在右侧面板精细选择任意可达上游字段并开关本节点输出产物",
          "实时 DAG 结构与端口类型校验，随时保存草稿，支持系统内置起始模板复制与 JSON 导入导出",
          "与「智能预标注」双向联动：兼容的流水线模板可直接发起批量预标注，预标注编排也可一键另存为流水线模板",
        ],
      },
      {
        id: "model-cicd",
        title: "模型 CI/CD",
        path: "/ai/cicd",
        icon: RefreshCw,
        description:
          "基于现有 AI 流水线（如 YOLO 漏检挖掘）编排自动迭代闭环：跑流水线 → VLM 复识 P0 真实标签 → 沉淀数据版本 → YOLO 自动训练 → 可选评估门控与 ONNX 导出 → 替换模型反复迭代。",
        status: "ready",
        apiPath: "/api/v1/cicd",
        features: [
          "支持项目级类别视觉档案：一键由 VLM 从已标注数据集自动总结各缺陷类中文外观特征，无标注类回退手填",
          "P0 漏检目标二次 VLM 真标签闭集分类与置信度过滤，支持全自动无人值守与人工审核门禁双模式",
          "基线底池 + 挖掘池跨轮累积审图版本与冻结 DataVersion 构建，不破坏原始标注",
          "自动 YOLO 训练、可选固定评估集与防退化门控、可选自动导出 ONNX，支持多卡 GPU 统一绑定与断点续跑",
        ],
      },
      {
        id: "ai-config",
        title: "AI配置中心",
        path: "/ai/config",
        icon: BrainCircuit,
        description:
          "统一管理模型在线服务（指定训练节点、显卡与开放 HTTP API 端口）、本地模型权重上传与在线拉取，以及多模态 LLM / VLM 接口配置与连通性测试。",
        status: "ready",
        apiPath: "/api/v1/prelabel",
        features: [
          "模型在线服务：将已就绪的本地视觉模型常驻部署到指定训练节点与显卡，开放 HTTP API 端口供外部系统调用并加速预标注",
          "模型权重配置：集中查看 11 大视觉模型的运行时与权重状态，支持浏览器分片上传、训练节点在线拉取与清理",
          "LLM配置：统一管理多组 OpenAI 兼容或 Anthropic 视觉大模型接口预设（内置 Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V 快捷模版），支持密钥脱敏保管、连通性测试与默认预设切换",
        ],
      },
    ],
  },
  {
    id: "training",
    title: "模型训练",
    items: [
      {
        id: "training-jobs",
        title: "训练任务",
        path: "/training/jobs",
        icon: Rocket,
        description:
          "基于数据版本发起 Ultralytics YOLO 训练：支持从头训练、预训练微调与断点续训，开放全部官方参数可编辑，实时查看曲线与日志并一键入库模型。",
        status: "ready",
        apiPath: "/api/v1/training/jobs",
        features: [
          "选择项目冻结的数据版本，支持从头训练（YOLOv8 / v9 / v10 / 11 / 12 / 26 各规模）、预训练权重微调与检查点断点续训",
          "分级展示 12 项高频常用参数与可折叠的 74 项高级选项，支持参数模板一键加载、跨层级搜索、分组重置与导出 args.yaml",
          "任务排队与在线训练节点自动调度，支持同机共享目录零拷贝训练与远程自动拉取数据",
          "实时轮次进度、损失与 mAP 曲线、增量训练日志流与评估图表（混淆矩阵、PR 曲线、批次检测预览）",
          "随时取消停止、失败或取消后重跑、复用参数克隆任务，训练最佳权重自动或手动注册到项目模型仓库",
        ],
      },
      {
        id: "training-templates",
        title: "参数模板",
        path: "/training/templates",
        icon: SlidersHorizontal,
        description:
          "保存与管理常用的 Ultralytics YOLO 训练参数预设，发起训练时可一键加载再微调，支持设置全局默认模板。",
        status: "ready",
        apiPath: "/api/v1/training/templates",
        features: [
          "创建、编辑、复制与删除全局共享的 YOLO 参数模板（涵盖 12 项常用参数与 74 项高级选项）",
          "支持将任意一个模板设为默认模板，打开“新建训练任务”时自动预填",
          "新建训练页支持一键切换模板、查看微调差异、恢复模板值、更新原模板或另存为新模板",
          "支持从历史训练任务详情页一键保存为新模板，并在任务详情中追溯来源模板快照",
        ],
      },
      {
        id: "compute",
        title: "计算资源",
        path: "/training/compute",
        icon: Server,
        description:
          "训练节点自动上报显卡、CPU 与 CUDA 环境，集中查看各节点的资源与实时负载。",
        status: "ready",
        apiPath: "/api/v1/compute",
        features: [
          "训练节点自动注册与心跳，显示在线 / 离线状态",
          "自动识别 GPU、CPU、内存与磁盘，实时显示利用率、显存、温度与功率",
          "检测 PyTorch / CUDA / Ultralytics 环境并运行 YOLO 自检，给出修复建议",
          "平台服务器自身的 CPU、内存与显卡信息",
          "一键重新检测节点环境、删除不再使用的节点",
        ],
      },
    ],
  },
  {
    id: "evaluation",
    title: "模型评估",
    items: [
      {
        id: "evaluations",
        title: "模型评估",
        path: "/evaluation",
        icon: Gauge,
        description:
          "在冻结的数据版本或自由组合的数据集上定量评估模型效果，支持实时阈值重算、曲线与混淆矩阵分析、漏检误检定位与多模型横向对比。",
        status: "ready",
        apiPath: "/api/v1/evaluations",
        features: [
          "支持在项目冻结数据版本（val / test / train 划分）或自由组合的数据集与审图版本上单/批量发起模型评估",
          "发起前实时预览样本总数、OK/NG 构成与模型/GT 类别按名对齐状态",
          "保留完整原始预测框，评估完成后可实时拖动 Conf / IoU 阈值重算 mAP、精确率、召回率、F1、过杀率与漏杀率",
          "交互式 PR / F1 / P / R 曲线与 (N+1)×(N+1) 混淆矩阵，支持一键下钻漏检/误检/误分类样本并可视化叠加检测框",
          "支持 2–6 个评估记录横向对比（含默认/统一阈值、同源逐图差异对比）与离线 HTML / CSV / JSON 报告导出",
        ],
      },
    ],
  },
  {
    id: "models",
    title: "模型管理",
    items: [
      {
        id: "models",
        title: "模型仓库",
        path: "/models",
        icon: Boxes,
        description:
          "按项目保存 YOLO 模型并迭代版本：上传训练好的 .pt 文件，下载时可选 PT 或自动转换的 ONNX。",
        status: "ready",
        apiPath: "/api/v1/models",
        features: [
          "上传 .pt 模型（YOLOv8 / v9 / v10 / 11 / 12 / 26），选择所属项目与 YOLO 版本",
          "每个项目内按 v1、v2… 递增版本号，断点续传，校验文件并识别任务、类别与训练指标",
          "下载 PT，或由训练节点自动转换为 ONNX（输入尺寸、动态尺寸、NMS / 端到端、opset），结果缓存复用",
          "模型详情：训练信息、mAP 等指标、类别列表、SHA256 与转换记录",
          "为平台训练预留：训练任务产出的模型也保存在这里",
        ],
      },
      {
        id: "inference",
        title: "推理测试",
        path: "/models/inference",
        icon: ScanSearch,
        description:
          "上传或粘贴本地图片，调用训练节点热驻留 GPU 实时验证模型仓库中 .pt 权重的实际检测效果。",
        status: "ready",
        apiPath: "/api/v1/inference",
        features: [
          "支持单图与多图批量拖拽上传及 Ctrl+V 剪贴板粘贴，流式逐张推理且不落盘占库",
          "独立热驻留推理通道：不阻塞训练与评估任务，首次加载后单图 <100ms，空闲自动释放显存",
          "支持全 YOLO 任务类型（detect / segment / obb / pose / classify）的高清缩放平移可视化与原图对比",
          "低底噪一次推理 + 0ms 前端实时拖动置信度阈值与类别筛选，高级区支持调节 IoU / imgsz / 双检测头与选卡",
          "按当前阈值即时导出单图标注 PNG / JSON，以及批量 JSON / CSV / 标注图打包 ZIP",
        ],
      },
    ],
  },
  {
    id: "system",
    title: "系统管理",
    items: [
      {
        id: "members",
        title: "成员与权限",
        path: "/system/members",
        icon: Users,
        description: "管理团队成员账号与角色权限。",
        status: "planned",
        features: [
          "成员账号管理",
          "角色与权限：管理员、标注员、算法工程师",
          "操作审计",
        ],
      },
      {
        id: "storage",
        title: "存储管理",
        path: "/system/storage",
        icon: HardDrive,
        description:
          "管理本机与网络存储节点（S3 兼容对象存储 / SMB 共享文件夹 / 本机挂载目录），将数据集与数据版本存放在存储服务器上，仅在训练或审图时按需流式拉取。",
        status: "ready",
        apiPath: "/api/v1/storage",
        features: [
          "配置并一键检测 S3 兼容对象存储（MinIO / RustFS / 云 S3）、SMB 共享文件夹（Windows / NAS）与本机目录存储节点",
          "全局单当前存储节点：切换后新建数据集与数据版本立即写入新节点，历史数据无需停机继续读取与训练",
          "历史数据集与已生成数据版本一键后台迁移到当前存储节点，完整性校验通过后自动释放原节点空间",
          "训练机短期数据集缓存策略：默认训练结束立即删除训练机临时副本，也可按最大版本数与保留时长做 LRU 缓存",
          "查看平台本机系统目录（模型、训练产物、审图、缩略图缓存）的磁盘容量与读写状态",
        ],
      },
      {
        id: "recycle-bin",
        title: "回收站",
        path: "/system/recycle-bin",
        icon: Trash2,
        description:
          "删除的数据集、审图版本、数据版本与模型保留 7 天，期间可以恢复，到期后自动永久删除。",
        status: "ready",
        apiPath: "/api/v1/recycle-bin",
        features: [
          "删除的数据集、审图版本、数据版本与模型（含随项目删除的数据版本与模型）强制保留 7 天",
          "7 天内一键恢复：数据集回到原来的项目与审图任务，数据版本与模型连同项目一起恢复",
          "名称已被占用时换名恢复",
          "到期自动永久删除，不能提前删除",
        ],
      },
      {
        id: "settings",
        title: "系统设置",
        path: "/system/settings",
        icon: Settings,
        description: "平台级的基础配置与默认参数。",
        status: "planned",
        features: ["平台基础配置", "默认训练参数", "视觉大模型 API 配置"],
      },
      {
        id: "guide",
        title: "操作指南",
        path: "/system/guide",
        icon: BookOpen,
        description:
          "按工作流整理的界面操作手册，配合真实截图与交互式编号标注，覆盖全部已上线功能模块。",
        status: "ready",
        features: [
          "覆盖端到端全流程速览与全部 16 个已上线模块的分步界面操作指引",
          "配真实高清界面截图与交互式 ①②③ 编号标注，支持点击放大查看与一键隐藏标注",
          "按工作流分组的章节目录、站内关键词检索与快捷直达对应功能页面",
          "标注工作台与模型审图快捷键速查表、离线审图与训练节点接入指引",
        ],
      },
    ],
  },
]

export const navItems: NavItem[] = navGroups.flatMap((group) => group.items)

export function getNavItem(id: ModuleId): NavItem {
  const item = navItems.find((candidate) => candidate.id === id)
  if (!item) {
    throw new Error(`未知的模块：${id}`)
  }
  return item
}

/** 判断 pathname 是否位于 path 之下（按路径段匹配，"/" 只匹配首页）。 */
function isUnderPath(pathname: string, path: string) {
  if (path === "/") {
    return pathname === "/"
  }
  return pathname === path || pathname.startsWith(`${path}/`)
}

export type ActiveNav = {
  group: NavGroup
  item: NavItem
  /** 当前路径恰好是该导航项本身（而不是它的子页面）。 */
  exact: boolean
}

/**
 * 按“最长前缀”找到当前路径对应的导航项：
 * `/datasets/versions` → 数据版本；`/datasets/123` → 数据集。
 */
export function findActiveNavItem(pathname: string): ActiveNav | undefined {
  const normalized = pathname.replace(/\/+$/, "") || "/"

  let best: ActiveNav | undefined
  for (const group of navGroups) {
    for (const item of group.items) {
      if (
        isUnderPath(normalized, item.path) &&
        (!best || item.path.length > best.item.path.length)
      ) {
        best = { group, item, exact: normalized === item.path }
      }
    }
  }
  return best
}
