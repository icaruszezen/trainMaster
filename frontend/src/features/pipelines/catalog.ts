import {
  Bot,
  Boxes,
  Code2,
  Crosshair,
  Eye,
  Filter,
  Flag,
  Flame,
  FolderTree,
  GitBranch,
  GitMerge,
  Layers,
  Play,
  Radar,
  ScanSearch,
  Scissors,
  Sparkles,
  Workflow,
  Zap,
  type LucideIcon,
} from "lucide-react"

import type {
  NodeSpec,
  PipelineNodeCategory,
  PipelineNodeType,
  PipelinePortType,
  PipelineTemplateCategory,
  PortTypeMeta,
} from "@/features/pipelines/types"
import { DEFAULT_OPENCV_PARAMS } from "@/features/prelabel/components/opencv-templates"

export const PORT_TYPES: PortTypeMeta[] = [
  { type: "image", label: "图片", color: "sky" },
  { type: "image_list", label: "图片集", color: "cyan" },
  { type: "boxes", label: "检测框", color: "amber" },
  { type: "masks", label: "像素掩码", color: "fuchsia" },
  { type: "heatmap", label: "异常热图", color: "orange" },
  { type: "points", label: "目标点位", color: "teal" },
  { type: "verdict", label: "审核结论", color: "violet" },
  { type: "number", label: "数值", color: "emerald" },
  { type: "text", label: "文本", color: "slate" },
  { type: "boolean", label: "布尔值", color: "rose" },
]

export const PORT_TYPE_MAP: Record<PipelinePortType, PortTypeMeta> =
  Object.fromEntries(PORT_TYPES.map((p) => [p.type, p])) as Record<
    PipelinePortType,
    PortTypeMeta
  >

export const PORT_TYPE_BADGE_CLASSES: Record<PipelinePortType, string> = {
  image:
    "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  image_list:
    "border-cyan-500/35 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300",
  boxes:
    "border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  masks:
    "border-fuchsia-500/35 bg-fuchsia-500/10 text-fuchsia-700 dark:text-fuchsia-300",
  heatmap:
    "border-orange-500/35 bg-orange-500/10 text-orange-700 dark:text-orange-300",
  points:
    "border-teal-500/35 bg-teal-500/10 text-teal-700 dark:text-teal-300",
  verdict:
    "border-violet-500/35 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  number:
    "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  text:
    "border-slate-500/35 bg-slate-500/10 text-slate-700 dark:text-slate-300",
  boolean:
    "border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300",
}

export const PORT_TYPE_DOT_CLASSES: Record<PipelinePortType, string> = {
  image: "bg-sky-500",
  image_list: "bg-cyan-500",
  boxes: "bg-amber-500",
  masks: "bg-fuchsia-500",
  heatmap: "bg-orange-500",
  points: "bg-teal-500",
  verdict: "bg-violet-500",
  number: "bg-emerald-500",
  text: "bg-slate-500",
  boolean: "bg-rose-500",
}

export const NODE_CATEGORY_META: Record<
  PipelineNodeCategory,
  { label: string; description: string }
> = {
  io: {
    label: "入口与出口",
    description: "定义整条流水线的外部输入与最终输出",
  },
  ai_model: {
    label: "AI 视觉模型",
    description: "平台内置 11 大预标注与多模态大模型",
  },
  repo_model: {
    label: "模型仓库",
    description: "项目训练或上传的 YOLO 专用模型",
  },
  control: {
    label: "处理与逻辑控制",
    description: "OpenCV 视觉脚本、框过滤、融合与条件分流等编排节点",
  },
}

export const TEMPLATE_CATEGORY_META: Record<
  PipelineTemplateCategory,
  { label: string; badgeClass: string }
> = {
  local: {
    label: "纯本地视觉",
    badgeClass:
      "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  vlm: {
    label: "VLM 复核",
    badgeClass:
      "border-violet-500/35 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  },
  dag: {
    label: "DAG 高级编排",
    badgeClass:
      "border-indigo-500/35 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300",
  },
  custom: {
    label: "自定义",
    badgeClass:
      "border-slate-500/35 bg-slate-500/10 text-slate-700 dark:text-slate-300",
  },
}

export const NODE_ICONS: Record<PipelineNodeType, LucideIcon> = {
  start: Play,
  end: Flag,
  dinov2: Flame,
  dinov3: Flame,
  anomalib: Sparkles,
  musc: Layers,
  llmdet: Radar,
  groundingdino: ScanSearch,
  yoloe26: Zap,
  wevisone: Eye,
  locateanything: Crosshair,
  sam2: Scissors,
  sam3: Scissors,
  vlm: Bot,
  yolo: Boxes,
  opencv: Code2,
  domain_group: FolderTree,
  box_filter: Filter,
  result_merge: GitMerge,
  if_else: GitBranch,
}

export type NodeAccentStyles = {
  headerBg: string
  iconBox: string
  ring: string
  dot: string
  miniFill: string
  miniStroke: string
}

export const NODE_ACCENT_STYLES: Record<string, NodeAccentStyles> = {
  emerald: {
    headerBg: "bg-emerald-500/[0.08] border-b border-emerald-500/20",
    iconBox: "bg-emerald-500 text-white",
    ring: "ring-emerald-500/50 border-emerald-500",
    dot: "bg-emerald-500",
    miniFill: "#10b981",
    miniStroke: "#059669",
  },
  orange: {
    headerBg: "bg-orange-500/[0.08] border-b border-orange-500/20",
    iconBox: "bg-orange-500 text-white",
    ring: "ring-orange-500/50 border-orange-500",
    dot: "bg-orange-500",
    miniFill: "#f97316",
    miniStroke: "#ea580c",
  },
  amber: {
    headerBg: "bg-amber-500/[0.08] border-b border-amber-500/20",
    iconBox: "bg-amber-500 text-white",
    ring: "ring-amber-500/50 border-amber-500",
    dot: "bg-amber-500",
    miniFill: "#f59e0b",
    miniStroke: "#d97706",
  },
  blue: {
    headerBg: "bg-blue-500/[0.08] border-b border-blue-500/20",
    iconBox: "bg-blue-500 text-white",
    ring: "ring-blue-500/50 border-blue-500",
    dot: "bg-blue-500",
    miniFill: "#3b82f6",
    miniStroke: "#2563eb",
  },
  cyan: {
    headerBg: "bg-cyan-500/[0.08] border-b border-cyan-500/20",
    iconBox: "bg-cyan-600 text-white",
    ring: "ring-cyan-500/50 border-cyan-500",
    dot: "bg-cyan-500",
    miniFill: "#06b6d4",
    miniStroke: "#0891b2",
  },
  fuchsia: {
    headerBg: "bg-fuchsia-500/[0.08] border-b border-fuchsia-500/20",
    iconBox: "bg-fuchsia-600 text-white",
    ring: "ring-fuchsia-500/50 border-fuchsia-500",
    dot: "bg-fuchsia-500",
    miniFill: "#d946ef",
    miniStroke: "#c026d3",
  },
  violet: {
    headerBg: "bg-violet-500/[0.08] border-b border-violet-500/20",
    iconBox: "bg-violet-600 text-white",
    ring: "ring-violet-500/50 border-violet-500",
    dot: "bg-violet-500",
    miniFill: "#8b5cf6",
    miniStroke: "#7c3aed",
  },
  indigo: {
    headerBg: "bg-indigo-500/[0.08] border-b border-indigo-500/20",
    iconBox: "bg-indigo-600 text-white",
    ring: "ring-indigo-500/50 border-indigo-500",
    dot: "bg-indigo-500",
    miniFill: "#6366f1",
    miniStroke: "#4f46e5",
  },
  teal: {
    headerBg: "bg-teal-500/[0.08] border-b border-teal-500/20",
    iconBox: "bg-teal-600 text-white",
    ring: "ring-teal-500/50 border-teal-500",
    dot: "bg-teal-500",
    miniFill: "#14b8a6",
    miniStroke: "#0d9488",
  },
  sky: {
    headerBg: "bg-sky-500/[0.08] border-b border-sky-500/20",
    iconBox: "bg-sky-600 text-white",
    ring: "ring-sky-500/50 border-sky-500",
    dot: "bg-sky-500",
    miniFill: "#0ea5e9",
    miniStroke: "#0284c7",
  },
  rose: {
    headerBg: "bg-rose-500/[0.08] border-b border-rose-500/20",
    iconBox: "bg-rose-600 text-white",
    ring: "ring-rose-500/50 border-rose-500",
    dot: "bg-rose-500",
    miniFill: "#f43f5e",
    miniStroke: "#e11d48",
  },
  slate: {
    headerBg: "bg-slate-500/[0.08] border-b border-slate-500/20",
    iconBox: "bg-slate-700 text-white dark:bg-slate-600",
    ring: "ring-slate-500/50 border-slate-500",
    dot: "bg-slate-500",
    miniFill: "#64748b",
    miniStroke: "#475569",
  },
}

export const FALLBACK_NODE_CATALOG: NodeSpec[] = [
  {
    type: "start",
    name: "开始（流水线输入）",
    short_name: "开始",
    category: "io",
    description:
      "定义整条流水线的外部输入参数，默认提供目标图片与常用视觉输入槽位，并支持自定义扩展输入变量。",
    accent_color: "emerald",
    inputs: [],
    output_handles: ["out"],
    outputs: [
      { key: "image", label: "目标图片", type: "image", required: true, default_enabled: true },
      { key: "ok_samples", label: "OK 正样本图集", type: "image_list", default_enabled: false },
      { key: "ok_reference", label: "正常参考图", type: "image", default_enabled: false },
      { key: "input_boxes", label: "已有候选框", type: "boxes", default_enabled: false },
      { key: "prompt", label: "文本提示词", type: "text", default_enabled: false },
    ],
    default_params: {},
  },
  {
    type: "dinov2",
    name: "DINOv2 / SubspaceAD 异常检测",
    short_name: "SubspaceAD",
    category: "ai_model",
    description:
      "支持 SubspaceAD（CVPR 2026 PCA 子空间残差，可选零 OK 批量模式）与传统 Memory Bank，输出异常热力图与候选缺陷框。",
    accent_color: "orange",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "ok_samples", label: "OK 正样本图集", type: "image_list", required: false },
    ],
    outputs: [
      { key: "boxes", label: "候选缺陷框", type: "boxes", default_enabled: true },
      { key: "heatmap", label: "异常热力图", type: "heatmap", default_enabled: true },
      { key: "max_score", label: "最高异常分", type: "number", default_enabled: true },
    ],
    default_params: {
      method: "subspacead",
      backbone: "dinov2_vits14",
      pca_ev: 0.99,
      batch_zero_shot: false,
      max_boxes: 3,
      score_threshold: 0.45,
      min_area: 120,
      min_core_ratio: 0.2,
      default_label: "defect",
    },
  },
  {
    type: "dinov3",
    name: "DINOv3 异常检测",
    short_name: "DINOv3",
    category: "ai_model",
    description:
      "基于 DINOv3 ViT-S/16（lvd1689m，默认保纵横比 letterbox），输出高精度异常热力图与候选缺陷框。",
    accent_color: "orange",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "ok_samples", label: "OK 正样本图集", type: "image_list", required: false },
    ],
    outputs: [
      { key: "boxes", label: "候选缺陷框", type: "boxes", default_enabled: true },
      { key: "heatmap", label: "异常热力图", type: "heatmap", default_enabled: true },
      { key: "max_score", label: "最高异常分", type: "number", default_enabled: true },
    ],
    default_params: {
      method: "memory_bank",
      backbone: "dinov3_vits16",
      resize_mode: "letterbox",
      image_size: 512,
      pca_ev: 0.99,
      batch_zero_shot: false,
      max_boxes: 3,
      score_threshold: 0.45,
      min_area: 120,
      min_core_ratio: 0.2,
      default_label: "defect",
    },
  },
  {
    type: "anomalib",
    name: "Anomalib 工业异常检测",
    short_name: "Anomalib",
    category: "ai_model",
    description:
      "工业级异常检测套件（PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA），输出高精度异常热图与候选缺陷框。",
    accent_color: "amber",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "ok_samples", label: "OK 正样本图集", type: "image_list", required: true },
    ],
    outputs: [
      { key: "boxes", label: "候选缺陷框", type: "boxes", default_enabled: true },
      { key: "heatmap", label: "异常热力图", type: "heatmap", default_enabled: true },
      { key: "max_score", label: "最高异常分", type: "number", default_enabled: true },
    ],
    default_params: {
      algorithm: "patchcore",
      max_boxes: 3,
      score_threshold: 0.5,
      min_area: 120,
      min_core_ratio: 0.2,
      default_label: "defect",
    },
  },
  {
    type: "musc",
    name: "MuSc 零 OK 批量互评异常检测",
    short_name: "MuSc",
    category: "ai_model",
    description:
      "零 OK 样本工业异常检测（LNAMD + MSM + RsCIN），通过无标签批次内图像互评直接输出热图与候选缺陷框，复享 ViT-B/14 权重。",
    accent_color: "rose",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
    ],
    outputs: [
      { key: "boxes", label: "候选缺陷框", type: "boxes", default_enabled: true },
      { key: "heatmap", label: "异常热力图", type: "heatmap", default_enabled: true },
      { key: "max_score", label: "最高异常分", type: "number", default_enabled: true },
    ],
    default_params: {
      batch_size: 16,
      r_list: [1, 3, 5],
      max_boxes: 3,
      score_threshold: 0.45,
      min_area: 120,
      default_label: "defect",
    },
  },
  {
    type: "llmdet",
    name: "LLMDet 开放词表检测",
    short_name: "LLMDet",
    category: "ai_model",
    description:
      "CVPR 2025 Highlight（Apache-2.0），HuggingFace 原生加载的新一代开放词表目标检测器，零样本精度超越 GroundingDINO。",
    accent_color: "sky",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "prompt", label: "动态词表提示", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "检测框列表", type: "boxes", default_enabled: true },
    ],
    default_params: {
      caption: "defect . scratch . dent . stain",
      box_threshold: 0.3,
      text_threshold: 0.25,
      max_boxes: 25,
    },
  },
  {
    type: "groundingdino",
    name: "GroundingDINO 开放词表检测",
    short_name: "GroundingDINO",
    category: "ai_model",
    description:
      "根据英文词表文本提示（如 defect . scratch . dent）进行零样本目标检测，无需 OK 正样本。",
    accent_color: "blue",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "prompt", label: "动态词表提示", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "检测框列表", type: "boxes", default_enabled: true },
    ],
    default_params: {
      caption: "defect . scratch . dent . stain",
      box_threshold: 0.3,
      text_threshold: 0.25,
      max_boxes: 20,
    },
  },
  {
    type: "yoloe26",
    name: "YOLOE-26 实时开放检测+分割",
    short_name: "YOLOE-26",
    category: "ai_model",
    description:
      "Ultralytics 8.4 原生 NMS-Free 实时开放检测与实例分割，支持文本词表、SAVPE 视觉范例框与免提示（Prompt-Free）三模式。",
    accent_color: "emerald",
    is_prelabel_model: true,
    is_local_model: true,
    commercial_restricted: true,
    license_warning: "YOLOE-26 遵循 AGPL-3.0 协议，闭源商用请评估合规或优先选择 LLMDet + SAM 2.1（纯 Apache-2.0）。",
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "视觉范例框（可选）", type: "boxes", required: false },
      { key: "prompt", label: "类别词表", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "检测框列表", type: "boxes", default_enabled: true },
      { key: "masks", label: "实例分割掩码", type: "masks", default_enabled: true },
      { key: "mask_overlay", label: "掩码叠加图", type: "image", default_enabled: false },
    ],
    default_params: {
      prompt_mode: "text",
      classes: ["defect", "scratch", "dent", "stain"],
      conf: 0.25,
      iou: 0.5,
      max_boxes: 30,
      output_masks: true,
    },
  },
  {
    type: "wevisone",
    name: "WeVisOne-VL-4B 全能视觉定位与分割",
    short_name: "WeVisOne-VL",
    category: "ai_model",
    description:
      "腾讯开源 Apache-2.0 统一视觉模型，内置像素解码器，单模型覆盖开放检测、中英文指代、像素分割、抠图、点定位、计数与 OCR。",
    accent_color: "indigo",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "prompt", label: "查询词/描述", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "检测/定位框", type: "boxes", default_enabled: true },
      { key: "masks", label: "像素级掩码", type: "masks", default_enabled: true },
      { key: "points", label: "目标点位", type: "points", default_enabled: false },
    ],
    default_params: {
      task: "detection",
      query: "defect, scratch, dent, stain",
      max_boxes: 30,
      tighten_boxes: true,
      mask_threshold: 0.5,
    },
  },
  {
    type: "locateanything",
    name: "LocateAnything-3B 视觉定位",
    short_name: "LocateAnything",
    category: "ai_model",
    description:
      "NVIDIA 视觉定位大模型，支持并行解码（Hybrid）、开放检测（detect）、指代定位（ground）、点位（point）与文字检测（detect_text）。",
    accent_color: "cyan",
    is_prelabel_model: true,
    is_local_model: true,
    commercial_restricted: true,
    license_warning: "LocateAnything-3B 为非商用许可，仅限实验研究与技术验证。",
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "prompt", label: "定位短语 / 类别", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "定位框列表", type: "boxes", default_enabled: true },
      { key: "points", label: "目标点位", type: "points", default_enabled: false },
    ],
    default_params: {
      mode: "detect",
      generation_mode: "hybrid",
      categories: ["defect", "scratch", "dent"],
      phrase: "",
      threshold: 0.3,
      max_boxes: 30,
    },
  },
  {
    type: "sam2",
    name: "SAM 2.1 像素级分割（Apache-2.0）",
    short_name: "SAM 2.1",
    category: "ai_model",
    description:
      "Meta 纯 Apache-2.0 商用友好分割模型，将上游检测框或点位批量转化为像素级掩码（PNG + COCO RLE）并收紧外接框。",
    accent_color: "teal",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "上游检测框", type: "boxes", required: false },
      { key: "points", label: "上游点位（可选）", type: "points", required: false },
    ],
    outputs: [
      { key: "boxes", label: "精修检测框", type: "boxes", default_enabled: true },
      { key: "masks", label: "像素级掩码", type: "masks", default_enabled: true },
      { key: "mask_overlay", label: "掩码叠加图", type: "image", default_enabled: false },
    ],
    default_params: {
      mask_mode: "largest",
      confidence_threshold: 0.5,
      tighten_boxes: true,
      use_points: true,
      drop_invalid_mask: true,
      split_components: true,
      fallback_to_input_mask: false,
      union_masks: false,
    },
  },
  {
    type: "sam3",
    name: "SAM 3 像素与概念分割",
    short_name: "SAM 3",
    category: "ai_model",
    description:
      "支持基于上游框精修（box）、PCS 文本概念分割（text，无需上游框）、视觉范例（exemplar）与点提示（point），支持无效掩码丢弃、热核兜底与并集拆框。",
    accent_color: "fuchsia",
    is_prelabel_model: true,
    is_local_model: true,
    commercial_restricted: true,
    license_warning: "SAM 3 遵循 Meta SAM License（含商业合规条款），无限制商用可选 SAM 2.1（Apache-2.0）。",
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "上游检测框（box/exemplar 模式必填）", type: "boxes", required: false },
      { key: "points", label: "上游点位（point 模式）", type: "points", required: false },
      { key: "prompt", label: "概念文本提示", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "精修检测框", type: "boxes", default_enabled: true },
      { key: "masks", label: "像素级掩码", type: "masks", default_enabled: true },
      { key: "mask_overlay", label: "掩码叠加图", type: "image", default_enabled: false },
    ],
    default_params: {
      prompt_mode: "box",
      text_prompt: "",
      mask_mode: "largest",
      confidence_threshold: 0.5,
      tighten_boxes: true,
      drop_invalid_mask: true,
      split_components: true,
      fallback_to_input_mask: false,
      union_masks: false,
    },
  },
  {
    type: "vlm",
    name: "VLM 视觉大模型（严格三图审核 / 直接定位）",
    short_name: "VLM 视觉大模型",
    category: "ai_model",
    description:
      "调用 Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V / Claude 等多模态大模型，默认严格三图独立送审（最近 OK 参考 + 绿框全图 + 无扩边原框裁剪）、封闭缺陷表归类、姿态/完整性红字提醒与可选云端兜底。",
    accent_color: "violet",
    is_prelabel_model: true,
    is_local_model: false,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "待审核候选框", type: "boxes", required: false },
      { key: "ok_reference", label: "正常参考图", type: "image", required: false },
      { key: "prompt", label: "附加规则 / 物体背景", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "输出检测框", type: "boxes", default_enabled: true },
      { key: "points", label: "输出目标点位", type: "points", default_enabled: false },
      { key: "verdicts", label: "逐框审核结论", type: "verdict", default_enabled: true },
      { key: "image_verdict", label: "整图 OK/NG 判定", type: "verdict", default_enabled: false },
    ],
    default_params: {
      mode: "review",
      review_protocol: "strict_3img",
      types: ["边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"],
      object_context: "",
      disable_thinking: true,
      cloud_mode: "off",
      cloud_conf_threshold: 0.7,
      votes: 1,
      workers: 4,
      multi_image: false,
      coord_format: "auto",
      detect_prompt: "请定位图中所有表面缺陷、划痕、凹坑、缺口或异物污渍",
      max_boxes: 20,
      hint: "",
      whole_image_mode: false,
      drop_rejected: true,
    },
  },
  {
    type: "yolo",
    name: "YOLO 模型推理",
    short_name: "YOLO 模型",
    category: "repo_model",
    description:
      "引用「模型仓库」中已训练或上传的 Ultralytics YOLO 权重（detect / segment / obb / pose / classify）进行高速推理，支持直接参与智能预标注与漏检分流。",
    accent_color: "indigo",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
    ],
    outputs: [
      { key: "boxes", label: "YOLO 检测框", type: "boxes", default_enabled: true },
      { key: "masks", label: "分割掩码", type: "masks", default_enabled: false },
      { key: "box_count", label: "目标数量", type: "number", default_enabled: true },
      { key: "max_conf", label: "最高置信度", type: "number", default_enabled: true },
    ],
    default_params: {
      conf: 0.25,
      iou: 0.45,
      imgsz: 640,
      max_det: 100,
    },
  },
  {
    type: "opencv",
    name: "OpenCV Python 视觉脚本",
    short_name: "OpenCV",
    category: "control",
    description:
      "在算力节点独立 Python 子进程中运行自定义 Python + OpenCV 代码，标准化输入输出（支持前处理产图、OK 样本同步预处理、ROI/仿射自动坐标还原、传统视觉检出与后处理），内置常用算法模板库。",
    accent_color: "cyan",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true, description: "待处理的输入图像（BGR uint8）" },
      { key: "ok_reference", label: "正常参考图", type: "image", required: false, description: "可选：供模板匹配、图像差分或轮廓对齐使用的正常品参考图" },
      { key: "ok_samples", label: "OK 正样本图集", type: "image_list", required: false, description: "可选：供 setup() 统计背景模板，或与输出 ok_samples 联动对正样本做同步预处理" },
      { key: "boxes", label: "上游检测框", type: "boxes", required: false, description: "可选：接收上游检测框做过滤、裁剪或后处理（未修改时默认透传）" },
      { key: "masks", label: "上游像素掩码", type: "masks", required: false, description: "可选：接收上游二值掩码做形态学精修或连通域拆分" },
      { key: "heatmap", label: "上游异常热图", type: "heatmap", required: false, description: "可选：接收上游原始 float32 异常分数图进行自定义阈值或区域分析" },
      { key: "points", label: "上游目标点位", type: "points", required: false, description: "可选：接收上游目标坐标点" },
      { key: "prompt", label: "文本参数 / 提示词", type: "text", required: false, description: "可选：传入脚本 inputs[\"prompt\"] 的动态文本" },
    ],
    outputs: [
      { key: "image", label: "处理后图片", type: "image", default_enabled: true, description: "OpenCV 处理后的图像，可直接连给下游 AI 模型或后续 OpenCV 节点" },
      { key: "ok_samples", label: "预处理 OK 图集", type: "image_list", default_enabled: false, description: "启用并连给下游异常检测模型时，引擎自动对所有 OK 样本应用同一脚本" },
      { key: "boxes", label: "输出检测框", type: "boxes", default_enabled: true, description: "传统视觉检出或精修后的标准检测框列表" },
      { key: "masks", label: "像素级掩码", type: "masks", default_enabled: false, description: "二值掩码（自动编码为 PNG + COCO RLE，仅返回 masks 时自动推导检测框）" },
      { key: "heatmap", label: "异常热力图", type: "heatmap", default_enabled: false, description: "float32 分数图（自动渲染彩色热图与 TMHM 原始热图）" },
      { key: "points", label: "目标点位", type: "points", default_enabled: false, description: "标准 [[x, y], ...] 目标坐标点列表" },
      { key: "max_score", label: "最高得分", type: "number", default_enabled: true, description: "图像级得分，可供条件分支或排序使用" },
      { key: "box_count", label: "输出框数量", type: "number", default_enabled: true, description: "输出检测框总数，便于接入条件分支" },
    ],
    default_params: DEFAULT_OPENCV_PARAMS,
  },
  {
    type: "domain_group",
    name: "自动工况分组（DomainGroup）",
    short_name: "工况分组",
    category: "ai_model",
    description:
      "按目录、图像尺寸与 DINOv2-S/14 全局视觉特征自动聚类混合工况/多相机子域，为下游分域伪 OK 自举与同域正常对照匹配写入 domain_group 标签。",
    accent_color: "cyan",
    is_prelabel_model: true,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true, description: "待分组的目标图像" },
    ],
    outputs: [
      { key: "image", label: "目标图片（透传）", type: "image", default_enabled: true, description: "原样透传的目标图片，便于串联下游模型" },
      { key: "domain_group", label: "工况子域标签", type: "text", default_enabled: true, description: "自动聚类生成的子域标识（如 NG/camera_4_train__c0）" },
    ],
    default_params: {
      mode: "folder_and_visual",
      folder_key_mode: "full",
      clusters_per_folder: 3,
      max_clusters: 24,
      min_cluster_size: 12,
      size_weight: 0.35,
      image_size: 224,
    },
  },
  {
    type: "box_filter",
    name: "检测框后处理与过滤",
    short_name: "框后处理",
    category: "control",
    description:
      "工业级候选框确定性后处理（NMS 去重、小框包含剔除、面积占比过滤、置信度区间过滤及单图上限截断），支持直接编译进入智能预标注流水线。",
    accent_color: "teal",
    output_handles: ["out"],
    inputs: [
      { key: "boxes", label: "输入检测框", type: "boxes", required: true },
    ],
    outputs: [
      { key: "boxes", label: "保留检测框", type: "boxes", default_enabled: true },
      { key: "rejected_boxes", label: "被滤除框", type: "boxes", default_enabled: false },
      { key: "box_count", label: "保留框数量", type: "number", default_enabled: true },
    ],
    default_params: {
      min_score: 0.0,
      max_score: 1.0,
      min_area: 120,
      min_box_frac: 0.0002,
      max_box_frac: 0.7,
      nms_iou: 0.4,
      contain_thr: 0.85,
      max_boxes: 10,
      include_labels: [],
      exclude_labels: [],
      drop_rejected: true,
    },
  },
  {
    type: "result_merge",
    name: "多路结果合并",
    short_name: "结果合并",
    category: "control",
    description:
      "汇聚多路并行分支的输出框与像素掩码，支持像素级掩码并集（mask_union）/ 交集（mask_intersection）按连通域出框，以及框级 NMS / WBF / 直接拼接，并支持各路独立开关（停用支路自动跳过）。",
    accent_color: "sky",
    output_handles: ["out"],
    accepts_multi_inputs: true,
    multi_input_prefix: "boxes_",
    multi_input_type: "boxes",
    min_multi_inputs: 2,
    inputs: [
      { key: "boxes_1", label: "检测框路 1", type: "boxes", required: true },
      { key: "boxes_2", label: "检测框路 2", type: "boxes", required: true },
    ],
    outputs: [
      { key: "boxes", label: "合并后检测框", type: "boxes", default_enabled: true },
      { key: "masks", label: "汇总像素掩码", type: "masks", default_enabled: true },
      { key: "box_count", label: "合并框数量", type: "number", default_enabled: true },
    ],
    default_params: {
      strategy: "mask_union",
      iou_threshold: 0.5,
      label_conflict: "highest_score",
      min_area: 40,
      default_label: "defect",
      enabled_inputs: {},
      branch_labels: {},
    },
  },
  {
    type: "if_else",
    name: "条件分支（IF / ELSE）",
    short_name: "条件分支",
    category: "control",
    description:
      "基于上游数值（如异常分、框数）、检测框是否为空或审核结论进行条件判断，按 IF / ELSE 路由到不同下游分支。",
    accent_color: "rose",
    output_handles: ["true", "false"],
    inputs: [],
    outputs: [
      { key: "matched", label: "分支命中结果", type: "boolean", default_enabled: true },
    ],
    default_params: {
      logical_operator: "and",
      conditions: [
        {
          id: "cond_1",
          source_node_id: "",
          source_output: "",
          operator: "gt",
          value: "0",
        },
      ],
    },
  },
  {
    type: "end",
    name: "结束（流水线输出）",
    short_name: "结束",
    category: "io",
    description:
      "声明流水线的最终产出字段，可从任意可达上游节点的已启用输出中挑选映射并自定义输出名称；支持多个结束节点分别承接不同分支。",
    accent_color: "slate",
    inputs: [],
    output_handles: [],
    outputs: [
      { key: "final_boxes", label: "最终检测框", type: "boxes", default_enabled: true },
    ],
    default_params: {
      sink_mode: "review_task",
    },
  },
]

export const NODE_SPEC_MAP: Record<PipelineNodeType, NodeSpec> =
  Object.fromEntries(FALLBACK_NODE_CATALOG.map((s) => [s.type, s])) as Record<
    PipelineNodeType,
    NodeSpec
  >

const UNKNOWN_NODE_SPEC: NodeSpec = {
  type: "start",
  name: "未知节点",
  short_name: "未知节点",
  category: "control",
  description: "未识别的节点类型",
  accent_color: "slate",
  inputs: [],
  outputs: [],
  output_handles: ["out"],
  default_params: {},
}

export function findNodeSpec(
  type: string,
  catalog?: NodeSpec[]
): NodeSpec | undefined {
  const fromCatalog = catalog?.find((s) => s.type === type)
  if (fromCatalog) return fromCatalog
  return (NODE_SPEC_MAP as Record<string, NodeSpec | undefined>)[type]
}

export function getNodeSpec(
  type: PipelineNodeType,
  catalog?: NodeSpec[]
): NodeSpec {
  return (
    findNodeSpec(type, catalog) ?? {
      ...UNKNOWN_NODE_SPEC,
      type,
      name: String(type || "未知节点"),
      short_name: String(type || "未知节点"),
    }
  )
}

export function getNodeIcon(type: PipelineNodeType): LucideIcon {
  return (NODE_ICONS as Record<string, LucideIcon | undefined>)[type] ?? Workflow
}

export function getNodeAccent(
  type: PipelineNodeType,
  catalog?: NodeSpec[]
): NodeAccentStyles {
  const spec = getNodeSpec(type, catalog)
  return NODE_ACCENT_STYLES[spec.accent_color] ?? NODE_ACCENT_STYLES.slate
}

export const VALID_PORT_TYPES = new Set<string>(PORT_TYPES.map((p) => p.type))

export function isPrimitivePortType(t: string): boolean {
  return t === "text" || t === "number" || t === "boolean"
}

export function normalizeDeviceSpecifier(raw: string): string | null {
  const s = raw.trim().toLowerCase()
  if (s === "") return ""
  if (s === "cpu") return "cpu"
  if (/^\d+$/.test(s)) {
    const idx = Number(s)
    return idx >= 0 && idx <= 64 ? `cuda:${idx}` : null
  }
  const m = /^cuda:(\d+)$/.exec(s)
  if (m) {
    const idx = Number(m[1])
    return idx >= 0 && idx <= 64 ? `cuda:${idx}` : null
  }
  return null
}

export function compareMultiInputKeys(
  a: string,
  b: string,
  prefix = "boxes_"
): number {
  const sa = a.startsWith(prefix) ? a.slice(prefix.length) : a
  const sb = b.startsWith(prefix) ? b.slice(prefix.length) : b
  if (/^\d+$/.test(sa) && /^\d+$/.test(sb)) {
    const diff = Number(sa) - Number(sb)
    if (diff !== 0) return diff
  }
  return a.localeCompare(b)
}

export function nextMultiInputKey(
  existingKeys: string[],
  prefix = "boxes_"
): string {
  const used = new Set(existingKeys)
  for (let i = 1; i < 1000; i++) {
    const cand = `${prefix}${i}`
    if (!used.has(cand)) return cand
  }
  return `${prefix}${existingKeys.length + 1}`
}

export const CONDITION_OPERATORS: { value: string; label: string; needsValue: boolean }[] = [
  { value: "gt", label: "大于 (>)", needsValue: true },
  { value: "gte", label: "大于等于 (≥)", needsValue: true },
  { value: "lt", label: "小于 (<)", needsValue: true },
  { value: "lte", label: "小于等于 (≤)", needsValue: true },
  { value: "eq", label: "等于 (==)", needsValue: true },
  { value: "neq", label: "不等于 (!=)", needsValue: true },
  { value: "contains", label: "包含 (contains)", needsValue: true },
  { value: "not_empty", label: "非空 (not empty)", needsValue: false },
  { value: "is_empty", label: "为空 (empty)", needsValue: false },
  { value: "is_true", label: "为真 (true)", needsValue: false },
  { value: "is_false", label: "为假 (false)", needsValue: false },
]

export function isNumericConditionOperator(op: string): boolean {
  return op === "gt" || op === "gte" || op === "lt" || op === "lte"
}

export function isBooleanConditionOperator(op: string): boolean {
  return op === "is_true" || op === "is_false"
}

export function conditionOperatorNeedsValue(op: string): boolean {
  return (
    op === "gt" ||
    op === "gte" ||
    op === "lt" ||
    op === "lte" ||
    op === "eq" ||
    op === "neq" ||
    op === "contains"
  )
}

export function defaultOperatorForPortType(
  portType: PipelinePortType
): { operator: string; value: string } {
  if (portType === "number") return { operator: "gt", value: "0" }
  if (portType === "boolean") return { operator: "is_true", value: "" }
  return { operator: "not_empty", value: "" }
}
