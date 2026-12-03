import {
  Bot,
  Boxes,
  Crosshair,
  Filter,
  Flag,
  Flame,
  GitBranch,
  GitMerge,
  Play,
  ScanSearch,
  Scissors,
  Sparkles,
  Workflow,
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
    description: "平台内置 6 大预标注与多模态大模型",
  },
  repo_model: {
    label: "模型仓库",
    description: "项目训练或上传的 YOLO 专用模型",
  },
  control: {
    label: "处理与逻辑控制",
    description: "过滤、融合与条件分流等编排节点",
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
  anomalib: Sparkles,
  groundingdino: ScanSearch,
  locateanything: Crosshair,
  sam3: Scissors,
  vlm: Bot,
  yolo: Boxes,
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
    name: "DINOv2 特征记忆库",
    short_name: "DINOv2",
    category: "ai_model",
    description:
      "使用正常品 OK 正样本构建 ViT-S/14 patch 特征记忆库，计算异常热力图并提取候选缺陷框。",
    accent_color: "orange",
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
      max_boxes: 3,
      score_threshold: 0.45,
      min_area: 120,
      default_label: "defect",
    },
  },
  {
    type: "anomalib",
    name: "Anomalib 工业异常检测",
    short_name: "Anomalib",
    category: "ai_model",
    description:
      "工业级异常检测套件（PatchCore / AnomalyDINO / CFA），以 OK 样本建库并输出高精度热图与候选缺陷框。",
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
      default_label: "defect",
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
    type: "locateanything",
    name: "LocateAnything-3B 视觉定位",
    short_name: "LocateAnything",
    category: "ai_model",
    description:
      "NVIDIA 视觉定位大模型，支持开放检测（detect）、短语指代定位（ground）与点位定位（point）。",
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
      categories: ["defect", "scratch", "dent"],
      phrase: "",
      threshold: 0.3,
      max_boxes: 30,
    },
  },
  {
    type: "sam3",
    name: "SAM 3 像素级分割",
    short_name: "SAM 3",
    category: "ai_model",
    description:
      "基于上游检测框生成像素级掩码（PNG + COCO RLE），并可选以 Mask 外接矩形收紧目标框。",
    accent_color: "fuchsia",
    is_prelabel_model: true,
    is_local_model: true,
    commercial_restricted: true,
    license_warning: "SAM 3 遵循 SAM License（商用受限），请确保用于合规场景。",
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "上游检测框", type: "boxes", required: true },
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
    },
  },
  {
    type: "vlm",
    name: "VLM 视觉大模型审核",
    short_name: "VLM 审核",
    category: "ai_model",
    description:
      "调用 OpenAI 兼容或 Anthropic 多模态大模型，结合正常参考图与多次投票判定真假缺陷、归类并给出文字依据。",
    accent_color: "violet",
    is_prelabel_model: true,
    is_local_model: false,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
      { key: "boxes", label: "待审核候选框", type: "boxes", required: false },
      { key: "ok_reference", label: "正常参考图", type: "image", required: false },
      { key: "prompt", label: "附加判定规则", type: "text", required: false },
    ],
    outputs: [
      { key: "boxes", label: "审核后检测框", type: "boxes", default_enabled: true },
      { key: "verdicts", label: "逐框审核结论", type: "verdict", default_enabled: true },
      { key: "image_verdict", label: "整图 OK/NG 判定", type: "verdict", default_enabled: false },
    ],
    default_params: {
      votes: 2,
      workers: 4,
      hint: "正常边缘应完整光滑；边缘缺口、裂纹、划痕、凹坑、明显污渍算缺陷，正常反光和均匀纹理不算缺陷。",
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
      "引用「模型仓库」中已训练或上传的 Ultralytics YOLO 权重（detect / segment / obb / pose / classify）进行高速推理。",
    accent_color: "indigo",
    is_prelabel_model: false,
    is_local_model: true,
    output_handles: ["out"],
    inputs: [
      { key: "image", label: "目标图片", type: "image", required: true },
    ],
    outputs: [
      { key: "boxes", label: "YOLO 检测框", type: "boxes", default_enabled: true },
      { key: "masks", label: "分割掩码", type: "masks", default_enabled: false },
      { key: "box_count", label: "目标数量", type: "number", default_enabled: true },
    ],
    default_params: {
      conf: 0.25,
      iou: 0.45,
      imgsz: 640,
      max_det: 100,
    },
  },
  {
    type: "box_filter",
    name: "检测框过滤",
    short_name: "框过滤",
    category: "control",
    description:
      "按置信度区间、面积阈值、类别白名单/黑名单以及 VLM 拒绝状态对上游检测框进行过滤与裁剪。",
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
      min_score: 0.3,
      max_score: 1.0,
      min_area: 0,
      max_boxes: 50,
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
      "汇聚多路并行检测节点的输出框，支持直接拼接、NMS 去重或 WBF 加权框融合，输出统一候选框集合。",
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
      { key: "box_count", label: "合并框数量", type: "number", default_enabled: true },
    ],
    default_params: {
      strategy: "nms",
      iou_threshold: 0.5,
      label_conflict: "highest_score",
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
