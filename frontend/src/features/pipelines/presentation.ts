import { useCallback, useEffect, useState } from "react"
import {
  Crosshair,
  Flame,
  GitBranch,
  Zap,
  type LucideIcon,
} from "lucide-react"

import { getNodeSpec } from "@/features/pipelines/catalog"
import type {
  NodeSpec,
  PipelineNode,
  PipelineNodeType,
  PipelineTemplate,
} from "@/features/pipelines/types"

export type PipelineScenarioKey =
  | "yolo_triage"
  | "ok_anomaly"
  | "zero_ok"
  | "dag_demo"

export type PipelineViewMode = "cards" | "list"

export type ScenarioMeta = {
  key: PipelineScenarioKey
  label: string
  shortLabel: string
  description: string
  icon: LucideIcon
  /** Solid top/left accent stripe class. */
  stripeClass: string
  /** Soft tinted surface for headers / spotlight accents. */
  softBgClass: string
  /** Icon container styling. */
  iconBoxClass: string
  /** Scenario tag badge styling. */
  badgeClass: string
  /** Active filter pill styling. */
  pillActiveClass: string
  /** Hover border styling on cards. */
  cardHoverClass: string
  /** Selected ring styling (e.g. in prelabel selector). */
  selectedCardClass: string
}

export const PIPELINE_SCENARIO_ORDER: PipelineScenarioKey[] = [
  "yolo_triage",
  "ok_anomaly",
  "zero_ok",
  "dag_demo",
]

export const PIPELINE_SCENARIOS: Record<PipelineScenarioKey, ScenarioMeta> = {
  yolo_triage: {
    key: "yolo_triage",
    label: "已有 YOLO · 漏检挖掘与审图",
    shortLabel: "已有 YOLO 挖漏检",
    description:
      "已有项目 YOLO 模型时使用：低阈值初检配合分域、条件分流与异常检测/VLM 挖掘漏检，大幅压缩人工审图量。",
    icon: Crosshair,
    stripeClass: "bg-indigo-500",
    softBgClass: "bg-indigo-500/[0.06] dark:bg-indigo-500/[0.12]",
    iconBoxClass:
      "bg-indigo-500/12 text-indigo-600 ring-1 ring-indigo-500/25 dark:bg-indigo-500/20 dark:text-indigo-300",
    badgeClass:
      "border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300",
    pillActiveClass:
      "border-indigo-500/50 bg-indigo-500/12 text-indigo-700 dark:text-indigo-200",
    cardHoverClass: "hover:border-indigo-500/45",
    selectedCardClass:
      "border-indigo-500 bg-indigo-500/[0.05] ring-1 ring-indigo-500",
  },
  ok_anomaly: {
    key: "ok_anomaly",
    label: "有 OK 图 · 异常检测与精标",
    shortLabel: "有 OK 图异常检测",
    description:
      "手头有正常品 OK 样图时使用：由 Anomalib / DINOv2 建库检出未知缺陷热图，再叠加 SAM 分割与 VLM 复核。",
    icon: Flame,
    stripeClass: "bg-amber-500",
    softBgClass: "bg-amber-500/[0.06] dark:bg-amber-500/[0.12]",
    iconBoxClass:
      "bg-amber-500/12 text-amber-700 ring-1 ring-amber-500/25 dark:bg-amber-500/20 dark:text-amber-300",
    badgeClass:
      "border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-300",
    pillActiveClass:
      "border-amber-500/50 bg-amber-500/12 text-amber-800 dark:text-amber-200",
    cardHoverClass: "hover:border-amber-500/45",
    selectedCardClass:
      "border-amber-500 bg-amber-500/[0.05] ring-1 ring-amber-500",
  },
  zero_ok: {
    key: "zero_ok",
    label: "无需 OK 图 · 零样本与直接定位",
    shortLabel: "无 OK 图零样本",
    description:
      "无需提前收集正常样本：使用 MuSc 批量互评、开放词表检测或 VLM 中文指令直接框出并分割缺陷。",
    icon: Zap,
    stripeClass: "bg-cyan-500",
    softBgClass: "bg-cyan-500/[0.06] dark:bg-cyan-500/[0.12]",
    iconBoxClass:
      "bg-cyan-500/12 text-cyan-700 ring-1 ring-cyan-500/25 dark:bg-cyan-500/20 dark:text-cyan-300",
    badgeClass:
      "border-cyan-500/35 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300",
    pillActiveClass:
      "border-cyan-500/50 bg-cyan-500/12 text-cyan-800 dark:text-cyan-200",
    cardHoverClass: "hover:border-cyan-500/45",
    selectedCardClass:
      "border-cyan-500 bg-cyan-500/[0.05] ring-1 ring-cyan-500",
  },
  dag_demo: {
    key: "dag_demo",
    label: "DAG 高级编排示例",
    shortLabel: "DAG 编排示例",
    description:
      "展示多路并行融合、IF/ELSE 条件分支与多结束节点的高级画布结构，适合作为定制复杂流水线的参考起点。",
    icon: GitBranch,
    stripeClass: "bg-slate-500",
    softBgClass: "bg-slate-500/[0.06] dark:bg-slate-500/[0.12]",
    iconBoxClass:
      "bg-slate-500/12 text-slate-700 ring-1 ring-slate-500/25 dark:bg-slate-500/20 dark:text-slate-300",
    badgeClass:
      "border-slate-500/35 bg-slate-500/10 text-slate-700 dark:text-slate-300",
    pillActiveClass:
      "border-slate-500/50 bg-slate-500/12 text-slate-800 dark:text-slate-200",
    cardHoverClass: "hover:border-slate-500/45",
    selectedCardClass:
      "border-slate-500 bg-slate-500/[0.05] ring-1 ring-slate-500",
  },
}

export type FlowStepPill = {
  label: string
  accent: string
  kind: "model" | "parallel" | "branch" | "control"
}

export type SpecChipTone =
  | "indigo"
  | "amber"
  | "cyan"
  | "violet"
  | "emerald"
  | "fuchsia"
  | "orange"
  | "sky"
  | "slate"

export type PipelineSpecChip = {
  label: string
  tone: SpecChipTone
}

export const SPEC_CHIP_TONE_CLASSES: Record<SpecChipTone, string> = {
  indigo:
    "border-indigo-500/25 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300",
  amber:
    "border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-300",
  cyan: "border-cyan-500/30 bg-cyan-500/10 text-cyan-800 dark:text-cyan-300",
  violet:
    "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  emerald:
    "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  fuchsia:
    "border-fuchsia-500/25 bg-fuchsia-500/10 text-fuchsia-700 dark:text-fuchsia-300",
  orange:
    "border-orange-500/25 bg-orange-500/10 text-orange-700 dark:text-orange-300",
  sky: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  slate: "border-border bg-muted/60 text-muted-foreground",
}

type BuiltinPresentationSpec = {
  scenario: PipelineScenarioKey
  shortTitle: string
  tagline: string
  spotlightRank?: number
  spotlightBadge?: string
  stepSummary?: FlowStepPill[]
}

/**
 * Curated display metadata for built-in templates keyed by backend `builtin_key`.
 * Database names remain untouched for backwards compatibility with jobs & tests.
 */
export const BUILTIN_PRESENTATION: Record<string, BuiltinPresentationSpec> = {
  builtin_industrial_autolabel_3branch_py: {
    scenario: "ok_anomaly",
    spotlightRank: 1,
    spotlightBadge: "有 OK 图 · 高精度首选",
    shortTitle: "工业缺陷三路并行智能标注",
    tagline:
      "Anomalib 热图分叉 SAM 3 / 热核 / 阈值三路掩码汇总，再由 VLM 严格三图闭集打标。",
    stepSummary: [
      { label: "Python 前处理", accent: "cyan", kind: "control" },
      { label: "Anomalib", accent: "amber", kind: "model" },
      { label: "3 路并行汇总", accent: "sky", kind: "parallel" },
      { label: "框过滤", accent: "teal", kind: "control" },
      { label: "VLM 三图审核", accent: "violet", kind: "model" },
    ],
  },
  builtin_yolo_leak_triage_blued_plane: {
    scenario: "yolo_triage",
    shortTitle: "YOLO 发蓝正面专版漏检挖掘（仿射矫正）",
    tagline:
      "分文件夹未裁剪 ROI + 桶 A 0.75 保守门控 + 进 DINOv2 前仿射摆正与逆矩阵还原 + 双模态背景后滤。",
    stepSummary: [
      { label: "未裁剪 ROI", accent: "cyan", kind: "control" },
      { label: "64 簇分域", accent: "cyan", kind: "model" },
      { label: "YOLO 0.75 门控", accent: "indigo", kind: "branch" },
      { label: "仿射摆正→DINOv2", accent: "orange", kind: "model" },
      { label: "VLM 复核", accent: "violet", kind: "model" },
    ],
  },
  builtin_yolo_leak_triage_plane: {
    scenario: "yolo_triage",
    spotlightRank: 2,
    spotlightBadge: "已有 YOLO · 平面/长侧极速",
    shortTitle: "YOLO 平面/长侧多模态极速漏检挖掘",
    tagline:
      "黑帧拦截 + cam8 ROI 裁剪 + 64 簇分域 + 0.65 高置信放行，仅疑难样本送 VLM（不删框）。",
    stepSummary: [
      { label: "前处理 / ROI", accent: "cyan", kind: "control" },
      { label: "64 簇分域", accent: "cyan", kind: "model" },
      { label: "YOLO 三桶门控", accent: "indigo", kind: "branch" },
      { label: "DINOv2 补漏", accent: "orange", kind: "model" },
      { label: "VLM 复核", accent: "violet", kind: "model" },
    ],
  },
  builtin_yolo_leak_triage: {
    scenario: "yolo_triage",
    spotlightRank: 3,
    spotlightBadge: "已有 YOLO · 通用漏检挖掘",
    shortTitle: "YOLO 通用漏检挖掘与五桶分层审图",
    tagline:
      "面向少 OK + 多工况混合数据：自动工况分组 → YOLO 三桶分流 → 伪 OK 自举 DINOv2 → VLM。",
    stepSummary: [
      { label: "工况分组", accent: "cyan", kind: "model" },
      { label: "YOLO 三桶分流", accent: "indigo", kind: "branch" },
      { label: "伪 OK 自举 DINOv2", accent: "orange", kind: "model" },
      { label: "OpenCV 过滤", accent: "cyan", kind: "control" },
      { label: "VLM 三图复核", accent: "violet", kind: "model" },
    ],
  },
  builtin_musc_zero_ok: {
    scenario: "zero_ok",
    spotlightRank: 4,
    spotlightBadge: "无 OK 图 · 零样本首选",
    shortTitle: "MuSc 零 OK 样本批量互评检测",
    tagline:
      "MIT 商用许可，完全无需挑选 OK 正样本，靠批次图像互评直接输出异常热力图与缺陷框。",
    stepSummary: [{ label: "MuSc 零 OK 互评", accent: "rose", kind: "model" }],
  },
  builtin_industrial_autolabel_full: {
    scenario: "ok_anomaly",
    shortTitle: "Anomalib + SAM 3 + VLM 完整精标",
    tagline:
      "经典单路全流程：PatchCore OK 建库 → SAM 3 像素拆框 → 框过滤 → VLM 严格三图审核。",
  },
  builtin_dinov2_fast_autolabel: {
    scenario: "ok_anomaly",
    shortTitle: "DINOv2 热核快速异常预标注",
    tagline:
      "低显存高频迭代优选：DINOv2 热核收缩直出框与掩码（免 SAM），经后处理送 VLM 审核。",
  },
  builtin_dinov2_vlm_sam3: {
    scenario: "ok_anomaly",
    shortTitle: "三段式闭环（DINOv2 → VLM → SAM 3）",
    tagline:
      "先由 VLM 过滤误报并归类，再把保留框交给 SAM 3 像素精修，节省无效分割开销。",
  },
  builtin_dinov2_local: {
    scenario: "ok_anomaly",
    shortTitle: "DINOv2 纯本地异常检测",
    tagline:
      "最轻量的纯本地基线方案：无需 VLM，仅用 OK 正样本快速输出热力图与候选缺陷框。",
  },
  builtin_anomalib_sam3: {
    scenario: "ok_anomaly",
    shortTitle: "Anomalib + SAM 3 纯本地分割",
    tagline:
      "不依赖大模型的本地像素分割流程：PatchCore 定位异常区域后由 SAM 3 生成掩码并收紧框。",
  },
  builtin_vlm_direct_sam2: {
    scenario: "zero_ok",
    shortTitle: "VLM 中文直接定位 + SAM 2.1 精修",
    tagline:
      "无需上游检测器与 OK 图：用中文自然语言指令让多模态大模型直接找缺陷，再由 SAM 2.1 抠掩码。",
  },
  builtin_llmdet_sam2_apache: {
    scenario: "zero_ok",
    shortTitle: "LLMDet + SAM 2.1 纯商用开放检测",
    tagline:
      "全链路 Apache-2.0 商用无限制：LLMDet 开放词表高召回检出 + SAM 2.1 批量生成掩码。",
  },
  builtin_wevisone_allinone: {
    scenario: "zero_ok",
    shortTitle: "WeVisOne-VL 一步语言检测与分割",
    tagline:
      "腾讯 Apache-2.0 统一视觉模型，内置像素解码器，单步同时输出检测框与掩码，免接 SAM。",
  },
  builtin_yoloe26_realtime: {
    scenario: "zero_ok",
    shortTitle: "YOLOE-26 实时开放检测与分割",
    tagline:
      "单步毫秒级实时检测与实例分割，支持文本词表、视觉范例框与免提示全扫描三模式。",
  },
  builtin_groundingdino_local: {
    scenario: "zero_ok",
    shortTitle: "GroundingDINO 开放词表检测",
    tagline:
      "经典纯本地零样本检测，按英文缺陷词表（scratch / dent / stain 等）直接出框。",
  },
  builtin_open_vocab_vlm: {
    scenario: "zero_ok",
    shortTitle: "GroundingDINO + VLM 复核归类",
    tagline:
      "词表零样本初检叠加 VLM 审核剔除误报与精细命名，适合已知缺陷名但无 OK 图的场景。",
  },
  builtin_parallel_ensemble_dag: {
    scenario: "dag_demo",
    shortTitle: "双路并行初检 + NMS 融合",
    tagline:
      "DINOv2（未知异常）与 GroundingDINO（已知词表）并行检出，经 NMS 融合过滤后再交 VLM 复核。",
    stepSummary: [
      { label: "2 路并行（DINOv2 + GDINO）", accent: "sky", kind: "parallel" },
      { label: "NMS 合并", accent: "sky", kind: "control" },
      { label: "框过滤", accent: "teal", kind: "control" },
      { label: "VLM 复核", accent: "violet", kind: "model" },
    ],
  },
  builtin_yolo_branch_dag: {
    scenario: "dag_demo",
    shortTitle: "YOLO 初检 + IF/ELSE 条件分流",
    tagline:
      "演示条件分支与多结束节点：YOLO 初检有框走 VLM + SAM 3 精修，无框直接放行结束。",
    stepSummary: [
      { label: "YOLO 初检", accent: "indigo", kind: "model" },
      { label: "IF / ELSE 分流", accent: "rose", kind: "branch" },
      { label: "VLM + SAM 3 / 放行", accent: "violet", kind: "model" },
    ],
  },
}

/**
 * Splits overly verbose pipeline names like "主标题（很长的步骤说明）" into a
 * readable primary title and optional parenthetical subtitle.
 */
export function parseTemplateDisplayTitle(rawName: string): {
  title: string
  subtitle?: string
} {
  const trimmed = rawName.trim()
  if (trimmed.length <= 22) {
    return { title: trimmed }
  }
  const fullWidthMatch = trimmed.match(/^(.+?)\s*（(.+)）$/)
  if (fullWidthMatch && fullWidthMatch[1].trim().length >= 4) {
    return {
      title: fullWidthMatch[1].trim(),
      subtitle: fullWidthMatch[2].trim(),
    }
  }
  const asciiMatch = trimmed.match(/^(.+?)\s*\((.+)\)$/)
  if (asciiMatch && asciiMatch[1].trim().length >= 4) {
    return {
      title: asciiMatch[1].trim(),
      subtitle: asciiMatch[2].trim(),
    }
  }
  return { title: trimmed }
}

export function getTemplateScenario(tpl: PipelineTemplate): PipelineScenarioKey {
  if (tpl.builtin_key && BUILTIN_PRESENTATION[tpl.builtin_key]) {
    return BUILTIN_PRESENTATION[tpl.builtin_key].scenario
  }

  const nodeTypes = new Set(tpl.graph.nodes.map((n) => n.type))
  const modelKeys = new Set(tpl.model_keys ?? [])

  if (!tpl.prelabel_compatible) {
    if (nodeTypes.has("if_else") || tpl.category === "dag") {
      return "dag_demo"
    }
  }

  if (nodeTypes.has("yolo") || modelKeys.has("yolo")) {
    return "yolo_triage"
  }

  if (
    tpl.validation?.prelabel?.needs_ok_samples ||
    nodeTypes.has("anomalib") ||
    nodeTypes.has("dinov2") ||
    nodeTypes.has("dinov3") ||
    modelKeys.has("anomalib") ||
    modelKeys.has("dinov2") ||
    modelKeys.has("dinov3")
  ) {
    return "ok_anomaly"
  }

  if (tpl.category === "dag") {
    return "dag_demo"
  }

  return "zero_ok"
}

export function isSpotlightTemplate(tpl: PipelineTemplate): boolean {
  return Boolean(
    tpl.builtin_key && BUILTIN_PRESENTATION[tpl.builtin_key]?.spotlightRank
  )
}

export function getSpotlightRank(tpl: PipelineTemplate): number {
  if (!tpl.builtin_key) return 999
  return BUILTIN_PRESENTATION[tpl.builtin_key]?.spotlightRank ?? 999
}

export function getSpotlightBadge(tpl: PipelineTemplate): string | undefined {
  if (!tpl.builtin_key) return undefined
  return BUILTIN_PRESENTATION[tpl.builtin_key]?.spotlightBadge
}

export function getTemplateDisplayInfo(tpl: PipelineTemplate): {
  title: string
  tagline: string
  rawName: string
  scenario: PipelineScenarioKey
  scenarioMeta: ScenarioMeta
  spotlightRank?: number
  spotlightBadge?: string
} {
  const scenario = getTemplateScenario(tpl)
  const scenarioMeta = PIPELINE_SCENARIOS[scenario]
  const curated = tpl.builtin_key
    ? BUILTIN_PRESENTATION[tpl.builtin_key]
    : undefined

  if (curated) {
    return {
      title: curated.shortTitle,
      tagline: curated.tagline,
      rawName: tpl.name,
      scenario,
      scenarioMeta,
      spotlightRank: curated.spotlightRank,
      spotlightBadge: curated.spotlightBadge,
    }
  }

  const parsed = parseTemplateDisplayTitle(tpl.name)
  const fallbackTagline =
    tpl.description?.trim() || parsed.subtitle || "自定义可视化 AI 流水线模板"

  return {
    title: parsed.title,
    tagline: fallbackTagline,
    rawName: tpl.name,
    scenario,
    scenarioMeta,
  }
}

/**
 * Extracts a concise, human-readable step-flow pill chain from any pipeline template.
 * Collapses multi-branch fan-in merges into explicit "N 路并行" pills instead of dumping
 * 10+ unreadable nodes.
 */
export function buildTemplateFlowSteps(
  tpl: PipelineTemplate,
  catalog?: NodeSpec[]
): FlowStepPill[] {
  const curated = tpl.builtin_key
    ? BUILTIN_PRESENTATION[tpl.builtin_key]?.stepSummary
    : undefined
  if (curated && curated.length > 0) {
    return curated
  }

  const nodes = tpl.graph.nodes ?? []
  const edges = tpl.graph.edges ?? []
  const nodeMap = new Map<string, PipelineNode>(nodes.map((n) => [n.id, n]))

  const orderIds =
    tpl.validation?.topological_order?.length > 0
      ? tpl.validation.topological_order
      : [...nodes]
          .sort((a, b) => a.position.x - b.position.x)
          .map((n) => n.id)

  const orderedNodes = orderIds
    .map((id) => nodeMap.get(id))
    .filter((n): n is PipelineNode => Boolean(n && n.type !== "start" && n.type !== "end"))

  if (orderedNodes.length === 0) {
    return []
  }

  // Detect parallel branches feeding into a result_merge node.
  const incomingByNode = new Map<string, string[]>()
  for (const e of edges) {
    const arr = incomingByNode.get(e.target) ?? []
    arr.push(e.source)
    incomingByNode.set(e.target, arr)
  }

  const collapsedParallelNodes = new Set<string>()
  const mergeBranchCount = new Map<string, number>()

  for (const n of orderedNodes) {
    if (n.type !== "result_merge") continue
    const sources = (incomingByNode.get(n.id) ?? []).filter((sid) => {
      const sn = nodeMap.get(sid)
      return sn && sn.type !== "start"
    })
    if (sources.length >= 2) {
      mergeBranchCount.set(n.id, sources.length)
      // Collapse direct branch producers when graph is dense (> 5 processing nodes).
      if (orderedNodes.length > 5) {
        for (const sid of sources) {
          collapsedParallelNodes.add(sid)
        }
      }
    }
  }

  const pills: FlowStepPill[] = []
  for (const n of orderedNodes) {
    if (collapsedParallelNodes.has(n.id)) continue
    const spec = getNodeSpec(n.type as PipelineNodeType, catalog)
    if (n.type === "result_merge") {
      const count = mergeBranchCount.get(n.id)
      pills.push({
        label: count ? `${count} 路并行汇总` : "结果合并",
        accent: spec.accent_color || "sky",
        kind: "parallel",
      })
      continue
    }
    if (n.type === "if_else") {
      pills.push({
        label: "条件分流",
        accent: spec.accent_color || "rose",
        kind: "branch",
      })
      continue
    }
    pills.push({
      label: spec.short_name,
      accent: spec.accent_color || "slate",
      kind: spec.category === "control" ? "control" : "model",
    })
  }

  return pills
}

/**
 * Extracts high-signal differentiating capability chips for a pipeline template.
 * Intentionally omits noisy repetitive chips like "校验通过".
 */
export function extractTemplateSpecChips(
  tpl: PipelineTemplate
): PipelineSpecChip[] {
  const chips: PipelineSpecChip[] = []
  const nodes = tpl.graph.nodes ?? []
  const nodeTypes = new Set(nodes.map((n) => n.type))
  const compiled = tpl.validation?.prelabel
  const tags = tpl.tags ?? []

  // 1. Primary prerequisite (always exactly one)
  if (nodeTypes.has("yolo")) {
    chips.push({ label: "需已有 YOLO", tone: "indigo" })
  } else if (compiled?.needs_ok_samples) {
    chips.push({ label: "需 OK 正样本", tone: "amber" })
  } else {
    chips.push({ label: "无需 OK 图", tone: "cyan" })
  }

  // 2. Intelligence / VLM dependency (always exactly one)
  const vlmNode = nodes.find((n) => n.type === "vlm")
  if (compiled?.uses_vlm || vlmNode) {
    const isDirectDetect = vlmNode?.params?.mode === "detect"
    chips.push({
      label: isDirectDetect ? "VLM 直接定位" : "含 VLM 审核",
      tone: "violet",
    })
  } else {
    chips.push({ label: "纯本地运行", tone: "emerald" })
  }

  // 3. Key differentiating capabilities (up to 2 extra)
  const extras: PipelineSpecChip[] = []
  if (tags.some((t) => t.includes("五桶"))) {
    extras.push({ label: "五桶审图", tone: "indigo" })
  }
  if (nodeTypes.has("result_merge")) {
    extras.push({ label: "多路并行", tone: "sky" })
  }
  if (compiled?.produces_masks) {
    extras.push({ label: "像素 Mask", tone: "fuchsia" })
  }
  if (compiled?.produces_heatmaps) {
    extras.push({ label: "热力图", tone: "orange" })
  }
  if (
    tags.some((t) => t === "Apache-2.0" || t === "MIT") &&
    extras.length < 2
  ) {
    extras.push({ label: "商用友好", tone: "emerald" })
  }

  return [...chips, ...extras.slice(0, 2)]
}

/**
 * Returns ordered non-IO nodes for structured display in the preview drawer.
 */
export function getOrderedProcessingNodes(
  tpl: PipelineTemplate
): PipelineNode[] {
  const nodes = tpl.graph.nodes ?? []
  const nodeMap = new Map<string, PipelineNode>(nodes.map((n) => [n.id, n]))
  const orderIds =
    tpl.validation?.topological_order?.length > 0
      ? tpl.validation.topological_order
      : [...nodes]
          .sort((a, b) => a.position.x - b.position.x)
          .map((n) => n.id)

  const seen = new Set<string>()
  const out: PipelineNode[] = []
  for (const id of orderIds) {
    const n = nodeMap.get(id)
    if (n && n.type !== "start" && n.type !== "end") {
      seen.add(id)
      out.push(n)
    }
  }
  for (const n of nodes) {
    if (!seen.has(n.id) && n.type !== "start" && n.type !== "end") {
      out.push(n)
    }
  }
  return out
}

// ============================================================================
// localStorage persistence for pinned favorites & view mode
// ============================================================================

const PINNED_STORAGE_KEY = "trainmaster:pinned-pipeline-ids:v1"
const PINNED_SYNC_EVENT = "trainmaster:pinned-pipelines-changed"
const VIEW_MODE_STORAGE_KEY = "trainmaster:pipeline-view-mode:v1"

export function readPinnedPipelineIds(): number[] {
  if (typeof window === "undefined") return []
  try {
    const raw = window.localStorage.getItem(PINNED_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    return Array.from(
      new Set(
        parsed.filter(
          (v): v is number =>
            typeof v === "number" && Number.isSafeInteger(v) && v > 0
        )
      )
    )
  } catch {
    return []
  }
}

export function writePinnedPipelineIds(ids: number[]): void {
  if (typeof window === "undefined") return
  try {
    const deduped = Array.from(
      new Set(
        ids.filter(
          (v) => typeof v === "number" && Number.isSafeInteger(v) && v > 0
        )
      )
    )
    window.localStorage.setItem(PINNED_STORAGE_KEY, JSON.stringify(deduped))
    window.dispatchEvent(new CustomEvent(PINNED_SYNC_EVENT))
  } catch {
    // Ignore storage quota or private browsing errors.
  }
}

export function usePinnedPipelines() {
  const [pinnedIds, setPinnedIds] = useState<number[]>(() =>
    readPinnedPipelineIds()
  )

  useEffect(() => {
    const sync = () => setPinnedIds(readPinnedPipelineIds())
    const onStorage = (e: StorageEvent) => {
      if (e.key === PINNED_STORAGE_KEY) sync()
    }
    window.addEventListener("storage", onStorage)
    window.addEventListener(PINNED_SYNC_EVENT, sync)
    return () => {
      window.removeEventListener("storage", onStorage)
      window.removeEventListener(PINNED_SYNC_EVENT, sync)
    }
  }, [])

  const isPinned = useCallback(
    (id: number) => pinnedIds.includes(id),
    [pinnedIds]
  )

  const togglePin = useCallback((id: number) => {
    const current = readPinnedPipelineIds()
    const exists = current.includes(id)
    const next = exists
      ? current.filter((x) => x !== id)
      : [id, ...current]
    writePinnedPipelineIds(next)
    setPinnedIds(next)
    return !exists
  }, [])

  return { pinnedIds, isPinned, togglePin }
}

export function usePipelineViewMode(): [
  PipelineViewMode,
  (mode: PipelineViewMode) => void,
] {
  const [mode, setModeState] = useState<PipelineViewMode>(() => {
    if (typeof window === "undefined") return "cards"
    try {
      const saved = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY)
      return saved === "list" ? "list" : "cards"
    } catch {
      return "cards"
    }
  })

  const setMode = useCallback((next: PipelineViewMode) => {
    setModeState(next)
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, next)
    } catch {
      // Ignore storage errors.
    }
  }, [])

  return [mode, setMode]
}
