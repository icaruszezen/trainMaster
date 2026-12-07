/**
 * AI 漏检分桶（P0–P3）的名称、说明、配色与纯辅助函数。
 * 平台网页审图与本地审图程序共用。
 */
import type {
  ReviewAIBucket,
  ReviewBucketCounts,
} from "@/features/reviews/api"

/** AI 分桶按优先级从高到低的固定顺序。 */
export const AI_BUCKET_ORDER: readonly ReviewAIBucket[] = [
  "p0_leak",
  "p1_suspect",
  "p2_yolo_fp",
  "p2_yolo_ok",
  "p3_ok",
]

export type AIBucketStyle = {
  label: string
  shortLabel: string
  description: string
  dot: string
  badge: string
  pillActive: string
}

export const AI_BUCKET_META: Record<ReviewAIBucket, AIBucketStyle> = {
  p0_leak: {
    label: "P0 高危漏检",
    shortLabel: "P0 漏检",
    description: "YOLO 未检出或低置信灰带，但异常检测/CV/VLM 确认疑似缺陷，必须优先复核",
    dot: "bg-red-500",
    badge:
      "border-red-600/35 bg-red-500/12 text-red-700 dark:border-red-400/35 dark:text-red-300",
    pillActive:
      "border-red-600/60 bg-red-600 text-white dark:border-red-500 dark:bg-red-600",
  },
  p1_suspect: {
    label: "P1 边界存疑",
    shortLabel: "P1 存疑",
    description: "多分支存在分歧或高异常分未充分确认，建议高召回复核",
    dot: "bg-orange-500",
    badge:
      "border-orange-600/35 bg-orange-500/12 text-orange-700 dark:border-orange-400/35 dark:text-orange-300",
    pillActive:
      "border-orange-600/60 bg-orange-600 text-white dark:border-orange-500 dark:bg-orange-600",
  },
  p2_yolo_fp: {
    label: "P2b 疑似误报",
    shortLabel: "P2b 误报",
    description: "YOLO 检出框被 VLM 质疑为误报，原框已保留供人工快速确认",
    dot: "bg-amber-500",
    badge:
      "border-amber-600/35 bg-amber-500/15 text-amber-800 dark:border-amber-400/35 dark:text-amber-300",
    pillActive:
      "border-amber-600/60 bg-amber-500 text-amber-950 dark:border-amber-500 dark:bg-amber-500",
  },
  p2_yolo_ok: {
    label: "P2a YOLO一致",
    shortLabel: "P2a 一致",
    description: "YOLO 检出且 VLM 复核通过，保留原类别，适合快速复核",
    dot: "bg-sky-500",
    badge:
      "border-sky-600/35 bg-sky-500/12 text-sky-700 dark:border-sky-400/35 dark:text-sky-300",
    pillActive:
      "border-sky-600/60 bg-sky-600 text-white dark:border-sky-500 dark:bg-sky-600",
  },
  p3_ok: {
    label: "P3 高置信OK",
    shortLabel: "P3 正常",
    description: "YOLO 无框且异常分/多分支均正常，支持一键批量通过",
    dot: "bg-emerald-500",
    badge:
      "border-emerald-600/35 bg-emerald-500/12 text-emerald-700 dark:border-emerald-400/35 dark:text-emerald-300",
    pillActive:
      "border-emerald-600/60 bg-emerald-600 text-white dark:border-emerald-500 dark:bg-emerald-600",
  },
}

export function isAIBucket(value: unknown): value is ReviewAIBucket {
  return (
    typeof value === "string" &&
    (AI_BUCKET_ORDER as readonly string[]).includes(value)
  )
}

export function totalAIBucketCounts(
  counts: ReviewBucketCounts | null | undefined
): number {
  if (!counts) return 0
  let total = 0
  for (const bucket of AI_BUCKET_ORDER) {
    total += counts[bucket] ?? 0
  }
  return total
}

export function hasAIBucketCounts(
  counts: ReviewBucketCounts | null | undefined
): boolean {
  return totalAIBucketCounts(counts) > 0
}

export function orderedAIBuckets(
  buckets: Iterable<ReviewAIBucket>
): ReviewAIBucket[] {
  const set = new Set(buckets)
  return AI_BUCKET_ORDER.filter((b) => set.has(b))
}

export function selectedBucketImageCount(
  counts: ReviewBucketCounts | null | undefined,
  selected: Iterable<ReviewAIBucket>
): number {
  if (!counts) return 0
  let sum = 0
  for (const bucket of new Set(selected)) {
    sum += counts[bucket] ?? 0
  }
  return sum
}

export function formatRiskScore(score: number | null | undefined): string {
  if (typeof score !== "number" || !Number.isFinite(score)) return ""
  return score.toFixed(2)
}

/**
 * 判断热力图或 VLM 三图对照 URL 在当前模式（平台或本地离线审图）下是否可加载。
 * 本地审图程序仅支持打包到 `_ai_assets` 并经 `/api/review/ai-assets/` 提供的离线资源。
 */
export function isViewableAIAssetUrl(
  url: string | null | undefined,
  local: boolean
): url is string {
  if (!url) return false
  return !local || url.startsWith("/api/review/ai-assets/")
}
