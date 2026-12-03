import { AlertTriangle, Eye, Flame, Maximize2, MessageSquareText } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  prelabelCompare5Url,
  type PrelabelJobImage,
} from "@/features/prelabel/api"
import { AnomalyScoreBadge } from "@/features/prelabel/components/heatmap-controls"

type Props = {
  jobId: number
  item: PrelabelJobImage
  onOpenCanvas: (item: PrelabelJobImage) => void
  onOpenAudit: (item: PrelabelJobImage) => void
  cacheKey?: string | number
}

const PANEL_TITLES = [
  "① 原图",
  "② 异常热力图",
  "③ 二值 Mask 合成",
  "④ 无标签候选框图",
  "⑤ 带编号+类型标注图",
] as const

export function Compare5Card({
  jobId,
  item,
  onOpenCanvas,
  onOpenAudit,
  cacheKey,
}: Props) {
  const accepted = item.boxes.filter((b) => !b.rejected)
  const dropped = item.boxes.filter((b) => b.rejected)
  const needsReview = item.boxes.filter((b) => b.review_status === "needs_review")
  const flags = item.image_flags ?? []
  const hasVLMTrace =
    (item.vlm_records && item.vlm_records.length > 0) ||
    item.boxes.some((b) => Boolean(b.vlm))

  const compareUrl = `${prelabelCompare5Url(jobId, item.id, 360)}${
    cacheKey ? `&v=${encodeURIComponent(String(cacheKey))}` : ""
  }`

  const labelSummary = new Map<string, number>()
  for (const b of accepted) {
    const k = b.label || "未分类"
    labelSummary.set(k, (labelSummary.get(k) ?? 0) + 1)
  }

  return (
    <div className="grid overflow-hidden rounded-lg border bg-card transition hover:border-primary/60">
      {/* 卡片顶栏：文件名、得分、红字图级提醒、快捷操作 */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/25 px-3 py-2 text-xs">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="truncate font-mono font-medium text-foreground">
            {item.file_name}
          </span>
          {typeof item.max_score === "number" && (
            <AnomalyScoreBadge score={item.max_score} compact />
          )}
          <Badge variant={accepted.length > 0 ? "default" : "secondary"} className="text-[10px]">
            有效框 {accepted.length}
          </Badge>
          {dropped.length > 0 && (
            <Badge
              variant="outline"
              className="border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-700 dark:text-rose-300"
            >
              VLM 丢弃 {dropped.length}
            </Badge>
          )}
          {needsReview.length > 0 && (
            <Badge
              variant="outline"
              className="border-amber-500/50 bg-amber-500/15 text-[10px] text-amber-800 dark:text-amber-300"
            >
              待人工复核 {needsReview.length}
            </Badge>
          )}
          {Array.from(labelSummary.entries()).map(([lbl, cnt]) => (
            <Badge key={lbl} variant="secondary" className="text-[10px]">
              {lbl} ×{cnt}
            </Badge>
          ))}
          {typeof item.nearest_ok_score === "number" && item.nearest_ok_score > 0 && (
            <span className="text-[11px] text-muted-foreground tabular-nums">
              最相似 OK 相似度 {(item.nearest_ok_score * 100).toFixed(1)}%
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() => onOpenCanvas(item)}
          >
            <Eye className="size-3" />
            交互画布
          </Button>
          {hasVLMTrace && (
            <Button
              type="button"
              size="xs"
              variant="secondary"
              onClick={() => onOpenAudit(item)}
            >
              <MessageSquareText className="size-3" />
              查看逐框审核详情 ›
            </Button>
          )}
        </div>
      </div>

      {/* 醒目红色图级异常提醒条（仅提醒，绝不写入缺陷标签） */}
      {flags.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 border-b border-red-500/30 bg-red-500/10 px-3 py-1.5 text-xs text-red-700 dark:text-red-300">
          <AlertTriangle className="size-3.5 shrink-0 text-red-600 dark:text-red-400" />
          <span className="font-semibold">位置/完整性异常提醒（不计入缺陷类别）：</span>
          {flags.map((f, idx) => (
            <Badge
              key={idx}
              variant="destructive"
              className="bg-red-600 px-1.5 py-0 text-[11px] text-white hover:bg-red-600"
            >
              {f.text}
            </Badge>
          ))}
        </div>
      )}

      {/* 五联图标题条 */}
      <div className="grid grid-cols-5 border-b bg-zinc-900/95 text-center text-[11px] font-medium text-zinc-200">
        {PANEL_TITLES.map((title) => (
          <div key={title} className="truncate border-r border-zinc-800 px-1.5 py-1 last:border-r-0">
            {title}
          </div>
        ))}
      </div>

      {/* 服务端渲染的高清五联对比图 */}
      <button
        type="button"
        onClick={() => onOpenCanvas(item)}
        className="group relative block w-full overflow-hidden bg-zinc-950 text-left focus-visible:outline-2 focus-visible:outline-primary"
        title="点击打开交互画布查看大图与热力图叠加"
      >
        <img
          src={compareUrl}
          alt={`${item.file_name} 五联对比图`}
          loading="lazy"
          decoding="async"
          className="h-auto w-full object-contain"
        />
        <span className="pointer-events-none absolute right-2 bottom-2 inline-flex items-center gap-1 rounded bg-black/70 px-2 py-1 text-[11px] text-white opacity-0 transition group-hover:opacity-100">
          <Maximize2 className="size-3" />
          点击进入交互画布
        </span>
        {item.error && (
          <span className="absolute top-2 left-2 inline-flex items-center gap-1 rounded bg-destructive/90 px-2 py-0.5 text-[11px] text-white">
            <Flame className="size-3" />
            推理异常：{item.error}
          </span>
        )}
      </button>
    </div>
  )
}
