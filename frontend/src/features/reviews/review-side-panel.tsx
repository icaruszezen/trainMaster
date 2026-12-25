import {
  AlertTriangle,
  Download,
  ExternalLink,
  Flame,
  Layers,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react"
import { Link } from "react-router"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import type { Size } from "@/features/annotation/geometry"
import {
  InfoRow,
  NoticeBox,
  PanelSection,
  type Notice,
} from "@/features/annotation/side-panel"
import {
  AnomalyScoreBadge,
  HeatmapLegendBar,
} from "@/features/prelabel/components/heatmap-controls"
import { prelabelJobDetailPath } from "@/features/prelabel/paths"
import {
  AI_BUCKET_META,
  formatRiskScore,
  isAIBucket,
  isViewableAIAssetUrl,
} from "@/features/reviews/ai-triage"
import type {
  ReviewImageAIMetadata,
  ReviewImageDetail,
  ReviewImageStatus,
  ReviewPrediction,
} from "@/features/reviews/api"
import {
  ReviewImageStatusBadge,
  reviewImageStatusIcons,
} from "@/features/reviews/review-status-badge"
import {
  formatConfidence,
  reviewImageStatusHints,
  reviewImageStatusKeys,
  reviewImageStatusLabels,
  reviewImageStatusStyles,
} from "@/features/reviews/review-status"
import { formatDateTime, formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

/** 状态按钮的顺序：常用的已审核、需加样在前，待审核（撤销标记）在后。 */
const MARK_ORDER: readonly ReviewImageStatus[] = [
  "approved",
  "needs_sample",
  "pending",
]

type MarkButtonsProps = {
  status: ReviewImageStatus
  /** 是否已被人工标记为 OK 正样本。 */
  okSample: boolean
  /** 正在标记的状态（按钮显示进度）。 */
  marking: ReviewImageStatus | null
  /** 正在切换 OK 正样本标记。 */
  markingOK?: boolean
  /** 当前图片是否存在标注框（有框时不允许新标为 OK 正样本）。 */
  hasBoxes?: boolean
  /** 不能标记（还没有识别等），说明原因；null 为可以标记。 */
  disabledReason: string | null
  onMark: (status: ReviewImageStatus) => void
  onToggleOKSample: () => void
  /** 紧凑的一行（窄屏时画布下方的状态栏）。 */
  compact?: boolean
}

/** 已审核（S）/ 需加样（X）/ OK 正样本（C）/ 待审核（U）按钮。 */
export function ReviewMarkButtons({
  status,
  okSample,
  marking,
  markingOK = false,
  hasBoxes = false,
  disabledReason,
  onMark,
  onToggleOKSample,
  compact = false,
}: MarkButtonsProps) {
  const busy = marking !== null || markingOK
  const okBlockedByBoxes = !okSample && hasBoxes
  const okButton = (
    <Button
      key="ok_sample"
      variant="outline"
      size={compact ? "sm" : "default"}
      aria-pressed={okSample}
      disabled={disabledReason !== null || busy}
      title={
        disabledReason ??
        (okSample
          ? "已标为 OK 正样本，再次点击或按 C 取消标记"
          : okBlockedByBoxes
            ? "当前图片存在标注框，请先按 Shift+C 清空框后再标为 OK 正样本"
            : "标为人工确认的 OK 正样本（可在项目 OK 样本库直接导入正式池；待审核图将联动标为已审核）")
      }
      onClick={onToggleOKSample}
      className={cn(
        "justify-center gap-1.5 font-medium",
        !compact && "h-10",
        okSample
          ? "border-transparent bg-sky-600 text-white hover:bg-sky-600/90 dark:bg-sky-600 dark:hover:bg-sky-600/90"
          : okBlockedByBoxes
            ? "border-dashed border-sky-600/30 text-muted-foreground hover:bg-muted/60"
            : "border-sky-600/40 text-sky-700 hover:bg-sky-500/10 dark:border-sky-400/40 dark:text-sky-400"
      )}
    >
      {markingOK ? <Spinner /> : <ShieldCheck aria-hidden />}
      {compact ? "OK" : okSample ? "已标 OK" : "OK 正样本"}
      <Kbd
        className={cn(
          "ml-0.5",
          okSample && "bg-black/10 text-current dark:bg-white/15"
        )}
      >
        C
      </Kbd>
    </Button>
  )

  return (
    <div
      className={cn("grid gap-1.5", compact ? "grid-cols-4" : "grid-cols-2")}
      role="group"
      aria-label="标记审核状态"
    >
      {MARK_ORDER.flatMap((value) => {
        const Icon = reviewImageStatusIcons[value]
        const active = status === value
        const styles = reviewImageStatusStyles[value]
        const btn = (
          <Button
            key={value}
            variant="outline"
            size={compact ? "sm" : "default"}
            aria-pressed={active}
            disabled={disabledReason !== null || busy}
            title={disabledReason ?? reviewImageStatusHints[value]}
            onClick={() => onMark(value)}
            className={cn(
              "justify-center gap-1.5 font-medium",
              !compact && value === "pending" && "h-10",
              !compact && value !== "pending" && "h-11",
              active ? styles.active : styles.idle
            )}
          >
            {marking === value ? <Spinner /> : <Icon aria-hidden />}
            {reviewImageStatusLabels[value]}
            <Kbd
              className={cn(
                "ml-0.5",
                active && "bg-black/10 text-current dark:bg-white/15"
              )}
            >
              {reviewImageStatusKeys[value]}
            </Kbd>
          </Button>
        )
        return value === "needs_sample" ? [btn, okButton] : [btn]
      })}
    </div>
  )
}

type ReviewStatusCardProps = Omit<
  MarkButtonsProps,
  "status" | "okSample" | "compact"
> & {
  detail: Pick<
    ReviewImageDetail,
    "status" | "ok_sample" | "reviewed_at" | "edited"
  >
  autoAdvance: boolean
  onAutoAdvanceChange: (value: boolean) => void
}

/**
 * 当前图片的审核状态：状态徽标与标记时间，标记按钮，“标记后自动跳到下一张”。
 */
export function ReviewStatusCard({
  detail,
  marking,
  markingOK,
  hasBoxes,
  disabledReason,
  onMark,
  onToggleOKSample,
  autoAdvance,
  onAutoAdvanceChange,
}: ReviewStatusCardProps) {
  const okSample = Boolean(detail.ok_sample)
  return (
    <PanelSection
      title="审核状态"
      action={
        <div className="flex items-center gap-1">
          {okSample && (
            <Badge
              variant="outline"
              className="gap-1 border-sky-600/30 bg-sky-500/12 px-1.5 py-0 text-[11px] font-medium text-sky-700 dark:border-sky-400/30 dark:text-sky-400"
            >
              <ShieldCheck className="size-3" aria-hidden />
              OK
            </Badge>
          )}
          <ReviewImageStatusBadge status={detail.status} />
        </div>
      }
    >
      <div className="grid gap-3 rounded-lg border bg-card p-3">
        <ReviewMarkButtons
          status={detail.status}
          okSample={okSample}
          marking={marking}
          markingOK={markingOK}
          hasBoxes={hasBoxes}
          disabledReason={disabledReason}
          onMark={onMark}
          onToggleOKSample={onToggleOKSample}
        />
        <p className="text-xs text-muted-foreground">
          {disabledReason ??
            (detail.status === "pending"
              ? "已审核：识别结果正确；需加样：参与后续训练；OK 正样本（仅无框图）：供项目 OK 样本库直入正式池。"
              : `标记于 ${formatDateTime(detail.reviewed_at)}${detail.edited ? "，审图标注已修改" : ""}${okSample ? "，已标为 OK 正样本" : ""}。`)}
        </p>
        <div className="flex items-center justify-between gap-3 border-t pt-3">
          <Label
            htmlFor="review-auto-advance"
            className="text-xs font-normal text-muted-foreground"
          >
            标为已审核 / 需加样 / OK 后自动跳到下一张
          </Label>
          <Switch
            id="review-auto-advance"
            size="sm"
            checked={autoAdvance}
            onCheckedChange={onAutoAdvanceChange}
          />
        </div>
      </div>
    </PanelSection>
  )
}

type PredictionListProps = {
  predictions: readonly ReviewPrediction[]
  /** 审图标注中已经没有的识别结果（下标）。 */
  unmatched: ReadonlySet<number>
  colorFor: (name: string) => string
  inferred: boolean
  inferenceError: string
  canReset: boolean
  onReset: () => void
  onHighlight: (index: number | null) => void
}

/**
 * 模型的识别结果（不会被修改）：类别、置信度与尺寸。审图标注中已经没有的（被
 * 删除、移动或改了类别）标为“已修改”，在画布上用虚线显示。
 */
export function PredictionList({
  predictions,
  unmatched,
  colorFor,
  inferred,
  inferenceError,
  canReset,
  onReset,
  onHighlight,
}: PredictionListProps) {
  return (
    <PanelSection
      title={`模型识别结果（${formatNumber(predictions.length)}）`}
      action={
        <Button
          variant="ghost"
          size="xs"
          onClick={onReset}
          disabled={!canReset}
          title="审图标注换成模型识别出的框（可以撤销）"
        >
          <RotateCcw />
          恢复
        </Button>
      }
    >
      {!inferred ? (
        <p className="rounded-md border border-dashed p-3 text-sm text-muted-foreground">
          还没有识别。
        </p>
      ) : inferenceError ? (
        <p className="rounded-md border border-destructive/30 bg-destructive/5 p-3 text-xs text-destructive">
          模型没能识别这张图片：{inferenceError}
        </p>
      ) : predictions.length === 0 ? (
        <p className="rounded-md border border-dashed p-3 text-sm text-muted-foreground">
          模型没有识别出目标。
        </p>
      ) : (
        <ol
          className="grid max-h-56 gap-0.5 overflow-y-auto"
          onMouseLeave={() => onHighlight(null)}
        >
          {predictions.map((prediction, index) => {
            const changed = unmatched.has(index)
            return (
              <li
                key={index}
                onMouseEnter={() => onHighlight(changed ? index : null)}
                className="flex items-center gap-2 rounded-md px-2 py-1 text-sm hover:bg-muted"
              >
                <span className="w-5 text-right text-xs text-muted-foreground tabular-nums">
                  {index + 1}
                </span>
                <span
                  className={cn(
                    "size-2.5 shrink-0 rounded-sm",
                    changed && "border border-dashed bg-transparent!"
                  )}
                  style={{
                    backgroundColor: colorFor(prediction.name),
                    borderColor: colorFor(prediction.name),
                  }}
                  aria-hidden
                />
                <span
                  className={cn(
                    "min-w-0 flex-1 truncate",
                    changed && "text-muted-foreground"
                  )}
                >
                  {prediction.name}
                </span>
                {changed && (
                  <span
                    className="rounded-sm bg-primary/10 px-1 text-[10px] text-primary"
                    title="审图标注中已经没有这个框（被删除、移动或改了类别），画布上用虚线显示"
                  >
                    已修改
                  </span>
                )}
                <span className="text-xs text-muted-foreground tabular-nums">
                  {formatConfidence(prediction.confidence)}
                </span>
              </li>
            )
          })}
        </ol>
      )}
    </PanelSection>
  )
}

/** 严重度中文标签。 */
function severityLabel(severity?: string) {
  switch (severity) {
    case "high":
    case "severe":
      return "严重"
    case "medium":
    case "moderate":
      return "中等"
    case "low":
    case "mild":
      return "轻微"
    case "none":
      return "无"
    default:
      return severity || ""
  }
}

/**
 * 智能预标注 AI 判定依据：展示 VLM 整图结论、各候选框的 VLM 审核理由/置信度/一致性、
 * SAM 3 掩码及异常热力图入口。仅在图片携带 `ai_metadata` 时渲染。
 */
export function PrelabelAIMetadataCard({
  aiMetadata,
  prelabelJobId,
  local = false,
  heatmapMode = "overlay",
  onHeatmapModeChange,
  heatmapOpacity = 0.55,
  onHeatmapOpacityChange,
}: {
  aiMetadata: ReviewImageAIMetadata | null | undefined
  prelabelJobId?: number | null
  local?: boolean
  heatmapMode?: "off" | "overlay" | "heatmap"
  onHeatmapModeChange?: (mode: "off" | "overlay" | "heatmap") => void
  heatmapOpacity?: number
  onHeatmapOpacityChange?: (opacity: number) => void
}) {
  if (!aiMetadata) {
    return null
  }
  const boxes = aiMetadata.boxes ?? []
  const verdict = aiMetadata.image_verdict ?? null
  const heatmapUrl = aiMetadata.heatmap_url
  const maxScore = aiMetadata.max_score
  const heatmapModel = aiMetadata.heatmap_model
  const imageFlags = aiMetadata.image_flags ?? []
  const triageBucket = isAIBucket(aiMetadata.triage_bucket)
    ? aiMetadata.triage_bucket
    : null
  const riskScore = aiMetadata.risk_score
  const domainGroup = aiMetadata.domain_group?.trim() || ""
  const jobId = aiMetadata.prelabel_job_id ?? prelabelJobId ?? null
  if (
    boxes.length === 0 &&
    !verdict &&
    !heatmapUrl &&
    imageFlags.length === 0 &&
    !triageBucket &&
    !domainGroup
  ) {
    return null
  }
  const acceptedCount = boxes.filter((b) => !b.rejected).length
  const rejectedCount = boxes.filter((b) => b.rejected).length
  const conflictCount = boxes.filter(
    (b) => b.review_status === "vlm_conflict"
  ).length
  const canShowHeatmap = isViewableAIAssetUrl(heatmapUrl, local)

  return (
    <PanelSection
      title="AI 预标注依据"
      action={
        !local && jobId ? (
          <Link
            to={prelabelJobDetailPath(jobId)}
            className="inline-flex items-center gap-1 text-xs text-primary underline-offset-4 hover:underline"
          >
            <Sparkles className="size-3" />
            预标注任务
          </Link>
        ) : (
          <Badge variant="outline" className="gap-1 px-1.5 py-0 text-[10px]">
            <Sparkles className="size-2.5" />
            智能预标注
          </Badge>
        )
      }
    >
      <div className="grid gap-2.5 rounded-lg border bg-card p-3 text-xs">
        {(triageBucket || domainGroup) && (
          <div className="flex flex-wrap items-center justify-between gap-1.5 rounded-md border bg-muted/30 px-2.5 py-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {triageBucket && (
                <span
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium",
                    AI_BUCKET_META[triageBucket].badge
                  )}
                  title={AI_BUCKET_META[triageBucket].description}
                >
                  <span
                    className={cn(
                      "size-1.5 rounded-full",
                      AI_BUCKET_META[triageBucket].dot
                    )}
                    aria-hidden
                  />
                  {AI_BUCKET_META[triageBucket].label}
                </span>
              )}
              {typeof riskScore === "number" && Number.isFinite(riskScore) && (
                <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
                  风险分 {formatRiskScore(riskScore)}
                </span>
              )}
            </div>
            {domainGroup && (
              <span
                className="truncate font-mono text-[11px] text-muted-foreground"
                title={`自动工况子域：${domainGroup}`}
              >
                子域 {domainGroup}
              </span>
            )}
          </div>
        )}
        {imageFlags.length > 0 && (
          <div className="grid gap-1.5 rounded-md border border-red-500/40 bg-red-500/10 p-2.5 text-red-700 dark:text-red-300">
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="size-3.5 shrink-0 text-red-600 dark:text-red-400" />
              位置/完整性提醒（不入缺陷类）
            </div>
            <div className="flex flex-wrap gap-1">
              {imageFlags.map((flag, idx) => (
                <Badge
                  key={idx}
                  variant="destructive"
                  className="bg-red-600 px-1.5 py-0 text-[10px] text-white hover:bg-red-600"
                >
                  {flag.text}
                </Badge>
              ))}
            </div>
          </div>
        )}
        {canShowHeatmap && heatmapUrl && (
          <div className="grid gap-2 rounded-md border border-orange-500/30 bg-orange-500/5 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="inline-flex items-center gap-1 font-medium text-foreground">
                <Flame className="size-3.5 text-orange-500" />
                异常特征热力图
              </span>
              {typeof maxScore === "number" && Number.isFinite(maxScore) && (
                <AnomalyScoreBadge score={maxScore} model={heatmapModel} compact />
              )}
            </div>

            <button
              type="button"
              onClick={() =>
                onHeatmapModeChange?.(heatmapMode === "off" ? "overlay" : "off")
              }
              title={
                heatmapMode === "off"
                  ? "点击在审图画布上叠加显示热力图"
                  : "点击隐藏画布热力图"
              }
              className="group relative aspect-[16/10] w-full overflow-hidden rounded border bg-zinc-950 text-left"
            >
              <img
                src={heatmapUrl}
                alt="异常特征热力图预览"
                className="h-full w-full object-contain transition group-hover:scale-[1.02]"
              />
              <span className="absolute right-1.5 bottom-1.5 rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white">
                {heatmapMode === "off"
                  ? "点击在画布叠加"
                  : heatmapMode === "heatmap"
                    ? "画布：纯热力图"
                    : `画布叠加 ${Math.round(heatmapOpacity * 100)}%`}
              </span>
            </button>

            {onHeatmapModeChange && (
              <div className="grid grid-cols-3 gap-1 rounded-md border bg-background p-0.5 text-[11px]">
                {(
                  [
                    { key: "off", label: "隐藏" },
                    { key: "overlay", label: "画布叠加" },
                    { key: "heatmap", label: "纯热图" },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    onClick={() => onHeatmapModeChange(m.key)}
                    className={cn(
                      "rounded px-1.5 py-1 font-medium transition",
                      heatmapMode === m.key
                        ? m.key === "off"
                          ? "bg-muted text-foreground"
                          : "bg-orange-600 text-white"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            )}

            {heatmapMode === "overlay" && onHeatmapOpacityChange && (
              <div className="flex items-center gap-2">
                <span className="shrink-0 text-[11px] text-muted-foreground">
                  透明度
                </span>
                <Slider
                  aria-label="审图画布热力图透明度"
                  min={0}
                  max={100}
                  step={5}
                  value={[Math.round(heatmapOpacity * 100)]}
                  onValueChange={([v]) => onHeatmapOpacityChange((v ?? 55) / 100)}
                  className="flex-1"
                />
                <span className="w-8 shrink-0 text-right font-mono text-[11px] tabular-nums text-muted-foreground">
                  {Math.round(heatmapOpacity * 100)}%
                </span>
              </div>
            )}

            <HeatmapLegendBar
              maxScore={maxScore}
              model={heatmapModel}
              compact
              className="bg-background/80"
            />

            <div className="flex items-center justify-between gap-2 text-[11px]">
              <a
                href={heatmapUrl}
                download="anomaly-heatmap.png"
                className="inline-flex items-center gap-1 text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
              >
                <Download className="size-3" />
                下载热力图
              </a>
              <a
                href={heatmapUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-primary underline-offset-4 hover:underline"
              >
                新窗口原图
                <ExternalLink className="size-3" />
              </a>
            </div>
          </div>
        )}

        {verdict && (
          <div className="grid gap-1 rounded-md border bg-muted/40 p-2">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="font-medium text-foreground">整图 VLM 结论</span>
              <Badge
                variant={verdict.is_defect ? "destructive" : "secondary"}
                className="px-1.5 py-0 text-[10px]"
              >
                {verdict.is_defect ? `NG · ${verdict.label || "异常"}` : "OK · 正常"}
              </Badge>
            </div>
            <p className="leading-relaxed text-muted-foreground">
              {verdict.reason || "未提供文字说明"}
            </p>
            <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[11px] text-muted-foreground tabular-nums">
              {verdict.severity && <span>严重度：{severityLabel(verdict.severity)}</span>}
              <span>置信度：{formatConfidence(verdict.confidence)}</span>
              <span>一致性：{Math.round(verdict.consistency * 100)}%</span>
              {verdict.votes > 0 && <span>{verdict.votes} 票</span>}
            </div>
          </div>
        )}

        {boxes.length > 0 && (
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span>候选框审核明细</span>
              <span className="tabular-nums">
                保留 {formatNumber(acceptedCount)}
                {conflictCount > 0 ? ` · VLM存疑 ${formatNumber(conflictCount)}` : ""}
                {rejectedCount > 0 ? ` · 剔除 ${formatNumber(rejectedCount)}` : ""}
              </span>
            </div>
            <ul className="grid max-h-80 gap-2 overflow-y-auto pr-0.5">
              {boxes.map((box, index) => {
                const isNeedsReview = box.review_status === "needs_review"
                const isVlmConflict = box.review_status === "vlm_conflict"
                const canShowPanel = isViewableAIAssetUrl(
                  box.review_panel_url,
                  local
                )
                return (
                  <li
                    key={index}
                    className={cn(
                      "grid gap-1.5 rounded-md border p-2",
                      isVlmConflict || isNeedsReview
                        ? "border-amber-500/50 bg-amber-500/8"
                        : box.rejected
                          ? "border-dashed bg-muted/30 text-muted-foreground"
                          : "bg-background"
                    )}
                  >
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-foreground">
                        #{index + 1} {box.label || "defect"}
                      </span>
                      {box.vlm?.type_raw && box.vlm.type_raw !== box.label && (
                        <span className="text-[11px] text-muted-foreground">
                          （{box.vlm.type_raw}）
                        </span>
                      )}
                      <Badge
                        variant={box.rejected ? "outline" : "secondary"}
                        className={cn(
                          "ml-auto px-1.5 py-0 text-[10px]",
                          isVlmConflict
                            ? "border-amber-600/40 bg-amber-500/20 text-amber-900 dark:text-amber-200"
                            : isNeedsReview
                              ? "bg-amber-600 text-white"
                              : box.rejected
                                ? "border-destructive/40 text-destructive"
                                : "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                        )}
                      >
                        {isVlmConflict
                          ? "VLM 存疑，已保留原框"
                          : isNeedsReview
                            ? "待人工复核"
                            : box.rejected
                              ? "VLM 已剔除"
                              : "保留"}
                      </Badge>
                    </div>

                    {canShowPanel && box.review_panel_url && (
                      <a
                        href={box.review_panel_url}
                        target="_blank"
                        rel="noreferrer"
                        className="group relative block overflow-hidden rounded border bg-zinc-950"
                        title="点击新窗口查看三图 VLM 审核对照原图"
                      >
                        <img
                          src={box.review_panel_url}
                          alt={`候选框 #${index + 1} 三图对照`}
                          loading="lazy"
                          className="h-auto max-h-24 w-full object-contain transition group-hover:scale-[1.01]"
                        />
                        <span className="absolute right-1 bottom-1 inline-flex items-center gap-0.5 rounded bg-black/75 px-1 py-0.5 text-[9px] text-white">
                          三图对照
                          <ExternalLink className="size-2.5" />
                        </span>
                      </a>
                    )}

                    {box.vlm && (
                      <>
                        {box.vlm.reason && (
                          <p className="leading-relaxed text-muted-foreground">
                            {box.vlm.reason}
                          </p>
                        )}
                        <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[11px] text-muted-foreground tabular-nums">
                          {box.vlm.severity && (
                            <span>严重度：{severityLabel(box.vlm.severity)}</span>
                          )}
                          <span>置信度：{formatConfidence(box.vlm.confidence)}</span>
                          <span>
                            一致性：{Math.round(box.vlm.consistency * 100)}%
                            {box.vlm.votes > 0 ? `（${box.vlm.votes}票）` : ""}
                          </span>
                        </div>
                      </>
                    )}

                    {box.mask_url && !local && (
                      <div className="flex flex-wrap items-center gap-2 pt-0.5 text-[11px] text-muted-foreground">
                        <a
                          href={box.mask_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 text-primary underline-offset-4 hover:underline"
                        >
                          <Layers className="size-3" />
                          像素掩码
                          <ExternalLink className="size-2.5" />
                        </a>
                        {typeof box.mask_area === "number" && box.mask_area > 0 && (
                          <span className="tabular-nums">
                            面积 {formatNumber(Math.round(box.mask_area))} px²
                          </span>
                        )}
                        {typeof box.mask_score === "number" && box.mask_score > 0 && (
                          <span className="tabular-nums">
                            IoU {formatConfidence(box.mask_score)}
                          </span>
                        )}
                      </div>
                    )}
                  </li>
                )
              })}
            </ul>
          </div>
        )}
      </div>
    </PanelSection>
  )
}

/** 审图图片的信息：数据集、路径、尺寸、识别与审图标注文件。 */
export function ReviewImageInfo({
  detail,
  size,
  notices,
}: {
  detail: ReviewImageDetail
  size: Size | null
  notices: Notice[]
}) {
  return (
    <PanelSection title="图片">
      <dl className="grid gap-1.5 text-xs">
        <InfoRow label="数据集">
          <span className="break-all">{detail.dataset_name}</span>
        </InfoRow>
        <InfoRow label="路径">
          <span className="font-mono break-all">{detail.path}</span>
        </InfoRow>
        <InfoRow label="尺寸">
          {size ? (
            <span className="tabular-nums">
              {formatNumber(size.width)} × {formatNumber(size.height)}
            </span>
          ) : (
            "未知"
          )}
        </InfoRow>
        <InfoRow label="识别">
          {!detail.inferred ? (
            "还没有识别"
          ) : detail.inference_error ? (
            <span className="text-destructive">识别失败</span>
          ) : (
            `${formatNumber(detail.prediction_count)} 个框`
          )}
        </InfoRow>
        <InfoRow label="审图标注">
          {detail.annotation_version === "" ? (
            "还没有"
          ) : (
            <span className="font-mono break-all">
              {detail.annotation_path}
            </span>
          )}
        </InfoRow>
        {detail.merged_at && (
          <InfoRow label="已合并">
            <span className="tabular-nums">
              {formatDateTime(detail.merged_at)}
            </span>
          </InfoRow>
        )}
      </dl>
      {notices.map((notice, index) => (
        <NoticeBox key={index} notice={notice} />
      ))}
    </PanelSection>
  )
}

