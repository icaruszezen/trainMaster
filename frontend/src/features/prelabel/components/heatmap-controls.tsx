import { Columns2, Download, Eye, Flame, Layers } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { MODEL_LABELS, type PrelabelModelKey } from "@/features/prelabel/api"
import { cn } from "@/lib/utils"

export type HeatmapViewMode = "original" | "overlay" | "heatmap" | "split"

export const DEFAULT_HEATMAP_OPACITY = 0.55

/** 匹配 OpenCV COLORMAP_JET 的 0.0 -> 1.0 色标渐变。 */
export const JET_GRADIENT_CSS =
  "linear-gradient(90deg, #000080 0%, #0000ff 14%, #00ffff 36%, #00ff00 54%, #ffff00 74%, #ff0000 90%, #800000 100%)"

export function parseHeatmapOpacity(
  raw: string | null | undefined,
  fallback = DEFAULT_HEATMAP_OPACITY
): number {
  if (raw === null || raw === undefined) return fallback
  const trimmed = raw.trim()
  if (trimmed === "") return fallback
  const parsed = Number(trimmed)
  if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1) {
    return parsed
  }
  return fallback
}

export function formatAnomalyScore(score: number): string {
  if (!Number.isFinite(score)) return "—"
  return score.toFixed(2)
}

export function anomalyScoreToneClass(
  score: number,
  surface: "default" | "dark" = "default"
): string {
  if (surface === "dark") {
    if (score >= 0.8) {
      return "border-rose-400/50 bg-rose-500/20 text-rose-200"
    }
    if (score >= 0.6) {
      return "border-orange-400/50 bg-orange-500/20 text-orange-200"
    }
    if (score >= 0.35) {
      return "border-amber-400/50 bg-amber-500/20 text-amber-200"
    }
    return "border-emerald-400/50 bg-emerald-500/20 text-emerald-200"
  }
  if (score >= 0.8) {
    return "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300"
  }
  if (score >= 0.6) {
    return "border-orange-500/40 bg-orange-500/15 text-orange-700 dark:text-orange-300"
  }
  if (score >= 0.35) {
    return "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300"
  }
  return "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
}

export function heatmapModelDisplayName(model?: string): string | null {
  if (!model) return null
  if (model in MODEL_LABELS) {
    return MODEL_LABELS[model as PrelabelModelKey]
  }
  return model
}

export function AnomalyScoreBadge({
  score,
  model,
  compact = false,
  surface = "default",
  className,
}: {
  score: number
  model?: string
  compact?: boolean
  surface?: "default" | "dark"
  className?: string
}) {
  const modelName = heatmapModelDisplayName(model)
  return (
    <Badge
      variant="outline"
      className={cn(
        "gap-1 tabular-nums",
        compact ? "px-1.5 py-0 text-[10px]" : "text-[11px]",
        anomalyScoreToneClass(score, surface),
        className
      )}
    >
      <Flame className={compact ? "size-2.5" : "size-3"} />
      <span>{compact ? formatAnomalyScore(score) : `最高异常分 ${formatAnomalyScore(score)}`}</span>
      {!compact && modelName && (
        <span className="opacity-75">· {modelName}</span>
      )}
    </Badge>
  )
}

export function HeatmapLegendBar({
  maxScore,
  model,
  compact = false,
  surface = "default",
  showScore = true,
  className,
}: {
  maxScore?: number | null
  model?: string
  compact?: boolean
  surface?: "default" | "dark"
  showScore?: boolean
  className?: string
}) {
  const pct =
    typeof maxScore === "number" && Number.isFinite(maxScore)
      ? Math.min(100, Math.max(0, maxScore * 100))
      : null
  const isDark = surface === "dark"

  return (
    <div
      className={cn(
        "flex flex-wrap items-center gap-2.5 rounded-md border px-2.5 py-1.5 text-[11px]",
        isDark
          ? "border-zinc-800 bg-zinc-900/95 text-zinc-300"
          : "bg-muted/30 text-muted-foreground",
        compact && "gap-2 px-2 py-1 text-[10px]",
        className
      )}
    >
      <span
        className={cn(
          "inline-flex shrink-0 items-center gap-1 font-medium",
          isDark ? "text-zinc-100" : "text-foreground"
        )}
      >
        <Flame className="size-3 text-orange-400" />
        异常热力色标
      </span>
      <div className="flex min-w-[130px] flex-1 items-center gap-1.5">
        <span className="shrink-0 tabular-nums">0.0 正常</span>
        <div
          className={cn(
            "relative h-2.5 flex-1 overflow-visible rounded-full border",
            isDark ? "border-white/20" : "border-black/15"
          )}
        >
          <div
            className="h-full w-full rounded-full"
            style={{ background: JET_GRADIENT_CSS }}
          />
          {pct !== null && (
            <span
              className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-zinc-950 shadow-sm"
              style={{ left: `${pct}%` }}
              title={`当前图片最高异常分：${formatAnomalyScore(maxScore as number)}`}
            />
          )}
        </div>
        <span className="shrink-0 tabular-nums">1.0 异常</span>
      </div>
      {typeof maxScore === "number" &&
        Number.isFinite(maxScore) &&
        (showScore ? (
          <AnomalyScoreBadge
            score={maxScore}
            model={model}
            compact={compact}
            surface={surface}
          />
        ) : (
          <span
            className={cn(
              "shrink-0 font-mono tabular-nums",
              isDark ? "text-zinc-200" : "text-foreground"
            )}
          >
            峰值 {formatAnomalyScore(maxScore)}
          </span>
        ))}
    </div>
  )
}

export function HeatmapControlBar({
  mode,
  onModeChange,
  opacity,
  onOpacityChange,
  maxScore,
  model,
  heatmapUrl,
  downloadName = "anomaly-heatmap.png",
  allowSplit = true,
  compact = false,
  className,
}: {
  mode: HeatmapViewMode
  onModeChange: (mode: HeatmapViewMode) => void
  opacity: number
  onOpacityChange: (opacity: number) => void
  maxScore?: number | null
  model?: string
  heatmapUrl?: string | null
  downloadName?: string
  allowSplit?: boolean
  compact?: boolean
  className?: string
}) {
  const modes: {
    key: HeatmapViewMode
    label: string
    icon: typeof Eye
  }[] = [
    { key: "original", label: "原图", icon: Eye },
    { key: "overlay", label: "热图叠加", icon: Layers },
    { key: "heatmap", label: "纯热力图", icon: Flame },
    ...(allowSplit
      ? [{ key: "split" as const, label: "并排对比", icon: Columns2 }]
      : []),
  ]

  return (
    <div
      className={cn(
        "flex flex-wrap items-center gap-2 rounded-lg border bg-muted/25 px-2.5 py-2 text-xs",
        compact && "gap-1.5 px-2 py-1.5",
        className
      )}
    >
      <div
        role="group"
        aria-label="热力图视图模式"
        className="inline-flex flex-wrap items-center gap-1 rounded-md bg-background/80 p-0.5 border"
      >
        {modes.map((m) => {
          const Icon = m.icon
          const active = mode === m.key
          return (
            <button
              key={m.key}
              type="button"
              onClick={() => onModeChange(m.key)}
              className={cn(
                "inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition",
                active
                  ? m.key === "original"
                    ? "bg-primary text-primary-foreground shadow-xs"
                    : "bg-orange-600 text-white shadow-xs"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground"
              )}
            >
              <Icon className="size-3" />
              {m.label}
            </button>
          )
        })}
      </div>

      {mode === "overlay" && (
        <div className="flex items-center gap-2 px-1">
          <span className="shrink-0 text-[11px] text-muted-foreground">
            透明度
          </span>
          <Slider
            aria-label="热力图透明度"
            min={0}
            max={100}
            step={5}
            value={[Math.round(opacity * 100)]}
            onValueChange={([v]) => onOpacityChange((v ?? 55) / 100)}
            className="w-24 sm:w-28"
          />
          <span className="w-8 shrink-0 text-right font-mono text-[11px] tabular-nums text-muted-foreground">
            {Math.round(opacity * 100)}%
          </span>
        </div>
      )}

      <div className="ml-auto flex flex-wrap items-center gap-2">
        {typeof maxScore === "number" && Number.isFinite(maxScore) && (
          <AnomalyScoreBadge score={maxScore} model={model} compact={compact} />
        )}
        {heatmapUrl && (
          <Button size="xs" variant="outline" asChild className="h-7 text-[11px]">
            <a href={heatmapUrl} download={downloadName}>
              <Download className="size-3" />
              下载热图
            </a>
          </Button>
        )}
      </div>
    </div>
  )
}
