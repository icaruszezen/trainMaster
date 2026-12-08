import { ArrowRight, GitBranch, GitMerge } from "lucide-react"

import { NODE_ACCENT_STYLES } from "@/features/pipelines/catalog"
import type { FlowStepPill } from "@/features/pipelines/presentation"
import { cn } from "@/lib/utils"

type Props = {
  steps: FlowStepPill[]
  maxVisible?: number
  compact?: boolean
  className?: string
}

/**
 * High-readability horizontal flow pill chain replacing microscopic SVG thumbnails
 * on pipeline cards, list rows, and prelabel template selectors.
 */
export function PipelineFlowPills({
  steps,
  maxVisible = 5,
  compact = false,
  className,
}: Props) {
  if (steps.length === 0) {
    return (
      <span className="text-[11px] text-muted-foreground italic">
        空白画布（尚无处理节点）
      </span>
    )
  }

  const visible = steps.slice(0, maxVisible)
  const hiddenCount = Math.max(0, steps.length - visible.length)

  return (
    <div
      className={cn(
        "flex flex-wrap items-center gap-y-1",
        compact ? "gap-x-1" : "gap-x-1.5",
        className
      )}
    >
      {visible.map((step, idx) => {
        const accentStyle =
          NODE_ACCENT_STYLES[step.accent] ?? NODE_ACCENT_STYLES.slate
        const isParallel = step.kind === "parallel"
        const isBranch = step.kind === "branch"

        return (
          <span
            key={`${step.label}-${idx}`}
            className="inline-flex items-center gap-1"
          >
            {idx > 0 && (
              <ArrowRight
                className={cn(
                  "shrink-0 text-muted-foreground/55",
                  compact ? "size-2.5" : "size-3"
                )}
              />
            )}
            <span
              className={cn(
                "inline-flex items-center gap-1 rounded-md border font-medium whitespace-nowrap",
                compact
                  ? "px-1.5 py-0.5 text-[10px] leading-tight"
                  : "px-2 py-0.5 text-[11px] leading-tight",
                isParallel
                  ? "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300"
                  : isBranch
                    ? "border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                    : "border-border/80 bg-background/90 text-foreground"
              )}
            >
              {isParallel ? (
                <GitMerge className="size-2.5 shrink-0" />
              ) : isBranch ? (
                <GitBranch className="size-2.5 shrink-0" />
              ) : (
                <span
                  className={cn(
                    "size-1.5 shrink-0 rounded-full",
                    accentStyle.dot
                  )}
                />
              )}
              <span>{step.label}</span>
            </span>
          </span>
        )
      })}
      {hiddenCount > 0 && (
        <span className="inline-flex items-center rounded-md border border-dashed border-border px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground tabular-nums">
          +{hiddenCount}
        </span>
      )}
    </div>
  )
}
