import type * as React from "react"
import { Link } from "react-router"
import {
  AlertCircle,
  Copy,
  Download,
  Ellipsis,
  Eye,
  GitBranch,
  Pencil,
  Play,
  RefreshCw,
  Sparkles,
  Star,
  Trash2,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { newCICDFromPipelinePath } from "@/features/cicd/paths"
import { PipelineFlowPills } from "@/features/pipelines/components/pipeline-flow-pills"
import {
  newPrelabelFromPipelinePath,
  pipelineEditorPath,
} from "@/features/pipelines/paths"
import {
  buildTemplateFlowSteps,
  extractTemplateSpecChips,
  getTemplateDisplayInfo,
  SPEC_CHIP_TONE_CLASSES,
} from "@/features/pipelines/presentation"
import type { NodeSpec, PipelineTemplate } from "@/features/pipelines/types"
import { cn } from "@/lib/utils"

export type PipelineTemplateActionProps = {
  template: PipelineTemplate
  catalog?: NodeSpec[]
  pinned: boolean
  busy?: boolean
  onPreview: (tpl: PipelineTemplate) => void
  onTogglePin: (tpl: PipelineTemplate) => void
  onClone: (tpl: PipelineTemplate) => void
  onExport: (tpl: PipelineTemplate) => void
  onDelete: (tpl: PipelineTemplate) => void
}

function shouldIgnoreCardClick(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false
  return Boolean(
    target.closest(
      'a, button, input, select, textarea, [role="menu"], [role="menuitem"], [data-no-card-preview="true"]'
    )
  )
}

function OverflowActionsMenu({
  template,
  pinned,
  busy,
  onPreview,
  onTogglePin,
  onClone,
  onExport,
  onDelete,
}: Omit<PipelineTemplateActionProps, "catalog">) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          size="icon"
          variant="ghost"
          className="size-7 shrink-0 text-muted-foreground hover:text-foreground"
          title="更多操作"
          aria-label="更多操作"
          disabled={busy}
        >
          <Ellipsis className="size-4" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-44">
        <DropdownMenuItem onSelect={() => onPreview(template)}>
          <Eye className="size-3.5" />
          快速预览拓扑
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => onTogglePin(template)}>
          <Star
            className={cn(
              "size-3.5",
              pinned && "fill-amber-400 text-amber-500"
            )}
          />
          {pinned ? "取消置顶常用" : "置顶到常用"}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem
          disabled={busy}
          onSelect={() => onClone(template)}
        >
          <Copy className="size-3.5" />
          复制为自定义模板
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => onExport(template)}>
          <Download className="size-3.5" />
          导出 JSON
        </DropdownMenuItem>
        {!template.is_builtin && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem
              variant="destructive"
              disabled={busy}
              onSelect={() => onDelete(template)}
            >
              <Trash2 className="size-3.5" />
              删除模板
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

type CardProps = PipelineTemplateActionProps & {
  variant?: "spotlight" | "standard"
}

export function PipelineTemplateCard({
  template,
  catalog,
  pinned,
  busy = false,
  variant = "standard",
  onPreview,
  onTogglePin,
  onClone,
  onExport,
  onDelete,
}: CardProps) {
  const info = getTemplateDisplayInfo(template)
  const ScenarioIcon = info.scenarioMeta.icon
  const flowSteps = buildTemplateFlowSteps(template, catalog)
  const specChips = extractTemplateSpecChips(template)
  const errCount = template.validation?.errors?.length ?? 0
  const isSpotlight = variant === "spotlight"

  const handleCardClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (shouldIgnoreCardClick(e.target)) return
    onPreview(template)
  }

  return (
    <div
      onClick={handleCardClick}
      className={cn(
        "group relative flex cursor-pointer flex-col overflow-hidden rounded-xl border bg-card text-card-foreground transition-all duration-150 hover:shadow-md",
        info.scenarioMeta.cardHoverClass,
        isSpotlight ? "shadow-xs" : "pl-[3.5px]"
      )}
    >
      {/* Visual Scenario Color Anchor */}
      {isSpotlight ? (
        <div className={cn("h-1 w-full shrink-0", info.scenarioMeta.stripeClass)} />
      ) : (
        <div
          aria-hidden
          className={cn(
            "absolute inset-y-0 left-0 w-[3.5px]",
            info.scenarioMeta.stripeClass
          )}
        />
      )}

      {/* Spotlight Top Banner */}
      {isSpotlight && (
        <div
          className={cn(
            "flex items-center justify-between gap-2 border-b px-4 py-2",
            info.scenarioMeta.softBgClass
          )}
        >
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={cn(
                "inline-flex size-6 shrink-0 items-center justify-center rounded-md",
                info.scenarioMeta.iconBoxClass
              )}
            >
              <ScenarioIcon className="size-3.5" />
            </span>
            <span className="inline-flex items-center gap-1 truncate text-xs font-semibold text-foreground">
              <Sparkles className="size-3 shrink-0 text-amber-500" />
              {info.spotlightBadge ?? info.scenarioMeta.shortLabel}
            </span>
          </div>

          <button
            type="button"
            title={pinned ? "取消置顶常用" : "置顶到常用"}
            aria-label={pinned ? "取消置顶常用" : "置顶到常用"}
            onClick={() => onTogglePin(template)}
            className={cn(
              "inline-flex size-7 shrink-0 items-center justify-center rounded-md transition",
              pinned
                ? "text-amber-500 hover:bg-amber-500/15"
                : "text-muted-foreground/70 hover:bg-background/80 hover:text-amber-500"
            )}
          >
            <Star className={cn("size-3.5", pinned && "fill-amber-400")} />
          </button>
        </div>
      )}

      {/* Card Body */}
      <div
        className={cn(
          "flex flex-1 flex-col",
          isSpotlight ? "gap-3 p-4" : "gap-2.5 p-3.5"
        )}
      >
        {/* Header Row */}
        <div className="flex items-start justify-between gap-2">
          <div className="flex min-w-0 flex-1 items-start gap-2.5">
            {!isSpotlight && (
              <span
                className={cn(
                  "mt-0.5 inline-flex size-7 shrink-0 items-center justify-center rounded-lg",
                  info.scenarioMeta.iconBoxClass
                )}
              >
                <ScenarioIcon className="size-3.5" />
              </span>
            )}
            <div className="min-w-0 flex-1">
              <button
                type="button"
                onClick={() => onPreview(template)}
                title={info.rawName}
                className={cn(
                  "line-clamp-2 text-left font-semibold tracking-tight transition group-hover:text-primary focus-visible:underline focus-visible:outline-none",
                  isSpotlight ? "text-[15px] leading-snug" : "text-sm leading-snug"
                )}
              >
                {info.title}
              </button>

              {/* Only show meaningful distinguishing / exception badges */}
              <div className="mt-1 flex flex-wrap items-center gap-1">
                {!isSpotlight && info.spotlightBadge && (
                  <Badge
                    variant="outline"
                    className="h-4.5 gap-0.5 border-amber-500/35 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
                  >
                    <Sparkles className="size-2.5" />
                    主力推荐
                  </Badge>
                )}
                {!template.is_builtin && (
                  <Badge
                    variant="outline"
                    className="h-4.5 border-blue-500/35 bg-blue-500/10 px-1.5 text-[10px] text-blue-700 dark:text-blue-300"
                  >
                    自定义
                  </Badge>
                )}
                {!isSpotlight && (
                  <Badge
                    variant="outline"
                    className={cn(
                      "h-4.5 px-1.5 text-[10px]",
                      info.scenarioMeta.badgeClass
                    )}
                  >
                    {info.scenarioMeta.shortLabel}
                  </Badge>
                )}
                {!template.is_valid && (
                  <Badge
                    variant="outline"
                    className="h-4.5 gap-0.5 border-destructive/40 bg-destructive/10 px-1.5 text-[10px] text-destructive"
                  >
                    <AlertCircle className="size-2.5" />
                    草稿 · {errCount} 项待完善
                  </Badge>
                )}
                {template.is_valid && !template.prelabel_compatible && (
                  <Badge
                    variant="outline"
                    className="h-4.5 gap-0.5 border-slate-500/35 bg-slate-500/10 px-1.5 text-[10px] text-slate-700 dark:text-slate-300"
                  >
                    <GitBranch className="size-2.5" />
                    仅画布编排
                  </Badge>
                )}
              </div>
            </div>
          </div>

          {!isSpotlight && (
            <button
              type="button"
              title={pinned ? "取消置顶常用" : "置顶到常用"}
              aria-label={pinned ? "取消置顶常用" : "置顶到常用"}
              onClick={() => onTogglePin(template)}
              className={cn(
                "inline-flex size-7 shrink-0 items-center justify-center rounded-md transition",
                pinned
                  ? "text-amber-500 hover:bg-amber-500/15"
                  : "text-muted-foreground/50 hover:bg-muted hover:text-amber-500"
              )}
            >
              <Star className={cn("size-3.5", pinned && "fill-amber-400")} />
            </button>
          )}
        </div>

        {/* One-line positioning / differentiator */}
        <p
          className={cn(
            "text-xs leading-relaxed text-muted-foreground",
            isSpotlight ? "line-clamp-2 min-h-[2.25rem]" : "line-clamp-2 min-h-[2.25rem]"
          )}
        >
          {info.tagline}
        </p>

        {/* Readable Step-Flow Chain */}
        <div
          className={cn(
            "rounded-lg border border-border/70 bg-muted/30",
            isSpotlight ? "px-2.5 py-2" : "px-2 py-1.5"
          )}
        >
          <PipelineFlowPills
            steps={flowSteps}
            maxVisible={isSpotlight ? 5 : 4}
            compact={!isSpotlight}
          />
        </div>

        {/* Differentiating Capability Chips + Node Count */}
        <div className="mt-auto flex flex-wrap items-center gap-1 pt-0.5">
          {specChips.map((chip) => (
            <span
              key={chip.label}
              className={cn(
                "inline-flex items-center rounded-md border px-1.5 py-0.5 text-[10px] font-medium",
                SPEC_CHIP_TONE_CLASSES[chip.tone]
              )}
            >
              {chip.label}
            </span>
          ))}
          <span className="ml-auto text-[10px] text-muted-foreground tabular-nums">
            {template.node_count} 节点
          </span>
        </div>

        {/* Clean 2-Action Footer + Overflow Menu */}
        <div className="flex items-center gap-1.5 border-t pt-2.5">
          {template.prelabel_compatible ? (
            <>
              <Button
                size="sm"
                className="h-7.5 flex-1 gap-1 text-xs"
                asChild
              >
                <Link to={newPrelabelFromPipelinePath(template.id)}>
                  <Play className="size-3" />
                  发起预标注
                </Link>
              </Button>
              {template.model_keys.includes("yolo") && (
                <Button
                  size="sm"
                  variant="secondary"
                  className="h-7.5 gap-1 text-xs"
                  asChild
                  title="基于此 AI 流水线发起自动迭代训练闭环"
                >
                  <Link to={newCICDFromPipelinePath(template.id)}>
                    <RefreshCw className="size-3" />
                    CI/CD
                  </Link>
                </Button>
              )}
              <Button
                size="sm"
                variant="outline"
                className="h-7.5 gap-1 text-xs"
                asChild
              >
                <Link to={pipelineEditorPath(template.id)}>
                  {template.is_builtin ? (
                    <>
                      <Eye className="size-3.5" />
                      查看画布
                    </>
                  ) : (
                    <>
                      <Pencil className="size-3.5" />
                      编辑画布
                    </>
                  )}
                </Link>
              </Button>
            </>
          ) : (
            <>
              <Button
                size="sm"
                variant="default"
                className="h-7.5 flex-1 gap-1 text-xs"
                asChild
              >
                <Link to={pipelineEditorPath(template.id)}>
                  {template.is_builtin ? (
                    <>
                      <Eye className="size-3.5" />
                      查看画布
                    </>
                  ) : (
                    <>
                      <Pencil className="size-3.5" />
                      继续编辑画布
                    </>
                  )}
                </Link>
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                className="h-7.5 gap-1 text-xs"
                onClick={() => onPreview(template)}
              >
                <Eye className="size-3.5" />
                预览
              </Button>
            </>
          )}

          <OverflowActionsMenu
            template={template}
            pinned={pinned}
            busy={busy}
            onPreview={onPreview}
            onTogglePin={onTogglePin}
            onClone={onClone}
            onExport={onExport}
            onDelete={onDelete}
          />
        </div>
      </div>
    </div>
  )
}

/**
 * High-density scannable row used when the user switches to List View.
 */
export function PipelineTemplateRow({
  template,
  catalog,
  pinned,
  busy = false,
  onPreview,
  onTogglePin,
  onClone,
  onExport,
  onDelete,
}: PipelineTemplateActionProps) {
  const info = getTemplateDisplayInfo(template)
  const ScenarioIcon = info.scenarioMeta.icon
  const flowSteps = buildTemplateFlowSteps(template, catalog)
  const specChips = extractTemplateSpecChips(template)
  const errCount = template.validation?.errors?.length ?? 0

  const handleRowClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (shouldIgnoreCardClick(e.target)) return
    onPreview(template)
  }

  return (
    <div
      onClick={handleRowClick}
      className={cn(
        "group relative flex cursor-pointer flex-col gap-2.5 overflow-hidden rounded-xl border bg-card py-3 pr-3 pl-4 transition hover:shadow-sm lg:flex-row lg:items-center lg:gap-4",
        info.scenarioMeta.cardHoverClass
      )}
    >
      <div
        aria-hidden
        className={cn(
          "absolute inset-y-0 left-0 w-[3.5px]",
          info.scenarioMeta.stripeClass
        )}
      />

      {/* Left: Icon + Title + Tagline */}
      <div className="flex min-w-0 items-start gap-2.5 lg:w-[34%] lg:shrink-0">
        <span
          className={cn(
            "mt-0.5 inline-flex size-7 shrink-0 items-center justify-center rounded-lg",
            info.scenarioMeta.iconBoxClass
          )}
        >
          <ScenarioIcon className="size-3.5" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => onPreview(template)}
              title={info.rawName}
              className="truncate text-left text-sm font-semibold transition group-hover:text-primary focus-visible:underline focus-visible:outline-none"
            >
              {info.title}
            </button>
            {info.spotlightBadge && (
              <Badge
                variant="outline"
                className="h-4.5 gap-0.5 border-amber-500/35 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
              >
                <Sparkles className="size-2.5" />
                主力
              </Badge>
            )}
            {!template.is_builtin && (
              <Badge
                variant="outline"
                className="h-4.5 border-blue-500/35 bg-blue-500/10 px-1.5 text-[10px] text-blue-700 dark:text-blue-300"
              >
                自定义
              </Badge>
            )}
            {!template.is_valid && (
              <Badge
                variant="outline"
                className="h-4.5 gap-0.5 border-destructive/40 bg-destructive/10 px-1.5 text-[10px] text-destructive"
              >
                <AlertCircle className="size-2.5" />
                草稿 · {errCount}
              </Badge>
            )}
            {template.is_valid && !template.prelabel_compatible && (
              <Badge
                variant="outline"
                className="h-4.5 px-1.5 text-[10px] text-muted-foreground"
              >
                仅画布
              </Badge>
            )}
          </div>
          <p className="mt-0.5 line-clamp-1 text-xs text-muted-foreground">
            {info.tagline}
          </p>
        </div>
      </div>

      {/* Middle: Step Flow + Spec Chips */}
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <PipelineFlowPills steps={flowSteps} maxVisible={5} compact />
        <div className="flex flex-wrap items-center gap-1">
          {specChips.map((chip) => (
            <span
              key={chip.label}
              className={cn(
                "inline-flex items-center rounded border px-1.5 py-0 text-[10px] font-medium",
                SPEC_CHIP_TONE_CLASSES[chip.tone]
              )}
            >
              {chip.label}
            </span>
          ))}
          <span className="text-[10px] text-muted-foreground tabular-nums">
            · {template.node_count} 节点
          </span>
        </div>
      </div>

      {/* Right: Star + Core CTA + Overflow */}
      <div className="flex shrink-0 items-center justify-end gap-1.5 border-t pt-2 lg:border-t-0 lg:pt-0">
        <button
          type="button"
          title={pinned ? "取消置顶常用" : "置顶到常用"}
          aria-label={pinned ? "取消置顶常用" : "置顶到常用"}
          onClick={() => onTogglePin(template)}
          className={cn(
            "inline-flex size-7 items-center justify-center rounded-md transition",
            pinned
              ? "text-amber-500 hover:bg-amber-500/15"
              : "text-muted-foreground/50 hover:bg-muted hover:text-amber-500"
          )}
        >
          <Star className={cn("size-3.5", pinned && "fill-amber-400")} />
        </button>

        {template.prelabel_compatible ? (
          <Button size="sm" className="h-7 gap-1 px-2.5 text-xs" asChild>
            <Link to={newPrelabelFromPipelinePath(template.id)}>
              <Play className="size-3" />
              发起预标注
            </Link>
          </Button>
        ) : (
          <Button
            size="sm"
            variant="outline"
            className="h-7 gap-1 px-2.5 text-xs"
            asChild
          >
            <Link to={pipelineEditorPath(template.id)}>
              {template.is_builtin ? (
                <>
                  <Eye className="size-3.5" />
                  查看画布
                </>
              ) : (
                <>
                  <Pencil className="size-3.5" />
                  编辑画布
                </>
              )}
            </Link>
          </Button>
        )}

        {template.prelabel_compatible && (
          <Button
            size="sm"
            variant="outline"
            className="h-7 gap-1 px-2 text-xs"
            asChild
          >
            <Link to={pipelineEditorPath(template.id)}>
              {template.is_builtin ? (
                <>
                  <Eye className="size-3.5" />
                  画布
                </>
              ) : (
                <>
                  <Pencil className="size-3.5" />
                  编辑
                </>
              )}
            </Link>
          </Button>
        )}

        <OverflowActionsMenu
          template={template}
          pinned={pinned}
          busy={busy}
          onPreview={onPreview}
          onTogglePin={onTogglePin}
          onClone={onClone}
          onExport={onExport}
          onDelete={onDelete}
        />
      </div>
    </div>
  )
}
