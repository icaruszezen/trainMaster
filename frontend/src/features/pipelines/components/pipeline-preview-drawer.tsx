import { Link } from "react-router"
import {
  AlertCircle,
  AlertTriangle,
  ArrowDownToLine,
  ArrowUpFromLine,
  Copy,
  Download,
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
import { Separator } from "@/components/ui/separator"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet"
import { newCICDFromPipelinePath } from "@/features/cicd/paths"
import {
  getNodeAccent,
  getNodeIcon,
  getNodeSpec,
} from "@/features/pipelines/catalog"
import { MiniTopology } from "@/features/pipelines/components/mini-topology"
import { PipelineFlowPills } from "@/features/pipelines/components/pipeline-flow-pills"
import {
  newPrelabelFromPipelinePath,
  pipelineEditorPath,
} from "@/features/pipelines/paths"
import {
  buildTemplateFlowSteps,
  extractTemplateSpecChips,
  getOrderedProcessingNodes,
  getTemplateDisplayInfo,
  SPEC_CHIP_TONE_CLASSES,
} from "@/features/pipelines/presentation"
import type {
  NodeSpec,
  PipelineNodeType,
  PipelineTemplate,
} from "@/features/pipelines/types"
import { formatDateTime } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = {
  template: PipelineTemplate | null
  catalog?: NodeSpec[]
  pinned: boolean
  busy?: boolean
  onOpenChange: (open: boolean) => void
  onTogglePin: (tpl: PipelineTemplate) => void
  onClone: (tpl: PipelineTemplate) => void
  onExport: (tpl: PipelineTemplate) => void
  onDelete: (tpl: PipelineTemplate) => void
}

/**
 * Right-side slide-over preview drawer allowing users to inspect a pipeline's
 * full topology, requirements, outputs, and ordered steps without leaving the gallery.
 */
export function PipelinePreviewDrawer({
  template,
  catalog,
  pinned,
  busy = false,
  onOpenChange,
  onTogglePin,
  onClone,
  onExport,
  onDelete,
}: Props) {
  if (!template) {
    return (
      <Sheet open={false} onOpenChange={onOpenChange}>
        <SheetContent side="right" className="w-full sm:max-w-xl" />
      </Sheet>
    )
  }

  const info = getTemplateDisplayInfo(template)
  const ScenarioIcon = info.scenarioMeta.icon
  const flowSteps = buildTemplateFlowSteps(template, catalog)
  const specChips = extractTemplateSpecChips(template)
  const processingNodes = getOrderedProcessingNodes(template)
  const startNode = template.graph.nodes.find((n) => n.type === "start")
  const endNodes = template.graph.nodes.filter((n) => n.type === "end")
  const enabledInputs = (startNode?.outputs ?? []).filter((o) => o.enabled)
  const enabledOutputs = Array.from(
    new Map(
      endNodes
        .flatMap((n) => n.outputs ?? [])
        .filter((o) => o.enabled)
        .map((o) => [o.key, o])
    ).values()
  )
  const errors = template.validation?.errors ?? []
  const warnings = template.validation?.warnings ?? []

  return (
    <Sheet open={true} onOpenChange={onOpenChange}>
      <SheetContent
        side="right"
        className="flex w-full flex-col gap-0 overflow-hidden p-0 sm:max-w-xl"
      >
        {/* Top Scenario Color Strip */}
        <div
          className={cn("h-1.5 w-full shrink-0", info.scenarioMeta.stripeClass)}
        />

        {/* Header */}
        <SheetHeader className="gap-2 border-b px-5 pt-4 pb-3.5 pr-12">
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={cn(
                "inline-flex size-6 shrink-0 items-center justify-center rounded-md",
                info.scenarioMeta.iconBoxClass
              )}
            >
              <ScenarioIcon className="size-3.5" />
            </span>
            <Badge
              variant="outline"
              className={cn("h-5 px-2 text-[11px]", info.scenarioMeta.badgeClass)}
            >
              {info.scenarioMeta.shortLabel}
            </Badge>
            {info.spotlightBadge && (
              <Badge
                variant="outline"
                className="h-5 gap-1 border-amber-500/35 bg-amber-500/10 px-2 text-[11px] text-amber-800 dark:text-amber-300"
              >
                <Sparkles className="size-3" />
                推荐主力
              </Badge>
            )}
            {template.is_builtin ? (
              <Badge variant="secondary" className="h-5 px-2 text-[11px]">
                系统内置（只读）
              </Badge>
            ) : (
              <Badge
                variant="outline"
                className="h-5 border-blue-500/35 bg-blue-500/10 px-2 text-[11px] text-blue-700 dark:text-blue-300"
              >
                自定义模板
              </Badge>
            )}
          </div>

          <div className="flex items-start justify-between gap-2">
            <SheetTitle className="text-base leading-snug">
              {info.title}
            </SheetTitle>
            <Button
              type="button"
              size="sm"
              variant={pinned ? "secondary" : "outline"}
              className={cn(
                "h-7 shrink-0 gap-1 px-2 text-xs",
                pinned &&
                  "border-amber-500/35 bg-amber-500/10 text-amber-700 hover:bg-amber-500/20 dark:text-amber-300"
              )}
              onClick={() => onTogglePin(template)}
            >
              <Star
                className={cn(
                  "size-3.5",
                  pinned && "fill-amber-400 text-amber-500"
                )}
              />
              {pinned ? "已置顶" : "置顶"}
            </Button>
          </div>

          {info.rawName !== info.title && (
            <p className="text-[11px] leading-normal text-muted-foreground">
              完整名称：{info.rawName}
            </p>
          )}
          <SheetDescription className="text-xs leading-relaxed">
            {template.description || info.tagline}
          </SheetDescription>
        </SheetHeader>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
          {/* Capability Chips + Step Summary */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center gap-1.5">
              {specChips.map((chip) => (
                <span
                  key={chip.label}
                  className={cn(
                    "inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium",
                    SPEC_CHIP_TONE_CLASSES[chip.tone]
                  )}
                >
                  {chip.label}
                </span>
              ))}
              {!template.prelabel_compatible && template.is_valid && (
                <span className="inline-flex items-center gap-1 rounded-md border border-slate-500/35 bg-slate-500/10 px-2 py-0.5 text-[11px] font-medium text-slate-700 dark:text-slate-300">
                  <GitBranch className="size-3" />
                  仅画布编排（不可直连批处理）
                </span>
              )}
            </div>

            <div className="rounded-lg border bg-muted/25 p-2.5">
              <div className="mb-1.5 text-[11px] font-medium text-muted-foreground">
                核心流转阶段
              </div>
              <PipelineFlowPills steps={flowSteps} maxVisible={8} />
            </div>
          </div>

          {/* Enlarged Topology Preview */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold">完整节点拓扑</h3>
              <span className="text-[11px] text-muted-foreground tabular-nums">
                {template.node_count} 节点 · {template.graph.edges.length} 连线
              </span>
            </div>
            <MiniTopology
              graph={template.graph}
              catalog={catalog}
              className="h-56"
            />
          </div>

          {/* Validation Errors / Warnings (only when present) */}
          {(errors.length > 0 || warnings.length > 0) && (
            <div className="space-y-2">
              {errors.length > 0 && (
                <div className="rounded-lg border border-destructive/35 bg-destructive/5 p-3 text-xs text-destructive">
                  <div className="mb-1 flex items-center gap-1.5 font-semibold">
                    <AlertCircle className="size-3.5" />
                    当前为草稿状态（{errors.length} 项校验未通过）
                  </div>
                  <ul className="list-disc space-y-0.5 pl-4 text-[11px]">
                    {errors.slice(0, 4).map((e, i) => (
                      <li key={i}>{e.message}</li>
                    ))}
                  </ul>
                </div>
              )}
              {warnings.length > 0 && (
                <div className="rounded-lg border border-amber-500/35 bg-amber-500/5 p-3 text-xs text-amber-800 dark:text-amber-200">
                  <div className="mb-1 flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="size-3.5" />
                    提示（{warnings.length}）
                  </div>
                  <ul className="list-disc space-y-0.5 pl-4 text-[11px]">
                    {warnings.slice(0, 3).map((w, i) => (
                      <li key={i}>{w.message}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {/* Non-compatible reasons if valid DAG */}
          {template.is_valid &&
            !template.prelabel_compatible &&
            (template.validation?.prelabel?.reasons?.length ?? 0) > 0 && (
              <div className="rounded-lg border bg-muted/35 p-3 text-xs text-muted-foreground">
                <div className="mb-1 font-medium text-foreground">
                  为何暂不可直连智能预标注
                </div>
                <ul className="list-disc space-y-0.5 pl-4 text-[11px]">
                  {template.validation.prelabel.reasons.map((r, idx) => (
                    <li key={idx}>{r}</li>
                  ))}
                </ul>
              </div>
            )}

          {/* Inputs & Outputs Summary */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg border bg-card p-3">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold">
                <ArrowDownToLine className="size-3.5 text-emerald-600" />
                所需输入
              </div>
              {enabledInputs.length === 0 ? (
                <p className="text-[11px] text-muted-foreground">仅需目标图片</p>
              ) : (
                <div className="flex flex-wrap gap-1">
                  {enabledInputs.map((inp) => (
                    <Badge
                      key={inp.key}
                      variant="secondary"
                      className="text-[10px] font-normal"
                    >
                      {inp.label || inp.key}
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded-lg border bg-card p-3">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold">
                <ArrowUpFromLine className="size-3.5 text-primary" />
                输出产物
              </div>
              {enabledOutputs.length === 0 ? (
                <p className="text-[11px] text-muted-foreground">检测框结果</p>
              ) : (
                <div className="flex flex-wrap gap-1">
                  {enabledOutputs.map((out) => (
                    <Badge
                      key={out.key}
                      variant="secondary"
                      className="text-[10px] font-normal"
                    >
                      {out.label || out.key}
                    </Badge>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Ordered Processing Nodes */}
          {processingNodes.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-xs font-semibold">
                执行节点清单（{processingNodes.length}）
              </h3>
              <ol className="space-y-1.5">
                {processingNodes.map((node, idx) => {
                  const spec = getNodeSpec(
                    node.type as PipelineNodeType,
                    catalog
                  )
                  const accent = getNodeAccent(
                    node.type as PipelineNodeType,
                    catalog
                  )
                  const NodeIcon = getNodeIcon(node.type as PipelineNodeType)
                  return (
                    <li
                      key={node.id}
                      className="flex items-center gap-2.5 rounded-lg border bg-muted/20 px-2.5 py-2"
                    >
                      <span className="w-4 shrink-0 text-center text-[10px] font-medium text-muted-foreground tabular-nums">
                        {idx + 1}
                      </span>
                      <span
                        className={cn(
                          "inline-flex size-6 shrink-0 items-center justify-center rounded-md",
                          accent.iconBox
                        )}
                      >
                        <NodeIcon className="size-3.5" />
                      </span>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-medium">
                          {node.title || spec.short_name}
                        </div>
                      </div>
                      <Badge
                        variant="outline"
                        className="shrink-0 text-[10px] font-normal text-muted-foreground"
                      >
                        {spec.short_name}
                      </Badge>
                    </li>
                  )
                })}
              </ol>
            </div>
          )}

          {/* Tags & Metadata */}
          <Separator />
          <div className="space-y-2 text-[11px] text-muted-foreground">
            {template.tags.length > 0 && (
              <div className="flex flex-wrap items-center gap-1">
                <span className="mr-1 text-foreground/80">标签：</span>
                {template.tags.map((tag) => (
                  <Badge
                    key={tag}
                    variant="outline"
                    className="h-5 px-1.5 text-[10px] font-normal"
                  >
                    {tag}
                  </Badge>
                ))}
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>最近更新：{formatDateTime(template.updated_at)}</span>
              {template.builtin_key && (
                <code className="rounded bg-muted px-1.5 py-0.5 text-[10px]">
                  {template.builtin_key}
                </code>
              )}
            </div>
          </div>
        </div>

        {/* Sticky Footer Actions */}
        <SheetFooter className="flex-row flex-wrap items-center gap-2 border-t bg-muted/20 px-5 py-3">
          {template.prelabel_compatible && (
            <Button size="sm" className="flex-1 gap-1.5" asChild>
              <Link to={newPrelabelFromPipelinePath(template.id)}>
                <Play className="size-3.5" />
                用此流水线发起预标注
              </Link>
            </Button>
          )}
          {template.prelabel_compatible &&
            template.model_keys.includes("yolo") && (
              <Button size="sm" variant="secondary" className="gap-1.5" asChild>
                <Link to={newCICDFromPipelinePath(template.id)}>
                  <RefreshCw className="size-3.5" />
                  发起模型 CI/CD
                </Link>
              </Button>
            )}
          <Button
            size="sm"
            variant={template.prelabel_compatible ? "outline" : "default"}
            className={cn(
              "gap-1.5",
              !template.prelabel_compatible && "flex-1"
            )}
            asChild
          >
            <Link to={pipelineEditorPath(template.id)}>
              {template.is_builtin ? (
                <>
                  <Eye className="size-3.5" />
                  查看完整画布
                </>
              ) : (
                <>
                  <Pencil className="size-3.5" />
                  进入画布编辑
                </>
              )}
            </Link>
          </Button>
          <Button
            type="button"
            size="icon"
            variant="outline"
            className="size-8"
            title="复制为自定义模板"
            disabled={busy}
            onClick={() => onClone(template)}
          >
            <Copy className="size-3.5" />
          </Button>
          <Button
            type="button"
            size="icon"
            variant="outline"
            className="size-8"
            title="导出 JSON"
            onClick={() => onExport(template)}
          >
            <Download className="size-3.5" />
          </Button>
          {!template.is_builtin && (
            <Button
              type="button"
              size="icon"
              variant="outline"
              className="size-8 text-destructive hover:bg-destructive/10 hover:text-destructive"
              title="删除模板"
              disabled={busy}
              onClick={() => {
              onOpenChange(false)
              onDelete(template)
            }}
            >
              <Trash2 className="size-3.5" />
            </Button>
          )}
        </SheetFooter>
      </SheetContent>
    </Sheet>
  )
}
