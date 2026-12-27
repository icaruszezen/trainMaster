import type { ReactNode, Ref } from "react"
import { Link } from "react-router"
import {
  ArrowBigRightDash,
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Download,
  Ellipsis,
  EyeOff,
  Flame,
  Hand,
  Keyboard,
  Layers,
  MousePointer2,
  PanelLeft,
  PanelRight,
  Redo2,
  RefreshCw,
  RotateCcw,
  SkipForward,
  Square,
  Tags,
  Trash2,
  Undo2,
} from "lucide-react"

import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Toggle } from "@/components/ui/toggle"
import { ToggleGroup } from "@/components/ui/toggle-group"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import type { SaverState } from "@/features/annotation/autosave"
import type { ViewOptions } from "@/features/annotation/editor-common"
import { focusCanvas, type Tool } from "@/features/annotation/shortcuts"
import {
  PositionField,
  SaveStatus,
  ToolbarSeparator,
  ToolButton,
  ToolToggle,
  ViewPopover,
  ViewSwitch,
  ZoomControls,
} from "@/features/annotation/toolbar-parts"
import {
  HeatmapLegendBar,
} from "@/features/prelabel/components/heatmap-controls"
import {
  AI_BUCKET_META,
  formatRiskScore,
  isAIBucket,
} from "@/features/reviews/ai-triage"
import type { ReviewAIBucket } from "@/features/reviews/api"
import { cn } from "@/lib/utils"

export type ReviewHeatmapMode = "off" | "overlay" | "heatmap"

type ReviewToolbarProps = {
  backTo: string
  backLabel: string
  fileName: string
  path: string
  /** 当前图片的 AI 漏检分桶标签与风险分（仅预标注分桶任务携带）。 */
  aiBucket?: ReviewAIBucket | ""
  aiRiskScore?: number
  /** 当前图片在筛选结果中的位置（从 0 开始），不满足筛选条件时为 null。 */
  position: number | null
  total: number | null
  positionRef: Ref<HTMLInputElement>
  onGoto: (index: number) => void
  canPrev: boolean
  canNext: boolean
  navigating: boolean
  onPrev: () => void
  onNext: () => void
  onNextPending: () => void
  tool: Tool
  onToolChange: (tool: Tool) => void
  readOnly: boolean
  canUndo: boolean
  canRedo: boolean
  onUndo: () => void
  onRedo: () => void
  canClearAll: boolean
  onClearAll: () => void
  zoom: number | null
  onZoom: (direction: 1 | -1) => void
  onFit: () => void
  onActualSize: () => void
  view: ViewOptions
  onViewChange: (view: ViewOptions) => void
  /** 用虚线显示审图标注中已经没有的模型识别框。 */
  showPredictions: boolean
  onShowPredictionsChange: (value: boolean) => void
  /** 当前图片携带智能预标注异常热力图时的画布叠加控制。 */
  heatmapUrl?: string | null
  heatmapMode?: ReviewHeatmapMode
  onHeatmapModeChange?: (mode: ReviewHeatmapMode) => void
  heatmapOpacity?: number
  onHeatmapOpacityChange?: (opacity: number) => void
  heatmapMaxScore?: number | null
  heatmapModel?: string
  autoAdvance: boolean
  onAutoAdvanceChange: (value: boolean) => void
  saveState: SaverState
  savedAt: Date | null
  onRetrySave: () => void
  canReset: boolean
  onReset: () => void
  onReload: () => void
  /** 管理候选类别的页面（模型所属项目的类别列表）；没有时为 null。 */
  classesPath: string | null
  onHelp: () => void
  onOpenImages: () => void
  onOpenPanel: () => void
  /** 编辑器之外的操作（如本地审图程序的“导出审图结果”），放在保存状态旁。 */
  actions?: ReactNode
  mod: string
}

/** 审图编辑器顶部的工具栏：图片切换、工具、撤销、缩放、视图设置、保存状态。 */
export function ReviewToolbar(props: ReviewToolbarProps) {
  const {
    fileName,
    path,
    canPrev,
    canNext,
    navigating,
    tool,
    onToolChange,
    readOnly,
    mod,
  } = props

  return (
    <div className="flex shrink-0 flex-wrap items-center gap-x-1 gap-y-1 border-b bg-background px-2 py-1.5">
      {/* 第一组：返回、图片列表、文件名与位置、上一张 / 下一张 */}
      <div className="flex min-w-0 flex-1 items-center gap-1 md:flex-none">
        <ToolButton label={props.backLabel} asChild>
          <Link to={props.backTo}>
            <ArrowLeft />
          </Link>
        </ToolButton>
        <ToolButton
          label="图片列表"
          onClick={props.onOpenImages}
          className="xl:hidden"
        >
          <PanelLeft />
        </ToolButton>
        <div className="flex min-w-0 flex-1 flex-col px-1 md:w-52 md:flex-none xl:w-64">
          <div className="flex min-w-0 items-center gap-1.5">
            <span className="truncate text-sm leading-5 font-medium" title={path}>
              {fileName}
            </span>
            {isAIBucket(props.aiBucket) && (
              <span
                className={cn(
                  "shrink-0 rounded border px-1 py-0 text-[10px] leading-4 font-medium tabular-nums",
                  AI_BUCKET_META[props.aiBucket].badge
                )}
                title={AI_BUCKET_META[props.aiBucket].description}
              >
                {AI_BUCKET_META[props.aiBucket].shortLabel}
                {typeof props.aiRiskScore === "number" && props.aiRiskScore > 0
                  ? ` ${formatRiskScore(props.aiRiskScore)}`
                  : ""}
              </span>
            )}
          </div>
          <PositionField
            position={props.position}
            total={props.total}
            inputRef={props.positionRef}
            onGoto={props.onGoto}
          />
        </div>
        <ToolButton
          label="上一张"
          keys={["A"]}
          onClick={props.onPrev}
          disabled={!canPrev || navigating}
        >
          <ChevronLeft />
        </ToolButton>
        <ToolButton
          label="下一张"
          keys={["D"]}
          onClick={props.onNext}
          disabled={!canNext || navigating}
        >
          {navigating ? <Spinner /> : <ChevronRight />}
        </ToolButton>
        <ToolButton
          label="下一张待审核"
          keys={["Shift+D"]}
          onClick={props.onNextPending}
          disabled={navigating}
          className="hidden sm:inline-flex"
        >
          <SkipForward />
        </ToolButton>
        <AutoAdvanceToggle
          pressed={props.autoAdvance}
          onPressedChange={props.onAutoAdvanceChange}
        />
      </div>

      <ToolbarSeparator />

      {/* 第二组：工具、撤销、缩放、视图 */}
      <div className="order-last flex w-full [scrollbar-width:none] items-center gap-1 overflow-x-auto md:order-none md:w-auto md:overflow-visible">
        <ToggleGroup
          type="single"
          size="sm"
          value={tool}
          onValueChange={(value) => value && onToolChange(value as Tool)}
          aria-label="工具"
        >
          <ToolToggle value="select" label="选择 / 编辑" keys={["V"]}>
            <MousePointer2 />
          </ToolToggle>
          <ToolToggle
            value="rect"
            label="画矩形框"
            keys={["W"]}
            disabled={readOnly}
          >
            <Square />
          </ToolToggle>
          <ToolToggle
            value="pan"
            label="平移画面（或右键拖动 / 按住空格）"
            keys={[]}
          >
            <Hand />
          </ToolToggle>
        </ToggleGroup>
        <ToolbarSeparator />
        <ToolButton
          label="撤销"
          keys={[`${mod}+Z`]}
          onClick={props.onUndo}
          disabled={!props.canUndo}
        >
          <Undo2 />
        </ToolButton>
        <ToolButton
          label="重做"
          keys={[`${mod}+Shift+Z`]}
          onClick={props.onRedo}
          disabled={!props.canRedo}
        >
          <Redo2 />
        </ToolButton>
        <ToolButton
          label="清空当前图所有框"
          keys={["Shift+C"]}
          onClick={(event) => {
            focusCanvas(event.currentTarget)
            props.onClearAll()
          }}
          disabled={!props.canClearAll}
          className="enabled:hover:text-destructive"
        >
          <Trash2 />
        </ToolButton>
        <ToolbarSeparator />
        <ZoomControls
          zoom={props.zoom}
          onZoom={props.onZoom}
          onFit={props.onFit}
          onActualSize={props.onActualSize}
          mod={mod}
        />
        <ViewPopover view={props.view} onChange={props.onViewChange}>
          <ViewSwitch
            id="view-predictions"
            label="虚线显示被修改的识别框"
            checked={props.showPredictions}
            onCheckedChange={props.onShowPredictionsChange}
          />
          {props.heatmapUrl && props.onHeatmapModeChange && (
            <ViewSwitch
              id="view-heatmap"
              label="画布叠加异常热力图"
              checked={props.heatmapMode !== "off"}
              onCheckedChange={(checked) =>
                props.onHeatmapModeChange?.(checked ? "overlay" : "off")
              }
            />
          )}
        </ViewPopover>
        {props.heatmapUrl &&
          props.onHeatmapModeChange &&
          props.onHeatmapOpacityChange && (
            <ReviewHeatmapPopover
              url={props.heatmapUrl}
              fileName={fileName}
              mode={props.heatmapMode ?? "overlay"}
              onModeChange={props.onHeatmapModeChange}
              opacity={props.heatmapOpacity ?? 0.55}
              onOpacityChange={props.onHeatmapOpacityChange}
              maxScore={props.heatmapMaxScore}
              model={props.heatmapModel}
            />
          )}
        <div className="ml-auto flex items-center gap-1 md:hidden">
          <MoreMenu {...props} />
          <ToolButton label="审核状态与目标" onClick={props.onOpenPanel}>
            <PanelRight />
          </ToolButton>
        </div>
      </div>

      {/* 第三组：保存状态、编辑器之外的操作、更多 */}
      <div className="flex items-center gap-1 md:ml-auto">
        <SaveStatus
          state={props.saveState}
          savedAt={props.savedAt}
          onRetry={props.onRetrySave}
        />
        {props.actions}
        <div className="hidden items-center gap-1 md:flex">
          <MoreMenu {...props} />
          <ToolButton label="快捷键" keys={["?"]} onClick={props.onHelp}>
            <Keyboard />
          </ToolButton>
          <ToolButton
            label="审核状态与目标"
            onClick={props.onOpenPanel}
            className="lg:hidden"
          >
            <PanelRight />
          </ToolButton>
        </div>
      </div>
    </div>
  )
}

/** “标记后自动跳到下一张”的开关（记在浏览器中）。 */
function AutoAdvanceToggle({
  pressed,
  onPressedChange,
}: {
  pressed: boolean
  onPressedChange: (pressed: boolean) => void
}) {
  const label = pressed
    ? "标记后自动跳到下一张：开"
    : "标记后自动跳到下一张：关"
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Toggle
          size="sm"
          pressed={pressed}
          onPressedChange={onPressedChange}
          aria-label="标记后自动跳到下一张"
          className="px-2 data-[state=on]:text-primary"
        >
          <ArrowBigRightDash />
        </Toggle>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  )
}

function MoreMenu(props: ReviewToolbarProps) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label="更多操作">
          <Ellipsis />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-60">
        <DropdownMenuItem onSelect={props.onReset} disabled={!props.canReset}>
          <RotateCcw />
          恢复模型识别结果
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={props.onReload}>
          <RefreshCw />
          重新读取审图标注
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        {props.classesPath && (
          <DropdownMenuItem asChild>
            <Link to={props.classesPath}>
              <Tags />
              在项目中管理类别
            </Link>
          </DropdownMenuItem>
        )}
        <DropdownMenuItem onSelect={props.onHelp}>
          <Keyboard />
          快捷键说明
          <DropdownMenuShortcut>?</DropdownMenuShortcut>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function ReviewHeatmapPopover({
  url,
  fileName,
  mode,
  onModeChange,
  opacity,
  onOpacityChange,
  maxScore,
  model,
}: {
  url: string
  fileName: string
  mode: ReviewHeatmapMode
  onModeChange: (mode: ReviewHeatmapMode) => void
  opacity: number
  onOpacityChange: (opacity: number) => void
  maxScore?: number | null
  model?: string
}) {
  const active = mode !== "off"
  return (
    <Popover>
      <Tooltip>
        <TooltipTrigger asChild>
          <PopoverTrigger asChild>
            <Button
              variant="ghost"
              size="sm"
              aria-label="异常热力图显示设置"
              className={cn(
                "h-7 gap-1 px-2 text-xs",
                active &&
                  "bg-orange-500/15 text-orange-600 hover:bg-orange-500/20 hover:text-orange-700 dark:text-orange-400"
              )}
            >
              <Flame className="size-3.5" />
              <span className="hidden sm:inline">
                {mode === "off"
                  ? "热图"
                  : mode === "heatmap"
                    ? "纯热图"
                    : `热图 ${Math.round(opacity * 100)}%`}
              </span>
            </Button>
          </PopoverTrigger>
        </TooltipTrigger>
        <TooltipContent>异常热力图叠层与透明度设置</TooltipContent>
      </Tooltip>
      <PopoverContent align="start" className="grid w-72 gap-3 text-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium">
            <Flame className="size-3.5 text-orange-500" />
            画布异常热力图
          </span>
          <a
            href={url}
            download={`${fileName}-heatmap.png`}
            className="inline-flex items-center gap-1 text-[11px] text-primary underline-offset-4 hover:underline"
          >
            <Download className="size-3" />
            下载
          </a>
        </div>

        <div className="grid grid-cols-3 gap-1 rounded-md border bg-muted/30 p-0.5 text-[11px]">
          {(
            [
              { key: "off", label: "隐藏", icon: EyeOff },
              { key: "overlay", label: "叠加", icon: Layers },
              { key: "heatmap", label: "纯热图", icon: Flame },
            ] as const
          ).map((item) => {
            const Icon = item.icon
            const selected = mode === item.key
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => onModeChange(item.key)}
                className={cn(
                  "inline-flex items-center justify-center gap-1 rounded px-2 py-1 font-medium transition",
                  selected
                    ? item.key === "off"
                      ? "bg-background text-foreground shadow-xs"
                      : "bg-orange-600 text-white shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                <Icon className="size-3" />
                {item.label}
              </button>
            )
          })}
        </div>

        {mode === "overlay" && (
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span>叠加透明度</span>
              <span className="font-mono tabular-nums">
                {Math.round(opacity * 100)}%
              </span>
            </div>
            <Slider
              aria-label="异常热力图透明度"
              min={0}
              max={100}
              step={5}
              value={[Math.round(opacity * 100)]}
              onValueChange={([v]) => onOpacityChange((v ?? 55) / 100)}
            />
          </div>
        )}

        <HeatmapLegendBar maxScore={maxScore} model={model} compact />
      </PopoverContent>
    </Popover>
  )
}

