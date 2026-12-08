import { useMemo, useState } from "react"
import { Link } from "react-router"
import {
  Check,
  ChevronRight,
  ExternalLink,
  Search,
  Sparkles,
  Star,
  Workflow,
  X,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { PipelineFlowPills } from "@/features/pipelines/components/pipeline-flow-pills"
import { PIPELINES_PATH } from "@/features/pipelines/paths"
import {
  buildTemplateFlowSteps,
  extractTemplateSpecChips,
  getSpotlightRank,
  getTemplateDisplayInfo,
  getTemplateScenario,
  isSpotlightTemplate,
  PIPELINE_SCENARIO_ORDER,
  PIPELINE_SCENARIOS,
  SPEC_CHIP_TONE_CLASSES,
  usePinnedPipelines,
  type PipelineScenarioKey,
} from "@/features/pipelines/presentation"
import type { NodeSpec, PipelineTemplate } from "@/features/pipelines/types"
import { cn } from "@/lib/utils"

type SelectorTab = "featured" | "all" | PipelineScenarioKey

type Props = {
  templates: PipelineTemplate[]
  catalog?: NodeSpec[]
  selectedTemplateId: number | null
  onSelect: (tpl: PipelineTemplate) => void
}

/**
 * Compact, scenario-colored AI pipeline selector embedded in NewPrelabelJobPage.
 * Shares scenario classification, step-flow pills, and localStorage pins with /ai/pipelines.
 */
export function PrelabelPipelineSelector({
  templates,
  catalog,
  selectedTemplateId,
  onSelect,
}: Props) {
  const [tab, setTab] = useState<SelectorTab>("featured")
  const [search, setSearch] = useState("")
  const { pinnedIds, isPinned, togglePin } = usePinnedPipelines()

  const pinnedSet = useMemo(() => new Set(pinnedIds), [pinnedIds])

  const featuredTemplates = useMemo(() => {
    const picked = templates.filter(
      (t) =>
        !t.is_builtin ||
        pinnedSet.has(t.id) ||
        isSpotlightTemplate(t) ||
        t.id === selectedTemplateId
    )
    return picked.sort((a, b) => {
      const aPin = pinnedSet.has(a.id)
      const bPin = pinnedSet.has(b.id)
      if (aPin !== bPin) return aPin ? -1 : 1
      if (a.is_builtin !== b.is_builtin) return a.is_builtin ? 1 : -1
      const aRank = getSpotlightRank(a)
      const bRank = getSpotlightRank(b)
      if (aRank !== bRank) return aRank - bRank
      return a.id - b.id
    })
  }, [templates, pinnedSet, selectedTemplateId])

  const scenarioCounts = useMemo(() => {
    const map: Record<PipelineScenarioKey, number> = {
      yolo_triage: 0,
      ok_anomaly: 0,
      zero_ok: 0,
      dag_demo: 0,
    }
    for (const tpl of templates) {
      map[getTemplateScenario(tpl)] += 1
    }
    return map
  }, [templates])

  const activeScenarioKeys = useMemo(
    () => PIPELINE_SCENARIO_ORDER.filter((k) => scenarioCounts[k] > 0),
    [scenarioCounts]
  )

  const trimmedSearch = search.trim()

  const visibleTemplates = useMemo(() => {
    const q = trimmedSearch.toLowerCase()
    if (q) {
      return templates.filter((tpl) => {
        const info = getTemplateDisplayInfo(tpl)
        return (
          info.title.toLowerCase().includes(q) ||
          info.tagline.toLowerCase().includes(q) ||
          info.scenarioMeta.label.toLowerCase().includes(q) ||
          tpl.name.toLowerCase().includes(q) ||
          tpl.description.toLowerCase().includes(q) ||
          tpl.tags.some((tag) => tag.toLowerCase().includes(q)) ||
          tpl.model_keys.some((mk) => mk.toLowerCase().includes(q))
        )
      })
    }

    if (tab === "featured") {
      return featuredTemplates.length > 0 ? featuredTemplates : templates
    }
    if (tab === "all") {
      return [...templates].sort((a, b) => {
        const aPin = pinnedSet.has(a.id)
        const bPin = pinnedSet.has(b.id)
        if (aPin !== bPin) return aPin ? -1 : 1
        if (a.is_builtin !== b.is_builtin) return a.is_builtin ? 1 : -1
        const aRank = getSpotlightRank(a)
        const bRank = getSpotlightRank(b)
        if (aRank !== bRank) return aRank - bRank
        return a.id - b.id
      })
    }
    return templates
      .filter((t) => getTemplateScenario(t) === tab)
      .sort((a, b) => getSpotlightRank(a) - getSpotlightRank(b))
  }, [trimmedSearch, tab, templates, featuredTemplates, pinnedSet])

  const hiddenCount =
    !trimmedSearch && tab === "featured"
      ? Math.max(0, templates.length - visibleTemplates.length)
      : 0

  if (templates.length === 0) return null

  return (
    <div className="grid gap-3 border-t pt-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Workflow className="size-4 text-primary" />
          <span className="text-sm font-semibold">AI 流水线模板</span>
          <Badge variant="secondary" className="text-[10px] tabular-nums">
            {templates.length} 套可用
          </Badge>
        </div>
        <Link
          to={PIPELINES_PATH}
          className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
        >
          前往 AI流水线 编排与管理
          <ExternalLink className="size-3" />
        </Link>
      </div>

      {/* Mini Filter Bar + Search */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setTab("featured")
              setSearch("")
            }}
            className={cn(
              "inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition",
              !trimmedSearch && tab === "featured"
                ? "border-amber-500/50 bg-amber-500/12 text-amber-800 dark:text-amber-200"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            )}
          >
            <Sparkles className="size-3 text-amber-500" />
            <span>推荐与常用</span>
            <span className="text-[10px] tabular-nums opacity-75">
              {featuredTemplates.length}
            </span>
          </button>

          <button
            type="button"
            onClick={() => {
              setTab("all")
              setSearch("")
            }}
            className={cn(
              "inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition",
              !trimmedSearch && tab === "all"
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            )}
          >
            <span>全部</span>
            <span className="text-[10px] tabular-nums opacity-80">
              {templates.length}
            </span>
          </button>

          {activeScenarioKeys.map((key) => {
            const meta = PIPELINE_SCENARIOS[key]
            const Icon = meta.icon
            const active = !trimmedSearch && tab === key
            return (
              <button
                key={key}
                type="button"
                onClick={() => {
                  setTab(key)
                  setSearch("")
                }}
                className={cn(
                  "inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition",
                  active
                    ? meta.pillActiveClass
                    : "border-border bg-card text-muted-foreground hover:text-foreground"
                )}
              >
                <Icon className="size-3 shrink-0" />
                <span>{meta.shortLabel}</span>
                <span className="text-[10px] tabular-nums opacity-75">
                  {scenarioCounts[key]}
                </span>
              </button>
            )
          })}
        </div>

        <div className="relative w-full sm:w-48">
          <Search className="pointer-events-none absolute top-1/2 left-2 size-3 -translate-y-1/2 text-muted-foreground" />
          <Input
            className="h-7 pr-6 pl-7 text-xs"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="筛选流水线…"
            aria-label="筛选 AI 流水线模板"
          />
          {search && (
            <button
              type="button"
              onClick={() => setSearch("")}
              aria-label="清空筛选"
              className="absolute top-1/2 right-1.5 -translate-y-1/2 text-muted-foreground hover:text-foreground"
            >
              <X className="size-3" />
            </button>
          )}
        </div>
      </div>

      {/* Cards Grid */}
      {visibleTemplates.length === 0 ? (
        <div className="flex items-center justify-between rounded-lg border border-dashed bg-muted/20 px-3 py-4 text-xs text-muted-foreground">
          <span>没有匹配「{trimmedSearch}」的兼容 AI 流水线模板</span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 text-xs"
            onClick={() => setSearch("")}
          >
            清空搜索
          </Button>
        </div>
      ) : (
        <div className="grid gap-2.5 md:grid-cols-2 lg:grid-cols-3">
          {visibleTemplates.map((tpl) => {
            const isSelected = selectedTemplateId === tpl.id
            const pinned = isPinned(tpl.id)
            const info = getTemplateDisplayInfo(tpl)
            const ScenarioIcon = info.scenarioMeta.icon
            const flowSteps = buildTemplateFlowSteps(tpl, catalog)
            const specChips = extractTemplateSpecChips(tpl)

            return (
              <div key={tpl.id} className="relative">
                <button
                  type="button"
                  onClick={() => onSelect(tpl)}
                  className={cn(
                    "relative flex h-full w-full flex-col gap-2 overflow-hidden rounded-xl border py-3 pr-9 pl-4 text-left transition",
                    isSelected
                      ? info.scenarioMeta.selectedCardClass
                      : cn("bg-card", info.scenarioMeta.cardHoverClass)
                  )}
                >
                  <div
                    aria-hidden
                    className={cn(
                      "absolute inset-y-0 left-0 w-[3.5px]",
                      info.scenarioMeta.stripeClass
                    )}
                  />

                  {/* Title & Scenario */}
                  <div className="flex items-start gap-2">
                    <span
                      className={cn(
                        "mt-0.5 inline-flex size-6 shrink-0 items-center justify-center rounded-md",
                        info.scenarioMeta.iconBoxClass
                      )}
                    >
                      <ScenarioIcon className="size-3.5" />
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span
                          title={info.rawName}
                          className="line-clamp-2 text-xs font-semibold leading-snug text-foreground"
                        >
                          {info.title}
                        </span>
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1">
                        {isSelected && (
                          <Badge className="h-4 gap-0.5 px-1.5 text-[10px]">
                            <Check className="size-2.5" />
                            已选用
                          </Badge>
                        )}
                        {info.spotlightBadge && (
                          <Badge
                            variant="outline"
                            className="h-4 border-amber-500/35 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
                          >
                            主力推荐
                          </Badge>
                        )}
                        {!tpl.is_builtin && (
                          <Badge
                            variant="outline"
                            className="h-4 border-blue-500/35 bg-blue-500/10 px-1.5 text-[10px] text-blue-700 dark:text-blue-300"
                          >
                            自定义
                          </Badge>
                        )}
                        <Badge
                          variant="outline"
                          className={cn(
                            "h-4 px-1.5 text-[10px]",
                            info.scenarioMeta.badgeClass
                          )}
                        >
                          {info.scenarioMeta.shortLabel}
                        </Badge>
                      </div>
                    </div>
                  </div>

                  {/* Tagline */}
                  <p className="line-clamp-2 text-[11px] leading-relaxed text-muted-foreground">
                    {info.tagline}
                  </p>

                  {/* Compact Step Pills */}
                  <div className="rounded-md border border-border/60 bg-muted/25 px-2 py-1.5">
                    <PipelineFlowPills steps={flowSteps} maxVisible={4} compact />
                  </div>

                  {/* Differentiating Spec Chips */}
                  <div className="mt-auto flex flex-wrap items-center gap-1 pt-0.5">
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
                  </div>
                </button>

                {/* Sibling Star Pin button (valid non-nested interactive control) */}
                <button
                  type="button"
                  title={pinned ? "取消置顶常用" : "置顶到常用"}
                  aria-label={pinned ? "取消置顶常用" : "置顶到常用"}
                  onClick={() => togglePin(tpl.id)}
                  className={cn(
                    "absolute top-2.5 right-2 inline-flex size-6 items-center justify-center rounded-md transition",
                    pinned
                      ? "text-amber-500 hover:bg-amber-500/15"
                      : "text-muted-foreground/45 hover:bg-muted hover:text-amber-500"
                  )}
                >
                  <Star className={cn("size-3.5", pinned && "fill-amber-400")} />
                </button>
              </div>
            )
          })}
        </div>
      )}

      {/* Quick expand button when in Featured default tab */}
      {hiddenCount > 0 && (
        <div className="flex justify-center">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 gap-1 text-xs text-muted-foreground hover:text-foreground"
            onClick={() => setTab("all")}
          >
            展开其余 {hiddenCount} 套内置场景模板
            <ChevronRight className="size-3.5" />
          </Button>
        </div>
      )}
    </div>
  )
}
