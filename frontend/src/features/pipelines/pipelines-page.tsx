import { useMemo, useRef, useState } from "react"
import { Link, useNavigate } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertCircle,
  BrainCircuit,
  ChevronDown,
  Layers,
  LayoutGrid,
  List,
  Plus,
  Search,
  Sparkles,
  Star,
  Upload,
  Workflow,
  X,
} from "lucide-react"
import { toast } from "sonner"

import { PageHeader } from "@/components/page-header"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import {
  clonePipelineTemplate,
  deletePipelineTemplate,
  exportPipelineTemplate,
  importPipelineTemplate,
  pipelineKeys,
  pipelineNodeCatalogQuery,
  pipelineTemplatesQuery,
} from "@/features/pipelines/api"
import { PipelinePreviewDrawer } from "@/features/pipelines/components/pipeline-preview-drawer"
import {
  PipelineTemplateCard,
  PipelineTemplateRow,
} from "@/features/pipelines/components/pipeline-template-card"
import {
  NEW_PIPELINE_PATH,
  pipelineEditorPath,
} from "@/features/pipelines/paths"
import {
  getSpotlightRank,
  getTemplateDisplayInfo,
  getTemplateScenario,
  isSpotlightTemplate,
  PIPELINE_SCENARIO_ORDER,
  PIPELINE_SCENARIOS,
  usePinnedPipelines,
  usePipelineViewMode,
  type PipelineScenarioKey,
} from "@/features/pipelines/presentation"
import type {
  ImportPipelineTemplateInput,
  PipelineTemplate,
} from "@/features/pipelines/types"
import { AI_CONFIG_PATH, PRELABEL_PATH } from "@/features/prelabel/paths"
import { cn } from "@/lib/utils"

type FilterKey = "all" | "mine" | PipelineScenarioKey

export function PipelinesPage() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [search, setSearch] = useState("")
  const [filterKey, setFilterKey] = useState<FilterKey>("all")
  const [viewMode, setViewMode] = usePipelineViewMode()
  const { pinnedIds, isPinned, togglePin } = usePinnedPipelines()

  // Expanded state for Tier 3 collapsible scenario groups (collapsed by default to keep spotlight clear).
  const [expandedGroups, setExpandedGroups] = useState<
    Record<PipelineScenarioKey, boolean>
  >({
    yolo_triage: false,
    ok_anomaly: false,
    zero_ok: false,
    dag_demo: false,
  })

  const [previewTargetId, setPreviewTargetId] = useState<number | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<PipelineTemplate | null>(null)
  const [busyId, setBusyId] = useState<number | null>(null)

  // Import JSON dialog state
  const [importOpen, setImportOpen] = useState(false)
  const [importText, setImportText] = useState("")
  const [importNameOverride, setImportNameOverride] = useState("")
  const [importing, setImporting] = useState(false)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const catalogQ = useQuery(pipelineNodeCatalogQuery())
  const templatesQ = useQuery(pipelineTemplatesQuery())

  const catalog = catalogQ.data?.nodes
  const templates = useMemo(
    () => templatesQ.data?.items ?? [],
    [templatesQ.data]
  )

  const previewTemplate = useMemo(
    () =>
      previewTargetId === null
        ? null
        : (templates.find((t) => t.id === previewTargetId) ?? null),
    [templates, previewTargetId]
  )

  // Tier 1: My custom templates + pinned built-ins
  const myAndPinnedTemplates = useMemo(() => {
    const pinnedRank = new Map<number, number>(
      pinnedIds.map((id, idx) => [id, idx])
    )
    return templates
      .filter((t) => !t.is_builtin || pinnedRank.has(t.id))
      .sort((a, b) => {
        const aPin = pinnedRank.has(a.id)
        const bPin = pinnedRank.has(b.id)
        if (aPin !== bPin) return aPin ? -1 : 1
        if (aPin && bPin) {
          return (pinnedRank.get(a.id) ?? 0) - (pinnedRank.get(b.id) ?? 0)
        }
        if (a.is_builtin !== b.is_builtin) return a.is_builtin ? 1 : -1
        return (
          new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime()
        )
      })
  }, [templates, pinnedIds])

  // Tier 2: Curated flagship spotlight templates
  const spotlightTemplates = useMemo(
    () =>
      templates
        .filter((t) => isSpotlightTemplate(t))
        .sort((a, b) => getSpotlightRank(a) - getSpotlightRank(b)),
    [templates]
  )

  // Tier 3: Remaining built-in templates grouped by business scenario
  const moreBuiltinGroups = useMemo(() => {
    const remaining = templates.filter(
      (t) => t.is_builtin && !isSpotlightTemplate(t)
    )
    return PIPELINE_SCENARIO_ORDER.map((scenarioKey) => ({
      key: scenarioKey,
      meta: PIPELINE_SCENARIOS[scenarioKey],
      items: remaining.filter((t) => getTemplateScenario(t) === scenarioKey),
    })).filter((g) => g.items.length > 0)
  }, [templates])

  const allGroupsExpanded =
    moreBuiltinGroups.length > 0 &&
    moreBuiltinGroups.every((g) => expandedGroups[g.key])

  const filterCounts = useMemo(() => {
    const counts: Record<FilterKey, number> = {
      all: templates.length,
      mine: myAndPinnedTemplates.length,
      yolo_triage: 0,
      ok_anomaly: 0,
      zero_ok: 0,
      dag_demo: 0,
    }
    for (const tpl of templates) {
      counts[getTemplateScenario(tpl)] += 1
    }
    return counts
  }, [templates, myAndPinnedTemplates.length])

  const trimmedSearch = search.trim()
  const isOverviewMode = filterKey === "all" && trimmedSearch === ""

  // Filtered flat list when searching or picking a specific filter pill
  const filteredTemplates = useMemo(() => {
    if (isOverviewMode) return []
    const q = trimmedSearch.toLowerCase()
    const pinnedSet = new Set(pinnedIds)

    const matched = templates.filter((tpl) => {
      if (filterKey === "mine" && tpl.is_builtin && !pinnedSet.has(tpl.id)) {
        return false
      }
      if (
        filterKey !== "all" &&
        filterKey !== "mine" &&
        getTemplateScenario(tpl) !== filterKey
      ) {
        return false
      }
      if (!q) return true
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

    return matched.sort((a, b) => {
      const aPinned = pinnedSet.has(a.id)
      const bPinned = pinnedSet.has(b.id)
      if (aPinned !== bPinned) return aPinned ? -1 : 1
      if (a.is_builtin !== b.is_builtin) return a.is_builtin ? 1 : -1
      const aSpot = getSpotlightRank(a)
      const bSpot = getSpotlightRank(b)
      if (aSpot !== bSpot) return aSpot - bSpot
      return a.id - b.id
    })
  }, [isOverviewMode, trimmedSearch, templates, filterKey, pinnedIds])

  const invalidate = () => {
    void qc.invalidateQueries({ queryKey: pipelineKeys.all })
  }

  const handleTogglePin = (tpl: PipelineTemplate) => {
    const info = getTemplateDisplayInfo(tpl)
    const nowPinned = togglePin(tpl.id)
    if (nowPinned) {
      toast.success(`已将「${info.title}」置顶到常用`)
    } else {
      toast.info(`已取消置顶「${info.title}」`)
    }
  }

  const handleClone = async (tpl: PipelineTemplate) => {
    setBusyId(tpl.id)
    try {
      const cloned = await clonePipelineTemplate(tpl.id)
      invalidate()
      toast.success(`已复制为「${cloned.name}」`)
      navigate(pipelineEditorPath(cloned.id))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "复制模板失败")
    } finally {
      setBusyId(null)
    }
  }

  const handleExport = async (tpl: PipelineTemplate) => {
    try {
      const payload = await exportPipelineTemplate(tpl.id)
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json;charset=utf-8",
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      const safeName =
        tpl.name
          .replace(/[^\w\u4e00-\u9fa5-]+/g, "_")
          .replace(/^_+|_+$/g, "") || `pipeline-${tpl.id}`
      a.download = `${safeName}.pipeline.json`
      a.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
      toast.success("已导出流水线模板 JSON")
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导出失败")
    }
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return
    setBusyId(deleteTarget.id)
    try {
      await deletePipelineTemplate(deleteTarget.id)
      if (previewTargetId === deleteTarget.id) {
        setPreviewTargetId(null)
      }
      invalidate()
      toast.success(`已删除流水线模板「${deleteTarget.name}」`)
      setDeleteTarget(null)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "删除失败")
    } finally {
      setBusyId(null)
    }
  }

  const handleReadImportFile = (file: File) => {
    const reader = new FileReader()
    reader.onload = () => {
      const text = String(reader.result ?? "")
      setImportText(text)
      try {
        const parsed = JSON.parse(text) as { name?: string }
        setImportNameOverride(typeof parsed.name === "string" ? parsed.name : "")
      } catch {
        // Let submit handler report exact JSON syntax error.
      }
    }
    reader.readAsText(file, "utf-8")
  }

  const handleImportSubmit = async () => {
    if (!importText.trim()) {
      toast.error("请先上传 JSON 文件或粘贴流水线模板 JSON 内容")
      return
    }
    let parsed: ImportPipelineTemplateInput
    try {
      parsed = JSON.parse(importText) as ImportPipelineTemplateInput
    } catch {
      toast.error("JSON 格式解析失败，请检查内容是否完整")
      return
    }
    if (!parsed || !parsed.graph || !Array.isArray(parsed.graph.nodes)) {
      toast.error("JSON 缺少有效的 graph.nodes 字段")
      return
    }
    setImporting(true)
    try {
      const created = await importPipelineTemplate({
        format: parsed.format,
        version: parsed.version,
        name: importNameOverride.trim() || parsed.name,
        description: parsed.description ?? "",
        category: parsed.category,
        tags: parsed.tags ?? [],
        graph: parsed.graph,
      })
      invalidate()
      toast.success(`已导入模板「${created.name}」`)
      setImportOpen(false)
      setImportText("")
      setImportNameOverride("")
      navigate(pipelineEditorPath(created.id))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导入失败")
    } finally {
      setImporting(false)
    }
  }

  const toggleAllGroups = () => {
    const nextVal = !allGroupsExpanded
    setExpandedGroups({
      yolo_triage: nextVal,
      ok_anomaly: nextVal,
      zero_ok: nextVal,
      dag_demo: nextVal,
    })
  }

  const renderTemplateCollection = (
    items: PipelineTemplate[],
    variant: "spotlight" | "standard" = "standard"
  ) => {
    if (viewMode === "list") {
      return (
        <div className="grid gap-2.5">
          {items.map((tpl) => (
            <PipelineTemplateRow
              key={tpl.id}
              template={tpl}
              catalog={catalog}
              pinned={isPinned(tpl.id)}
              busy={busyId === tpl.id}
              onPreview={(t) => setPreviewTargetId(t.id)}
              onTogglePin={handleTogglePin}
              onClone={(t) => void handleClone(t)}
              onExport={(t) => void handleExport(t)}
              onDelete={setDeleteTarget}
            />
          ))}
        </div>
      )
    }

    return (
      <div
        className={cn(
          "grid gap-4",
          variant === "spotlight"
            ? "md:grid-cols-2"
            : "md:grid-cols-2 xl:grid-cols-3"
        )}
      >
        {items.map((tpl) => (
          <PipelineTemplateCard
            key={tpl.id}
            template={tpl}
            catalog={catalog}
            variant={variant}
            pinned={isPinned(tpl.id)}
            busy={busyId === tpl.id}
            onPreview={(t) => setPreviewTargetId(t.id)}
            onTogglePin={handleTogglePin}
            onClone={(t) => void handleClone(t)}
            onExport={(t) => void handleExport(t)}
            onDelete={setDeleteTarget}
          />
        ))}
      </div>
    )
  }

  return (
    <div className="mx-auto grid w-full max-w-7xl gap-6">
      {/* 紧凑页头：去掉冗长 KPI，直入主题 */}
      <PageHeader
        title="AI 流水线"
        description="按业务场景快速选择或编排可视化视觉检测流水线；点击任意卡片可侧边预览完整拓扑，兼容方案可一键发起智能预标注。"
        actions={
          <>
            <Button variant="outline" size="sm" asChild>
              <Link to={PRELABEL_PATH}>
                <Sparkles className="size-4" />
                智能预标注
              </Link>
            </Button>
            <Button variant="outline" size="sm" asChild>
              <Link to={AI_CONFIG_PATH}>
                <BrainCircuit className="size-4" />
                AI配置中心
              </Link>
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setImportOpen(true)}
            >
              <Upload className="size-4" />
              导入 JSON
            </Button>
            <Button size="sm" asChild>
              <Link to={NEW_PIPELINE_PATH}>
                <Plus className="size-4" />
                新建流水线
              </Link>
            </Button>
          </>
        }
      />

      {/* 统一工具栏：场景筛选胶囊 + 搜索 + 视图切换 */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border bg-card/60 p-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setFilterKey("all")}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
              filterKey === "all"
                ? "border-primary bg-primary text-primary-foreground shadow-xs"
                : "border-transparent bg-background/70 text-muted-foreground hover:border-border hover:text-foreground"
            )}
          >
            <span>全部方案</span>
            <span
              className={cn(
                "text-[10px] tabular-nums",
                filterKey === "all"
                  ? "text-primary-foreground/80"
                  : "text-muted-foreground"
              )}
            >
              {filterCounts.all}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setFilterKey("mine")}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
              filterKey === "mine"
                ? "border-blue-500/50 bg-blue-500/12 text-blue-700 dark:text-blue-200"
                : "border-transparent bg-background/70 text-muted-foreground hover:border-border hover:text-foreground"
            )}
          >
            <Star className="size-3 text-amber-500" />
            <span>我的与置顶</span>
            <span className="text-[10px] tabular-nums opacity-75">
              {filterCounts.mine}
            </span>
          </button>

          <div className="mx-0.5 hidden h-4 w-px bg-border sm:block" />

          {PIPELINE_SCENARIO_ORDER.map((key) => {
            const meta = PIPELINE_SCENARIOS[key]
            const Icon = meta.icon
            const active = filterKey === key
            return (
              <button
                key={key}
                type="button"
                onClick={() => setFilterKey(key)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
                  active
                    ? meta.pillActiveClass
                    : "border-transparent bg-background/70 text-muted-foreground hover:border-border hover:text-foreground"
                )}
              >
                <Icon className="size-3 shrink-0" />
                <span>{meta.shortLabel}</span>
                <span className="text-[10px] tabular-nums opacity-75">
                  {filterCounts[key]}
                </span>
              </button>
            )
          })}
        </div>

        <div className="flex w-full items-center gap-2 sm:w-auto">
          <div className="relative flex-1 sm:w-56">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              className="h-8 pr-7 pl-8 text-xs"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索方案、模型或标签…"
              aria-label="搜索 AI 流水线"
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch("")}
                aria-label="清空搜索"
                className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                <X className="size-3.5" />
              </button>
            )}
          </div>

          <div
            className="inline-flex shrink-0 items-center rounded-lg border bg-background p-0.5"
            role="group"
            aria-label="切换展示视图"
          >
            <button
              type="button"
              onClick={() => setViewMode("cards")}
              title="卡片视图"
              aria-label="卡片视图"
              aria-pressed={viewMode === "cards"}
              className={cn(
                "inline-flex size-7 items-center justify-center rounded-md transition",
                viewMode === "cards"
                  ? "bg-muted text-foreground shadow-2xs"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              <LayoutGrid className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setViewMode("list")}
              title="紧凑列表视图"
              aria-label="紧凑列表视图"
              aria-pressed={viewMode === "list"}
              className={cn(
                "inline-flex size-7 items-center justify-center rounded-md transition",
                viewMode === "list"
                  ? "bg-muted text-foreground shadow-2xs"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              <List className="size-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* 主内容区 */}
      {templatesQ.isLoading ? (
        <div className="grid gap-4 md:grid-cols-2">
          {[1, 2, 3, 4].map((i) => (
            <Card key={i} className="h-56 animate-pulse bg-muted/30" />
          ))}
        </div>
      ) : templatesQ.isError ? (
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-14 text-center">
            <AlertCircle className="mb-3 size-10 text-destructive/60" />
            <p className="text-sm font-medium">加载流水线模板失败</p>
            <p className="mt-1 text-xs text-muted-foreground">
              {templatesQ.error instanceof Error
                ? templatesQ.error.message
                : "请检查后端服务连接后重试。"}
            </p>
            <Button
              size="sm"
              variant="outline"
              className="mt-4"
              onClick={() => void templatesQ.refetch()}
            >
              重新加载
            </Button>
          </CardContent>
        </Card>
      ) : isOverviewMode ? (
        <div className="grid gap-8">
          {/* 第一层：我的流水线与常用置顶 */}
          <section className="grid gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Layers className="size-4 text-blue-600 dark:text-blue-400" />
                <h2 className="text-sm font-semibold tracking-tight">
                  我的流水线与常用置顶
                </h2>
                <Badge variant="secondary" className="h-5 px-1.5 text-[11px] tabular-nums">
                  {myAndPinnedTemplates.length}
                </Badge>
              </div>
              {myAndPinnedTemplates.length > 0 && (
                <span className="text-xs text-muted-foreground">
                  你的自定义模板与星标置顶方案会始终固定在最上方
                </span>
              )}
            </div>

            {myAndPinnedTemplates.length > 0 ? (
              renderTemplateCollection(myAndPinnedTemplates, "standard")
            ) : (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed bg-muted/20 px-4 py-3 text-xs text-muted-foreground">
                <div className="flex items-center gap-2">
                  <Star className="size-3.5 shrink-0 text-amber-500" />
                  <span>
                    暂无自定义或置顶流水线。点击下方任意方案右上角星标即可置顶常用，也可从空白画布新建或复制内置模板微调。
                  </span>
                </div>
                <Button size="sm" variant="outline" className="h-7 text-xs" asChild>
                  <Link to={NEW_PIPELINE_PATH}>
                    <Plus className="size-3.5" />
                    新建自定义流水线
                  </Link>
                </Button>
              </div>
            )}
          </section>

          {/* 第二层：推荐主力方案（Spotlight） */}
          {spotlightTemplates.length > 0 && (
            <section className="grid gap-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="size-4 text-amber-500" />
                  <h2 className="text-sm font-semibold tracking-tight">
                    推荐主力方案
                  </h2>
                  <Badge
                    variant="outline"
                    className="h-5 border-amber-500/35 bg-amber-500/10 px-1.5 text-[11px] text-amber-800 dark:text-amber-300"
                  >
                    {spotlightTemplates.length} 套旗舰精选
                  </Badge>
                </div>
                <span className="text-xs text-muted-foreground">
                  覆盖「有 OK 图 / 已有 YOLO / 无 OK 图」三大产线场景，优先从这里挑选
                </span>
              </div>

              {renderTemplateCollection(spotlightTemplates, "spotlight")}
            </section>
          )}

          {/* 第三层：更多内置模板（按业务场景分组，默认折叠不喧宾夺主） */}
          {moreBuiltinGroups.length > 0 && (
            <section className="grid gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-5">
                <div className="flex items-center gap-2">
                  <Workflow className="size-4 text-muted-foreground" />
                  <h2 className="text-sm font-semibold tracking-tight">
                    更多内置模板
                  </h2>
                  <Badge
                    variant="secondary"
                    className="h-5 px-1.5 text-[11px] tabular-nums"
                  >
                    {moreBuiltinGroups.reduce((acc, g) => acc + g.items.length, 0)} 套
                  </Badge>
                  <span className="hidden text-xs text-muted-foreground sm:inline">
                    · 按业务场景收纳，点击分组展开查看
                  </span>
                </div>

                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  className="h-7 text-xs text-muted-foreground hover:text-foreground"
                  onClick={toggleAllGroups}
                >
                  {allGroupsExpanded ? "全部收起" : "全部展开"}
                </Button>
              </div>

              <div className="grid gap-3">
                {moreBuiltinGroups.map((group) => {
                  const Icon = group.meta.icon
                  const isOpen = expandedGroups[group.key]
                  const previewNames = group.items
                    .slice(0, 3)
                    .map((t) => getTemplateDisplayInfo(t).title)

                  return (
                    <div
                      key={group.key}
                      className="overflow-hidden rounded-xl border bg-card/60"
                    >
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedGroups((prev) => ({
                            ...prev,
                            [group.key]: !prev[group.key],
                          }))
                        }
                        aria-expanded={isOpen}
                        className={cn(
                          "flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-muted/40",
                          isOpen && "border-b bg-muted/20"
                        )}
                      >
                        <div className="flex min-w-0 flex-1 items-center gap-3">
                          <span
                            className={cn(
                              "inline-flex size-8 shrink-0 items-center justify-center rounded-lg",
                              group.meta.iconBoxClass
                            )}
                          >
                            <Icon className="size-4" />
                          </span>
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-sm font-semibold">
                                {group.meta.label}
                              </span>
                              <Badge
                                variant="secondary"
                                className="h-5 px-1.5 text-[11px] tabular-nums"
                              >
                                {group.items.length} 套
                              </Badge>
                            </div>
                            <p className="mt-0.5 truncate text-xs text-muted-foreground">
                              {isOpen
                                ? group.meta.description
                                : `包含：${previewNames.join("、")}${
                                    group.items.length > 3
                                      ? ` 等 ${group.items.length} 套`
                                      : ""
                                  }`}
                            </p>
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground">
                          <span className="hidden sm:inline">
                            {isOpen ? "收起" : "展开"}
                          </span>
                          <ChevronDown
                            className={cn(
                              "size-4 transition-transform duration-200",
                              isOpen && "rotate-180"
                            )}
                          />
                        </div>
                      </button>

                      {isOpen && (
                        <div className="p-4">
                          {renderTemplateCollection(group.items, "standard")}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </section>
          )}
        </div>
      ) : (
        /* 筛选 / 搜索模式：直出全部匹配结果（不折叠，含主力与自定义） */
        <section className="grid gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              {filterKey !== "all" && filterKey !== "mine" && (
                <Badge
                  variant="outline"
                  className={cn(
                    "px-2 text-[11px]",
                    PIPELINE_SCENARIOS[filterKey].badgeClass
                  )}
                >
                  {PIPELINE_SCENARIOS[filterKey].label}
                </Badge>
              )}
              <span>
                共匹配{" "}
                <strong className="font-semibold text-foreground tabular-nums">
                  {filteredTemplates.length}
                </strong>{" "}
                套流水线
              </span>
            </div>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="h-7 text-xs text-muted-foreground hover:text-foreground"
              onClick={() => {
                setFilterKey("all")
                setSearch("")
              }}
            >
              返回分层概览
            </Button>
          </div>

          {filteredTemplates.length === 0 ? (
            <Card>
              <CardContent className="flex flex-col items-center justify-center py-14 text-center">
                <Workflow className="mb-3 size-10 text-muted-foreground/40" />
                <p className="text-sm font-medium">
                  {filterKey === "mine" && !trimmedSearch
                    ? "还没有自定义或置顶的流水线"
                    : "没有匹配的流水线模板"}
                </p>
                <p className="mt-1 max-w-md text-xs text-muted-foreground">
                  {filterKey === "mine" && !trimmedSearch
                    ? "可以点击任意内置模板右上角的星标将其置顶到常用，或者新建/复制一条属于你的自定义流水线。"
                    : "尝试调整搜索关键词或切换业务场景，也可以直接创建一条新的节点式 AI 流水线。"}
                </p>
                <div className="mt-4 flex flex-wrap justify-center gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      setFilterKey("all")
                      setSearch("")
                    }}
                  >
                    查看全部方案
                  </Button>
                  <Button size="sm" asChild>
                    <Link to={NEW_PIPELINE_PATH}>
                      <Plus className="size-4" />
                      新建流水线
                    </Link>
                  </Button>
                </div>
              </CardContent>
            </Card>
          ) : (
            renderTemplateCollection(filteredTemplates, "standard")
          )}
        </section>
      )}

      {/* 右侧快速预览抽屉（放大拓扑 + 完整说明 + 节点清单） */}
      <PipelinePreviewDrawer
        template={previewTemplate}
        catalog={catalog}
        pinned={previewTemplate ? isPinned(previewTemplate.id) : false}
        busy={previewTemplate ? busyId === previewTemplate.id : false}
        onOpenChange={(open) => {
          if (!open) setPreviewTargetId(null)
        }}
        onTogglePin={handleTogglePin}
        onClone={(t) => void handleClone(t)}
        onExport={(t) => void handleExport(t)}
        onDelete={setDeleteTarget}
      />

      {/* 导入 JSON 弹窗 */}
      <Dialog
        open={importOpen}
        onOpenChange={(open) => {
          setImportOpen(open)
          if (!open) {
            setImportText("")
            setImportNameOverride("")
          }
        }}
      >
        <DialogContent className="sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>导入流水线模板 JSON</DialogTitle>
            <DialogDescription>
              选择由平台导出的 `.pipeline.json` 文件或直接粘贴 JSON
              内容，导入后将以自定义模板保存并自动打开画布。
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-3 py-1">
            <div className="flex items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleReadImportFile(f)
                  e.target.value = ""
                }}
              />
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload className="size-3.5" />
                选择本地 JSON 文件
              </Button>
              <span className="text-xs text-muted-foreground">
                或在下方直接粘贴 JSON
              </span>
            </div>

            <div className="grid gap-1.5">
              <Label className="text-xs">
                模板名称（可选，留空沿用 JSON 内名称）
              </Label>
              <Input
                className="h-8 text-xs"
                value={importNameOverride}
                onChange={(e) => setImportNameOverride(e.target.value)}
                placeholder="若重名将自动追加序号"
              />
            </div>

            <div className="grid gap-1.5">
              <Label className="text-xs">模板 JSON 内容</Label>
              <Textarea
                rows={8}
                className="font-mono text-[11px]"
                value={importText}
                onChange={(e) => setImportText(e.target.value)}
                placeholder='{"format":"trainmaster.ai_pipeline_template","version":1,"name":"...","graph":{"version":1,"nodes":[...],"edges":[...]}}'
              />
            </div>
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => setImportOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              disabled={importing}
              onClick={() => void handleImportSubmit()}
            >
              {importing ? "导入中…" : "导入并打开画布"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* 删除确认弹窗 */}
      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => {
          if (!open && busyId === null) setDeleteTarget(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除流水线模板</AlertDialogTitle>
            <AlertDialogDescription>
              确定删除自定义模板「{deleteTarget?.name}」？删除后无法恢复，但已由该模板发起的历史预标注任务不受影响。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busyId !== null}>取消</AlertDialogCancel>
            <AlertDialogAction
              disabled={busyId !== null}
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              onClick={(e) => {
                e.preventDefault()
                void handleConfirmDelete()
              }}
            >
              {busyId !== null ? "删除中…" : "确认删除"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
