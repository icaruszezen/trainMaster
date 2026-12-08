import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useNavigate, useParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Copy,
  Download,
  GitBranch,
  Lock,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Plus,
  Redo2,
  Save,
  Search,
  Settings,
  Sparkles,
  Undo2,
  Workflow,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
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
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { modelsQuery } from "@/features/models/api"
import {
  clonePipelineTemplate,
  createPipelineTemplate,
  exportPipelineTemplate,
  pipelineKeys,
  pipelineNodeCatalogQuery,
  pipelineTemplateQuery,
  updatePipelineTemplate,
} from "@/features/pipelines/api"
import {
  FALLBACK_NODE_CATALOG,
  getNodeAccent,
  getNodeIcon,
  getNodeSpec,
  NODE_CATEGORY_META,
} from "@/features/pipelines/catalog"
import { NodeInspector } from "@/features/pipelines/components/node-inspector"
import { PipelineCanvas } from "@/features/pipelines/components/pipeline-canvas"
import {
  autoLayoutGraph,
  CANVAS_COL_SPACING,
  cloneGraph,
  connectNodesWithAutoBind,
  createBlankGraph,
  createNode,
  validateGraphClient,
} from "@/features/pipelines/graph-utils"
import {
  newPrelabelFromPipelinePath,
  pipelineEditorPath,
  PIPELINES_PATH,
} from "@/features/pipelines/paths"
import type {
  InputBinding,
  NodePosition,
  PipelineGraph,
  PipelineNode,
  PipelineNodeCategory,
  PipelineNodeType,
  PipelineTemplateCategory,
} from "@/features/pipelines/types"
import {
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  prelabelVLMPresetsQuery,
} from "@/features/prelabel/api"
import { usePageTitle } from "@/hooks/use-page-title"
import { cn } from "@/lib/utils"

const PALETTE_GROUPS: PipelineNodeCategory[] = [
  "io",
  "ai_model",
  "repo_model",
  "control",
]

type GraphHistory = {
  present: PipelineGraph
  past: PipelineGraph[]
  future: PipelineGraph[]
}

export function PipelineEditorPage() {
  const { templateId } = useParams<{ templateId?: string }>()
  const isNew = !templateId
  const numericId = templateId && /^\d+$/.test(templateId) ? Number(templateId) : NaN
  const invalidTemplateId = !isNew && (!Number.isSafeInteger(numericId) || numericId <= 0)
  const navigate = useNavigate()
  const qc = useQueryClient()

  const catalogQ = useQuery(pipelineNodeCatalogQuery())
  const templateQ = useQuery({
    ...pipelineTemplateQuery(Number.isFinite(numericId) ? numericId : 0),
    enabled: !isNew && !invalidTemplateId,
  })
  const vlmQ = useQuery(prelabelVLMPresetsQuery())
  const servicesQ = useQuery(prelabelServicesQuery())
  const serveNodesQ = useQuery(prelabelServeNodesQuery())
  const warehouseModelsQ = useQuery(modelsQuery())

  const catalog = catalogQ.data?.nodes ?? FALLBACK_NODE_CATALOG
  const vlmPresets = vlmQ.data?.items ?? []
  const services = servicesQ.data?.items ?? []
  const serveNodes = serveNodesQ.data?.items ?? []
  const warehouseModels = warehouseModelsQ.data?.items ?? []

  const loadedTemplate = templateQ.data ?? null
  const readOnly = Boolean(loadedTemplate?.is_builtin)

  const [name, setName] = useState("新建 AI 流水线")
  const [description, setDescription] = useState("")
  const [category, setCategory] = useState<PipelineTemplateCategory>("custom")
  const [tagsText, setTagsText] = useState("")
  const [history, setHistory] = useState<GraphHistory>(() => ({
    present: createBlankGraph(catalog),
    past: [],
    future: [],
  }))
  const graph = history.present
  const past = history.past
  const future = history.future

  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [cloning, setCloning] = useState(false)

  // Editor interaction state
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null)
  const [paletteOpen, setPaletteOpen] = useState(true)
  const [paletteSearch, setPaletteSearch] = useState("")
  const [metaDialogOpen, setMetaDialogOpen] = useState(false)
  const [focusRequest, setFocusRequest] = useState<{
    nodeId: string
    nonce: number
  } | null>(null)
  const [fitNonce, setFitNonce] = useState(0)

  const dragOriginRef = useRef<{
    graph: PipelineGraph
    nodeId: string
    origX: number
    origY: number
  } | null>(null)
  const hydratedIdRef = useRef<number | "new" | null>(null)

  // Hydrate editor state when opening a new or existing template.
  useEffect(() => {
    if (isNew) {
      if (hydratedIdRef.current !== "new") {
        hydratedIdRef.current = "new"
        dragOriginRef.current = null
        const blank = createBlankGraph(catalog)
        setName("新建 AI 流水线")
        setDescription("")
        setCategory("custom")
        setTagsText("")
        setHistory({ present: blank, past: [], future: [] })
        setSelectedNodeId(blank.nodes[0]?.id ?? null)
        setSelectedEdgeId(null)
        setDirty(false)
        setFitNonce((n) => n + 1)
      }
      return
    }
    if (loadedTemplate && hydratedIdRef.current !== loadedTemplate.id) {
      hydratedIdRef.current = loadedTemplate.id
      dragOriginRef.current = null
      setName(loadedTemplate.name)
      setDescription(loadedTemplate.description)
      setCategory(loadedTemplate.category)
      setTagsText((loadedTemplate.tags ?? []).join(", "))
      setHistory({
        present: cloneGraph(loadedTemplate.graph),
        past: [],
        future: [],
      })
      setSelectedNodeId(
        loadedTemplate.graph.nodes[1]?.id ?? loadedTemplate.graph.nodes[0]?.id ?? null
      )
      setSelectedEdgeId(null)
      setDirty(false)
      setFitNonce((n) => n + 1)
    }
  }, [isNew, loadedTemplate, catalog])

  usePageTitle(isNew ? "新建 AI 流水线" : name || "AI 流水线编辑器")

  const validation = useMemo(
    () => validateGraphClient(graph, catalog),
    [graph, catalog]
  )

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedNodeId) ?? null,
    [graph.nodes, selectedNodeId]
  )

  // Commit a graph mutation atomically onto the undo stack.
  const commitGraph = useCallback(
    (updater: (prev: PipelineGraph) => PipelineGraph) => {
      if (readOnly) return
      setHistory((prev) => {
        const nextPresent = updater(prev.present)
        if (nextPresent === prev.present) return prev
        return {
          present: nextPresent,
          past: [...prev.past.slice(-39), cloneGraph(prev.present)],
          future: [],
        }
      })
      setDirty(true)
    },
    [readOnly]
  )

  const historyRef = useRef(history)
  useEffect(() => {
    historyRef.current = history
  }, [history])

  const handleUndo = useCallback(() => {
    if (readOnly || historyRef.current.past.length === 0) return
    dragOriginRef.current = null
    setHistory((prev) => {
      if (prev.past.length === 0) return prev
      const previous = prev.past[prev.past.length - 1]
      return {
        present: previous,
        past: prev.past.slice(0, -1),
        future: [cloneGraph(prev.present), ...prev.future.slice(0, 39)],
      }
    })
    setDirty(true)
  }, [readOnly])

  const handleRedo = useCallback(() => {
    if (readOnly || historyRef.current.future.length === 0) return
    dragOriginRef.current = null
    setHistory((prev) => {
      if (prev.future.length === 0) return prev
      const next = prev.future[0]
      return {
        present: next,
        past: [...prev.past.slice(-39), cloneGraph(prev.present)],
        future: prev.future.slice(1),
      }
    })
    setDirty(true)
  }, [readOnly])

  const handleMoveNode = useCallback(
    (nodeId: string, position: NodePosition, commit: boolean) => {
      if (readOnly) return
      if (!dragOriginRef.current || dragOriginRef.current.nodeId !== nodeId) {
        const curGraph = historyRef.current.present
        const origNode = curGraph.nodes.find((n) => n.id === nodeId)
        if (!origNode) return
        dragOriginRef.current = {
          graph: cloneGraph(curGraph),
          nodeId,
          origX: origNode.position.x,
          origY: origNode.position.y,
        }
      }
      const origin = dragOriginRef.current
      if (commit) {
        dragOriginRef.current = null
        const moved =
          origin.origX !== position.x || origin.origY !== position.y
        if (moved) {
          setHistory((prev) => ({
            present: {
              ...prev.present,
              nodes: prev.present.nodes.map((n) =>
                n.id === nodeId ? { ...n, position } : n
              ),
            },
            past: [...prev.past.slice(-39), origin.graph],
            future: [],
          }))
          setDirty(true)
        } else {
          setHistory((prev) => ({ ...prev, present: origin.graph }))
        }
        return
      }
      setHistory((prev) => ({
        ...prev,
        present: {
          ...prev.present,
          nodes: prev.present.nodes.map((n) =>
            n.id === nodeId ? { ...n, position } : n
          ),
        },
      }))
    },
    [readOnly]
  )

  const handleCancelMoveNode = useCallback(() => {
    const origin = dragOriginRef.current
    dragOriginRef.current = null
    if (!origin) return
    setHistory((prev) => ({
      ...prev,
      present: origin.graph,
    }))
  }, [])

  const handleConnectNodes = useCallback(
    (sourceId: string, sourceHandle: string, targetId: string) => {
      if (readOnly) return
      const res = connectNodesWithAutoBind(
        graph,
        sourceId,
        sourceHandle,
        targetId,
        catalog
      )
      if (res.error) {
        toast.error(res.error)
        return
      }
      setHistory((prev) => ({
        present: res.graph,
        past: [...prev.past.slice(-39), cloneGraph(prev.present)],
        future: [],
      }))
      setSelectedNodeId(targetId)
      setSelectedEdgeId(null)
      setDirty(true)
      if (res.boundSlots.length > 0) {
        toast.success(`已连线并自动绑定输入：${res.boundSlots.join("、")}`)
      }
    },
    [readOnly, graph, catalog]
  )

  const handleAddNode = useCallback(
    (type: PipelineNodeType, explicitPosition?: NodePosition) => {
      if (readOnly) return
      if (type === "start" && graph.nodes.some((n) => n.type === "start")) {
        toast.error("流水线仅允许包含 1 个「开始（输入）」节点")
        return
      }
      const pos =
        explicitPosition ??
        (() => {
          const anchor =
            graph.nodes.find((n) => n.id === selectedNodeId) ??
            graph.nodes.find((n) => n.type !== "end") ??
            graph.nodes[0]
          if (!anchor) return { x: 240, y: 200 }
          return {
            x: anchor.position.x + CANVAS_COL_SPACING,
            y: anchor.position.y + (graph.nodes.length % 3) * 32,
          }
        })()

      const created = createNode(type, pos, graph.nodes, catalog)
      commitGraph((prev) => ({
        ...prev,
        nodes: [...prev.nodes, created],
      }))
      setSelectedNodeId(created.id)
      setSelectedEdgeId(null)
    },
    [readOnly, graph.nodes, selectedNodeId, catalog, commitGraph]
  )

  const handleChangeNode = useCallback(
    (nodeId: string, updater: (node: PipelineNode) => PipelineNode) => {
      if (readOnly) return
      commitGraph((prev) => ({
        ...prev,
        nodes: prev.nodes.map((n) => (n.id === nodeId ? updater(n) : n)),
      }))
    },
    [readOnly, commitGraph]
  )

  const handleDuplicateNode = useCallback(
    (nodeId: string) => {
      if (readOnly) return
      const orig = graph.nodes.find((n) => n.id === nodeId)
      if (!orig || orig.type === "start") return
      const fresh = createNode(
        orig.type,
        { x: orig.position.x + 48, y: orig.position.y + 48 },
        graph.nodes,
        catalog
      )
      fresh.title = `${orig.title}（副本）`
      fresh.description = orig.description
      fresh.params = JSON.parse(JSON.stringify(orig.params ?? {})) as Record<
        string,
        unknown
      >
      fresh.outputs = JSON.parse(JSON.stringify(orig.outputs ?? []))
      if (orig.type === "end") {
        const endInputs: Record<string, InputBinding> = {}
        for (const o of fresh.outputs) {
          if (o.key) endInputs[o.key] = { mode: "none" }
        }
        fresh.inputs = endInputs
      }
      fresh.binding = orig.binding ? { ...orig.binding } : { mode: "auto" }
      commitGraph((prev) => ({
        ...prev,
        nodes: [...prev.nodes, fresh],
      }))
      setSelectedNodeId(fresh.id)
      toast.success("已复制节点")
    },
    [readOnly, graph.nodes, catalog, commitGraph]
  )

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      if (readOnly) return
      const target = graph.nodes.find((n) => n.id === nodeId)
      if (!target || target.type === "start") {
        toast.error("开始节点不可删除")
        return
      }
      commitGraph((prev) => ({
        ...prev,
        nodes: prev.nodes.filter((n) => n.id !== nodeId),
        edges: prev.edges.filter(
          (e) => e.source !== nodeId && e.target !== nodeId
        ),
      }))
      if (selectedNodeId === nodeId) setSelectedNodeId(null)
    },
    [readOnly, graph.nodes, selectedNodeId, commitGraph]
  )

  const handleDeleteEdge = useCallback(
    (edgeId: string) => {
      if (readOnly) return
      commitGraph((prev) => ({
        ...prev,
        edges: prev.edges.filter((e) => e.id !== edgeId),
      }))
      if (selectedEdgeId === edgeId) setSelectedEdgeId(null)
    },
    [readOnly, selectedEdgeId, commitGraph]
  )

  const handleAutoLayout = useCallback(() => {
    if (readOnly) return
    commitGraph((prev) => autoLayoutGraph(prev, catalog))
    setFitNonce((n) => n + 1)
    toast.success("已自动整理节点布局")
  }, [readOnly, commitGraph, catalog])

  const handleSave = useCallback(async () => {
    if (readOnly || saving || invalidTemplateId) return
    const trimmedName = name.trim()
    if (!trimmedName) {
      toast.error("请先填写流水线模板名称")
      setMetaDialogOpen(true)
      return
    }
    setSaving(true)
    const tags = tagsText
      .split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean)
    try {
      if (isNew) {
        const created = await createPipelineTemplate({
          name: trimmedName,
          description: description.trim(),
          category,
          tags,
          graph,
        })
        qc.setQueryData(pipelineKeys.detail(created.id), created)
        void qc.invalidateQueries({ queryKey: pipelineKeys.all })
        setName(created.name)
        setDescription(created.description)
        setCategory(created.category)
        setTagsText((created.tags ?? []).join(", "))
        setHistory((prev) => ({ ...prev, present: cloneGraph(created.graph) }))
        setDirty(false)
        hydratedIdRef.current = created.id
        toast.success(
          created.is_valid
            ? "流水线模板已创建并通过校验"
            : "流水线草稿已保存（画布中仍有待完善的校验项）"
        )
        navigate(pipelineEditorPath(created.id), { replace: true })
      } else {
        const updated = await updatePipelineTemplate(numericId, {
          name: trimmedName,
          description: description.trim(),
          category,
          tags,
          graph,
        })
        qc.setQueryData(pipelineKeys.detail(updated.id), updated)
        void qc.invalidateQueries({ queryKey: pipelineKeys.all })
        setName(updated.name)
        setDescription(updated.description)
        setCategory(updated.category)
        setTagsText((updated.tags ?? []).join(", "))
        setHistory((prev) => ({ ...prev, present: cloneGraph(updated.graph) }))
        setDirty(false)
        toast.success(
          updated.is_valid
            ? "流水线模板已保存"
            : "流水线草稿已保存（仍有待完善的校验项）"
        )
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "保存失败")
    } finally {
      setSaving(false)
    }
  }, [
    readOnly,
    saving,
    invalidTemplateId,
    name,
    description,
    category,
    tagsText,
    graph,
    isNew,
    numericId,
    qc,
    navigate,
  ])

  const handleCloneBuiltin = async () => {
    if (!loadedTemplate || cloning) return
    setCloning(true)
    try {
      const cloned = await clonePipelineTemplate(loadedTemplate.id)
      qc.setQueryData(pipelineKeys.detail(cloned.id), cloned)
      void qc.invalidateQueries({ queryKey: pipelineKeys.all })
      toast.success(`已复制为自定义模板「${cloned.name}」，现在可以自由编辑`)
      navigate(pipelineEditorPath(cloned.id))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "复制失败")
    } finally {
      setCloning(false)
    }
  }

  const handleExport = async () => {
    try {
      const payload =
        !isNew && !dirty && loadedTemplate
          ? await exportPipelineTemplate(loadedTemplate.id)
          : {
              format: "trainmaster.ai_pipeline_template",
              version: 1,
              exported_at: new Date().toISOString(),
              name: name.trim() || "未命名流水线",
              description: description.trim(),
              category,
              tags: tagsText
                .split(/[,，]/)
                .map((s) => s.trim())
                .filter(Boolean),
              graph,
            }
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json;charset=utf-8",
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      const safeName =
        (payload.name || "")
          .replace(/[^\w\u4e00-\u9fa5-]+/g, "_")
          .replace(/^_+|_+$/g, "") ||
        (loadedTemplate ? `pipeline-${loadedTemplate.id}` : "pipeline")
      a.download = `${safeName}.pipeline.json`
      a.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
      toast.success("已导出模板 JSON")
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导出失败")
    }
  }

  // Global keyboard shortcuts: Ctrl+S save, Ctrl+Z undo, Ctrl+Shift+Z / Ctrl+Y redo.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey)) return
      const target = e.target as HTMLElement | null
      const isTextInput =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.tagName === "SELECT" ||
        Boolean(target?.isContentEditable)

      if (e.key.toLowerCase() === "s") {
        e.preventDefault()
        void handleSave()
      } else if (e.key.toLowerCase() === "z" && !e.shiftKey) {
        if (isTextInput) return
        e.preventDefault()
        handleUndo()
      } else if (
        (e.key.toLowerCase() === "z" && e.shiftKey) ||
        e.key.toLowerCase() === "y"
      ) {
        if (isTextInput) return
        e.preventDefault()
        handleRedo()
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [handleSave, handleUndo, handleRedo])

  const filteredPalette = useMemo(() => {
    const q = paletteSearch.trim().toLowerCase()
    return PALETTE_GROUPS.map((cat) => ({
      category: cat,
      meta: NODE_CATEGORY_META[cat],
      items: catalog.filter(
        (spec) =>
          spec.category === cat &&
          (!q ||
            spec.name.toLowerCase().includes(q) ||
            spec.short_name.toLowerCase().includes(q) ||
            spec.description.toLowerCase().includes(q))
      ),
    })).filter((g) => g.items.length > 0)
  }, [catalog, paletteSearch])

  if (invalidTemplateId || (!isNew && templateQ.isError)) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
        <AlertCircle className="size-10 text-destructive/70" />
        <h2 className="text-base font-semibold">无法加载该流水线模板</h2>
        <p className="text-xs text-muted-foreground">
          模板可能已被删除，或请求 ID 无效。
        </p>
        <Button size="sm" asChild>
          <Link to={PIPELINES_PATH}>返回流水线模板库</Link>
        </Button>
      </div>
    )
  }

  if (!isNew && !loadedTemplate && templateQ.isLoading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
        <Workflow className="size-8 animate-pulse text-primary/60" />
        <p className="text-xs text-muted-foreground">正在加载流水线模板画布…</p>
      </div>
    )
  }

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden bg-background">
      {/* ========== TOP STUDIO BAR ========== */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b bg-card px-3">
        <div className="flex min-w-0 items-center gap-2">
          <Button variant="ghost" size="sm" className="h-8 gap-1 px-2" asChild>
            <Link to={PIPELINES_PATH}>
              <ArrowLeft className="size-4" />
              模板库
            </Link>
          </Button>
          <div className="h-5 w-px bg-border" />
          <div className="flex min-w-0 items-center gap-2">
            <Workflow className="size-4 shrink-0 text-primary" />
            <button
              type="button"
              onClick={() => !readOnly && setMetaDialogOpen(true)}
              className={cn(
                "max-w-[260px] truncate text-sm font-semibold",
                readOnly ? "cursor-default" : "hover:text-primary"
              )}
              title={readOnly ? `${name}（系统内置只读）` : "点击编辑模板名称与说明"}
            >
              {name || "未命名流水线"}
            </button>
            {readOnly ? (
              <Badge variant="secondary" className="gap-1 text-[10px]">
                <Lock className="size-2.5" />
                系统内置（只读）
              </Badge>
            ) : (
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-7 text-muted-foreground"
                title="编辑模板名称、分类与标签"
                onClick={() => setMetaDialogOpen(true)}
              >
                <Settings className="size-3.5" />
              </Button>
            )}
            {dirty && !readOnly && (
              <Badge
                variant="outline"
                className="border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-700 dark:text-amber-300"
              >
                未保存
              </Badge>
            )}
          </div>
        </div>

        {/* Center/Right Status & Actions */}
        <div className="flex shrink-0 items-center gap-1.5">
          {/* Validation Status Popover */}
          <Popover>
            <PopoverTrigger asChild>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className={cn(
                  "h-8 gap-1.5 text-xs",
                  validation.valid
                    ? validation.warnings.length > 0
                      ? "border-amber-500/40 text-amber-700 dark:text-amber-300"
                      : "border-emerald-500/40 text-emerald-700 dark:text-emerald-300"
                    : "border-destructive/50 text-destructive"
                )}
              >
                {validation.valid ? (
                  validation.warnings.length > 0 ? (
                    <>
                      <AlertTriangle className="size-3.5" />
                      通过（{validation.warnings.length} 提示）
                    </>
                  ) : (
                    <>
                      <CheckCircle2 className="size-3.5" />
                      校验通过
                    </>
                  )
                ) : (
                  <>
                    <AlertCircle className="size-3.5" />
                    {validation.errors.length} 项错误
                  </>
                )}
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-96 p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-semibold">画布结构与数据流校验</span>
                <span className="text-[11px] text-muted-foreground">
                  {validation.errors.length} 错误 · {validation.warnings.length} 提示
                </span>
              </div>
              {validation.errors.length === 0 && validation.warnings.length === 0 ? (
                <div className="flex items-center gap-2 rounded-md bg-emerald-500/10 p-2.5 text-xs text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="size-4 shrink-0" />
                  所有节点拓扑、必填输入与端口类型均已通过校验！
                </div>
              ) : (
                <div className="grid max-h-72 gap-1.5 overflow-y-auto">
                  {validation.errors.map((iss, idx) => (
                    <button
                      key={`e-${idx}`}
                      type="button"
                      onClick={() => {
                        if (iss.node_id) {
                          setSelectedNodeId(iss.node_id)
                          setFocusRequest({ nodeId: iss.node_id, nonce: Date.now() })
                        }
                      }}
                      className="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/5 p-2 text-left text-xs text-destructive hover:bg-destructive/10"
                    >
                      <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
                      <span>{iss.message}</span>
                    </button>
                  ))}
                  {validation.warnings.map((iss, idx) => (
                    <button
                      key={`w-${idx}`}
                      type="button"
                      onClick={() => {
                        if (iss.node_id) {
                          setSelectedNodeId(iss.node_id)
                          setFocusRequest({ nodeId: iss.node_id, nonce: Date.now() })
                        }
                      }}
                      className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-left text-xs text-amber-800 hover:bg-amber-500/10 dark:text-amber-200"
                    >
                      <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                      <span>{iss.message}</span>
                    </button>
                  ))}
                </div>
              )}
            </PopoverContent>
          </Popover>

          {/* Prelabel Compatibility Popover */}
          <Popover>
            <PopoverTrigger asChild>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className={cn(
                  "h-8 gap-1.5 text-xs",
                  validation.prelabel_compatible
                    ? "border-emerald-500/35 bg-emerald-500/5 text-emerald-700 dark:text-emerald-300"
                    : "text-muted-foreground"
                )}
              >
                {validation.prelabel_compatible ? (
                  <>
                    <Sparkles className="size-3.5" />
                    可直连预标注
                  </>
                ) : (
                  <>
                    <GitBranch className="size-3.5" />
                    DAG 编排态
                  </>
                )}
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-80 p-3 text-xs">
              <div className="mb-1.5 font-semibold">智能预标注兼容状态</div>
              {validation.prelabel_compatible ? (
                <div className="grid gap-1.5 text-muted-foreground">
                  <p className="text-emerald-700 dark:text-emerald-300">
                    已编译为 {validation.prelabel.steps.length} 步
                    {validation.prelabel.steps.some((s) => s.model === "result_merge")
                      ? "多路并行 DAG "
                      : "顺序"}
                    预标注流程，可直接用于「新建预标注任务」。
                  </p>
                  <div className="flex flex-wrap gap-1 pt-1">
                    {validation.prelabel.steps.map((st, idx) => (
                      <Badge
                        key={idx}
                        variant={st.disabled ? "outline" : "secondary"}
                        className={cn(
                          "text-[10px]",
                          st.disabled && "border-dashed text-muted-foreground line-through"
                        )}
                      >
                        {idx + 1}. {st.title || getNodeSpec(st.model, catalog).short_name}
                        {st.disabled ? "（默认跳过）" : ""}
                      </Badge>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="grid gap-1.5 text-muted-foreground">
                  <p>
                    当前模板保存与编辑不受影响，但暂不可直接发起「智能预标注」批量任务，原因如下：
                  </p>
                  <ul className="list-disc space-y-1 pl-4 text-[11px]">
                    {validation.prelabel.reasons.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}
            </PopoverContent>
          </Popover>

          <div className="mx-0.5 h-5 w-px bg-border" />

          {!readOnly && (
            <>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-8"
                title="撤销 (Ctrl+Z)"
                disabled={past.length === 0}
                onClick={handleUndo}
              >
                <Undo2 className="size-4" />
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-8"
                title="重做 (Ctrl+Shift+Z)"
                disabled={future.length === 0}
                onClick={handleRedo}
              >
                <Redo2 className="size-4" />
              </Button>
            </>
          )}

          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-8 gap-1 text-xs"
            onClick={() => void handleExport()}
          >
            <Download className="size-3.5" />
            导出
          </Button>

          {readOnly ? (
            <Button
              type="button"
              size="sm"
              className="h-8 gap-1 text-xs"
              disabled={cloning}
              onClick={() => void handleCloneBuiltin()}
            >
              <Copy className="size-3.5" />
              {cloning ? "复制中…" : "复制为自定义模板"}
            </Button>
          ) : (
            <Button
              type="button"
              size="sm"
              className="h-8 gap-1 text-xs"
              disabled={saving}
              onClick={() => void handleSave()}
            >
              <Save className="size-3.5" />
              {saving ? "保存中…" : isNew ? "创建模板" : "保存模板"}
            </Button>
          )}

          {!isNew && loadedTemplate && validation.prelabel_compatible && !dirty && (
            <Button
              size="sm"
              variant="secondary"
              className="h-8 gap-1 border border-emerald-500/35 bg-emerald-500/10 text-xs text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
              asChild
            >
              <Link to={newPrelabelFromPipelinePath(loadedTemplate.id)}>
                <Play className="size-3.5" />
                发起预标注
              </Link>
            </Button>
          )}
        </div>
      </header>

      {/* ========== MAIN 3-PANE STUDIO WORKSPACE ========== */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Node Library Palette */}
        {paletteOpen ? (
          <aside className="flex h-full w-64 shrink-0 flex-col border-r bg-card">
            <div className="flex items-center justify-between border-b px-3 py-2.5">
              <span className="text-xs font-semibold">节点组件库 ({catalog.length})</span>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-6"
                title="收起组件库"
                onClick={() => setPaletteOpen(false)}
              >
                <PanelLeftClose className="size-3.5" />
              </Button>
            </div>

            <div className="border-b p-2.5">
              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  className="h-8 pl-8 text-xs"
                  value={paletteSearch}
                  onChange={(e) => setPaletteSearch(e.target.value)}
                  placeholder="搜索模型或控制节点…"
                />
              </div>
              <p className="mt-1.5 text-[10px] text-muted-foreground">
                {readOnly
                  ? "内置模板为只读视图，复制后可自由拖入或连线编辑。"
                  : "点击添加或直接拖拽节点到右侧画布；从节点右侧圆点拖出连线。"}
              </p>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-2.5">
              {filteredPalette.map((group) => (
                <div key={group.category} className="grid gap-1.5">
                  <div className="px-1 text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
                    {group.meta.label}
                  </div>
                  {group.items.map((spec) => {
                    const Icon = getNodeIcon(spec.type)
                    const accent = getNodeAccent(spec.type, catalog)
                    const startDisabled =
                      spec.type === "start" &&
                      graph.nodes.some((n) => n.type === "start")
                    const disabled = readOnly || startDisabled
                    return (
                      <div
                        key={spec.type}
                        draggable={!disabled}
                        onDragStart={(e) => {
                          if (disabled) return
                          e.dataTransfer.setData(
                            "application/x-tm-pipeline-node",
                            spec.type
                          )
                          e.dataTransfer.effectAllowed = "copy"
                        }}
                        onClick={() => !disabled && handleAddNode(spec.type)}
                        className={cn(
                          "group flex items-start gap-2.5 rounded-lg border bg-background p-2 transition",
                          disabled
                            ? "cursor-not-allowed opacity-50"
                            : "cursor-grab hover:border-primary/50 hover:bg-accent/40 active:cursor-grabbing"
                        )}
                      >
                        <div
                          className={cn(
                            "mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-md shadow-xs",
                            accent.iconBox
                          )}
                        >
                          <Icon className="size-3.5" />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-1">
                            <span className="truncate text-xs font-medium">
                              {spec.short_name}
                            </span>
                            {!disabled && (
                              <Plus className="size-3 text-muted-foreground opacity-0 transition group-hover:opacity-100" />
                            )}
                          </div>
                          <p className="mt-0.5 line-clamp-2 text-[10px] leading-snug text-muted-foreground">
                            {spec.description}
                          </p>
                        </div>
                      </div>
                    )
                  })}
                </div>
              ))}
            </div>
          </aside>
        ) : (
          <div className="flex shrink-0 flex-col items-center border-r bg-card p-1.5">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8"
              title="展开节点组件库"
              onClick={() => setPaletteOpen(true)}
            >
              <PanelLeftOpen className="size-4" />
            </Button>
          </div>
        )}

        {/* Center Interactive Dify-Style Node Canvas */}
        <PipelineCanvas
          graph={graph}
          validation={validation}
          catalog={catalog}
          selectedNodeId={selectedNodeId}
          selectedEdgeId={selectedEdgeId}
          readOnly={readOnly}
          focusRequest={focusRequest}
          fitRequestNonce={fitNonce}
          onSelectNode={setSelectedNodeId}
          onSelectEdge={setSelectedEdgeId}
          onMoveNode={handleMoveNode}
          onCancelMoveNode={handleCancelMoveNode}
          onConnectNodes={handleConnectNodes}
          onDeleteEdge={handleDeleteEdge}
          onDeleteNode={handleDeleteNode}
          onDropNewNode={(type, pos) => handleAddNode(type, pos)}
          onAutoLayout={handleAutoLayout}
        />

        {/* Right Node Inspector Drawer */}
        <div className="h-full w-[388px] shrink-0 overflow-hidden">
          <NodeInspector
            graph={graph}
            node={selectedNode}
            validation={validation}
            catalog={catalog}
            vlmPresets={vlmPresets}
            services={services}
            serveNodes={serveNodes}
            warehouseModels={warehouseModels}
            readOnly={readOnly}
            onChangeNode={handleChangeNode}
            onDuplicateNode={handleDuplicateNode}
            onDeleteNode={handleDeleteNode}
            onClose={() => setSelectedNodeId(null)}
          />
        </div>
      </div>

      {/* Template Metadata Settings Dialog */}
      <Dialog open={metaDialogOpen} onOpenChange={setMetaDialogOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>流水线模板基础信息</DialogTitle>
            <DialogDescription>
              配置模板名称、分类、标签与业务用途说明，便于团队在模板库和智能预标注中检索复用。
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-3 py-1">
            <div className="grid gap-1.5">
              <Label className="text-xs">模板名称</Label>
              <Input
                className="h-8 text-xs"
                value={name}
                onChange={(e) => {
                  setName(e.target.value)
                  setDirty(true)
                }}
                placeholder="例如：金属表面划痕三段式预标注流水线"
              />
            </div>
            <div className="grid gap-1.5">
              <Label className="text-xs">分类</Label>
              <Select
                value={category}
                onValueChange={(v) => {
                  setCategory(v as PipelineTemplateCategory)
                  setDirty(true)
                }}
              >
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="local">纯本地视觉</SelectItem>
                  <SelectItem value="vlm">VLM 复核</SelectItem>
                  <SelectItem value="dag">DAG 高级编排</SelectItem>
                  <SelectItem value="custom">自定义</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="grid gap-1.5">
              <Label className="text-xs">标签（逗号分隔）</Label>
              <Input
                className="h-8 text-xs"
                value={tagsText}
                onChange={(e) => {
                  setTagsText(e.target.value)
                  setDirty(true)
                }}
                placeholder="工业质检, 划痕, VLM 复核"
              />
            </div>
            <div className="grid gap-1.5">
              <Label className="text-xs">模板说明</Label>
              <Textarea
                rows={3}
                className="text-xs"
                value={description}
                onChange={(e) => {
                  setDescription(e.target.value)
                  setDirty(true)
                }}
                placeholder="描述适用产线场景、需要哪些输入以及期望输出产物…"
              />
            </div>
          </div>
          <DialogFooter>
            <Button
              type="button"
              size="sm"
              onClick={() => setMetaDialogOpen(false)}
            >
              完成
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
