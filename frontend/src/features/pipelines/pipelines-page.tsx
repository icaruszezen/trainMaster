import { useMemo, useRef, useState } from "react"
import { Link, useNavigate } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertCircle,
  BrainCircuit,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  GitBranch,
  Layers,
  Pencil,
  Play,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
  Workflow,
} from "lucide-react"
import { toast } from "sonner"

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
import {
  getNodeSpec,
  TEMPLATE_CATEGORY_META,
} from "@/features/pipelines/catalog"
import { MiniTopology } from "@/features/pipelines/components/mini-topology"
import {
  NEW_PIPELINE_PATH,
  newPrelabelFromPipelinePath,
  pipelineEditorPath,
} from "@/features/pipelines/paths"
import type {
  ImportPipelineTemplateInput,
  PipelineNodeType,
  PipelineTemplate,
} from "@/features/pipelines/types"
import { AI_CONFIG_PATH, PRELABEL_PATH } from "@/features/prelabel/paths"
import { formatDateTime } from "@/lib/format"
import { cn } from "@/lib/utils"

type FilterTab = "all" | "compatible" | "local" | "vlm" | "dag" | "custom"

const FILTER_TABS: { key: FilterTab; label: string }[] = [
  { key: "all", label: "全部模板" },
  { key: "compatible", label: "可直连智能预标注" },
  { key: "local", label: "纯本地视觉" },
  { key: "vlm", label: "VLM 复核" },
  { key: "dag", label: "DAG 高级编排" },
  { key: "custom", label: "我的自定义" },
]

export function PipelinesPage() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [search, setSearch] = useState("")
  const [filterTab, setFilterTab] = useState<FilterTab>("all")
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

  const stats = useMemo(() => {
    const total = templates.length
    const compatible = templates.filter((t) => t.prelabel_compatible).length
    const custom = templates.filter((t) => !t.is_builtin).length
    const builtin = templates.filter((t) => t.is_builtin).length
    return { total, compatible, custom, builtin }
  }, [templates])

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return templates.filter((t) => {
      if (filterTab === "compatible" && !t.prelabel_compatible) return false
      if (filterTab === "custom" && t.is_builtin) return false
      if (
        (filterTab === "local" || filterTab === "vlm" || filterTab === "dag") &&
        t.category !== filterTab
      ) {
        return false
      }
      if (!q) return true
      return (
        t.name.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q) ||
        t.tags.some((tag) => tag.toLowerCase().includes(q)) ||
        t.model_keys.some((mk) => mk.toLowerCase().includes(q))
      )
    })
  }, [templates, search, filterTab])

  const invalidate = () => {
    void qc.invalidateQueries({ queryKey: pipelineKeys.all })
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

  return (
    <div className="mx-auto grid w-full max-w-7xl gap-6">
      {/* 顶部标题区 */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="grid min-w-0 max-w-3xl flex-1 gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <Workflow className="size-5 text-primary" />
            <h1 className="text-2xl font-semibold tracking-tight">AI 流水线</h1>
            <Badge variant="secondary" className="text-xs">
              Dify 风格节点编排 · 输入输出变量映射 · 联动智能预标注
            </Badge>
          </div>
          <p className="text-sm text-muted-foreground">
            以可视化节点图自由编排 11 大 AI 视觉模型、模型仓库 YOLO 模型以及框过滤、多路结果合并与条件分支节点；支持精细配置上游输入来源与启用输出产物，兼容模板可直接发起智能预标注批量任务。
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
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
              新建流水线模板
            </Link>
          </Button>
        </div>
      </div>

      {/* KPI 概览条 */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">流水线模板总数</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {stats.total}
              </div>
            </div>
            <Workflow className="size-5 text-primary/80" />
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">可直连智能预标注</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {stats.compatible}
                <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                  套可直接运行（含并行汇总）
                </span>
              </div>
            </div>
            <Sparkles className="size-5 text-emerald-500/80" />
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">自定义流水线</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {stats.custom}
              </div>
            </div>
            <Layers className="size-5 text-blue-500/80" />
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">系统内置起始模板</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {stats.builtin}
                <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                  含 DAG 示例
                </span>
              </div>
            </div>
            <GitBranch className="size-5 text-violet-500/80" />
          </CardContent>
        </Card>
      </div>

      {/* 搜索与分类过滤条 */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {FILTER_TABS.map((tab) => (
            <button
              key={tab.key}
              type="button"
              onClick={() => setFilterTab(tab.key)}
              className={cn(
                "rounded-lg border px-3 py-1.5 text-xs font-medium transition",
                filterTab === tab.key
                  ? "border-primary bg-primary text-primary-foreground shadow-xs"
                  : "border-border bg-card text-muted-foreground hover:border-primary/40 hover:text-foreground"
              )}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            className="h-8 pl-8 text-xs"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="搜索模板名、模型或标签…"
          />
        </div>
      </div>

      {/* 模板网格 */}
      {templatesQ.isLoading ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {[1, 2, 3, 4, 5, 6].map((i) => (
            <Card key={i} className="h-72 animate-pulse bg-muted/30" />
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
      ) : filtered.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-14 text-center">
            <Workflow className="mb-3 size-10 text-muted-foreground/40" />
            <p className="text-sm font-medium">没有匹配的流水线模板</p>
            <p className="mt-1 text-xs text-muted-foreground">
              尝试调整搜索筛选条件，或立即创建一个全新的节点式 AI 流水线模板。
            </p>
            <Button size="sm" className="mt-4" asChild>
              <Link to={NEW_PIPELINE_PATH}>
                <Plus className="size-4" />
                新建流水线模板
              </Link>
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((tpl) => {
            const catMeta =
              TEMPLATE_CATEGORY_META[tpl.category] ?? TEMPLATE_CATEGORY_META.custom
            const errCount = tpl.validation?.errors?.length ?? 0

            return (
              <Card
                key={tpl.id}
                className="group flex flex-col overflow-hidden transition hover:border-primary/45 hover:shadow-md"
              >
                <CardContent className="flex flex-1 flex-col gap-3 p-4">
                  {/* Card Header */}
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <Link
                        to={pipelineEditorPath(tpl.id)}
                        className="line-clamp-1 text-sm font-semibold transition group-hover:text-primary"
                      >
                        {tpl.name}
                      </Link>
                      <div className="mt-1 flex flex-wrap items-center gap-1">
                        {tpl.is_builtin ? (
                          <Badge
                            variant="secondary"
                            className="h-4.5 px-1.5 text-[10px]"
                          >
                            系统内置
                          </Badge>
                        ) : (
                          <Badge
                            variant="outline"
                            className="h-4.5 border-blue-500/35 bg-blue-500/10 px-1.5 text-[10px] text-blue-700 dark:text-blue-300"
                          >
                            自定义
                          </Badge>
                        )}
                        {(tpl.is_builtin || tpl.category !== "custom") && (
                          <Badge
                            variant="outline"
                            className={cn("h-4.5 px-1.5 text-[10px]", catMeta.badgeClass)}
                          >
                            {catMeta.label}
                          </Badge>
                        )}
                        {tpl.is_valid ? (
                          <Badge
                            variant="outline"
                            className="h-4.5 gap-0.5 border-emerald-500/35 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-300"
                          >
                            <CheckCircle2 className="size-2.5" />
                            校验通过
                          </Badge>
                        ) : (
                          <Badge
                            variant="outline"
                            className="h-4.5 gap-0.5 border-destructive/40 bg-destructive/10 px-1.5 text-[10px] text-destructive"
                          >
                            <AlertCircle className="size-2.5" />
                            草稿 · {errCount} 项待完善
                          </Badge>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Mini Topology Preview */}
                  <Link
                    to={pipelineEditorPath(tpl.id)}
                    className="block focus-visible:outline-none"
                  >
                    <MiniTopology graph={tpl.graph} catalog={catalog} />
                  </Link>

                  {/* Description */}
                  <p className="line-clamp-2 min-h-[2.5rem] text-xs leading-relaxed text-muted-foreground">
                    {tpl.description || "暂无说明"}
                  </p>

                  {/* Node summary & Compatibility */}
                  <div className="flex flex-wrap items-center gap-1">
                    {tpl.model_keys.slice(0, 4).map((mk) => {
                      const sp = getNodeSpec(mk as PipelineNodeType, catalog)
                      return (
                        <span
                          key={mk}
                          className="rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium"
                        >
                          {sp?.short_name ?? mk}
                        </span>
                      )
                    })}
                    {tpl.model_keys.length > 4 && (
                      <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
                        +{tpl.model_keys.length - 4}
                      </span>
                    )}
                    <span className="ml-auto text-[10px] text-muted-foreground tabular-nums">
                      {tpl.node_count} 节点 · {tpl.graph.edges.length} 连线
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 border-t pt-2.5">
                    {tpl.prelabel_compatible ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
                        <Sparkles className="size-3" />
                        可直接用于智能预标注
                      </span>
                    ) : !tpl.is_valid ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-amber-700 dark:text-amber-300">
                        <AlertCircle className="size-3" />
                        草稿（待完善校验）
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
                        <GitBranch className="size-3" />
                        DAG 编排模板
                      </span>
                    )}
                    <span className="text-[10px] text-muted-foreground">
                      {formatDateTime(tpl.updated_at)}
                    </span>
                  </div>

                  {/* Card Actions */}
                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                    <Button
                      size="sm"
                      variant="default"
                      className="h-7 flex-1 gap-1 text-xs"
                      asChild
                    >
                      <Link to={pipelineEditorPath(tpl.id)}>
                        {tpl.is_builtin ? (
                          <>
                            <Eye className="size-3.5" />
                            查看画布
                          </>
                        ) : (
                          <>
                            <Pencil className="size-3.5" />
                            画布编辑
                          </>
                        )}
                      </Link>
                    </Button>

                    {tpl.prelabel_compatible && (
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-7 gap-1 border-emerald-500/40 text-xs text-emerald-700 hover:bg-emerald-500/10 dark:text-emerald-300"
                        asChild
                      >
                        <Link to={newPrelabelFromPipelinePath(tpl.id)}>
                          <Play className="size-3" />
                          发起预标注
                        </Link>
                      </Button>
                    )}

                    <Button
                      type="button"
                      size="icon"
                      variant="outline"
                      className="size-7"
                      title="复制为自定义模板"
                      disabled={busyId === tpl.id}
                      onClick={() => void handleClone(tpl)}
                    >
                      <Copy className="size-3.5" />
                    </Button>
                    <Button
                      type="button"
                      size="icon"
                      variant="outline"
                      className="size-7"
                      title="导出 JSON"
                      onClick={() => void handleExport(tpl)}
                    >
                      <Download className="size-3.5" />
                    </Button>
                    {!tpl.is_builtin && (
                      <Button
                        type="button"
                        size="icon"
                        variant="outline"
                        className="size-7 text-destructive hover:bg-destructive/10 hover:text-destructive"
                        title="删除模板"
                        disabled={busyId === tpl.id}
                        onClick={() => setDeleteTarget(tpl)}
                      >
                        <Trash2 className="size-3.5" />
                      </Button>
                    )}
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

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
              选择由平台导出的 `.pipeline.json` 文件或直接粘贴 JSON 内容，导入后将以自定义模板保存并自动打开画布。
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
              <Label className="text-xs">模板名称（可选，留空沿用 JSON 内名称）</Label>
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
