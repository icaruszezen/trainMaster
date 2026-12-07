import { useEffect, useMemo, useRef, useState } from "react"
import { Link, useNavigate, useParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertTriangle,
  ArrowDownWideNarrow,
  ArrowLeft,
  ArrowRight,
  Bot,
  CheckCircle2,
  ChevronDown,
  Columns4,
  Download,
  ExternalLink,
  Eye,
  FileText,
  Flame,
  GitBranch,
  LayoutGrid,
  Layers,
  MessageSquareText,
  RotateCcw,
  ScanEye,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Trash2,
  Workflow,
  XCircle,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { fileUrl, thumbnailUrl } from "@/features/datasets/api"
import {
  activatePrelabelJobAnnotation,
  cancelPrelabelJob,
  createPrelabelJobExport,
  deletePrelabelJob,
  prelabelArtifactUrl,
  prelabelJobAnnotationsQuery,
  prelabelJobImagesQuery,
  prelabelJobQuery,
  prelabelJobReportUrl,
  prelabelKeys,
  prelabelVLMPresetsQuery,
  retryPrelabelJob,
  stepDisplayName,
  type PrelabelExportWhat,
  type PrelabelJobImage,
} from "@/features/prelabel/api"
import { Compare5Card } from "@/features/prelabel/components/compare5-card"
import { FunnelMetricsBar } from "@/features/prelabel/components/funnel-metrics-bar"
import {
  AnomalyScoreBadge,
  DEFAULT_HEATMAP_OPACITY,
  HeatmapControlBar,
  HeatmapLegendBar,
  type HeatmapViewMode,
} from "@/features/prelabel/components/heatmap-controls"
import { PrelabelCanvas } from "@/features/prelabel/components/prelabel-canvas"
import {
  RecomputeBoxesDialog,
  SyncReviewDialog,
  VLMRelabelDialog,
} from "@/features/prelabel/components/stage-rerun-dialogs"
import { VLMAuditDialog } from "@/features/prelabel/components/vlm-audit-dialog"
import { PRELABEL_PATH } from "@/features/prelabel/paths"
import {
  modelProducesHeatmaps,
  modelProducesMasks,
} from "@/features/prelabel/preset-helpers"
import { projectClassesQuery } from "@/features/projects/api"
import {
  AI_BUCKET_META,
  AI_BUCKET_ORDER,
  formatRiskScore,
  isAIBucket,
} from "@/features/reviews/ai-triage"
import { usePageTitle } from "@/hooks/use-page-title"
import { formatDateTime, formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

type GalleryViewMode = "original" | "overlay" | "heatmap"
type GalleryLayoutPref = "auto" | "compare5" | "grid"

const EXPORT_LABELS: Record<PrelabelExportWhat, string> = {
  all: "全量打包（COCO + YOLO + Mask + 热图 + 报告）",
  coco: "仅导出 COCO JSON",
  yolo: "仅导出 YOLO Labels",
  masks: "仅导出像素 Mask PNG",
  report: "仅导出 HTML 质检报告",
}

export function PrelabelJobDetailPage() {
  const { jobId } = useParams()
  const id = Number(jobId)
  const navigate = useNavigate()
  const qc = useQueryClient()

  const [roleTab, setRoleTab] = useState<"target" | "ok_sample">("target")
  const [filter, setFilter] = useState<string>("all")
  const [sort, setSort] = useState<"position" | "score_desc" | "risk_desc">("position")
  const [galleryLayoutPref, setGalleryLayoutPref] =
    useState<GalleryLayoutPref>("auto")
  const [galleryView, setGalleryView] = useState<GalleryViewMode>("original")
  const [selectedImage, setSelectedImage] = useState<PrelabelJobImage | null>(null)
  const [auditImage, setAuditImage] = useState<PrelabelJobImage | null>(null)
  const [showRejected, setShowRejected] = useState(true)
  const [heatmapMode, setHeatmapMode] = useState<HeatmapViewMode>("overlay")
  const [heatmapOpacity, setHeatmapOpacity] = useState(DEFAULT_HEATMAP_OPACITY)
  const [showMask, setShowMask] = useState(true)
  const [exporting, setExporting] = useState(false)
  const [activatingAnnId, setActivatingAnnId] = useState<number | null>(null)
  const [recomputeOpen, setRecomputeOpen] = useState(false)
  const [relabelOpen, setRelabelOpen] = useState(false)
  const [syncReviewOpen, setSyncReviewOpen] = useState(false)

  const jobQ = useQuery({
    ...prelabelJobQuery(id),
    enabled: Number.isFinite(id) && id > 0,
  })
  const imagesQ = useQuery({
    ...prelabelJobImagesQuery(id, {
      role: roleTab,
      filter: roleTab === "target" ? filter : "all",
      sort: roleTab === "target" ? sort : "position",
      limit: 60,
      offset: 0,
    }),
    enabled: Number.isFinite(id) && id > 0,
  })
  const annotationsQ = useQuery({
    ...prelabelJobAnnotationsQuery(id),
    enabled: Number.isFinite(id) && id > 0,
  })
  const vlmPresetsQ = useQuery(prelabelVLMPresetsQuery())

  const job = jobQ.data
  const images = imagesQ.data?.items ?? []
  const annotations = annotationsQ.data?.items ?? []
  const vlmPresets = vlmPresetsQ.data?.items ?? []

  // Refresh annotation versions & images whenever polled job transitions status or active version.
  const prevJobSigRef = useRef<string>("")
  useEffect(() => {
    if (!job) return
    const sig = `${job.status}|${job.active_annotation_id ?? ""}|${job.annotations_count ?? 0}`
    if (prevJobSigRef.current && prevJobSigRef.current !== sig) {
      void qc.invalidateQueries({ queryKey: prelabelKeys.jobAnnotations(job.id) })
      void qc.invalidateQueries({ queryKey: prelabelKeys.all })
    }
    prevJobSigRef.current = sig
  }, [job, qc])

  const projectClassesQ = useQuery({
    ...projectClassesQuery(job?.project?.id ?? 0),
    enabled: Boolean(job?.project?.id),
  })
  const projectClasses = useMemo(
    () => (projectClassesQ.data?.items ?? []).map((c) => c.name),
    [projectClassesQ.data]
  )

  usePageTitle(job ? job.name : jobQ.isPending ? null : "预标注任务不存在")

  const heatmapModel = useMemo(() => {
    const found = job?.pipeline.find((s) => modelProducesHeatmaps(s.model))
    return found?.model
  }, [job])

  if (jobQ.isPending) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Spinner className="size-6" />
      </div>
    )
  }
  if (!job) {
    return (
      <div className="mx-auto grid max-w-3xl gap-4 py-12 text-center">
        <div className="text-lg font-medium">预标注任务不存在或已被删除</div>
        <div>
          <Button asChild variant="outline">
            <Link to={PRELABEL_PATH}>返回智能预标注</Link>
          </Button>
        </div>
      </div>
    )
  }

  const isBusy = job.status === "running" || job.status === "queued"
  const usesVLM = job.pipeline.some((s) => s.model === "vlm")
  const hasTriage =
    job.pipeline.some(
      (s) => s.model === "yolo" || s.model === "if_else" || s.model === "domain_group"
    ) || images.some((it) => Boolean(it.triage_bucket))
  const producesMasks = job.pipeline.some((s) => modelProducesMasks(s.model))
  const heatmapCount = job.counts.heatmap_count ?? 0
  const rawHeatmapCount = job.counts.raw_heatmap_count ?? 0
  const flaggedCount = job.counts.flagged_images ?? 0
  const needsReviewCount = job.counts.needs_review_boxes ?? 0
  const hasBoxes = job.counts.accepted_boxes + job.counts.rejected_boxes > 0
  const hasHeatmaps =
    heatmapCount > 0 ||
    Boolean(heatmapModel) ||
    images.some((img) => Boolean(img.heatmap_path))
  const hasCompare5Data =
    hasHeatmaps ||
    job.counts.mask_count > 0 ||
    usesVLM ||
    images.some(
      (img) =>
        Boolean(img.heatmap_path) ||
        Boolean(img.vlm_records && img.vlm_records.length > 0) ||
        img.boxes.some((b) => Boolean(b.mask_path) || Boolean(b.vlm))
    )
  const effectiveLayout: "compare5" | "grid" =
    roleTab !== "target"
      ? "grid"
      : galleryLayoutPref === "auto"
        ? hasCompare5Data
          ? "compare5"
          : "grid"
        : galleryLayoutPref

  const hasExplicitActiveFlag = annotations.some((a) => a.is_active)
  const activeAnnotation =
    annotations.find((a) => a.is_active) ??
    annotations.find((a) => a.id === job.active_annotation_id) ??
    null

  const refresh = () => {
    void qc.invalidateQueries({ queryKey: prelabelKeys.job(job.id) })
    void qc.invalidateQueries({ queryKey: prelabelKeys.jobAnnotations(job.id) })
    void qc.invalidateQueries({ queryKey: prelabelKeys.all })
  }

  const handleActivateAnnotation = async (annId: number) => {
    setActivatingAnnId(annId)
    try {
      await activatePrelabelJobAnnotation(job.id, annId)
      const target = annotations.find((a) => a.id === annId)
      toast.success(
        target
          ? `已切换并激活版本 v${target.version_no} · ${target.name}`
          : "已切换并激活标注版本"
      )
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "切换标注版本失败")
    } finally {
      setActivatingAnnId(null)
    }
  }

  const handleExport = async (what: PrelabelExportWhat = "all") => {
    setExporting(true)
    try {
      const ticket = await createPrelabelJobExport(job.id, what)
      const a = document.createElement("a")
      a.href = ticket.url
      a.download = ticket.file_name
      document.body.appendChild(a)
      a.click()
      a.remove()
      toast.success(`正在下载：${EXPORT_LABELS[what]}`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导出失败")
    } finally {
      setExporting(false)
    }
  }

  const pct =
    job.progress_total > 0
      ? Math.min(100, Math.round((job.progress_done / job.progress_total) * 100))
      : 0

  const selectedFirstMask = selectedImage?.boxes.find((b) => b.mask_path)?.mask_path
  const selectedHeatmapUrl = selectedImage?.heatmap_path
    ? prelabelArtifactUrl(job.id, "heatmaps", selectedImage.heatmap_path)
    : null

  const filterButtons = [
    { key: "all", label: "全部" },
    { key: "with_boxes", label: "有有效框" },
    { key: "without_boxes", label: "无框 / OK" },
    ...(hasHeatmaps ? [{ key: "with_heatmaps", label: "含异常热图" }] : []),
    ...(flaggedCount > 0 ? [{ key: "flagged", label: `位置/残缺提醒 (${flaggedCount})` }] : []),
    ...(needsReviewCount > 0
      ? [{ key: "needs_review", label: `待人工复核 (${needsReviewCount})` }]
      : []),
    ...(usesVLM || job.counts.rejected_boxes > 0
      ? [{ key: "rejected", label: "含 VLM 拒绝框" }]
      : []),
    ...(hasTriage
      ? [
          ...AI_BUCKET_ORDER.map((bk) => ({
            key: bk,
            label: AI_BUCKET_META[bk].shortLabel,
          })),
          { key: "vlm_conflict", label: "VLM 存疑" },
        ]
      : []),
    ...(producesMasks || job.counts.mask_count > 0
      ? [{ key: "with_masks", label: "含像素 Mask" }]
      : []),
    { key: "failed", label: "推理失败" },
  ]

  return (
    <div className="mx-auto grid w-full max-w-7xl gap-6">
      {/* 顶栏 */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="grid gap-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="ghost" size="xs" asChild>
              <Link to={PRELABEL_PATH}>
                <ArrowLeft className="size-3.5" />
                返回列表
              </Link>
            </Button>
            <h1 className="text-xl font-semibold">{job.name}</h1>
            <Badge
              variant={job.status === "succeeded" ? "default" : "outline"}
              className={
                job.status === "succeeded"
                  ? "bg-emerald-600 hover:bg-emerald-600"
                  : job.status === "failed"
                    ? "border-destructive text-destructive"
                    : ""
              }
            >
              {job.status === "succeeded"
                ? "已完成"
                : job.status === "running"
                  ? "运行中"
                  : job.status === "queued"
                    ? "排队中"
                    : job.status === "failed"
                      ? "失败"
                      : "已取消"}
            </Badge>
            {!usesVLM && (
              <Badge
                variant="outline"
                className="gap-1 border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
              >
                <ShieldCheck className="size-3" />
                纯本地 · 无 VLM
              </Badge>
            )}
            {hasHeatmaps && (
              <Badge
                variant="outline"
                className="gap-1 border-orange-500/40 bg-orange-500/10 text-[11px] text-orange-700 dark:text-orange-300"
              >
                <Flame className="size-3" />
                异常热力图
              </Badge>
            )}
            {job.project && <Badge variant="secondary">项目：{job.project.name}</Badge>}
            {job.pipeline_template_name &&
              (job.pipeline_template_id ? (
                <Link to={`/ai/pipelines/${job.pipeline_template_id}`}>
                  <Badge
                    variant="outline"
                    className="gap-1 border-primary/40 bg-primary/5 text-[11px] text-primary hover:bg-primary/10"
                  >
                    <Workflow className="size-3" />
                    流水线模板：{job.pipeline_template_name}
                  </Badge>
                </Link>
              ) : (
                <Badge variant="outline" className="gap-1 text-[11px]">
                  <Workflow className="size-3" />
                  流水线模板：{job.pipeline_template_name}
                </Badge>
              ))}
          </div>
          {job.description && (
            <p className="text-xs text-muted-foreground">{job.description}</p>
          )}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <span>创建时间：{formatDateTime(job.created_at)}</span>
            {job.finished_at && <span>完成时间：{formatDateTime(job.finished_at)}</span>}
            <span>数据集：{job.datasets.map((d) => d.name).join("、")}</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {job.generated_review && (
            <>
              <Button size="sm" asChild className="bg-emerald-600 hover:bg-emerald-700">
                <Link to={`/datasets/reviews/${job.generated_review.id}/workspace`}>
                  <ScanEye className="size-4" />
                  进入人工审图工作台
                </Link>
              </Button>
              <Button size="sm" variant="outline" asChild>
                <Link to={`/datasets/reviews/${job.generated_review.id}`}>
                  查看审图任务详情
                </Link>
              </Button>
            </>
          )}
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                size="sm"
                variant="outline"
                disabled={exporting || job.counts.target_done === 0}
              >
                {exporting ? <Spinner /> : <Download className="size-4" />}
                导出产物
                <ChevronDown className="size-3.5" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-64">
              <DropdownMenuItem onClick={() => void handleExport("all")}>
                全量打包（COCO + YOLO + Mask + 热图 + 报告）
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onClick={() => void handleExport("coco")}>
                仅导出 COCO JSON（coco.json）
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => void handleExport("yolo")}>
                仅导出 YOLO Labels（labels/*.txt + classes.txt）
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => void handleExport("masks")}>
                仅导出像素 Mask（masks/*.png）
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => void handleExport("report")}>
                仅导出 HTML 质检报告（report.html）
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem asChild>
                <a
                  href={prelabelJobReportUrl(job.id)}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center justify-between"
                >
                  <span>新窗口打开在线 HTML 质检报告</span>
                  <ExternalLink className="size-3.5" />
                </a>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          {isBusy && (
            <Button
              size="sm"
              variant="outline"
              onClick={async () => {
                try {
                  await cancelPrelabelJob(job.id)
                  toast.success("任务已取消")
                  refresh()
                } catch (err) {
                  toast.error(err instanceof Error ? err.message : "取消任务失败")
                }
              }}
            >
              <Square className="size-3.5" />
              取消
            </Button>
          )}
          {(job.status === "failed" || job.status === "canceled") && (
            <Button
              size="sm"
              variant="outline"
              onClick={async () => {
                try {
                  await retryPrelabelJob(job.id)
                  toast.success("已从断点重新排队")
                  refresh()
                } catch (err) {
                  toast.error(err instanceof Error ? err.message : "断点重试失败")
                }
              }}
            >
              <RotateCcw className="size-3.5" />
              断点重试
            </Button>
          )}
          <Button
            size="sm"
            variant="ghost"
            className="text-destructive hover:text-destructive"
            onClick={async () => {
              try {
                await deletePrelabelJob(job.id)
                toast.success("已删除预标注任务")
                navigate(PRELABEL_PATH)
              } catch (err) {
                toast.error(err instanceof Error ? err.message : "删除任务失败")
              }
            }}
          >
            <Trash2 className="size-4" />
          </Button>
        </div>
      </div>

      {/* Stage ① 数据质检告警 + Stage ② OK 自校准 + Stage ⑦ 漏斗 KPI 条 */}
      <FunnelMetricsBar
        dataCheck={job.data_check}
        calibration={job.calibration}
        funnel={job.funnel ?? job.summary.funnel}
      />

      {/* 非破坏式标注版本切换 & 阶段级免重跑操作条 */}
      <Card>
        <CardHeader className="pb-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <GitBranch className="size-4 text-primary" />
              标注版本与阶段级迭代（非破坏式）
              {annotations.length > 0 && (
                <Badge variant="secondary" className="text-[10px]">
                  共 {annotations.length} 个版本
                </Badge>
              )}
            </CardTitle>
            <div className="flex flex-wrap items-center gap-1.5">
              <Button
                size="xs"
                variant="outline"
                disabled={
                  isBusy ||
                  job.counts.target_done === 0 ||
                  (rawHeatmapCount === 0 && !hasBoxes)
                }
                onClick={() => setRecomputeOpen(true)}
                title={
                  rawHeatmapCount > 0
                    ? "基于原始浮点热力图秒级调阈值重算出框（免重跑异常推理）"
                    : hasBoxes
                      ? "对已有候选框重新执行 NMS / 包含去重 / 面积过滤等后处理"
                      : "需存在原始热图或候选框产物才可重算"
                }
              >
                <SlidersHorizontal className="size-3.5" />
                调阈值/后处理重算
              </Button>
              <Button
                size="xs"
                variant="outline"
                disabled={isBusy || job.counts.target_done === 0}
                onClick={() => setRelabelOpen(true)}
              >
                <Bot className="size-3.5 text-violet-600" />
                VLM 独立审核打标签
              </Button>
              <Button
                size="xs"
                variant="outline"
                disabled={isBusy || job.counts.target_done === 0}
                onClick={() => setSyncReviewOpen(true)}
              >
                <ScanEye className="size-3.5 text-emerald-600" />
                同步生成审图任务
              </Button>
              {job.counts.target_done > 0 && (
                <Button size="xs" variant="ghost" asChild>
                  <a
                    href={prelabelJobReportUrl(job.id)}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <FileText className="size-3.5" />
                    HTML 质检报告
                  </a>
                </Button>
              )}
            </div>
          </div>
        </CardHeader>
        <CardContent className="grid gap-2">
          {annotations.length > 0 ? (
            <div className="flex flex-wrap items-center gap-2">
              {annotations.map((ann) => {
                const isActive = hasExplicitActiveFlag
                  ? ann.is_active
                  : ann.id === job.active_annotation_id
                const kindLabel =
                  ann.kind === "threshold_recompute"
                    ? "阈值重算"
                    : ann.kind === "vlm_relabel"
                      ? "VLM 打标"
                      : "初始版本"
                return (
                  <button
                    key={ann.id}
                    type="button"
                    disabled={isActive || isBusy || activatingAnnId !== null}
                    onClick={() => void handleActivateAnnotation(ann.id)}
                    className={cn(
                      "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs transition",
                      isActive
                        ? "border-primary bg-primary/10 font-medium text-foreground ring-1 ring-primary/40"
                        : "bg-card text-muted-foreground hover:border-primary/40 hover:text-foreground"
                    )}
                  >
                    {activatingAnnId === ann.id ? (
                      <Spinner className="size-3" />
                    ) : isActive ? (
                      <CheckCircle2 className="size-3.5 text-primary" />
                    ) : null}
                    <span className="font-mono text-[11px]">v{ann.version_no}</span>
                    <span>{ann.name}</span>
                    <Badge variant="secondary" className="px-1 py-0 text-[10px]">
                      {kindLabel}
                    </Badge>
                    {ann.vlm_labeled && (
                      <Badge
                        variant="outline"
                        className="border-violet-500/40 bg-violet-500/10 px-1 py-0 text-[10px] text-violet-700 dark:text-violet-300"
                      >
                        VLM 已标
                      </Badge>
                    )}
                    {Array.isArray(ann.params?.box_sources) &&
                      (ann.params.box_sources as unknown[]).length > 0 && (
                        <Badge
                          variant="outline"
                          className="border-sky-500/40 bg-sky-500/10 px-1 py-0 text-[10px] text-sky-700 dark:text-sky-300"
                        >
                          {(ann.params.box_sources as unknown[]).map(String).join("+")}
                          {(ann.params.box_sources as unknown[]).length > 1
                            ? ` · ${ann.params?.combine_mode === "intersection" ? "交集" : "并集"}`
                            : ""}
                        </Badge>
                      )}
                    {isActive && (
                      <Badge className="bg-primary px-1 py-0 text-[10px]">当前激活</Badge>
                    )}
                  </button>
                )
              })}
            </div>
          ) : (
            <p className="text-xs text-muted-foreground">
              任务完成后自动固化初始版本 v1；后续调阈值重算或 VLM 独立打标将生成 v2 / v3 非破坏式版本，支持随时切换对比。
            </p>
          )}
        </CardContent>
      </Card>

      {/* 流程步骤看板 */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex flex-wrap items-center gap-2 text-sm font-medium">
            <span>流程执行链路与统计</span>
            {job.pipeline.some((s) => s.model === "result_merge") && (
              <Badge
                variant="outline"
                className="border-sky-500/40 bg-sky-500/10 text-[10px] font-normal text-sky-700 dark:text-sky-300"
              >
                多路并行汇总 DAG
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4">
          <div className="flex flex-wrap items-center gap-2">
            {job.pipeline.map((st, idx) => {
              const sum = job.summary.steps?.find((s) => s.step_index === idx)
              const isSkipped = Boolean(st.disabled) || sum?.status === "skipped"
              const isDone =
                !isSkipped && (job.status === "succeeded" || idx < job.current_step_index)
              const isCurrent =
                !isSkipped &&
                (job.status === "running" || job.status === "queued") &&
                idx === job.current_step_index
              const stepMakesHeatmap = modelProducesHeatmaps(st.model)
              const stepLabel = st.title?.trim() || stepDisplayName(st.model)
              return (
                <div key={idx} className="flex items-center gap-2">
                  {idx > 0 && <ArrowRight className="size-4 text-muted-foreground" />}
                  <div
                    className={`grid gap-1 rounded-lg border px-3 py-2 text-xs ${
                      isSkipped
                        ? "border-dashed bg-muted/15 text-muted-foreground opacity-75"
                        : isCurrent
                          ? "border-primary bg-primary/10"
                          : isDone
                            ? "border-emerald-500/40 bg-emerald-500/5"
                            : "bg-muted/20"
                    }`}
                  >
                    <div className="flex items-center gap-1.5 font-medium">
                      {isDone && <CheckCircle2 className="size-3.5 text-emerald-500" />}
                      <span className={isSkipped ? "line-through" : undefined}>
                        步骤 {idx + 1} · {stepLabel}
                      </span>
                      {isSkipped && (
                        <Badge
                          variant="outline"
                          className="h-4 border-dashed px-1 text-[9px] text-muted-foreground"
                        >
                          已跳过
                        </Badge>
                      )}
                      {stepMakesHeatmap && (
                        <Flame
                          className="size-3.5 text-orange-500"
                          aria-label="生成异常热力图"
                        />
                      )}
                    </div>
                    {isSkipped ? (
                      <div className="text-[11px] text-muted-foreground">
                        该支路在汇总节点未启用，已自动跳过
                      </div>
                    ) : sum && (sum.output_boxes > 0 || sum.rejected_boxes || sum.masks_generated) ? (
                      <div className="text-[11px] text-muted-foreground">
                        产出 {sum.output_boxes} 框
                        {sum.rejected_boxes ? ` · 拒检 ${sum.rejected_boxes}` : ""}
                        {sum.needs_review_boxes ? ` · 待复核 ${sum.needs_review_boxes}` : ""}
                        {sum.masks_generated ? ` · Mask ${sum.masks_generated}` : ""}
                      </div>
                    ) : (
                      <div className="text-[11px] text-muted-foreground">
                        {isCurrent ? job.stage || "执行中…" : isDone ? "已完成" : "等待上游"}
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
            <ArrowRight className="size-4 text-muted-foreground" />
            <div
              className={`grid gap-1 rounded-lg border px-3 py-2 text-xs ${
                job.generated_review
                  ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-dashed text-muted-foreground"
              }`}
            >
              <div className="flex items-center gap-1.5 font-medium">
                <ScanEye className="size-3.5" />
                {job.generated_review
                  ? `已生成审图 #${job.generated_review.id}`
                  : "完成后自动生成审图任务"}
              </div>
              <div className="text-[11px]">
                {hasHeatmaps ? "支持画布叠加异常热力图复核" : "人工复核后手动合并版本"}
              </div>
            </div>
          </div>

          {(job.status === "running" || job.status === "queued") && (
            <div className="grid gap-1.5">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>
                  当前阶段：{job.stage || "等待执行"}
                  {job.node ? ` · 节点 ${job.node.name}` : ""}
                </span>
                <span className="tabular-nums">
                  {job.progress_done} / {job.progress_total} ({pct}%)
                </span>
              </div>
              <Progress value={pct} />
            </div>
          )}

          {job.error && (
            <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              <XCircle className="mt-0.5 size-4 shrink-0" />
              <div className="grid gap-1">
                <div className="font-medium">{job.error}</div>
                {job.error_detail && (
                  <pre className="max-h-36 overflow-auto whitespace-pre-wrap rounded bg-background/80 p-2 font-mono text-[11px]">
                    {job.error_detail}
                  </pre>
                )}
              </div>
            </div>
          )}

          {/* 统计数字条 */}
          <div
            className={cn(
              "grid grid-cols-2 gap-3 border-t pt-3 text-xs sm:grid-cols-3",
              hasHeatmaps ? "lg:grid-cols-7" : "lg:grid-cols-6"
            )}
          >
            <div>
              <div className="text-muted-foreground">待预标注图片</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums">
                {formatNumber(job.counts.target_total)}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">OK 正样本</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-emerald-600">
                {formatNumber(job.counts.ok_samples)}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">检出缺陷图</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums">
                {formatNumber(job.counts.images_with_boxes)}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">有效目标框</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-primary">
                {formatNumber(job.counts.accepted_boxes)}
              </div>
            </div>
            {hasHeatmaps && (
              <div>
                <div className="text-muted-foreground">异常热力图</div>
                <div className="mt-0.5 text-lg font-semibold tabular-nums text-orange-600 dark:text-orange-400">
                  {formatNumber(heatmapCount)}
                </div>
              </div>
            )}
            <div>
              <div className="text-muted-foreground">VLM 拒绝误报框</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-rose-500">
                {formatNumber(job.counts.rejected_boxes)}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">像素 Mask</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-cyan-600">
                {formatNumber(job.counts.mask_count)}
              </div>
            </div>
          </div>

          {job.summary.label_counts && Object.keys(job.summary.label_counts).length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 border-t pt-3 text-xs">
              <span className="text-muted-foreground">类别分布：</span>
              {Object.entries(job.summary.label_counts).map(([label, cnt]) => (
                <Badge key={label} variant="secondary">
                  {label} · {cnt}
                </Badge>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* 图片结果画廊 */}
      <Card>
        <CardHeader className="pb-3">
          <div className="grid gap-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <Tabs
                value={roleTab}
                onValueChange={(v) => setRoleTab(v as "target" | "ok_sample")}
              >
                <TabsList>
                  <TabsTrigger value="target">
                    待预标注结果 ({formatNumber(job.counts.target_total)})
                  </TabsTrigger>
                  <TabsTrigger value="ok_sample">
                    OK 正样本 ({formatNumber(job.counts.ok_samples)})
                  </TabsTrigger>
                </TabsList>
              </Tabs>

              {roleTab === "target" && (
                <div className="flex flex-wrap items-center gap-2">
                  {/* 五联图质检视图 vs 经典画廊视图切换 */}
                  <div
                    role="group"
                    aria-label="结果布局模式"
                    className="inline-flex items-center gap-0.5 rounded-md border bg-muted/30 p-0.5 text-[11px]"
                  >
                    <button
                      type="button"
                      onClick={() => setGalleryLayoutPref("compare5")}
                      className={cn(
                        "inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition",
                        effectiveLayout === "compare5"
                          ? "bg-primary text-primary-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      <Columns4 className="size-3" />
                      五联图质检
                    </button>
                    <button
                      type="button"
                      onClick={() => setGalleryLayoutPref("grid")}
                      className={cn(
                        "inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition",
                        effectiveLayout === "grid"
                          ? "bg-background text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      <LayoutGrid className="size-3" />
                      缩略图画廊
                    </button>
                  </div>

                  {/* 经典画廊缩略图热力图预览切换 */}
                  {effectiveLayout === "grid" && hasHeatmaps && (
                    <div
                      role="group"
                      aria-label="画廊缩略图视图"
                      className="inline-flex items-center gap-0.5 rounded-md border bg-muted/30 p-0.5 text-[11px]"
                    >
                      {(
                        [
                          { key: "original", label: "原图", icon: Eye },
                          { key: "overlay", label: "热图叠加", icon: Layers },
                          { key: "heatmap", label: "纯热图", icon: Flame },
                        ] as const
                      ).map((m) => {
                        const Icon = m.icon
                        const active = galleryView === m.key
                        return (
                          <button
                            key={m.key}
                            type="button"
                            onClick={() => setGalleryView(m.key)}
                            className={cn(
                              "inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition",
                              active
                                ? m.key === "original"
                                  ? "bg-background text-foreground shadow-xs"
                                  : "bg-orange-600 text-white shadow-xs"
                                : "text-muted-foreground hover:text-foreground"
                            )}
                          >
                            <Icon className="size-3" />
                            {m.label}
                          </button>
                        )
                      })}
                    </div>
                  )}

                  {/* 排序切换 */}
                  {hasTriage && (
                    <Button
                      size="xs"
                      variant={sort === "risk_desc" ? "default" : "outline"}
                      className={
                        sort === "risk_desc"
                          ? "bg-red-600 text-white hover:bg-red-700"
                          : ""
                      }
                      onClick={() =>
                        setSort((prev) =>
                          prev === "risk_desc" ? "position" : "risk_desc"
                        )
                      }
                    >
                      <ArrowDownWideNarrow className="size-3.5" />
                      {sort === "risk_desc" ? "按风险分降序中" : "按风险分排序"}
                    </Button>
                  )}
                  {hasHeatmaps && (
                    <Button
                      size="xs"
                      variant={sort === "score_desc" ? "default" : "outline"}
                      className={
                        sort === "score_desc"
                          ? "bg-orange-600 text-white hover:bg-orange-700"
                          : ""
                      }
                      onClick={() =>
                        setSort((prev) =>
                          prev === "score_desc" ? "position" : "score_desc"
                        )
                      }
                    >
                      <ArrowDownWideNarrow className="size-3.5" />
                      {sort === "score_desc" ? "按异常分降序中" : "按异常分排序"}
                    </Button>
                  )}
                </div>
              )}
            </div>

            {roleTab === "target" && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  {filterButtons.map((f) => (
                    <Button
                      key={f.key}
                      size="xs"
                      variant={filter === f.key ? "default" : "outline"}
                      onClick={() => setFilter(f.key)}
                    >
                      {f.label}
                    </Button>
                  ))}
                </div>
              </div>
            )}

            {roleTab === "target" &&
              effectiveLayout === "grid" &&
              hasHeatmaps &&
              galleryView !== "original" && (
                <HeatmapLegendBar model={heatmapModel} compact />
              )}
          </div>
        </CardHeader>
        <CardContent>
          {images.length === 0 ? (
            <div className="rounded-lg border border-dashed py-12 text-center text-sm text-muted-foreground">
              当前筛选条件下没有图片
            </div>
          ) : effectiveLayout === "compare5" ? (
            <div className="grid gap-4">
              {images.map((item) => (
                <Compare5Card
                  key={`${item.id}-${job.active_annotation_id ?? 0}`}
                  jobId={job.id}
                  item={item}
                  cacheKey={job.active_annotation_id ?? item.updated_at}
                  onOpenCanvas={(it) => setSelectedImage(it)}
                  onOpenAudit={(it) => setAuditImage(it)}
                />
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
              {images.map((item) => {
                const accepted = item.boxes.filter((b) => !b.rejected)
                const rejected = item.boxes.filter((b) => b.rejected)
                const needsRev = item.boxes.filter((b) => b.review_status === "needs_review")
                const flags = item.image_flags ?? []
                const hasMask = item.boxes.some((b) => Boolean(b.mask_path))
                const itemHeatmapUrl = item.heatmap_path
                  ? prelabelArtifactUrl(job.id, "heatmaps", item.heatmap_path)
                  : null
                const pureHeatmapThumb =
                  roleTab === "target" && galleryView === "heatmap" && Boolean(itemHeatmapUrl)
                const overlayHeatmapThumb =
                  roleTab === "target" && galleryView === "overlay" && Boolean(itemHeatmapUrl)

                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelectedImage(item)}
                    className="group grid overflow-hidden rounded-lg border bg-card text-left transition hover:border-primary"
                  >
                    <div className="relative aspect-[4/3] w-full overflow-hidden bg-zinc-950">
                      <img
                        src={
                          pureHeatmapThumb && itemHeatmapUrl
                            ? itemHeatmapUrl
                            : thumbnailUrl(
                                item.dataset_id,
                                { id: item.image_id, version: "" },
                                "sm"
                              )
                        }
                        alt={item.file_name}
                        loading="lazy"
                        decoding="async"
                        className="absolute inset-0 size-full object-cover transition group-hover:scale-105"
                      />
                      {overlayHeatmapThumb && itemHeatmapUrl && (
                        <img
                          src={itemHeatmapUrl}
                          alt="异常热力图叠加"
                          className="pointer-events-none absolute inset-0 h-full w-full object-cover transition group-hover:scale-105"
                          style={{ opacity: 0.55 }}
                        />
                      )}
                      <div className="absolute top-1.5 left-1.5 flex flex-wrap gap-1">
                        {item.role !== "target" && (
                          <Badge className="bg-emerald-600 text-[10px]">
                            {item.role === "ok_reference" ? "OK 参考图" : "OK 正样本"}
                          </Badge>
                        )}
                        {isAIBucket(item.triage_bucket) && (
                          <Badge
                            variant="outline"
                            className={cn(
                              "bg-zinc-950/80 text-[10px] backdrop-blur-[1px]",
                              AI_BUCKET_META[item.triage_bucket].badge
                            )}
                          >
                            {AI_BUCKET_META[item.triage_bucket].shortLabel}
                            {typeof item.risk_score === "number" && item.risk_score > 0
                              ? ` ${formatRiskScore(item.risk_score)}`
                              : ""}
                          </Badge>
                        )}
                        {accepted.length > 0 && (
                          <Badge className="bg-primary text-[10px]">
                            {accepted.length} 框
                          </Badge>
                        )}
                        {needsRev.length > 0 && (
                          <Badge className="bg-amber-600 text-[10px] text-white">
                            待复核 {needsRev.length}
                          </Badge>
                        )}
                        {rejected.length > 0 && (
                          <Badge variant="destructive" className="text-[10px]">
                            拒 {rejected.length}
                          </Badge>
                        )}
                        {hasMask && (
                          <Badge className="bg-cyan-600 text-[10px]">Mask</Badge>
                        )}
                        {itemHeatmapUrl && item.max_score == null && (
                          <Badge className="gap-0.5 bg-orange-600 text-[10px]">
                            <Flame className="size-2.5" />
                            热图
                          </Badge>
                        )}
                      </div>
                      {flags.length > 0 && (
                        <div className="absolute right-1.5 bottom-1.5 left-1.5 flex flex-wrap gap-1">
                          {flags.map((f, fi) => (
                            <Badge
                              key={fi}
                              variant="destructive"
                              className="bg-red-600/95 px-1.5 py-0 text-[10px] text-white"
                            >
                              {f.text}
                            </Badge>
                          ))}
                        </div>
                      )}
                      {typeof item.max_score === "number" && (
                        <div className="absolute top-1.5 right-1.5">
                          <AnomalyScoreBadge
                            score={item.max_score}
                            compact
                            className="border-orange-400/60 bg-zinc-950/80 text-orange-200 backdrop-blur-[1px]"
                          />
                        </div>
                      )}
                    </div>
                    <div className="grid gap-0.5 p-2 text-xs">
                      <div className="truncate font-medium">{item.file_name}</div>
                      <div className="truncate text-[11px] text-muted-foreground">
                        {item.error
                          ? `失败：${item.error}`
                          : item.image_verdict
                            ? `整图：${item.image_verdict.is_defect ? item.image_verdict.label : "OK"}`
                            : accepted.length > 0
                              ? accepted.map((b) => b.label).join("、")
                              : item.role === "target"
                                ? itemHeatmapUrl
                                  ? "无检出框（可查看热力图）"
                                  : "无检出框"
                                : item.dataset_name || ""}
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* 单图详情检验弹窗 */}
      <Dialog
        open={selectedImage !== null}
        onOpenChange={(open) => {
          if (!open) setSelectedImage(null)
        }}
      >
        <DialogContent
          className={cn(
            "max-h-[92vh] overflow-y-auto",
            selectedHeatmapUrl && heatmapMode === "split"
              ? "sm:max-w-5xl"
              : "sm:max-w-4xl"
          )}
        >
          {selectedImage && (
            <>
              <DialogHeader>
                <DialogTitle className="flex flex-wrap items-center justify-between gap-2 text-base">
                  <div className="flex flex-wrap items-center gap-2">
                    <span>{selectedImage.file_name}</span>
                    <span className="font-mono text-xs font-normal text-muted-foreground">
                      {selectedImage.rel_path}
                    </span>
                    {!selectedHeatmapUrl && typeof selectedImage.max_score === "number" && (
                      <AnomalyScoreBadge
                        score={selectedImage.max_score}
                        model={heatmapModel}
                      />
                    )}
                  </div>
                  {((selectedImage.vlm_records && selectedImage.vlm_records.length > 0) ||
                    selectedImage.boxes.some((b) => Boolean(b.vlm))) && (
                    <Button
                      size="xs"
                      variant="secondary"
                      onClick={() => {
                        const target = selectedImage
                        setSelectedImage(null)
                        setAuditImage(target)
                      }}
                    >
                      <MessageSquareText className="size-3.5" />
                      查看逐框 VLM 审核详情 ›
                    </Button>
                  )}
                </DialogTitle>
              </DialogHeader>

              <div className="grid gap-4">
                {selectedImage.image_flags && selectedImage.image_flags.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
                    <AlertTriangle className="size-4 shrink-0 text-red-600 dark:text-red-400" />
                    <span className="font-semibold">位置/完整性红字提醒（不写入缺陷标签）：</span>
                    {selectedImage.image_flags.map((f, fi) => (
                      <Badge
                        key={fi}
                        variant="destructive"
                        className="bg-red-600 text-[11px] text-white hover:bg-red-600"
                      >
                        {f.text}
                      </Badge>
                    ))}
                  </div>
                )}

                {selectedHeatmapUrl && (
                  <HeatmapControlBar
                    mode={heatmapMode}
                    onModeChange={setHeatmapMode}
                    opacity={heatmapOpacity}
                    onOpacityChange={setHeatmapOpacity}
                    maxScore={selectedImage.max_score}
                    model={heatmapModel}
                    heatmapUrl={selectedHeatmapUrl}
                    downloadName={`${selectedImage.file_name}-heatmap.png`}
                    allowSplit
                  />
                )}

                {(usesVLM ||
                  selectedImage.boxes.some((b) => b.rejected) ||
                  selectedFirstMask) && (
                  <div className="flex flex-wrap items-center gap-4 text-xs">
                    {(usesVLM || selectedImage.boxes.some((b) => b.rejected)) && (
                      <label className="flex items-center gap-1.5">
                        <Switch
                          size="sm"
                          checked={showRejected}
                          onCheckedChange={setShowRejected}
                        />
                        显示 VLM 拒绝框
                      </label>
                    )}
                    {selectedFirstMask && (
                      <label className="flex items-center gap-1.5">
                        <Switch
                          size="sm"
                          checked={showMask}
                          onCheckedChange={setShowMask}
                        />
                        <Layers className="size-3.5 text-cyan-500" />
                        叠加像素 Mask
                      </label>
                    )}
                  </div>
                )}

                <div className="flex justify-center rounded-lg bg-zinc-950 p-2">
                  <PrelabelCanvas
                    imageUrl={fileUrl(selectedImage.dataset_id, {
                      id: selectedImage.image_id,
                      version: "",
                    })}
                    width={selectedImage.width}
                    height={selectedImage.height}
                    boxes={selectedImage.boxes}
                    showRejected={showRejected}
                    heatmapUrl={selectedHeatmapUrl}
                    heatmapMode={selectedHeatmapUrl ? heatmapMode : "original"}
                    heatmapOpacity={heatmapOpacity}
                    maxScore={selectedImage.max_score}
                    heatmapModel={heatmapModel}
                    showHeatmapLegend={Boolean(selectedHeatmapUrl)}
                    maskOverlayUrl={
                      selectedFirstMask
                        ? prelabelArtifactUrl(job.id, "masks", selectedFirstMask)
                        : null
                    }
                    showMaskOverlay={showMask}
                  />
                </div>

                {selectedImage.image_verdict && (
                  <div className="rounded-lg border bg-muted/20 p-3 text-xs">
                    <div className="flex items-center gap-2 font-medium">
                      <Badge
                        variant={selectedImage.image_verdict.is_defect ? "destructive" : "default"}
                      >
                        VLM 整图判定：
                        {selectedImage.image_verdict.is_defect
                          ? `NG · ${selectedImage.image_verdict.label}`
                          : "OK 正常"}
                      </Badge>
                      <span className="text-muted-foreground">
                        置信度 {(selectedImage.image_verdict.confidence * 100).toFixed(0)}% ·
                        一致性 {(selectedImage.image_verdict.consistency * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="mt-1 text-muted-foreground">
                      依据：{selectedImage.image_verdict.reason}
                    </p>
                  </div>
                )}

                {selectedImage.boxes.length > 0 && (
                  <div className="grid gap-2 text-xs">
                    <div className="font-medium">
                      目标框明细与 AI 审核依据（{selectedImage.boxes.length}）
                    </div>
                    {selectedImage.boxes.map((b, idx) => (
                      <div
                        key={idx}
                        className={`grid gap-1 rounded-md border p-2.5 ${
                          b.review_status === "vlm_conflict" ||
                          b.review_status === "needs_review"
                            ? "border-amber-500/40 bg-amber-500/5"
                            : b.rejected
                              ? "border-destructive/30 bg-destructive/5"
                              : "bg-card"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge
                              variant={b.rejected ? "destructive" : "default"}
                              className={
                                b.review_status === "vlm_conflict" ||
                                b.review_status === "needs_review"
                                  ? "bg-amber-600 text-white hover:bg-amber-600"
                                  : ""
                              }
                            >
                              {b.review_status === "vlm_conflict"
                                ? `VLM 存疑，已保留原框 · ${b.label}`
                                : b.review_status === "needs_review"
                                  ? `待人工复核 · ${b.label}`
                                  : b.rejected
                                    ? "VLM 拒绝"
                                    : b.label}
                            </Badge>
                            <span className="font-mono text-[11px] text-muted-foreground">
                              [{Math.round(b.x1)}, {Math.round(b.y1)}, {Math.round(b.x2)}, {Math.round(b.y2)}]
                            </span>
                            <span className="text-muted-foreground">
                              置信度 {(b.score * 100).toFixed(1)}%
                            </span>
                            {b.source_model && (
                              <Badge variant="outline" className="text-[10px]">
                                来源：{b.source_model}
                              </Badge>
                            )}
                            {b.mask_area ? (
                              <Badge variant="secondary" className="text-[10px]">
                                Mask {Math.round(b.mask_area)} px²
                              </Badge>
                            ) : null}
                            {b.heat_stats && (
                              <Badge variant="outline" className="text-[10px] tabular-nums">
                                热值 mean {b.heat_stats.mean.toFixed(2)} / max{" "}
                                {b.heat_stats.max.toFixed(2)}
                              </Badge>
                            )}
                          </div>
                        </div>
                        {b.vlm && (
                          <div className="text-[11px] text-muted-foreground">
                            <strong>VLM 判定依据：</strong>
                            {b.vlm.reason}
                            {b.vlm.type_raw ? `（原始描述：${b.vlm.type_raw}）` : ""}
                            {b.vlm.severity ? ` · 严重度 ${b.vlm.severity}` : ""}
                            {b.vlm.votes
                              ? ` · ${b.vlm.votes} 票一致性 ${(b.vlm.consistency * 100).toFixed(0)}%`
                              : ""}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>

      {/* 逐框 VLM 审核详情弹窗 */}
      <VLMAuditDialog
        jobId={job.id}
        image={auditImage}
        open={auditImage !== null}
        onOpenChange={(open) => {
          if (!open) setAuditImage(null)
        }}
      />

      {/* 阶段重算：调阈值/后处理重算弹窗 */}
      <RecomputeBoxesDialog
        job={job}
        open={recomputeOpen}
        onOpenChange={setRecomputeOpen}
        onSuccess={refresh}
      />

      {/* 阶段重算：VLM 独立审核打标签弹窗 */}
      <VLMRelabelDialog
        job={job}
        annotations={annotations}
        vlmPresets={vlmPresets}
        projectClasses={projectClasses}
        open={relabelOpen}
        onOpenChange={setRelabelOpen}
        onSuccess={refresh}
      />

      {/* 同步当前版本至审图任务弹窗 */}
      <SyncReviewDialog
        job={job}
        activeAnnotation={activeAnnotation}
        open={syncReviewOpen}
        onOpenChange={setSyncReviewOpen}
        onSynced={(reviewId) => {
          refresh()
          navigate(`/datasets/reviews/${reviewId}/workspace`)
        }}
      />
    </div>
  )
}
