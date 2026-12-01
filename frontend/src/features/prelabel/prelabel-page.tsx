import { useState } from "react"
import { Link, useSearchParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock,
  Cpu,
  ExternalLink,
  Flame,
  HardDrive,
  Play,
  Plus,
  Radio,
  RotateCcw,
  ScanEye,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  XCircle,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  cancelPrelabelJob,
  deletePrelabelJob,
  MODEL_LABELS,
  prelabelJobsQuery,
  prelabelKeys,
  prelabelModelsQuery,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  prelabelVLMPresetsQuery,
  retryPrelabelJob,
  type PrelabelJob,
  type PrelabelJobStatus,
  type PrelabelModelKey,
} from "@/features/prelabel/api"
import { ModelsAndWeightsTab } from "@/features/prelabel/components/models-and-weights-tab"
import { PlaygroundTab } from "@/features/prelabel/components/playground-tab"
import { ServicesTab } from "@/features/prelabel/components/services-tab"
import { VLMPresetsTab } from "@/features/prelabel/components/vlm-presets-tab"
import { formatDateTime, formatNumber } from "@/lib/format"

const STATUS_META: Record<
  PrelabelJobStatus,
  { label: string; className: string }
> = {
  queued: {
    label: "排队中",
    className: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  },
  running: {
    label: "运行中",
    className: "border-blue-500/40 bg-blue-500/10 text-blue-700 dark:text-blue-300",
  },
  succeeded: {
    label: "已完成",
    className: "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  failed: {
    label: "失败",
    className: "border-destructive/40 bg-destructive/10 text-destructive",
  },
  canceled: {
    label: "已取消",
    className: "border-muted-foreground/30 bg-muted text-muted-foreground",
  },
}

export function PrelabelHubPage() {
  const qc = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()
  const activeTab = searchParams.get("tab") || "jobs"

  const [search, setSearch] = useState("")
  const [statusFilter, setStatusFilter] = useState("all")
  const [playgroundModel, setPlaygroundModel] = useState<PrelabelModelKey>("groundingdino")
  const [deployModelRequest, setDeployModelRequest] = useState<PrelabelModelKey | null>(null)

  const modelsQ = useQuery(prelabelModelsQuery())
  const vlmQ = useQuery(prelabelVLMPresetsQuery())
  const jobsQ = useQuery(prelabelJobsQuery({ q: search.trim() || undefined, status: statusFilter }))
  const servicesQ = useQuery(prelabelServicesQuery())
  const serveNodesQ = useQuery(prelabelServeNodesQuery())

  const models = modelsQ.data?.items ?? []
  const vlmPresets = vlmQ.data?.items ?? []
  const jobs = jobsQ.data?.items ?? []
  const services = servicesQ.data?.items ?? []
  const serveNodes = serveNodesQ.data?.items ?? []

  const setTab = (tab: string) => {
    const next = new URLSearchParams(searchParams)
    next.set("tab", tab)
    setSearchParams(next, { replace: true })
  }

  const refreshJobs = () => {
    void qc.invalidateQueries({ queryKey: prelabelKeys.all })
  }

  const handleCancel = async (job: PrelabelJob) => {
    try {
      await cancelPrelabelJob(job.id)
      toast.success("已取消预标注任务")
      refreshJobs()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "取消失败")
    }
  }

  const handleRetry = async (job: PrelabelJob) => {
    try {
      await retryPrelabelJob(job.id)
      toast.success("已从断点重新排队执行")
      refreshJobs()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "重试失败")
    }
  }

  const handleDelete = async (job: PrelabelJob) => {
    try {
      await deletePrelabelJob(job.id)
      toast.success("已删除预标注任务（已生成的审图任务保持独立保留）")
      refreshJobs()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "删除失败")
    }
  }

  const readyModelsCount = models.filter((m) => m.weights_ready).length
  const runningCount = jobs.filter((j) => j.status === "queued" || j.status === "running").length
  const generatedReviewsCount = jobs.filter((j) => j.generated_review !== null).length
  const workersOnline = Math.max(
    models.find((m) => m.execution === "trainer")?.workers_online ?? 0,
    serveNodes.filter((n) => n.online).length
  )
  const runningServicesCount = services.filter((s) => s.status === "running").length

  return (
    <div className="mx-auto grid w-full max-w-7xl gap-6">
      {/* 顶部标题区 */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="grid min-w-0 max-w-3xl flex-1 gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <Sparkles className="size-5 text-primary" />
            <h1 className="text-2xl font-semibold tracking-tight">智能预标注</h1>
            <Badge variant="secondary" className="text-xs">
              6 模型协同 · 常驻 API 服务 · 复用训练节点 Docker
            </Badge>
          </div>
          <p className="text-sm text-muted-foreground">
            支持 DINOv2、GroundingDINO、SAM 3、VLM 审核、LocateAnything-3B 与 Anomalib
            指定节点与显卡常驻部署开放 HTTP API，或自由编排推荐流程自动生成「模型审图」任务。
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setTab("services")}>
            <Radio className="size-4" />
            在线模型服务
          </Button>
          <Button variant="outline" size="sm" onClick={() => setTab("playground")}>
            <Play className="size-4" />
            单图试跑
          </Button>
          <Button size="sm" asChild>
            <Link to="/annotation/prelabel/new">
              <Plus className="size-4" />
              新建预标注任务
            </Link>
          </Button>
        </div>
      </div>

      {/* KPI 概览条 */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">预标注任务</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {formatNumber(jobs.length)}
              </div>
            </div>
            <div className="text-right text-xs text-muted-foreground">
              {runningCount > 0 ? (
                <Badge variant="outline" className={STATUS_META.running.className}>
                  {runningCount} 进行中
                </Badge>
              ) : (
                "全部空闲"
              )}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">已自动生成审图任务</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {formatNumber(generatedReviewsCount)}
              </div>
            </div>
            <ScanEye className="size-5 text-emerald-500/80" />
          </CardContent>
        </Card>

        <Card
          className="cursor-pointer transition hover:border-primary/40"
          onClick={() => setTab("services")}
        >
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">在线模型服务</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {runningServicesCount} / {services.length}
                <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                  运行中
                </span>
              </div>
            </div>
            <Radio className="size-5 text-emerald-500/80" />
          </CardContent>
        </Card>

        <Card
          className="cursor-pointer transition hover:border-primary/40"
          onClick={() => setTab("models")}
        >
          <CardContent className="flex items-center justify-between py-3.5">
            <div>
              <div className="text-xs text-muted-foreground">已就绪模型 · 在线节点</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {readyModelsCount}/{models.length || 6} · {workersOnline} 节点
              </div>
            </div>
            <Cpu className="size-5 text-violet-500/80" />
          </CardContent>
        </Card>
      </div>

      {/* 主标签页 */}
      <Tabs value={activeTab} onValueChange={setTab} className="grid gap-4">
        <TabsList className="w-fit flex-wrap">
          <TabsTrigger value="jobs" className="gap-1.5">
            <Sparkles className="size-3.5" />
            预标注任务
          </TabsTrigger>
          <TabsTrigger value="services" className="gap-1.5">
            <Radio className="size-3.5" />
            在线模型服务 ({runningServicesCount}/{services.length})
          </TabsTrigger>
          <TabsTrigger value="playground" className="gap-1.5">
            <Play className="size-3.5" />
            单图试跑与调参
          </TabsTrigger>
          <TabsTrigger value="models" className="gap-1.5">
            <HardDrive className="size-3.5" />
            模型与权重 ({readyModelsCount}/{models.length || 6})
          </TabsTrigger>
          <TabsTrigger value="vlm" className="gap-1.5">
            <Bot className="size-3.5" />
            VLM 预设 ({vlmPresets.length})
          </TabsTrigger>
        </TabsList>

        {/* Tab 1: 批量任务列表 */}
        <TabsContent value="jobs" className="grid gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[220px] flex-1 max-w-sm">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索任务名称或说明…"
                className="pl-8"
              />
            </div>
            <Select value={statusFilter} onValueChange={setStatusFilter}>
              <SelectTrigger className="w-36">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部状态</SelectItem>
                <SelectItem value="running">运行中</SelectItem>
                <SelectItem value="queued">排队中</SelectItem>
                <SelectItem value="succeeded">已完成</SelectItem>
                <SelectItem value="failed">失败</SelectItem>
                <SelectItem value="canceled">已取消</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {jobs.length === 0 ? (
            <Card className="border-dashed">
              <CardContent className="flex flex-col items-center justify-center gap-3 py-14 text-center">
                <Sparkles className="size-9 text-muted-foreground/50" />
                <div>
                  <div className="text-base font-medium">还没有预标注任务</div>
                  <p className="mt-1 max-w-md text-xs text-muted-foreground">
                    选择一个或多个数据集，勾选 OK 正样本（或直接使用 GroundingDINO / LocateAnything
                    开放词表定位），运行后自动生成待复核的「模型审图」任务。
                  </p>
                </div>
                <div className="flex gap-2">
                  <Button asChild size="sm">
                    <Link to="/annotation/prelabel/new">
                      <Plus className="size-4" />
                      新建预标注任务
                    </Link>
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => setTab("playground")}>
                    先单图试跑调参
                  </Button>
                </div>
              </CardContent>
            </Card>
          ) : (
            <div className="grid gap-3">
              {jobs.map((job) => {
                const st = STATUS_META[job.status]
                const pct =
                  job.progress_total > 0
                    ? Math.min(100, Math.round((job.progress_done / job.progress_total) * 100))
                    : 0
                const curStep = job.pipeline[job.current_step_index]

                return (
                  <Card key={job.id} className="transition hover:border-primary/40">
                    <CardContent className="grid gap-3 py-4">
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="min-w-0 grid gap-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <Link
                              to={`/annotation/prelabel/${job.id}`}
                              className="text-base font-semibold hover:text-primary hover:underline"
                            >
                              {job.name}
                            </Link>
                            <Badge variant="outline" className={st.className}>
                              {job.status === "succeeded" && <CheckCircle2 className="mr-1 size-3" />}
                              {job.status === "failed" && <XCircle className="mr-1 size-3" />}
                              {(job.status === "queued" || job.status === "running") && (
                                <Clock className="mr-1 size-3" />
                              )}
                              {st.label}
                            </Badge>
                            {!job.pipeline.some((step) => step.model === "vlm") && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                              >
                                <ShieldCheck className="size-3" />
                                纯本地
                              </Badge>
                            )}
                            {(job.counts.heatmap_count ?? 0) > 0 && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-orange-500/40 bg-orange-500/10 text-[11px] text-orange-700 dark:text-orange-300"
                              >
                                <Flame className="size-3" />
                                热力图 {formatNumber(job.counts.heatmap_count ?? 0)}
                              </Badge>
                            )}
                            {job.project && (
                              <Badge variant="secondary" className="text-[11px]">
                                项目：{job.project.name}
                              </Badge>
                            )}
                          </div>

                          {/* 流程步骤链徽标 */}
                          <div className="flex flex-wrap items-center gap-1 text-xs">
                            {job.pipeline.map((step, i) => {
                              const active =
                                (job.status === "running" || job.status === "queued") &&
                                i === job.current_step_index
                              const done =
                                job.status === "succeeded" || i < job.current_step_index
                              return (
                                <span key={i} className="inline-flex items-center gap-1">
                                  {i > 0 && (
                                    <ArrowRight className="size-3 text-muted-foreground/70" />
                                  )}
                                  <Badge
                                    variant={active ? "default" : done ? "secondary" : "outline"}
                                    className="text-[11px]"
                                  >
                                    {i + 1}. {MODEL_LABELS[step.model]}
                                  </Badge>
                                </span>
                              )
                            })}
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5">
                          {job.generated_review && (
                            <Button size="xs" asChild className="bg-emerald-600 hover:bg-emerald-700">
                              <Link to={`/datasets/reviews/${job.generated_review.id}/workspace`}>
                                <ScanEye className="size-3.5" />
                                进入人工审图
                              </Link>
                            </Button>
                          )}
                          <Button size="xs" variant="outline" asChild>
                            <Link to={`/annotation/prelabel/${job.id}`}>
                              查看详情
                              <ExternalLink className="size-3" />
                            </Link>
                          </Button>
                          {(job.status === "queued" || job.status === "running") && (
                            <Button
                              size="xs"
                              variant="ghost"
                              onClick={() => void handleCancel(job)}
                            >
                              <Square className="size-3" />
                              取消
                            </Button>
                          )}
                          {(job.status === "failed" || job.status === "canceled") && (
                            <Button
                              size="xs"
                              variant="ghost"
                              onClick={() => void handleRetry(job)}
                            >
                              <RotateCcw className="size-3.5" />
                              断点重试
                            </Button>
                          )}
                          <Button
                            size="xs"
                            variant="ghost"
                            className="text-destructive hover:text-destructive"
                            onClick={() => void handleDelete(job)}
                          >
                            <Trash2 className="size-3.5" />
                          </Button>
                        </div>
                      </div>

                      {(job.status === "running" || job.status === "queued") && (
                        <div className="grid gap-1">
                          <div className="flex items-center justify-between text-xs text-muted-foreground">
                            <span>
                              当前步骤 {job.current_step_index + 1}/{job.pipeline.length}：
                              {curStep ? MODEL_LABELS[curStep.model] : "准备中"}
                              {job.stage ? `（${job.stage}）` : ""}
                            </span>
                            <span className="tabular-nums">
                              {job.progress_done} / {job.progress_total} ({pct}%)
                            </span>
                          </div>
                          <Progress value={pct} className="h-1.5" />
                        </div>
                      )}

                      {job.error && (
                        <p className="rounded bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
                          {job.error}
                        </p>
                      )}

                      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted-foreground">
                        <span>
                          数据集：{job.datasets.map((d) => d.name).join("、") || "—"}
                        </span>
                        <span>
                          OK 正样本：<strong>{formatNumber(job.counts.ok_samples)}</strong> 张
                        </span>
                        <span>
                          待预标注：<strong>{formatNumber(job.counts.target_total)}</strong> 张
                        </span>
                        <span>
                          有效框：<strong>{formatNumber(job.counts.accepted_boxes)}</strong> 个
                          {job.counts.rejected_boxes > 0
                            ? `（VLM 拒绝 ${formatNumber(job.counts.rejected_boxes)}）`
                            : ""}
                        </span>
                        {job.counts.mask_count > 0 && (
                          <span>
                            SAM 3 Mask：<strong>{formatNumber(job.counts.mask_count)}</strong> 个
                          </span>
                        )}
                        <span className="ml-auto">创建于 {formatDateTime(job.created_at)}</span>
                      </div>
                    </CardContent>
                  </Card>
                )
              })}
            </div>
          )}
        </TabsContent>

        {/* Tab 2: 在线模型服务 */}
        <TabsContent value="services">
          <ServicesTab
            models={models}
            deployModelRequest={deployModelRequest}
            onClearDeployModelRequest={() => setDeployModelRequest(null)}
          />
        </TabsContent>

        {/* Tab 3: 单图试跑与调参 */}
        <TabsContent value="playground">
          <PlaygroundTab
            models={models}
            vlmPresets={vlmPresets}
            initialModel={playgroundModel}
          />
        </TabsContent>

        {/* Tab 4: 模型与权重 */}
        <TabsContent value="models">
          <ModelsAndWeightsTab
            models={models}
            onGoVLMTab={() => setTab("vlm")}
            onGoServicesTab={() => setTab("services")}
            onDeployModel={(m) => {
              setDeployModelRequest(m.key)
              setTab("services")
            }}
            onTryModel={(m) => {
              setPlaygroundModel(m.key)
              setTab("playground")
            }}
          />
        </TabsContent>

        {/* Tab 5: VLM 预设 */}
        <TabsContent value="vlm">
          <VLMPresetsTab presets={vlmPresets} />
        </TabsContent>
      </Tabs>
    </div>
  )
}
