import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Link, useNavigate } from "react-router"
import {
  ArrowRight,
  GitBranch,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Trash2,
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
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { projectsQuery } from "@/features/projects/api"
import { formatDateTime } from "@/lib/format"

import {
  cicdKeys,
  cicdPipelinesQuery,
  deleteCICDPipeline,
  pauseCICDPipeline,
  resumeCICDPipeline,
  startCICDPipeline,
  stopCICDPipeline,
} from "./api"
import { CICDStatusBadge, STAGE_LABELS } from "./components/status-badge"
import { CICD_NEW_PATH, cicdDetailPath } from "./paths"
import type { CICDPipeline } from "./types"

export function CICDPage() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [projectFilter, setProjectFilter] = useState<string>("all")
  const [statusFilter, setStatusFilter] = useState<string>("all")
  const [search, setSearch] = useState("")
  const [deleteTarget, setDeleteTarget] = useState<CICDPipeline | null>(null)

  const projects = useQuery(projectsQuery())
  const pipelines = useQuery(
    cicdPipelinesQuery({
      projectId: projectFilter === "all" ? null : Number(projectFilter),
      status: statusFilter === "all" ? "" : statusFilter,
      search,
    })
  )

  const refresh = () => {
    void qc.invalidateQueries({ queryKey: cicdKeys.all })
  }

  const startMut = useMutation({
    mutationFn: (id: number) => startCICDPipeline(id),
    onSuccess: () => {
      refresh()
      toast.success("已启动模型 CI/CD 自动迭代")
    },
    onError: (err) =>
      toast.error("启动失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const pauseMut = useMutation({
    mutationFn: (id: number) => pauseCICDPipeline(id),
    onSuccess: () => {
      refresh()
      toast.success("已暂停迭代调度")
    },
    onError: (err) =>
      toast.error("暂停失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const resumeMut = useMutation({
    mutationFn: (id: number) => resumeCICDPipeline(id),
    onSuccess: () => {
      refresh()
      toast.success("已恢复迭代调度")
    },
    onError: (err) =>
      toast.error("恢复失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const stopMut = useMutation({
    mutationFn: (id: number) => stopCICDPipeline(id),
    onSuccess: () => {
      refresh()
      toast.success("已停止 CI/CD 任务")
    },
    onError: (err) =>
      toast.error("停止失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const deleteMut = useMutation({
    mutationFn: (id: number) => deleteCICDPipeline(id),
    onSuccess: () => {
      refresh()
      setDeleteTarget(null)
      toast.success("已删除 CI/CD 任务记录")
    },
    onError: (err) =>
      toast.error("删除失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const items = pipelines.data?.items ?? []
  const runningCount = items.filter((p) => p.status === "running").length
  const waitingCount = items.filter((p) => p.status === "waiting_review").length
  const completedCount = items.filter((p) => p.status === "completed").length
  const totalRounds = items.reduce((s, p) => s + p.completed_rounds, 0)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <RefreshCw className="size-6 text-primary" />
            模型 CI/CD
          </h1>
          <p className="text-sm text-muted-foreground">
            基于现有 AI 流水线（如 YOLO 通用漏检挖掘）构建自动化闭环：跑流水线 →
            VLM 复识 P0 真实标签 → 累积沉淀数据版本 → YOLO 自动训练 → 可选评估门控 →
            替换模型反复迭代。
          </p>
        </div>
        <Button asChild>
          <Link to={CICD_NEW_PATH}>
            <Plus className="size-4" />
            新建模型 CI/CD
          </Link>
        </Button>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>运行中任务</CardDescription>
            <CardTitle className="text-2xl text-sky-600 dark:text-sky-400">
              {runningCount}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>等待人工门禁审核</CardDescription>
            <CardTitle className="text-2xl text-amber-600 dark:text-amber-400">
              {waitingCount}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>已收敛 / 完成</CardDescription>
            <CardTitle className="text-2xl text-emerald-600 dark:text-emerald-400">
              {completedCount}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>累计完成迭代轮次</CardDescription>
            <CardTitle className="text-2xl">{totalRounds}</CardTitle>
          </CardHeader>
        </Card>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-56 max-w-sm">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-muted-foreground" />
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="搜索 CI/CD 任务名或项目…"
            className="pl-8"
          />
        </div>
        <Select value={projectFilter} onValueChange={setProjectFilter}>
          <SelectTrigger className="w-48">
            <SelectValue placeholder="全部项目" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">全部项目</SelectItem>
            {(projects.data?.items ?? []).map((p) => (
              <SelectItem key={p.id} value={String(p.id)}>
                {p.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select value={statusFilter} onValueChange={setStatusFilter}>
          <SelectTrigger className="w-40">
            <SelectValue placeholder="全部状态" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">全部状态</SelectItem>
            <SelectItem value="running">自动迭代中</SelectItem>
            <SelectItem value="waiting_review">等待人工审核</SelectItem>
            <SelectItem value="paused">已暂停</SelectItem>
            <SelectItem value="completed">已完成</SelectItem>
            <SelectItem value="stopped">已停止</SelectItem>
            <SelectItem value="failed">执行失败</SelectItem>
            <SelectItem value="draft">草稿</SelectItem>
          </SelectContent>
        </Select>
      </div>

      {pipelines.isPending ? (
        <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted-foreground">
          <Spinner />
          加载模型 CI/CD 列表…
        </div>
      ) : pipelines.isError && !pipelines.data ? (
        <div className="rounded-lg border border-rose-200 bg-rose-500/5 py-12 text-center space-y-3">
          <p className="text-sm text-rose-600">
            加载模型 CI/CD 列表失败：
            {pipelines.error instanceof Error
              ? pipelines.error.message
              : String(pipelines.error)}
          </p>
          <Button variant="outline" size="sm" onClick={() => void pipelines.refetch()}>
            重新加载
          </Button>
        </div>
      ) : items.length === 0 ? (
        <Empty className="border py-14">
          <EmptyHeader className="max-w-lg">
            <EmptyMedia variant="icon">
              <Sparkles />
            </EmptyMedia>
            <EmptyTitle>还没有模型 CI/CD 自动迭代任务</EmptyTitle>
            <EmptyDescription>
              选择已有的 YOLO 漏检挖掘等 AI 流水线模板，配置 VLM
              自动总结的类别视觉特征与基线训练池，即可开启无人值守的多轮模型自举迭代。
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <Button asChild>
              <Link to={CICD_NEW_PATH}>
                <Plus className="size-4" />
                新建第一个模型 CI/CD
              </Link>
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <div className="grid grid-cols-1 gap-4">
          {items.map((item) => {
            const lr = item.latest_round
            const bestMap = lr?.eval_summary?.has_data
              ? lr.eval_summary.map50
              : lr?.training_summary?.map50
            return (
              <Card
                key={item.id}
                className="transition-colors hover:border-primary/40"
              >
                <CardContent className="p-5">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="space-y-1.5 min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <Link
                          to={cicdDetailPath(item.id)}
                          className="text-base font-semibold hover:underline truncate"
                        >
                          {item.name}
                        </Link>
                        <CICDStatusBadge status={item.status} />
                        <Badge variant="outline" className="text-xs">
                          {item.project_name}
                        </Badge>
                        <Badge variant="secondary" className="text-xs">
                          {item.loop_config.automation_mode === "human_gate"
                            ? "人工审核门禁"
                            : "全自动模式"}
                        </Badge>
                      </div>
                      <p className="text-xs text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1">
                        <span className="inline-flex items-center gap-1">
                          <GitBranch className="size-3.5" />
                          流水线：{item.pipeline_template_name || "自定义模板"}
                        </span>
                        <span>
                          挖掘数据集：{item.mining_datasets.length} 个（
                          {item.mining_datasets
                            .reduce((s, d) => s + d.image_count, 0)
                            .toLocaleString()}{" "}
                          图）
                        </span>
                        <span>更新于 {formatDateTime(item.updated_at)}</span>
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {(item.status === "draft" ||
                        item.status === "completed" ||
                        item.status === "stopped") && (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={startMut.isPending}
                          onClick={() => startMut.mutate(item.id)}
                        >
                          <Play className="size-3.5" />
                          {item.current_round > 0 ? "继续迭代" : "启动"}
                        </Button>
                      )}
                      {item.status === "running" && (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={pauseMut.isPending}
                          onClick={() => pauseMut.mutate(item.id)}
                        >
                          <Pause className="size-3.5" />
                          暂停
                        </Button>
                      )}
                      {item.status === "paused" && (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={resumeMut.isPending}
                          onClick={() => resumeMut.mutate(item.id)}
                        >
                          <Play className="size-3.5" />
                          恢复
                        </Button>
                      )}
                      {(item.status === "running" ||
                        item.status === "waiting_review" ||
                        item.status === "paused") && (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={stopMut.isPending}
                          onClick={() => stopMut.mutate(item.id)}
                        >
                          <Square className="size-3.5" />
                          停止
                        </Button>
                      )}
                      {item.status !== "running" && (
                        <Button
                          size="icon-sm"
                          variant="ghost"
                          onClick={() => setDeleteTarget(item)}
                          title="删除记录"
                        >
                          <Trash2 className="size-4 text-muted-foreground" />
                        </Button>
                      )}
                      <Button
                        size="sm"
                        onClick={() => navigate(cicdDetailPath(item.id))}
                      >
                        进入看板
                        <ArrowRight className="size-3.5" />
                      </Button>
                    </div>
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3 rounded-lg bg-muted/30 p-3 text-xs sm:grid-cols-5">
                    <div>
                      <div className="text-muted-foreground">迭代进度</div>
                      <div className="mt-0.5 font-semibold">
                        第 {item.current_round} / {item.target_max_rounds} 轮
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">当前阶段</div>
                      <div className="mt-0.5 font-medium truncate">
                        {lr ? STAGE_LABELS[lr.stage] : "尚未启动"}
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">模型演进</div>
                      <div className="mt-0.5 font-mono font-medium">
                        {item.initial_model
                          ? `v${item.initial_model.version}`
                          : "—"}
                        {" → "}
                        {item.best_model
                          ? `v${item.best_model.version}`
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">最新 P0 漏检</div>
                      <div className="mt-0.5 font-semibold">
                        {lr && lr.triage_summary.total_images > 0
                          ? `${lr.triage_summary.p0_leak} 图 / 入训 ${lr.vlm_label_summary.accepted_boxes} 框`
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">最新 mAP50</div>
                      <div className="mt-0.5 font-semibold text-emerald-700 dark:text-emerald-400">
                        {typeof bestMap === "number"
                          ? `${(bestMap * 100).toFixed(2)}%`
                          : "—"}
                      </div>
                    </div>
                  </div>

                  {(item.stop_reason || item.error) && (
                    <div
                      className={`mt-2.5 text-xs ${
                        item.error ? "text-rose-600" : "text-muted-foreground"
                      }`}
                    >
                      {item.error || item.stop_reason}
                    </div>
                  )}
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(o) => !o && setDeleteTarget(null)}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除模型 CI/CD 记录？</AlertDialogTitle>
            <AlertDialogDescription>
              将删除「{deleteTarget?.name}」的编排记录与轮次历史。已产出的项目模型、数据版本与审图版本均会完整保留，不受影响。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>取消</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => deleteTarget && deleteMut.mutate(deleteTarget.id)}
              disabled={deleteMut.isPending}
            >
              确认删除
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
