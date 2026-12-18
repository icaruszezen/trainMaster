import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Link, useParams } from "react-router"
import {
  ArrowLeft,
  CheckCircle2,
  Database,
  ExternalLink,
  Eye,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trophy,
} from "lucide-react"
import { toast } from "sonner"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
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
import { Spinner } from "@/components/ui/spinner"
import { datasetsQuery } from "@/features/datasets/api"
import { formatDateTime } from "@/lib/format"

import {
  approveCICDRound,
  cicdKeys,
  cicdPipelineQuery,
  pauseCICDPipeline,
  promoteCICDRound,
  resumeCICDPipeline,
  retryCICDRound,
  startCICDPipeline,
  stopCICDPipeline,
} from "./api"
import { RoundVLMItemsDialog } from "./components/round-vlm-drawer"
import {
  CICDStatusBadge,
  PromotionBadge,
  RoundStageStepper,
  RoundStatusBadge,
  STAGE_LABELS,
} from "./components/status-badge"
import { CICDTrendCharts } from "./components/trend-charts"
import { CICD_LIST_PATH } from "./paths"
import type { CICDRound } from "./types"

function fmtPct(v?: number | null) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—"
  return `${(v * 100).toFixed(2)}%`
}

export function CICDDetailPage() {
  const { cicdId } = useParams()
  const id = Number(cicdId)
  const qc = useQueryClient()

  const detailQ = useQuery({
    ...cicdPipelineQuery(id),
    enabled: Number.isFinite(id) && id > 0,
  })
  const datasetsQ = useQuery(datasetsQuery())

  const [vlmInspectRound, setVlmInspectRound] = useState<number | null>(null)
  const [extendOpen, setExtendOpen] = useState(false)
  const [extraRounds, setExtraRounds] = useState("3")
  const [appendDatasetIds, setAppendDatasetIds] = useState<number[]>([])

  const invalidate = () => {
    void qc.invalidateQueries({ queryKey: cicdKeys.detail(id) })
    void qc.invalidateQueries({ queryKey: cicdKeys.lists() })
  }

  const startMut = useMutation({
    mutationFn: (payload?: { additional_rounds?: number; append_dataset_ids?: number[] }) =>
      startCICDPipeline(id, payload),
    onSuccess: () => {
      invalidate()
      setExtendOpen(false)
      setAppendDatasetIds([])
      toast.success("已启动新一轮模型 CI/CD 自动迭代")
    },
    onError: (err) =>
      toast.error("启动失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const pauseMut = useMutation({
    mutationFn: () => pauseCICDPipeline(id),
    onSuccess: () => {
      invalidate()
      toast.success("已暂停迭代调度")
    },
    onError: (err) =>
      toast.error("暂停失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const resumeMut = useMutation({
    mutationFn: () => resumeCICDPipeline(id),
    onSuccess: () => {
      invalidate()
      toast.success("已恢复迭代调度")
    },
    onError: (err) =>
      toast.error("恢复失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const stopMut = useMutation({
    mutationFn: () => stopCICDPipeline(id),
    onSuccess: () => {
      invalidate()
      toast.success("已停止 CI/CD 任务")
    },
    onError: (err) =>
      toast.error("停止失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const approveMut = useMutation({
    mutationFn: (roundNo: number) => approveCICDRound(id, roundNo),
    onSuccess: () => {
      invalidate()
      toast.success("人工门禁已确认，继续自动沉淀数据并训练下一轮模型")
    },
    onError: (err) =>
      toast.error("确认继续失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const retryMut = useMutation({
    mutationFn: (roundNo: number) => retryCICDRound(id, roundNo),
    onSuccess: () => {
      invalidate()
      toast.success("已从失败步骤断点重试")
    },
    onError: (err) =>
      toast.error("重试失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  const promoteMut = useMutation({
    mutationFn: (roundNo: number) => promoteCICDRound(id, roundNo),
    onSuccess: () => {
      invalidate()
      toast.success("已更新当前活跃模型，后续轮次将基于该模型继续复跑")
    },
    onError: (err) =>
      toast.error("设置活跃模型失败", {
        description: err instanceof Error ? err.message : String(err),
      }),
  })

  if (detailQ.isPending) {
    return (
      <div className="flex items-center justify-center gap-2 py-20 text-sm text-muted-foreground">
        <Spinner />
        正在加载模型 CI/CD 看板…
      </div>
    )
  }

  if (detailQ.isError && !detailQ.data) {
    return (
      <div className="py-16 text-center space-y-3">
        <p className="text-sm text-rose-600">
          加载模型 CI/CD 看板失败：
          {detailQ.error instanceof Error
            ? detailQ.error.message
            : String(detailQ.error)}
        </p>
        <div className="flex items-center justify-center gap-2">
          <Button variant="outline" onClick={() => void detailQ.refetch()}>
            重试
          </Button>
          <Button variant="ghost" asChild>
            <Link to={CICD_LIST_PATH}>返回列表</Link>
          </Button>
        </div>
      </div>
    )
  }

  const data = detailQ.data
  if (!data) {
    return (
      <div className="py-16 text-center space-y-3">
        <p className="text-sm text-muted-foreground">
          未找到该模型 CI/CD 任务，或已被删除。
        </p>
        <Button variant="outline" asChild>
          <Link to={CICD_LIST_PATH}>返回列表</Link>
        </Button>
      </div>
    )
  }

  const rounds = data.rounds ?? []
  const latestRound = rounds[rounds.length - 1]
  const waitingRound = rounds.find((r) => r.status === "waiting_review")
  const retryableRound =
    latestRound &&
    (latestRound.status === "failed" || latestRound.status === "canceled")
      ? latestRound
      : undefined
  const latestReachedStage = latestRound
    ? latestRound.status === "skipped_converged"
      ? latestRound.vlm_label_summary.target_images > 0
        ? ("vlm_labeling" as const)
        : ("prelabeling" as const)
      : latestRound.stage
    : undefined

  const firstP0 = rounds.find((r) => r.triage_summary.total_images > 0)
    ?.triage_summary.p0_leak
  const lastP0 = [...rounds]
    .reverse()
    .find((r) => r.triage_summary.total_images > 0)?.triage_summary.p0_leak

  const existingSet = new Set(data.mining_dataset_ids)
  const availableToAppend = (datasetsQ.data?.items ?? []).filter(
    (d) => !existingSet.has(d.id)
  )

  return (
    <div className="space-y-6 pb-10">
      {/* Header & Lifecycle Actions */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1.5">
          <Button variant="ghost" size="sm" asChild className="-ml-2">
            <Link to={CICD_LIST_PATH}>
              <ArrowLeft className="size-4" />
              返回模型 CI/CD
            </Link>
          </Button>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-semibold tracking-tight">
              {data.name}
            </h1>
            <CICDStatusBadge status={data.status} />
            <Badge variant="outline">
              <Link
                to={`/projects/${data.project_id}`}
                className="hover:underline"
              >
                {data.project_name}
              </Link>
            </Badge>
          </div>
          <p className="text-xs text-muted-foreground">
            AI 流水线：{data.pipeline_template_name} · 挖掘池：
            {data.mining_datasets.map((d) => d.name).join("、")}
            {data.compute_config.target_device
              ? ` · GPU: ${data.compute_config.target_device}`
              : ""}
          </p>
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            {data.data_config.baseline_data_version_id &&
              data.data_config.freeze_baseline_val !== false && (
                <Badge variant="secondary" className="text-[11px]">
                  冻结基线 Val
                </Badge>
              )}
            {data.data_config.protect_baseline_annotations !== false && (
              <Badge variant="secondary" className="text-[11px]">
                人工真值写保护
              </Badge>
            )}
            {data.evaluation_config.auto_baseline_fallback && (
              <Badge variant="secondary" className="text-[11px]">
                默认基线 Val 回归门控
              </Badge>
            )}
            {(data.data_config.max_p0_per_round ?? 0) > 0 && (
              <Badge variant="outline" className="text-[11px]">
                P0 配额 ≤ {data.data_config.max_p0_per_round}
              </Badge>
            )}
            {(data.data_config.baseline_repeat_weight ?? 1) > 1 && (
              <Badge variant="outline" className="text-[11px]">
                底库重采样 ×{data.data_config.baseline_repeat_weight}
              </Badge>
            )}
            {data.training_config.params_override?.rect === true && (
              <Badge variant="outline" className="text-[11px]">
                rect 矩形训练
              </Badge>
            )}
            {data.training_config.pre_roi_domain_policy && (
              <Badge variant="outline" className="text-[11px]">
                ROI 策略：{data.training_config.pre_roi_domain_policy}
              </Badge>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {data.status === "draft" && (
            <Button
              disabled={startMut.isPending}
              onClick={() => startMut.mutate(undefined)}
            >
              <Play className="size-4" />
              启动第 1 轮
            </Button>
          )}
          {data.status === "running" && (
            <Button
              variant="outline"
              disabled={pauseMut.isPending}
              onClick={() => pauseMut.mutate()}
            >
              <Pause className="size-4" />
              暂停
            </Button>
          )}
          {data.status === "paused" && (
            <Button
              disabled={resumeMut.isPending}
              onClick={() => resumeMut.mutate()}
            >
              <Play className="size-4" />
              恢复运行
            </Button>
          )}
          {(data.status === "running" ||
            data.status === "waiting_review" ||
            data.status === "paused") && (
            <Button
              variant="outline"
              disabled={stopMut.isPending}
              onClick={() => stopMut.mutate()}
            >
              <Square className="size-4" />
              停止
            </Button>
          )}
          {retryableRound &&
            data.status !== "running" &&
            data.status !== "waiting_review" && (
              <Button
                variant="default"
                disabled={retryMut.isPending}
                onClick={() => retryMut.mutate(retryableRound.round_no)}
              >
                <RotateCcw className="size-4" />
                从第 {retryableRound.round_no} 轮断点重试
              </Button>
            )}
          {(data.status === "completed" ||
            data.status === "stopped" ||
            data.status === "paused") && (
            <Button
              variant="secondary"
              onClick={() => setExtendOpen(true)}
            >
              <Plus className="size-4" />
              追加数据集 / 续跑 N 轮
            </Button>
          )}
        </div>
      </div>

      {/* Human Review Gate Banner */}
      {waitingRound && (
        <Alert className="border-amber-300 bg-amber-500/10">
          <Eye className="size-4 text-amber-600" />
          <AlertTitle>
            第 {waitingRound.round_no} 轮正在等待人工审核门禁确认
          </AlertTitle>
          <AlertDescription className="mt-2 flex flex-wrap items-center justify-between gap-3">
            <span>
              VLM 已对本轮 P0 漏检目标完成二次真实标签识别（共通过{" "}
              <strong>{waitingRound.vlm_label_summary.accepted_images}</strong>{" "}
              张图 /{" "}
              <strong>{waitingRound.vlm_label_summary.accepted_boxes}</strong>{" "}
              个框）。你可以在审图工作台快速复核/微调后，点击右侧按钮自动沉淀版本并进入 YOLO 训练。
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {waitingRound.review_id && (
                <Button size="sm" variant="outline" asChild>
                  <Link
                    to={`/datasets/reviews/${waitingRound.review_id}/workspace`}
                  >
                    <ExternalLink className="size-3.5" />
                    打开审图工作台核对 P0
                  </Link>
                </Button>
              )}
              <Button
                size="sm"
                variant="outline"
                onClick={() => setVlmInspectRound(waitingRound.round_no)}
              >
                <Sparkles className="size-3.5" />
                抽检 VLM 分类明细
              </Button>
              <Button
                size="sm"
                disabled={approveMut.isPending}
                onClick={() => approveMut.mutate(waitingRound.round_no)}
              >
                {approveMut.isPending ? (
                  <Spinner />
                ) : (
                  <CheckCircle2 className="size-3.5" />
                )}
                确认并继续训练
              </Button>
            </div>
          </AlertDescription>
        </Alert>
      )}

      {/* Error / Stop Reason Banner */}
      {(data.error || data.stop_reason) && (
        <Alert variant={data.error ? "destructive" : "default"}>
          <AlertTitle>{data.error ? "执行异常" : "迭代停止说明"}</AlertTitle>
          <AlertDescription>{data.error || data.stop_reason}</AlertDescription>
        </Alert>
      )}

      {/* Active Round Stage Stepper */}
      {latestRound && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="text-sm font-medium">
                当前最新轮次：第 {latestRound.round_no} 轮（
                {STAGE_LABELS[latestRound.stage]}）
              </CardTitle>
              <RoundStatusBadge status={latestRound.status} />
            </div>
          </CardHeader>
          <CardContent>
            <RoundStageStepper
              stage={latestRound.stage}
              status={latestRound.status}
              evalEnabled={data.evaluation_config.enabled}
              onnxEnabled={data.delivery_config.auto_export_onnx}
              reachedStage={latestReachedStage}
            />
          </CardContent>
        </Card>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>轮次进度</CardDescription>
            <CardTitle className="text-xl">
              {data.current_round} / {data.target_max_rounds}
            </CardTitle>
          </CardHeader>
          <CardContent className="pb-3 text-xs text-muted-foreground">
            已完成 {data.completed_rounds} 轮
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>模型版本演进</CardDescription>
            <CardTitle className="font-mono text-xl">
              {data.initial_model ? `v${data.initial_model.version}` : "—"} →{" "}
              {data.best_model ? `v${data.best_model.version}` : "—"}
            </CardTitle>
          </CardHeader>
          <CardContent className="pb-3 text-xs text-muted-foreground space-y-0.5">
            {data.best_model ? (
              <div>
                <Link
                  to={`/models/${data.best_model.id}`}
                  className="text-primary hover:underline"
                >
                  查看当前最佳模型
                </Link>
                {data.current_model &&
                  data.current_model.id !== data.best_model.id && (
                    <span className="ml-2 font-mono">
                      （活跃：v{data.current_model.version}）
                    </span>
                  )}
              </div>
            ) : (
              "等待产出"
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>P0 漏检变化</CardDescription>
            <CardTitle className="text-xl">
              {firstP0 !== undefined && lastP0 !== undefined
                ? `${firstP0} → ${lastP0}`
                : "—"}
            </CardTitle>
          </CardHeader>
          <CardContent className="pb-3 text-xs text-muted-foreground">
            首轮 vs 最新一轮 P0 漏检图数
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>基线 M0 评估</CardDescription>
            <CardTitle className="text-xl">
              {data.baseline_eval_summary?.has_data
                ? fmtPct(data.baseline_eval_summary.map50)
                : "未绑定"}
            </CardTitle>
          </CardHeader>
          <CardContent className="pb-3 text-xs text-muted-foreground">
            {data.baseline_eval_summary?.has_data
              ? `过杀 ${fmtPct(data.baseline_eval_summary.overkill_rate)} / 漏杀 ${fmtPct(data.baseline_eval_summary.escape_rate)}`
              : "未启用固定集评估"}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1 pt-4">
            <CardDescription>最新轮次指标</CardDescription>
            <CardTitle className="text-xl text-emerald-700 dark:text-emerald-400">
              {latestRound?.eval_summary?.has_data
                ? fmtPct(latestRound.eval_summary.map50)
                : fmtPct(latestRound?.training_summary?.map50)}
            </CardTitle>
          </CardHeader>
          <CardContent className="pb-3 text-xs text-muted-foreground">
            {latestRound?.eval_summary?.has_data
              ? `固定集 F1 ${fmtPct(latestRound.eval_summary.f1)}`
              : "训练验证集 mAP50"}
          </CardContent>
        </Card>
      </div>

      {/* Cross-round Trend Charts */}
      <CICDTrendCharts
        trend={data.trend}
        hasGoldenEval={data.evaluation_config.enabled}
      />

      {/* Per-Round History Table & Lineage Drilldown */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <RefreshCw className="size-4 text-primary" />
            逐轮迭代记录与全链路溯源（共 {rounds.length} 轮）
          </CardTitle>
          <CardDescription>
            每一轮完整记录：输入模型 → 漏检分桶统计 → VLM 真标签分类分布 → 冻结数据版本 → 训练/评估指标 → 产出模型与晋级结果。
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {rounds.length === 0 ? (
            <div className="py-10 text-center text-sm text-muted-foreground">
              尚未运行任何轮次，点击上方「启动第 1 轮」开始自动迭代。
            </div>
          ) : (
            [...rounds].reverse().map((r: CICDRound) => {
              const classEntries = Object.entries(
                r.vlm_label_summary?.class_counts ?? {}
              ).sort((a, b) => b[1] - a[1])
              return (
                <div
                  key={r.id}
                  className="rounded-xl border bg-card p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-base">
                        第 {r.round_no} 轮
                      </span>
                      <RoundStatusBadge status={r.status} />
                      <PromotionBadge status={r.promotion_status} />
                      <span className="text-xs text-muted-foreground font-mono">
                        {r.input_model ? `M_in: v${r.input_model.version}` : ""}
                        {r.output_model
                          ? ` → M_out: v${r.output_model.version}`
                          : ""}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {r.vlm_label_summary.target_images > 0 && (
                        <Button
                          size="xs"
                          variant="outline"
                          onClick={() => setVlmInspectRound(r.round_no)}
                        >
                          <Sparkles className="size-3" />
                          抽检 VLM P0 分类 ({r.vlm_label_summary.accepted_boxes}/
                          {r.vlm_label_summary.input_boxes})
                        </Button>
                      )}
                      {r.output_model_id &&
                        r.output_model_id !== data.current_model_id &&
                        data.status !== "running" &&
                        data.status !== "waiting_review" && (
                          <Button
                            size="xs"
                            variant="outline"
                            disabled={promoteMut.isPending}
                            onClick={() => promoteMut.mutate(r.round_no)}
                          >
                            <Trophy className="size-3" />
                            设为当前活跃模型
                          </Button>
                        )}
                      {latestRound &&
                        r.round_no === latestRound.round_no &&
                        (r.status === "failed" || r.status === "canceled") &&
                        data.status !== "running" &&
                        data.status !== "waiting_review" && (
                          <Button
                            size="xs"
                            variant="default"
                            disabled={retryMut.isPending}
                            onClick={() => retryMut.mutate(r.round_no)}
                          >
                            <RotateCcw className="size-3" />
                            断点重试
                          </Button>
                        )}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3 rounded-lg bg-muted/30 p-3 text-xs md:grid-cols-5">
                    <div>
                      <div className="text-muted-foreground">AI 流水线五桶</div>
                      <div className="mt-0.5 font-medium">
                        P0: <strong>{r.triage_summary.p0_leak}</strong> · P1:{" "}
                        {r.triage_summary.p1_suspect} · P2a:{" "}
                        {r.triage_summary.p2_yolo_ok}
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">VLM 二次真标签</div>
                      <div className="mt-0.5 font-medium">
                        通过 <strong>{r.vlm_label_summary.accepted_images}</strong>{" "}
                        图 / <strong>{r.vlm_label_summary.accepted_boxes}</strong>{" "}
                        框（滤除 {r.vlm_label_summary.rejected_boxes}）
                      </div>
                      {((r.vlm_label_summary.skipped_first_pass_boxes ?? 0) > 0 ||
                        (r.vlm_label_summary.skipped_mined_images ?? 0) > 0 ||
                        (r.vlm_label_summary.skipped_protected_images ?? 0) > 0 ||
                        (r.vlm_label_summary.skipped_solo_gray_images ?? 0) > 0) && (
                        <div className="mt-0.5 text-[11px] text-muted-foreground">
                          {[
                            (r.vlm_label_summary.skipped_first_pass_boxes ?? 0) > 0
                              ? `跳过一审否决 ${r.vlm_label_summary.skipped_first_pass_boxes} 框`
                              : "",
                            (r.vlm_label_summary.skipped_protected_images ?? 0) > 0
                              ? `真值保护 ${r.vlm_label_summary.skipped_protected_images} 图`
                              : "",
                            (r.vlm_label_summary.skipped_mined_images ?? 0) > 0
                              ? `冷却跳过 ${r.vlm_label_summary.skipped_mined_images} 图`
                              : "",
                            (r.vlm_label_summary.skipped_solo_gray_images ?? 0) > 0
                              ? `灰带拦截 ${r.vlm_label_summary.skipped_solo_gray_images} 图`
                              : "",
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="text-muted-foreground">累积数据版本</div>
                      <div className="mt-0.5 font-medium">
                        {r.dataset_summary.data_version_number > 0
                          ? `v${r.dataset_summary.data_version_number}（${r.dataset_summary.total_images} 图）`
                          : r.dataset_summary.merged_images > 0
                            ? `沉淀 ${r.dataset_summary.merged_images} 图`
                            : "—"}
                      </div>
                      {((r.dataset_summary.p0_truncated_images ?? 0) > 0 ||
                        (r.dataset_summary.skipped_protected_images ?? 0) > 0 ||
                        (r.dataset_summary.dropped_tiny_boxes ?? 0) > 0 ||
                        (r.dataset_summary.dedup_dropped_boxes ?? 0) > 0 ||
                        (r.dataset_summary.merged_fragment_boxes ?? 0) > 0) && (
                        <div className="mt-0.5 text-[11px] text-muted-foreground">
                          {[
                            (r.dataset_summary.p0_truncated_images ?? 0) > 0
                              ? `配额截断 ${r.dataset_summary.p0_truncated_images} 图`
                              : "",
                            (r.dataset_summary.skipped_protected_images ?? 0) > 0
                              ? `真值保护 ${r.dataset_summary.skipped_protected_images} 图`
                              : "",
                            (r.dataset_summary.dropped_tiny_boxes ?? 0) > 0
                              ? `滤微噪 ${r.dataset_summary.dropped_tiny_boxes} 框`
                              : "",
                            (r.dataset_summary.dedup_dropped_boxes ?? 0) > 0
                              ? `图内去重 ${r.dataset_summary.dedup_dropped_boxes} 框`
                              : "",
                            (r.dataset_summary.merged_fragment_boxes ?? 0) > 0
                              ? `合并碎片 ${r.dataset_summary.merged_fragment_boxes}`
                              : "",
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="text-muted-foreground">YOLO 训练指标</div>
                      <div className="mt-0.5 font-medium">
                        mAP50: {fmtPct(r.training_summary.map50)} · P:{" "}
                        {fmtPct(r.training_summary.precision)} · R:{" "}
                        {fmtPct(r.training_summary.recall)}
                      </div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">固定集评估</div>
                      <div className="mt-0.5 font-medium">
                        {r.eval_summary.has_data
                          ? `mAP50 ${fmtPct(r.eval_summary.map50)} · 过杀 ${fmtPct(r.eval_summary.overkill_rate)} / 漏杀 ${fmtPct(r.eval_summary.escape_rate)}`
                          : "—"}
                      </div>
                    </div>
                  </div>

                  {classEntries.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <span className="text-muted-foreground">
                        本轮 P0 真实类别分布：
                      </span>
                      {classEntries.map(([cls, cnt]) => (
                        <Badge key={cls} variant="secondary" className="font-mono text-[11px]">
                          {cls}: {cnt}
                        </Badge>
                      ))}
                    </div>
                  )}

                  {/* Full Lineage Links */}
                  <div className="flex flex-wrap items-center gap-2 text-xs pt-1 border-t">
                    <span className="text-muted-foreground">全链路下钻：</span>
                    {r.prelabel_job_id && (
                      <Link
                        to={`/ai/prelabel/${r.prelabel_job_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        预标注 #{r.prelabel_job_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.review_id && (
                      <Link
                        to={`/datasets/reviews/${r.review_id}/workspace`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        审图工作台 #{r.review_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.data_version_id && (
                      <Link
                        to={`/datasets/versions/${r.data_version_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        数据版本 v{r.dataset_summary.data_version_number || r.data_version_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.training_job_id && (
                      <Link
                        to={`/training/jobs/${r.training_job_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        训练任务 #{r.training_job_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.output_model_id && (
                      <Link
                        to={`/models/${r.output_model_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        产出模型 v{r.output_model?.version ?? r.output_model_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.evaluation_id && (
                      <Link
                        to={`/evaluation/${r.evaluation_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        评估报告 #{r.evaluation_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.export_id && r.output_model_id && (
                      <Link
                        to={`/models/${r.output_model_id}`}
                        className="inline-flex items-center gap-1 text-primary hover:underline"
                      >
                        ONNX 导出 #{r.export_id}
                        <ExternalLink className="size-3" />
                      </Link>
                    )}
                    {r.started_at && (
                      <span className="ml-auto text-[11px] text-muted-foreground">
                        开始于 {formatDateTime(r.started_at)}
                      </span>
                    )}
                  </div>

                  {(r.promotion_reason || r.error) && (
                    <p
                      className={`text-xs ${
                        r.error || r.promotion_status === "rejected_regression"
                          ? "text-rose-600"
                          : "text-muted-foreground"
                      }`}
                    >
                      {r.error || r.promotion_reason}
                    </p>
                  )}
                </div>
              )
            })
          )}
        </CardContent>
      </Card>

      {/* VLM Round Inspection Dialog */}
      <RoundVLMItemsDialog
        key={vlmInspectRound ?? "closed"}
        open={vlmInspectRound !== null}
        onOpenChange={(o) => !o && setVlmInspectRound(null)}
        cicdId={id}
        roundNo={vlmInspectRound}
      />

      {/* Extend Rounds / Append Datasets Dialog */}
      <Dialog open={extendOpen} onOpenChange={setExtendOpen}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>追加新数据集 / 继续迭代 N 轮</DialogTitle>
            <DialogDescription>
              将基于当前活跃模型（
              {data.current_model ? `v${data.current_model.version}` : "M0"}
              ）及既有累积审图版本继续下一批自动迭代。
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4 py-2">
            <div className="space-y-1.5">
              <Label>本次继续迭代轮数</Label>
              <Input
                type="number"
                min="1"
                max="30"
                value={extraRounds}
                onChange={(e) => setExtraRounds(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <Label className="flex items-center gap-1.5">
                <Database className="size-3.5" />
                可选：向挖掘池追加新批次数据集
              </Label>
              {availableToAppend.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  当前没有尚未加入挖掘池的其它数据集。
                </p>
              ) : (
                <div className="max-h-44 space-y-1.5 overflow-y-auto rounded-lg border p-2.5">
                  {availableToAppend.map((ds) => {
                    const checked = appendDatasetIds.includes(ds.id)
                    return (
                      <label
                        key={ds.id}
                        className="flex items-center gap-2 text-xs cursor-pointer rounded p-1.5 hover:bg-muted/50"
                      >
                        <Checkbox
                          checked={checked}
                          onCheckedChange={() =>
                            setAppendDatasetIds((prev) =>
                              prev.includes(ds.id)
                                ? prev.filter((x) => x !== ds.id)
                                : [...prev, ds.id]
                            )
                          }
                        />
                        <span className="flex-1 truncate font-medium">
                          {ds.name}
                        </span>
                        <span className="text-muted-foreground">
                          {ds.image_count} 图
                        </span>
                      </label>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setExtendOpen(false)}>
              取消
            </Button>
            <Button
              disabled={startMut.isPending}
              onClick={() =>
                startMut.mutate({
                  additional_rounds: Number(extraRounds) || 1,
                  append_dataset_ids: appendDatasetIds,
                })
              }
            >
              {startMut.isPending ? <Spinner /> : <Play className="size-4" />}
              立即开始续跑
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
