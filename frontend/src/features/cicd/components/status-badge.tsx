import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Eye,
  PauseCircle,
  PlayCircle,
  ShieldAlert,
  Sparkles,
  StopCircle,
  XCircle,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"

import type {
  CICDRoundStage,
  CICDRoundStatus,
  CICDStatus,
  PromotionStatus,
} from "../types"

export const STAGE_LABELS: Record<CICDRoundStage, string> = {
  "": "等待调度",
  class_profiling: "同步类别视觉档案",
  baseline_eval: "基线 M0 锚点评估",
  prelabeling: "运行 AI 流水线挖掘",
  vlm_labeling: "VLM 复识 P0 真实标签",
  waiting_review: "等待人工审核门禁",
  merging_dataset: "沉淀数据集审图版本",
  building_dataversion: "构建冻结数据版本",
  training: "YOLO 自动训练",
  evaluating: "固定集定量评估与门控",
  exporting: "自动导出 ONNX",
  completed: "本轮已完成",
}

export const ORDERED_STAGES: CICDRoundStage[] = [
  "class_profiling",
  "prelabeling",
  "vlm_labeling",
  "merging_dataset",
  "building_dataversion",
  "training",
  "evaluating",
  "exporting",
]

export function CICDStatusBadge({ status }: { status: CICDStatus }) {
  switch (status) {
    case "running":
      return (
        <Badge className="gap-1 bg-sky-500/15 text-sky-700 border-sky-300 dark:text-sky-300 dark:border-sky-700" variant="outline">
          <PlayCircle className="size-3 animate-pulse" />
          自动迭代中
        </Badge>
      )
    case "waiting_review":
      return (
        <Badge className="gap-1 bg-amber-500/15 text-amber-700 border-amber-300 dark:text-amber-300 dark:border-amber-700" variant="outline">
          <Eye className="size-3" />
          等待人工审核
        </Badge>
      )
    case "paused":
      return (
        <Badge className="gap-1 bg-slate-500/15 text-slate-700 border-slate-300 dark:text-slate-300" variant="outline">
          <PauseCircle className="size-3" />
          已暂停
        </Badge>
      )
    case "completed":
      return (
        <Badge className="gap-1 bg-emerald-500/15 text-emerald-700 border-emerald-300 dark:text-emerald-300 dark:border-emerald-700" variant="outline">
          <CheckCircle2 className="size-3" />
          已完成
        </Badge>
      )
    case "stopped":
      return (
        <Badge className="gap-1 bg-orange-500/15 text-orange-700 border-orange-300 dark:text-orange-300 dark:border-orange-700" variant="outline">
          <StopCircle className="size-3" />
          已停止
        </Badge>
      )
    case "failed":
      return (
        <Badge className="gap-1 bg-rose-500/15 text-rose-700 border-rose-300 dark:text-rose-300 dark:border-rose-700" variant="outline">
          <XCircle className="size-3" />
          执行失败
        </Badge>
      )
    default:
      return (
        <Badge variant="secondary" className="gap-1">
          <Clock className="size-3" />
          草稿
        </Badge>
      )
  }
}

export function RoundStatusBadge({ status }: { status: CICDRoundStatus }) {
  switch (status) {
    case "running":
      return (
        <Badge variant="outline" className="gap-1 border-sky-300 bg-sky-500/10 text-sky-700 dark:text-sky-300">
          <PlayCircle className="size-3 animate-pulse" />
          运行中
        </Badge>
      )
    case "waiting_review":
      return (
        <Badge variant="outline" className="gap-1 border-amber-300 bg-amber-500/10 text-amber-700 dark:text-amber-300">
          <Eye className="size-3" />
          待人工确认
        </Badge>
      )
    case "succeeded":
      return (
        <Badge variant="outline" className="gap-1 border-emerald-300 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="size-3" />
          完成
        </Badge>
      )
    case "skipped_converged":
      return (
        <Badge variant="outline" className="gap-1 border-violet-300 bg-violet-500/10 text-violet-700 dark:text-violet-300">
          <Sparkles className="size-3" />
          已收敛跳过
        </Badge>
      )
    case "failed":
      return (
        <Badge variant="outline" className="gap-1 border-rose-300 bg-rose-500/10 text-rose-700 dark:text-rose-300">
          <XCircle className="size-3" />
          失败
        </Badge>
      )
    case "canceled":
      return (
        <Badge variant="secondary" className="gap-1">
          <StopCircle className="size-3" />
          已取消
        </Badge>
      )
    default:
      return (
        <Badge variant="secondary" className="gap-1">
          <Clock className="size-3" />
          排队中
        </Badge>
      )
  }
}

export function PromotionBadge({ status }: { status: PromotionStatus }) {
  switch (status) {
    case "promoted":
      return (
        <Badge variant="outline" className="gap-1 border-emerald-300 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="size-3" />
          已晋级
        </Badge>
      )
    case "rejected_regression":
      return (
        <Badge variant="outline" className="gap-1 border-rose-300 bg-rose-500/10 text-rose-700 dark:text-rose-300">
          <ShieldAlert className="size-3" />
          退化拦截
        </Badge>
      )
    case "skipped":
      return (
        <Badge variant="secondary" className="gap-1">
          <AlertTriangle className="size-3" />
          跳过
        </Badge>
      )
    default:
      return <Badge variant="secondary">待判定</Badge>
  }
}

export function RoundStageStepper({
  stage,
  status,
  evalEnabled,
  onnxEnabled,
  reachedStage,
}: {
  stage: CICDRoundStage
  status: CICDRoundStatus
  evalEnabled: boolean
  onnxEnabled: boolean
  /** Optional last stage actually executed (for skipped_converged rounds so skipped steps aren't marked green). */
  reachedStage?: CICDRoundStage
}) {
  const steps = ORDERED_STAGES.filter((s) => {
    if (s === "evaluating" && !evalEnabled) return false
    if (s === "exporting" && !onnxEnabled) return false
    return true
  })

  const effectiveStage: CICDRoundStage =
    status === "skipped_converged" && reachedStage ? reachedStage : stage

  const normalizedStage: CICDRoundStage =
    effectiveStage === "baseline_eval"
      ? "class_profiling"
      : effectiveStage === "waiting_review"
        ? "vlm_labeling"
        : effectiveStage
  const currentIdx =
    status === "skipped_converged"
      ? steps.indexOf(normalizedStage)
      : effectiveStage === "completed"
        ? steps.length
        : steps.indexOf(normalizedStage)

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {steps.map((st, idx) => {
        const convergedDone =
          status === "skipped_converged" && currentIdx >= 0 && idx <= currentIdx
        const done =
          status === "succeeded" ||
          convergedDone ||
          (status !== "skipped_converged" && currentIdx > idx)
        const active =
          currentIdx === idx &&
          (status === "running" || status === "waiting_review")
        const failed = currentIdx === idx && status === "failed"
        const canceled = currentIdx === idx && status === "canceled"
        const label =
          st === "class_profiling" && stage === "baseline_eval"
            ? "基线 M0 锚点评估"
            : st === "vlm_labeling" && stage === "waiting_review"
              ? "等待人工审核门禁"
              : STAGE_LABELS[st]
        return (
          <div
            key={st}
            className={cn(
              "flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs transition-colors",
              done &&
                "border-emerald-300/80 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300",
              active &&
                "border-sky-400 bg-sky-500/15 font-medium text-sky-800 dark:text-sky-200",
              failed &&
                "border-rose-400 bg-rose-500/15 font-medium text-rose-800 dark:text-rose-200",
              canceled &&
                "border-orange-400 bg-orange-500/15 font-medium text-orange-800 dark:text-orange-200",
              !done &&
                !active &&
                !failed &&
                !canceled &&
                "border-border/70 bg-muted/30 text-muted-foreground"
            )}
          >
            <span className="font-mono text-[10px] opacity-70">{idx + 1}</span>
            <span>{label}</span>
          </div>
        )
      })}
    </div>
  )
}
