import { useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import {
  AlertTriangle,
  CheckCircle2,
  CloudDownload,
  Copy,
  Cpu,
  Flame,
  FolderOpen,
  HardDrive,
  Radio,
  Server,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import {
  deleteModelWeights,
  prelabelKeys,
  startWeightDownload,
  type ModelStatus,
} from "@/features/prelabel/api"
import { WeightUploadDialog } from "@/features/prelabel/components/weight-upload-dialog"
import { copyText } from "@/lib/clipboard"
import { formatBytes } from "@/lib/format"

type Props = {
  models: ModelStatus[]
  onGoVLMTab: () => void
  onTryModel: (model: ModelStatus) => void
  onDeployModel?: (model: ModelStatus) => void
  onGoServicesTab?: () => void
}

const CATEGORY_LABELS: Record<ModelStatus["category"], string> = {
  anomaly: "异常检测",
  detection: "开放定位",
  review: "大模型审核",
  segmentation: "像素分割",
  vision: "视觉脚本",
}

export function ModelsAndWeightsTab({
  models,
  onGoVLMTab,
  onTryModel,
  onDeployModel,
  onGoServicesTab,
}: Props) {
  const qc = useQueryClient()
  const [uploadTarget, setUploadTarget] = useState<ModelStatus | null>(null)
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null)

  const refresh = () => {
    void qc.invalidateQueries({ queryKey: prelabelKeys.models() })
  }

  const handleDownload = async (m: ModelStatus) => {
    setDownloadingKey(m.key)
    try {
      await startWeightDownload(m.key, "auto")
      toast.success(`已向训练节点下发 ${m.name} 权重拉取任务`)
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "发起权重下载失败")
    } finally {
      setDownloadingKey(null)
    }
  }

  const handleDeleteWeights = async (m: ModelStatus) => {
    try {
      await deleteModelWeights(m.key)
      toast.success(`已清理 ${m.name} 本地权重`)
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "清理失败")
    }
  }

  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/30 px-4 py-3 text-xs text-muted-foreground">
        <div className="flex items-center gap-2">
          <FolderOpen className="size-4 shrink-0 text-primary" />
          <span>
            本地视觉模型复用现有训练节点 Docker（通过镜像内隔离 venv 按模型子进程运行），权重统一挂载于{" "}
            <code className="rounded bg-background px-1.5 py-0.5 font-mono text-foreground">
              {models[0]?.models_dir || "/data/prelabel/models"}
            </code>{" "}
            ，不打进镜像。已就绪模型可一键部署到指定节点与显卡常驻并开放 HTTP API 端口。
          </span>
        </div>
        <Badge variant="outline">兼容 预标注.md 目录结构</Badge>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {models.map((m) => {
          const isServer = m.execution === "server"
          const dl = m.active_download
          const runningServices = m.running_services_count ?? 0
          const dlPct =
            dl && dl.total_bytes > 0
              ? Math.min(100, Math.round((dl.progress_bytes / dl.total_bytes) * 100))
              : null

          return (
            <Card key={m.key} className="flex flex-col">
              <CardHeader className="pb-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <CardTitle className="text-base">{m.name}</CardTitle>
                      <Badge variant="secondary" className="text-[11px]">
                        {CATEGORY_LABELS[m.category]}
                      </Badge>
                      {(m.produces_heatmaps ||
                        m.key === "dinov2" ||
                        m.key === "dinov3" ||
                        m.key === "anomalib" ||
                        m.key === "musc") && (
                        <Badge
                          variant="outline"
                          className="gap-1 border-orange-500/40 bg-orange-500/10 text-[11px] text-orange-700 dark:text-orange-300"
                        >
                          <Flame className="size-3" />
                          输出热力图
                        </Badge>
                      )}
                      {m.produces_masks && (
                        <Badge
                          variant="outline"
                          className="border-cyan-500/40 bg-cyan-500/10 text-[11px] text-cyan-700 dark:text-cyan-300"
                        >
                          像素 Mask
                        </Badge>
                      )}
                      {m.supports_batch_mode && (
                        <Badge
                          variant="outline"
                          className="border-violet-500/40 bg-violet-500/10 text-[11px] text-violet-700 dark:text-violet-300"
                        >
                          零 OK 批量互评
                        </Badge>
                      )}
                      <Badge
                        variant={m.weights_ready ? "default" : "outline"}
                        className={
                          m.weights_ready
                            ? "bg-emerald-600 text-[11px] hover:bg-emerald-600"
                            : "border-amber-500/50 text-[11px] text-amber-600 dark:text-amber-400"
                        }
                      >
                        {isServer
                          ? m.weights_ready
                            ? `已配 ${m.vlm_presets_count ?? 0} 个预设`
                            : "待配置预设"
                          : m.key === "opencv"
                            ? "零权重即开即用"
                            : m.weights_ready
                              ? "权重已就绪"
                              : "缺少权重"}
                      </Badge>
                      {!isServer && runningServices > 0 && (
                        <button
                          type="button"
                          onClick={() => onGoServicesTab?.()}
                          className="inline-flex items-center gap-1 rounded-full border border-blue-500/40 bg-blue-500/10 px-2 py-0.5 text-[11px] font-medium text-blue-700 transition hover:bg-blue-500/20 dark:text-blue-300"
                        >
                          <Radio className="size-3" />
                          {runningServices} 个在线服务
                        </button>
                      )}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                      {m.description}
                    </p>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="flex flex-1 flex-col justify-between gap-3 pt-0 text-xs">
                <div className="grid gap-2.5">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-muted-foreground">
                    <span className="inline-flex items-center gap-1">
                      {isServer ? <Server className="size-3.5" /> : <Cpu className="size-3.5" />}
                      {isServer ? "平台后端直连执行" : `训练节点 · ${m.venv}`}
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <HardDrive className="size-3.5" />
                      {isServer
                        ? "无需 GPU 节点"
                        : `在线就绪节点：${m.full_ready_nodes} / 运行时就绪 ${m.runtime_ready_nodes}`}
                    </span>
                    <span>许可：{m.license}</span>
                  </div>

                  {m.commercial_restricted && m.license_warning && (
                    <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-700 dark:text-amber-300">
                      <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                      <span>{m.license_warning}</span>
                    </div>
                  )}

                  {!isServer && m.weight_files.length > 0 && (
                    <div className="grid gap-1.5 rounded-md border bg-muted/20 p-2.5">
                      <div className="font-medium text-foreground">权重文件清单</div>
                      {m.weight_files.map((wf) => (
                        <div
                          key={wf.path}
                          className="flex items-center justify-between gap-2 text-[11px]"
                        >
                          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                            {wf.present ? (
                              <CheckCircle2 className="size-3.5 shrink-0 text-emerald-500" />
                            ) : (
                              <XCircle className="size-3.5 shrink-0 text-muted-foreground" />
                            )}
                            <code className="truncate font-mono">{wf.path}</code>
                            <span className="text-muted-foreground">({wf.approx_size})</span>
                            {wf.optional && (
                              <Badge variant="outline" className="h-4 px-1 text-[10px]">
                                可选
                              </Badge>
                            )}
                            {wf.alternatives && wf.alternatives.length > 0 && (
                              <span
                                className="text-[10px] text-muted-foreground"
                                title={`可替代权重：${wf.alternatives.join(" / ")}`}
                              >
                                或 {wf.alternatives[0]}
                              </span>
                            )}
                          </div>
                          <span className="shrink-0 tabular-nums text-muted-foreground">
                            {wf.present ? formatBytes(wf.size_bytes) : wf.optional ? "未放置（可选）" : "未放置"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {dl && (
                    <div className="grid gap-1.5 rounded-md border border-primary/30 bg-primary/5 p-2.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-medium text-primary">
                          正在拉取权重：{dl.message || dl.stage || dl.status}
                        </span>
                        {dlPct !== null && <span className="tabular-nums">{dlPct}%</span>}
                      </div>
                      <Progress value={dlPct ?? 30} className="h-1.5" />
                    </div>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
                  <div className="flex flex-wrap gap-1.5">
                    {isServer ? (
                      <Button size="xs" variant="outline" onClick={onGoVLMTab}>
                        前往 LLM配置
                      </Button>
                    ) : m.key === "opencv" ? (
                      <span className="text-[11px] text-muted-foreground">
                        无需下载权重或部署常驻服务，直接在 AI 流水线与单图试跑中按需执行
                      </span>
                    ) : (
                      <>
                        <Button
                          size="xs"
                          variant="outline"
                          onClick={() => setUploadTarget(m)}
                        >
                          <Upload className="size-3.5" />
                          上传权重
                        </Button>
                        <Button
                          size="xs"
                          variant="outline"
                          disabled={downloadingKey === m.key || Boolean(dl)}
                          onClick={() => void handleDownload(m)}
                        >
                          <CloudDownload className="size-3.5" />
                          {dl ? "下载中…" : "在线拉取"}
                        </Button>
                        {m.download_hint && (
                          <Button
                            size="xs"
                            variant="ghost"
                            onClick={() => {
                              void copyText(m.download_hint ?? "")
                              toast.success("已复制离线放置 / 下载命令")
                            }}
                          >
                            <Copy className="size-3.5" />
                            复制命令
                          </Button>
                        )}
                        {m.weights_ready && (
                          <Button
                            size="xs"
                            variant="ghost"
                            className="text-destructive hover:text-destructive"
                            onClick={() => void handleDeleteWeights(m)}
                          >
                            <Trash2 className="size-3.5" />
                            清理
                          </Button>
                        )}
                      </>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5">
                    {!isServer && m.key !== "opencv" && onDeployModel && (
                      <Button
                        size="xs"
                        variant="secondary"
                        onClick={() => onDeployModel(m)}
                      >
                        <Radio className="size-3.5" />
                        部署服务
                      </Button>
                    )}
                    <Button size="xs" onClick={() => onTryModel(m)}>
                      单图试跑
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>
          )
        })}
      </div>

      <WeightUploadDialog
        model={uploadTarget}
        onOpenChange={(open) => {
          if (!open) setUploadTarget(null)
        }}
        onUploaded={refresh}
      />
    </div>
  )
}
