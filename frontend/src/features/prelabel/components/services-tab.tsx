import { useMemo, useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Database,
  FileText,
  Gpu,
  KeyRound,
  Network,
  Pencil,
  Play,
  Plus,
  RotateCw,
  Server,
  Square,
  Trash2,
  XCircle,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import {
  deleteModelService,
  MODEL_LABELS,
  prelabelKeys,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  resolveServiceDirectUrl,
  restartModelService,
  startModelService,
  stopModelService,
  type ModelService,
  type ModelServiceStatus,
  type ModelStatus,
  type PrelabelModelKey,
} from "@/features/prelabel/api"
import { DeployServiceDialog } from "@/features/prelabel/components/deploy-service-dialog"
import { ServiceApiDialog } from "@/features/prelabel/components/service-api-dialog"
import { copyText } from "@/lib/clipboard"
import { formatDateTime, formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = {
  models: ModelStatus[]
  deployModelRequest?: PrelabelModelKey | null
  onClearDeployModelRequest?: () => void
}

const STATUS_STYLE: Record<
  ModelServiceStatus,
  { label: string; className: string; spinning?: boolean }
> = {
  running: {
    label: "运行中",
    className: "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  starting: {
    label: "启动中",
    className: "border-blue-500/40 bg-blue-500/10 text-blue-700 dark:text-blue-300",
    spinning: true,
  },
  syncing_weights: {
    label: "同步权重中",
    className: "border-blue-500/40 bg-blue-500/10 text-blue-700 dark:text-blue-300",
    spinning: true,
  },
  loading: {
    label: "加载模型中",
    className: "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300",
    spinning: true,
  },
  stopping: {
    label: "停止中",
    className: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
    spinning: true,
  },
  stopped: {
    label: "已停止",
    className: "border-muted-foreground/30 bg-muted text-muted-foreground",
  },
  failed: {
    label: "异常失败",
    className: "border-destructive/40 bg-destructive/10 text-destructive",
  },
}

export function ServicesTab({
  models,
  deployModelRequest,
  onClearDeployModelRequest,
}: Props) {
  const qc = useQueryClient()
  const [modelFilter, setModelFilter] = useState("all")
  const [statusFilter, setStatusFilter] = useState("all")
  const [deployOpen, setDeployOpen] = useState(false)
  const [editing, setEditing] = useState<ModelService | null>(null)
  const [apiTarget, setApiTarget] = useState<ModelService | null>(null)
  const [logTarget, setLogTarget] = useState<ModelService | null>(null)
  const [busyId, setBusyId] = useState<number | null>(null)

  const servicesQ = useQuery(prelabelServicesQuery())
  const nodesQ = useQuery(prelabelServeNodesQuery())

  const services = useMemo(() => servicesQ.data?.items ?? [], [servicesQ.data])
  const nodes = nodesQ.data?.items ?? []

  // Open deploy dialog automatically if parent requested deploying a specific model card.
  const effectiveDeployOpen = deployOpen || Boolean(deployModelRequest)
  const handleDeployOpenChange = (open: boolean) => {
    setDeployOpen(open)
    if (!open) {
      setEditing(null)
      onClearDeployModelRequest?.()
    }
  }

  const filtered = useMemo(() => {
    return services.filter((s) => {
      if (modelFilter !== "all" && s.model !== modelFilter) return false
      if (statusFilter !== "all" && s.status !== statusFilter) return false
      return true
    })
  }, [services, modelFilter, statusFilter])

  const runningCount = services.filter((s) => s.status === "running" && s.node_online).length
  const occupiedGPUs = useMemo(() => {
    const keys = new Set<string>()
    for (const s of services) {
      if (
        ["starting", "syncing_weights", "loading", "running"].includes(s.status) &&
        s.device.startsWith("cuda:")
      ) {
        keys.add(`${s.node_id}:${s.device}`)
      }
    }
    return keys.size
  }, [services])
  const totalRequests = services.reduce((acc, s) => acc + (s.requests_total || 0), 0)

  const refresh = () => {
    void qc.invalidateQueries({ queryKey: prelabelKeys.all })
  }

  const runAction = async (
    svc: ModelService,
    fn: () => Promise<unknown>,
    okMsg: string
  ) => {
    setBusyId(svc.id)
    try {
      await fn()
      toast.success(okMsg)
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "操作失败")
    } finally {
      setBusyId(null)
    }
  }

  const localModels = models.filter((m) => m.execution === "trainer")

  return (
    <div className="grid gap-4">
      {/* 顶部说明与筛选工具条 */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/30 px-4 py-3">
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div className="flex items-center gap-1.5">
            <Activity className="size-4 text-emerald-500" />
            <span>
              运行中服务：<strong className="tabular-nums">{runningCount}</strong> /{" "}
              {services.length}
            </span>
          </div>
          <div className="flex items-center gap-1.5 text-muted-foreground">
            <Gpu className="size-4 text-primary" />
            <span>
              已占用显卡：<strong className="tabular-nums text-foreground">{occupiedGPUs}</strong> 张
            </span>
          </div>
          <div className="flex items-center gap-1.5 text-muted-foreground">
            <Network className="size-4 text-violet-500" />
            <span>
              累计 API 调用：<strong className="tabular-nums text-foreground">{formatNumber(totalRequests)}</strong> 次
            </span>
          </div>
          <div className="hidden items-center gap-1.5 text-muted-foreground md:flex">
            <Server className="size-4" />
            <span>
              在线节点：{nodes.filter((n) => n.online).length} / {nodes.length}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Select value={modelFilter} onValueChange={setModelFilter}>
            <SelectTrigger className="h-8 w-40 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">全部模型</SelectItem>
              {localModels.map((m) => (
                <SelectItem key={m.key} value={m.key}>
                  {MODEL_LABELS[m.key]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>

          <Select value={statusFilter} onValueChange={setStatusFilter}>
            <SelectTrigger className="h-8 w-32 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">全部状态</SelectItem>
              <SelectItem value="running">运行中</SelectItem>
              <SelectItem value="starting">启动/加载中</SelectItem>
              <SelectItem value="stopped">已停止</SelectItem>
              <SelectItem value="failed">异常失败</SelectItem>
            </SelectContent>
          </Select>

          <Button
            size="sm"
            onClick={() => {
              setEditing(null)
              setDeployOpen(true)
            }}
          >
            <Plus className="size-4" />
            部署模型服务
          </Button>
        </div>
      </div>

      {/* 实例列表 */}
      {filtered.length === 0 ? (
        <Card className="border-dashed">
          <CardContent className="flex flex-col items-center justify-center gap-3 py-14 text-center">
            <Network className="size-9 text-muted-foreground/50" />
            <div>
              <div className="text-base font-medium">
                {services.length === 0 ? "还没有部署常驻预标注模型服务" : "没有符合筛选条件的服务"}
              </div>
              <p className="mt-1 max-w-lg text-xs text-muted-foreground">
                将已下载好的 DINOv2、GroundingDINO、SAM 3、LocateAnything-3B 或 Anomalib
                模型常驻部署到指定训练节点的指定显卡上，对外开放独立 HTTP 端口供外部系统直接调用，同时加速平台单图试跑与批量预标注。
              </p>
            </div>
            <Button
              size="sm"
              onClick={() => {
                setEditing(null)
                setDeployOpen(true)
              }}
            >
              <Plus className="size-4" />
              部署第一个模型服务
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          {filtered.map((svc) => {
            const st = STATUS_STYLE[svc.status] ?? STATUS_STYLE.stopped
            const directUrl = resolveServiceDirectUrl(svc)
            const isBusy = busyId === svc.id
            const isActive =
              svc.status === "running" ||
              svc.status === "starting" ||
              svc.status === "syncing_weights" ||
              svc.status === "loading"
            const isCPU = (svc.actual_device || svc.device) === "cpu"

            return (
              <Card
                key={svc.id}
                className={cn(
                  "flex flex-col transition hover:border-primary/40",
                  !svc.node_online && "border-dashed"
                )}
              >
                <CardHeader className="pb-3">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 grid gap-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <CardTitle className="truncate text-base">{svc.name}</CardTitle>
                        <Badge variant="secondary" className="text-[11px]">
                          {MODEL_LABELS[svc.model]}
                        </Badge>
                        <Badge variant="outline" className={cn("text-[11px]", st.className)}>
                          {st.spinning && <Spinner className="mr-1 size-3" />}
                          {svc.status === "running" && (
                            <CheckCircle2 className="mr-1 size-3 text-emerald-600" />
                          )}
                          {svc.status === "failed" && <XCircle className="mr-1 size-3" />}
                          {st.label}
                        </Badge>
                        {!svc.node_online && (
                          <Badge variant="outline" className="border-amber-500/40 text-[10px] text-amber-600">
                            节点离线
                          </Badge>
                        )}
                      </div>

                      {/* 节点 · 显卡 · 端口 */}
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
                        <span className="inline-flex items-center gap-1 text-foreground/90">
                          <Server className="size-3.5 text-primary" />
                          {svc.node_name}
                        </span>
                        <span className="inline-flex items-center gap-1 font-mono text-foreground/90">
                          {isCPU ? (
                            <Cpu className="size-3.5 text-muted-foreground" />
                          ) : (
                            <Gpu className="size-3.5 text-emerald-600" />
                          )}
                          {svc.actual_device || svc.device}
                          {svc.gpu_name ? ` (${svc.gpu_name})` : ""}
                        </span>
                        <span className="inline-flex items-center gap-1 font-mono">
                          <Network className="size-3.5 text-violet-500" />
                          :{svc.port}
                        </span>
                      </div>
                    </div>
                  </div>
                </CardHeader>

                <CardContent className="flex flex-1 flex-col justify-between gap-3 pt-0 text-xs">
                  <div className="grid gap-2.5">
                    {/* 对外直连地址与平台反代 */}
                    <div className="grid gap-1.5 rounded-md border bg-muted/25 p-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <Badge variant="outline" className="h-5 shrink-0 border-emerald-500/40 text-[10px] text-emerald-700 dark:text-emerald-400">
                            直连 API
                          </Badge>
                          <code className="truncate font-mono text-[11px] text-foreground">
                            {directUrl}/predict
                          </code>
                        </div>
                        <Button
                          size="xs"
                          variant="ghost"
                          className="h-6 shrink-0 px-1.5"
                          onClick={() => {
                            void copyText(`${directUrl}/predict`)
                            toast.success("已复制对外直连 API 地址")
                          }}
                        >
                          <Copy className="size-3" />
                        </Button>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                        <span>平台代理：{svc.proxy_path}/predict</span>
                        {svc.auth_enabled && (
                          <Badge variant="outline" className="h-4 gap-1 px-1.5 text-[10px]">
                            <KeyRound className="size-2.5" />
                            API Key 鉴权
                          </Badge>
                        )}
                        {svc.auto_start && (
                          <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
                            重启自启
                          </Badge>
                        )}
                        {svc.idle_timeout_minutes > 0 && (
                          <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
                            空闲 {svc.idle_timeout_minutes}m 自动停
                          </Badge>
                        )}
                      </div>
                    </div>

                    {/* 统计指标与 OK 记忆库 */}
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-muted-foreground">
                      <span className="tabular-nums">
                        调用 <strong className="text-foreground">{formatNumber(svc.requests_total)}</strong> 次
                      </span>
                      <span className="tabular-nums">
                        平均延迟{" "}
                        <strong className="text-foreground">
                          {svc.avg_latency_ms > 0 ? `${Math.round(svc.avg_latency_ms)} ms` : "—"}
                        </strong>
                      </span>
                      {(svc.model === "dinov2" ||
                        svc.model === "dinov3" ||
                        svc.model === "anomalib" ||
                        svc.model === "musc") && (
                        <span className="inline-flex items-center gap-1">
                          <Database className="size-3.5" />
                          {svc.model === "musc" ? "参考样本库：" : "OK 记忆库："}
                          <strong className="text-foreground">
                            {svc.memory_bank_size > 0
                              ? `${svc.memory_bank_size} 张${svc.ok_dataset_name ? ` (${svc.ok_dataset_name})` : ""}`
                              : svc.model === "musc"
                                ? "零 OK 模式（可选上传参考图）"
                                : "未加载（待调用 /memory-bank）"}
                          </strong>
                        </span>
                      )}
                      {svc.last_request_at && (
                        <span className="ml-auto text-[11px]">
                          最近调用 {formatDateTime(svc.last_request_at)}
                        </span>
                      )}
                    </div>

                    {/* 错误诊断条 */}
                    {svc.error && (
                      <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-[11px] text-destructive">
                        <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                        <span className="line-clamp-2">{svc.error}</span>
                      </div>
                    )}
                  </div>

                  {/* 操作按钮栏 */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {isActive ? (
                        <>
                          <Button
                            size="xs"
                            variant="outline"
                            disabled={isBusy}
                            onClick={() =>
                              void runAction(
                                svc,
                                () => stopModelService(svc.id),
                                `已向节点发送停止指令：${svc.name}`
                              )
                            }
                          >
                            <Square className="size-3" />
                            停止
                          </Button>
                          <Button
                            size="xs"
                            variant="ghost"
                            disabled={isBusy}
                            onClick={() =>
                              void runAction(
                                svc,
                                () => restartModelService(svc.id),
                                `已触发重载：${svc.name}`
                              )
                            }
                          >
                            <RotateCw className="size-3" />
                            重启
                          </Button>
                        </>
                      ) : (
                        <Button
                          size="xs"
                          disabled={isBusy}
                          onClick={() =>
                            void runAction(
                              svc,
                              () => startModelService(svc.id),
                              `已下发启动指令：${svc.name}`
                            )
                          }
                        >
                          <Play className="size-3" />
                          启动
                        </Button>
                      )}

                      <Button
                        size="xs"
                        variant="ghost"
                        onClick={() => {
                          setEditing(svc)
                          setDeployOpen(true)
                        }}
                      >
                        <Pencil className="size-3" />
                        编辑
                      </Button>

                      {(svc.log_tail || svc.error_detail) && (
                        <Button
                          size="xs"
                          variant="ghost"
                          onClick={() => setLogTarget(svc)}
                        >
                          <FileText className="size-3" />
                          日志
                        </Button>
                      )}

                      <Button
                        size="xs"
                        variant="ghost"
                        className="text-destructive hover:text-destructive"
                        disabled={isBusy}
                        onClick={() =>
                          void runAction(
                            svc,
                            () => deleteModelService(svc.id),
                            `已删除模型服务「${svc.name}」`
                          )
                        }
                      >
                        <Trash2 className="size-3" />
                      </Button>
                    </div>

                    <Button
                      size="xs"
                      variant={svc.status === "running" ? "default" : "outline"}
                      onClick={() => setApiTarget(svc)}
                    >
                      <Code2 className="size-3.5" />
                      API 示例与联调
                    </Button>
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

      {/* 部署 / 编辑弹窗 */}
      <DeployServiceDialog
        open={effectiveDeployOpen}
        onOpenChange={handleDeployOpenChange}
        models={models}
        initialModel={deployModelRequest ?? undefined}
        editing={editing}
      />

      {/* API 示例与在线联调弹窗 */}
      <ServiceApiDialog
        service={apiTarget}
        onOpenChange={(open) => {
          if (!open) setApiTarget(null)
        }}
      />

      {/* 诊断日志查看弹窗 */}
      <Dialog
        open={Boolean(logTarget)}
        onOpenChange={(open) => {
          if (!open) setLogTarget(null)
        }}
      >
        <DialogContent className="sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>服务诊断日志 · {logTarget?.name}</DialogTitle>
            <DialogDescription>
              节点 {logTarget?.node_name} · {logTarget?.actual_device || logTarget?.device} · 端口{" "}
              {logTarget?.port}（崩溃重试 {logTarget?.restart_count ?? 0} 次）
            </DialogDescription>
          </DialogHeader>
          <pre className="max-h-96 overflow-auto rounded-lg bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-100 whitespace-pre-wrap">
            {logTarget?.error_detail || logTarget?.log_tail || logTarget?.error || "暂无日志输出"}
          </pre>
        </DialogContent>
      </Dialog>
    </div>
  )
}
