import { useMemo, useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gpu,
  KeyRound,
  Network,
  RotateCw,
  Server,
  Sparkles,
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
import { Progress } from "@/components/ui/progress"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { datasetsQuery } from "@/features/datasets/api"
import {
  createModelService,
  MODEL_LABELS,
  prelabelKeys,
  prelabelServeNodesQuery,
  updateModelService,
  type ModelService,
  type ModelStatus,
  type PrelabelModelKey,
  type ServeNodeSummary,
} from "@/features/prelabel/api"
import { ModelParamsEditor } from "@/features/prelabel/components/model-params-editor"
import { copyText } from "@/lib/clipboard"
import { formatBytes } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = {
  open: boolean
  onOpenChange: (open: boolean) => void
  models: ModelStatus[]
  initialModel?: PrelabelModelKey
  editing?: ModelService | null
  onSaved?: (svc: ModelService) => void
}

const LOW_FREE_VRAM_BYTES = 4 * 1024 ** 3

const IDLE_PRESETS = [
  { label: "永久常驻（不自动卸载）", value: 0 },
  { label: "30 分钟无请求自动停止", value: 30 },
  { label: "60 分钟无请求自动停止", value: 60 },
  { label: "2 小时无请求自动停止", value: 120 },
  { label: "6 小时无请求自动停止", value: 360 },
]

function pickBestDeviceForNode(node: ServeNodeSummary): string {
  if (node.gpus.length === 0) return "cpu"
  const best = [...node.gpus].sort((a, b) => {
    if (a.services.length !== b.services.length) {
      return a.services.length - b.services.length
    }
    return (b.memory_free_bytes ?? 0) - (a.memory_free_bytes ?? 0)
  })[0]
  return `cuda:${best.index}`
}

export function DeployServiceDialog({
  open,
  onOpenChange,
  models,
  initialModel,
  editing,
  onSaved,
}: Props) {
  const qc = useQueryClient()
  const localModels = useMemo(
    () => models.filter((m) => m.execution === "trainer" && m.key !== "opencv"),
    [models]
  )
  const nodesQ = useQuery({ ...prelabelServeNodesQuery(), enabled: open })
  const dsQ = useQuery({ ...datasetsQuery(), enabled: open })

  const nodes = useMemo(() => nodesQ.data?.items ?? [], [nodesQ.data])
  const datasets = dsQ.data?.items ?? []

  const [modelKey, setModelKey] = useState<PrelabelModelKey>("groundingdino")
  const [name, setName] = useState("")
  const [nodeId, setNodeId] = useState<number>(0)
  const [device, setDevice] = useState("cuda:0")
  const [port, setPort] = useState<string>("18100")
  const [okDatasetId, setOkDatasetId] = useState<string>("none")
  const [params, setParams] = useState<Record<string, unknown>>({})
  const [authEnabled, setAuthEnabled] = useState(false)
  const [apiKey, setApiKey] = useState("")
  const [autoStart, setAutoStart] = useState(true)
  const [idleMinutes, setIdleMinutes] = useState<number>(0)
  const [saving, setSaving] = useState(false)

  const applyNodeDefaults = (node: ServeNodeSummary) => {
    setNodeId(node.id)
    setPort(String(node.suggested_port || node.serve_port_min || 18100))
    setDevice(pickBestDeviceForNode(node))
  }

  const sessionKey = open
    ? editing
      ? `edit:${editing.id}:${editing.config_version}`
      : `create:${initialModel ?? ""}`
    : "closed"
  const [prevSessionKey, setPrevSessionKey] = useState<string>("closed")

  if (prevSessionKey !== sessionKey) {
    setPrevSessionKey(sessionKey)
    if (open) {
      if (editing) {
        setModelKey(editing.model)
        setName(editing.name)
        setNodeId(editing.node_id)
        setDevice(editing.device || "cuda:0")
        setPort(String(editing.port))
        setOkDatasetId(editing.ok_dataset_id ? String(editing.ok_dataset_id) : "none")
        setParams({ ...(editing.default_params ?? {}) })
        setAuthEnabled(editing.auth_enabled)
        setApiKey("")
        setAutoStart(editing.auto_start)
        setIdleMinutes(editing.idle_timeout_minutes ?? 0)
      } else {
        const preferredModel =
          (initialModel && localModels.find((m) => m.key === initialModel)?.key) ||
          localModels.find((m) => m.weights_ready)?.key ||
          localModels[0]?.key ||
          "groundingdino"
        const spec = localModels.find((m) => m.key === preferredModel)
        setModelKey(preferredModel)
        setName("")
        setNodeId(0)
        setOkDatasetId("none")
        setParams({ ...(spec?.default_params ?? {}) })
        setAuthEnabled(false)
        setApiKey("")
        setAutoStart(true)
        setIdleMinutes(0)
      }
    }
  }

  // Auto-select first online node & best GPU + suggested port when nodes arrive in create mode.
  if (open && !editing && nodes.length > 0 && (nodeId === 0 || !nodes.some((n) => n.id === nodeId))) {
    const first =
      nodes.find((n) => n.online && n.gpus.length > 0) ??
      nodes.find((n) => n.online) ??
      nodes[0]
    if (first) {
      setNodeId(first.id)
      setPort(String(first.suggested_port || first.serve_port_min || 18100))
      setDevice(pickBestDeviceForNode(first))
    }
  }

  const selectedModel = localModels.find((m) => m.key === modelKey)
  const selectedNode = nodes.find((n) => n.id === nodeId) ?? null
  const needsOK = Boolean(selectedModel?.needs_ok_samples)

  const handleModelChange = (next: PrelabelModelKey) => {
    setModelKey(next)
    const spec = localModels.find((m) => m.key === next)
    setParams({ ...(spec?.default_params ?? {}) })
    if (!spec?.needs_ok_samples) {
      setOkDatasetId("none")
    }
  }

  const parsedPort = Number(port)
  const portValid = Number.isInteger(parsedPort) && parsedPort >= 1024 && parsedPort <= 65535
  const portConflict = Boolean(
    selectedNode &&
      portValid &&
      selectedNode.used_ports.includes(parsedPort) &&
      (!editing || editing.port !== parsedPort || editing.node_id !== selectedNode.id)
  )
  const portOutsideDockerRange = Boolean(
    selectedNode?.in_container &&
      portValid &&
      (parsedPort < selectedNode.serve_port_min || parsedPort > selectedNode.serve_port_max)
  )

  const nodeCap = selectedNode?.capabilities?.[modelKey]
  const weightsAvailable = Boolean(selectedModel?.weights_ready || nodeCap?.weights_ready)
  const runtimeMissing = Boolean(nodeCap && !nodeCap.runtime_ready)

  const handleSubmit = async () => {
    if (!selectedNode) {
      toast.error("请选择部署的目标训练节点")
      return
    }
    if (!portValid) {
      toast.error("请输入有效的端口号（1024–65535）")
      return
    }
    if (portConflict) {
      toast.error(`节点「${selectedNode.name}」的端口 ${parsedPort} 已被占用，请更换端口`)
      return
    }
    setSaving(true)
    try {
      let saved: ModelService
      if (editing) {
        saved = await updateModelService(editing.id, {
          name: name.trim() || undefined,
          device,
          port: parsedPort,
          auto_start: autoStart,
          idle_timeout_minutes: idleMinutes,
          default_params: params,
          ok_dataset_id: needsOK
            ? okDatasetId === "none"
              ? 0
              : Number(okDatasetId)
            : 0,
          auth_enabled: authEnabled,
          ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        })
        toast.success(`已更新模型服务「${saved.name}」，节点将自动重载生效`)
      } else {
        saved = await createModelService({
          name: name.trim() || undefined,
          model: modelKey,
          node_id: selectedNode.id,
          device,
          port: parsedPort,
          auto_start: autoStart,
          start_immediately: true,
          idle_timeout_minutes: idleMinutes,
          default_params: params,
          ok_dataset_id:
            needsOK && okDatasetId !== "none" ? Number(okDatasetId) : null,
          auth_enabled: authEnabled,
          ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        })
        if (saved.auth_enabled && saved.api_key) {
          void copyText(saved.api_key)
          toast.success(
            `已下发部署「${saved.name}」至 ${selectedNode.name} (${device} · :${saved.port})，API Key 已复制到剪贴板`
          )
        } else {
          toast.success(
            `已下发部署「${saved.name}」至 ${selectedNode.name} (${device} · :${saved.port})`
          )
        }
      }
      void qc.invalidateQueries({ queryKey: prelabelKeys.all })
      onSaved?.(saved)
      onOpenChange(false)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "保存部署配置失败")
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] overflow-x-hidden overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Sparkles className="size-4 text-primary" />
            {editing ? `编辑模型服务 · ${editing.name}` : "部署预标注模型为常驻 API 服务"}
          </DialogTitle>
          <DialogDescription>
            将已下载好的预标注模型常驻运行在指定训练节点的指定显卡（或 CPU）上，并对外开放独立 HTTP 端口直接进行 API 调用。
          </DialogDescription>
        </DialogHeader>

        <div className="grid min-w-0 gap-5 py-2">
          {/* 1. 模型与实例名称 */}
          <div className="grid min-w-0 gap-3 sm:grid-cols-2">
            <div className="grid min-w-0 gap-1.5">
              <Label>预标注模型</Label>
              <Select
                value={modelKey}
                disabled={Boolean(editing)}
                onValueChange={(v) => handleModelChange(v as PrelabelModelKey)}
              >
                <SelectTrigger className="w-full min-w-0">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {localModels.map((m) => (
                    <SelectItem key={m.key} value={m.key}>
                      <span className="inline-flex items-center gap-2">
                        <span>{m.name}</span>
                        <span className="text-[11px] text-muted-foreground">
                          {m.weights_ready ? "· 权重就绪" : "· 缺权重"}
                        </span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="grid min-w-0 gap-1.5">
              <Label>服务名称（可选）</Label>
              <Input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder={`默认：${modelKey} · ${device} :${port || "18100"}`}
              />
            </div>
          </div>

          {!weightsAvailable && (
            <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-300">
              <AlertTriangle className="mt-0.5 size-4 shrink-0" />
              <span>
                模型「{selectedModel?.name ?? modelKey}」的权重尚未就绪，请先前往「模型权重配置」页签完成下载或上传后再部署。
              </span>
            </div>
          )}

          {/* 2. 选择目标训练节点 */}
          <div className="grid min-w-0 gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Label className="flex items-center gap-1.5">
                <Server className="size-3.5 text-primary" />
                目标训练节点
              </Label>
              {selectedNode && (
                <span className="text-[11px] text-muted-foreground">
                  推荐开放端口段：{selectedNode.serve_port_min}–{selectedNode.serve_port_max}
                </span>
              )}
            </div>

            {nodes.length === 0 ? (
              <div className="rounded-md border border-dashed p-4 text-center text-xs text-muted-foreground">
                当前还没有已注册的训练节点，请先在「计算资源」页面接入训练节点。
              </div>
            ) : (
              <div className="grid min-w-0 gap-2 sm:grid-cols-2">
                {nodes.map((n) => {
                  const selected = n.id === nodeId
                  const disabled = Boolean(editing && editing.node_id !== n.id)
                  return (
                    <button
                      key={n.id}
                      type="button"
                      disabled={disabled}
                      onClick={() => applyNodeDefaults(n)}
                      className={cn(
                        "flex min-w-0 flex-col gap-1.5 rounded-lg border p-3 text-left transition",
                        selected
                          ? "border-primary bg-primary/5 ring-1 ring-primary/40"
                          : "hover:border-primary/40",
                        disabled && "cursor-not-allowed opacity-60"
                      )}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-sm font-medium">{n.name}</span>
                        <Badge
                          variant="outline"
                          className={cn(
                            "text-[10px]",
                            n.online
                              ? "border-emerald-500/40 text-emerald-700 dark:text-emerald-400"
                              : "text-muted-foreground"
                          )}
                        >
                          <span
                            className={cn(
                              "mr-1 inline-block size-1.5 rounded-full",
                              n.online ? "bg-emerald-500" : "bg-muted-foreground/50"
                            )}
                          />
                          {n.online ? "在线" : "离线"}
                        </Badge>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                        <span>{n.address || n.hostname}</span>
                        <span>·</span>
                        <span>{n.gpus.length > 0 ? `${n.gpus.length} 张 GPU` : "仅 CPU"}</span>
                        {n.in_container && <Badge variant="secondary" className="h-4 px-1 text-[10px]">Docker</Badge>}
                      </div>
                    </button>
                  )
                })}
              </div>
            )}

            {runtimeMissing && (
              <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                <span>
                  该节点缺少 {MODEL_LABELS[modelKey]} 运行环境：{nodeCap?.reason || "请检查节点虚拟环境"}
                </span>
              </div>
            )}
          </div>

          {/* 3. 选择具体 GPU 卡 / CPU */}
          {selectedNode && (
            <div className="grid gap-2">
              <Label className="flex items-center gap-1.5">
                <Gpu className="size-3.5 text-primary" />
                选择运行显卡 / 设备
              </Label>
              <div className="grid gap-2">
                {selectedNode.gpus.map((gpu) => {
                  const devKey = `cuda:${gpu.index}`
                  const isSel = device === devKey
                  const total = gpu.memory_total_bytes ?? 0
                  const used = gpu.memory_used_bytes ?? 0
                  const free = gpu.memory_free_bytes ?? Math.max(0, total - used)
                  const usedPct = total > 0 ? Math.min(100, Math.round((used / total) * 100)) : 0
                  const lowVram = total > 0 && free < LOW_FREE_VRAM_BYTES
                  return (
                    <button
                      key={gpu.index}
                      type="button"
                      onClick={() => setDevice(devKey)}
                      className={cn(
                        "grid gap-2 rounded-lg border p-3 text-left transition",
                        isSel
                          ? "border-primary bg-primary/5 ring-1 ring-primary/40"
                          : "hover:border-primary/40"
                      )}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Badge variant={isSel ? "default" : "secondary"} className="font-mono text-[11px]">
                            GPU {gpu.index} ({devKey})
                          </Badge>
                          <span className="text-xs font-medium">{gpu.name}</span>
                        </div>
                        <div className="flex items-center gap-2 text-[11px] tabular-nums text-muted-foreground">
                          {gpu.utilization_percent != null && (
                            <span>算力 {Math.round(gpu.utilization_percent)}%</span>
                          )}
                          {gpu.temperature_c != null && (
                            <span>{Math.round(gpu.temperature_c)}°C</span>
                          )}
                          {total > 0 && (
                            <span className={cn(lowVram && "font-medium text-amber-600 dark:text-amber-400")}>
                              剩余 {formatBytes(free)} / {formatBytes(total)}
                            </span>
                          )}
                        </div>
                      </div>

                      {total > 0 && <Progress value={usedPct} className="h-1.5" />}

                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {gpu.services.length > 0 ? (
                            <>
                              <span className="text-muted-foreground">已部署：</span>
                              {gpu.services.map((s) => (
                                <Badge key={s.id} variant="outline" className="h-5 text-[10px]">
                                  {MODEL_LABELS[s.model]} :{s.port}
                                  {s.status === "running" ? " · 运行中" : ` · ${s.status}`}
                                </Badge>
                              ))}
                            </>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                              <CheckCircle2 className="size-3" />
                              暂无常驻模型服务，显存空闲
                            </span>
                          )}
                        </div>
                        {lowVram && (
                          <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400">
                            <AlertTriangle className="size-3" />
                            剩余显存偏低，注意防 OOM
                          </span>
                        )}
                      </div>
                    </button>
                  )
                })}

                {/* CPU 选项 */}
                <button
                  type="button"
                  onClick={() => setDevice("cpu")}
                  className={cn(
                    "flex items-center justify-between rounded-lg border px-3 py-2.5 text-left transition",
                    device === "cpu"
                      ? "border-primary bg-primary/5 ring-1 ring-primary/40"
                      : "hover:border-primary/40"
                  )}
                >
                  <div className="flex items-center gap-2">
                    <Cpu className="size-4 text-muted-foreground" />
                    <span className="text-xs font-medium">CPU 模式</span>
                    <span className="text-[11px] text-muted-foreground">
                      不占用显存，适合无 GPU 节点或轻量验证
                    </span>
                  </div>
                  {selectedNode.cpu_services.length > 0 && (
                    <Badge variant="outline" className="text-[10px]">
                      已部署 {selectedNode.cpu_services.length} 个
                    </Badge>
                  )}
                </button>
              </div>
            </div>
          )}

          {/* 4. 对外开放端口 */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label className="flex items-center gap-1.5">
                <Network className="size-3.5 text-primary" />
                对外开放端口
              </Label>
              <div className="flex gap-2">
                <Input
                  type="number"
                  min={1024}
                  max={65535}
                  value={port}
                  onChange={(e) => setPort(e.target.value)}
                  className="font-mono"
                />
                {selectedNode && (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => setPort(String(selectedNode.suggested_port))}
                  >
                    <RotateCw className="size-3.5" />
                    推荐
                  </Button>
                )}
              </div>
              {portConflict && (
                <p className="text-[11px] text-destructive">
                  端口 {parsedPort} 已被该节点其他模型服务占用
                </p>
              )}
              {portOutsideDockerRange && (
                <p className="text-[11px] text-amber-600 dark:text-amber-400">
                  该节点运行在 Docker 容器内，仅预映射端口段 {selectedNode?.serve_port_min}–
                  {selectedNode?.serve_port_max}；超出范围将只能经平台反代访问。
                </p>
              )}
            </div>

            <div className="grid min-w-0 gap-1.5">
              <Label>空闲自动停止策略</Label>
              <Select
                value={String(idleMinutes)}
                onValueChange={(v) => setIdleMinutes(Number(v))}
              >
                <SelectTrigger className="w-full min-w-0">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {IDLE_PRESETS.map((p) => (
                    <SelectItem key={p.value} value={String(p.value)}>
                      {p.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {/* 5. DINOv2 / Anomalib 专属 OK 样本记忆库绑定 */}
          {needsOK && (
            <div className="grid min-w-0 gap-1.5 rounded-lg border bg-muted/20 p-3">
              <Label>预绑定 OK 正样本数据集（可选）</Label>
              <Select value={okDatasetId} onValueChange={setOkDatasetId}>
                <SelectTrigger className="w-full min-w-0 overflow-hidden [&>span]:truncate">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">
                    暂不绑定（启动后可通过 POST /memory-bank 或请求体动态传入 OK 图）
                  </SelectItem>
                  {datasets.map((d) => (
                    <SelectItem key={d.id} value={String(d.id)}>
                      {d.name}（{d.image_count} 张图片）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-[11px] text-muted-foreground">
                预绑定后服务启动时即构建特征记忆库常驻显存，外部调用 <code className="font-mono">/predict</code>{" "}
                只需传待检图即可秒级出框；运行期间仍可随时通过 <code className="font-mono">POST /memory-bank</code> 热更新。
              </p>
            </div>
          )}

          {/* 6. 默认推理参数 */}
          <div className="grid gap-2 rounded-lg border p-3">
            <div className="text-xs font-medium">默认推理参数（调用方每次请求仍可按需覆盖）</div>
            <ModelParamsEditor
              model={modelKey}
              params={params}
              onChange={setParams}
              vlmPresets={[]}
            />
          </div>

          {/* 7. 鉴权与自启选项 */}
          <div className="grid gap-3 rounded-lg border bg-muted/20 p-3">
            <div className="flex items-center justify-between gap-4">
              <div className="grid gap-0.5">
                <Label className="flex items-center gap-1.5 text-xs">
                  <KeyRound className="size-3.5 text-primary" />
                  启用 API Key 鉴权（Bearer / X-API-Key）
                </Label>
                <span className="text-[11px] text-muted-foreground">
                  默认关闭以方便内网直接调用；开启后留空将自动生成随机密钥
                </span>
              </div>
              <Switch checked={authEnabled} onCheckedChange={setAuthEnabled} />
            </div>

            {authEnabled && (
              <div className="grid gap-1.5">
                <Label className="text-xs">
                  {editing?.has_api_key ? "新 API Key（留空保持当前密钥不变）" : "自定义 API Key（留空自动生成）"}
                </Label>
                <Input
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="留空则自动生成 tm_pl_..."
                  className="font-mono text-xs"
                />
              </div>
            )}

            <div className="flex items-center justify-between gap-4 border-t pt-3">
              <div className="grid gap-0.5">
                <Label className="text-xs">节点重启 / 重连后自动恢复</Label>
                <span className="text-[11px] text-muted-foreground">
                  开启后当训练节点重启重连时自动重新加载模型并恢复开放端口
                </span>
              </div>
              <Switch checked={autoStart} onCheckedChange={setAutoStart} />
            </div>
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            取消
          </Button>
          <Button
            disabled={saving || !selectedNode || !portValid || portConflict || !weightsAvailable || runtimeMissing}
            onClick={() => void handleSubmit()}
          >
            {saving ? "提交中…" : editing ? "保存并重载服务" : "部署并启动服务"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
