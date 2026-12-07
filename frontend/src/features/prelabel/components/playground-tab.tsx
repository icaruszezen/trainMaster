import { useEffect, useMemo, useRef, useState } from "react"
import { useNavigate } from "react-router"
import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import {
  ArrowRight,
  Check,
  Cpu,
  Flame,
  Layers,
  Maximize2,
  Play,
  Radio,
  Sparkles,
  Star,
  Trash2,
  Zap,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import {
  datasetsQuery,
  fileUrl,
  imagesQuery,
  type ImageFilters,
} from "@/features/datasets/api"
import { flattenImagePages, loadMoreImages } from "@/features/datasets/images"
import { modelsQuery } from "@/features/models/api"
import {
  getPrelabelInvocation,
  invokePrelabelModel,
  MODEL_LABELS,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  type Invocation,
  type InvokeInput,
  type ModelStatus,
  type PrelabelBox,
  type PrelabelModelKey,
  type VLMPreset,
} from "@/features/prelabel/api"
import {
  AnomalyScoreBadge,
  DEFAULT_HEATMAP_OPACITY,
  HeatmapControlBar,
  type HeatmapViewMode,
} from "@/features/prelabel/components/heatmap-controls"
import { ModelParamsEditor } from "@/features/prelabel/components/model-params-editor"
import { DEFAULT_OPENCV_STARTER_CODE } from "@/features/prelabel/components/opencv-templates"
import { PrelabelCanvas } from "@/features/prelabel/components/prelabel-canvas"
import { PrelabelImageLightbox } from "@/features/prelabel/components/prelabel-image-lightbox"
import { PrelabelImagePickerGrid } from "@/features/prelabel/components/prelabel-image-picker-grid"
import { projectResultToOriginalSpace } from "@/features/prelabel/coord-transform"
import { NEW_PRELABEL_JOB_PATH } from "@/features/prelabel/paths"
import {
  modelProducesHeatmaps,
  stepNeedsInputBoxes,
  stepNeedsOKSamples,
} from "@/features/prelabel/preset-helpers"
import { formatBytes, formatNumber } from "@/lib/format"

const ALL_IMAGES: ImageFilters = { status: "all", label: "", q: "" }

type Props = {
  models: ModelStatus[]
  vlmPresets: VLMPreset[]
  initialModel?: PrelabelModelKey
}

export function PlaygroundTab({ models, vlmPresets, initialModel = "groundingdino" }: Props) {
  const navigate = useNavigate()
  const [prevInitialModel, setPrevInitialModel] = useState(initialModel)
  const [selectedModel, setSelectedModel] = useState<PrelabelModelKey>(initialModel)
  const currentSpec = useMemo(
    () => models.find((m) => m.key === selectedModel) ?? models[0],
    [models, selectedModel]
  )
  const [hydratedSpecKey, setHydratedSpecKey] = useState<string>(
    () => currentSpec?.key ?? ""
  )
  const [params, setParams] = useState<Record<string, unknown>>(
    () => ({ ...(currentSpec?.default_params ?? {}) })
  )
  const [executionTarget, setExecutionTarget] = useState<string>("auto")
  const [datasetId, setDatasetId] = useState<number | null>(null)
  const [imageId, setImageId] = useState<number | null>(null)
  const [okDatasetId, setOkDatasetId] = useState<number | null>(null)
  const [refImageId, setRefImageId] = useState<number | null>(null)
  const [manualBoxes, setManualBoxes] = useState<PrelabelBox[]>([])
  const [running, setRunning] = useState(false)
  const [invocation, setInvocation] = useState<Invocation | null>(null)
  const [heatmapMode, setHeatmapMode] = useState<HeatmapViewMode>("overlay")
  const [heatmapOpacity, setHeatmapOpacity] = useState(DEFAULT_HEATMAP_OPACITY)
  const [showMask, setShowMask] = useState(true)
  const [showOutputImage, setShowOutputImage] = useState(true)
  const [showRejected, setShowRejected] = useState(true)
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null)

  if (prevInitialModel !== initialModel) {
    setPrevInitialModel(initialModel)
    setSelectedModel(initialModel)
    const spec = models.find((m) => m.key === initialModel)
    setHydratedSpecKey(spec?.key ?? "")
    setParams({ ...(spec?.default_params ?? {}) })
    setExecutionTarget("auto")
    setInvocation(null)
  } else if (
    currentSpec &&
    currentSpec.key === selectedModel &&
    hydratedSpecKey !== currentSpec.key
  ) {
    setHydratedSpecKey(currentSpec.key)
    if (Object.keys(params).length === 0) {
      setParams({ ...(currentSpec.default_params ?? {}) })
    }
  }

  const dsQuery = useQuery(datasetsQuery())
  const servicesQ = useQuery(prelabelServicesQuery())
  const serveNodesQ = useQuery(prelabelServeNodesQuery())

  const datasets = dsQuery.data?.items ?? []
  const services = useMemo(() => servicesQ.data?.items ?? [], [servicesQ.data])
  const serveNodes = useMemo(() => serveNodesQ.data?.items ?? [], [serveNodesQ.data])
  const activeDatasetId = datasetId ?? datasets[0]?.id ?? null

  const matchingRunningServices = useMemo(
    () =>
      selectedModel === "opencv"
        ? []
        : services.filter((s) => s.model === selectedModel && s.status === "running"),
    [services, selectedModel]
  )
  const onlineNodes = useMemo(
    () => serveNodes.filter((n) => n.online),
    [serveNodes]
  )
  const warehouseModelsQ = useQuery({
    ...modelsQuery(),
    enabled: selectedModel === "yolo",
  })
  const warehouseModels = useMemo(
    () => warehouseModelsQ.data?.items ?? [],
    [warehouseModelsQ.data]
  )

  const needsOKNow = stepNeedsOKSamples(selectedModel, params)
  const needsBoxesNow = stepNeedsInputBoxes(selectedModel, params)
  const canDrawBoxes =
    selectedModel === "sam2" ||
    selectedModel === "sam3" ||
    selectedModel === "vlm" ||
    selectedModel === "opencv" ||
    (selectedModel === "yoloe26" &&
      String(params.prompt_mode ?? "text").toLowerCase() === "visual")

  const effectiveService = useMemo(() => {
    if (currentSpec?.execution === "server" || selectedModel === "opencv") return null
    if (executionTarget.startsWith("service:")) {
      const id = Number(executionTarget.slice("service:".length))
      return matchingRunningServices.find((s) => s.id === id) ?? null
    }
    if (executionTarget === "auto") {
      if (needsOKNow && !okDatasetId) {
        return matchingRunningServices.find((s) => s.memory_bank_size > 0) ?? null
      }
      return matchingRunningServices[0] ?? null
    }
    return null
  }, [
    currentSpec?.execution,
    selectedModel,
    needsOKNow,
    executionTarget,
    matchingRunningServices,
    okDatasetId,
  ])

  const serviceHasMemoryBank = Boolean(
    effectiveService && effectiveService.memory_bank_size > 0
  )

  const imgsQuery = useInfiniteQuery({
    ...imagesQuery(activeDatasetId ?? 0, ALL_IMAGES),
    enabled: Boolean(activeDatasetId),
  })
  const images = useMemo(
    () => flattenImagePages(imgsQuery.data?.pages),
    [imgsQuery.data]
  )
  const imagesTotal = imgsQuery.data?.pages[0]?.total ?? images.length
  const activeImage =
    images.find((i) => i.id === imageId) ?? images[0] ?? null
  const activeImageIndex = activeImage
    ? images.findIndex((i) => i.id === activeImage.id)
    : -1
  const effectiveLightboxIndex =
    lightboxIndex !== null && lightboxIndex < images.length
      ? lightboxIndex
      : null

  const pollRunIdRef = useRef(0)
  useEffect(() => {
    return () => {
      pollRunIdRef.current += 1
    }
  }, [])

  const handleModelChange = (next: PrelabelModelKey) => {
    pollRunIdRef.current += 1
    setRunning(false)
    setSelectedModel(next)
    const spec = models.find((m) => m.key === next)
    setHydratedSpecKey(spec?.key ?? "")
    setParams({ ...(spec?.default_params ?? {}) })
    setExecutionTarget("auto")
    setInvocation(null)
  }

  const handleRun = async () => {
    if (!activeDatasetId || !activeImage) {
      toast.error("请先选择测试数据集与图片")
      return
    }
    if (selectedModel === "yolo" && !(Number(params.model_id ?? 0) > 0)) {
      toast.error("请先在左侧参数区选择一个模型仓库 YOLO 权重")
      return
    }
    if (needsOKNow && !okDatasetId && !serviceHasMemoryBank) {
      toast.error("当前模式需要选择一个 OK 正样本数据集，或选择已预置记忆库的常驻服务")
      return
    }
    if (needsBoxesNow && manualBoxes.length === 0) {
      toast.error(
        selectedModel === "yoloe26"
          ? "请先在右侧图片上拖动画出至少一个视觉示例框"
          : "请先在右侧图片上拖动画出至少一个候选框"
      )
      return
    }
    const effectiveParams =
      selectedModel === "opencv" && params.code === undefined
        ? { ...params, code: DEFAULT_OPENCV_STARTER_CODE }
        : params
    const runId = ++pollRunIdRef.current
    setRunning(true)
    setInvocation(null)
    try {
      let routing: Pick<InvokeInput, "service_id" | "prefer_service" | "node_id" | "device"> = {}
      if (currentSpec?.execution !== "server") {
        if (selectedModel !== "opencv" && executionTarget.startsWith("service:")) {
          routing = { service_id: Number(executionTarget.slice("service:".length)) }
        } else if (executionTarget.startsWith("node:")) {
          const rest = executionTarget.slice("node:".length)
          const sep = rest.indexOf(":")
          const nodeId = Number(rest.slice(0, sep))
          const device = rest.slice(sep + 1)
          routing = { prefer_service: false, node_id: nodeId, device }
        } else {
          routing = { prefer_service: selectedModel !== "opencv" }
        }
      }

      const timeoutSec =
        selectedModel === "opencv"
          ? Math.max(
              1,
              Math.min(120, Number(effectiveParams.timeout_seconds ?? 30) || 30)
            )
          : 30
      const waitSeconds = Math.min(60, Math.max(30, timeoutSec + 10))
      const maxPolls = Math.max(30, Math.ceil((timeoutSec + 30) / 1.5))

      let inv = await invokePrelabelModel(selectedModel, {
        dataset_id: activeDatasetId,
        image_id: activeImage.id,
        ...(okDatasetId ? { ok_dataset_id: okDatasetId } : {}),
        ...(refImageId ? { reference_image_id: refImageId } : {}),
        ...(manualBoxes.length > 0 ? { boxes: manualBoxes } : {}),
        params: effectiveParams,
        wait_seconds: waitSeconds,
        ...routing,
      })
      if (pollRunIdRef.current !== runId) return
      setInvocation(inv)
      // Poll briefly if queued/running on GPU trainer node.
      for (
        let i = 0;
        i < maxPolls && (inv.status === "queued" || inv.status === "running");
        i++
      ) {
        await new Promise((r) => setTimeout(r, 1500))
        if (pollRunIdRef.current !== runId) return
        inv = await getPrelabelInvocation(inv.id)
        if (pollRunIdRef.current !== runId) return
        setInvocation(inv)
      }
      if (inv.status === "succeeded") {
        toast.success(`${MODEL_LABELS[selectedModel]} 单图调用完成`)
      } else if (inv.status === "failed") {
        toast.error(inv.error || "单图调用失败")
      }
    } catch (err) {
      if (pollRunIdRef.current !== runId) return
      toast.error(err instanceof Error ? err.message : "调用失败")
    } finally {
      if (pollRunIdRef.current === runId) {
        setRunning(false)
      }
    }
  }

  const heatmapUrl = invocation?.result?.heatmap_b64
    ? `data:image/png;base64,${invocation.result.heatmap_b64}`
    : null
  const maskUrl = invocation?.result?.mask_overlay_b64
    ? `data:image/png;base64,${invocation.result.mask_overlay_b64}`
    : null
  const outputImageUrl = invocation?.result?.output_image_b64
    ? `data:image/png;base64,${invocation.result.output_image_b64}`
    : null
  const showingOutputImage = Boolean(showOutputImage && outputImageUrl)
  const originalProjection = useMemo(
    () =>
      projectResultToOriginalSpace(
        invocation?.status === "succeeded" ? invocation.result : null,
        { width: activeImage?.width, height: activeImage?.height }
      ),
    [invocation, activeImage?.width, activeImage?.height]
  )
  const displayBoxes =
    invocation?.status === "succeeded" && invocation.result
      ? showingOutputImage
        ? invocation.result.boxes
        : originalProjection.boxes
      : manualBoxes
  const displayPoints =
    invocation?.status === "succeeded" && invocation.result
      ? showingOutputImage
        ? invocation.result.points
        : originalProjection.points
      : undefined
  const activeHeatmapUrl =
    showingOutputImage || originalProjection.heatmapCompatible
      ? heatmapUrl
      : null
  const activeMaskUrl =
    showingOutputImage || originalProjection.maskOverlayCompatible
      ? maskUrl
      : null
  const invokedService = invocation?.service_id
    ? services.find((s) => s.id === invocation.service_id) ?? null
    : null

  return (
    <div className="grid gap-4 lg:grid-cols-12">
      {/* 左侧配置 */}
      <Card className="lg:col-span-5">
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Sparkles className="size-4 text-primary" />
            单模型独立调用与调参
          </CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4">
          <div className="grid gap-1.5">
            <Label className="text-xs">选择要独立调用的模型</Label>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {models.map((m) => (
                <Button
                  key={m.key}
                  type="button"
                  size="xs"
                  variant={selectedModel === m.key ? "default" : "outline"}
                  className="justify-between gap-1 truncate"
                  onClick={() => handleModelChange(m.key)}
                >
                  <span className="truncate">{MODEL_LABELS[m.key]}</span>
                  {(m.running_services_count ?? 0) > 0 && (
                    <span
                      className="size-1.5 shrink-0 rounded-full bg-emerald-400"
                      title={`${m.running_services_count} 个常驻服务运行中`}
                    />
                  )}
                </Button>
              ))}
            </div>
          </div>

          {currentSpec?.execution !== "server" && (
            <div className="grid gap-1.5 rounded-md border bg-muted/20 p-2.5">
              <div className="flex items-center justify-between gap-2">
                <Label className="flex items-center gap-1.5 text-xs">
                  <Cpu className="size-3.5 text-primary" />
                  执行目标（常驻服务 / 指定节点与显卡）
                </Label>
                {matchingRunningServices.length > 0 && (
                  <Badge
                    variant="outline"
                    className="border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                  >
                    <Radio className="mr-1 size-2.5" />
                    {matchingRunningServices.length} 个常驻可用
                  </Badge>
                )}
              </div>
              <Select value={executionTarget} onValueChange={setExecutionTarget}>
                <SelectTrigger className="h-8 bg-background text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">
                    {selectedModel === "opencv"
                      ? "自动调度至空闲算力节点（默认 CPU，零权重）"
                      : "自动（优先复用常驻服务，否则自动选空闲卡）"}
                  </SelectItem>
                  {selectedModel !== "opencv" && matchingRunningServices.length > 0 && (
                    <SelectGroup>
                      <SelectLabel>运行中的常驻服务（毫秒级直连）</SelectLabel>
                      {matchingRunningServices.map((svc) => (
                        <SelectItem key={svc.id} value={`service:${svc.id}`}>
                          ⚡ {svc.name}（{svc.node_name} · {svc.actual_device || svc.device} · :
                          {svc.port}
                          {svc.memory_bank_size > 0 ? ` · 记忆库 ${svc.memory_bank_size} 张` : ""}）
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  )}
                  {onlineNodes.map((node) => (
                    <SelectGroup key={node.id}>
                      <SelectLabel>按需执行 · {node.name}</SelectLabel>
                      {selectedModel !== "opencv" &&
                        node.gpus.map((g) => (
                          <SelectItem
                            key={`${node.id}-cuda-${g.index}`}
                            value={`node:${node.id}:cuda:${g.index}`}
                          >
                            {node.name} · GPU #{g.index} {g.name}
                            {g.memory_free_bytes != null
                              ? `（空闲 ${formatBytes(g.memory_free_bytes)}）`
                              : ""}
                          </SelectItem>
                        ))}
                      <SelectItem value={`node:${node.id}:cpu`}>
                        {node.name} · CPU
                      </SelectItem>
                    </SelectGroup>
                  ))}
                </SelectContent>
              </Select>
              {effectiveService ? (
                <p className="flex items-center gap-1 text-[11px] text-emerald-700 dark:text-emerald-300">
                  <Zap className="size-3 shrink-0" />
                  将直连常驻服务「{effectiveService.name}」（{effectiveService.node_name} ·{" "}
                  {effectiveService.actual_device || effectiveService.device} · :
                  {effectiveService.port}），免冷启动加载权重。
                </p>
              ) : executionTarget.startsWith("node:") ? (
                <p className="text-[11px] text-muted-foreground">
                  将跳过常驻服务，按需调度至指定节点与计算设备执行。
                </p>
              ) : selectedModel === "opencv" ? (
                <p className="text-[11px] text-muted-foreground">
                  OpenCV 脚本无需模型权重，将自动派发至在线算力节点独立 Python 子进程（CPU）执行。
                </p>
              ) : (
                <p className="text-[11px] text-muted-foreground">
                  当前无运行中的同模型常驻服务，将自动派发至空闲 GPU 节点按需执行。
                </p>
              )}
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <div className="grid min-w-0 gap-1.5">
              <Label className="text-xs">目标图片数据集</Label>
              <Select
                value={activeDatasetId ? String(activeDatasetId) : ""}
                onValueChange={(v) => {
                  setDatasetId(Number(v))
                  setImageId(null)
                  setRefImageId(null)
                  setLightboxIndex(null)
                  setManualBoxes([])
                  setInvocation(null)
                }}
              >
                <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                  <SelectValue placeholder="选择数据集" />
                </SelectTrigger>
                <SelectContent>
                  {datasets.map((d) => (
                    <SelectItem key={d.id} value={String(d.id)}>
                      {d.name} ({d.image_count} 张)
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            {(currentSpec?.needs_ok_samples ||
              selectedModel === "musc" ||
              selectedModel === "vlm" ||
              selectedModel === "opencv") && (
              <div className="grid min-w-0 gap-1.5">
                <Label className="truncate text-xs">
                  {selectedModel === "vlm" ||
                  selectedModel === "musc" ||
                  selectedModel === "opencv" ||
                  !needsOKNow
                    ? "OK 对照参考数据集（可选）"
                    : serviceHasMemoryBank
                      ? `OK 正样本（常驻已载 ${effectiveService?.memory_bank_size} 张）`
                      : "OK 正样本数据集（必填）"}
                </Label>
                <Select
                  value={okDatasetId ? String(okDatasetId) : "none"}
                  onValueChange={(v) => setOkDatasetId(v === "none" ? null : Number(v))}
                >
                  <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                    <SelectValue placeholder="选择 OK 数据集" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="none">
                      {serviceHasMemoryBank ? "复用常驻服务记忆库" : "不指定"}
                    </SelectItem>
                    {datasets.map((d) => (
                      <SelectItem key={d.id} value={String(d.id)}>
                        {d.name} ({d.image_count} 张)
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>

          {images.length > 0 && (
            <div className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label className="text-xs">选择测试图片（单击切换，双击全屏查看）</Label>
                <span className="text-[11px] text-muted-foreground tabular-nums">
                  {formatNumber(images.length)} / {formatNumber(imagesTotal)} 张
                </span>
              </div>
              <PrelabelImagePickerGrid
                images={images}
                maxHeightClassName="max-h-48"
                scrollClassName="rounded-md p-2"
                gridClassName="grid-cols-5 gap-1.5"
                onSelect={(img) => {
                  if (activeImage?.id !== img.id) {
                    setImageId(img.id)
                    setInvocation(null)
                  }
                }}
                onPreview={(_, index) => setLightboxIndex(index)}
                getSelectLabel={(img) =>
                  `切换测试图片 ${img.file_name}（双击全屏查看）`
                }
                tileClassName={(img) => {
                  const selected = activeImage?.id === img.id
                  const isRef =
                    (selectedModel === "vlm" || selectedModel === "opencv") &&
                    refImageId === img.id
                  return selected
                    ? "rounded border-primary ring-2 ring-primary/40"
                    : isRef
                      ? "rounded border-amber-500"
                      : "rounded border-transparent opacity-85 hover:opacity-100 hover:border-muted-foreground/40"
                }}
                renderOverlay={(img, _, openPreview) => {
                  const isRef =
                    (selectedModel === "vlm" || selectedModel === "opencv") &&
                    refImageId === img.id
                  return (
                    <>
                      {isRef && (
                        <span className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-amber-500 px-1 text-[9px] font-semibold text-white shadow-xs">
                          对照
                        </span>
                      )}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          openPreview()
                        }}
                        onDoubleClick={(e) => e.stopPropagation()}
                        title="全屏查看大图（也可双击缩略图）"
                        aria-label={`全屏查看 ${img.file_name}`}
                        className="absolute top-1 right-1 z-10 rounded bg-black/60 p-1 text-white/85 opacity-0 transition hover:bg-black/80 hover:text-white group-hover:opacity-100 focus-visible:opacity-100"
                      >
                        <Maximize2 className="size-2.5" />
                      </button>
                      <span className="pointer-events-none absolute inset-x-0 bottom-0 z-10 truncate bg-black/65 px-1 py-0.5 text-[9px] text-white opacity-0 transition group-hover:opacity-100">
                        {img.file_name}
                      </span>
                    </>
                  )
                }}
                footer={
                  imgsQuery.hasNextPage ? (
                    <div className="flex justify-center">
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        disabled={imgsQuery.isFetchingNextPage}
                        onClick={() => void imgsQuery.fetchNextPage()}
                      >
                        {imgsQuery.isFetchingNextPage && <Spinner className="size-3" />}
                        {imgsQuery.isFetchingNextPage ? "加载中…" : "加载更多图片"}
                      </Button>
                    </div>
                  ) : undefined
                }
              />
              {(selectedModel === "vlm" || selectedModel === "opencv") &&
                images.length > 1 && (
                <div className="flex items-center gap-2 pt-1 text-xs">
                  <Label className="shrink-0 text-xs">正常对照图：</Label>
                  <Select
                    value={refImageId ? String(refImageId) : "none"}
                    onValueChange={(v) => setRefImageId(v === "none" ? null : Number(v))}
                  >
                    <SelectTrigger className="h-7 text-xs">
                      <SelectValue placeholder="不指定参考图" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="none">不使用参考图</SelectItem>
                      {images.map((img) => (
                        <SelectItem key={img.id} value={String(img.id)}>
                          {img.file_name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              )}
            </div>
          )}

          <div className="rounded-md border bg-muted/20 p-3">
            <div className="mb-2 text-xs font-medium">模型参数</div>
            <ModelParamsEditor
              model={selectedModel}
              params={params}
              onChange={setParams}
              vlmPresets={vlmPresets}
              warehouseModels={warehouseModels}
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              className="flex-1"
              onClick={() => void handleRun()}
              disabled={running || !activeImage}
            >
              {running ? <Spinner /> : <Play className="size-4" />}
              {running ? "正在调用模型…" : `独立调用 ${MODEL_LABELS[selectedModel]}`}
            </Button>
            <Button
              variant="outline"
              onClick={() =>
                navigate(NEW_PRELABEL_JOB_PATH, {
                  state: {
                    prefillModel: selectedModel,
                    prefillParams: params,
                    prefillDatasetId: activeDatasetId,
                  },
                })
              }
            >
              带入批量任务
              <ArrowRight className="size-4" />
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* 右侧画布与结果 */}
      <Card className="lg:col-span-7">
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex flex-wrap items-center gap-2 text-base">
              <span>实时画布与调用结果</span>
              {(currentSpec?.produces_heatmaps ||
                modelProducesHeatmaps(selectedModel)) && (
                <Badge
                  variant="outline"
                  className="gap-1 border-orange-500/40 bg-orange-500/10 text-[11px] font-normal text-orange-700 dark:text-orange-300"
                >
                  <Flame className="size-3" />
                  支持异常热力图
                </Badge>
              )}
              {canDrawBoxes ? (
                <span className="text-xs font-normal text-muted-foreground">
                  （可直接在图上拖拽画候选框 / 范例框）
                </span>
              ) : null}
            </CardTitle>
            <div className="flex flex-wrap items-center gap-3 text-xs">
              {activeImage && activeImageIndex >= 0 && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setLightboxIndex(activeImageIndex)}
                >
                  <Maximize2 className="size-3.5" />
                  全屏看图
                </Button>
              )}
              {manualBoxes.length > 0 && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={() => {
                    setManualBoxes([])
                    setInvocation(null)
                  }}
                >
                  <Trash2 className="size-3.5" />
                  清空手动框 ({manualBoxes.length})
                </Button>
              )}
              {outputImageUrl && (
                <label className="flex items-center gap-1.5">
                  <Switch
                    size="sm"
                    checked={showOutputImage}
                    onCheckedChange={setShowOutputImage}
                  />
                  处理后图像
                </label>
              )}
              {activeMaskUrl && (
                <label className="flex items-center gap-1.5">
                  <Switch size="sm" checked={showMask} onCheckedChange={setShowMask} />
                  <Layers className="size-3.5 text-cyan-500" />
                  Mask
                </label>
              )}
              <label className="flex items-center gap-1.5">
                <Switch size="sm" checked={showRejected} onCheckedChange={setShowRejected} />
                显示拒检框
              </label>
            </div>
          </div>
        </CardHeader>
        <CardContent className="grid gap-4">
          {activeHeatmapUrl && (
            <HeatmapControlBar
              mode={heatmapMode}
              onModeChange={setHeatmapMode}
              opacity={heatmapOpacity}
              onOpacityChange={setHeatmapOpacity}
              maxScore={invocation?.result?.max_score}
              model={selectedModel}
              heatmapUrl={activeHeatmapUrl}
              downloadName={`${activeImage?.file_name ?? selectedModel}-heatmap.png`}
              allowSplit
            />
          )}

          {!showingOutputImage &&
            invocation?.status === "succeeded" &&
            (originalProjection.inverseMapped ||
              originalProjection.unmappedGeometryWarning) && (
              <p className="text-[11px] text-muted-foreground">
                {originalProjection.inverseMapped
                  ? "当前为原图视角：检测框与点位已按 coord_transform 自动逆映射回原图坐标（切换「处理后图像」可查看 ROI 空间热图与掩码）。"
                  : "输出图与原图尺寸不同且未返回 coord_transform，原图视角已自动隐藏未映射的 ROI 叠加层。"}
              </p>
            )}

          {activeImage ? (
            <div className="flex justify-center rounded-lg bg-zinc-950/90 p-2">
              <PrelabelCanvas
                imageUrl={
                  showingOutputImage && outputImageUrl
                    ? outputImageUrl
                    : fileUrl(activeImage.dataset_id, activeImage)
                }
                width={
                  showingOutputImage
                    ? invocation?.result?.width
                    : activeImage.width
                }
                height={
                  showingOutputImage
                    ? invocation?.result?.height
                    : activeImage.height
                }
                boxes={displayBoxes}
                points={displayPoints}
                showRejected={showRejected}
                heatmapUrl={activeHeatmapUrl}
                heatmapMode={activeHeatmapUrl ? heatmapMode : "original"}
                heatmapOpacity={heatmapOpacity}
                maxScore={invocation?.result?.max_score}
                heatmapModel={selectedModel}
                showHeatmapLegend={Boolean(activeHeatmapUrl)}
                maskOverlayUrl={activeMaskUrl}
                showMaskOverlay={showMask}
                drawable={canDrawBoxes && !showingOutputImage}
                onAddBox={(b) => setManualBoxes((prev) => [...prev, b])}
              />
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
              暂无可用测试图片，请先导入数据集
            </div>
          )}

          {invocation && (
            <div className="grid gap-3 rounded-lg border bg-muted/20 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge
                    variant={invocation.status === "succeeded" ? "default" : "outline"}
                    className={
                      invocation.status === "succeeded"
                        ? "bg-emerald-600 hover:bg-emerald-600"
                        : invocation.status === "failed"
                          ? "border-destructive text-destructive"
                          : ""
                    }
                  >
                    {invocation.status === "succeeded"
                      ? "调用成功"
                      : invocation.status === "failed"
                        ? "调用失败"
                        : "等待训练节点执行…"}
                  </Badge>
                  {typeof invocation.result?.max_score === "number" && (
                    <AnomalyScoreBadge
                      score={invocation.result.max_score}
                      model={selectedModel}
                    />
                  )}
                  {invocation.service_id ? (
                    <Badge
                      variant="outline"
                      className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                    >
                      <Zap className="mr-1 size-3" />
                      常驻服务：{invokedService?.name ?? `#${invocation.service_id}`}
                    </Badge>
                  ) : invocation.node ? (
                    <Badge variant="secondary" className="text-[11px]">
                      节点：{invocation.node.name}
                    </Badge>
                  ) : null}
                  {(invocation.result?.device || invocation.target_device) && (
                    <span className="text-muted-foreground">
                      设备：{invocation.result?.device || invocation.target_device}
                    </span>
                  )}
                  {invocation.result?.elapsed_seconds !== undefined && (
                    <span className="text-muted-foreground">
                      耗时：{invocation.result.elapsed_seconds.toFixed(2)}s
                    </span>
                  )}
                </div>
                <span className="font-mono text-muted-foreground">
                  POST /api/v1/prelabel/models/{selectedModel}/invoke
                </span>
              </div>

              {invocation.error && (
                <div className="grid gap-1.5">
                  <p className="text-destructive">{invocation.error}</p>
                  {invocation.error_detail && (
                    <pre className="max-h-52 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2.5 font-mono text-[11px] text-rose-300">
                      {invocation.error_detail}
                    </pre>
                  )}
                </div>
              )}

              {invocation.result?.scalars &&
                Object.keys(invocation.result.scalars).length > 0 && (
                  <div className="grid gap-1.5 rounded-md border bg-background p-2.5">
                    <div className="font-medium">标准化标量输出（scalars）</div>
                    <div className="flex flex-wrap gap-1.5">
                      {Object.entries(invocation.result.scalars).map(([k, v]) => (
                        <Badge
                          key={k}
                          variant="outline"
                          className="font-mono text-[11px]"
                        >
                          {k}: {String(v)}
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}

              {invocation.result?.coord_transform && (
                <div className="grid gap-1 rounded-md border border-cyan-500/30 bg-cyan-500/5 p-2.5">
                  <div className="flex items-center justify-between font-medium text-cyan-800 dark:text-cyan-200">
                    <span>坐标变换矩阵（coord_transform）</span>
                    <Badge variant="outline" className="text-[10px]">
                      {invocation.result.coord_transform.type}
                    </Badge>
                  </div>
                  <pre className="overflow-x-auto rounded bg-slate-950 p-2 font-mono text-[10px] text-cyan-200">
                    {JSON.stringify(invocation.result.coord_transform)}
                  </pre>
                </div>
              )}

              {invocation.result?.logs && (
                <div className="grid gap-1 rounded-md border bg-background p-2.5">
                  <div className="font-medium">脚本运行日志（stdout）</div>
                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2 font-mono text-[11px] text-emerald-300">
                    {invocation.result.logs}
                  </pre>
                </div>
              )}

              {invocation.result?.image_verdict && (
                <div className="rounded-md border bg-background p-2.5">
                  <div className="flex items-center gap-2 font-medium">
                    <Badge
                      variant={invocation.result.image_verdict.is_defect ? "destructive" : "default"}
                    >
                      整图判定：{invocation.result.image_verdict.is_defect ? "NG 缺陷" : "OK 正常"}
                    </Badge>
                    <span>{invocation.result.image_verdict.label}</span>
                    <span className="text-muted-foreground">
                      置信度 {(invocation.result.image_verdict.confidence * 100).toFixed(0)}% ·
                      投票一致性 {(invocation.result.image_verdict.consistency * 100).toFixed(0)}%
                    </span>
                  </div>
                  <p className="mt-1 text-muted-foreground">
                    依据：{invocation.result.image_verdict.reason}
                  </p>
                </div>
              )}

              {invocation.result && invocation.result.boxes.length > 0 && (
                <div className="grid gap-1.5">
                  <div className="font-medium">
                    输出目标框（{invocation.result.boxes.length}）
                  </div>
                  {invocation.result.boxes.map((b, i) => (
                    <div
                      key={i}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border bg-background px-2.5 py-1.5"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant={b.rejected ? "destructive" : "secondary"}>
                          {b.rejected ? "VLM 拒绝" : b.label}
                        </Badge>
                        <span className="font-mono text-[11px] text-muted-foreground">
                          [{Math.round(b.x1)}, {Math.round(b.y1)}, {Math.round(b.x2)}, {Math.round(b.y2)}]
                        </span>
                        <span className="tabular-nums text-muted-foreground">
                          置信度 {(b.score * 100).toFixed(1)}%
                        </span>
                        {b.mask_area ? (
                          <span className="text-cyan-600 dark:text-cyan-400">
                            Mask 面积 {Math.round(b.mask_area)} px²
                          </span>
                        ) : null}
                      </div>
                      {b.vlm && (
                        <div className="w-full text-[11px] text-muted-foreground">
                          VLM 依据：{b.vlm.reason}（一致性 {(b.vlm.consistency * 100).toFixed(0)}%，严重度{" "}
                          {b.vlm.severity}）
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {invocation.result &&
                Array.isArray(invocation.result.points) &&
                invocation.result.points.length > 0 && (
                  <div className="grid gap-1.5">
                    <div className="font-medium">
                      输出目标点位（{invocation.result.points.length}）
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {invocation.result.points.map((pt, i) => (
                        <Badge
                          key={i}
                          variant="outline"
                          className="border-cyan-500/40 bg-cyan-500/10 font-mono text-[11px] text-cyan-700 dark:text-cyan-300"
                        >
                          #{i + 1} ({Math.round(pt[0])}, {Math.round(pt[1])})
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}
            </div>
          )}
        </CardContent>
      </Card>

      {activeDatasetId && (
        <PrelabelImageLightbox
          datasetId={activeDatasetId}
          images={images}
          index={effectiveLightboxIndex}
          onIndexChange={setLightboxIndex}
          total={imagesTotal}
          hasMore={imgsQuery.hasNextPage}
          onLoadMore={() => loadMoreImages(() => imgsQuery.fetchNextPage())}
          renderBadges={(img) => (
            <>
              {activeImage?.id === img.id && (
                <Badge className="bg-primary text-[11px] text-primary-foreground">
                  当前测试图
                </Badge>
              )}
              {selectedModel === "vlm" && refImageId === img.id && (
                <Badge className="bg-amber-500 text-[11px] text-white hover:bg-amber-500">
                  正常对照图
                </Badge>
              )}
            </>
          )}
          renderActions={(img) => {
            const isCurrent = activeImage?.id === img.id
            const isRef = refImageId === img.id
            return (
              <>
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  onClick={() => {
                    if (!isCurrent) {
                      setImageId(img.id)
                      setInvocation(null)
                    }
                  }}
                  className={
                    isCurrent
                      ? "border border-emerald-500/60 bg-emerald-600/90 text-xs text-white hover:bg-emerald-600"
                      : "border border-white/15 bg-white/5 text-xs text-zinc-100 hover:bg-white/15 hover:text-white"
                  }
                >
                  <Check className="size-3.5" />
                  {isCurrent ? "当前测试图" : "选为测试图片"}
                </Button>
                {selectedModel === "vlm" && (
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={() => setRefImageId(isRef ? null : img.id)}
                    className={
                      isRef
                        ? "border border-amber-500/60 bg-amber-500/90 text-xs text-white hover:bg-amber-500"
                        : "border border-white/15 bg-white/5 text-xs text-zinc-100 hover:bg-white/15 hover:text-white"
                    }
                  >
                    <Star className="size-3.5" fill={isRef ? "currentColor" : "none"} />
                    {isRef ? "已设为对照图" : "设为对照图"}
                  </Button>
                )}
              </>
            )
          }}
        />
      )}
    </div>
  )
}
