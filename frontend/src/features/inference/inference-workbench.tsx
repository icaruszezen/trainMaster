/**
 * 在线推理测试三栏全视口工作台（`/models/inference`）：
 * - 左栏：本地图片拖拽/选择/粘贴入队、批量进度与取消、状态筛选、批量统计摘要、缩略图列表与批量导出
 * - 中栏：高清可缩放平移 SVG 叠加画布（支持 detect / segment / obb / pose / classify、长按 Space 对比原图）
 * - 右栏：项目分组模型选择器、0ms 实时置信度阈值、类别显隐开关、可折叠高级参数与节点/GPU控制、耗时明细、目标列表与单图导出
 */
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent as ReactChangeEvent,
  type DragEvent as ReactDragEvent,
} from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FileArchive,
  FileJson,
  FileSpreadsheet,
  Flame,
  ImageDown,
  ImagePlus,
  Play,
  RefreshCw,
  RotateCcw,
  Server,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
  Zap,
} from "lucide-react"
import { Link, useSearchParams } from "react-router"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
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
import { Separator } from "@/components/ui/separator"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import {
  inferenceKeys,
  inferenceWorkersQuery,
  predictImage,
  unloadInferenceWorker,
  type InferencePostprocess,
  type WorkerNode,
} from "@/features/inference/api"
import { InferenceCanvas } from "@/features/inference/inference-canvas"
import { ModelPicker } from "@/features/inference/model-picker"
import {
  buildBatchCsv,
  buildExportRecord,
  buildStoredZip,
  colorForClass,
  computeBatchSummary,
  filterInferenceResult,
  itemHasDetections,
  renderAnnotatedPngBlob,
  stripExtension,
  triggerBlobDownload,
  type OverlayVisibility,
  type TestImageItem,
  type ZipEntryInput,
} from "@/features/inference/utils"
import { modelsQuery, type Model } from "@/features/models/api"
import { isDualHeadModel, taskLabel } from "@/features/models/yolo-versions"
import { isAbortError } from "@/lib/api"
import { formatBytes, formatNumber } from "@/lib/format"
import { queryClient } from "@/lib/query-client"
import { cn } from "@/lib/utils"

type QueueFilter = "all" | "detected" | "clean" | "error"

const CONF_FLOOR = 0.01
const DEFAULT_CONF = 0.25
const DEFAULT_IOU = 0.7
const DEFAULT_MAX_DET = 300
const MAX_IMAGE_BYTES = 50 * 1024 * 1024
const IMGSZ_PRESETS = [224, 320, 480, 640, 800, 960, 1024, 1280, 1600, 1920]

const IMAGE_EXT_RE = /\.(jpe?g|png|bmp|webp|tiff?|gif)$/i

function isSupportedImageFile(file: File): boolean {
  const mime = (file.type || "").toLowerCase()
  if (mime === "image/svg+xml" || /\.svg$/i.test(file.name)) return false
  if (mime.startsWith("image/")) return true
  return IMAGE_EXT_RE.test(file.name)
}

function formatIdleRemaining(seconds: number): string {
  if (seconds <= 0) return "即将自动释放"
  if (seconds < 60) return `${seconds}s 后自动释放`
  return `${Math.ceil(seconds / 60)} 分钟后自动释放`
}

function makeParamSignature(params: {
  modelId: number | null
  iou: number
  imgsz: number | null
  maxDet: number
  postprocess: InferencePostprocess
  nodeId: number | null
  device: string
}): string {
  const fetchMaxDet = Math.max(DEFAULT_MAX_DET, params.maxDet)
  return JSON.stringify([
    params.modelId,
    params.iou,
    params.imgsz,
    fetchMaxDet,
    params.postprocess,
    params.nodeId ?? 0,
    params.device || "auto",
  ])
}

function formatGpuOptionLabel(gpu: WorkerNode["gpus"][number]): string {
  const parts: string[] = [`GPU ${gpu.index}`, gpu.name]
  if (gpu.memory_free_bytes !== null && gpu.memory_total_bytes !== null) {
    const freeGB = (gpu.memory_free_bytes / (1024 ** 3)).toFixed(1)
    const totalGB = (gpu.memory_total_bytes / (1024 ** 3)).toFixed(0)
    parts.push(`空闲 ${freeGB}/${totalGB} GB`)
  }
  return parts.join(" · ")
}

function formatDurationMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${ms.toFixed(1)}ms`
}

let itemSeq = 0
function nextItemId(): string {
  itemSeq += 1
  return `inf-item-${Date.now()}-${itemSeq}`
}

export function InferenceWorkbench() {
  const [searchParams, setSearchParams] = useSearchParams()
  const urlModelIdRaw = searchParams.get("model_id")
  const urlModelId = useMemo(() => {
    if (!urlModelIdRaw) return null
    const parsed = Number.parseInt(urlModelIdRaw, 10)
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null
  }, [urlModelIdRaw])

  const modelsQ = useQuery(modelsQuery())
  const workersQ = useQuery(inferenceWorkersQuery())

  const models = useMemo(() => modelsQ.data?.items ?? [], [modelsQ.data])
  const workerNodes = useMemo(() => workersQ.data?.nodes ?? [], [workersQ.data])
  const readyWorkerNodes = useMemo(
    () => workerNodes.filter((n) => n.online && n.inference_ready),
    [workerNodes]
  )
  const workersOnline = workersQ.data?.workers_online ?? readyWorkerNodes.length

  const selectedModelId = useMemo(() => {
    if (
      urlModelId !== null &&
      models.some((m) => m.id === urlModelId && !m.file_missing)
    ) {
      return urlModelId
    }
    return models.find((m) => !m.file_missing)?.id ?? null
  }, [urlModelId, models])

  const selectedModel: Model | null = useMemo(
    () => models.find((m) => m.id === selectedModelId) ?? null,
    [models, selectedModelId]
  )

  // ---- Thresholds & Inference Options ----
  const [conf, setConf] = useState(DEFAULT_CONF)
  const [confDraft, setConfDraft] = useState(DEFAULT_CONF.toFixed(2))
  const [iou, setIou] = useState(DEFAULT_IOU)
  const [imgsz, setImgsz] = useState<number | null>(null)
  const [maxDet, setMaxDet] = useState(DEFAULT_MAX_DET)
  const [maxDetDraft, setMaxDetDraft] = useState(String(DEFAULT_MAX_DET))
  const [postprocess, setPostprocess] = useState<InferencePostprocess>("auto")
  const [nodeId, setNodeId] = useState<number | null>(null)
  const [device, setDevice] = useState<string>("auto")
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [hiddenClasses, setHiddenClasses] = useState<Set<string>>(
    () => new Set()
  )

  // Reset per-model class filters & postprocess when switching models (including browser back/forward).
  const [prevModelId, setPrevModelId] = useState<number | null>(selectedModelId)
  if (prevModelId !== selectedModelId) {
    setPrevModelId(selectedModelId)
    if (prevModelId !== null && selectedModelId !== null) {
      setHiddenClasses(new Set())
      setPostprocess("auto")
    }
  }

  const commitConf = useCallback(
    (raw: string) => {
      const parsed = Number.parseFloat(raw)
      if (Number.isFinite(parsed)) {
        const clamped = Math.max(
          0.01,
          Math.min(0.99, Number(parsed.toFixed(2)))
        )
        setConf(clamped)
        setConfDraft(clamped.toFixed(2))
      } else {
        setConfDraft(conf.toFixed(2))
      }
    },
    [conf]
  )

  const commitMaxDet = useCallback(
    (raw: string) => {
      const parsed = Number.parseInt(raw, 10)
      if (Number.isFinite(parsed)) {
        const clamped = Math.max(1, Math.min(1000, parsed))
        setMaxDet(clamped)
        setMaxDetDraft(String(clamped))
      } else {
        setMaxDetDraft(String(maxDet))
      }
    },
    [maxDet]
  )

  const handleSelectModel = useCallback(
    (modelId: number) => {
      setHiddenClasses(new Set())
      setPostprocess("auto")
      const next = new URLSearchParams(searchParams)
      next.set("model_id", String(modelId))
      setSearchParams(next, { replace: true })
    },
    [searchParams, setSearchParams]
  )

  // Reset manual GPU device when switching compute node.
  const handleSelectNode = (val: string) => {
    if (val === "auto") {
      setNodeId(null)
      setDevice("auto")
      return
    }
    const parsed = Number.parseInt(val, 10)
    setNodeId(Number.isFinite(parsed) && parsed > 0 ? parsed : null)
    setDevice("auto")
  }

  const currentParamSig = useMemo(
    () =>
      makeParamSignature({
        modelId: selectedModelId,
        iou,
        imgsz,
        maxDet,
        postprocess,
        nodeId,
        device,
      }),
    [selectedModelId, iou, imgsz, maxDet, postprocess, nodeId, device]
  )

  // Latest params ref for async queue loop without stale closures.
  const paramsRef = useRef({
    modelId: selectedModelId,
    iou,
    imgsz,
    maxDet,
    postprocess,
    nodeId,
    device,
    sig: currentParamSig,
  })
  useEffect(() => {
    paramsRef.current = {
      modelId: selectedModelId,
      iou,
      imgsz,
      maxDet,
      postprocess,
      nodeId,
      device,
      sig: currentParamSig,
    }
  }, [selectedModelId, iou, imgsz, maxDet, postprocess, nodeId, device, currentParamSig])

  // ---- Image Queue & Active Selection ----
  const [items, setItems] = useState<TestImageItem[]>([])
  const [selectedItemId, setSelectedItemId] = useState<string | null>(null)
  const [queueFilter, setQueueFilter] = useState<QueueFilter>("all")
  const [visibility, setVisibility] = useState<OverlayVisibility>({
    showBoxes: true,
    showLabels: true,
    showShapes: true,
  })
  const [compareOriginalButton, setCompareOriginalButton] = useState(false)
  const [spacePressed, setSpacePressed] = useState(false)
  const [hoveredDet, setHoveredDet] = useState<{
    itemId: string
    idx: number
  } | null>(null)
  const [pinnedDet, setPinnedDet] = useState<{
    itemId: string
    idx: number
  } | null>(null)
  const [leftDragOver, setLeftDragOver] = useState(false)
  const [exportingZip, setExportingZip] = useState(false)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const fileByIdRef = useRef<Map<string, File>>(new Map())
  const previewUrlByIdRef = useRef<Map<string, string>>(new Map())
  const liveIdsRef = useRef<Set<string>>(new Set())
  const unmountedRef = useRef(false)

  // ---- Serial Streaming Inference Queue ----
  const queueIdsRef = useRef<string[]>([])
  const processingRef = useRef(false)
  const runningItemIdRef = useRef<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const [isProcessingQueue, setIsProcessingQueue] = useState(false)

  const processQueue = useCallback(async () => {
    if (processingRef.current || unmountedRef.current) return
    processingRef.current = true
    setIsProcessingQueue(true)

    try {
      while (queueIdsRef.current.length > 0 && !unmountedRef.current) {
        const nextId = queueIdsRef.current.shift()
        if (!nextId) continue

        if (!liveIdsRef.current.has(nextId)) continue
        const file = fileByIdRef.current.get(nextId)
        if (!file) continue

        const p = paramsRef.current
        if (!p.modelId) {
          setItems((prev) =>
            prev.map((it) =>
              it.id === nextId
                ? {
                    ...it,
                    status: "error",
                    result: null,
                    paramSignature: null,
                    error: "请先在右侧选择一个模型权重",
                  }
                : it
            )
          )
          continue
        }

        runningItemIdRef.current = nextId
        setItems((prev) =>
          prev.map((it) =>
            it.id === nextId ? { ...it, status: "running", error: null } : it
          )
        )

        const controller = new AbortController()
        abortRef.current = controller

        try {
          const res = await predictImage(
            {
              modelId: p.modelId,
              file,
              conf: CONF_FLOOR,
              iou: p.iou,
              imgsz: p.imgsz,
              maxDet: Math.max(DEFAULT_MAX_DET, p.maxDet),
              postprocess: p.postprocess,
              nodeId: p.nodeId,
              device: p.device,
            },
            controller.signal
          )
          if (!unmountedRef.current && liveIdsRef.current.has(nextId)) {
            setItems((prev) =>
              prev.map((it) =>
                it.id === nextId
                  ? {
                      ...it,
                      status: "done",
                      result: res,
                      error: null,
                      paramSignature: p.sig,
                    }
                  : it
              )
            )
            // Refresh worker warm status right after a cold load or switch.
            if (res.cold_start) {
              void queryClient.invalidateQueries({
                queryKey: inferenceKeys.workers(),
              })
            }
          }
        } catch (err) {
          if (isAbortError(err)) {
            if (!unmountedRef.current && liveIdsRef.current.has(nextId)) {
              setItems((prev) =>
                prev.map((it) =>
                  it.id === nextId
                    ? {
                        ...it,
                        status: it.result ? "done" : "error",
                        error: it.result ? null : "已取消推理",
                      }
                    : it
                )
              )
            }
            // Do not break: cancelQueue already cleared queueIdsRef, while removing a
            // single running item or re-enqueueing right after cancel should continue.
            continue
          }
          const message =
            err instanceof Error ? err.message : "推理请求失败，请稍后重试"
          if (!unmountedRef.current && liveIdsRef.current.has(nextId)) {
            setItems((prev) =>
              prev.map((it) =>
                it.id === nextId
                  ? {
                      ...it,
                      status: "error",
                      result: null,
                      paramSignature: null,
                      error: message,
                    }
                  : it
              )
            )
          }
        } finally {
          if (abortRef.current === controller) {
            abortRef.current = null
          }
          if (runningItemIdRef.current === nextId) {
            runningItemIdRef.current = null
          }
        }
      }
    } finally {
      processingRef.current = false
      if (!unmountedRef.current) {
        setIsProcessingQueue(false)
      }
    }
  }, [])

  const enqueueIds = useCallback(
    (ids: readonly string[]) => {
      if (ids.length === 0) return
      const existing = new Set(queueIdsRef.current)
      for (const id of ids) {
        if (!existing.has(id) && liveIdsRef.current.has(id)) {
          queueIdsRef.current.push(id)
          existing.add(id)
        }
      }
      void processQueue()
    },
    [processQueue]
  )

  const cancelQueue = useCallback(() => {
    const remaining = new Set(queueIdsRef.current)
    queueIdsRef.current = []
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    if (remaining.size > 0) {
      setItems((prev) =>
        prev.map((it) =>
          remaining.has(it.id)
            ? {
                ...it,
                status: it.result ? "done" : "error",
                error: it.result ? null : "已取消推理",
              }
            : it
        )
      )
    }
  }, [])

  // Cleanup on unmount (StrictMode safe: reset unmountedRef on setup).
  useEffect(() => {
    unmountedRef.current = false
    const urls = previewUrlByIdRef.current
    const files = fileByIdRef.current
    const live = liveIdsRef.current
    return () => {
      unmountedRef.current = true
      queueIdsRef.current = []
      abortRef.current?.abort()
      for (const url of urls.values()) {
        URL.revokeObjectURL(url)
      }
      urls.clear()
      files.clear()
      live.clear()
    }
  }, [])

  // ---- Adding / Removing / Re-running Files ----
  const addFiles = useCallback(
    (incoming: FileList | File[]) => {
      const files = Array.from(incoming)
      if (files.length === 0) return

      const hasModel = selectedModelId !== null
      const valid: TestImageItem[] = []
      let skippedType = 0
      let skippedSize = 0

      for (const file of files) {
        if (!isSupportedImageFile(file)) {
          skippedType++
          continue
        }
        if (file.size > MAX_IMAGE_BYTES) {
          skippedSize++
          continue
        }
        const id = nextItemId()
        const previewUrl = URL.createObjectURL(file)
        fileByIdRef.current.set(id, file)
        previewUrlByIdRef.current.set(id, previewUrl)
        liveIdsRef.current.add(id)
        valid.push({
          id,
          file,
          name: file.name || `粘贴图片_${Date.now()}.png`,
          size: file.size,
          previewUrl,
          status: hasModel ? "queued" : "error",
          result: null,
          error: hasModel ? null : "请先选择模型后点击重新推理",
          paramSignature: null,
        })
      }

      if (skippedType > 0) {
        toast.warning(`已跳过 ${skippedType} 个不支持的非图片文件`)
      }
      if (skippedSize > 0) {
        toast.warning(`已跳过 ${skippedSize} 个超过 50 MiB 的图片`)
      }
      if (valid.length === 0) return

      setItems((prev) => [...valid, ...prev])
      setSelectedItemId(valid[0].id)
      setPinnedDet(null)
      setHoveredDet(null)

      if (hasModel) {
        enqueueIds(valid.map((v) => v.id))
      }
    },
    [enqueueIds, selectedModelId]
  )

  const rerunItems = useCallback(
    (targetIds: readonly string[]) => {
      if (targetIds.length === 0) return
      if (!selectedModelId) {
        toast.error("请先在右侧选择一个模型权重")
        return
      }
      const idSet = new Set(targetIds)
      setItems((prev) =>
        prev.map((it) =>
          idSet.has(it.id) ? { ...it, status: "queued", error: null } : it
        )
      )
      enqueueIds(targetIds)
    },
    [enqueueIds, selectedModelId]
  )

  const removeItem = useCallback(
    (id: string) => {
      queueIdsRef.current = queueIdsRef.current.filter((qid) => qid !== id)
      liveIdsRef.current.delete(id)
      fileByIdRef.current.delete(id)
      const url = previewUrlByIdRef.current.get(id)
      if (url) {
        URL.revokeObjectURL(url)
        previewUrlByIdRef.current.delete(id)
      }
      if (runningItemIdRef.current === id && abortRef.current) {
        abortRef.current.abort()
      }
      setItems((prev) => prev.filter((it) => it.id !== id))
      if (selectedItemId === id) {
        setSelectedItemId(null)
      }
    },
    [selectedItemId]
  )

  const clearAllItems = useCallback(() => {
    cancelQueue()
    for (const url of previewUrlByIdRef.current.values()) {
      URL.revokeObjectURL(url)
    }
    previewUrlByIdRef.current.clear()
    fileByIdRef.current.clear()
    liveIdsRef.current.clear()
    setItems([])
    setSelectedItemId(null)
    setPinnedDet(null)
    setHoveredDet(null)
  }, [cancelQueue])

  // ---- Unload VRAM mutation ----
  const unloadMutation = useMutation({
    mutationFn: (targetNodeId?: number) => unloadInferenceWorker(targetNodeId),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: inferenceKeys.workers() })
      if (res.unloaded_nodes.length > 0) {
        toast.success("已卸载热驻留模型并释放显存")
      } else {
        toast.info("当前没有热驻留中的推理模型")
      }
    },
    onError: (err) => {
      toast.error(err instanceof Error ? err.message : "释放显存失败")
    },
  })

  // ---- Derived Data & Instant 0ms Filtering ----
  const selectedItem = useMemo(
    () => items.find((it) => it.id === selectedItemId) ?? items[0] ?? null,
    [items, selectedItemId]
  )
  const activeResult =
    selectedItem?.status === "done" ? selectedItem.result : null

  const filteredCurrent = useMemo(
    () => filterInferenceResult(activeResult, conf, maxDet, hiddenClasses),
    [activeResult, conf, maxDet, hiddenClasses]
  )

  const batchSummary = useMemo(
    () => computeBatchSummary(items, conf, maxDet, hiddenClasses),
    [items, conf, maxDet, hiddenClasses]
  )

  const visibleQueueItems = useMemo(() => {
    if (queueFilter === "all") return items
    return items.filter((it) => {
      if (queueFilter === "error") return it.status === "error"
      if (it.status !== "done" || !it.result) return false
      const hasDet = itemHasDetections(it, conf, maxDet, hiddenClasses)
      return queueFilter === "detected" ? hasDet : !hasDet
    })
  }, [items, queueFilter, conf, maxDet, hiddenClasses])

  // Global Paste (Ctrl+V) + Keyboard shortcuts (↑/↓, A/D, Space hold to compare original).
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return
      }
      const clipItems = e.clipboardData?.items
      if (!clipItems) return
      const pastedFiles: File[] = []
      const stamp = Date.now()
      for (const ci of Array.from(clipItems)) {
        if (ci.kind === "file" && ci.type.startsWith("image/")) {
          const f = ci.getAsFile()
          if (f) {
            const rawExt = f.type.split("/")[1]?.replace("jpeg", "jpg") || "png"
            const ext = rawExt.replace(/[^a-z0-9]/gi, "") || "png"
            const suffix = pastedFiles.length > 0 ? `_${pastedFiles.length + 1}` : ""
            const named =
              f.name && f.name !== "image.png"
                ? f
                : new File([f], `剪贴板_${stamp}${suffix}.${ext}`, {
                    type: f.type,
                  })
            pastedFiles.push(named)
          }
        }
      }
      if (pastedFiles.length > 0) {
        e.preventDefault()
        addFiles(pastedFiles)
      }
    }

    const isInteractiveElement = (target: HTMLElement | null): boolean => {
      if (!target) return false
      if (
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable
      ) {
        return true
      }
      return (
        target.closest(
          'button, a, [role="button"], [role="combobox"], [role="listbox"], [role="option"], [role="menuitem"], [role="slider"], [data-radix-popper-content-wrapper], [role="dialog"]'
        ) !== null
      )
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const target = e.target as HTMLElement | null
      const typing =
        target !== null &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      if (typing) return

      if (e.code === "Space") {
        if (items.length === 0 || isInteractiveElement(target)) return
        e.preventDefault()
        if (!e.repeat) {
          setSpacePressed(true)
        }
        return
      }

      if (
        visibleQueueItems.length > 1 &&
        (e.key === "ArrowDown" ||
          e.key === "d" ||
          e.key === "D" ||
          e.key === "ArrowUp" ||
          e.key === "a" ||
          e.key === "A")
      ) {
        if (
          (e.key === "ArrowDown" || e.key === "ArrowUp") &&
          isInteractiveElement(target)
        ) {
          return
        }
        e.preventDefault()
        const curIdx = visibleQueueItems.findIndex(
          (it) => it.id === selectedItem?.id
        )
        const delta =
          e.key === "ArrowDown" || e.key === "d" || e.key === "D" ? 1 : -1
        const nextIdx =
          curIdx < 0
            ? 0
            : (curIdx + delta + visibleQueueItems.length) %
              visibleQueueItems.length
        setSelectedItemId(visibleQueueItems[nextIdx].id)
      }
    }

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        setSpacePressed(false)
      }
    }

    const onBlur = () => setSpacePressed(false)

    window.addEventListener("paste", onPaste)
    window.addEventListener("keydown", onKeyDown)
    window.addEventListener("keyup", onKeyUp)
    window.addEventListener("blur", onBlur)
    return () => {
      window.removeEventListener("paste", onPaste)
      window.removeEventListener("keydown", onKeyDown)
      window.removeEventListener("keyup", onKeyUp)
      window.removeEventListener("blur", onBlur)
    }
  }, [addFiles, items.length, visibleQueueItems, selectedItem?.id])

  // ---- Class List for Right Panel Filter ----
  const modelClassNames = selectedModel?.info.class_names
  const resultClassNames = activeResult?.class_names
  const availableClasses = useMemo(() => {
    const map = new Map<string, { label: string; classId: number; count: number }>()
    const names = resultClassNames ?? modelClassNames ?? []
    names.forEach((label, idx) => {
      map.set(label, {
        label,
        classId: idx,
        count: filteredCurrent.classCounts.get(label) ?? 0,
      })
    })
    for (const det of filteredCurrent.thresholdDetections) {
      if (!map.has(det.label)) {
        map.set(det.label, {
          label: det.label,
          classId: det.class_id,
          count: filteredCurrent.classCounts.get(det.label) ?? 0,
        })
      }
    }
    return Array.from(map.values()).sort(
      (a, b) => b.count - a.count || a.classId - b.classId
    )
  }, [
    resultClassNames,
    modelClassNames,
    filteredCurrent.classCounts,
    filteredCurrent.thresholdDetections,
  ])

  const toggleClassVisibility = (label: string) => {
    setHiddenClasses((prev) => {
      const next = new Set(prev)
      if (next.has(label)) {
        next.delete(label)
      } else {
        next.add(label)
      }
      return next
    })
  }

  // ---- Warm State Helpers ----
  const warmModelIds = useMemo(() => {
    const set = new Set<number>()
    for (const n of readyWorkerNodes) {
      if (n.warm_model && n.warm_model.state === "ready") {
        set.add(n.warm_model.model_id)
      }
    }
    return set
  }, [readyWorkerNodes])

  const matchingWarmNode = useMemo(() => {
    if (!selectedModelId) return null
    return (
      readyWorkerNodes.find(
        (n) =>
          n.warm_model &&
          (n.warm_model.state === "ready" || n.warm_model.state === "loading") &&
          n.warm_model.model_id === selectedModelId
      ) ?? null
    )
  }, [readyWorkerNodes, selectedModelId])

  const anyWarmNode = useMemo(
    () =>
      readyWorkerNodes.find(
        (n) => n.warm_model && n.warm_model.state !== "idle"
      ) ?? null,
    [readyWorkerNodes]
  )

  const selectedComputeNode = useMemo(
    () => readyWorkerNodes.find((n) => n.id === nodeId) ?? null,
    [readyWorkerNodes, nodeId]
  )

  const offlineSelectedNode = useMemo(() => {
    if (nodeId === null || selectedComputeNode !== null) return null
    return workerNodes.find((n) => n.id === nodeId) ?? null
  }, [nodeId, selectedComputeNode, workerNodes])

  const deviceGpuOptions = useMemo(() => {
    if (selectedComputeNode) {
      return selectedComputeNode.gpus.map((gpu) => ({
        value: `cuda:${gpu.index}`,
        label: formatGpuOptionLabel(gpu),
      }))
    }
    if (readyWorkerNodes.length === 1) {
      return readyWorkerNodes[0].gpus.map((gpu) => ({
        value: `cuda:${gpu.index}`,
        label: formatGpuOptionLabel(gpu),
      }))
    }
    const indices = new Set<number>()
    for (const n of readyWorkerNodes) {
      for (const gpu of n.gpus) {
        indices.add(gpu.index)
      }
    }
    return Array.from(indices)
      .sort((a, b) => a - b)
      .map((idx) => ({
        value: `cuda:${idx}`,
        label: `GPU ${idx}（跨节点按空闲显存优先）`,
      }))
  }, [selectedComputeNode, readyWorkerNodes])

  const currentStale =
    selectedItem?.status === "done" &&
    selectedItem.paramSignature !== null &&
    selectedItem.paramSignature !== currentParamSig

  const staleCount = useMemo(
    () =>
      items.filter(
        (it) =>
          it.status === "done" &&
          it.paramSignature !== null &&
          it.paramSignature !== currentParamSig
      ).length,
    [items, currentParamSig]
  )

  // ---- Single & Batch Exports ----
  const handleExportCurrentPng = async () => {
    if (!selectedItem || !activeResult) return
    try {
      const blob = await renderAnnotatedPngBlob(
        selectedItem.previewUrl,
        activeResult,
        conf,
        maxDet,
        hiddenClasses,
        visibility
      )
      triggerBlobDownload(blob, `${stripExtension(selectedItem.name)}_annotated.png`)
      toast.success("已导出标注效果图 PNG")
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导出标注图失败")
    }
  }

  const handleExportCurrentJson = () => {
    if (!selectedItem || !activeResult) return
    const record = buildExportRecord(selectedItem, conf, maxDet, hiddenClasses)
    const blob = new Blob([JSON.stringify(record, null, 2)], {
      type: "application/json;charset=utf-8",
    })
    triggerBlobDownload(blob, `${stripExtension(selectedItem.name)}_result.json`)
    toast.success("已导出单图推理 JSON")
  }

  const handleExportBatchJson = () => {
    if (items.length === 0) return
    const payload = {
      exported_at: new Date().toISOString(),
      model_id: selectedModelId,
      model_title: selectedModel
        ? `${selectedModel.project.name} v${selectedModel.version}`
        : null,
      conf_threshold: conf,
      iou_threshold: iou,
      max_det: maxDet,
      summary: batchSummary,
      items: items.map((it) =>
        buildExportRecord(it, conf, maxDet, hiddenClasses)
      ),
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    })
    triggerBlobDownload(blob, `inference_batch_${Date.now()}.json`)
    toast.success("已导出批量推理结果 JSON")
  }

  const handleExportBatchCsv = () => {
    if (items.length === 0) return
    const csv = buildBatchCsv(items, conf, maxDet, hiddenClasses)
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" })
    triggerBlobDownload(blob, `inference_batch_${Date.now()}.csv`)
    toast.success("已导出批量明细 CSV")
  }

  const handleExportBatchZip = async () => {
    const doneItems = items.filter((it) => it.status === "done" && it.result)
    if (doneItems.length === 0) {
      toast.info("暂无已完成的推理结果可打包")
      return
    }
    setExportingZip(true)
    const toastId = toast.loading(
      `正在渲染并打包 ${doneItems.length} 张标注图…`
    )
    try {
      const encoder = new TextEncoder()
      const entries: ZipEntryInput[] = []
      const usedNames = new Set<string>()

      const uniqueName = (rawBase: string) => {
        const clean = rawBase.replace(/[\\/:*?"<>|]/g, "_") || "image"
        let candidate = `${clean}_annotated.png`
        let seq = 2
        while (usedNames.has(candidate)) {
          candidate = `${clean}_${seq}_annotated.png`
          seq++
        }
        usedNames.add(candidate)
        return candidate
      }

      let renderedCount = 0
      let skippedRenderCount = 0
      for (const it of doneItems) {
        if (!it.result) continue
        try {
          const pngBlob = await renderAnnotatedPngBlob(
            it.previewUrl,
            it.result,
            conf,
            maxDet,
            hiddenClasses,
            visibility
          )
          const buf = new Uint8Array(await pngBlob.arrayBuffer())
          entries.push({
            name: `images/${uniqueName(stripExtension(it.name))}`,
            data: buf,
          })
          renderedCount++
        } catch {
          skippedRenderCount++
        }
      }

      const jsonText = JSON.stringify(
        {
          exported_at: new Date().toISOString(),
          model_id: selectedModelId,
          conf_threshold: conf,
          iou_threshold: iou,
          max_det: maxDet,
          summary: batchSummary,
          items: items.map((it) =>
            buildExportRecord(it, conf, maxDet, hiddenClasses)
          ),
        },
        null,
        2
      )
      entries.push({ name: "summary.json", data: encoder.encode(jsonText) })
      entries.push({
        name: "summary.csv",
        data: encoder.encode(buildBatchCsv(items, conf, maxDet, hiddenClasses)),
      })

      const zipBytes = buildStoredZip(entries)
      const zipBuffer = new ArrayBuffer(zipBytes.byteLength)
      new Uint8Array(zipBuffer).set(zipBytes)
      triggerBlobDownload(
        new Blob([zipBuffer], { type: "application/zip" }),
        `inference_results_${Date.now()}.zip`
      )
      if (skippedRenderCount > 0) {
        toast.warning(
          `已打包 ${renderedCount} 张标注图与报告（${skippedRenderCount} 张浏览器不支持预览的格式已跳过标注图，明细保留在报告中）`,
          { id: toastId }
        )
      } else {
        toast.success(`已打包下载 ${renderedCount} 张标注图与报告`, {
          id: toastId,
        })
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "打包 ZIP 失败", {
        id: toastId,
      })
    } finally {
      setExportingZip(false)
    }
  }

  const handleFileInputChange = (e: ReactChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      addFiles(e.target.files)
    }
    e.target.value = ""
  }

  const handleLeftDragOver = (e: ReactDragEvent<HTMLDivElement>) => {
    if (!e.dataTransfer.types.includes("Files")) return
    e.preventDefault()
    setLeftDragOver(true)
  }

  const handleLeftDrop = (e: ReactDragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setLeftDragOver(false)
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      addFiles(e.dataTransfer.files)
    }
  }

  const hoveredDetIdx =
    selectedItem && hoveredDet?.itemId === selectedItem.id
      ? hoveredDet.idx
      : null
  const pinnedDetIdx =
    selectedItem && pinnedDet?.itemId === selectedItem.id ? pinnedDet.idx : null
  const highlightedIndex = hoveredDetIdx ?? pinnedDetIdx
  const compareOriginal = compareOriginalButton || spacePressed
  const progressPct =
    batchSummary.total > 0
      ? Math.round(
          ((batchSummary.done + batchSummary.failed) / batchSummary.total) * 100
        )
      : 0

  const showDualHeadControl = selectedModel
    ? isDualHeadModel(selectedModel)
    : false
  const isClassifyTask =
    (activeResult?.task ?? selectedModel?.task) === "classify"

  return (
    <div className="flex h-full min-h-0 w-full overflow-hidden">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={handleFileInputChange}
      />

      {/* ==================== 左栏：上传队列与批量汇总 ==================== */}
      <aside
        className={cn(
          "flex w-72 shrink-0 flex-col border-r bg-card transition-colors",
          leftDragOver && "bg-primary/5 ring-2 ring-inset ring-primary/50"
        )}
        onDragOver={handleLeftDragOver}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setLeftDragOver(false)
          }
        }}
        onDrop={handleLeftDrop}
      >
        {/* 上传按钮区 */}
        <div className="grid gap-2 border-b p-3">
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              className="flex-1"
              onClick={() => fileInputRef.current?.click()}
            >
              <ImagePlus className="size-4" />
              上传测试图片
            </Button>
            {items.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button
                    size="icon-sm"
                    variant="outline"
                    disabled={exportingZip}
                    title="批量导出结果"
                    aria-label="批量导出结果"
                  >
                    {exportingZip ? (
                      <Spinner className="size-3.5" />
                    ) : (
                      <Download className="size-3.5" />
                    )}
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-48">
                  <DropdownMenuItem
                    onSelect={() => void handleExportBatchZip()}
                    disabled={batchSummary.done === 0 || exportingZip}
                  >
                    <FileArchive className="size-4" />
                    打包标注图与报告 (ZIP)
                  </DropdownMenuItem>
                  <DropdownMenuItem onSelect={handleExportBatchJson}>
                    <FileJson className="size-4" />
                    导出全部结果 (JSON)
                  </DropdownMenuItem>
                  <DropdownMenuItem onSelect={handleExportBatchCsv}>
                    <FileSpreadsheet className="size-4" />
                    导出批量明细 (CSV)
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </div>

          {/* 批量执行进度条 */}
          {isProcessingQueue && batchSummary.total > 0 && (
            <div className="grid gap-1.5 rounded-lg border bg-muted/40 p-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1.5 font-medium">
                  <Spinner className="size-3" />
                  正在推理 {batchSummary.done + batchSummary.failed}/
                  {batchSummary.total}
                </span>
                <button
                  type="button"
                  onClick={cancelQueue}
                  className="inline-flex items-center gap-0.5 text-destructive hover:underline"
                >
                  <Square className="size-2.5 fill-current" />
                  取消
                </button>
              </div>
              <Progress value={progressPct} className="h-1.5" />
            </div>
          )}

          {/* 批量汇总卡片 */}
          {batchSummary.total > 0 && (
            <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-muted/50 p-2 text-center text-[11px]">
              <div>
                <div className="text-muted-foreground">总图数</div>
                <div className="font-mono text-sm font-semibold tabular-nums">
                  {batchSummary.total}
                </div>
              </div>
              <div>
                <div className="text-muted-foreground">
                  {isClassifyTask ? "已分类" : "有检出"}
                </div>
                <div className="font-mono text-sm font-semibold tabular-nums text-amber-600 dark:text-amber-400">
                  {batchSummary.detectedCount}
                </div>
              </div>
              <div>
                <div className="text-muted-foreground">平均耗时</div>
                <div className="font-mono text-sm font-semibold tabular-nums">
                  {batchSummary.avgInferenceMs !== null
                    ? `${batchSummary.avgInferenceMs.toFixed(0)}ms`
                    : "—"}
                </div>
              </div>
            </div>
          )}

          {/* 队列筛选胶囊 */}
          {items.length > 0 && (
            <div className="grid grid-cols-4 gap-1">
              {(
                [
                  { id: "all", label: "全部", count: batchSummary.total },
                  {
                    id: "detected",
                    label: isClassifyTask ? "已分类" : "有检出",
                    count: batchSummary.detectedCount,
                  },
                  {
                    id: "clean",
                    label: "无检出",
                    count: batchSummary.cleanCount,
                  },
                  { id: "error", label: "失败", count: batchSummary.failed },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setQueueFilter(tab.id)}
                  className={cn(
                    "rounded-md px-1.5 py-1 text-[11px] font-medium transition-colors",
                    queueFilter === tab.id
                      ? "bg-primary text-primary-foreground"
                      : "bg-muted/60 text-muted-foreground hover:bg-muted hover:text-foreground"
                  )}
                >
                  {tab.label}
                  <span className="ml-0.5 font-mono text-[10px] opacity-80">
                    {tab.count}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* 缩略图队列列表 */}
        <div className="min-h-0 flex-1 overflow-y-auto p-2">
          {items.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 px-4 text-center text-xs text-muted-foreground">
              <p>暂无测试图片</p>
              <p className="text-[11px] leading-relaxed">
                支持拖拽多图上传，或直接 <span className="font-mono">Ctrl+V</span>{" "}
                粘贴截图；图片仅存于当前会话，不会占用服务器存储空间。
              </p>
            </div>
          ) : visibleQueueItems.length === 0 ? (
            <div className="py-10 text-center text-xs text-muted-foreground">
              当前筛选条件下没有图片
            </div>
          ) : (
            <div className="grid gap-1.5">
              {visibleQueueItems.map((it) => {
                const isSelected = it.id === selectedItem?.id
                const isStale =
                  it.status === "done" &&
                  it.paramSignature !== null &&
                  it.paramSignature !== currentParamSig
                const detCount =
                  it.status === "done" && it.result
                    ? it.result.task === "classify"
                      ? it.result.classifications.length
                      : filterInferenceResult(
                          it.result,
                          conf,
                          maxDet,
                          hiddenClasses
                        ).visibleDetections.length
                    : 0

                return (
                  <div
                    key={it.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedItemId(it.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault()
                        setSelectedItemId(it.id)
                      }
                    }}
                    className={cn(
                      "group relative flex cursor-pointer items-center gap-2.5 rounded-lg border p-1.5 transition-colors",
                      isSelected
                        ? "border-primary bg-primary/5 ring-1 ring-primary/30"
                        : "border-transparent bg-muted/30 hover:border-border hover:bg-muted/60"
                    )}
                  >
                    <div className="relative size-12 shrink-0 overflow-hidden rounded-md border bg-background">
                      <img
                        src={it.previewUrl}
                        alt={it.name}
                        className="size-full object-cover"
                      />
                      {it.status === "running" && (
                        <div className="absolute inset-0 flex items-center justify-center bg-background/60">
                          <Spinner className="size-4" />
                        </div>
                      )}
                    </div>

                    <div className="min-w-0 flex-1">
                      <div
                        className="truncate text-xs font-medium"
                        title={it.name}
                      >
                        {it.name}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 text-[11px]">
                        {it.status === "queued" && (
                          <span className="text-muted-foreground">等待中</span>
                        )}
                        {it.status === "running" && (
                          <span className="text-primary">推理中…</span>
                        )}
                        {it.status === "error" && (
                          <span className="truncate text-destructive">
                            失败
                          </span>
                        )}
                        {it.status === "done" && it.result && (
                          <>
                            {it.result.task === "classify" ? (
                              <Badge
                                variant="secondary"
                                className="h-4 max-w-[120px] truncate px-1 text-[10px]"
                              >
                                {it.result.classifications[0]?.label ?? "无结果"}
                              </Badge>
                            ) : (
                              <Badge
                                variant="secondary"
                                className={cn(
                                  "h-4 px-1 font-mono text-[10px]",
                                  detCount > 0
                                    ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                    : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                )}
                              >
                                {detCount > 0 ? `${detCount} 处` : "无检出"}
                              </Badge>
                            )}
                            <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                              {it.result.speed.inference_ms.toFixed(0)}ms
                            </span>
                            {isStale && (
                              <span
                                className="size-1.5 rounded-full bg-amber-500"
                                title="模型或高级参数已变更，点击重新推理生效"
                              />
                            )}
                          </>
                        )}
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        removeItem(it.id)
                      }}
                      className="rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-destructive/10 hover:text-destructive group-hover:opacity-100"
                      aria-label={`移除 ${it.name}`}
                    >
                      <X className="size-3.5" />
                    </button>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        {/* 左栏底部批量操作 */}
        {items.length > 0 && (
          <div className="flex items-center justify-between gap-2 border-t p-2.5">
            <Button
              size="sm"
              variant={staleCount > 0 ? "default" : "outline"}
              className="h-7 flex-1 text-xs"
              disabled={!selectedModelId || isProcessingQueue}
              onClick={() => rerunItems(items.map((it) => it.id))}
            >
              <RefreshCw className="size-3.5" />
              {staleCount > 0 ? `重跑全部 (${items.length})` : "全部重跑"}
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-xs text-muted-foreground hover:text-destructive"
              onClick={clearAllItems}
            >
              <Trash2 className="size-3.5" />
              清空
            </Button>
          </div>
        )}
      </aside>

      {/* ==================== 中栏：交互式高清画布 ==================== */}
      <main className="flex min-h-0 min-w-0 flex-1 flex-col">
        <InferenceCanvas
          item={selectedItem}
          detections={filteredCurrent.visibleDetections}
          classifications={filteredCurrent.classifications}
          visibility={visibility}
          onChangeVisibility={setVisibility}
          compareOriginal={compareOriginal}
          onToggleCompareOriginal={() => setCompareOriginalButton((v) => !v)}
          highlightedIndex={highlightedIndex}
          onHoverDetection={(idx) =>
            setHoveredDet(
              idx !== null && selectedItem
                ? { itemId: selectedItem.id, idx }
                : null
            )
          }
          onSelectDetection={(idx) =>
            setPinnedDet(
              idx !== null && selectedItem
                ? { itemId: selectedItem.id, idx }
                : null
            )
          }
          onPickFiles={() => fileInputRef.current?.click()}
          onDropFiles={addFiles}
          onRetryCurrent={
            selectedItem ? () => rerunItems([selectedItem.id]) : undefined
          }
          hasModel={selectedModelId !== null}
        />
      </main>

      {/* ==================== 右栏：模型参数、耗时与检测明细 ==================== */}
      <aside className="flex w-88 shrink-0 flex-col border-l bg-card">
        <div className="min-h-0 flex-1 overflow-y-auto p-3.5">
          <div className="grid gap-4">
            {/* 1. 模型选择器与热驻留状态 */}
            <section className="grid gap-2">
              <div className="flex items-center justify-between">
                <Label className="text-xs font-semibold">测试模型</Label>
                {selectedModel && (
                  <Link
                    to={`/models/${selectedModel.id}`}
                    className="text-[11px] text-muted-foreground underline-offset-4 hover:text-primary hover:underline"
                  >
                    查看详情
                  </Link>
                )}
              </div>

              <ModelPicker
                models={models}
                loading={modelsQ.isPending}
                value={selectedModelId}
                onChange={handleSelectModel}
                warmModelIds={warmModelIds}
              />

              {/* 节点/热驻留状态条 */}
              {workersQ.isPending ? (
                <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                  <Spinner className="size-3" />
                  正在检查在线训练节点…
                </div>
              ) : workersOnline === 0 ? (
                <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-800 dark:text-amber-300">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <div className="grid gap-0.5">
                    <span className="font-medium">暂无可用的推理节点</span>
                    <span className="opacity-90">
                      请前往{" "}
                      <Link
                        to="/training/compute"
                        className="underline underline-offset-2"
                      >
                        计算资源
                      </Link>{" "}
                      确认训练节点在线且已更新。
                    </span>
                  </div>
                </div>
              ) : matchingWarmNode && matchingWarmNode.warm_model ? (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-[11px]">
                  <div className="min-w-0 flex-1 text-emerald-800 dark:text-emerald-300">
                    <div className="flex items-center gap-1.5">
                      {matchingWarmNode.warm_model.state === "loading" ? (
                        <Spinner className="size-3.5 shrink-0" />
                      ) : (
                        <Flame className="size-3.5 shrink-0" />
                      )}
                      <span className="truncate font-medium">
                        {matchingWarmNode.warm_model.state === "loading"
                          ? "加载中"
                          : "热驻留"}{" "}
                        · {matchingWarmNode.name} (
                        {matchingWarmNode.warm_model.device})
                      </span>
                    </div>
                    {matchingWarmNode.warm_model.state === "ready" &&
                      matchingWarmNode.warm_model.idle_ttl_seconds > 0 && (
                        <div className="mt-0.5 pl-5 text-[10px] opacity-80">
                          {formatIdleRemaining(
                            matchingWarmNode.warm_model.idle_remaining_seconds
                          )}
                        </div>
                      )}
                  </div>
                  <button
                    type="button"
                    disabled={unloadMutation.isPending}
                    onClick={() => unloadMutation.mutate(matchingWarmNode.id)}
                    className="shrink-0 text-[11px] font-medium text-emerald-700 underline-offset-2 hover:underline disabled:opacity-50 dark:text-emerald-300"
                  >
                    释放显存
                  </button>
                </div>
              ) : (
                <div className="grid gap-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5">
                      <CheckCircle2 className="size-3.5 text-emerald-500" />
                      {workersOnline} 台推理节点就绪（首次推理自动热驻留）
                    </span>
                    {anyWarmNode && (
                      <button
                        type="button"
                        disabled={unloadMutation.isPending}
                        onClick={() => unloadMutation.mutate(undefined)}
                        className="shrink-0 text-primary hover:underline disabled:opacity-50"
                      >
                        释放显存
                      </button>
                    )}
                  </div>
                  {anyWarmNode?.warm_model && (
                    <div className="truncate pl-5 text-[10px] text-muted-foreground/90">
                      当前驻留：{anyWarmNode.warm_model.model_title || `模型 #${anyWarmNode.warm_model.model_id}`} · {anyWarmNode.name} ({anyWarmNode.warm_model.device})
                    </div>
                  )}
                </div>
              )}

              {/* 参数已变更重跑提示 */}
              {(currentStale || staleCount > 0) && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-primary/30 bg-primary/5 px-2.5 py-2 text-xs">
                  <span className="text-[11px] text-foreground">
                    模型或推理参数已更新
                  </span>
                  <div className="flex items-center gap-1">
                    {selectedItem && (
                      <Button
                        size="sm"
                        className="h-6 px-2 text-[11px]"
                        disabled={isProcessingQueue}
                        onClick={() => rerunItems([selectedItem.id])}
                      >
                        <Play className="size-3" />
                        重跑当前
                      </Button>
                    )}
                    {items.length > 1 && (
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-6 px-2 text-[11px]"
                        disabled={isProcessingQueue}
                        onClick={() => rerunItems(items.map((it) => it.id))}
                      >
                        全部
                      </Button>
                    )}
                  </div>
                </div>
              )}
            </section>

            <Separator />

            {/* 2. 置信度实时滑块（非分类任务） */}
            {!isClassifyTask && (
              <section className="grid gap-2">
                <div className="flex items-center justify-between">
                  <Label className="flex items-center gap-1.5 text-xs font-semibold">
                    置信度阈值 (Conf)
                    <Badge
                      variant="secondary"
                      className="h-4 gap-0.5 px-1 text-[10px] font-normal"
                    >
                      <Zap className="size-2.5" />
                      0ms 实时
                    </Badge>
                  </Label>
                  <Input
                    type="number"
                    min={0.01}
                    max={0.99}
                    step={0.01}
                    value={confDraft}
                    onChange={(e) => {
                      const raw = e.target.value
                      setConfDraft(raw)
                      const v = Number.parseFloat(raw)
                      if (Number.isFinite(v) && v >= 0.01 && v <= 0.99) {
                        setConf(Number(v.toFixed(2)))
                      }
                    }}
                    onBlur={() => commitConf(confDraft)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        commitConf(confDraft)
                        e.currentTarget.blur()
                      }
                    }}
                    className="h-7 w-18 px-2 text-right font-mono text-xs tabular-nums"
                  />
                </div>
                <Slider
                  min={0.01}
                  max={0.99}
                  step={0.01}
                  value={[conf]}
                  onValueChange={([v]) => {
                    const next = Number(v.toFixed(2))
                    setConf(next)
                    setConfDraft(next.toFixed(2))
                  }}
                />
                <div className="flex justify-between font-mono text-[10px] text-muted-foreground">
                  <span>0.01</span>
                  <span>0.25</span>
                  <span>0.50</span>
                  <span>0.75</span>
                  <span>0.99</span>
                </div>
              </section>
            )}

            {/* 3. 类别显示开关 */}
            {!isClassifyTask && availableClasses.length > 0 && (
              <section className="grid gap-2">
                <div className="flex items-center justify-between">
                  <Label className="text-xs font-semibold">
                    类别筛选 ({availableClasses.length})
                  </Label>
                  {hiddenClasses.size > 0 && (
                    <button
                      type="button"
                      onClick={() => setHiddenClasses(new Set())}
                      className="text-[11px] text-primary hover:underline"
                    >
                      显示全部
                    </button>
                  )}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {availableClasses.map((cls) => {
                    const hidden = hiddenClasses.has(cls.label)
                    const color = colorForClass(cls.classId, cls.label)
                    return (
                      <button
                        key={cls.label}
                        type="button"
                        onClick={() => toggleClassVisibility(cls.label)}
                        className={cn(
                          "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] transition-opacity",
                          hidden
                            ? "border-dashed bg-muted/30 text-muted-foreground opacity-50 line-through"
                            : "bg-background hover:bg-muted/60"
                        )}
                      >
                        <span
                          className="size-2 shrink-0 rounded-full"
                          style={{ backgroundColor: color }}
                        />
                        <span className="max-w-28 truncate">{cls.label}</span>
                        {cls.count > 0 && (
                          <span className="font-mono text-[10px] font-semibold tabular-nums text-muted-foreground">
                            {cls.count}
                          </span>
                        )}
                      </button>
                    )
                  })}
                </div>
              </section>
            )}

            <Separator />

            {/* 4. 高级参数（可折叠） */}
            <section className="grid gap-2">
              <button
                type="button"
                onClick={() => setAdvancedOpen((v) => !v)}
                className="flex w-full items-center justify-between py-0.5 text-left text-xs font-semibold text-foreground hover:text-primary"
              >
                <span className="flex items-center gap-1.5">
                  <SlidersHorizontal className="size-3.5" />
                  高级推理参数与算力选择
                </span>
                {advancedOpen ? (
                  <ChevronDown className="size-4 text-muted-foreground" />
                ) : (
                  <ChevronRight className="size-4 text-muted-foreground" />
                )}
              </button>

              {advancedOpen && (
                <div className="grid gap-3 rounded-lg border bg-muted/25 p-3">
                  {!isClassifyTask && (
                    <div className="grid gap-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-muted-foreground">NMS IoU 阈值</span>
                        <span className="font-mono tabular-nums">
                          {iou.toFixed(2)}
                        </span>
                      </div>
                      <Slider
                        min={0.1}
                        max={0.95}
                        step={0.05}
                        value={[iou]}
                        onValueChange={([v]) => setIou(Number(v.toFixed(2)))}
                      />
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <div className="grid gap-1">
                      <Label className="text-[11px] text-muted-foreground">
                        输入尺寸 (imgsz)
                      </Label>
                      <Select
                        value={imgsz === null ? "auto" : String(imgsz)}
                        onValueChange={(v) =>
                          setImgsz(v === "auto" ? null : Number.parseInt(v, 10))
                        }
                      >
                        <SelectTrigger className="h-8 w-full text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="auto">
                            跟随训练
                            {selectedModel?.info.image_size
                              ? ` (${selectedModel.info.image_size})`
                              : ""}
                          </SelectItem>
                          {IMGSZ_PRESETS.map((sz) => (
                            <SelectItem key={sz} value={String(sz)}>
                              {sz} × {sz}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>

                    {!isClassifyTask && (
                      <div className="grid gap-1">
                        <Label className="text-[11px] text-muted-foreground">
                          最大检测数
                        </Label>
                        <Input
                          type="number"
                          min={1}
                          max={1000}
                          value={maxDetDraft}
                          onChange={(e) => {
                            const raw = e.target.value
                            setMaxDetDraft(raw)
                            const v = Number.parseInt(raw, 10)
                            if (Number.isFinite(v) && v >= 1 && v <= 1000) {
                              setMaxDet(v)
                            }
                          }}
                          onBlur={() => commitMaxDet(maxDetDraft)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              commitMaxDet(maxDetDraft)
                              e.currentTarget.blur()
                            }
                          }}
                          className="h-8 font-mono text-xs tabular-nums"
                        />
                      </div>
                    )}
                  </div>

                  {showDualHeadControl && !isClassifyTask && (
                    <div className="grid gap-1">
                      <Label className="text-[11px] text-muted-foreground">
                        双检测头推理分支
                      </Label>
                      <Select
                        value={postprocess}
                        onValueChange={(v) =>
                          setPostprocess(v as InferencePostprocess)
                        }
                      >
                        <SelectTrigger className="h-8 w-full text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="auto">自动（跟随训练配置）</SelectItem>
                          <SelectItem value="nms">One-to-Many + NMS</SelectItem>
                          <SelectItem value="end2end">
                            端到端无 NMS (End2End)
                          </SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  )}

                  <div className="grid gap-1">
                    <Label className="flex items-center gap-1 text-[11px] text-muted-foreground">
                      <Server className="size-3" />
                      计算节点
                    </Label>
                    <Select
                      value={nodeId === null ? "auto" : String(nodeId)}
                      onValueChange={handleSelectNode}
                    >
                      <SelectTrigger className="h-8 w-full text-xs">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="auto">
                          自动选择（优先热驻留 / 最空闲显存）
                        </SelectItem>
                        {readyWorkerNodes.map((n) => (
                          <SelectItem key={n.id} value={String(n.id)}>
                            {n.name}
                            {n.warm_model?.state === "ready"
                              ? ` · 热驻留 ${n.warm_model.device}`
                              : ""}
                          </SelectItem>
                        ))}
                        {nodeId !== null && selectedComputeNode === null && (
                          <SelectItem value={String(nodeId)} disabled>
                            {offlineSelectedNode?.name ?? `节点 #${nodeId}`}（当前离线）
                          </SelectItem>
                        )}
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="grid gap-1">
                    <Label className="flex items-center gap-1 text-[11px] text-muted-foreground">
                      <Cpu className="size-3" />
                      推理显卡 / 设备
                    </Label>
                    <Select value={device} onValueChange={setDevice}>
                      <SelectTrigger className="h-8 w-full text-xs">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="auto">
                          自动选择最空闲 GPU（自动避开已占用卡）
                        </SelectItem>
                        {deviceGpuOptions.map((opt) => (
                          <SelectItem key={opt.value} value={opt.value}>
                            {opt.label}
                          </SelectItem>
                        ))}
                        <SelectItem value="cpu">仅使用 CPU</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="flex items-center justify-between pt-1">
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 px-2 text-[11px] text-muted-foreground"
                      onClick={() => {
                        setIou(DEFAULT_IOU)
                        setImgsz(null)
                        setMaxDet(DEFAULT_MAX_DET)
                        setMaxDetDraft(String(DEFAULT_MAX_DET))
                        setPostprocess("auto")
                        setNodeId(null)
                        setDevice("auto")
                      }}
                    >
                      <RotateCcw className="size-3" />
                      恢复默认
                    </Button>
                    {selectedItem && (
                      <Button
                        size="sm"
                        className="h-7 px-2.5 text-[11px]"
                        disabled={!selectedModelId || isProcessingQueue}
                        onClick={() => rerunItems([selectedItem.id])}
                      >
                        <Play className="size-3" />
                        应用并重跑当前图
                      </Button>
                    )}
                  </div>
                </div>
              )}
            </section>

            {/* 5. 当前图片耗时与运行信息 */}
            {selectedItem && activeResult && (
              <>
                <Separator />
                <section className="grid gap-2">
                  <div className="flex items-center justify-between">
                    <Label className="text-xs font-semibold">性能与运行信息</Label>
                    <div className="flex items-center gap-1">
                      <Badge
                        variant="outline"
                        className="h-4 px-1.5 font-mono text-[10px] font-normal"
                      >
                        {taskLabel(activeResult.task)}
                      </Badge>
                      {activeResult.used_end2end && (
                        <Badge
                          variant="secondary"
                          className="h-4 px-1.5 text-[10px] font-normal"
                        >
                          End2End
                        </Badge>
                      )}
                    </div>
                  </div>
                  <div className="grid grid-cols-4 gap-1.5 rounded-lg bg-muted/50 p-2 text-center">
                    <div>
                      <div className="text-[10px] text-muted-foreground">
                        预处理
                      </div>
                      <div className="font-mono text-xs font-semibold tabular-nums">
                        {formatDurationMs(activeResult.speed.preprocess_ms)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-muted-foreground">
                        推理
                      </div>
                      <div className="font-mono text-xs font-semibold tabular-nums text-primary">
                        {formatDurationMs(activeResult.speed.inference_ms)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-muted-foreground">
                        后处理
                      </div>
                      <div className="font-mono text-xs font-semibold tabular-nums">
                        {formatDurationMs(activeResult.speed.postprocess_ms)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-muted-foreground">
                        FPS
                      </div>
                      <div className="font-mono text-xs font-semibold tabular-nums">
                        {activeResult.speed.total_ms > 0
                          ? (1000 / activeResult.speed.total_ms).toFixed(0)
                          : "—"}
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-muted-foreground">
                    <span className="truncate">
                      {activeResult.device_name || activeResult.device}
                    </span>
                    <span className="font-mono tabular-nums">
                      输入 {activeResult.imgsz[0]}×{activeResult.imgsz[1]} ·{" "}
                      {formatBytes(selectedItem.size)}
                    </span>
                  </div>
                </section>
              </>
            )}

            {/* 6. 检测目标列表 / 分类概率条 */}
            {selectedItem && activeResult && (
              <>
                <Separator />
                <section className="grid gap-2">
                  <div className="flex items-center justify-between">
                    <Label className="text-xs font-semibold">
                      {activeResult.task === "classify"
                        ? `分类预测 Top-${filteredCurrent.classifications.length}`
                        : `检出目标 (${formatNumber(filteredCurrent.visibleDetections.length)})`}
                    </Label>
                    <div className="flex items-center gap-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-6 gap-1 px-1.5 text-[11px]"
                        onClick={() => void handleExportCurrentPng()}
                      >
                        <ImageDown className="size-3.5" />
                        PNG
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-6 gap-1 px-1.5 text-[11px]"
                        onClick={handleExportCurrentJson}
                      >
                        <FileJson className="size-3.5" />
                        JSON
                      </Button>
                    </div>
                  </div>

                  {activeResult.truncated && activeResult.task !== "classify" && (
                    <div className="flex items-center gap-1.5 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-800 dark:text-amber-300">
                      <AlertTriangle className="size-3.5 shrink-0" />
                      <span>
                        低置信度候选已达上限（{activeResult.max_det}），如需保留更多目标可调大最大检测数
                      </span>
                    </div>
                  )}

                  {activeResult.task === "classify" ? (
                    filteredCurrent.classifications.length === 0 ? (
                      <p className="py-4 text-center text-xs text-muted-foreground">
                        未返回分类结果
                      </p>
                    ) : (
                      <div className="grid gap-2">
                        {filteredCurrent.classifications.map((cls, idx) => {
                          const pct = Math.max(
                            0,
                            Math.min(100, cls.confidence * 100)
                          )
                          return (
                            <div key={cls.class_id} className="grid gap-1">
                              <div className="flex items-center justify-between text-xs">
                                <span
                                  className={cn(
                                    "truncate",
                                    idx === 0 && "font-semibold text-primary"
                                  )}
                                >
                                  #{idx + 1} {cls.label}
                                </span>
                                <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
                                  {pct.toFixed(2)}%
                                </span>
                              </div>
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                                <div
                                  className="h-full rounded-full transition-all"
                                  style={{
                                    width: `${pct}%`,
                                    backgroundColor: colorForClass(
                                      cls.class_id,
                                      cls.label
                                    ),
                                  }}
                                />
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    )
                  ) : filteredCurrent.visibleDetections.length === 0 ? (
                    <div className="rounded-lg border border-dashed py-6 text-center text-xs text-muted-foreground">
                      当前置信度阈值（{conf.toFixed(2)}）下无检出目标
                    </div>
                  ) : (
                    <div className="grid gap-1">
                      {filteredCurrent.visibleDetections.map((det, idx) => {
                        const color = colorForClass(det.class_id, det.label)
                        const active = highlightedIndex === idx
                        const boxW = Math.max(
                          0,
                          Math.round(det.bbox[2] - det.bbox[0])
                        )
                        const boxH = Math.max(
                          0,
                          Math.round(det.bbox[3] - det.bbox[1])
                        )
                        return (
                          <button
                            key={`${idx}-${det.class_id}-${det.bbox[0]}`}
                            type="button"
                            onMouseEnter={() =>
                              selectedItem &&
                              setHoveredDet({ itemId: selectedItem.id, idx })
                            }
                            onMouseLeave={() => setHoveredDet(null)}
                            onClick={() =>
                              selectedItem &&
                              setPinnedDet((prev) =>
                                prev?.itemId === selectedItem.id &&
                                prev.idx === idx
                                  ? null
                                  : { itemId: selectedItem.id, idx }
                              )
                            }
                            className={cn(
                              "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-xs transition-colors",
                              active
                                ? "border-primary bg-primary/10"
                                : "border-transparent bg-muted/35 hover:border-border hover:bg-muted/70"
                            )}
                          >
                            <div className="flex min-w-0 items-center gap-2">
                              <span
                                className="size-2.5 shrink-0 rounded-full"
                                style={{ backgroundColor: color }}
                              />
                              <div className="min-w-0">
                                <div className="truncate font-medium">
                                  {det.label}
                                </div>
                                <div className="font-mono text-[10px] text-muted-foreground tabular-nums">
                                  {boxW}×{boxH}px
                                  {det.angle !== undefined
                                    ? ` · ${((det.angle * 180) / Math.PI).toFixed(1)}°`
                                    : ""}
                                  {det.polygons && det.polygons.length > 0
                                    ? " · 掩码"
                                    : ""}
                                  {det.keypoints && det.keypoints.length > 0
                                    ? ` · ${det.keypoints.length}点`
                                    : ""}
                                </div>
                              </div>
                            </div>
                            <Badge
                              variant="secondary"
                              className="shrink-0 font-mono text-[11px] tabular-nums"
                            >
                              {(det.confidence * 100).toFixed(1)}%
                            </Badge>
                          </button>
                        )
                      })}
                    </div>
                  )}
                </section>
              </>
            )}
          </div>
        </div>
      </aside>
    </div>
  )
}
