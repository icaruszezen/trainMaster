import { useEffect, useMemo, useRef, useState } from "react"
import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import {
  AlertCircle,
  CheckCircle2,
  Code2,
  Cpu,
  Image as ImageIcon,
  Layers,
  Play,
  Terminal,
  Upload,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  datasetsQuery,
  fileUrl,
  imagesQuery,
  type ImageFilters,
} from "@/features/datasets/api"
import { flattenImagePages } from "@/features/datasets/images"
import {
  getPrelabelInvocation,
  invokePrelabelModel,
  prelabelServeNodesQuery,
  type Invocation,
  type InvokeInput,
  type ServeNodeSummary,
} from "@/features/prelabel/api"
import {
  DEFAULT_HEATMAP_OPACITY,
  HeatmapControlBar,
  type HeatmapViewMode,
} from "@/features/prelabel/components/heatmap-controls"
import { OpenCVCodeEditor } from "@/features/prelabel/components/opencv-code-editor"
import {
  DEFAULT_OPENCV_STARTER_CODE,
  findOpenCVTemplate,
  OPENCV_CODE_TEMPLATES,
  OPENCV_TEMPLATE_CATEGORY_LABELS,
  type OpenCVTemplateCategory,
} from "@/features/prelabel/components/opencv-templates"
import { PrelabelCanvas } from "@/features/prelabel/components/prelabel-canvas"
import { projectResultToOriginalSpace } from "@/features/prelabel/coord-transform"

type Props = {
  open: boolean
  onOpenChange: (open: boolean) => void
  nodeTitle?: string
  params: Record<string, unknown>
  onChangeParams: (next: Record<string, unknown>) => void
  onTemplateApplied?: (recommendedOutputs: string[]) => void
  onApplyTemplate?: (
    nextParams: Record<string, unknown>,
    recommendedOutputs: string[]
  ) => void
  readOnly?: boolean
  defaultNodeId?: number | null
  serveNodes?: ServeNodeSummary[]
}

const ALL_IMAGES: ImageFilters = { status: "all", label: "", q: "" }
const AUTO_NODE = "__auto__"

function readFileAsDataURL(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result ?? ""))
    reader.onerror = () => reject(new Error("读取本地图片失败"))
    reader.readAsDataURL(file)
  })
}

export function OpenCVTestDialog({
  open,
  onOpenChange,
  nodeTitle = "OpenCV 节点",
  params,
  onChangeParams,
  onTemplateApplied,
  onApplyTemplate,
  readOnly = false,
  defaultNodeId = null,
  serveNodes: externalNodes,
}: Props) {
  const dsQuery = useQuery({ ...datasetsQuery(), enabled: open })
  const nodesQuery = useQuery({
    ...prelabelServeNodesQuery(),
    enabled: open && !externalNodes,
  })
  const datasets = useMemo(() => dsQuery.data?.items ?? [], [dsQuery.data?.items])
  const serveNodes = useMemo(
    () => externalNodes ?? nodesQuery.data?.items ?? [],
    [externalNodes, nodesQuery.data?.items]
  )
  const onlineNodes = useMemo(
    () => serveNodes.filter((n) => n.online),
    [serveNodes]
  )

  const [sourceMode, setSourceMode] = useState<"dataset" | "upload">("dataset")
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null)
  const [selectedImageId, setSelectedImageId] = useState<number | null>(null)
  const [uploadDataUrl, setUploadDataUrl] = useState<string>("")
  const [uploadName, setUploadName] = useState<string>("")
  const [uploadDims, setUploadDims] = useState<{ width: number; height: number } | null>(null)
  const [refUploadDataUrl, setRefUploadDataUrl] = useState<string>("")
  const [refUploadName, setRefUploadName] = useState<string>("")
  const [promptText, setPromptText] = useState<string>(
    String(params.prompt ?? "")
  )
  const [targetNodeId, setTargetNodeId] = useState<string>(
    defaultNodeId && defaultNodeId > 0 ? String(defaultNodeId) : AUTO_NODE
  )

  const [running, setRunning] = useState(false)
  const [invocation, setInvocation] = useState<Invocation | null>(null)
  const [resultTab, setResultTab] = useState<"visual" | "structured" | "logs">(
    "visual"
  )
  const [imageViewMode, setImageViewMode] = useState<
    "output" | "original" | "split"
  >("output")
  const [heatmapMode, setHeatmapMode] = useState<HeatmapViewMode>("overlay")
  const [heatmapOpacity, setHeatmapOpacity] = useState(DEFAULT_HEATMAP_OPACITY)
  const [showMask, setShowMask] = useState(true)

  const [userParamsDraft, setUserParamsDraft] = useState<string | null>(null)
  const [userParamsError, setUserParamsError] = useState<string>("")

  const fileInputRef = useRef<HTMLInputElement>(null)
  const refFileInputRef = useRef<HTMLInputElement>(null)
  const pollRunIdRef = useRef(0)

  // Synchronize open / defaultNodeId state changes cleanly during render (React 19 pattern).
  const [prevOpen, setPrevOpen] = useState(open)
  const [prevDefaultNodeId, setPrevDefaultNodeId] = useState(defaultNodeId)
  if (open !== prevOpen || defaultNodeId !== prevDefaultNodeId) {
    setPrevOpen(open)
    setPrevDefaultNodeId(defaultNodeId)
    if (!open) {
      setRunning(false)
    } else {
      setUserParamsDraft(null)
      setUserParamsError("")
      setPromptText(String(params.prompt ?? ""))
      setTargetNodeId(
        defaultNodeId && defaultNodeId > 0 ? String(defaultNodeId) : AUTO_NODE
      )
    }
  }

  // Cancel any in-flight polling loops on close or unmount.
  useEffect(() => {
    if (!open) {
      pollRunIdRef.current += 1
    }
  }, [open])

  useEffect(() => {
    return () => {
      pollRunIdRef.current += 1
    }
  }, [])

  const datasetId = selectedDatasetId ?? datasets[0]?.id ?? null

  const imagesQ = useInfiniteQuery({
    ...imagesQuery(datasetId ?? 0, ALL_IMAGES),
    enabled: open && sourceMode === "dataset" && datasetId !== null,
  })
  const datasetImages = useMemo(
    () => flattenImagePages(imagesQ.data?.pages),
    [imagesQ.data?.pages]
  )

  const imageId =
    selectedImageId !== null &&
    datasetImages.some((im) => im.id === selectedImageId)
      ? selectedImageId
      : (datasetImages[0]?.id ?? null)

  const userParamsText =
    userParamsDraft ?? JSON.stringify(params.user_params ?? {}, null, 2)

  const code = String(params.code ?? DEFAULT_OPENCV_STARTER_CODE)
  const templateKey = String(params.template_key ?? "passthrough")
  const timeoutSec = Number(params.timeout_seconds ?? 30)

  const setParamField = (key: string, value: unknown) => {
    if (readOnly) return
    onChangeParams({ ...params, [key]: value })
  }

  const applyTemplate = (key: string) => {
    if (readOnly) return
    const tpl = findOpenCVTemplate(key)
    if (!tpl) return
    const nextUserParams = { ...tpl.defaultUserParams }
    const nextParams: Record<string, unknown> = {
      ...params,
      template_key: tpl.key,
      code: tpl.code,
      user_params: nextUserParams,
    }
    setUserParamsDraft(null)
    setUserParamsError("")
    if (onApplyTemplate) {
      onApplyTemplate(nextParams, tpl.recommendedOutputs)
    } else {
      onChangeParams(nextParams)
      onTemplateApplied?.(tpl.recommendedOutputs)
    }
    toast.success(`已载入模板：${tpl.name}`)
  }

  const handleUserParamsTextChange = (raw: string) => {
    setUserParamsDraft(raw)
    if (readOnly) return
    const trimmed = raw.trim()
    if (!trimmed) {
      setUserParamsError("")
      setParamField("user_params", {})
      return
    }
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        setUserParamsError("user_params 必须为 JSON 对象（例如 {\"min_area\": 120}）")
        return
      }
      setUserParamsError("")
      setParamField("user_params", parsed as Record<string, unknown>)
    } catch (err) {
      setUserParamsError(
        err instanceof Error ? `JSON 格式错误：${err.message}` : "JSON 格式错误"
      )
    }
  }

  const selectedDatasetImage =
    sourceMode === "dataset"
      ? datasetImages.find((im) => im.id === imageId) ?? null
      : null

  const originalImageSrc =
    sourceMode === "upload"
      ? uploadDataUrl
      : datasetId && selectedDatasetImage
        ? fileUrl(datasetId, selectedDatasetImage)
        : ""
  const originalImageDims = useMemo(() => {
    if (sourceMode === "upload") return uploadDims
    if (selectedDatasetImage) {
      return {
        width: selectedDatasetImage.width,
        height: selectedDatasetImage.height,
      }
    }
    return null
  }, [sourceMode, uploadDims, selectedDatasetImage])

  const result = invocation?.result ?? null
  const outputImageSrc = result?.output_image_b64
    ? `data:image/png;base64,${result.output_image_b64}`
    : ""
  const heatmapSrc = result?.heatmap_b64
    ? `data:image/png;base64,${result.heatmap_b64}`
    : ""
  const maskOverlaySrc = result?.mask_overlay_b64
    ? `data:image/png;base64,${result.mask_overlay_b64}`
    : ""

  const originalProjection = useMemo(
    () =>
      projectResultToOriginalSpace(
        invocation?.status === "succeeded" ? result : null,
        originalImageDims ?? undefined
      ),
    [invocation?.status, result, originalImageDims]
  )

  const handleRunTest = async () => {
    if (userParamsError) {
      toast.error("请先修正自定义参数 JSON 格式")
      return
    }
    if (!code.trim()) {
      toast.error("OpenCV 脚本代码不能为空")
      return
    }
    const clampedTimeout = Math.max(1, Math.min(120, Number(timeoutSec) || 30))
    const req: InvokeInput = {
      params: {
        ...params,
        code,
        prompt: promptText,
      },
      wait_seconds: Math.min(60, Math.max(15, clampedTimeout + 10)),
    }
    if (sourceMode === "upload") {
      if (!uploadDataUrl) {
        toast.error("请先上传一张测试图片")
        return
      }
      req.image_b64 = uploadDataUrl
    } else {
      if (!datasetId || !imageId) {
        toast.error("请先选择数据集与测试图片")
        return
      }
      req.dataset_id = datasetId
      req.image_id = imageId
    }
    if (refUploadDataUrl) {
      req.reference_b64 = refUploadDataUrl
    }
    if (targetNodeId !== AUTO_NODE) {
      const nid = Number(targetNodeId)
      if (Number.isFinite(nid) && nid > 0) {
        req.node_id = nid
      }
    }
    req.device = "cpu"

    const runId = ++pollRunIdRef.current
    const maxPolls = Math.max(60, Math.ceil(clampedTimeout) + 25)
    setRunning(true)
    setInvocation(null)
    try {
      let inv = await invokePrelabelModel("opencv", req)
      if (pollRunIdRef.current !== runId) return
      setInvocation(inv)
      let polls = 0
      while (
        (inv.status === "queued" || inv.status === "running") &&
        polls < maxPolls
      ) {
        await new Promise((r) => setTimeout(r, 1000))
        if (pollRunIdRef.current !== runId) return
        inv = await getPrelabelInvocation(inv.id)
        if (pollRunIdRef.current !== runId) return
        setInvocation(inv)
        polls++
      }
      if (inv.status === "succeeded") {
        toast.success(
          `试跑完成：检出 ${inv.result?.boxes?.length ?? 0} 个框（${inv.result?.elapsed_seconds?.toFixed(2) ?? "0.00"}s）`
        )
        setResultTab("visual")
        setImageViewMode(inv.result?.output_image_b64 ? "output" : "original")
      } else if (inv.status === "failed") {
        toast.error(inv.error || "OpenCV 脚本执行失败")
        setResultTab("logs")
      } else {
        toast.warning("任务仍在排队等待算力节点接单，请确认已有在线算力节点")
      }
    } catch (err) {
      if (pollRunIdRef.current !== runId) return
      toast.error(err instanceof Error ? err.message : "发起单图试跑失败")
    } finally {
      if (pollRunIdRef.current === runId) {
        setRunning(false)
      }
    }
  }

  const templateGroups: OpenCVTemplateCategory[] = [
    "starter",
    "preprocess",
    "detect",
    "postprocess",
  ]

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex h-[88vh] max-w-[1320px] flex-col gap-0 overflow-hidden p-0 sm:max-w-[1320px]">
        <DialogHeader className="flex flex-row items-center justify-between gap-4 border-b px-5 py-3.5">
          <div className="min-w-0">
            <DialogTitle className="flex items-center gap-2 text-base">
              <Code2 className="size-4 text-cyan-600" />
              <span>{nodeTitle} · Python / OpenCV 代码工作台与单图试跑</span>
              <Badge variant="outline" className="font-mono text-[10px]">
                tm_cv 标准契约
              </Badge>
            </DialogTitle>
            <DialogDescription className="mt-0.5 text-xs">
              编写符合 <code className="font-mono">def run(inputs, params, ctx) -&gt; dict</code> 的 OpenCV 代码并直接在算力节点试跑，实时校验输出图、检测框、Mask、热图、坐标变换与日志。
            </DialogDescription>
          </div>
          <div className="flex shrink-0 items-center gap-2 pr-6">
            <Select value={targetNodeId} onValueChange={setTargetNodeId}>
              <SelectTrigger className="h-8 w-44 text-xs">
                <SelectValue placeholder="自动调度节点" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={AUTO_NODE}>
                  自动调度 ({onlineNodes.length} 在线)
                </SelectItem>
                {onlineNodes.map((n) => (
                  <SelectItem key={n.id} value={String(n.id)}>
                    <span className="inline-flex items-center gap-1.5">
                      <Cpu className="size-3 text-emerald-600" />
                      {n.name}
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Button
              type="button"
              size="sm"
              className="gap-1.5"
              disabled={running}
              onClick={() => void handleRunTest()}
            >
              {running ? (
                <Spinner className="size-3.5" />
              ) : (
                <Play className="size-3.5" />
              )}
              {running ? "正在算力节点执行…" : "运行单图试跑"}
            </Button>
          </div>
        </DialogHeader>

        <div className="grid min-h-0 flex-1 grid-cols-1 divide-y lg:grid-cols-12 lg:divide-x lg:divide-y-0">
          {/* LEFT PANE: Code Editor & Custom Params */}
          <div className="flex min-h-0 flex-col gap-3 overflow-y-auto p-4 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Label className="text-xs font-semibold">内置算法模板</Label>
                <Select
                  disabled={readOnly}
                  value={templateKey}
                  onValueChange={applyTemplate}
                >
                  <SelectTrigger className="h-8 w-64 text-xs">
                    <SelectValue placeholder="选择内置 OpenCV 模板…" />
                  </SelectTrigger>
                  <SelectContent>
                    {templateGroups.map((cat) => (
                      <SelectGroup key={cat}>
                        <SelectLabel className="text-[10px]">
                          {OPENCV_TEMPLATE_CATEGORY_LABELS[cat]}
                        </SelectLabel>
                        {OPENCV_CODE_TEMPLATES.filter(
                          (t) => t.category === cat
                        ).map((tpl) => (
                          <SelectItem key={tpl.key} value={tpl.key}>
                            {tpl.name}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <Label className="text-muted-foreground">超时(秒)</Label>
                <Input
                  type="number"
                  disabled={readOnly}
                  min={1}
                  max={120}
                  className="h-8 w-20 text-xs tabular-nums"
                  value={timeoutSec}
                  onChange={(e) =>
                    setParamField(
                      "timeout_seconds",
                      Math.max(1, Math.min(120, Number(e.target.value) || 30))
                    )
                  }
                />
              </div>
            </div>

            <OpenCVCodeEditor
              value={code}
              onChange={(next) => setParamField("code", next)}
              disabled={readOnly}
              minHeight={340}
              maxHeight={0}
              className="min-h-[340px] flex-1"
            />

            <div className="grid gap-1.5">
              <div className="flex items-center justify-between">
                <Label className="text-xs font-medium">
                  自定义脚本参数 JSON（传入 <code className="font-mono">params</code>）
                </Label>
                {userParamsError ? (
                  <span className="text-[11px] text-destructive">
                    {userParamsError}
                  </span>
                ) : (
                  <span className="text-[11px] text-muted-foreground">
                    例如 {"{\"blur_kernel\": 5, \"min_area\": 120}"}
                  </span>
                )}
              </div>
              <textarea
                disabled={readOnly}
                rows={4}
                spellCheck={false}
                value={userParamsText}
                onChange={(e) => handleUserParamsTextChange(e.target.value)}
                className="w-full rounded-md border bg-muted/30 px-3 py-2 font-mono text-xs outline-none focus:border-primary"
              />
            </div>
          </div>

          {/* RIGHT PANE: Test Image Picker & Standardized Output Inspector */}
          <div className="flex min-h-0 flex-col gap-3 overflow-y-auto bg-muted/10 p-4 lg:col-span-5">
            {/* Test Input Card */}
            <div className="grid gap-2.5 rounded-lg border bg-card p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-xs font-semibold">
                  <ImageIcon className="size-3.5 text-sky-600" />
                  测试输入图片
                </span>
                <div className="flex items-center gap-1 rounded-md border bg-muted/40 p-0.5 text-[11px]">
                  <button
                    type="button"
                    className={`rounded px-2 py-0.5 ${
                      sourceMode === "dataset"
                        ? "bg-background font-medium shadow-xs"
                        : "text-muted-foreground"
                    }`}
                    onClick={() => setSourceMode("dataset")}
                  >
                    数据集选图
                  </button>
                  <button
                    type="button"
                    className={`rounded px-2 py-0.5 ${
                      sourceMode === "upload"
                        ? "bg-background font-medium shadow-xs"
                        : "text-muted-foreground"
                    }`}
                    onClick={() => setSourceMode("upload")}
                  >
                    本地上传
                  </button>
                </div>
              </div>

              {sourceMode === "dataset" ? (
                <div className="grid grid-cols-2 gap-2">
                  <Select
                    value={datasetId ? String(datasetId) : ""}
                    onValueChange={(v) => {
                      setSelectedDatasetId(Number(v))
                      setSelectedImageId(null)
                    }}
                  >
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue placeholder="选择数据集…" />
                    </SelectTrigger>
                    <SelectContent>
                      {datasets.map((d) => (
                        <SelectItem key={d.id} value={String(d.id)}>
                          {d.name} ({d.image_count})
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>

                  <Select
                    value={imageId ? String(imageId) : ""}
                    onValueChange={(v) => setSelectedImageId(Number(v))}
                    disabled={!datasetId || datasetImages.length === 0}
                  >
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue placeholder="选择图片…" />
                    </SelectTrigger>
                    <SelectContent>
                      {datasetImages.slice(0, 80).map((im) => (
                        <SelectItem key={im.id} value={String(im.id)}>
                          {im.file_name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              ) : (
                <div className="flex items-center gap-2">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const f = e.target.files?.[0]
                      e.target.value = ""
                      if (!f) return
                      try {
                        const url = await readFileAsDataURL(f)
                        setUploadDataUrl(url)
                        setUploadName(f.name)
                        const probe = new Image()
                        probe.onload = () => {
                          if (probe.naturalWidth > 0 && probe.naturalHeight > 0) {
                            setUploadDims({
                              width: probe.naturalWidth,
                              height: probe.naturalHeight,
                            })
                          }
                        }
                        probe.src = url
                      } catch {
                        toast.error("读取图片失败")
                      }
                    }}
                  />
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    className="gap-1.5"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload className="size-3.5" />
                    选择本地图片
                  </Button>
                  <span className="truncate text-xs text-muted-foreground">
                    {uploadName || "支持 PNG / JPG / BMP"}
                  </span>
                </div>
              )}

              {/* Optional OK Reference + Prompt */}
              <div className="grid grid-cols-2 gap-2 pt-1">
                <div className="flex items-center gap-1.5">
                  <input
                    ref={refFileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const f = e.target.files?.[0]
                      e.target.value = ""
                      if (!f) return
                      try {
                        const url = await readFileAsDataURL(f)
                        setRefUploadDataUrl(url)
                        setRefUploadName(f.name)
                      } catch {
                        toast.error("读取参考图失败")
                      }
                    }}
                  />
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    className="h-7 gap-1 border text-[11px]"
                    onClick={() => refFileInputRef.current?.click()}
                  >
                    <Upload className="size-3" />
                    {refUploadName ? `参考图: ${refUploadName}` : "可选 OK 参考图"}
                  </Button>
                  {refUploadDataUrl && (
                    <Button
                      type="button"
                      size="xs"
                      variant="ghost"
                      className="h-7 px-1.5 text-[11px] text-muted-foreground"
                      onClick={() => {
                        setRefUploadDataUrl("")
                        setRefUploadName("")
                      }}
                    >
                      清除
                    </Button>
                  )}
                </div>
                <Input
                  className="h-7 text-xs"
                  value={promptText}
                  onChange={(e) => setPromptText(e.target.value)}
                  placeholder='可选 inputs["prompt"] 文本…'
                />
              </div>
            </div>

            {/* Execution Status Banner */}
            {invocation && (
              <div
                className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
                  invocation.status === "succeeded"
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200"
                    : invocation.status === "failed"
                      ? "border-destructive/40 bg-destructive/10 text-destructive"
                      : "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200"
                }`}
              >
                <div className="flex min-w-0 items-center gap-1.5">
                  {invocation.status === "succeeded" ? (
                    <CheckCircle2 className="size-4 shrink-0" />
                  ) : invocation.status === "failed" ? (
                    <AlertCircle className="size-4 shrink-0" />
                  ) : (
                    <Spinner className="size-3.5 shrink-0" />
                  )}
                  <span className="truncate font-medium">
                    {invocation.status === "succeeded"
                      ? `执行成功 · ${result?.width ?? 0}×${result?.height ?? 0} · ${result?.boxes?.length ?? 0} 个框`
                      : invocation.status === "failed"
                        ? invocation.error || "执行失败"
                        : `状态：${invocation.status}`}
                  </span>
                </div>
                {result?.elapsed_seconds !== undefined && (
                  <Badge variant="outline" className="shrink-0 tabular-nums text-[10px]">
                    {result.elapsed_seconds.toFixed(2)}s · {result.device || "cpu"}
                  </Badge>
                )}
              </div>
            )}

            {/* Result Viewer Tabs */}
            <Tabs
              value={resultTab}
              onValueChange={(v) =>
                setResultTab(v as "visual" | "structured" | "logs")
              }
              className="flex min-h-0 flex-1 flex-col"
            >
              <TabsList className="grid w-full grid-cols-3">
                <TabsTrigger value="visual" className="gap-1 text-xs">
                  <Layers className="size-3.5" />
                  视觉预览
                </TabsTrigger>
                <TabsTrigger value="structured" className="gap-1 text-xs">
                  <Code2 className="size-3.5" />
                  标准输出
                </TabsTrigger>
                <TabsTrigger value="logs" className="gap-1 text-xs">
                  <Terminal className="size-3.5" />
                  日志 / 堆栈
                </TabsTrigger>
              </TabsList>

              <TabsContent value="visual" className="mt-2.5 flex flex-1 flex-col gap-2">
                {(() => {
                  const viewingOutput =
                    imageViewMode === "output" && Boolean(outputImageSrc)
                  const viewingSplit =
                    imageViewMode === "split" && Boolean(outputImageSrc)
                  const activeHeatmapSrc =
                    viewingOutput ||
                    viewingSplit ||
                    originalProjection.heatmapCompatible
                      ? heatmapSrc
                      : ""
                  const activeMaskOverlaySrc =
                    viewingOutput ||
                    viewingSplit ||
                    originalProjection.maskOverlayCompatible
                      ? maskOverlaySrc
                      : ""

                  return (
                    <>
                      {(outputImageSrc || activeMaskOverlaySrc) && (
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          {outputImageSrc ? (
                            <div className="flex items-center gap-1 rounded-md border bg-muted/40 p-0.5 text-[11px]">
                              {(
                                [
                                  ["output", "处理后输出图"],
                                  ["original", "原图"],
                                  ["split", "并排对比"],
                                ] as const
                              ).map(([m, lbl]) => (
                                <button
                                  key={m}
                                  type="button"
                                  className={`rounded px-2 py-0.5 ${
                                    imageViewMode === m
                                      ? "bg-background font-medium shadow-xs"
                                      : "text-muted-foreground"
                                  }`}
                                  onClick={() => setImageViewMode(m)}
                                >
                                  {lbl}
                                </button>
                              ))}
                            </div>
                          ) : (
                            <span />
                          )}
                          {activeMaskOverlaySrc && (
                            <label className="flex items-center gap-1.5 text-[11px]">
                              <Switch
                                size="sm"
                                checked={showMask}
                                onCheckedChange={setShowMask}
                              />
                              掩码叠加
                            </label>
                          )}
                        </div>
                      )}

                      {activeHeatmapSrc && (
                        <HeatmapControlBar
                          mode={heatmapMode}
                          opacity={heatmapOpacity}
                          onModeChange={setHeatmapMode}
                          onOpacityChange={setHeatmapOpacity}
                          compact
                        />
                      )}

                      {!viewingOutput &&
                        !viewingSplit &&
                        invocation?.status === "succeeded" &&
                        (originalProjection.inverseMapped ||
                          originalProjection.unmappedGeometryWarning) && (
                          <p className="text-[11px] text-muted-foreground">
                            {originalProjection.inverseMapped
                              ? "已按 coord_transform 将输出框/点位自动逆映射回原图坐标系（切换到「处理后输出图」可查看 ROI 空间热图与掩码）。"
                              : "输出图尺寸与原图不同且未返回 coord_transform，原图视角已隐藏未映射的 ROI 叠加层。"}
                          </p>
                        )}

                      {!originalImageSrc ? (
                        <div className="flex flex-1 flex-col items-center justify-center rounded-lg border border-dashed bg-card p-6 text-center text-xs text-muted-foreground">
                          <ImageIcon className="mb-2 size-7 opacity-40" />
                          请选择数据集图片或上传本地图片后点击「运行单图试跑」
                        </div>
                      ) : viewingSplit ? (
                        <div className="grid grid-cols-2 gap-2">
                          <div className="grid gap-1">
                            <span className="text-[11px] font-medium text-muted-foreground">
                              {originalProjection.inverseMapped
                                ? "原始输入图（含逆映射框）"
                                : "原始输入图"}
                            </span>
                            <PrelabelCanvas
                              imageUrl={originalImageSrc}
                              width={originalImageDims?.width}
                              height={originalImageDims?.height}
                              boxes={
                                originalProjection.inverseMapped
                                  ? originalProjection.boxes
                                  : []
                              }
                              points={
                                originalProjection.inverseMapped
                                  ? originalProjection.points
                                  : undefined
                              }
                            />
                          </div>
                          <div className="grid gap-1">
                            <span className="text-[11px] font-medium text-cyan-700 dark:text-cyan-300">
                              OpenCV 输出图 + 标注框
                            </span>
                            <PrelabelCanvas
                              imageUrl={outputImageSrc}
                              width={result?.width}
                              height={result?.height}
                              boxes={result?.boxes ?? []}
                              points={result?.points}
                              maskOverlayUrl={maskOverlaySrc || null}
                              showMaskOverlay={showMask}
                              heatmapUrl={heatmapSrc || null}
                              heatmapMode={heatmapSrc ? heatmapMode : "original"}
                              heatmapOpacity={heatmapOpacity}
                              maxScore={result?.max_score}
                              heatmapModel="opencv"
                              showHeatmapLegend={Boolean(heatmapSrc)}
                            />
                          </div>
                        </div>
                      ) : (
                        <PrelabelCanvas
                          imageUrl={
                            viewingOutput ? outputImageSrc : originalImageSrc
                          }
                          width={
                            viewingOutput
                              ? result?.width
                              : originalImageDims?.width
                          }
                          height={
                            viewingOutput
                              ? result?.height
                              : originalImageDims?.height
                          }
                          boxes={
                            viewingOutput
                              ? (result?.boxes ?? [])
                              : originalProjection.boxes
                          }
                          points={
                            viewingOutput
                              ? result?.points
                              : originalProjection.points
                          }
                          maskOverlayUrl={activeMaskOverlaySrc || null}
                          showMaskOverlay={showMask}
                          heatmapUrl={activeHeatmapSrc || null}
                          heatmapMode={
                            activeHeatmapSrc ? heatmapMode : "original"
                          }
                          heatmapOpacity={heatmapOpacity}
                          maxScore={result?.max_score}
                          heatmapModel="opencv"
                          showHeatmapLegend={Boolean(activeHeatmapSrc)}
                        />
                      )}
                    </>
                  )
                })()}
              </TabsContent>

              <TabsContent
                value="structured"
                className="mt-2.5 flex flex-1 flex-col gap-2.5 overflow-y-auto"
              >
                {!result ? (
                  <div className="rounded-lg border border-dashed bg-card p-6 text-center text-xs text-muted-foreground">
                    试跑成功后将在此展示标准化输出字典（boxes / points / coord_transform / scalars）。
                  </div>
                ) : (
                  <>
                    <div className="grid grid-cols-3 gap-2">
                      <div className="rounded-md border bg-card p-2">
                        <div className="text-[10px] text-muted-foreground">
                          输出尺寸
                        </div>
                        <div className="font-mono text-xs font-semibold">
                          {result.width ?? 0} × {result.height ?? 0}
                        </div>
                      </div>
                      <div className="rounded-md border bg-card p-2">
                        <div className="text-[10px] text-muted-foreground">
                          检测框数量
                        </div>
                        <div className="font-mono text-xs font-semibold">
                          {result.boxes?.length ?? 0}
                        </div>
                      </div>
                      <div className="rounded-md border bg-card p-2">
                        <div className="text-[10px] text-muted-foreground">
                          最高得分 (max_score)
                        </div>
                        <div className="font-mono text-xs font-semibold">
                          {typeof result.max_score === "number"
                            ? result.max_score.toFixed(4)
                            : "—"}
                        </div>
                      </div>
                    </div>

                    {result.scalars && Object.keys(result.scalars).length > 0 && (
                      <div className="grid gap-1.5 rounded-md border bg-card p-2.5">
                        <div className="text-[11px] font-semibold">
                          标量输出（scalars）
                        </div>
                        <div className="grid grid-cols-2 gap-1.5 text-xs">
                          {Object.entries(result.scalars).map(([k, v]) => (
                            <div
                              key={k}
                              className="flex items-center justify-between gap-2 rounded bg-muted/40 px-2 py-1 font-mono text-[11px]"
                            >
                              <span className="truncate text-muted-foreground">
                                {k}
                              </span>
                              <span className="font-semibold text-foreground">
                                {String(v)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {result.coord_transform && (
                      <div className="grid gap-1.5 rounded-md border border-cyan-500/30 bg-cyan-500/5 p-2.5">
                        <div className="flex items-center justify-between text-[11px] font-semibold text-cyan-800 dark:text-cyan-200">
                          <span>坐标变换矩阵（coord_transform）</span>
                          <Badge variant="outline" className="text-[10px]">
                            {result.coord_transform.type}
                          </Badge>
                        </div>
                        <pre className="overflow-x-auto rounded bg-slate-950 p-2 font-mono text-[10px] text-cyan-200">
                          {JSON.stringify(result.coord_transform, null, 2)}
                        </pre>
                      </div>
                    )}

                    <div className="grid gap-1.5 rounded-md border bg-card p-2.5">
                      <div className="text-[11px] font-semibold">
                        检测框与点位 JSON（boxes / points）
                      </div>
                      <pre className="max-h-56 overflow-auto rounded bg-slate-950 p-2.5 font-mono text-[11px] text-slate-100">
                        {JSON.stringify(
                          {
                            boxes: result.boxes ?? [],
                            ...(result.points?.length
                              ? { points: result.points }
                              : {}),
                          },
                          null,
                          2
                        )}
                      </pre>
                    </div>
                  </>
                )}
              </TabsContent>

              <TabsContent
                value="logs"
                className="mt-2.5 flex flex-1 flex-col gap-2 overflow-y-auto"
              >
                {invocation?.status === "failed" && (
                  <div className="grid gap-1.5 rounded-md border border-destructive/40 bg-destructive/5 p-2.5">
                    <div className="text-xs font-semibold text-destructive">
                      {invocation.error || "OpenCV 执行异常"}
                    </div>
                    {invocation.error_detail && (
                      <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2.5 font-mono text-[11px] text-rose-300">
                        {invocation.error_detail}
                      </pre>
                    )}
                  </div>
                )}

                <div className="grid gap-1.5 rounded-md border bg-card p-2.5">
                  <div className="text-[11px] font-semibold">
                    捕获的标准输出（print / stdout）
                  </div>
                  <pre className="min-h-[140px] max-h-64 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2.5 font-mono text-[11px] text-emerald-300">
                    {result?.logs || "（本次执行无 print 输出）"}
                  </pre>
                </div>
              </TabsContent>
            </Tabs>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}
