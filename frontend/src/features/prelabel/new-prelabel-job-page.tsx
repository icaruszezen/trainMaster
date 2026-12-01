import { useMemo, useState } from "react"
import { Link, useLocation, useNavigate } from "react-router"
import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Check,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Maximize2,
  Plus,
  Radio,
  Search,
  Sparkles,
  Star,
  Trash2,
  Zap,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import {
  datasetsQuery,
  datasetVersionsQuery,
  imagesQuery,
  type ImageFilters,
} from "@/features/datasets/api"
import { flattenImagePages, loadMoreImages } from "@/features/datasets/images"
import {
  createPrelabelJob,
  MODEL_LABELS,
  prelabelModelsQuery,
  prelabelPresetsQuery,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  prelabelVLMPresetsQuery,
  type PrelabelBoxSourceKind,
  type PrelabelModelKey,
} from "@/features/prelabel/api"
import { ModelParamsEditor } from "@/features/prelabel/components/model-params-editor"
import { PrelabelImageLightbox } from "@/features/prelabel/components/prelabel-image-lightbox"
import { PrelabelImagePickerGrid } from "@/features/prelabel/components/prelabel-image-picker-grid"
import { projectClassesQuery, projectsQuery } from "@/features/projects/api"
import { reviewsQuery } from "@/features/reviews/api"
import { useDebouncedValue } from "@/hooks/use-debounced-value"
import { formatBytes, formatNumber } from "@/lib/format"

type DraftStep = {
  uid: string
  model: PrelabelModelKey
  params: Record<string, unknown>
  service_id?: number | null
}

let stepUidSeq = 1
function nextUid() {
  return `step-${stepUidSeq++}`
}

export function NewPrelabelJobPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const prefill = (location.state as {
    prefillModel?: PrelabelModelKey
    prefillParams?: Record<string, unknown>
    prefillDatasetId?: number | null
  } | null) ?? null

  const [step, setStep] = useState<1 | 2 | 3>(1)
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [projectId, setProjectId] = useState<number | null>(null)
  const [selectedDatasetIds, setSelectedDatasetIds] = useState<number[]>(() =>
    prefill?.prefillDatasetId ? [prefill.prefillDatasetId] : []
  )
  const [okDatasetIds, setOkDatasetIds] = useState<number[]>([])
  const [okImageIds, setOkImageIds] = useState<number[]>([])
  const [okPrefixText, setOkPrefixText] = useState("")
  const [referenceImageId, setReferenceImageId] = useState<number | null>(null)
  const [browseDatasetId, setBrowseDatasetId] = useState<number | null>(
    prefill?.prefillDatasetId ?? null
  )
  const [browseSearch, setBrowseSearch] = useState("")
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null)
  const debouncedBrowseSearch = useDebouncedValue(browseSearch, 250)
  const browseFilters = useMemo<ImageFilters>(
    () => ({ status: "all", label: "", q: debouncedBrowseSearch.trim() }),
    [debouncedBrowseSearch]
  )

  const [presetKey, setPresetKey] = useState<string>(
    prefill?.prefillModel ? "single_model" : "defect_recommended"
  )
  const [pipeline, setPipeline] = useState<DraftStep[]>(() => {
    if (prefill?.prefillModel) {
      return [
        {
          uid: nextUid(),
          model: prefill.prefillModel,
          params: { ...(prefill.prefillParams ?? {}) },
        },
      ]
    }
    return [
      {
        uid: nextUid(),
        model: "dinov2",
        params: { max_boxes: 3, score_threshold: 0.45, min_area: 120, default_label: "defect" },
      },
      {
        uid: nextUid(),
        model: "vlm",
        params: {
          votes: 2,
          workers: 4,
          drop_rejected: true,
          hint: "正常边缘完整光滑；边缘缺口、裂纹、划痕、凹坑、深色污渍算缺陷，反光和均匀纹理不算。",
        },
      },
      {
        uid: nextUid(),
        model: "sam3",
        params: { mask_mode: "largest", confidence_threshold: 0.5, tighten_boxes: true },
      },
    ]
  })
  const [boxSourceKind, setBoxSourceKind] = useState<PrelabelBoxSourceKind>("none")
  const [boxSourceReviewId, setBoxSourceReviewId] = useState<number | null>(null)
  const [boxSourceVersionIds, setBoxSourceVersionIds] = useState<Record<number, number>>({})
  const [preferService, setPreferService] = useState(true)
  const [targetNodeId, setTargetNodeId] = useState<number | null>(null)
  const [targetDevice, setTargetDevice] = useState<string>("")
  const [submitting, setSubmitting] = useState(false)

  const datasetsQ = useQuery(datasetsQuery())
  const projectsQ = useQuery(projectsQuery())
  const modelsQ = useQuery(prelabelModelsQuery())
  const presetsQ = useQuery(prelabelPresetsQuery())
  const vlmPresetsQ = useQuery(prelabelVLMPresetsQuery())
  const reviewsQ = useQuery(reviewsQuery())
  const servicesQ = useQuery(prelabelServicesQuery())
  const serveNodesQ = useQuery(prelabelServeNodesQuery())

  const classesQ = useQuery({
    ...projectClassesQuery(projectId ?? 0),
    enabled: Boolean(projectId),
  })

  const datasets = useMemo(() => datasetsQ.data?.items ?? [], [datasetsQ.data])
  const projects = projectsQ.data?.items ?? []
  const models = modelsQ.data?.items ?? []
  const presets = presetsQ.data?.items ?? []
  const vlmPresets = vlmPresetsQ.data?.items ?? []
  const reviews = reviewsQ.data?.items ?? []
  const runningServices = useMemo(
    () => (servicesQ.data?.items ?? []).filter((s) => s.status === "running"),
    [servicesQ.data]
  )
  const onlineNodes = useMemo(
    () => (serveNodesQ.data?.items ?? []).filter((n) => n.online),
    [serveNodesQ.data]
  )
  const selectedTargetNode = useMemo(
    () => onlineNodes.find((n) => n.id === targetNodeId) ?? null,
    [onlineNodes, targetNodeId]
  )
  const projectClasses = useMemo(
    () => (classesQ.data?.items ?? []).map((c) => c.name),
    [classesQ.data]
  )

  const activeBrowseId =
    browseDatasetId && selectedDatasetIds.includes(browseDatasetId)
      ? browseDatasetId
      : selectedDatasetIds[0] ?? null

  const browseImagesQ = useInfiniteQuery({
    ...imagesQuery(activeBrowseId ?? 0, browseFilters),
    enabled: Boolean(activeBrowseId),
  })
  const browseImages = useMemo(
    () => flattenImagePages(browseImagesQ.data?.pages),
    [browseImagesQ.data]
  )
  const browseTotal = browseImagesQ.data?.pages[0]?.total ?? browseImages.length
  const effectiveLightboxIndex =
    lightboxIndex !== null && lightboxIndex < browseImages.length
      ? lightboxIndex
      : null

  const firstDatasetVersionsQ = useQuery({
    ...datasetVersionsQuery(selectedDatasetIds[0] ?? 0),
    enabled: boxSourceKind === "dataset_version" && selectedDatasetIds.length > 0,
  })
  const firstDatasetVersions = (firstDatasetVersionsQ.data?.items ?? []).filter(
    (v) => v.status === "ready"
  )

  const selectedDatasets = useMemo(
    () => datasets.filter((d) => selectedDatasetIds.includes(d.id)),
    [datasets, selectedDatasetIds]
  )

  const totalImages = selectedDatasets.reduce((sum, d) => sum + d.image_count, 0)
  const okImagesApprox =
    selectedDatasets
      .filter((d) => okDatasetIds.includes(d.id))
      .reduce((sum, d) => sum + d.image_count, 0) +
    okImageIds.filter((id) => {
      const img = browseImages.find((b) => b.id === id)
      return !img || !okDatasetIds.includes(img.dataset_id)
    }).length

  const firstModel = pipeline[0]?.model
  const firstNeedsBoxes = firstModel === "sam3" || firstModel === "vlm"
  const pipelineNeedsOK = pipeline.some((s) => {
    if (s.model !== "dinov2" && s.model !== "anomalib") return false
    if (s.service_id) {
      const svc = runningServices.find((x) => x.id === s.service_id)
      if (svc && svc.memory_bank_size > 0) return false
    }
    return true
  })

  const toggleDataset = (id: number) => {
    setSelectedDatasetIds((prev) => {
      if (prev.includes(id)) {
        setOkDatasetIds((ok) => ok.filter((x) => x !== id))
        return prev.filter((x) => x !== id)
      }
      if (!browseDatasetId) setBrowseDatasetId(id)
      return [...prev, id]
    })
  }

  const toggleOKDataset = (id: number) => {
    setOkDatasetIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const toggleOKImage = (id: number) => {
    setOkImageIds((prev) => {
      if (prev.includes(id)) {
        if (referenceImageId === id) setReferenceImageId(null)
        return prev.filter((x) => x !== id)
      }
      return [...prev, id]
    })
  }

  const starReference = (id: number) => {
    setReferenceImageId((prev) => (prev === id ? null : id))
    if (!okImageIds.includes(id)) {
      setOkImageIds((prev) => [...prev, id])
    }
  }

  const applyPreset = (key: string) => {
    const found = presets.find((p) => p.key === key)
    if (!found) return
    setPresetKey(found.key)
    setPipeline(
      found.steps.map((st) => ({
        uid: nextUid(),
        model: st.model,
        params: {
          ...st.params,
          ...(st.model === "groundingdino" && projectClasses.length > 0
            ? { caption: projectClasses.join(" . ") }
            : {}),
        },
      }))
    )
    setBoxSourceKind("none")
  }

  const applySingleModel = (modelKey: PrelabelModelKey) => {
    const spec = models.find((m) => m.key === modelKey)
    setPresetKey("single_model")
    setPipeline([
      {
        uid: nextUid(),
        model: modelKey,
        params: {
          ...(spec?.default_params ?? {}),
          ...(modelKey === "groundingdino" && projectClasses.length > 0
            ? { caption: projectClasses.join(" . ") }
            : {}),
        },
      },
    ])
    if (modelKey === "sam3") {
      setBoxSourceKind("dataset_base")
    } else if (modelKey === "vlm") {
      setBoxSourceKind("dataset_base")
    } else {
      setBoxSourceKind("none")
    }
  }

  const addStep = (modelKey: PrelabelModelKey) => {
    const spec = models.find((m) => m.key === modelKey)
    setPresetKey("custom")
    setPipeline((prev) => [
      ...prev,
      { uid: nextUid(), model: modelKey, params: { ...(spec?.default_params ?? {}) } },
    ])
  }

  const moveStep = (idx: number, dir: -1 | 1) => {
    const next = idx + dir
    if (next < 0 || next >= pipeline.length) return
    setPresetKey("custom")
    setPipeline((prev) => {
      const copy = [...prev]
      const [item] = copy.splice(idx, 1)
      copy.splice(next, 0, item)
      return copy
    })
  }

  const removeStep = (idx: number) => {
    setPresetKey("custom")
    setPipeline((prev) => prev.filter((_, i) => i !== idx))
  }

  const handleSubmit = async () => {
    if (selectedDatasetIds.length === 0) {
      toast.error("请至少选择一个数据集")
      return
    }
    if (pipeline.length === 0) {
      toast.error("请至少配置一个模型步骤")
      return
    }
    setSubmitting(true)
    try {
      const okPrefixes = okPrefixText
        .split(/[\n,]/)
        .map((s) => s.trim())
        .filter(Boolean)
        .flatMap((prefix) =>
          selectedDatasetIds.map((dataset_id) => ({ dataset_id, prefix }))
        )

      const job = await createPrelabelJob({
        name: name.trim() || undefined,
        description: description.trim() || undefined,
        project_id: projectId,
        preset_key: presetKey,
        dataset_ids: selectedDatasetIds,
        ok_dataset_ids: okDatasetIds,
        ok_prefixes: okPrefixes,
        ok_image_ids: okImageIds,
        reference_image_id: referenceImageId,
        input_box_source: firstNeedsBoxes
          ? {
              kind: boxSourceKind,
              ...(boxSourceKind === "review" && boxSourceReviewId
                ? { review_id: boxSourceReviewId }
                : {}),
              ...(boxSourceKind === "dataset_version"
                ? { version_ids: boxSourceVersionIds }
                : {}),
            }
          : { kind: "none" },
        prefer_service: preferService,
        ...(targetNodeId ? { target_node_id: targetNodeId } : {}),
        ...(targetDevice ? { target_device: targetDevice } : {}),
        pipeline: pipeline.map((s) => ({
          model: s.model,
          params: s.params,
          ...(s.service_id ? { service_id: s.service_id } : {}),
        })),
      })
      toast.success("预标注任务已创建并开始执行")
      navigate(`/annotation/prelabel/${job.id}`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "创建失败")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto grid w-full max-w-6xl gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Button variant="ghost" size="sm" asChild>
            <Link to="/annotation/prelabel">
              <ArrowLeft className="size-4" />
              返回
            </Link>
          </Button>
          <div>
            <h1 className="text-xl font-semibold">新建预标注任务</h1>
            <p className="text-xs text-muted-foreground">
              选择数据集与 OK 正样本 → 选用推荐流程、单模型或自定义步骤 → 完成后自动生成待复核审图任务
            </p>
          </div>
        </div>

        {/* 步骤条 */}
        <div className="flex items-center gap-2 text-xs">
          {[
            { num: 1 as const, label: "1. 数据与正样本" },
            { num: 2 as const, label: "2. 流程与模型" },
            { num: 3 as const, label: "3. 确认并启动" },
          ].map((item) => (
            <button
              key={item.num}
              type="button"
              onClick={() => setStep(item.num)}
              className={`rounded-full px-3 py-1 font-medium transition ${
                step === item.num
                  ? "bg-primary text-primary-foreground"
                  : step > item.num
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "bg-muted text-muted-foreground"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* 步骤 1: 数据集、项目与 OK 正样本选择 */}
      {step === 1 && (
        <div className="grid gap-5">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2 text-base">
                <Database className="size-4 text-primary" />
                选择数据集与可选关联项目
              </CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="grid gap-1.5">
                  <Label className="text-xs">关联项目（可选，用于类别对齐与审图配色）</Label>
                  <Select
                    value={projectId ? String(projectId) : "none"}
                    onValueChange={(v) => setProjectId(v === "none" ? null : Number(v))}
                  >
                    <SelectTrigger>
                      <SelectValue placeholder="不关联项目" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="none">不关联项目</SelectItem>
                      {projects.map((p) => (
                        <SelectItem key={p.id} value={String(p.id)}>
                          {p.name}（{p.dataset_count} 个数据集）
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  {projectClasses.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-1">
                      {projectClasses.map((c) => (
                        <Badge key={c} variant="secondary" className="text-[11px]">
                          {c}
                        </Badge>
                      ))}
                    </div>
                  )}
                </div>
                <div className="grid gap-1.5">
                  <Label className="text-xs">任务名称（留空自动命名）</Label>
                  <Input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="例如：产线A 边缘缺损自动预标注"
                  />
                </div>
              </div>

              <div className="grid gap-2">
                <div className="flex items-center justify-between text-xs">
                  <Label className="text-xs">勾选参与本次预标注的一个或多个数据集</Label>
                  <span className="text-muted-foreground">
                    已选 {selectedDatasetIds.length} 个数据集，共 {formatNumber(totalImages)} 张图片
                  </span>
                </div>
                <div className="max-h-56 overflow-y-auto rounded-lg border p-2.5">
                  <div className="grid gap-2 sm:grid-cols-2">
                    {datasets.map((d) => {
                      const checked = selectedDatasetIds.includes(d.id)
                      const okAll = okDatasetIds.includes(d.id)
                      return (
                        <div
                          key={d.id}
                          className={`flex items-center justify-between gap-2 rounded-md border p-2.5 text-xs transition ${
                            checked ? "border-primary bg-primary/5" : "bg-card"
                          }`}
                        >
                          <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                            <Checkbox
                              checked={checked}
                              onCheckedChange={() => toggleDataset(d.id)}
                            />
                            <div className="min-w-0">
                              <div className="truncate font-medium">{d.name}</div>
                              <div className="text-[11px] text-muted-foreground">
                                {formatNumber(d.image_count)} 张图片 · 已标 {formatNumber(d.annotated_count)}
                              </div>
                            </div>
                          </label>
                          {checked && (
                            <Button
                              type="button"
                              size="xs"
                              variant={okAll ? "default" : "outline"}
                              className={okAll ? "bg-emerald-600 hover:bg-emerald-700" : ""}
                              onClick={() => toggleOKDataset(d.id)}
                              title="将该数据集全部图片作为 OK 正常品正样本（不进入待测审图）"
                            >
                              {okAll ? "整库 OK 正样本" : "设为整库 OK"}
                            </Button>
                          )}
                        </div>
                      )
                    })}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* OK 正样本细粒度选图器 */}
          {selectedDatasetIds.length > 0 && (
            <Card>
              <CardHeader className="pb-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle className="text-base">
                      挑选 OK 正样本（正常参考图）与 VLM 对照图
                    </CardTitle>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      单击缩略图勾选为 OK 正样本（用于 DINOv2 / Anomalib 建立正常记忆库，建议 20–50
                      张），双击缩略图可全屏查看大图，点击左上角星标指定 1 张作为 VLM 三栏对比参考图；未选中的图片将作为待预标注图片生成审图任务。
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge variant="outline" className="border-emerald-500/40 text-emerald-600">
                      OK 正样本约 {formatNumber(okImagesApprox)} 张
                    </Badge>
                    <Badge variant="secondary">
                      待预标注约 {formatNumber(Math.max(0, totalImages - okImagesApprox))} 张
                    </Badge>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="grid gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <div className="flex flex-wrap gap-1.5">
                    {selectedDatasets.map((d) => (
                      <Button
                        key={d.id}
                        type="button"
                        size="xs"
                        variant={activeBrowseId === d.id ? "default" : "outline"}
                        onClick={() => {
                          setBrowseDatasetId(d.id)
                          setLightboxIndex(null)
                        }}
                      >
                        {d.name}
                        {okDatasetIds.includes(d.id) ? " (整库OK)" : ""}
                      </Button>
                    ))}
                  </div>
                  <div className="ml-auto flex flex-wrap items-center gap-2">
                    <div className="relative w-48 max-w-full">
                      <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                      <Input
                        className="h-7 pl-7 text-xs"
                        value={browseSearch}
                        onChange={(e) => {
                          setBrowseSearch(e.target.value)
                          setLightboxIndex(null)
                        }}
                        placeholder="搜索文件名或路径"
                        aria-label="搜索候选图片"
                      />
                    </div>
                    <Input
                      className="h-7 w-72 max-w-full text-xs"
                      value={okPrefixText}
                      onChange={(e) => setOkPrefixText(e.target.value)}
                      placeholder="按子目录前缀标记 OK（如 ok, normal）"
                    />
                  </div>
                </div>

                {browseImagesQ.isPending ? (
                  <div className="flex items-center justify-center gap-2 rounded-lg border py-10 text-xs text-muted-foreground">
                    <Spinner className="size-4" />
                    正在加载图片…
                  </div>
                ) : browseImages.length === 0 ? (
                  <div className="rounded-md border border-dashed py-8 text-center text-xs text-muted-foreground">
                    {browseSearch.trim() ? "没有匹配该关键词的图片" : "该数据集暂无图片"}
                  </div>
                ) : (
                  <PrelabelImagePickerGrid
                    images={browseImages}
                    maxHeightClassName="max-h-96"
                    gridClassName="grid-cols-4 gap-2 sm:grid-cols-6 md:grid-cols-8"
                    onSelect={(img) => {
                      if (!okDatasetIds.includes(img.dataset_id)) {
                        toggleOKImage(img.id)
                      }
                    }}
                    onPreview={(_, index) => setLightboxIndex(index)}
                    getSelectLabel={(img) =>
                      `勾选或取消 OK 正样本 ${img.file_name}（双击全屏查看）`
                    }
                    tileClassName={(img) => {
                      const isOK =
                        okDatasetIds.includes(img.dataset_id) || okImageIds.includes(img.id)
                      const isRef = referenceImageId === img.id
                      return isRef
                        ? "border-amber-500 ring-2 ring-amber-500/40"
                        : isOK
                          ? "border-emerald-500"
                          : "border-transparent hover:border-muted-foreground/40"
                    }}
                    renderOverlay={(img, _, openPreview) => {
                      const isOK =
                        okDatasetIds.includes(img.dataset_id) || okImageIds.includes(img.id)
                      const isRef = referenceImageId === img.id
                      return (
                        <>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation()
                              starReference(img.id)
                            }}
                            onDoubleClick={(e) => e.stopPropagation()}
                            title="设为 VLM 正常对照参考图"
                            aria-label={`设为 VLM 参考图 ${img.file_name}`}
                            className={`absolute top-1 left-1 z-10 rounded-full p-1 transition ${
                              isRef
                                ? "bg-amber-500 text-white"
                                : "bg-black/55 text-white/80 opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                            }`}
                          >
                            <Star className="size-3" fill={isRef ? "currentColor" : "none"} />
                          </button>
                          {isOK && (
                            <span className="pointer-events-none absolute top-1 right-1 z-10 rounded bg-emerald-600 px-1 text-[10px] font-semibold text-white shadow-xs">
                              OK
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
                            className="absolute right-1 bottom-6 z-10 rounded bg-black/60 p-1 text-white/85 opacity-0 transition hover:bg-black/80 hover:text-white group-hover:opacity-100 focus-visible:opacity-100"
                          >
                            <Maximize2 className="size-3" />
                          </button>
                          <span className="pointer-events-none absolute inset-x-0 bottom-0 z-10 truncate bg-black/65 px-1 py-0.5 text-[10px] text-white">
                            {img.file_name}
                          </span>
                        </>
                      )
                    }}
                    footer={
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                        <span className="tabular-nums">
                          已显示 {formatNumber(browseImages.length)} / 共 {formatNumber(browseTotal)} 张 · 双击任意缩略图可全屏查看
                        </span>
                        {browseImagesQ.hasNextPage && (
                          <Button
                            type="button"
                            size="xs"
                            variant="outline"
                            disabled={browseImagesQ.isFetchingNextPage}
                            onClick={() => void browseImagesQ.fetchNextPage()}
                          >
                            {browseImagesQ.isFetchingNextPage && <Spinner className="size-3" />}
                            {browseImagesQ.isFetchingNextPage ? "加载中…" : "加载更多图片"}
                          </Button>
                        )}
                      </div>
                    }
                  />
                )}

                {activeBrowseId && (
                  <PrelabelImageLightbox
                    datasetId={activeBrowseId}
                    images={browseImages}
                    index={effectiveLightboxIndex}
                    onIndexChange={setLightboxIndex}
                    total={browseTotal}
                    hasMore={browseImagesQ.hasNextPage}
                    onLoadMore={() => loadMoreImages(() => browseImagesQ.fetchNextPage())}
                    renderBadges={(img) => {
                      const isWholeOK = okDatasetIds.includes(img.dataset_id)
                      const isOK = isWholeOK || okImageIds.includes(img.id)
                      const isRef = referenceImageId === img.id
                      return (
                        <>
                          {isOK && (
                            <Badge className="bg-emerald-600 text-[11px] text-white hover:bg-emerald-600">
                              {isWholeOK ? "整库 OK" : "OK 正样本"}
                            </Badge>
                          )}
                          {isRef && (
                            <Badge className="bg-amber-500 text-[11px] text-white hover:bg-amber-500">
                              VLM 参考图
                            </Badge>
                          )}
                        </>
                      )
                    }}
                    renderActions={(img) => {
                      const isWholeOK = okDatasetIds.includes(img.dataset_id)
                      const isOK = isWholeOK || okImageIds.includes(img.id)
                      const isRef = referenceImageId === img.id
                      return (
                        <>
                          <Button
                            type="button"
                            size="xs"
                            variant="ghost"
                            disabled={isWholeOK}
                            onClick={() => toggleOKImage(img.id)}
                            title={
                              isWholeOK
                                ? "该数据集已设为整库 OK 正样本"
                                : "勾选或取消当前图片为 OK 正样本"
                            }
                            className={
                              isOK
                                ? "border border-emerald-500/60 bg-emerald-600/90 text-xs text-white hover:bg-emerald-600"
                                : "border border-white/15 bg-white/5 text-xs text-zinc-100 hover:bg-white/15 hover:text-white"
                            }
                          >
                            <Check className="size-3.5" />
                            {isWholeOK ? "整库 OK" : isOK ? "已选 OK 正样本" : "勾选为 OK 正样本"}
                          </Button>
                          <Button
                            type="button"
                            size="xs"
                            variant="ghost"
                            onClick={() => starReference(img.id)}
                            className={
                              isRef
                                ? "border border-amber-500/60 bg-amber-500/90 text-xs text-white hover:bg-amber-500"
                                : "border border-white/15 bg-white/5 text-xs text-zinc-100 hover:bg-white/15 hover:text-white"
                            }
                          >
                            <Star className="size-3.5" fill={isRef ? "currentColor" : "none"} />
                            {isRef ? "已设为 VLM 参考图" : "设为 VLM 参考图"}
                          </Button>
                        </>
                      )
                    }}
                  />
                )}
              </CardContent>
            </Card>
          )}

          <div className="flex justify-end">
            <Button
              disabled={selectedDatasetIds.length === 0}
              onClick={() => setStep(2)}
            >
              下一步：配置流程与模型
              <ArrowRight className="size-4" />
            </Button>
          </div>
        </div>
      )}

      {/* 步骤 2: 推荐流程 / 单模型 / 自定义步骤编排 */}
      {step === 2 && (
        <div className="grid gap-5">
          {/* 推荐流程预设 */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2 text-base">
                <Sparkles className="size-4 text-primary" />
                快捷入口：推荐流程预设 或 单模型独立运行
              </CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="grid gap-2.5 md:grid-cols-2">
                {presets.map((p) => {
                  const selected = presetKey === p.key
                  return (
                    <button
                      key={p.key}
                      type="button"
                      onClick={() => applyPreset(p.key)}
                      className={`grid gap-1.5 rounded-lg border p-3 text-left transition ${
                        selected
                          ? "border-primary bg-primary/5 ring-1 ring-primary"
                          : "hover:border-primary/40"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-medium">{p.name}</span>
                        <Badge variant={selected ? "default" : "secondary"} className="text-[11px]">
                          {p.badge}
                        </Badge>
                      </div>
                      <p className="text-xs leading-relaxed text-muted-foreground">
                        {p.description}
                      </p>
                    </button>
                  )
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2 border-t pt-3">
                <span className="text-xs font-medium text-muted-foreground">
                  或仅单独调用一个模型：
                </span>
                {models.map((m) => (
                  <Button
                    key={m.key}
                    type="button"
                    size="xs"
                    variant={
                      presetKey === "single_model" &&
                      pipeline.length === 1 &&
                      pipeline[0].model === m.key
                        ? "default"
                        : "outline"
                    }
                    onClick={() => applySingleModel(m.key)}
                  >
                    单跑 {MODEL_LABELS[m.key]}
                  </Button>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* 当首步为 VLM / SAM 3 时选择已有框来源 */}
          {firstNeedsBoxes && (
            <Card className="border-primary/30 bg-primary/5">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">
                  首步为 {MODEL_LABELS[firstModel]} —— 选择已有候选框来源
                </CardTitle>
              </CardHeader>
              <CardContent className="grid gap-3 sm:grid-cols-2">
                <div className="grid gap-1.5">
                  <Label className="text-xs">已有框来源</Label>
                  <Select
                    value={boxSourceKind}
                    onValueChange={(v) => setBoxSourceKind(v as PrelabelBoxSourceKind)}
                  >
                    <SelectTrigger className="bg-background">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {firstModel === "vlm" && (
                        <SelectItem value="none">无框模式（整图 OK/NG 判定）</SelectItem>
                      )}
                      <SelectItem value="dataset_base">数据集基础标注（VOC）</SelectItem>
                      <SelectItem value="dataset_version">数据集已有审图版本</SelectItem>
                      <SelectItem value="review">已有模型审图任务</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                {boxSourceKind === "review" && (
                  <div className="grid gap-1.5">
                    <Label className="text-xs">选择来源审图任务</Label>
                    <Select
                      value={boxSourceReviewId ? String(boxSourceReviewId) : ""}
                      onValueChange={(v) => setBoxSourceReviewId(Number(v))}
                    >
                      <SelectTrigger className="bg-background">
                        <SelectValue placeholder="请选择审图任务" />
                      </SelectTrigger>
                      <SelectContent>
                        {reviews.map((r) => (
                          <SelectItem key={r.id} value={String(r.id)}>
                            #{r.id} {r.name} ({r.counts.total} 张)
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                )}

                {boxSourceKind === "dataset_version" && selectedDatasetIds.length > 0 && (
                  <div className="grid gap-1.5">
                    <Label className="text-xs">
                      选择 {selectedDatasets[0]?.name} 的审图版本
                    </Label>
                    <Select
                      value={
                        boxSourceVersionIds[selectedDatasetIds[0]]
                          ? String(boxSourceVersionIds[selectedDatasetIds[0]])
                          : ""
                      }
                      onValueChange={(v) =>
                        setBoxSourceVersionIds((prev) => ({
                          ...prev,
                          [selectedDatasetIds[0]]: Number(v),
                        }))
                      }
                    >
                      <SelectTrigger className="bg-background">
                        <SelectValue placeholder="请选择审图版本" />
                      </SelectTrigger>
                      <SelectContent>
                        {firstDatasetVersions.map((ver) => (
                          <SelectItem key={ver.id} value={String(ver.id)}>
                            {ver.name} · {ver.note}（{ver.image_count} 张）
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* 自定义编排步骤列表 */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-base">
                  <Layers className="size-4 text-primary" />
                  当前执行流水线（共 {pipeline.length} 步，可自由增删与排序）
                </CardTitle>
                <div className="flex flex-wrap gap-1.5">
                  {models.map((m) => (
                    <Button
                      key={m.key}
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => addStep(m.key)}
                    >
                      <Plus className="size-3" />
                      {MODEL_LABELS[m.key]}
                    </Button>
                  ))}
                </div>
              </div>
            </CardHeader>
            <CardContent className="grid gap-3">
              {pipeline.map((st, idx) => {
                const spec = models.find((m) => m.key === st.model)
                const matchingServices = runningServices.filter((s) => s.model === st.model)
                const boundSvc = st.service_id
                  ? matchingServices.find((s) => s.id === st.service_id) ?? null
                  : null
                return (
                  <div key={st.uid} className="grid gap-3 rounded-lg border bg-card p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge>{idx + 1}</Badge>
                        <span className="font-medium text-sm">
                          {spec?.name ?? MODEL_LABELS[st.model]}
                        </span>
                        {spec && !spec.weights_ready && (
                          <Badge
                            variant="outline"
                            className="border-amber-500/50 text-[11px] text-amber-600"
                          >
                            {spec.execution === "server" ? "待配 VLM 预设" : "权重未就绪"}
                          </Badge>
                        )}
                        {boundSvc && (
                          <Badge
                            variant="outline"
                            className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                          >
                            <Zap className="mr-1 size-3" />
                            常驻：{boundSvc.name}（:{boundSvc.port}）
                          </Badge>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {spec?.execution !== "server" && matchingServices.length > 0 && (
                          <Select
                            value={st.service_id ? String(st.service_id) : "auto"}
                            onValueChange={(v) =>
                              setPipeline((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? {
                                        ...item,
                                        service_id: v === "auto" ? null : Number(v),
                                      }
                                    : item
                                )
                              )
                            }
                          >
                            <SelectTrigger className="h-7 w-56 text-xs">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              <SelectItem value="auto">
                                {preferService &&
                                st.model !== "dinov2" &&
                                st.model !== "anomalib"
                                  ? "跟随全局（自动优先复用常驻）"
                                  : "跟随全局调度"}
                              </SelectItem>
                              {matchingServices.map((svc) => (
                                <SelectItem key={svc.id} value={String(svc.id)}>
                                  ⚡ {svc.name}（{svc.node_name} · {svc.actual_device || svc.device} · :
                                  {svc.port}
                                  {svc.memory_bank_size > 0
                                    ? ` · ${svc.memory_bank_size} 张记忆库`
                                    : ""}
                                  ）
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        )}
                        <Button
                          type="button"
                          size="xs"
                          variant="ghost"
                          disabled={idx === 0}
                          onClick={() => moveStep(idx, -1)}
                        >
                          <ArrowUp className="size-3.5" />
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="ghost"
                          disabled={idx === pipeline.length - 1}
                          onClick={() => moveStep(idx, 1)}
                        >
                          <ArrowDown className="size-3.5" />
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="ghost"
                          className="text-destructive hover:text-destructive"
                          disabled={pipeline.length <= 1}
                          onClick={() => removeStep(idx)}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>
                    <ModelParamsEditor
                      model={st.model}
                      params={st.params}
                      onChange={(nextParams) =>
                        setPipeline((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, params: nextParams } : item
                          )
                        )
                      }
                      vlmPresets={vlmPresets}
                      projectClasses={projectClasses}
                    />
                  </div>
                )
              })}
            </CardContent>
          </Card>

          {/* 计算节点与常驻服务调度 */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-base">
                  <Cpu className="size-4 text-primary" />
                  计算节点与常驻服务调度（可选）
                </CardTitle>
                {runningServices.length > 0 && (
                  <Badge
                    variant="outline"
                    className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                  >
                    <Radio className="mr-1 size-3" />
                    当前 {runningServices.length} 个常驻服务在线
                  </Badge>
                )}
              </div>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="flex items-center justify-between gap-3 rounded-lg border bg-muted/20 px-3.5 py-2.5">
                <div className="grid gap-0.5">
                  <Label htmlFor="prefer-service" className="text-xs font-medium">
                    优先复用运行中的常驻模型服务
                  </Label>
                  <p className="text-[11px] text-muted-foreground">
                    开启后，无状态本地模型步骤（GroundingDINO / SAM 3 / LocateAnything）会自动复用已部署的常驻服务免冷启动；需要按需执行时自动避开常驻占卡 GPU。
                  </p>
                </div>
                <Switch
                  id="prefer-service"
                  checked={preferService}
                  onCheckedChange={setPreferService}
                />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="grid gap-1.5">
                  <Label className="text-xs">按需执行指定训练节点</Label>
                  <Select
                    value={targetNodeId ? String(targetNodeId) : "auto"}
                    onValueChange={(v) => {
                      if (v === "auto") {
                        setTargetNodeId(null)
                        setTargetDevice("")
                      } else {
                        setTargetNodeId(Number(v))
                        setTargetDevice("")
                      }
                    }}
                  >
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="auto">自动调度任意在线节点</SelectItem>
                      {onlineNodes.map((n) => (
                        <SelectItem key={n.id} value={String(n.id)}>
                          {n.name}（{n.gpus.length > 0 ? `${n.gpus.length} 块 GPU` : "CPU"}）
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="grid gap-1.5">
                  <Label className="text-xs">按需执行指定显卡 / 设备</Label>
                  <Select
                    disabled={!selectedTargetNode}
                    value={targetDevice || "auto"}
                    onValueChange={(v) => setTargetDevice(v === "auto" ? "" : v)}
                  >
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue
                        placeholder={
                          selectedTargetNode ? "自动选最空闲显卡" : "请先选择训练节点"
                        }
                      />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="auto">
                        自动选卡（优先避开常驻服务占用卡）
                      </SelectItem>
                      {selectedTargetNode?.gpus.map((g) => (
                        <SelectItem key={g.index} value={`cuda:${g.index}`}>
                          GPU #{g.index} · {g.name}
                          {g.memory_free_bytes != null
                            ? `（空闲 ${formatBytes(g.memory_free_bytes)}）`
                            : ""}
                          {g.services.length > 0 ? ` · 已有 ${g.services.length} 服务` : ""}
                        </SelectItem>
                      ))}
                      {selectedTargetNode && (
                        <SelectItem value="cpu">CPU</SelectItem>
                      )}
                    </SelectContent>
                  </Select>
                </div>
              </div>
            </CardContent>
          </Card>

          <div className="flex justify-between">
            <Button variant="outline" onClick={() => setStep(1)}>
              <ArrowLeft className="size-4" />
              上一步
            </Button>
            <Button disabled={pipeline.length === 0} onClick={() => setStep(3)}>
              下一步：确认并启动
              <ArrowRight className="size-4" />
            </Button>
          </div>
        </div>
      )}

      {/* 步骤 3: 确认与预检 */}
      {step === 3 && (
        <div className="grid gap-5">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-base">任务配置确认与就绪预检</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 text-sm">
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="grid gap-1.5">
                  <Label className="text-xs">任务名称</Label>
                  <Input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder={`预标注（${pipeline.map((p) => p.model).join("→")}）`}
                  />
                </div>
                <div className="grid gap-1.5">
                  <Label className="text-xs">备注说明（可选）</Label>
                  <Textarea
                    rows={1}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="记录产线、批次或本次提示词调整要点…"
                  />
                </div>
              </div>

              <div className="grid gap-2 rounded-lg border bg-muted/20 p-3.5 text-xs">
                <div className="flex flex-wrap gap-x-6 gap-y-1.5">
                  <span>
                    数据集：<strong>{selectedDatasets.map((d) => d.name).join("、")}</strong>
                  </span>
                  <span>
                    OK 正样本：<strong>约 {formatNumber(okImagesApprox)} 张</strong>
                  </span>
                  <span>
                    待预标注：<strong>约 {formatNumber(Math.max(0, totalImages - okImagesApprox))} 张</strong>
                  </span>
                  {referenceImageId && (
                    <span>
                      VLM 参考图：<strong>图片 #{referenceImageId}</strong>
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-x-6 gap-y-1.5">
                  <span>
                    常驻服务复用：
                    <strong>{preferService ? "优先复用运行中常驻服务" : "仅使用显式绑定或按需执行"}</strong>
                  </span>
                  <span>
                    按需调度节点：
                    <strong>
                      {selectedTargetNode
                        ? `${selectedTargetNode.name}${targetDevice ? ` · ${targetDevice}` : " · 自动选空闲卡"}`
                        : "自动分配在线节点"}
                    </strong>
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  <span className="text-muted-foreground">执行链路：</span>
                  {pipeline.map((st, idx) => {
                    const boundSvc = st.service_id
                      ? runningServices.find((s) => s.id === st.service_id)
                      : null
                    return (
                      <span key={st.uid} className="inline-flex items-center gap-1">
                        {idx > 0 && <ArrowRight className="size-3 text-muted-foreground" />}
                        <Badge variant="secondary">
                          {idx + 1}. {MODEL_LABELS[st.model]}
                          {boundSvc ? ` ⚡:${boundSvc.port}` : ""}
                        </Badge>
                      </span>
                    )
                  })}
                  <ArrowRight className="size-3 text-muted-foreground" />
                  <Badge className="bg-emerald-600 hover:bg-emerald-600">
                    自动生成「模型审图」任务
                  </Badge>
                </div>
              </div>

              {/* 预检警告 */}
              {pipelineNeedsOK && okImagesApprox === 0 && !okPrefixText.trim() && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    流程包含需要 OK 正样本的异常检测模型（DINOv2 / Anomalib），请返回第 1
                    步勾选至少 1 张正常图或整数据集作为 OK 正样本，或在第 2 步绑定已加载记忆库的常驻服务。
                  </span>
                </div>
              )}

              {pipeline.some((st) => {
                const spec = models.find((m) => m.key === st.model)
                return spec && !spec.weights_ready
              }) && (
                <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    部分所选模型在平台目录中尚未检测到完整权重（或 VLM 尚未配置预设）。若权重放置在远程训练节点本地目录则可正常执行；否则建议先前往「模型与权重 / VLM 预设」页面完成配置。
                  </span>
                </div>
              )}

              <div className="flex items-start gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-700 dark:text-emerald-300">
                <CheckCircle2 className="mt-0.5 size-4 shrink-0" />
                <span>
                  任务全部步骤完成后，平台会自动创建对应的「模型审图」任务（仅含待预标注图片，初始状态均为待审核，附带 VLM 判定依据），方便您复核改框后再手动合并为数据集审图版本。
                </span>
              </div>
            </CardContent>
          </Card>

          <div className="flex justify-between">
            <Button variant="outline" onClick={() => setStep(2)}>
              <ArrowLeft className="size-4" />
              上一步
            </Button>
            <Button
              disabled={submitting}
              onClick={() => void handleSubmit()}
            >
              {submitting ? <Spinner /> : <Check className="size-4" />}
              提交并开始预标注
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
