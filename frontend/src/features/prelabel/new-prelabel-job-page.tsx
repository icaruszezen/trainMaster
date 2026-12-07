import { useEffect, useMemo, useState } from "react"
import { Link, useLocation, useNavigate, useSearchParams } from "react-router"
import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Bot,
  Check,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  Flame,
  GitMerge,
  Layers,
  Maximize2,
  Plus,
  Radio,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Star,
  Trash2,
  Workflow,
  X,
  Zap,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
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
import { modelsQuery } from "@/features/models/api"
import {
  createPipelineTemplate,
  pipelineKeys,
  pipelineTemplatesQuery,
} from "@/features/pipelines/api"
import {
  buildGraphFromPrelabelSteps,
  resolveDisabledDAGSteps,
} from "@/features/pipelines/graph-utils"
import { pipelineEditorPath, PIPELINES_PATH } from "@/features/pipelines/paths"
import type { PipelineTemplate } from "@/features/pipelines/types"
import {
  createPrelabelJob,
  MODEL_LABELS,
  prelabelModelsQuery,
  prelabelPresetsQuery,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  prelabelVLMPresetsQuery,
  stepDisplayName,
  type PrelabelBoxSourceKind,
  type PrelabelModelKey,
  type PrelabelStepModelKey,
  type PresetStep,
  type WorkflowPreset,
} from "@/features/prelabel/api"
import { ModelParamsEditor } from "@/features/prelabel/components/model-params-editor"
import { PrelabelImageLightbox } from "@/features/prelabel/components/prelabel-image-lightbox"
import { PrelabelImagePickerGrid } from "@/features/prelabel/components/prelabel-image-picker-grid"
import {
  aiConfigPath,
  PRELABEL_PATH,
  prelabelJobDetailPath,
} from "@/features/prelabel/paths"
import {
  groupWorkflowPresets,
  modelProducesHeatmaps,
  pickDefaultPresetKey,
  presetProducesHeatmaps,
  presetUsesVLM,
  remapDraftStepReferences,
  resolvePresetSteps,
  stepNeedsInputBoxes,
  stepNeedsOKSamples,
  stepUsesBatchMode,
} from "@/features/prelabel/preset-helpers"
import { projectClassesQuery, projectsQuery } from "@/features/projects/api"
import { reviewsQuery } from "@/features/reviews/api"
import { useDebouncedValue } from "@/hooks/use-debounced-value"
import { usePageTitle } from "@/hooks/use-page-title"
import { formatBytes, formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

type DraftStep = {
  uid: string
  node_key?: string
  title?: string
  model: PrelabelStepModelKey
  params: Record<string, unknown>
  service_id?: number | null
  node_id?: number | null
  device?: string
  image_source_step?: number | null
  ok_samples_source_step?: number | null
  process_ok_samples?: boolean
  boxes_source_step?: number | null
  masks_source_step?: number | null
  heatmap_source_step?: number | null
  points_source_step?: number | null
  merge_source_steps?: number[]
  merge_source_labels?: string[]
  route_guards?: { if_step_index: number; branch: "true" | "false" }[]
  disabled?: boolean
}

let stepUidSeq = 1
function nextUid() {
  return `step-${stepUidSeq++}`
}

function syncDisabledDraftSteps(steps: DraftStep[]): DraftStep[] {
  const hasMerge = steps.some((s) => s.model === "result_merge")
  if (!hasMerge) {
    return steps.map((s) => (s.disabled ? { ...s, disabled: false } : s))
  }
  const resolved = resolveDisabledDAGSteps(
    steps.map((s, idx) => ({ ...s, step_index: idx }))
  )
  return steps.map((s, idx) => ({
    ...s,
    disabled: Boolean(resolved[idx]?.disabled),
  }))
}

function draftStepsFromPreset(presetSteps: PresetStep[]): DraftStep[] {
  return syncDisabledDraftSteps(
    presetSteps.map((st) => ({
      uid: nextUid(),
      ...(st.node_key ? { node_key: st.node_key } : {}),
      ...(st.title ? { title: st.title } : {}),
      model: st.model,
      params: JSON.parse(JSON.stringify(st.params ?? {})) as Record<string, unknown>,
      ...(typeof st.image_source_step === "number"
        ? { image_source_step: st.image_source_step }
        : {}),
      ...(typeof st.ok_samples_source_step === "number"
        ? { ok_samples_source_step: st.ok_samples_source_step }
        : {}),
      ...(st.process_ok_samples ? { process_ok_samples: true } : {}),
      ...(typeof st.boxes_source_step === "number"
        ? { boxes_source_step: st.boxes_source_step }
        : {}),
      ...(typeof st.masks_source_step === "number"
        ? { masks_source_step: st.masks_source_step }
        : {}),
      ...(typeof st.heatmap_source_step === "number"
        ? { heatmap_source_step: st.heatmap_source_step }
        : {}),
      ...(typeof st.points_source_step === "number"
        ? { points_source_step: st.points_source_step }
        : {}),
      ...(st.merge_source_steps?.length
        ? { merge_source_steps: [...st.merge_source_steps] }
        : {}),
      ...(st.merge_source_labels?.length
        ? { merge_source_labels: [...st.merge_source_labels] }
        : {}),
      ...(st.route_guards?.length
        ? { route_guards: st.route_guards.map((g) => ({ ...g })) }
        : {}),
      ...(st.disabled ? { disabled: true } : {}),
    }))
  )
}

export function NewPrelabelJobPage() {
  usePageTitle("新建预标注任务")
  const navigate = useNavigate()
  const qc = useQueryClient()
  const location = useLocation()
  const [searchParams] = useSearchParams()
  const urlPipelineTemplateId = Number(searchParams.get("pipeline_template") || "0")
  const hasUrlPipelineTemplate =
    Number.isFinite(urlPipelineTemplateId) && urlPipelineTemplateId > 0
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

  const [userTouchedPreset, setUserTouchedPreset] = useState<boolean>(
    Boolean(prefill?.prefillModel) || hasUrlPipelineTemplate
  )
  const [defaultSynced, setDefaultSynced] = useState<boolean>(
    Boolean(prefill?.prefillModel) || hasUrlPipelineTemplate
  )
  const [appliedUrlTemplateId, setAppliedUrlTemplateId] = useState<number | null>(null)
  const [urlTemplateNotice, setUrlTemplateNotice] = useState<{
    key: string
    message: string
  } | null>(null)
  const [selectedPipelineTemplate, setSelectedPipelineTemplate] = useState<{
    id: number
    name: string
  } | null>(null)
  const [saveTplOpen, setSaveTplOpen] = useState(false)
  const [saveTplName, setSaveTplName] = useState("")
  const [saveTplDesc, setSaveTplDesc] = useState("")
  const [savingTpl, setSavingTpl] = useState(false)
  const [presetKey, setPresetKey] = useState<string>(
    prefill?.prefillModel ? "single_model" : "dinov2_local"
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
        params: {
          max_boxes: 3,
          score_threshold: 0.45,
          min_area: 120,
          default_label: "defect",
        },
      },
    ]
  })
  const [boxSourceKind, setBoxSourceKind] = useState<PrelabelBoxSourceKind>(
    prefill?.prefillModel &&
      (stepNeedsInputBoxes(prefill.prefillModel, prefill.prefillParams) ||
        prefill.prefillModel === "vlm")
      ? "dataset_base"
      : "none"
  )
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
  const warehouseModelsQ = useQuery(modelsQuery())
  const pipelineTemplatesQ = useQuery(
    pipelineTemplatesQuery({ compatible_only: true, valid_only: true })
  )

  const classesQ = useQuery({
    ...projectClassesQuery(projectId ?? 0),
    enabled: Boolean(projectId),
  })

  const datasets = useMemo(() => datasetsQ.data?.items ?? [], [datasetsQ.data])
  const projects = projectsQ.data?.items ?? []
  const models = modelsQ.data?.items ?? []
  const presets = useMemo(() => presetsQ.data?.items ?? [], [presetsQ.data])
  const vlmPresets = useMemo(() => vlmPresetsQ.data?.items ?? [], [vlmPresetsQ.data])
  const warehouseModels = useMemo(
    () => warehouseModelsQ.data?.items ?? [],
    [warehouseModelsQ.data]
  )
  const reviews = reviewsQ.data?.items ?? []
  const compatiblePipelineTemplates = useMemo(
    () =>
      (pipelineTemplatesQ.data?.items ?? []).filter(
        (t) => t.is_valid && t.prelabel_compatible && t.validation?.prelabel?.steps?.length > 0
      ),
    [pipelineTemplatesQ.data]
  )
  const runningServices = useMemo(
    () => (servicesQ.data?.items ?? []).filter((s) => s.status === "running"),
    [servicesQ.data]
  )
  const allServeNodes = useMemo(
    () => serveNodesQ.data?.items ?? [],
    [serveNodesQ.data]
  )
  const onlineNodes = useMemo(
    () => allServeNodes.filter((n) => n.online),
    [allServeNodes]
  )
  const selectedTargetNode = useMemo(
    () => onlineNodes.find((n) => n.id === targetNodeId) ?? null,
    [onlineNodes, targetNodeId]
  )
  const projectClasses = useMemo(
    () => (classesQ.data?.items ?? []).map((c) => c.name),
    [classesQ.data]
  )

  // 当预设与 VLM 预设加载完毕且用户尚未主动切换时，自动选用最合适的默认预设
  // （无 VLM 预设时默认纯本地流程 dinov2_local；有 VLM 预设时默认推荐工业流程，可选步骤默认关闭）。
  if (
    !defaultSynced &&
    !userTouchedPreset &&
    presetsQ.isSuccess &&
    vlmPresetsQ.isSuccess &&
    presets.length > 0
  ) {
    setDefaultSynced(true)
    const defaultKey = pickDefaultPresetKey(presets, vlmPresets.length)
    const found = presets.find((p) => p.key === defaultKey)
    if (found) {
      setPresetKey(found.key)
      setPipeline(draftStepsFromPreset(resolvePresetSteps(found, [], projectClasses)))
    }
  }

  const groupedPresets = useMemo(() => groupWorkflowPresets(presets), [presets])
  const activePreset = useMemo(
    () => presets.find((p) => p.key === presetKey) ?? null,
    [presets, presetKey]
  )
  const activeOptionalSteps = useMemo(
    () => (activePreset ? activePreset.steps.filter((s) => s.optional) : []),
    [activePreset]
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

  const firstStep = pipeline[0]
  const firstModel = firstStep?.model
  const firstNeedsBoxes = Boolean(
    firstStep &&
      (stepNeedsInputBoxes(firstStep.model, firstStep.params) ||
        (firstStep.model === "vlm" &&
          String(firstStep.params.mode ?? "review") === "review"))
  )
  const pipelineUsesVLM = pipeline.some((s) => !s.disabled && s.model === "vlm")
  const pipelineProducesHeatmaps = pipeline.some(
    (s) => !s.disabled && modelProducesHeatmaps(s.model)
  )
  const pipelineHasAnomalyModel = pipeline.some(
    (s) => !s.disabled && modelProducesHeatmaps(s.model)
  )
  const pipelineNeedsOK = pipeline.some((s) => {
    if (s.disabled) return false
    if (s.process_ok_samples) return true
    if (!stepNeedsOKSamples(s.model, s.params)) return false
    if (s.service_id) {
      const svc = runningServices.find((x) => x.id === s.service_id)
      if (svc && svc.memory_bank_size > 0) return false
    }
    return true
  })
  const showOKSection =
    pipelineHasAnomalyModel ||
    pipelineUsesVLM ||
    pipeline.some((s) => !s.disabled && s.model === "opencv")
  const missingYoloModel = pipeline.some(
    (s) => !s.disabled && s.model === "yolo" && !(Number(s.params.model_id ?? 0) > 0)
  )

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

  const applyPipelineTemplate = (
    tpl: PipelineTemplate,
    opts?: { suppressToast?: boolean }
  ): string | null => {
    const compiled = tpl.validation?.prelabel
    if (!compiled?.compatible || compiled.steps.length === 0) {
      if (!opts?.suppressToast) {
        toast.error("该流水线模板暂不兼容智能预标注批量任务")
      }
      return null
    }
    setUserTouchedPreset(true)
    setDefaultSynced(true)
    setPresetKey("pipeline_template")
    setSelectedPipelineTemplate({ id: tpl.id, name: tpl.name })

    let clearedStoppedService = false
    setPipeline(
      syncDisabledDraftSteps(
        compiled.steps.map((st) => {
          let serviceId: number | null | undefined = st.service_id ?? undefined
          if (serviceId && servicesQ.isSuccess) {
            const running = runningServices.find(
              (s) => s.id === serviceId && s.model === st.model
            )
            if (!running) {
              serviceId = null
              clearedStoppedService = true
            }
          }
          return {
            uid: nextUid(),
            ...(st.node_key ? { node_key: st.node_key } : {}),
            ...(st.title ? { title: st.title } : {}),
            model: st.model,
            params: JSON.parse(JSON.stringify(st.params ?? {})) as Record<string, unknown>,
            ...(serviceId ? { service_id: serviceId } : {}),
            ...(st.node_id ? { node_id: st.node_id } : {}),
            ...(st.device ? { device: st.device } : {}),
            ...(typeof st.image_source_step === "number"
              ? { image_source_step: st.image_source_step }
              : {}),
            ...(typeof st.ok_samples_source_step === "number"
              ? { ok_samples_source_step: st.ok_samples_source_step }
              : {}),
            ...(st.process_ok_samples ? { process_ok_samples: true } : {}),
            ...(typeof st.boxes_source_step === "number"
              ? { boxes_source_step: st.boxes_source_step }
              : {}),
            ...(typeof st.masks_source_step === "number"
              ? { masks_source_step: st.masks_source_step }
              : {}),
            ...(typeof st.heatmap_source_step === "number"
              ? { heatmap_source_step: st.heatmap_source_step }
              : {}),
            ...(typeof st.points_source_step === "number"
              ? { points_source_step: st.points_source_step }
              : {}),
            ...(st.merge_source_steps?.length
              ? { merge_source_steps: [...st.merge_source_steps] }
              : {}),
            ...(st.merge_source_labels?.length
              ? { merge_source_labels: [...st.merge_source_labels] }
              : {}),
            ...(st.route_guards?.length
              ? { route_guards: st.route_guards.map((g) => ({ ...g })) }
              : {}),
            ...(st.disabled ? { disabled: true } : {}),
          }
        })
      )
    )
    if (compiled.needs_input_boxes) {
      setBoxSourceKind(
        (compiled.suggested_box_source as PrelabelBoxSourceKind) || "dataset_base"
      )
    } else {
      setBoxSourceKind("none")
    }
    setTargetNodeId(compiled.default_target_node_id ?? null)
    setTargetDevice(compiled.default_device ?? "")

    const warnMsg = clearedStoppedService
      ? "模板中部分步骤绑定的常驻服务当前未运行，已自动切换为智能调度"
      : null
    if (warnMsg && !opts?.suppressToast) {
      toast.warning(warnMsg)
    }
    return warnMsg
  }

  if (
    hasUrlPipelineTemplate &&
    appliedUrlTemplateId !== urlPipelineTemplateId
  ) {
    if (pipelineTemplatesQ.isError) {
      setAppliedUrlTemplateId(urlPipelineTemplateId)
      setUserTouchedPreset(false)
      setDefaultSynced(false)
      setUrlTemplateNotice({
        key: `err-${urlPipelineTemplateId}`,
        message: "加载流水线模板失败，已回退默认预标注预设",
      })
    } else if (pipelineTemplatesQ.isSuccess && !servicesQ.isPending) {
      setAppliedUrlTemplateId(urlPipelineTemplateId)
      const found = compatiblePipelineTemplates.find(
        (t) => t.id === urlPipelineTemplateId
      )
      if (found) {
        const warnMsg = applyPipelineTemplate(found, { suppressToast: true })
        if (warnMsg) {
          setUrlTemplateNotice({
            key: `svc-${urlPipelineTemplateId}`,
            message: warnMsg,
          })
        }
      } else {
        setUserTouchedPreset(false)
        setDefaultSynced(false)
        setUrlTemplateNotice({
          key: `missing-${urlPipelineTemplateId}`,
          message: `未找到兼容的流水线模板 #${urlPipelineTemplateId}，已使用默认预标注预设`,
        })
      }
    }
  }

  useEffect(() => {
    if (!urlTemplateNotice) return
    toast.warning(urlTemplateNotice.message)
  }, [urlTemplateNotice])

  const handleSaveAsPipelineTemplate = async () => {
    const tplName = saveTplName.trim()
    if (!tplName) {
      toast.error("请输入流水线模板名称")
      return
    }
    if (pipeline.length === 0) {
      toast.error("当前流水线没有任何模型步骤")
      return
    }
    setSavingTpl(true)
    try {
      const graph = buildGraphFromPrelabelSteps(
        pipeline.map((s) => ({
          model: s.model,
          ...(s.title ? { title: s.title } : {}),
          params: s.params,
          ...(s.service_id ? { service_id: s.service_id } : {}),
          ...(s.node_id ? { node_id: s.node_id } : {}),
          ...(s.device ? { device: s.device } : {}),
          ...(s.image_source_step != null
            ? { image_source_step: s.image_source_step }
            : {}),
          ...(s.ok_samples_source_step != null
            ? { ok_samples_source_step: s.ok_samples_source_step }
            : {}),
          ...(s.process_ok_samples ? { process_ok_samples: true } : {}),
          ...(s.boxes_source_step != null
            ? { boxes_source_step: s.boxes_source_step }
            : {}),
          ...(s.masks_source_step != null
            ? { masks_source_step: s.masks_source_step }
            : {}),
          ...(s.heatmap_source_step != null
            ? { heatmap_source_step: s.heatmap_source_step }
            : {}),
          ...(s.points_source_step != null
            ? { points_source_step: s.points_source_step }
            : {}),
          ...(s.merge_source_steps?.length
            ? { merge_source_steps: s.merge_source_steps }
            : {}),
          ...(s.merge_source_labels?.length
            ? { merge_source_labels: s.merge_source_labels }
            : {}),
          ...(s.route_guards?.length
            ? { route_guards: s.route_guards }
            : {}),
        })),
        {
          hasInputBoxSource: boxSourceKind !== "none",
          targetNodeId,
          targetDevice,
        }
      )
      const created = await createPipelineTemplate({
        name: tplName,
        description:
          saveTplDesc.trim() ||
          `由智能预标注编排保存（${pipeline.map((s) => s.title || stepDisplayName(s.model)).join(" → ")}）`,
        category: pipeline.some(
          (s) => s.model === "result_merge" || s.model === "if_else"
        )
          ? "dag"
          : pipeline.some((s) => s.model === "vlm")
            ? "vlm"
            : "local",
        tags: ["预标注保存"],
        graph,
      })
      void qc.invalidateQueries({ queryKey: pipelineKeys.all })
      setSelectedPipelineTemplate({ id: created.id, name: created.name })
      setPresetKey("pipeline_template")
      setSaveTplOpen(false)
      setSaveTplName("")
      setSaveTplDesc("")
      toast.success(`已保存为流水线模板「${created.name}」`, {
        action: {
          label: "画布打开",
          onClick: () => navigate(pipelineEditorPath(created.id)),
        },
      })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "保存流水线模板失败")
    } finally {
      setSavingTpl(false)
    }
  }

  const applyPreset = (key: string) => {
    const found = presets.find((p) => p.key === key)
    if (!found) return
    setUserTouchedPreset(true)
    setSelectedPipelineTemplate(null)
    setPresetKey(found.key)
    setPipeline(draftStepsFromPreset(resolvePresetSteps(found, [], projectClasses)))
    setBoxSourceKind("none")
  }

  const toggleOptionalPresetStep = (optModel: PrelabelStepModelKey, enabled: boolean) => {
    if (!activePreset) return
    setUserTouchedPreset(true)
    if (enabled) {
      const optSpec = activePreset.steps.find(
        (s) => s.optional && s.model === optModel
      )
      if (!optSpec) return
      setPipeline((prev) => {
        if (prev.some((s) => s.model === optModel)) return prev
        return [
          ...prev,
          {
            uid: nextUid(),
            model: optSpec.model,
            params: { ...optSpec.params },
          },
        ]
      })
    } else {
      setPipeline((prev) =>
        syncDisabledDraftSteps(
          remapDraftStepReferences(
            prev,
            prev.filter((s) => s.model !== optModel)
          )
        )
      )
    }
  }

  const applySingleModel = (modelKey: PrelabelModelKey) => {
    const spec = models.find((m) => m.key === modelKey)
    setUserTouchedPreset(true)
    setSelectedPipelineTemplate(null)
    setPresetKey("single_model")
    const injected: Record<string, unknown> = {}
    if (projectClasses.length > 0) {
      if (modelKey === "groundingdino" || modelKey === "llmdet") {
        injected.caption = projectClasses.join(" . ")
      } else if (modelKey === "yoloe26") {
        injected.classes = [...projectClasses]
      } else if (modelKey === "wevisone") {
        injected.query = projectClasses.join(", ")
      } else if (modelKey === "vlm") {
        injected.types = [...projectClasses]
      }
    }
    const nextParams = { ...(spec?.default_params ?? {}), ...injected }
    setPipeline([
      {
        uid: nextUid(),
        model: modelKey,
        params: nextParams,
      },
    ])
    if (stepNeedsInputBoxes(modelKey, nextParams) || modelKey === "vlm") {
      setBoxSourceKind("dataset_base")
    } else {
      setBoxSourceKind("none")
    }
  }

  const addStep = (modelKey: PrelabelStepModelKey) => {
    const spec = models.find((m) => m.key === modelKey)
    const defaultParams =
      modelKey === "box_filter"
        ? {
            nms_iou: 0,
            contain_thr: 0.9,
            min_box_frac: 0.0002,
            max_box_frac: 0.7,
            min_area: 0,
            max_boxes: 2,
            drop_rejected: true,
          }
        : modelKey === "result_merge"
          ? {
              strategy: "mask_union",
              iou_threshold: 0.5,
              label_conflict: "highest_score",
              min_area: 40,
              default_label: "defect",
              enabled_inputs: {},
              branch_labels: {},
            }
          : { ...(spec?.default_params ?? {}) }
    setUserTouchedPreset(true)
    setSelectedPipelineTemplate(null)
    setPresetKey("custom")
    setPipeline((prev) => [
      ...prev,
      { uid: nextUid(), model: modelKey, params: defaultParams },
    ])
  }

  const moveStep = (idx: number, dir: -1 | 1) => {
    const next = idx + dir
    if (next < 0 || next >= pipeline.length) return
    setUserTouchedPreset(true)
    setSelectedPipelineTemplate(null)
    setPresetKey("custom")
    setPipeline((prev) => {
      const copy = [...prev]
      const [item] = copy.splice(idx, 1)
      copy.splice(next, 0, item)
      return syncDisabledDraftSteps(remapDraftStepReferences(prev, copy))
    })
  }

  const removeStep = (idx: number) => {
    setUserTouchedPreset(true)
    setSelectedPipelineTemplate(null)
    setPresetKey("custom")
    setPipeline((prev) =>
      syncDisabledDraftSteps(
        remapDraftStepReferences(
          prev,
          prev.filter((_, i) => i !== idx)
        )
      )
    )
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
    if (missingYoloModel) {
      toast.error("请先在第 1 步为 YOLO 推理步骤选择一个模型仓库权重")
      return
    }
    setSubmitting(true)
    try {
      const okPrefixes = showOKSection
        ? okPrefixText
            .split(/[\n,]/)
            .map((s) => s.trim())
            .filter(Boolean)
            .flatMap((prefix) =>
              selectedDatasetIds.map((dataset_id) => ({ dataset_id, prefix }))
            )
        : []

      const job = await createPrelabelJob({
        name: name.trim() || undefined,
        description: description.trim() || undefined,
        project_id: projectId,
        preset_key: presetKey,
        ...(selectedPipelineTemplate
          ? {
              pipeline_template_id: selectedPipelineTemplate.id,
              pipeline_template_name: selectedPipelineTemplate.name,
            }
          : {}),
        dataset_ids: selectedDatasetIds,
        ok_dataset_ids: showOKSection ? okDatasetIds : [],
        ok_prefixes: okPrefixes,
        ok_image_ids: showOKSection ? okImageIds : [],
        reference_image_id: pipelineUsesVLM ? referenceImageId : null,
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
          ...(s.node_key ? { node_key: s.node_key } : {}),
          ...(s.title ? { title: s.title } : {}),
          model: s.model,
          params: s.params,
          ...(s.service_id ? { service_id: s.service_id } : {}),
          ...(s.node_id ? { node_id: s.node_id } : {}),
          ...(s.device ? { device: s.device } : {}),
          ...(typeof s.image_source_step === "number"
            ? { image_source_step: s.image_source_step }
            : {}),
          ...(typeof s.ok_samples_source_step === "number"
            ? { ok_samples_source_step: s.ok_samples_source_step }
            : {}),
          ...(s.process_ok_samples ? { process_ok_samples: true } : {}),
          ...(typeof s.boxes_source_step === "number"
            ? { boxes_source_step: s.boxes_source_step }
            : {}),
          ...(typeof s.masks_source_step === "number"
            ? { masks_source_step: s.masks_source_step }
            : {}),
          ...(typeof s.heatmap_source_step === "number"
            ? { heatmap_source_step: s.heatmap_source_step }
            : {}),
          ...(typeof s.points_source_step === "number"
            ? { points_source_step: s.points_source_step }
            : {}),
          ...(s.merge_source_steps?.length
            ? { merge_source_steps: s.merge_source_steps }
            : {}),
          ...(s.merge_source_labels?.length
            ? { merge_source_labels: s.merge_source_labels }
            : {}),
          ...(s.route_guards?.length
            ? { route_guards: s.route_guards.map((g) => ({ ...g })) }
            : {}),
          ...(s.disabled ? { disabled: true } : {}),
        })),
      })
      toast.success("预标注任务已创建并开始执行")
      navigate(prelabelJobDetailPath(job.id))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "创建失败")
    } finally {
      setSubmitting(false)
    }
  }

  const renderPresetCard = (p: WorkflowPreset) => {
    const selected = presetKey === p.key
    const usesVLM = presetUsesVLM(p)
    const makesHeatmap = presetProducesHeatmaps(p)
    const isParallelDAG = p.steps.some((s) => s.model === "result_merge")
    const coreSteps = p.steps.filter((s) => !s.optional)
    const optSteps = p.steps.filter((s) => s.optional)
    const hasRestrictedCore = coreSteps.some(
      (s) => !s.disabled && models.find((m) => m.key === s.model)?.commercial_restricted
    )

    return (
      <button
        key={p.key}
        type="button"
        onClick={() => applyPreset(p.key)}
        className={cn(
          "grid content-start gap-2 rounded-lg border p-3.5 text-left transition",
          selected
            ? "border-primary bg-primary/5 ring-1 ring-primary"
            : "bg-card hover:border-primary/40"
        )}
      >
        <div className="flex items-start justify-between gap-2">
          <span className="text-sm font-medium leading-snug">{p.name}</span>
          <Badge
            variant={selected ? "default" : "secondary"}
            className="shrink-0 text-[10px]"
          >
            {p.badge}
          </Badge>
        </div>

        <p className="text-xs leading-relaxed text-muted-foreground">
          {p.description}
        </p>

        {/* 步骤链路预览 */}
        <div className="flex flex-wrap items-center gap-1 pt-0.5 text-[11px]">
          {coreSteps.map((st, idx) => (
            <span key={`${p.key}-core-${idx}`} className="inline-flex items-center gap-1">
              {idx > 0 && <ArrowRight className="size-3 text-muted-foreground/70" />}
              <span
                className={cn(
                  "rounded px-1.5 py-0.5 font-medium",
                  st.disabled
                    ? "border border-dashed text-muted-foreground line-through"
                    : "bg-muted text-foreground"
                )}
              >
                {st.title || stepDisplayName(st.model)}
              </span>
            </span>
          ))}
          {optSteps.map((st, idx) => (
            <span
              key={`${p.key}-opt-${idx}`}
              className="inline-flex items-center gap-1 text-muted-foreground"
            >
              <span className="rounded border border-dashed px-1.5 py-0.5 text-[10px]">
                + {stepDisplayName(st.model)}（可选）
              </span>
            </span>
          ))}
        </div>

        {/* 能力徽标 */}
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          {isParallelDAG && (
            <Badge
              variant="outline"
              className="gap-1 border-sky-500/40 bg-sky-500/10 px-1.5 py-0 text-[10px] text-sky-700 dark:text-sky-300"
            >
              <GitMerge className="size-2.5" />
              多路并行汇总
            </Badge>
          )}
          {!usesVLM ? (
            <Badge
              variant="outline"
              className="gap-1 border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0 text-[10px] text-emerald-700 dark:text-emerald-300"
            >
              <ShieldCheck className="size-2.5" />
              无需 VLM
            </Badge>
          ) : (
            <Badge
              variant="outline"
              className="gap-1 border-violet-500/40 bg-violet-500/10 px-1.5 py-0 text-[10px] text-violet-700 dark:text-violet-300"
            >
              <Bot className="size-2.5" />
              需 VLM 预设
            </Badge>
          )}
          {makesHeatmap && (
            <Badge
              variant="outline"
              className="gap-1 border-orange-500/40 bg-orange-500/10 px-1.5 py-0 text-[10px] text-orange-700 dark:text-orange-300"
            >
              <Flame className="size-2.5" />
              输出热力图
            </Badge>
          )}
          <Badge variant="secondary" className="px-1.5 py-0 text-[10px]">
            {p.needs_ok_samples ? "需 OK 正样本" : "无需 OK 图"}
          </Badge>
          {hasRestrictedCore && (
            <Badge
              variant="outline"
              className="border-amber-500/40 px-1.5 py-0 text-[10px] text-amber-700 dark:text-amber-300"
            >
              非商用许可
            </Badge>
          )}
        </div>
      </button>
    )
  }

  return (
    <div className="mx-auto grid w-full max-w-6xl gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Button variant="ghost" size="sm" asChild>
            <Link to={PRELABEL_PATH}>
              <ArrowLeft className="size-4" />
              返回
            </Link>
          </Button>
          <div>
            <h1 className="text-xl font-semibold">新建预标注任务</h1>
            <p className="text-xs text-muted-foreground">
              先选流程与模型（支持纯本地无 VLM、异常热力图与多路并行汇总 DAG 流程）→ 按需配置数据集与正样本 → 完成后自动生成待复核审图任务
            </p>
          </div>
        </div>

        {/* 步骤条：1. 流程与模型 → 2. 数据与样本 → 3. 确认并启动 */}
        <div className="flex items-center gap-2 text-xs">
          {[
            { num: 1 as const, label: "1. 流程与模型" },
            { num: 2 as const, label: "2. 数据与样本" },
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

      {/* 步骤 1: 流程预设 / 单模型 / 自定义步骤编排 */}
      {step === 1 && (
        <div className="grid gap-5">
          {/* 预设流程卡片（分组展示：纯本地无 VLM vs 含 VLM 复核） */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2 text-base">
                <Sparkles className="size-4 text-primary" />
                快捷入口：按场景选择预设流程 或 单独运行一个模型
              </CardTitle>
            </CardHeader>
            <CardContent className="grid gap-5">
              {/* 纯本地（无需 VLM） */}
              <div className="grid gap-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="size-4 text-emerald-600" />
                    <span className="text-sm font-semibold">
                      纯本地流程（无需配置 VLM）
                    </span>
                    <Badge
                      variant="outline"
                      className="border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                    >
                      开箱即用 · 零大模型依赖
                    </Badge>
                  </div>
                  <span className="text-xs text-muted-foreground">
                    全流程在本地训练节点运行，异常检测模型自动生成热力图
                  </span>
                </div>
                <div className="grid gap-2.5 md:grid-cols-2">
                  {groupedPresets.local.map(renderPresetCard)}
                </div>
              </div>

              {/* 含 VLM 复核 */}
              <div className="grid gap-2.5 border-t pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Bot className="size-4 text-violet-600" />
                    <span className="text-sm font-semibold">
                      VLM 智能复核流程（串联视觉大模型）
                    </span>
                    {vlmPresets.length === 0 ? (
                      <Link
                        to={aiConfigPath("llm")}
                        className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-700 hover:bg-amber-500/20 dark:text-amber-300"
                      >
                        尚未配置 LLM / VLM 预设 · 前往 AI配置中心
                      </Link>
                    ) : (
                      <Badge variant="secondary" className="text-[10px]">
                        已配 {vlmPresets.length} 个 VLM 预设
                      </Badge>
                    )}
                  </div>
                  <span className="text-xs text-muted-foreground">
                    借助视觉大模型三图严格对比过滤误报、归类并输出文字依据
                  </span>
                </div>
                <div className="grid gap-2.5 md:grid-cols-3">
                  {groupedPresets.vlm.map(renderPresetCard)}
                </div>
              </div>

              {/* 已校验兼容的 AI 流水线模板 */}
              {compatiblePipelineTemplates.length > 0 && (
                <div className="grid gap-2.5 border-t pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Workflow className="size-4 text-primary" />
                      <span className="text-sm font-semibold">
                        AI 流水线模板（已校验兼容）
                      </span>
                      <Badge variant="secondary" className="text-[10px]">
                        {compatiblePipelineTemplates.length} 套可用
                      </Badge>
                    </div>
                    <Link
                      to={PIPELINES_PATH}
                      className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
                    >
                      前往 AI流水线 编排更多模板
                      <ExternalLink className="size-3" />
                    </Link>
                  </div>
                  <div className="grid gap-2.5 md:grid-cols-2 lg:grid-cols-3">
                    {compatiblePipelineTemplates.map((tpl) => {
                      const isSelected = selectedPipelineTemplate?.id === tpl.id
                      const compiled = tpl.validation.prelabel
                      const tplIsParallelDAG = compiled.steps.some(
                        (s) => s.model === "result_merge"
                      )
                      return (
                        <button
                          key={tpl.id}
                          type="button"
                          onClick={() => applyPipelineTemplate(tpl)}
                          className={cn(
                            "grid content-start gap-2 rounded-lg border p-3 text-left transition",
                            isSelected
                              ? "border-primary bg-primary/5 ring-1 ring-primary"
                              : "bg-card hover:border-primary/40"
                          )}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <span className="line-clamp-1 text-sm font-medium leading-snug">
                              {tpl.name}
                            </span>
                            <Badge
                              variant={tpl.is_builtin ? "secondary" : "outline"}
                              className={cn(
                                "shrink-0 text-[10px]",
                                !tpl.is_builtin &&
                                  "border-blue-500/35 bg-blue-500/10 text-blue-700 dark:text-blue-300"
                              )}
                            >
                              {tpl.is_builtin ? "内置模板" : "自定义"}
                            </Badge>
                          </div>
                          <p className="line-clamp-2 text-xs leading-relaxed text-muted-foreground">
                            {tpl.description || "可视化流水线编排模板"}
                          </p>
                          <div className="flex flex-wrap items-center gap-1 pt-0.5 text-[11px]">
                            {compiled.steps.map((st, idx) => (
                              <span
                                key={`${tpl.id}-st-${idx}`}
                                className="inline-flex items-center gap-1"
                              >
                                {idx > 0 && (
                                  <ArrowRight className="size-3 text-muted-foreground/70" />
                                )}
                                <span
                                  className={cn(
                                    "rounded px-1.5 py-0.5 font-medium",
                                    st.disabled
                                      ? "border border-dashed text-muted-foreground line-through"
                                      : "bg-muted text-foreground"
                                  )}
                                >
                                  {st.title || stepDisplayName(st.model)}
                                </span>
                              </span>
                            ))}
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                            {tplIsParallelDAG && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-sky-500/40 bg-sky-500/10 px-1.5 py-0 text-[10px] text-sky-700 dark:text-sky-300"
                              >
                                <GitMerge className="size-2.5" />
                                并行汇总 DAG
                              </Badge>
                            )}
                            {compiled.produces_heatmaps && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-orange-500/40 bg-orange-500/10 px-1.5 py-0 text-[10px] text-orange-700 dark:text-orange-300"
                              >
                                <Flame className="size-2.5" />
                                热力图
                              </Badge>
                            )}
                            {compiled.uses_vlm && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-violet-500/40 bg-violet-500/10 px-1.5 py-0 text-[10px] text-violet-700 dark:text-violet-300"
                              >
                                <Bot className="size-2.5" />
                                VLM
                              </Badge>
                            )}
                            <Badge
                              variant="secondary"
                              className="px-1.5 py-0 text-[10px]"
                            >
                              {compiled.needs_ok_samples ? "需 OK 正样本" : "无需 OK 图"}
                            </Badge>
                          </div>
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}

              {/* 单模型快捷入口 */}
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
                    className="gap-1"
                    onClick={() => applySingleModel(m.key)}
                  >
                    <span>单跑 {MODEL_LABELS[m.key]}</span>
                    {(m.produces_heatmaps || modelProducesHeatmaps(m.key)) && (
                      <Flame className="size-3 text-orange-500" />
                    )}
                  </Button>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* 当前执行流水线与参数配置 */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="flex flex-wrap items-center gap-2 text-base">
                  <Layers className="size-4 text-primary" />
                  <span>
                    当前执行流水线（共 {pipeline.length} 步
                    {pipeline.some((s) => s.disabled)
                      ? ` · 启用 ${pipeline.filter((s) => !s.disabled).length} 步`
                      : ""}
                    ，可自由增删与调参）
                  </span>
                  {selectedPipelineTemplate && (
                    <Badge
                      variant="outline"
                      className="gap-1 border-primary/40 bg-primary/5 text-[11px] font-normal text-primary"
                    >
                      <Workflow className="size-3" />
                      来自模板：{selectedPipelineTemplate.name}
                    </Badge>
                  )}
                  {pipeline.some((s) => s.model === "result_merge") && (
                    <Badge
                      variant="outline"
                      className="gap-1 border-sky-500/40 bg-sky-500/10 text-[11px] font-normal text-sky-700 dark:text-sky-300"
                    >
                      <GitMerge className="size-3" />
                      多路并行汇总 DAG
                    </Badge>
                  )}
                  {pipelineProducesHeatmaps && (
                    <Badge
                      variant="outline"
                      className="gap-1 border-orange-500/40 bg-orange-500/10 text-[11px] font-normal text-orange-700 dark:text-orange-300"
                    >
                      <Flame className="size-3" />
                      将生成异常热力图
                    </Badge>
                  )}
                </CardTitle>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant="secondary"
                    className="gap-1"
                    disabled={pipeline.length === 0}
                    onClick={() => {
                      setSaveTplName(
                        name.trim() ||
                          `预标注流水线（${pipeline.map((s) => s.title || stepDisplayName(s.model)).join("→")}）`
                      )
                      setSaveTplDesc(description.trim())
                      setSaveTplOpen(true)
                    }}
                  >
                    <Save className="size-3" />
                    另存为流水线模板
                  </Button>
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
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => addStep("box_filter")}
                  >
                    <Plus className="size-3" />
                    框后处理
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="grid gap-3">
              {/* 多路并行汇总 DAG 拓扑总览与支路快捷开关 */}
              {(() => {
                const mergeIdx = pipeline.findIndex(
                  (s) =>
                    s.model === "result_merge" &&
                    !s.params?.triage_merge &&
                    String(s.params?.strategy ?? "") !== "triage_merge"
                )
                if (mergeIdx < 0) return null
                const mergeStep = pipeline[mergeIdx]
                const sources = mergeStep.merge_source_steps ?? []
                if (sources.length < 2) return null
                const enabledMap =
                  mergeStep.params?.enabled_inputs &&
                  typeof mergeStep.params.enabled_inputs === "object"
                    ? (mergeStep.params.enabled_inputs as Record<string, unknown>)
                    : {}
                const labelsMap =
                  mergeStep.params?.branch_labels &&
                  typeof mergeStep.params.branch_labels === "object"
                    ? (mergeStep.params.branch_labels as Record<string, unknown>)
                    : {}
                const branches = sources.map((srcIdx, bi) => {
                  const slotKey = `boxes_${bi + 1}`
                  const label =
                    String(labelsMap[slotKey] ?? "").trim() ||
                    mergeStep.merge_source_labels?.[bi] ||
                    pipeline[srcIdx]?.title ||
                    `分支 ${bi + 1}`
                  return {
                    slotKey,
                    srcIdx,
                    label,
                    active: enabledMap[slotKey] !== false,
                  }
                })
                const activeCount = branches.filter((b) => b.active).length
                const strategy = String(mergeStep.params?.strategy ?? "mask_union")
                const strategyText =
                  strategy === "mask_intersection"
                    ? "像素交集（严过滤）"
                    : strategy === "mask_union"
                      ? "像素并集（推荐）"
                      : strategy.toUpperCase()
                return (
                  <div className="grid gap-2.5 rounded-lg border border-sky-500/30 bg-sky-500/5 p-3.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-medium text-sky-900 dark:text-sky-200">
                        <GitMerge className="size-4 text-sky-600 dark:text-sky-400" />
                        <span>
                          并行输出汇总拓扑（第 {mergeIdx + 1} 步 · {strategyText} · 已启用{" "}
                          {activeCount}/{branches.length} 路）
                        </span>
                      </div>
                      <span className="text-[11px] text-muted-foreground">
                        关闭任意支路后，系统将自动跳过该路独占的上游 Python / 分割步骤
                      </span>
                    </div>
                    <div className="grid gap-2 sm:grid-cols-3">
                      {branches.map((br) => (
                        <div
                          key={br.slotKey}
                          className={cn(
                            "flex items-center justify-between gap-2 rounded-md border bg-background px-3 py-2 transition",
                            !br.active && "border-dashed opacity-65"
                          )}
                        >
                          <div className="min-w-0">
                            <div className="truncate font-medium">{br.label}</div>
                            <div className="text-[10px] text-muted-foreground">
                              来源：步骤 {br.srcIdx + 1} ·{" "}
                              {br.active ? "已启用" : "已停用（自动跳过）"}
                            </div>
                          </div>
                          <Switch
                            size="sm"
                            disabled={br.active && activeCount <= 1}
                            checked={br.active}
                            onCheckedChange={(checked) => {
                              if (!checked && activeCount <= 1) return
                              setPipeline((prev) => {
                                const next = prev.map((item, i) => {
                                  if (i !== mergeIdx) return item
                                  const nextEnabled: Record<string, boolean> = {}
                                  for (const b of branches) {
                                    nextEnabled[b.slotKey] =
                                      b.slotKey === br.slotKey ? checked : b.active
                                  }
                                  return {
                                    ...item,
                                    params: {
                                      ...item.params,
                                      enabled_inputs: nextEnabled,
                                    },
                                  }
                                })
                                return syncDisabledDraftSteps(next)
                              })
                            }}
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                )
              })()}

              {/* 预设可选步骤一键开关（默认关闭） */}
              {activeOptionalSteps.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-dashed border-primary/40 bg-primary/5 px-3.5 py-2.5 text-xs">
                  <div className="grid gap-0.5">
                    <span className="font-medium text-foreground">
                      预设可选增强步骤（默认关闭，按需一键开启）
                    </span>
                    <span className="text-[11px] text-muted-foreground">
                      开启后将在当前流程末尾自动追加对应步骤并可单独调参
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-4">
                    {activeOptionalSteps.map((opt) => {
                      const enabled = pipeline.some((s) => s.model === opt.model)
                      const optSpec = models.find((m) => m.key === opt.model)
                      return (
                        <label
                          key={opt.model}
                          className="flex cursor-pointer items-center gap-2 font-medium"
                        >
                          <Switch
                            size="sm"
                            checked={enabled}
                            onCheckedChange={(checked) =>
                              toggleOptionalPresetStep(opt.model, checked)
                            }
                          />
                          <span>
                            串联 {stepDisplayName(opt.model)}
                            {optSpec?.commercial_restricted ? "（商用受限）" : ""}
                          </span>
                        </label>
                      )
                    })}
                  </div>
                </div>
              )}

              {pipeline.map((st, idx) => {
                const spec = models.find((m) => m.key === st.model)
                const isBoxFilter = st.model === "box_filter"
                const isResultMerge = st.model === "result_merge"
                const isIfElse = st.model === "if_else"
                const isOpenCV = st.model === "opencv"
                const isNoServiceModel =
                  isBoxFilter ||
                  isResultMerge ||
                  isIfElse ||
                  isOpenCV ||
                  st.model === "yolo" ||
                  st.model === "domain_group"
                const matchingServices = isNoServiceModel
                  ? []
                  : runningServices.filter((s) => s.model === st.model)
                const boundSvc = st.service_id
                  ? matchingServices.find((s) => s.id === st.service_id) ?? null
                  : null
                const stepNode = st.node_id
                  ? allServeNodes.find((n) => n.id === st.node_id) ?? null
                  : null
                return (
                  <div
                    key={st.uid}
                    className={cn(
                      "grid gap-3 rounded-lg border p-3.5 transition",
                      st.disabled
                        ? "border-dashed bg-muted/15 opacity-70"
                        : "bg-card"
                    )}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant={st.disabled ? "outline" : "default"}>
                          {idx + 1}
                        </Badge>
                        <span
                          className={cn(
                            "text-sm font-medium",
                            st.disabled && "text-muted-foreground line-through"
                          )}
                        >
                          {st.title?.trim() || spec?.name || stepDisplayName(st.model)}
                        </span>
                        {st.disabled && (
                          <Badge
                            variant="outline"
                            className="border-dashed text-[10px] text-muted-foreground"
                          >
                            已停用 · 执行时自动跳过
                          </Badge>
                        )}
                        {isResultMerge && (
                          <Badge
                            variant="outline"
                            className="border-sky-500/40 bg-sky-500/10 text-[10px] text-sky-700 dark:text-sky-300"
                          >
                            {["mask_union", "mask_intersection", "union", "intersection"].includes(
                              String(st.params?.strategy ?? "mask_union").toLowerCase()
                            )
                              ? "多路掩码汇总 · 免 GPU"
                              : "多路结果汇总 · 免 GPU"}
                          </Badge>
                        )}
                        {isBoxFilter && (
                          <Badge
                            variant="outline"
                            className="border-sky-500/40 bg-sky-500/10 text-[10px] text-sky-700 dark:text-sky-300"
                          >
                            确定性后处理 · 免 GPU
                          </Badge>
                        )}
                        {isIfElse && (
                          <Badge
                            variant="outline"
                            className="border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-700 dark:text-rose-300"
                          >
                            条件分流 · 免 GPU
                          </Badge>
                        )}
                        {isOpenCV && (
                          <Badge
                            variant="outline"
                            className="border-cyan-500/40 bg-cyan-500/10 text-[10px] text-cyan-700 dark:text-cyan-300"
                          >
                            Python + OpenCV · 零权重
                          </Badge>
                        )}
                        {st.process_ok_samples && (
                          <Badge
                            variant="outline"
                            className="border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                          >
                            同步预处理 OK 图集
                          </Badge>
                        )}
                        {st.image_source_step != null && (
                          <Badge
                            variant="outline"
                            className="border-sky-500/40 bg-sky-500/10 text-[10px] text-sky-700 dark:text-sky-300"
                          >
                            输入图 ← 步骤 {st.image_source_step + 1}
                          </Badge>
                        )}
                        {st.ok_samples_source_step != null && (
                          <Badge
                            variant="outline"
                            className="border-cyan-500/40 bg-cyan-500/10 text-[10px] text-cyan-700 dark:text-cyan-300"
                          >
                            OK 图集 ← 步骤 {st.ok_samples_source_step + 1}
                          </Badge>
                        )}
                        {st.heatmap_source_step != null && !isResultMerge && (
                          <Badge
                            variant="outline"
                            className="border-orange-500/40 bg-orange-500/10 text-[10px] text-orange-700 dark:text-orange-300"
                          >
                            热图 ← 步骤 {st.heatmap_source_step + 1}
                          </Badge>
                        )}
                        {st.boxes_source_step != null && (
                          <Badge
                            variant="outline"
                            className="border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-700 dark:text-amber-300"
                          >
                            检测框 ← 步骤 {st.boxes_source_step + 1}
                          </Badge>
                        )}
                        {st.masks_source_step != null && (
                          <Badge
                            variant="outline"
                            className="border-fuchsia-500/40 bg-fuchsia-500/10 text-[10px] text-fuchsia-700 dark:text-fuchsia-300"
                          >
                            掩码 ← 步骤 {st.masks_source_step + 1}
                          </Badge>
                        )}
                        {st.merge_source_steps && st.merge_source_steps.length > 0 && (
                          <Badge
                            variant="outline"
                            className="border-sky-500/40 bg-sky-500/10 text-[10px] text-sky-700 dark:text-sky-300"
                          >
                            汇入 ← 步骤{" "}
                            {st.merge_source_steps.map((s) => s + 1).join(" / ")}
                          </Badge>
                        )}
                        {st.route_guards && st.route_guards.length > 0 && (
                          <Badge
                            variant="outline"
                            className="border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-700 dark:text-rose-300"
                          >
                            条件路由：
                            {st.route_guards
                              .map(
                                (g) =>
                                  `步骤 ${g.if_step_index + 1}=${g.branch === "true" ? "IF" : "ELSE"}`
                              )
                              .join(" & ")}
                          </Badge>
                        )}
                        {(spec?.produces_heatmaps || modelProducesHeatmaps(st.model)) && (
                          <Badge
                            variant="outline"
                            className="gap-1 border-orange-500/40 bg-orange-500/10 text-[10px] text-orange-700 dark:text-orange-300"
                          >
                            <Flame className="size-2.5" />
                            输出热力图
                          </Badge>
                        )}
                        {spec && !spec.weights_ready && !st.disabled && (
                          <Badge
                            variant="outline"
                            className="border-amber-500/50 text-[11px] text-amber-600"
                          >
                            {spec.execution === "server" ? "待配 VLM 预设" : "权重未就绪"}
                          </Badge>
                        )}
                        {st.model === "yolo" && !st.disabled && (() => {
                          const mid = Number(st.params.model_id ?? 0)
                          const wm =
                            mid > 0
                              ? warehouseModels.find((m) => m.id === mid) ?? null
                              : null
                          if (mid <= 0) {
                            return (
                              <Badge
                                variant="outline"
                                className="border-amber-500/50 bg-amber-500/10 text-[11px] text-amber-700 dark:text-amber-300"
                              >
                                待选仓库模型
                              </Badge>
                            )
                          }
                          return (
                            <Badge
                              variant="outline"
                              className="border-indigo-500/40 bg-indigo-500/10 text-[11px] text-indigo-700 dark:text-indigo-300"
                            >
                              {wm
                                ? `${wm.project.name} v${wm.version} (${wm.yolo_version})`
                                : `模型 #${mid}`}
                            </Badge>
                          )
                        })()}
                        {boundSvc && (
                          <Badge
                            variant="outline"
                            className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                          >
                            <Zap className="mr-1 size-3" />
                            常驻：{boundSvc.name}（:{boundSvc.port}）
                          </Badge>
                        )}
                        {st.service_id && !boundSvc && (
                          <Badge
                            variant="outline"
                            className="gap-1 border-amber-500/50 bg-amber-500/10 pr-1 text-[11px] text-amber-700 dark:text-amber-300"
                          >
                            <AlertTriangle className="size-3" />
                            常驻服务 #{st.service_id} 未运行
                            <button
                              type="button"
                              title="清除已失效的常驻服务绑定"
                              onClick={() =>
                                setPipeline((prev) =>
                                  prev.map((item, i) =>
                                    i === idx ? { ...item, service_id: null } : item
                                  )
                                )
                              }
                              className="ml-0.5 rounded p-0.5 hover:bg-amber-500/20"
                            >
                              <X className="size-3" />
                            </button>
                          </Badge>
                        )}
                        {(st.node_id || st.device) && (
                          <Badge
                            variant="outline"
                            className="gap-1 border-sky-500/40 bg-sky-500/10 pr-1 text-[11px] text-sky-700 dark:text-sky-300"
                          >
                            <Cpu className="size-3" />
                            {[
                              st.node_id
                                ? stepNode
                                  ? `${stepNode.name}${stepNode.online ? "" : "（离线）"}`
                                  : `节点 #${st.node_id}`
                                : null,
                              st.device || null,
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                            <button
                              type="button"
                              title="清除步骤级算力覆盖，改由全局调度"
                              onClick={() =>
                                setPipeline((prev) =>
                                  prev.map((item, i) =>
                                    i === idx
                                      ? { ...item, node_id: null, device: "" }
                                      : item
                                  )
                                )
                              }
                              className="ml-0.5 rounded p-0.5 hover:bg-sky-500/20"
                            >
                              <X className="size-3" />
                            </button>
                          </Badge>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {!isNoServiceModel && spec?.execution !== "server" && matchingServices.length > 0 && (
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
                                !stepNeedsOKSamples(st.model, st.params) &&
                                !stepUsesBatchMode(st.model, st.params)
                                  ? "跟随全局（自动优先复用常驻）"
                                  : "跟随全局调度"}
                              </SelectItem>
                              {st.service_id && !boundSvc && (
                                <SelectItem value={String(st.service_id)}>
                                  ⚠️ 常驻服务 #{st.service_id}（未运行）
                                </SelectItem>
                              )}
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
                      mergeSourceLabels={st.merge_source_labels}
                      disabled={Boolean(st.disabled)}
                      onChange={(nextParams) =>
                        setPipeline((prev) => {
                          const updated = prev.map((item, i) =>
                            i === idx ? { ...item, params: nextParams } : item
                          )
                          return st.model === "result_merge"
                            ? syncDisabledDraftSteps(updated)
                            : updated
                        })
                      }
                      vlmPresets={vlmPresets}
                      warehouseModels={warehouseModels}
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
                      {targetNodeId && !selectedTargetNode && (() => {
                        const offlineNode = allServeNodes.find(
                          (n) => n.id === targetNodeId
                        )
                        return (
                          <SelectItem value={String(targetNodeId)}>
                            ⚠️ {offlineNode ? offlineNode.name : `节点 #${targetNodeId}`}（离线或已移除）
                          </SelectItem>
                        )
                      })()}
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
                    disabled={!selectedTargetNode && !targetDevice}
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
                      {targetDevice &&
                        targetDevice !== "cpu" &&
                        !(selectedTargetNode?.gpus ?? []).some(
                          (g) => `cuda:${g.index}` === targetDevice
                        ) && (
                          <SelectItem value={targetDevice}>
                            {targetDevice}（模板指定）
                          </SelectItem>
                        )}
                      {selectedTargetNode?.gpus.map((g) => (
                        <SelectItem key={g.index} value={`cuda:${g.index}`}>
                          GPU #{g.index} · {g.name}
                          {g.memory_free_bytes != null
                            ? `（空闲 ${formatBytes(g.memory_free_bytes)}）`
                            : ""}
                          {g.services.length > 0 ? ` · 已有 ${g.services.length} 服务` : ""}
                        </SelectItem>
                      ))}
                      {(selectedTargetNode || targetDevice === "cpu") && (
                        <SelectItem value="cpu">CPU</SelectItem>
                      )}
                    </SelectContent>
                  </Select>
                </div>
              </div>
            </CardContent>
          </Card>

          <div className="flex justify-end">
            <Button disabled={pipeline.length === 0} onClick={() => setStep(2)}>
              下一步：选择数据与样本
              <ArrowRight className="size-4" />
            </Button>
          </div>
        </div>
      )}

      {/* 步骤 2: 数据集、项目与按需自适应的 OK 正样本 / 已有框来源 */}
      {step === 2 && (
        <div className="grid gap-5">
          {/* 当前所选流程摘要栏 */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-muted/25 px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-muted-foreground">当前流程：</span>
              {pipeline.map((st, idx) => (
                <span key={st.uid} className="inline-flex items-center gap-1">
                  {idx > 0 && <ArrowRight className="size-3 text-muted-foreground" />}
                  <Badge
                    variant={st.disabled ? "outline" : "secondary"}
                    className={cn(
                      "text-[11px]",
                      st.disabled && "border-dashed text-muted-foreground line-through"
                    )}
                  >
                    {idx + 1}. {st.title?.trim() || stepDisplayName(st.model)}
                  </Badge>
                </span>
              ))}
              {!pipelineUsesVLM && (
                <Badge
                  variant="outline"
                  className="gap-1 border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                >
                  <ShieldCheck className="size-2.5" />
                  纯本地 · 无需 VLM
                </Badge>
              )}
              {pipelineProducesHeatmaps && (
                <Badge
                  variant="outline"
                  className="gap-1 border-orange-500/40 bg-orange-500/10 text-[10px] text-orange-700 dark:text-orange-300"
                >
                  <Flame className="size-2.5" />
                  生成异常热力图
                </Badge>
              )}
            </div>
            <Button type="button" size="xs" variant="ghost" onClick={() => setStep(1)}>
              调整流程
            </Button>
          </div>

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
                    placeholder="例如：产线A 边缘缺损纯本地异常预标注"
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
                <div className="grid max-h-56 gap-2 overflow-y-auto rounded-lg border p-2.5 sm:grid-cols-2">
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
                              {formatNumber(d.image_count)} 张图片 · 已标{" "}
                              {formatNumber(d.annotated_count)}
                            </div>
                          </div>
                        </label>
                        {checked && showOKSection && (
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
            </CardContent>
          </Card>

          {/* 当首步为 VLM / SAM 2.1 / SAM 3（框模式）时选择已有框来源 */}
          {firstNeedsBoxes && firstModel && (
            <Card className="border-primary/30 bg-primary/5">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">
                  首步为 {stepDisplayName(firstModel)} —— 选择已有候选框来源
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

          {/* 自适应 OK 正样本 / VLM 对照参考图选图器 */}
          {selectedDatasetIds.length > 0 && showOKSection ? (
            <Card>
              <CardHeader className="pb-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle className="flex flex-wrap items-center gap-2 text-base">
                      <span>
                        {pipelineHasAnomalyModel && !pipelineNeedsOK
                          ? "挑选 OK 正样本与 VLM 对照图（可选 · 已启用伪 OK 自举 / 零 OK 模式）"
                          : pipelineHasAnomalyModel && pipelineUsesVLM
                            ? "挑选 OK 正样本（正常参考图）与 VLM 对照图"
                            : pipelineHasAnomalyModel
                              ? "挑选 OK 正样本（用于异常检测构建正常特征记忆库）"
                              : "挑选 VLM 正常对照参考图（可选）"}
                      </span>
                      {!pipelineNeedsOK && (
                        <Badge
                          variant="outline"
                          className="border-emerald-500/40 bg-emerald-500/10 text-[10px] font-normal text-emerald-700 dark:text-emerald-300"
                        >
                          无需外部 OK 数据集
                        </Badge>
                      )}
                    </CardTitle>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {pipelineHasAnomalyModel && !pipelineNeedsOK
                        ? "当前流程无需外部 OK 正样本，执行时将自动按工况分域自举伪 OK 池与同域对照图；如需补充固定 OK 参考图，可在此可选勾选。"
                        : pipelineHasAnomalyModel && pipelineUsesVLM
                          ? "单击缩略图勾选为 OK 正样本（推荐 50–100 张、最少 ≥20 张，执行时自动按 SHA-256 去重），双击缩略图全屏查看；不指定固定参考图时，后端将为每张 NG 自动匹配视觉最相似的 OK 图。"
                          : pipelineHasAnomalyModel
                            ? "单击缩略图勾选为 OK 正常品正样本（推荐 50–100 张、最少 ≥20 张，或上方一键设为整库 OK，执行时自动按 SHA-256 去重）；未选中的图片将生成原始异常热力图与候选框。"
                            : "单击或点击左上角星标可选指定 1 张正常品图作为 VLM 三图对比参考图，双击缩略图可全屏查看大图；不选也可直接进行 VLM 审核。"}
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
                {pipelineNeedsOK &&
                  okImagesApprox > 0 &&
                  okImagesApprox < 20 &&
                  !okPrefixText.trim() && (
                    <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-2.5 text-xs text-amber-800 dark:text-amber-300">
                      <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                      <span>
                        <strong>数据质检提醒（非阻断）：</strong>当前已选 OK 正样本仅{" "}
                        <strong>{formatNumber(okImagesApprox)}</strong> 张（建议 50–100 张，最少 ≥20
                        张），可能导致 OK P99 自校准阈值波动或误报偏高。可继续运行，也可补充更多 OK 正常品图。
                      </span>
                    </div>
                  )}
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
                    {pipelineHasAnomalyModel && (
                      <Input
                        className="h-7 w-72 max-w-full text-xs"
                        value={okPrefixText}
                        onChange={(e) => setOkPrefixText(e.target.value)}
                        placeholder="按子目录前缀标记 OK（如 ok, normal）"
                      />
                    )}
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
                      if (pipelineHasAnomalyModel) {
                        if (!okDatasetIds.includes(img.dataset_id)) {
                          toggleOKImage(img.id)
                        }
                      } else {
                        starReference(img.id)
                      }
                    }}
                    onPreview={(_, index) => setLightboxIndex(index)}
                    getSelectLabel={(img) =>
                      pipelineHasAnomalyModel
                        ? `勾选或取消 OK 正样本 ${img.file_name}（双击全屏查看）`
                        : `设为 VLM 参考图 ${img.file_name}（双击全屏查看）`
                    }
                    tileClassName={(img) => {
                      const isOK =
                        pipelineHasAnomalyModel &&
                        (okDatasetIds.includes(img.dataset_id) || okImageIds.includes(img.id))
                      const isRef = pipelineUsesVLM && referenceImageId === img.id
                      return isRef
                        ? "border-amber-500 ring-2 ring-amber-500/40"
                        : isOK
                          ? "border-emerald-500"
                          : "border-transparent hover:border-muted-foreground/40"
                    }}
                    renderOverlay={(img, _, openPreview) => {
                      const isOK =
                        pipelineHasAnomalyModel &&
                        (okDatasetIds.includes(img.dataset_id) || okImageIds.includes(img.id))
                      const isRef = pipelineUsesVLM && referenceImageId === img.id
                      return (
                        <>
                          {pipelineUsesVLM && (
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
                          )}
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
                      const isOK =
                        pipelineHasAnomalyModel &&
                        (isWholeOK || okImageIds.includes(img.id))
                      const isRef = pipelineUsesVLM && referenceImageId === img.id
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
                          {pipelineHasAnomalyModel && (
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
                          )}
                          {pipelineUsesVLM && (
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
                          )}
                        </>
                      )
                    }}
                  />
                )}
              </CardContent>
            </Card>
          ) : selectedDatasetIds.length > 0 ? (
            <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-700 dark:text-emerald-300">
              <CheckCircle2 className="size-4 shrink-0" />
              <span>
                当前所选流程无需挑选 OK 正样本或 VLM 参考图，已选中的 {formatNumber(totalImages)}{" "}
                张图片将全部进入预标注推理。
              </span>
            </div>
          ) : null}

          <div className="flex justify-between">
            <Button variant="outline" onClick={() => setStep(1)}>
              <ArrowLeft className="size-4" />
              上一步：调整流程
            </Button>
            <Button
              disabled={selectedDatasetIds.length === 0}
              onClick={() => setStep(3)}
            >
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
                    placeholder="记录产线、批次或本次阈值/提示词调整要点…"
                  />
                </div>
              </div>

              <div className="grid gap-2 rounded-lg border bg-muted/20 p-3.5 text-xs">
                <div className="flex flex-wrap gap-x-6 gap-y-1.5">
                  <span>
                    数据集：<strong>{selectedDatasets.map((d) => d.name).join("、") || "未选择"}</strong>
                  </span>
                  {showOKSection && (
                    <span>
                      OK 正样本：
                      <strong>
                        {!pipelineNeedsOK && okImagesApprox === 0 && !okPrefixText.trim()
                          ? "自动伪 OK 自举（无需外部 OK 图）"
                          : `约 ${formatNumber(okImagesApprox)} 张`}
                      </strong>
                    </span>
                  )}
                  <span>
                    待预标注：
                    <strong>
                      约{" "}
                      {formatNumber(
                        Math.max(0, totalImages - (showOKSection ? okImagesApprox : 0))
                      )}{" "}
                      张
                    </strong>
                  </span>
                  {pipelineUsesVLM && referenceImageId && (
                    <span>
                      VLM 参考图：<strong>图片 #{referenceImageId}</strong>
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-x-6 gap-y-1.5">
                  <span>
                    常驻服务复用：
                    <strong>
                      {preferService ? "优先复用运行中常驻服务" : "仅使用显式绑定或按需执行"}
                    </strong>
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
                        <Badge
                          variant={st.disabled ? "outline" : "secondary"}
                          className={cn(
                            st.disabled && "border-dashed text-muted-foreground line-through"
                          )}
                        >
                          {idx + 1}. {st.title?.trim() || stepDisplayName(st.model)}
                          {st.disabled ? "（跳过）" : boundSvc ? ` ⚡:${boundSvc.port}` : ""}
                        </Badge>
                      </span>
                    )
                  })}
                  <ArrowRight className="size-3 text-muted-foreground" />
                  <Badge className="bg-emerald-600 hover:bg-emerald-600">
                    自动生成「模型审图」任务
                  </Badge>
                  {!pipelineUsesVLM && (
                    <Badge
                      variant="outline"
                      className="gap-1 border-emerald-500/40 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                    >
                      <ShieldCheck className="size-2.5" />
                      纯本地 · 无 VLM
                    </Badge>
                  )}
                  {pipelineProducesHeatmaps && (
                    <Badge
                      variant="outline"
                      className="gap-1 border-orange-500/40 bg-orange-500/10 text-[10px] text-orange-700 dark:text-orange-300"
                    >
                      <Flame className="size-2.5" />
                      输出异常热力图
                    </Badge>
                  )}
                </div>
              </div>

              {/* 预检警告 */}
              {selectedDatasetIds.length === 0 && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>尚未选择数据集，请返回第 2 步勾选至少 1 个数据集。</span>
                </div>
              )}

              {missingYoloModel && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    流程包含 YOLO 模型仓库推理步骤，但尚未选择具体权重模型。请返回第 1 步在 YOLO
                    步骤中选择一个已训练或上传的仓库模型。
                  </span>
                </div>
              )}

              {pipelineNeedsOK && okImagesApprox === 0 && !okPrefixText.trim() && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    流程包含需要 OK 正样本的异常检测模型（DINOv2 / Anomalib），请返回第 2
                    步勾选至少 1 张正常图或整数据集作为 OK 正样本，或在第 1 步绑定已加载记忆库的常驻服务。
                  </span>
                </div>
              )}

              {pipelineNeedsOK &&
                okImagesApprox > 0 &&
                okImagesApprox < 20 &&
                !okPrefixText.trim() && (
                  <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-300">
                    <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                    <span>
                      <strong>OK 正样本偏少提醒（非阻断）：</strong>当前仅选择{" "}
                      <strong>{formatNumber(okImagesApprox)}</strong> 张 OK 正样本（建议 50–100
                      张，最少 ≥20 张）。样本偏少时异常检测自校准阈值可能波动，但仍可直接提交运行。
                    </span>
                  </div>
                )}

              {pipelineUsesVLM && vlmPresets.length === 0 && (
                <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    当前流程包含 VLM 审核步骤，但平台尚未配置任何 LLM / VLM 预设。请前往{" "}
                    <Link
                      to={aiConfigPath("llm")}
                      className="font-medium underline underline-offset-4"
                    >
                      AI配置中心 · LLM配置
                    </Link>{" "}
                    配置，或返回第 1 步改选「纯本地（无需 VLM）」预设流程。
                  </span>
                </div>
              )}

              {pipeline.some((st) => {
                const spec = models.find((m) => m.key === st.model)
                return spec && spec.execution !== "server" && !spec.weights_ready
              }) && (
                <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                  <span>
                    部分本地视觉模型在平台目录中尚未检测到完整权重。若权重放置在远程训练节点本地目录则可正常执行；否则建议先前往{" "}
                    <Link
                      to={aiConfigPath("models")}
                      className="font-medium underline underline-offset-4"
                    >
                      AI配置中心 · 模型权重配置
                    </Link>{" "}
                    上传或在线拉取。
                  </span>
                </div>
              )}

              <div className="flex items-start gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-700 dark:text-emerald-300">
                <CheckCircle2 className="mt-0.5 size-4 shrink-0" />
                <span>
                  任务全部步骤完成后，平台会自动创建对应的「模型审图」任务（仅含待预标注图片，初始状态均为待审核
                  {pipelineProducesHeatmaps ? "，支持在任务详情与审图画布直接叠加查看异常热力图" : ""}
                  {pipelineUsesVLM ? "，附带 VLM 判定依据" : ""}
                  ），方便您复核改框后再手动合并为数据集审图版本。
                </span>
              </div>
            </CardContent>
          </Card>

          <div className="flex justify-between">
            <Button variant="outline" onClick={() => setStep(2)}>
              <ArrowLeft className="size-4" />
              上一步：数据与样本
            </Button>
            <Button
              disabled={submitting || selectedDatasetIds.length === 0}
              onClick={() => void handleSubmit()}
            >
              {submitting ? <Spinner /> : <Check className="size-4" />}
              提交并开始预标注
            </Button>
          </div>
        </div>
      )}

      {/* 另存为 AI 流水线模板弹窗 */}
      <Dialog open={saveTplOpen} onOpenChange={setSaveTplOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <Workflow className="size-4 text-primary" />
              另存为 AI 流水线模板
            </DialogTitle>
            <DialogDescription>
              将当前 {pipeline.length} 步模型编排（含参数与服务/节点绑定）自动生成节点式流水线模板，保存后可在「AI流水线」画布中继续扩展或复用。
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-3 py-1">
            <div className="grid gap-1.5">
              <Label className="text-xs">模板名称</Label>
              <Input
                className="h-8 text-xs"
                value={saveTplName}
                onChange={(e) => setSaveTplName(e.target.value)}
                placeholder="例如：产线 A 划痕 DINOv2→VLM 流水线"
              />
            </div>
            <div className="grid gap-1.5">
              <Label className="text-xs">模板说明（可选）</Label>
              <Textarea
                rows={3}
                className="text-xs"
                value={saveTplDesc}
                onChange={(e) => setSaveTplDesc(e.target.value)}
                placeholder="记录适用产品、阈值调参说明与预期输出…"
              />
            </div>
            <div className="flex flex-wrap items-center gap-1 rounded-md border bg-muted/30 p-2 text-[11px]">
              <span className="text-muted-foreground">节点链路：开始</span>
              {pipeline.map((st, idx) => (
                <span key={st.uid} className="inline-flex items-center gap-1">
                  <ArrowRight className="size-3 text-muted-foreground" />
                  <Badge
                    variant={st.disabled ? "outline" : "secondary"}
                    className={cn(
                      "text-[10px]",
                      st.disabled && "opacity-60 line-through"
                    )}
                  >
                    {idx + 1}. {st.title?.trim() || stepDisplayName(st.model)}
                    {st.disabled ? "（已跳过）" : ""}
                  </Badge>
                </span>
              ))}
              <ArrowRight className="size-3 text-muted-foreground" />
              <span className="text-muted-foreground">结束</span>
            </div>
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => setSaveTplOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              disabled={savingTpl}
              onClick={() => void handleSaveAsPipelineTemplate()}
            >
              {savingTpl ? "保存中…" : "保存模板"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
