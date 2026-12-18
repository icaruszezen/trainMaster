import { useMemo, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Link, useNavigate, useSearchParams } from "react-router"
import {
  ArrowLeft,
  Cpu,
  Database,
  Play,
  Save,
  ShieldCheck,
  Sparkles,
  Workflow,
} from "lucide-react"
import { toast } from "sonner"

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
import { dataVersionsQuery } from "@/features/data-versions/api"
import { datasetsQuery } from "@/features/datasets/api"
import { projectModelsQuery } from "@/features/models/api"
import { pipelineTemplatesQuery } from "@/features/pipelines/api"
import { prelabelVLMPresetsQuery } from "@/features/prelabel/api"
import { ProjectClassProfilesCard } from "@/features/projects/class-profiles-card"
import {
  projectClassesQuery,
  projectsQuery,
} from "@/features/projects/api"
import { trainingTemplatesQuery } from "@/features/training/api"
import { computeNodesQuery } from "@/features/training/compute-api"

import { cicdKeys, createCICDPipeline } from "./api"
import { CICD_LIST_PATH, cicdDetailPath } from "./paths"
import type {
  AutomationMode,
  InitStrategy,
  PreROIDomainPolicy,
} from "./types"

const INIT_STRATEGY_LABELS: Record<InitStrategy, string> = {
  base_finetune: "基线微调（始终从 M0 + 累积完整数据微调，稳健防漂移）",
  chain_finetune: "链式微调（上一轮最佳权重 → 新一轮持续微调，收敛更快）",
  scratch: "从头训练（按同架构每轮重头训练）",
}

const AUTOMATION_MODE_LABELS: Record<AutomationMode, string> = {
  auto: "全自动无人值守",
  human_gate: "人工审核门禁（VLM 标完暂停复核）",
}

const PRE_ROI_POLICY_LABELS: Record<PreROIDomainPolicy, string> = {
  align_yolo_original:
    "YOLO 推理对齐原图域（推荐：消除 pre_roi 裁剪域断层，保留黑帧拦截与异常检测 ROI）",
  keep_template: "沿用流水线模板原连线（保留上游 pre_roi 输入）",
  disable_roi_crop: "全局跳过 pre_roi 图像裁剪（全部模型基于原图推理）",
}

/**
 * 解析 CI/CD 训练覆盖参数 imgsz：支持单边长（如 "640"、"1280"）或
 * 矩形 [高, 宽]（如 "640,1280"、"640x1280"、"[640, 1280]"），均须为 32–4096 之间 32 的倍数。
 */
export function parseCICDOverrideImgsz(
  raw: string
): number | [number, number] | undefined {
  const trimmed = raw.trim().replace(/^\[|\]$/g, "").trim()
  if (!trimmed) return undefined
  const parts = trimmed
    .split(/[,xX\s]+/)
    .map((s) => s.trim())
    .filter(Boolean)
  const validateDim = (s: string): number => {
    const n = Number(s)
    if (!Number.isInteger(n) || n < 32 || n > 4096 || n % 32 !== 0) {
      throw new Error(
        `训练参数 imgsz（${s}）必须是 32–4096 之间且为 32 的倍数（如 640、1280 或 640,1280）`
      )
    }
    return n
  }
  if (parts.length === 1) {
    return validateDim(parts[0])
  }
  if (parts.length === 2) {
    return [validateDim(parts[0]), validateDim(parts[1])]
  }
  throw new Error("训练参数 imgsz 格式无效，请填写单边长（如 640）或 [高, 宽]（如 640,1280）")
}

function parseNumOr(raw: string, fallback: number): number {
  const t = raw.trim()
  if (t === "") return fallback
  const n = Number(t)
  return Number.isFinite(n) ? n : fallback
}

export function NewCICDPage() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [searchParams] = useSearchParams()
  const presetTemplateParam = Number(searchParams.get("template") ?? "0") || 0
  const presetProjectParam = Number(searchParams.get("project") ?? "0") || 0

  // Queries for selection options.
  const projectsQ = useQuery(projectsQuery())
  const templatesQ = useQuery(pipelineTemplatesQuery({ compatible_only: true }))
  const datasetsQ = useQuery(datasetsQuery())
  const vlmPresetsQ = useQuery(prelabelVLMPresetsQuery())
  const trainTemplatesQ = useQuery(trainingTemplatesQuery())
  const nodesQ = useQuery(computeNodesQuery)

  // Step 1: Core setup
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [projectId, setProjectId] = useState<number>(presetProjectParam)
  const [chosenTemplateId, setChosenTemplateId] =
    useState<number>(presetTemplateParam)
  const [chosenModelId, setChosenModelId] = useState<number | null>(null)
  const [miningDatasetIds, setMiningDatasetIds] = useState<number[]>([])
  const [okDatasetIds, setOkDatasetIds] = useState<number[]>([])

  // Project-scoped queries
  const modelsQ = useQuery({
    ...projectModelsQuery(projectId),
    enabled: projectId > 0,
  })
  const classesQ = useQuery({
    ...projectClassesQuery(projectId),
    enabled: projectId > 0,
  })
  const dataVersionsQ = useQuery({
    ...dataVersionsQuery(projectId),
    enabled: projectId > 0,
  })

  // Step 2: VLM P0 true-label config
  const [includeP1Target, setIncludeP1Target] = useState(false)
  const [chosenClasses, setChosenClasses] = useState<string[] | null>(null)
  const [autoSummarizeProfiles, setAutoSummarizeProfiles] = useState(true)
  const [skipFirstPassRejected, setSkipFirstPassRejected] = useState(true)
  const [skipPreviouslyMined, setSkipPreviouslyMined] = useState(true)
  const [allowSoloGrayBand, setAllowSoloGrayBand] = useState(false)
  const [vlmPresetId, setVlmPresetId] = useState<string>("default")
  const [minConfidence, setMinConfidence] = useState("0.60")
  const [vlmVotes, setVlmVotes] = useState("1")
  const [vlmWorkers, setVlmWorkers] = useState("4")
  const [objectContext, setObjectContext] = useState("")

  // Step 3: Data loop, training & compute
  const [chosenBaselineDvId, setChosenBaselineDvId] = useState<string | null>(
    null
  )
  const [freezeBaselineVal, setFreezeBaselineVal] = useState(true)
  const [protectBaselineAnnotations, setProtectBaselineAnnotations] =
    useState(true)
  const [skipPseudoAugmentation, setSkipPseudoAugmentation] = useState(true)
  const [enableGranularityFilter, setEnableGranularityFilter] = useState(true)
  const [maxP0PerRound, setMaxP0PerRound] = useState("100")
  const [baselineRepeatWeight, setBaselineRepeatWeight] = useState("1")
  const [includeP2a, setIncludeP2a] = useState(false)
  const [includeP3OK, setIncludeP3OK] = useState(false)
  const [p3OKMax, setP3OKMax] = useState("200")
  const [p3OKPosRatio, setP3OKPosRatio] = useState("1.0")
  const [splitTrain, setSplitTrain] = useState("80")
  const [splitVal, setSplitVal] = useState("20")
  const [initStrategy, setInitStrategy] =
    useState<InitStrategy>("base_finetune")
  const [trainTemplateId, setTrainTemplateId] = useState<string>("default")
  const [overrideEpochs, setOverrideEpochs] = useState("")
  const [overrideImgsz, setOverrideImgsz] = useState("")
  const [overrideBatch, setOverrideBatch] = useState("")
  const [overrideLr0, setOverrideLr0] = useState("")
  const [overrideRect, setOverrideRect] = useState(false)
  const [preROIDomainPolicy, setPreROIDomainPolicy] =
    useState<PreROIDomainPolicy>("align_yolo_original")
  const [syncPrelabelImgsz, setSyncPrelabelImgsz] = useState(true)
  const [targetNodeId, setTargetNodeId] = useState<string>("auto")
  const [targetDevice, setTargetDevice] = useState("0")

  // Step 4: Automation, evaluation, delivery & stopping
  const [automationMode, setAutomationMode] = useState<AutomationMode>("auto")
  const [maxRounds, setMaxRounds] = useState("5")
  const [minNewP0, setMinNewP0] = useState("5")
  const [patienceRounds, setPatienceRounds] = useState("2")
  const [evalEnabled, setEvalEnabled] = useState(false)
  const [disableAutoBaselineEval, setDisableAutoBaselineEval] = useState(false)
  const [chosenEvalDvId, setChosenEvalDvId] = useState<string | null>(null)
  const [evalSplit, setEvalSplit] = useState<string>("val")
  const [gateEnabled, setGateEnabled] = useState(true)
  const [gateMetric, setGateMetric] = useState<"map50" | "map50_95" | "f1">(
    "map50"
  )
  const [gateMaxDrop, setGateMaxDrop] = useState("0.01")
  const [gateMaxOverkill, setGateMaxOverkill] = useState("0.02")
  const [autoExportOnnx, setAutoExportOnnx] = useState(false)

  // Filter AI pipelines to those containing a YOLO node (prioritize YOLO leak triage templates).
  const yoloTemplates = useMemo(() => {
    const all = templatesQ.data?.items ?? []
    return all.filter((t) => t.model_keys.includes("yolo"))
  }, [templatesQ.data])

  const defaultTemplateId = useMemo(() => {
    const preferred =
      yoloTemplates.find((t) => t.builtin_key === "builtin_yolo_leak_triage") ??
      yoloTemplates[0]
    return preferred?.id ?? 0
  }, [yoloTemplates])

  const templateId = chosenTemplateId > 0 ? chosenTemplateId : defaultTemplateId

  const projectModels = useMemo(
    () => modelsQ.data?.items ?? [],
    [modelsQ.data]
  )
  const initialModelId = useMemo(() => {
    if (
      chosenModelId !== null &&
      projectModels.some((m) => m.id === chosenModelId)
    ) {
      return chosenModelId
    }
    return projectModels[0]?.id ?? 0
  }, [chosenModelId, projectModels])

  const defaultEnabledClasses = useMemo(() => {
    const list = classesQ.data?.items ?? []
    if (list.length === 0) return []
    const defaults = list
      .map((c) => c.name)
      .filter((n) => n.trim().toLowerCase() !== "ok")
    return defaults.length > 0 ? defaults : list.map((c) => c.name)
  }, [classesQ.data])

  const enabledClasses = useMemo(() => {
    if (chosenClasses === null) return defaultEnabledClasses
    const valid = new Set((classesQ.data?.items ?? []).map((c) => c.name))
    if (valid.size === 0) return chosenClasses
    return chosenClasses.filter((c) => valid.has(c))
  }, [chosenClasses, defaultEnabledClasses, classesQ.data])

  const readyDataVersions = useMemo(
    () =>
      (dataVersionsQ.data?.items ?? []).filter((dv) => dv.status === "ready"),
    [dataVersionsQ.data]
  )

  const baselineDvId = useMemo(() => {
    if (chosenBaselineDvId !== null) {
      if (
        chosenBaselineDvId === "none" ||
        readyDataVersions.some((dv) => String(dv.id) === chosenBaselineDvId)
      ) {
        return chosenBaselineDvId
      }
    }
    return readyDataVersions.length > 0 ? String(readyDataVersions[0].id) : "none"
  }, [chosenBaselineDvId, readyDataVersions])

  const evalDvId = useMemo(() => {
    if (
      chosenEvalDvId !== null &&
      readyDataVersions.some((dv) => String(dv.id) === chosenEvalDvId)
    ) {
      return chosenEvalDvId
    }
    return readyDataVersions.length > 0 ? String(readyDataVersions[0].id) : ""
  }, [chosenEvalDvId, readyDataVersions])

  const selectedEvalDv = readyDataVersions.find(
    (dv) => String(dv.id) === evalDvId
  )
  const effectiveEvalSplit =
    evalSplit === "test" && selectedEvalDv && selectedEvalDv.test_count === 0
      ? "val"
      : evalSplit

  const selectedProject = (projectsQ.data?.items ?? []).find(
    (p) => p.id === projectId
  )
  const selectedTemplate = yoloTemplates.find((t) => t.id === templateId)
  const selectedModel = projectModels.find((m) => m.id === initialModelId)
  const selectedModelLabel = selectedModel
    ? `v${selectedModel.version} · ${selectedModel.yolo_version} · ${selectedModel.file_name}`
    : undefined
  const selectedVlmPreset = (vlmPresetsQ.data?.items ?? []).find(
    (pr) => String(pr.id) === vlmPresetId
  )
  const selectedVlmPresetLabel =
    vlmPresetId === "default"
      ? "使用平台默认 VLM 预设"
      : selectedVlmPreset
        ? `${selectedVlmPreset.name}（${selectedVlmPreset.model}）`
        : undefined
  const selectedBaselineDv = readyDataVersions.find(
    (dv) => String(dv.id) === baselineDvId
  )
  const selectedBaselineDvLabel =
    baselineDvId === "none"
      ? "不挂接额外底池（仅使用挖掘池累积版本）"
      : selectedBaselineDv
        ? `v${selectedBaselineDv.version} · ${selectedBaselineDv.image_count.toLocaleString()} 图${selectedBaselineDv.note ? `（${selectedBaselineDv.note}）` : ""}`
        : undefined
  const selectedTrainTemplate = (trainTemplatesQ.data?.items ?? []).find(
    (tpl) => String(tpl.id) === trainTemplateId
  )
  const selectedTrainTemplateLabel =
    trainTemplateId === "default"
      ? "Ultralytics 默认参数"
      : selectedTrainTemplate?.name
  const needsOKSamples = Boolean(
    selectedTemplate?.validation?.prelabel?.needs_ok_samples
  )
  const selectedNode = (nodesQ.data?.items ?? []).find(
    (n) => String(n.id) === targetNodeId
  )
  const selectedNodeLabel =
    targetNodeId === "auto"
      ? "自动调度在线计算节点"
      : selectedNode
        ? `${selectedNode.name}（${selectedNode.status === "online" ? "在线" : "离线"} · ${selectedNode.hardware.gpus.length} GPU）`
        : undefined
  const selectedEvalDvLabel = selectedEvalDv
    ? `v${selectedEvalDv.version} · val ${selectedEvalDv.val_count} / test ${selectedEvalDv.test_count} 图`
    : undefined

  const handleProjectChange = (nextProjectId: number) => {
    setProjectId(nextProjectId)
    setChosenModelId(null)
    setChosenClasses(null)
    setChosenBaselineDvId(null)
    setChosenEvalDvId(null)
  }

  const toggleMiningDataset = (id: number) => {
    setMiningDatasetIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const toggleOKDataset = (id: number) => {
    setOkDatasetIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const toggleDefectClass = (cls: string) => {
    setChosenClasses(() =>
      enabledClasses.includes(cls)
        ? enabledClasses.filter((x) => x !== cls)
        : [...enabledClasses, cls]
    )
  }

  const createMut = useMutation({
    mutationFn: (startImmediately: boolean) => {
      if (projectId <= 0) throw new Error("请先选择所属项目")
      if (templateId <= 0) throw new Error("请选择包含 YOLO 节点的 AI 流水线模板")
      if (initialModelId <= 0) throw new Error("请选择初始基线 YOLO 模型")
      if (miningDatasetIds.length === 0)
        throw new Error("请至少选择一个待挖掘数据集")
      if (needsOKSamples && okDatasetIds.length === 0)
        throw new Error("所选 AI 流水线模板需要正常 OK 参考样本，请至少选择一个 OK 数据集")
      if (enabledClasses.length === 0)
        throw new Error("请至少勾选一个缺陷类别用于 VLM 真标签识别")
      if (evalEnabled && !evalDvId)
        throw new Error("开启固定集评估时请选择一个就绪的数据版本")

      const tr = parseNumOr(splitTrain, 80)
      const va = parseNumOr(splitVal, 20)
      if (!Number.isInteger(tr) || !Number.isInteger(va) || tr < 1 || va < 1 || tr + va > 100) {
        throw new Error("训练与验证比例必须为正整数且两者之和不能超过 100%")
      }
      const paramsOverride: Record<string, unknown> = {}
      const addNumOverride = (key: string, raw: string) => {
        if (!raw.trim()) return
        const n = Number(raw)
        if (!Number.isFinite(n)) {
          throw new Error(`训练参数 ${key} 不是有效数字`)
        }
        paramsOverride[key] = n
      }
      addNumOverride("epochs", overrideEpochs)
      const parsedImgsz = parseCICDOverrideImgsz(overrideImgsz)
      if (parsedImgsz !== undefined) {
        paramsOverride.imgsz = parsedImgsz
      }
      addNumOverride("batch", overrideBatch)
      addNumOverride("lr0", overrideLr0)
      if (overrideRect) {
        paramsOverride.rect = true
      }

      const maxP0Val = Math.max(0, Math.floor(parseNumOr(maxP0PerRound, 0)))
      const repeatWeightVal = Math.floor(parseNumOr(baselineRepeatWeight, 1))
      if (repeatWeightVal < 1 || repeatWeightVal > 5) {
        throw new Error("人工底库重采样倍率必须在 1 到 5 之间")
      }
      const p3RatioVal = includeP3OK
        ? Math.max(0, parseNumOr(p3OKPosRatio, 0))
        : 0
      if (p3RatioVal > 10) {
        throw new Error("P3_OK 动态正负样本比例不能超过 10")
      }

      const targetBuckets = includeP1Target
        ? ["p0_leak", "p1_suspect"]
        : ["p0_leak"]

      return createCICDPipeline({
        project_id: projectId,
        name:
          name.trim() ||
          `${selectedTemplate?.name ?? "YOLO 漏检挖掘"} · 自动迭代`,
        description: description.trim(),
        pipeline_template_id: templateId,
        mining_dataset_ids: miningDatasetIds,
        ok_selection: needsOKSamples ? { ok_dataset_ids: okDatasetIds } : {},
        initial_model_id: initialModelId,
        vlm_relabel_config: {
          target_buckets: targetBuckets,
          enabled_classes: enabledClasses,
          auto_summarize_profiles: autoSummarizeProfiles,
          samples_per_class: 4,
          vlm_preset_id: vlmPresetId === "default" ? null : Number(vlmPresetId),
          cloud_mode: "off",
          cloud_conf_threshold: 0.7,
          min_confidence: parseNumOr(minConfidence, 0.6),
          votes: parseNumOr(vlmVotes, 1),
          workers: parseNumOr(vlmWorkers, 4),
          crop_expand: 3.0,
          min_crop_px: 140,
          object_context: objectContext.trim(),
          disable_thinking: true,
          skip_first_pass_rejected: skipFirstPassRejected,
          skip_previously_mined: skipPreviouslyMined,
          allow_solo_gray_band: allowSoloGrayBand,
        },
        data_config: {
          baseline_data_version_id:
            baselineDvId === "none" ? null : Number(baselineDvId),
          freeze_baseline_val: baselineDvId !== "none" && freezeBaselineVal,
          protect_baseline_annotations: protectBaselineAnnotations,
          include_p2_yolo_ok: includeP2a,
          include_p3_ok_negatives: includeP3OK,
          p3_ok_max_per_round: parseNumOr(p3OKMax, 200),
          p3_ok_pos_ratio: p3RatioVal,
          max_p0_per_round: maxP0Val,
          baseline_repeat_weight: repeatWeightVal,
          skip_pseudo_augmentation: skipPseudoAugmentation,
          enable_granularity_filter: enableGranularityFilter,
          merge_iou_threshold: 0.5,
          split: {
            train: tr,
            val: va,
            test: 100 - tr - va,
            seed: 42,
            use_folders: false,
            group_by: "stem",
          },
          scope: "annotated",
          include_empty: true,
        },
        training_config: {
          init_strategy: initStrategy,
          template_id:
            trainTemplateId === "default" ? null : Number(trainTemplateId),
          params_override: paramsOverride,
          pre_roi_domain_policy: preROIDomainPolicy,
          sync_prelabel_imgsz: syncPrelabelImgsz,
        },
        evaluation_config: {
          enabled: evalEnabled,
          disable_auto_baseline_eval: !evalEnabled && disableAutoBaselineEval,
          source: evalEnabled
            ? {
                type: "data_version",
                data_version_id: Number(evalDvId),
                splits: [effectiveEvalSplit],
              }
            : { type: "" },
          options: { conf: 0.25, iou: 0.5 },
          gate: {
            enabled: evalEnabled && gateEnabled,
            primary_metric: gateMetric,
            max_drop: parseNumOr(gateMaxDrop, 0.01),
            max_overkill_delta: parseNumOr(gateMaxOverkill, 0),
            max_escape_delta: 0,
            min_improve_delta: 0.002,
          },
        },
        delivery_config: {
          auto_export_onnx: autoExportOnnx,
        },
        loop_config: {
          automation_mode: automationMode,
          max_rounds: parseNumOr(maxRounds, 5),
          min_new_p0_images: parseNumOr(minNewP0, 0),
          patience_rounds: parseNumOr(patienceRounds, 0),
        },
        compute_config: {
          target_node_id:
            targetNodeId === "auto" ? null : Number(targetNodeId),
          target_device: targetDevice.trim(),
        },
        start_immediately: startImmediately,
      })
    },
    onSuccess: (created, startImmediately) => {
      void qc.invalidateQueries({ queryKey: cicdKeys.all })
      toast.success(
        startImmediately
          ? "模型 CI/CD 已创建并启动第 1 轮迭代"
          : "模型 CI/CD 草稿已保存"
      )
      navigate(cicdDetailPath(created.id))
    },
    onError: (err) => {
      toast.error("创建模型 CI/CD 失败", {
        description: err instanceof Error ? err.message : String(err),
      })
    },
  })

  return (
    <div className="mx-auto max-w-5xl space-y-6 pb-10">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <Button variant="ghost" size="sm" asChild className="-ml-2">
            <Link to={CICD_LIST_PATH}>
              <ArrowLeft className="size-4" />
              返回模型 CI/CD
            </Link>
          </Button>
          <h1 className="text-2xl font-semibold tracking-tight">
            新建模型 CI/CD 自动迭代任务
          </h1>
          <p className="text-sm text-muted-foreground">
            绑定现有 AI 流水线与初始 YOLO 模型，自动完成「漏检挖掘 → VLM 复识 P0 真标签 → 累积数据版本 → 重新训练 → 复跑迭代」全闭环。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            disabled={createMut.isPending}
            onClick={() => createMut.mutate(false)}
          >
            <Save className="size-4" />
            保存草稿
          </Button>
          <Button
            disabled={createMut.isPending}
            onClick={() => createMut.mutate(true)}
          >
            {createMut.isPending ? <Spinner /> : <Play className="size-4" />}
            创建并立即启动
          </Button>
        </div>
      </div>

      {/* Section 1: Project, AI Pipeline & Mining Pool */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Workflow className="size-4 text-primary" />
            1. 项目、AI 流水线与挖掘数据源
          </CardTitle>
          <CardDescription>
            选择目标项目、包含 YOLO 节点的 AI 流水线模板（如 YOLO 通用漏检挖掘）、初始基线模型 M0 以及待持续挖掘的数据集。
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="min-w-0 space-y-1.5">
              <Label>任务名称</Label>
              <Input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="留空则按所选 AI 流水线自动命名"
              />
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>所属项目 *</Label>
              <Select
                value={projectId ? String(projectId) : ""}
                onValueChange={(v) => handleProjectChange(Number(v))}
              >
                <SelectTrigger className="w-full" title={selectedProject?.name}>
                  <SelectValue placeholder="请选择项目" />
                </SelectTrigger>
                <SelectContent>
                  {(projectsQ.data?.items ?? []).map((p) => (
                    <SelectItem key={p.id} value={String(p.id)}>
                      {p.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="min-w-0 space-y-1.5">
              <Label>AI 流水线模板（需包含 YOLO 节点）*</Label>
              <Select
                value={templateId ? String(templateId) : ""}
                onValueChange={(v) => setChosenTemplateId(Number(v))}
              >
                <SelectTrigger
                  className="w-full"
                  title={selectedTemplate?.name}
                >
                  <SelectValue placeholder="请选择 AI 流水线模板" />
                </SelectTrigger>
                <SelectContent>
                  {yoloTemplates.map((t) => (
                    <SelectItem key={t.id} value={String(t.id)}>
                      {t.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>初始基线 YOLO 模型 (M0) *</Label>
              <Select
                value={initialModelId ? String(initialModelId) : ""}
                onValueChange={(v) => setChosenModelId(Number(v))}
                disabled={projectId <= 0}
              >
                <SelectTrigger className="w-full" title={selectedModelLabel}>
                  <SelectValue
                    placeholder={
                      projectId <= 0 ? "请先选择项目" : "请选择初始模型"
                    }
                  />
                </SelectTrigger>
                <SelectContent>
                  {(modelsQ.data?.items ?? []).map((m) => (
                    <SelectItem key={m.id} value={String(m.id)}>
                      v{m.version} · {m.yolo_version} · {m.file_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="space-y-2">
            <Label>待挖掘与复跑数据集（挖掘池，可多选）*</Label>
            <div className="grid max-h-48 grid-cols-1 gap-2 overflow-y-auto rounded-lg border p-3 sm:grid-cols-2">
              {(datasetsQ.data?.items ?? []).map((ds) => {
                const checked = miningDatasetIds.includes(ds.id)
                return (
                  <label
                    key={ds.id}
                    className="flex min-w-0 items-center gap-2.5 rounded-md border px-2.5 py-2 text-xs cursor-pointer hover:bg-muted/40"
                  >
                    <Checkbox
                      checked={checked}
                      onCheckedChange={() => toggleMiningDataset(ds.id)}
                    />
                    <span
                      className="truncate font-medium flex-1"
                      title={ds.name}
                    >
                      {ds.name}
                    </span>
                    <Badge variant="secondary" className="text-[10px] shrink-0">
                      {ds.image_count.toLocaleString()} 图
                    </Badge>
                  </label>
                )
              })}
            </div>
          </div>

          {needsOKSamples && (
            <div className="space-y-2 rounded-lg border border-amber-300/70 bg-amber-500/5 p-3">
              <Label className="text-xs font-medium">
                正常 OK 参考样本数据集（所选 AI 流水线模板需要 OK 正样本）*
              </Label>
              <div className="grid max-h-40 grid-cols-1 gap-2 overflow-y-auto sm:grid-cols-2">
                {(datasetsQ.data?.items ?? []).map((ds) => {
                  const checked = okDatasetIds.includes(ds.id)
                  return (
                    <label
                      key={ds.id}
                      className="flex min-w-0 items-center gap-2.5 rounded-md border bg-background px-2.5 py-1.5 text-xs cursor-pointer hover:bg-muted/40"
                    >
                      <Checkbox
                        checked={checked}
                        onCheckedChange={() => toggleOKDataset(ds.id)}
                      />
                      <span
                        className="truncate font-medium flex-1"
                        title={ds.name}
                      >
                        {ds.name}
                      </span>
                      <Badge variant="secondary" className="text-[10px] shrink-0">
                        {ds.image_count.toLocaleString()} 图
                      </Badge>
                    </label>
                  )
                })}
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <Label>备注说明（可选）</Label>
            <Textarea
              rows={2}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="记录本次迭代实验的产线批次、目标缺陷或调优意图…"
            />
          </div>
        </CardContent>
      </Card>

      {/* Section 2: VLM P0 True-Label Re-classification & Class Visual Profiles */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Sparkles className="size-4 text-amber-500" />
            2. VLM 真实标签二次识别与项目类别视觉档案
          </CardTitle>
          <CardDescription>
            对 AI 流水线输出的 P0 漏检目标调用 VLM 进行项目闭集真标签分类；若勾选的缺陷类尚未生成视觉特征档案，系统会自动从项目已标注图中抽样总结中文特征（无标注样本则回退手填）。
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <div className="min-w-0 space-y-1.5 md:col-span-2">
              <Label>二阶段真标签 VLM 预设</Label>
              <Select value={vlmPresetId} onValueChange={setVlmPresetId}>
                <SelectTrigger
                  className="w-full"
                  title={selectedVlmPresetLabel}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="default">使用平台默认 VLM 预设</SelectItem>
                  {(vlmPresetsQ.data?.items ?? []).map((pr) => (
                    <SelectItem key={pr.id} value={String(pr.id)}>
                      {pr.name}（{pr.model}）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>最低入训置信度</Label>
              <Input
                type="number"
                step="0.05"
                min="0.1"
                max="0.99"
                value={minConfidence}
                onChange={(e) => setMinConfidence(e.target.value)}
              />
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>投票次数 / 并发数</Label>
              <div className="grid grid-cols-2 gap-2">
                <Input
                  type="number"
                  min="1"
                  max="5"
                  value={vlmVotes}
                  onChange={(e) => setVlmVotes(e.target.value)}
                  title="投票次数"
                />
                <Input
                  type="number"
                  min="1"
                  max="16"
                  value={vlmWorkers}
                  onChange={(e) => setVlmWorkers(e.target.value)}
                  title="并发数"
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-x-6 gap-y-2.5">
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-inc-p1"
                checked={includeP1Target}
                onCheckedChange={setIncludeP1Target}
              />
              <Label htmlFor="cicd-inc-p1" className="text-xs cursor-pointer">
                同时将 P1 存疑桶纳入 VLM 二次真标签识别（默认仅 P0 漏检桶）
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-auto-prof"
                checked={autoSummarizeProfiles}
                onCheckedChange={setAutoSummarizeProfiles}
              />
              <Label htmlFor="cicd-auto-prof" className="text-xs cursor-pointer">
                启动时自动从基线底库采样并总结缺失类别的视觉与尺度特征
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-skip-fp-rej"
                checked={skipFirstPassRejected}
                onCheckedChange={setSkipFirstPassRejected}
              />
              <Label
                htmlFor="cicd-skip-fp-rej"
                className="text-xs cursor-pointer"
              >
                跳过一审 VLM 已否决的候选框（防 drop_rejected=false 误复标）
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-skip-mined"
                checked={skipPreviouslyMined}
                onCheckedChange={setSkipPreviouslyMined}
              />
              <Label
                htmlFor="cicd-skip-mined"
                className="text-xs cursor-pointer"
              >
                已挖样本冷却（跳过前序轮次已沉淀入库的图片）
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-allow-gray"
                checked={allowSoloGrayBand}
                onCheckedChange={setAllowSoloGrayBand}
              />
              <Label
                htmlFor="cicd-allow-gray"
                className="text-xs cursor-pointer"
              >
                允许单模型灰带（0.05–0.25）直通 P0（默认关闭以阻断自激放大）
              </Label>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label>
              工件与产线场景补充说明（可选，留空时自动从所选 AI 流水线 VLM 节点继承）
            </Label>
            <Input
              value={objectContext}
              onChange={(e) => setObjectContext(e.target.value)}
              placeholder="留空则自动继承流水线 VLM 节点的领域上下文，如镀锌磁材多模态排错说明"
            />
          </div>

          {projectId > 0 && (classesQ.data?.items.length ?? 0) > 0 && (
            <div className="space-y-2">
              <Label>参与 VLM 闭集分类的项目缺陷类别（已自动排除 OK）*</Label>
              <div className="flex flex-wrap gap-2">
                {(classesQ.data?.items ?? []).map((c) => {
                  const active = enabledClasses.includes(c.name)
                  return (
                    <button
                      key={c.name}
                      type="button"
                      onClick={() => toggleDefectClass(c.name)}
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                        active
                          ? "border-primary bg-primary/10 text-primary"
                          : "border-border bg-muted/30 text-muted-foreground hover:bg-muted"
                      }`}
                    >
                      <span
                        className="size-2 rounded-full"
                        style={{ backgroundColor: c.color || "#64748b" }}
                      />
                      {c.name}
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          {projectId > 0 && enabledClasses.length > 0 && (
            <ProjectClassProfilesCard
              projectId={projectId}
              filterClassNames={enabledClasses}
              vlmPresetId={
                vlmPresetId === "default" ? null : Number(vlmPresetId)
              }
              objectContext={objectContext}
              compact
            />
          )}
        </CardContent>
      </Card>

      {/* Section 3: Data Loop, Training Strategy & Compute Pinning */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Database className="size-4 text-emerald-600" />
            3. 基线底池、自动训练策略与多卡算力绑定
          </CardTitle>
          <CardDescription>
            每轮将新确认的 P0 真标签非破坏性沉淀为审图版本，与基线底池逐轮累积合并为冻结 DataVersion 后自动触发 YOLO 训练。
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="min-w-0 space-y-1.5 md:col-span-2">
              <Label>基线底池数据版本（强烈推荐选择，防灾难性遗忘）</Label>
              <Select
                value={baselineDvId}
                onValueChange={setChosenBaselineDvId}
                disabled={projectId <= 0}
              >
                <SelectTrigger
                  className="w-full"
                  title={selectedBaselineDvLabel}
                >
                  <SelectValue placeholder="可选：继承已有冻结数据版本" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">
                    不挂接额外底池（仅使用挖掘池累积版本）
                  </SelectItem>
                  {readyDataVersions.map((dv) => (
                    <SelectItem key={dv.id} value={String(dv.id)}>
                      v{dv.version} · {dv.image_count.toLocaleString()} 图
                      {dv.note ? `（${dv.note}）` : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>新 DataVersion 训练 / 验证占比 (%)</Label>
              <div className="grid grid-cols-2 gap-2">
                <Input
                  type="number"
                  min="1"
                  max="99"
                  value={splitTrain}
                  onChange={(e) => setSplitTrain(e.target.value)}
                  placeholder="Train"
                />
                <Input
                  type="number"
                  min="1"
                  max="99"
                  value={splitVal}
                  onChange={(e) => setSplitVal(e.target.value)}
                  placeholder="Val"
                />
              </div>
            </div>
          </div>

          <div className="space-y-3 rounded-lg border bg-muted/20 p-3">
            <div className="text-xs font-medium text-foreground">
              数据防污染、配额平衡与标注粒度保护
            </div>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
              {baselineDvId !== "none" && (
                <div className="flex items-center gap-2">
                  <Switch
                    id="cicd-freeze-val"
                    checked={freezeBaselineVal}
                    onCheckedChange={setFreezeBaselineVal}
                  />
                  <Label
                    htmlFor="cicd-freeze-val"
                    className="text-xs cursor-pointer"
                  >
                    冻结基线人工 Val 验证集（新挖伪标签 100% 仅进 Train）
                  </Label>
                </div>
              )}
              <div className="flex items-center gap-2">
                <Switch
                  id="cicd-protect-gt"
                  checked={protectBaselineAnnotations}
                  onCheckedChange={setProtectBaselineAnnotations}
                />
                <Label
                  htmlFor="cicd-protect-gt"
                  className="text-xs cursor-pointer"
                >
                  基线人工真值写保护（禁止伪框覆盖人工标注）
                </Label>
              </div>
              <div className="flex items-center gap-2">
                <Switch
                  id="cicd-skip-pseudo-aug"
                  checked={skipPseudoAugmentation}
                  onCheckedChange={setSkipPseudoAugmentation}
                />
                <Label
                  htmlFor="cicd-skip-pseudo-aug"
                  className="text-xs cursor-pointer"
                >
                  伪标签免离线扩增（仅扩增人工底库）
                </Label>
              </div>
              <div className="flex items-center gap-2">
                <Switch
                  id="cicd-granularity-filter"
                  checked={enableGranularityFilter}
                  onCheckedChange={setEnableGranularityFilter}
                />
                <Label
                  htmlFor="cicd-granularity-filter"
                  className="text-xs cursor-pointer"
                >
                  启用图内去重、微噪点过滤与相邻同类碎片合并
                </Label>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="space-y-1">
                <Label className="text-xs">单轮 P0 合并配额上限（0 为不限）</Label>
                <Input
                  type="number"
                  min="0"
                  max="10000"
                  value={maxP0PerRound}
                  onChange={(e) => setMaxP0PerRound(e.target.value)}
                  className="h-8 text-xs"
                  title="按 VLM 置信度与风险分择优截断，防止单轮伪样本淹没人工底库"
                />
              </div>
              <div className="space-y-1">
                <Label className="text-xs">人工底库重采样倍率（1–5）</Label>
                <Input
                  type="number"
                  min="1"
                  max="5"
                  value={baselineRepeatWeight}
                  onChange={(e) => setBaselineRepeatWeight(e.target.value)}
                  className="h-8 text-xs"
                  title=">1 时为人工底库训练集生成独立硬链接重采样副本，提升真值梯度占比"
                />
              </div>
              {includeP3OK && (
                <div className="space-y-1">
                  <Label className="text-xs">P3_OK 动态负/正比例（0 为固定上限）</Label>
                  <Input
                    type="number"
                    step="0.2"
                    min="0"
                    max="10"
                    value={p3OKPosRatio}
                    onChange={(e) => setP3OKPosRatio(e.target.value)}
                    className="h-8 text-xs"
                    title="按本轮实际合入正样本数动态配比 P3_OK 负样本，并受上方上限约束"
                  />
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-6">
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-inc-p2a"
                checked={includeP2a}
                onCheckedChange={setIncludeP2a}
              />
              <Label htmlFor="cicd-inc-p2a" className="text-xs cursor-pointer">
                附带纳入 P2a 高置信确认图
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch
                id="cicd-inc-p3ok"
                checked={includeP3OK}
                onCheckedChange={setIncludeP3OK}
              />
              <Label htmlFor="cicd-inc-p3ok" className="text-xs cursor-pointer">
                附带抽样 P3_OK 作为空标注负样本（防过杀）
              </Label>
              {includeP3OK && (
                <Input
                  type="number"
                  min="10"
                  max="5000"
                  value={p3OKMax}
                  onChange={(e) => setP3OKMax(e.target.value)}
                  className="h-7 w-24 text-xs"
                  title="单轮 P3_OK 最大上限（张）"
                />
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="min-w-0 space-y-1.5">
              <Label>每轮 YOLO 权重继承策略</Label>
              <Select
                value={initStrategy}
                onValueChange={(v) => setInitStrategy(v as InitStrategy)}
              >
                <SelectTrigger
                  className="w-full"
                  title={INIT_STRATEGY_LABELS[initStrategy]}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="base_finetune">
                    {INIT_STRATEGY_LABELS.base_finetune}
                  </SelectItem>
                  <SelectItem value="chain_finetune">
                    {INIT_STRATEGY_LABELS.chain_finetune}
                  </SelectItem>
                  <SelectItem value="scratch">
                    {INIT_STRATEGY_LABELS.scratch}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>复用 YOLO 训练参数模板</Label>
              <Select
                value={trainTemplateId}
                onValueChange={setTrainTemplateId}
              >
                <SelectTrigger
                  className="w-full"
                  title={selectedTrainTemplateLabel}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="default">Ultralytics 默认参数</SelectItem>
                  {(trainTemplatesQ.data?.items ?? []).map((tpl) => (
                    <SelectItem key={tpl.id} value={String(tpl.id)}>
                      {tpl.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <div className="space-y-1">
              <Label className="text-xs">覆盖 Epochs（可选）</Label>
              <Input
                type="number"
                value={overrideEpochs}
                onChange={(e) => setOverrideEpochs(e.target.value)}
                placeholder="沿用模板"
              />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">覆盖 Imgsz（单值或 高,宽）</Label>
              <Input
                type="text"
                value={overrideImgsz}
                onChange={(e) => setOverrideImgsz(e.target.value)}
                placeholder="如 640、1280 或 640,1280"
              />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">覆盖 Batch（可选）</Label>
              <Input
                type="number"
                value={overrideBatch}
                onChange={(e) => setOverrideBatch(e.target.value)}
                placeholder="如 16"
              />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">覆盖 lr0（可选）</Label>
              <Input
                type="number"
                step="0.0005"
                value={overrideLr0}
                onChange={(e) => setOverrideLr0(e.target.value)}
                placeholder="如 0.002"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 rounded-lg border bg-muted/20 p-3 md:grid-cols-2">
            <div className="min-w-0 space-y-1.5">
              <Label className="text-xs">
                预标注 pre_roi 裁剪域与训练域对齐策略
              </Label>
              <Select
                value={preROIDomainPolicy}
                onValueChange={(v) =>
                  setPreROIDomainPolicy(v as PreROIDomainPolicy)
                }
              >
                <SelectTrigger
                  className="h-9 w-full"
                  title={PRE_ROI_POLICY_LABELS[preROIDomainPolicy]}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="align_yolo_original">
                    {PRE_ROI_POLICY_LABELS.align_yolo_original}
                  </SelectItem>
                  <SelectItem value="keep_template">
                    {PRE_ROI_POLICY_LABELS.keep_template}
                  </SelectItem>
                  <SelectItem value="disable_roi_crop">
                    {PRE_ROI_POLICY_LABELS.disable_roi_crop}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="flex flex-col justify-center gap-2.5">
              <div className="flex items-center gap-2">
                <Switch
                  id="cicd-rect-train"
                  checked={overrideRect}
                  onCheckedChange={setOverrideRect}
                />
                <Label
                  htmlFor="cicd-rect-train"
                  className="text-xs cursor-pointer"
                >
                  启用矩形批次训练（rect=true，保留窄条相机长宽比，自动兼容关闭 multi_scale）
                </Label>
              </div>
              <div className="flex items-center gap-2">
                <Switch
                  id="cicd-sync-imgsz"
                  checked={syncPrelabelImgsz}
                  onCheckedChange={setSyncPrelabelImgsz}
                />
                <Label
                  htmlFor="cicd-sync-imgsz"
                  className="text-xs cursor-pointer"
                >
                  自动将训练 imgsz / rect 同步至预标注 YOLO 推理节点
                </Label>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 rounded-lg border bg-muted/20 p-3 md:grid-cols-2">
            <div className="min-w-0 space-y-1.5">
              <Label className="flex items-center gap-1.5 text-xs">
                <Cpu className="size-3.5" />
                指定计算节点（统一用于 AI 流水线、训练与评估）
              </Label>
              <Select value={targetNodeId} onValueChange={setTargetNodeId}>
                <SelectTrigger
                  className="h-9 w-full"
                  title={selectedNodeLabel}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">自动调度在线计算节点</SelectItem>
                  {(nodesQ.data?.items ?? []).map((n) => (
                    <SelectItem key={n.id} value={String(n.id)}>
                      {n.name}（{n.status === "online" ? "在线" : "离线"} ·{" "}
                      {n.hardware.gpus.length} GPU）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label className="text-xs">
                指定 GPU 卡号（如 0、2、cpu，避免占用其它业务卡）
              </Label>
              <Input
                value={targetDevice}
                onChange={(e) => setTargetDevice(e.target.value)}
                placeholder="如 0 或 2（留空自动）"
                className="h-9"
              />
              {selectedNode && selectedNode.hardware.gpus.length > 0 && (
                <p className="break-words text-[11px] text-muted-foreground">
                  节点显卡：
                  {selectedNode.hardware.gpus
                    .map((g) => `GPU ${g.index}: ${g.name}`)
                    .join(" / ")}
                </p>
              )}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Section 4: Automation, Golden Eval Gate, Delivery & Stop Rules */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <ShieldCheck className="size-4 text-sky-600" />
            4. 自动化门禁、固定评估集、防退化与收敛条件
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <div className="min-w-0 space-y-1.5">
              <Label>人机协作模式</Label>
              <Select
                value={automationMode}
                onValueChange={(v) => setAutomationMode(v as AutomationMode)}
              >
                <SelectTrigger
                  className="w-full"
                  title={AUTOMATION_MODE_LABELS[automationMode]}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">
                    {AUTOMATION_MODE_LABELS.auto}
                  </SelectItem>
                  <SelectItem value="human_gate">
                    {AUTOMATION_MODE_LABELS.human_gate}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="min-w-0 space-y-1.5">
              <Label>本批次最大迭代轮数</Label>
              <Input
                type="number"
                min="1"
                max="50"
                value={maxRounds}
                onChange={(e) => setMaxRounds(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <Label>P0 数量收敛阈值（张）</Label>
              <Input
                type="number"
                min="0"
                value={minNewP0}
                onChange={(e) => setMinNewP0(e.target.value)}
                title="低于该值时自动收敛早停，0 表示不限"
              />
            </div>
            <div className="space-y-1.5">
              <Label>连续无提升早停轮数</Label>
              <Input
                type="number"
                min="0"
                max="20"
                value={patienceRounds}
                onChange={(e) => setPatienceRounds(e.target.value)}
                title="0 表示关闭"
              />
            </div>
          </div>

          <div className="space-y-3 rounded-lg border p-3.5">
            <div className="flex items-center justify-between">
              <div className="space-y-0.5">
                <Label htmlFor="cicd-eval-on" className="cursor-pointer">
                  绑定固定评估集与防退化质量门控
                </Label>
                <p className="text-xs text-muted-foreground">
                  第 0 轮自动跑初始模型 M0 基准评估，每轮训练后自动在同一固定集上定量对比 mAP / 过杀率 / 漏杀率。
                </p>
              </div>
              <Switch
                id="cicd-eval-on"
                checked={evalEnabled}
                onCheckedChange={setEvalEnabled}
              />
            </div>

            {!evalEnabled && baselineDvId !== "none" && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-sky-200/70 bg-sky-50/50 px-3 py-2 text-xs dark:border-sky-900/60 dark:bg-sky-950/20">
                <span className="text-muted-foreground">
                  {disableAutoBaselineEval
                    ? "已显式关闭默认基线 Val 回归门控兜底（本任务将不自动执行退化拦截）。"
                    : "未单独指定外部评估集时，系统将自动以基线数据版本的纯净 Val 子集作为默认黄金评估集，并开启防退化门控与早停。"}
                </span>
                <div className="flex items-center gap-2">
                  <Switch
                    id="cicd-disable-auto-eval"
                    checked={disableAutoBaselineEval}
                    onCheckedChange={setDisableAutoBaselineEval}
                  />
                  <Label
                    htmlFor="cicd-disable-auto-eval"
                    className="text-xs cursor-pointer"
                  >
                    关闭默认基线兜底
                  </Label>
                </div>
              </div>
            )}

            {evalEnabled && (
              <div className="space-y-3 border-t pt-3">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  <div className="min-w-0 space-y-1 md:col-span-2">
                    <Label className="text-xs">固定评估集（冻结数据版本）</Label>
                    <Select
                      value={evalDvId}
                      onValueChange={setChosenEvalDvId}
                    >
                      <SelectTrigger
                        className="h-9 w-full"
                        title={selectedEvalDvLabel}
                      >
                        <SelectValue placeholder="请选择数据版本" />
                      </SelectTrigger>
                      <SelectContent>
                        {readyDataVersions.map((dv) => (
                          <SelectItem key={dv.id} value={String(dv.id)}>
                            v{dv.version} · val {dv.val_count} / test{" "}
                            {dv.test_count} 图
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="min-w-0 space-y-1">
                    <Label className="text-xs">评估划分</Label>
                    <Select
                      value={effectiveEvalSplit}
                      onValueChange={setEvalSplit}
                    >
                      <SelectTrigger className="h-9 w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="val">验证集 (val)</SelectItem>
                        <SelectItem
                          value="test"
                          disabled={
                            selectedEvalDv !== undefined &&
                            selectedEvalDv.test_count === 0
                          }
                        >
                          测试集 (test)
                          {selectedEvalDv && selectedEvalDv.test_count === 0
                            ? "（无样本）"
                            : ""}
                        </SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <Switch
                    id="cicd-gate-on"
                    checked={gateEnabled}
                    onCheckedChange={setGateEnabled}
                  />
                  <Label
                    htmlFor="cicd-gate-on"
                    className="text-xs cursor-pointer"
                  >
                    启用防退化拦截（指标劣化超容忍值时拒绝晋级并停止后续复跑）
                  </Label>
                </div>

                {gateEnabled && (
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                    <div className="min-w-0 space-y-1">
                      <Label className="text-xs">主监控指标</Label>
                      <Select
                        value={gateMetric}
                        onValueChange={(v) =>
                          setGateMetric(v as "map50" | "map50_95" | "f1")
                        }
                      >
                        <SelectTrigger className="h-9 w-full">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="map50">mAP50</SelectItem>
                          <SelectItem value="map50_95">mAP50-95</SelectItem>
                          <SelectItem value="f1">F1</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    <div className="space-y-1">
                      <Label className="text-xs">最大允许下降幅度（如 0.01 = 1%）</Label>
                      <Input
                        type="number"
                        step="0.005"
                        min="0"
                        value={gateMaxDrop}
                        onChange={(e) => setGateMaxDrop(e.target.value)}
                        className="h-9"
                      />
                    </div>
                    <div className="space-y-1">
                      <Label className="text-xs">过杀率最大允许涨幅（0 为不限）</Label>
                      <Input
                        type="number"
                        step="0.005"
                        min="0"
                        value={gateMaxOverkill}
                        onChange={(e) => setGateMaxOverkill(e.target.value)}
                        className="h-9"
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center justify-between rounded-lg border p-3.5">
            <div className="space-y-0.5">
              <Label htmlFor="cicd-onnx-on" className="cursor-pointer">
                晋级模型自动导出 ONNX（CD 交付）
              </Label>
              <p className="text-xs text-muted-foreground">
                每轮训练并晋级入库模型仓库后，自动触发一次 ONNX 格式转换，便于直接部署上线。
              </p>
            </div>
            <Switch
              id="cicd-onnx-on"
              checked={autoExportOnnx}
              onCheckedChange={setAutoExportOnnx}
            />
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
