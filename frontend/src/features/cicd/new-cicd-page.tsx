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
import type { AutomationMode, InitStrategy } from "./types"

const INIT_STRATEGY_LABELS: Record<InitStrategy, string> = {
  base_finetune: "基线微调（始终从 M0 + 累积完整数据微调，稳健防漂移）",
  chain_finetune: "链式微调（上一轮最佳权重 → 新一轮持续微调，收敛更快）",
  scratch: "从头训练（按同架构每轮重头训练）",
}

const AUTOMATION_MODE_LABELS: Record<AutomationMode, string> = {
  auto: "全自动无人值守",
  human_gate: "人工审核门禁（VLM 标完暂停复核）",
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
  const [vlmPresetId, setVlmPresetId] = useState<string>("default")
  const [minConfidence, setMinConfidence] = useState("0.60")
  const [vlmVotes, setVlmVotes] = useState("1")
  const [vlmWorkers, setVlmWorkers] = useState("4")
  const [objectContext, setObjectContext] = useState("")

  // Step 3: Data loop, training & compute
  const [chosenBaselineDvId, setChosenBaselineDvId] = useState<string | null>(
    null
  )
  const [includeP2a, setIncludeP2a] = useState(false)
  const [includeP3OK, setIncludeP3OK] = useState(false)
  const [p3OKMax, setP3OKMax] = useState("200")
  const [splitTrain, setSplitTrain] = useState("80")
  const [splitVal, setSplitVal] = useState("20")
  const [initStrategy, setInitStrategy] =
    useState<InitStrategy>("base_finetune")
  const [trainTemplateId, setTrainTemplateId] = useState<string>("default")
  const [overrideEpochs, setOverrideEpochs] = useState("")
  const [overrideImgsz, setOverrideImgsz] = useState("")
  const [overrideBatch, setOverrideBatch] = useState("")
  const [overrideLr0, setOverrideLr0] = useState("")
  const [targetNodeId, setTargetNodeId] = useState<string>("auto")
  const [targetDevice, setTargetDevice] = useState("0")

  // Step 4: Automation, evaluation, delivery & stopping
  const [automationMode, setAutomationMode] = useState<AutomationMode>("auto")
  const [maxRounds, setMaxRounds] = useState("5")
  const [minNewP0, setMinNewP0] = useState("5")
  const [patienceRounds, setPatienceRounds] = useState("2")
  const [evalEnabled, setEvalEnabled] = useState(false)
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
      addNumOverride("imgsz", overrideImgsz)
      addNumOverride("batch", overrideBatch)
      addNumOverride("lr0", overrideLr0)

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
        },
        data_config: {
          baseline_data_version_id:
            baselineDvId === "none" ? null : Number(baselineDvId),
          include_p2_yolo_ok: includeP2a,
          include_p3_ok_negatives: includeP3OK,
          p3_ok_max_per_round: parseNumOr(p3OKMax, 200),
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
        },
        evaluation_config: {
          enabled: evalEnabled,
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

          <div className="flex flex-wrap items-center gap-6">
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
                启动时自动为缺特征且有标注样本的类别执行 VLM 特征总结
              </Label>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label>工件与产线场景补充说明（可选，会同时注入特征总结与分类 Prompt）</Label>
            <Input
              value={objectContext}
              onChange={(e) => setObjectContext(e.target.value)}
              placeholder="例如：镀锌磁材平面与长侧面检测，需注意区分正常金属反光、固定倒角阴影与真实崩缺/黑斑脏污"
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
              <Label className="text-xs">覆盖 Imgsz（可选）</Label>
              <Input
                type="number"
                value={overrideImgsz}
                onChange={(e) => setOverrideImgsz(e.target.value)}
                placeholder="如 640"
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
