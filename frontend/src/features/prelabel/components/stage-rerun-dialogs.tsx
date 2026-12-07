import { useState } from "react"
import { Bot, ScanEye, SlidersHorizontal } from "lucide-react"
import { toast } from "sonner"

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
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import {
  DEFAULT_INDUSTRIAL_DEFECT_TYPES,
  recomputePrelabelJobBoxes,
  startPrelabelJobVLMRelabel,
  syncPrelabelJobReview,
  type AnnotationVersion,
  type PrelabelJob,
  type VLMPreset,
} from "@/features/prelabel/api"
import {
  CommaListInput,
  NumericParamInput,
} from "@/features/prelabel/components/model-params-editor"

type RecomputeProps = {
  job: PrelabelJob
  open: boolean
  onOpenChange: (open: boolean) => void
  onSuccess: () => void
}

type BoxSourceMode = "mask" | "heat" | "vis"

const BOX_SOURCE_OPTIONS: {
  key: BoxSourceMode
  title: string
  subtitle: string
  needsHeatmap: boolean
}[] = [
  {
    key: "mask",
    title: "mask（分割细化）",
    subtitle: "复用任务已有的像素 Mask / 候选框",
    needsHeatmap: false,
  },
  {
    key: "heat",
    title: "heat（热核直出）",
    subtitle: "局部峰值 + heat_ratio 热核收缩 + min_core_ratio",
    needsHeatmap: true,
  },
  {
    key: "vis",
    title: "vis（整图阈值二值化）",
    subtitle: "整图 min-max 映射 0–255 后按 vis_thr 二值化",
    needsHeatmap: true,
  },
]

function RecomputeBoxesForm({
  job,
  onOpenChange,
  onSuccess,
}: Omit<RecomputeProps, "open">) {
  const baseThreshold = job.calibration?.threshold ?? 0.5
  const initialMult = job.calibration?.multiplier ?? 1.0
  const hasRawHeatmaps = (job.counts.raw_heatmap_count ?? 0) > 0
  const hasMasks = (job.counts.mask_count ?? 0) > 0
  const boxFilterStep = job.pipeline.find((s) => s.model === "box_filter")

  const [name, setName] = useState("")
  const [multiplier, setMultiplier] = useState<number>(initialMult)
  const [boxSources, setBoxSources] = useState<BoxSourceMode[]>(() => {
    if (hasRawHeatmaps && hasMasks) return ["mask", "heat"]
    if (hasRawHeatmaps) return ["heat"]
    return ["mask"]
  })
  const [combineMode, setCombineMode] = useState<"union" | "intersection">("union")
  const [heatRatio, setHeatRatio] = useState<number>(0.8)
  const [minCoreRatio, setMinCoreRatio] = useState<number>(0.2)
  const [peakWindow, setPeakWindow] = useState<number>(3)
  const [visThr, setVisThr] = useState<number>(200)
  const [nmsIou, setNmsIou] = useState<number>(() =>
    typeof boxFilterStep?.params?.nms_iou === "number"
      ? boxFilterStep.params.nms_iou
      : 0
  )
  const [containThr, setContainThr] = useState<number>(() =>
    typeof boxFilterStep?.params?.contain_thr === "number"
      ? boxFilterStep.params.contain_thr
      : 0.9
  )
  const [minBoxFrac, setMinBoxFrac] = useState<number>(() =>
    typeof boxFilterStep?.params?.min_box_frac === "number"
      ? boxFilterStep.params.min_box_frac
      : 0.0002
  )
  const [maxBoxFrac, setMaxBoxFrac] = useState<number>(() =>
    typeof boxFilterStep?.params?.max_box_frac === "number"
      ? boxFilterStep.params.max_box_frac
      : 0.7
  )
  const [minArea, setMinArea] = useState<number>(() =>
    typeof boxFilterStep?.params?.min_area === "number"
      ? boxFilterStep.params.min_area
      : 0
  )
  const [maxBoxes, setMaxBoxes] = useState<number>(() =>
    typeof boxFilterStep?.params?.max_boxes === "number"
      ? boxFilterStep.params.max_boxes
      : 2
  )
  const [submitting, setSubmitting] = useState(false)

  const usesHeat = boxSources.includes("heat")
  const usesVis = boxSources.includes("vis")
  const effectiveThr = baseThreshold * multiplier

  const toggleBoxSource = (mode: BoxSourceMode) => {
    setBoxSources((prev) => {
      if (prev.includes(mode)) {
        if (prev.length <= 1) return prev
        return prev.filter((m) => m !== mode)
      }
      return [...prev, mode]
    })
  }

  const handleSubmit = async () => {
    setSubmitting(true)
    try {
      const created = await recomputePrelabelJobBoxes(job.id, {
        name: name.trim() || undefined,
        box_source: boxSources[0],
        box_sources: boxSources,
        combine_mode: boxSources.length > 1 ? combineMode : "union",
        threshold_multiplier: usesHeat ? multiplier : undefined,
        heat_ratio: usesHeat ? heatRatio : undefined,
        min_core_ratio: usesHeat ? minCoreRatio : undefined,
        peak_window: usesHeat ? peakWindow : undefined,
        vis_thr: usesVis ? visThr : undefined,
        nms_iou: nmsIou,
        contain_thr: containThr,
        min_box_frac: minBoxFrac,
        max_box_frac: maxBoxFrac,
        min_area: minArea,
        max_boxes: maxBoxes,
      })
      toast.success(`已重算并激活新版本「${created.name}」（免重跑异常推理）`)
      onOpenChange(false)
      onSuccess()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "阈值重算失败")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <SlidersHorizontal className="size-4 text-primary" />
          阶段重算：三模式掩码组合与后处理出框（秒级 · 免重跑推理）
        </DialogTitle>
        <DialogDescription className="text-xs">
          {hasRawHeatmaps
            ? "支持多选 mask（分割）/ heat（热核直出）/ vis（整图阈值二值化），按像素级并集或交集统一取连通域出框，非破坏式生成全新标注版本。"
            : "当前任务未保存原始异常热图，将使用 mask 模式对现有候选框与掩码重新执行后处理过滤，非破坏式生成新版本。"}
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-4 py-1 text-xs">
        <div className="grid gap-1.5">
          <Label className="text-xs">新版本名称（留空自动命名）</Label>
          <Input
            className="h-8 text-xs"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={
              boxSources.length > 1
                ? `例如：${boxSources.join("+")} ${combineMode === "intersection" ? "交集" : "并集"}重算版`
                : usesHeat
                  ? `例如：阈值 ${multiplier.toFixed(2)}× 热核收缩版`
                  : usesVis
                    ? `例如：vis 阈值 ${visThr} 二值化版`
                    : `例如：后处理重算版`
            }
          />
        </div>

        {/* 三模式掩码来源多选 */}
        <div className="grid gap-2">
          <div className="flex items-center justify-between gap-2">
            <Label className="text-xs font-medium">
              出框掩码来源（可多选，至少保留 1 路）
            </Label>
            <span className="text-[11px] text-muted-foreground">
              已选：{boxSources.join(" + ")}
            </span>
          </div>
          <div className="grid gap-2 sm:grid-cols-3">
            {BOX_SOURCE_OPTIONS.map((opt) => {
              const checked = boxSources.includes(opt.key)
              const disabled = opt.needsHeatmap && !hasRawHeatmaps
              return (
                <button
                  key={opt.key}
                  type="button"
                  disabled={disabled}
                  onClick={() => toggleBoxSource(opt.key)}
                  className={`grid content-start gap-1 rounded-lg border p-2.5 text-left transition ${
                    disabled
                      ? "cursor-not-allowed border-dashed bg-muted/20 opacity-55"
                      : checked
                        ? "border-primary bg-primary/10 ring-1 ring-primary/40"
                        : "bg-card hover:border-primary/40"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold">{opt.title}</span>
                    <span
                      className={`inline-flex size-4 shrink-0 items-center justify-center rounded border text-[10px] font-bold ${
                        checked
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-muted-foreground/40 bg-background"
                      }`}
                    >
                      {checked ? "✓" : ""}
                    </span>
                  </div>
                  <span className="text-[11px] leading-snug text-muted-foreground">
                    {disabled ? "需先保存原始异常热图" : opt.subtitle}
                  </span>
                </button>
              )
            })}
          </div>
        </div>

        {/* 多路掩码汇总方式（选 ≥2 路时显示） */}
        {boxSources.length > 1 && (
          <div className="grid gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/5 p-3">
            <Label className="text-xs font-medium">
              多路掩码像素组合方式 (combine_mode)
            </Label>
            <Select
              value={combineMode}
              onValueChange={(v) => setCombineMode(v as "union" | "intersection")}
            >
              <SelectTrigger className="h-8 bg-background text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="union">
                  union（像素并集 · 任一路命中即保留，提升召回，默认推荐）
                </SelectItem>
                <SelectItem value="intersection">
                  intersection（像素交集 · 多路共同命中才保留，严控误报）
                </SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}

        {/* 阈值倍率滑块（仅启用 heat 时生效） */}
        {usesHeat && (
          <div className="grid gap-2 rounded-lg border bg-muted/25 p-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs font-medium">
                heat 校准阈值倍率 (0.10× – 3.00×)
              </Label>
              <span className="font-mono text-xs font-semibold text-orange-600 dark:text-orange-400">
                {multiplier.toFixed(2)}× → 生效阈值 {effectiveThr.toFixed(3)}
              </span>
            </div>
            <Slider
              min={0.1}
              max={3.0}
              step={0.05}
              value={[multiplier]}
              onValueChange={([v]) => {
                if (typeof v === "number") setMultiplier(v)
              }}
            />
            <div className="flex justify-between text-[11px] text-muted-foreground tabular-nums">
              <span>0.1×（高召回）</span>
              <span>基准阈值：{baseThreshold.toFixed(3)}</span>
              <span>3.0×（严过滤）</span>
            </div>
          </div>
        )}

        {/* vis 0~255 二值化阈值滑块（仅启用 vis 时生效） */}
        {usesVis && (
          <div className="grid gap-2 rounded-lg border border-amber-500/30 bg-amber-500/5 p-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs font-medium">
                vis 整图归一化二值化阈值 (vis_thr · 0–255)
              </Label>
              <span className="font-mono text-xs font-semibold text-amber-700 dark:text-amber-300">
                vis_thr = {visThr}
              </span>
            </div>
            <Slider
              min={10}
              max={250}
              step={5}
              value={[visThr]}
              onValueChange={([v]) => {
                if (typeof v === "number") setVisThr(v)
              }}
            />
            <div className="flex justify-between text-[11px] text-muted-foreground tabular-nums">
              <span>10（极宽松）</span>
              <span>推荐默认：200</span>
              <span>250（仅极高热区）</span>
            </div>
          </div>
        )}

        <div className="grid gap-3 sm:grid-cols-2">
          {usesHeat && (
            <>
              <div className="grid gap-1.5">
                <Label className="text-xs">热核保留比例 (heat_ratio)</Label>
                <NumericParamInput
                  step="0.05"
                  min={0.05}
                  max={0.95}
                  fallback={0.8}
                  value={heatRatio}
                  onChange={setHeatRatio}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">最小热核占比 (min_core_ratio)</Label>
                <NumericParamInput
                  step="0.05"
                  min={0}
                  max={1.0}
                  fallback={0.2}
                  value={minCoreRatio}
                  onChange={setMinCoreRatio}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">局部峰值窗口 (peak_window)</Label>
                <Select
                  value={String(peakWindow)}
                  onValueChange={(v) => setPeakWindow(Number(v))}
                >
                  <SelectTrigger className="h-8 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="3">3×3（灵敏）</SelectItem>
                    <SelectItem value="5">5×5（抗噪）</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </>
          )}
          <div className="grid gap-1.5">
            <Label className="text-xs">NMS IoU 阈值 (nms_iou · 0 关闭)</Label>
            <NumericParamInput
              step="0.05"
              min={0}
              max={1.0}
              fallback={0}
              value={nmsIou}
              onChange={setNmsIou}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">嵌套包含去重 (contain_thr · 0 关闭)</Label>
            <NumericParamInput
              step="0.05"
              min={0}
              max={1.0}
              fallback={0.9}
              value={containThr}
              onChange={setContainThr}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最小面积占比 (min_box_frac)</Label>
            <NumericParamInput
              step="0.0001"
              min={0}
              max={0.5}
              fallback={0.0002}
              value={minBoxFrac}
              onChange={setMinBoxFrac}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最大面积占比 (max_box_frac)</Label>
            <NumericParamInput
              step="0.05"
              min={0.05}
              max={1.0}
              fallback={0.7}
              value={maxBoxFrac}
              onChange={setMaxBoxFrac}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最小像素面积 (min_area)</Label>
            <NumericParamInput
              integer
              min={0}
              max={100000}
              fallback={0}
              value={minArea}
              onChange={setMinArea}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">单图最大框数 (max_boxes)</Label>
            <NumericParamInput
              integer
              min={1}
              max={100}
              fallback={2}
              value={maxBoxes}
              onChange={setMaxBoxes}
            />
          </div>
        </div>
      </div>

      <DialogFooter>
        <Button variant="outline" onClick={() => onOpenChange(false)}>
          取消
        </Button>
        <Button disabled={submitting} onClick={() => void handleSubmit()}>
          {submitting && <Spinner />}
          生成新候选框版本
        </Button>
      </DialogFooter>
    </>
  )
}

export function RecomputeBoxesDialog({
  job,
  open,
  onOpenChange,
  onSuccess,
}: RecomputeProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-xl">
        {open && (
          <RecomputeBoxesForm
            job={job}
            onOpenChange={onOpenChange}
            onSuccess={onSuccess}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

type VLMRelabelProps = {
  job: PrelabelJob
  annotations: AnnotationVersion[]
  vlmPresets: VLMPreset[]
  projectClasses: string[]
  open: boolean
  onOpenChange: (open: boolean) => void
  onSuccess: () => void
}

function VLMRelabelForm({
  job,
  annotations,
  vlmPresets,
  projectClasses,
  onOpenChange,
  onSuccess,
}: Omit<VLMRelabelProps, "open">) {
  const [name, setName] = useState("")
  const [sourceAnnId, setSourceAnnId] = useState<string>(() => {
    const latestNonVLM = annotations.find((a) => !a.vlm_labeled)
    if (latestNonVLM) return String(latestNonVLM.id)
    if (job.active_annotation_id) return String(job.active_annotation_id)
    return "active"
  })
  const [presetId, setPresetId] = useState<string>("default")
  const [cloudMode, setCloudMode] = useState<"off" | "low" | "all">("off")
  const [cloudPresetId, setCloudPresetId] = useState<string>("none")
  const [cloudConfThr, setCloudConfThr] = useState<number>(0.7)
  const [types, setTypes] = useState<string[]>(() =>
    projectClasses.length > 0 ? [...projectClasses] : [...DEFAULT_INDUSTRIAL_DEFECT_TYPES]
  )
  const [objectContext, setObjectContext] = useState(
    () => job.summary.vlm_prompt ?? ""
  )
  const [votes, setVotes] = useState<number>(1)
  const [workers, setWorkers] = useState<number>(4)
  const [disableThinking, setDisableThinking] = useState<boolean>(true)
  const [submitting, setSubmitting] = useState(false)

  const cloudAllMissingPreset = cloudMode === "all" && cloudPresetId === "none"

  const handleSubmit = async () => {
    if (cloudAllMissingPreset) {
      toast.error("cloud_mode=all 时必须指定云端 VLM 预设")
      return
    }
    setSubmitting(true)
    try {
      await startPrelabelJobVLMRelabel(job.id, {
        name: name.trim() || undefined,
        source_ann_id: sourceAnnId === "active" ? undefined : Number(sourceAnnId),
        preset_id: presetId === "default" ? undefined : Number(presetId),
        cloud_mode: cloudMode,
        cloud_preset_id:
          cloudMode !== "off" && cloudPresetId !== "none"
            ? Number(cloudPresetId)
            : undefined,
        cloud_conf_threshold: cloudMode === "low" ? cloudConfThr : undefined,
        types,
        object_context: objectContext.trim() || undefined,
        votes,
        workers,
        disable_thinking: disableThinking,
      })
      toast.success("已启动 VLM 独立审核打标签任务（免重跑检测与分割，将生成新版本）")
      onOpenChange(false)
      onSuccess()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "启动 VLM 独立打标失败")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <Bot className="size-4 text-violet-600" />
          VLM 独立审核打标签（严格三图协议 · 生成新标注版本）
        </DialogTitle>
        <DialogDescription className="text-xs">
          直接基于已有候选框版本运行严格三图 VLM 审核与闭集分类，不重跑异常检测与 SAM 分割，生成非破坏式新版本。
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-3.5 py-1 text-xs">
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label className="text-xs">新版本名称（留空自动命名）</Label>
            <Input
              className="h-8 text-xs"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如：Qwen3-VL 严格三图复核版"
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">来源候选框版本</Label>
            <Select value={sourceAnnId} onValueChange={setSourceAnnId}>
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="active">当前激活版本</SelectItem>
                {annotations.map((a) => (
                  <SelectItem key={a.id} value={String(a.id)}>
                    v{a.version_no} · {a.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          <div className="grid gap-1.5">
            <Label className="text-xs">主 VLM 端点预设</Label>
            <Select value={presetId} onValueChange={setPresetId}>
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="default">平台默认 VLM 预设</SelectItem>
                {vlmPresets.map((p) => (
                  <SelectItem key={p.id} value={String(p.id)}>
                    {p.name} ({p.model})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">投票次数 (votes)</Label>
            <NumericParamInput
              integer
              min={1}
              max={5}
              fallback={1}
              value={votes}
              onChange={setVotes}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">并发数 (workers)</Label>
            <NumericParamInput
              integer
              min={1}
              max={16}
              fallback={4}
              value={workers}
              onChange={setWorkers}
            />
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          <div className="grid gap-1.5">
            <Label className="text-xs">云端复核兜底 (cloud_mode)</Label>
            <Select
              value={cloudMode}
              onValueChange={(v) => setCloudMode(v as "off" | "low" | "all")}
            >
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="off">off（仅主 VLM）</SelectItem>
                <SelectItem value="low">low（低置信/解析失败走云端）</SelectItem>
                <SelectItem value="all">all（全量走云端）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {cloudMode !== "off" && (
            <div className="grid gap-1.5">
              <Label className="text-xs">云端 VLM 预设</Label>
              <Select value={cloudPresetId} onValueChange={setCloudPresetId}>
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">未指定</SelectItem>
                  {vlmPresets.map((p) => (
                    <SelectItem key={p.id} value={String(p.id)}>
                      {p.name} ({p.model})
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
          {cloudMode === "low" && (
            <div className="grid gap-1.5">
              <Label className="text-xs">云端触发阈值</Label>
              <NumericParamInput
                step="0.05"
                min={0.1}
                max={0.99}
                fallback={0.7}
                value={cloudConfThr}
                onChange={setCloudConfThr}
              />
            </div>
          )}
        </div>

        {cloudAllMissingPreset && (
          <p className="text-[11px] text-destructive">
            选择全量云端模式（all）时，请先指定一个云端 VLM 预设。
          </p>
        )}

        <div className="grid gap-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Label className="text-xs">闭集缺陷类型表 (types，严格校验)</Label>
            <div className="flex items-center gap-1.5">
              {projectClasses.length > 0 && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setTypes([...projectClasses])}
                >
                  带入项目类别 ({projectClasses.length})
                </Button>
              )}
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={() => setTypes([...DEFAULT_INDUSTRIAL_DEFECT_TYPES])}
              >
                恢复默认 8 类
              </Button>
            </div>
          </div>
          <CommaListInput
            value={types}
            onChange={setTypes}
            placeholder={DEFAULT_INDUSTRIAL_DEFECT_TYPES.join(", ")}
          />
        </div>

        <div className="grid gap-1.5">
          <Label className="text-xs">物体情况补充说明 (object_context · 可选)</Label>
          <Textarea
            rows={2}
            className="text-xs"
            value={objectContext}
            onChange={(e) => setObjectContext(e.target.value)}
            placeholder="补充产品材质、正常反光纹理说明，自动追加为「物体情况：…」"
          />
        </div>

        <div className="flex items-center justify-between rounded-md border px-3 py-2">
          <Label className="text-xs font-normal">
            关闭思考链（enable_thinking=false，稳定 JSON 输出）
          </Label>
          <Switch
            size="sm"
            checked={disableThinking}
            onCheckedChange={setDisableThinking}
          />
        </div>
      </div>

      <DialogFooter>
        <Button variant="outline" onClick={() => onOpenChange(false)}>
          取消
        </Button>
        <Button
          disabled={submitting || cloudAllMissingPreset}
          onClick={() => void handleSubmit()}
        >
          {submitting && <Spinner />}
          开始 VLM 审核打标
        </Button>
      </DialogFooter>
    </>
  )
}

export function VLMRelabelDialog({
  job,
  annotations,
  vlmPresets,
  projectClasses,
  open,
  onOpenChange,
  onSuccess,
}: VLMRelabelProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-2xl">
        {open && (
          <VLMRelabelForm
            job={job}
            annotations={annotations}
            vlmPresets={vlmPresets}
            projectClasses={projectClasses}
            onOpenChange={onOpenChange}
            onSuccess={onSuccess}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

type SyncReviewProps = {
  job: PrelabelJob
  activeAnnotation?: AnnotationVersion | null
  open: boolean
  onOpenChange: (open: boolean) => void
  onSynced: (reviewId: number) => void
}

function SyncReviewForm({
  job,
  activeAnnotation,
  onOpenChange,
  onSynced,
}: Omit<SyncReviewProps, "open">) {
  const [name, setName] = useState("")
  const [submitting, setSubmitting] = useState(false)

  const handleSubmit = async () => {
    setSubmitting(true)
    try {
      const res = await syncPrelabelJobReview(job.id, {
        annotation_id: activeAnnotation?.id ?? job.active_annotation_id ?? undefined,
        name: name.trim() || undefined,
      })
      toast.success(`已同步生成审图任务「${res.name}」`)
      onOpenChange(false)
      onSynced(res.id)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "同步审图任务失败")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <ScanEye className="size-4 text-emerald-600" />
          将当前版本同步生成审图任务
        </DialogTitle>
        <DialogDescription className="text-xs">
          将当前激活的标注版本
          {activeAnnotation ? `（v${activeAnnotation.version_no} · ${activeAnnotation.name}）` : ""}
          同步写入新的「模型审图」任务（含热力图、Mask、VLM 理由与红字异常提醒），便于人工复核并合并为正式数据集版本。
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-3 py-1">
        <div className="grid gap-1.5">
          <Label className="text-xs">审图任务名称（留空自动命名）</Label>
          <Input
            className="h-8 text-xs"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={
              activeAnnotation
                ? `${job.name} - v${activeAnnotation.version_no} 审图`
                : `${job.name} 审图`
            }
          />
        </div>
      </div>

      <DialogFooter>
        <Button variant="outline" onClick={() => onOpenChange(false)}>
          取消
        </Button>
        <Button
          className="bg-emerald-600 hover:bg-emerald-700"
          disabled={submitting}
          onClick={() => void handleSubmit()}
        >
          {submitting && <Spinner />}
          确认同步审图任务
        </Button>
      </DialogFooter>
    </>
  )
}

export function SyncReviewDialog({
  job,
  activeAnnotation,
  open,
  onOpenChange,
  onSynced,
}: SyncReviewProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <SyncReviewForm
            job={job}
            activeAnnotation={activeAnnotation}
            onOpenChange={onOpenChange}
            onSynced={onSynced}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}
