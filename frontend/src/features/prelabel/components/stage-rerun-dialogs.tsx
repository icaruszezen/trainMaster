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

function RecomputeBoxesForm({
  job,
  onOpenChange,
  onSuccess,
}: Omit<RecomputeProps, "open">) {
  const baseThreshold = job.calibration?.threshold ?? 0.5
  const initialMult = job.calibration?.multiplier ?? 1.0
  const hasRawHeatmaps = (job.counts.raw_heatmap_count ?? 0) > 0

  const [name, setName] = useState("")
  const [multiplier, setMultiplier] = useState<number>(initialMult)
  const [boxSource, setBoxSource] = useState<"heat" | "mask">(
    hasRawHeatmaps ? "heat" : "mask"
  )
  const [heatRatio, setHeatRatio] = useState<number>(0.55)
  const [peakWindow, setPeakWindow] = useState<number>(3)
  const [nmsIou, setNmsIou] = useState<number>(0.5)
  const [containThr, setContainThr] = useState<number>(0.75)
  const [minBoxFrac, setMinBoxFrac] = useState<number>(0.0002)
  const [maxBoxFrac, setMaxBoxFrac] = useState<number>(0.7)
  const [minArea, setMinArea] = useState<number>(0)
  const [maxBoxes, setMaxBoxes] = useState<number>(8)
  const [submitting, setSubmitting] = useState(false)

  const effectiveThr = baseThreshold * multiplier

  const handleSubmit = async () => {
    setSubmitting(true)
    try {
      const created = await recomputePrelabelJobBoxes(job.id, {
        name: name.trim() || undefined,
        box_source: boxSource,
        threshold_multiplier: boxSource === "heat" ? multiplier : undefined,
        heat_ratio: boxSource === "heat" ? heatRatio : undefined,
        peak_window: boxSource === "heat" ? peakWindow : undefined,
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
          阶段重算：调阈值与后处理出框（秒级 · 免重跑异常推理）
        </DialogTitle>
        <DialogDescription className="text-xs">
          {hasRawHeatmaps
            ? "直接基于已保存的原始浮点热力图（raw_heatmaps）重算候选框与 Mask，或对现有框重做后处理过滤，非破坏式生成全新标注版本，随时可切回旧版本。"
            : "当前任务未保存原始异常热图，将使用 mask 模式对现有候选框重新执行 NMS / 包含去重 / 面积占比等后处理过滤，非破坏式生成新版本。"}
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
              boxSource === "heat"
                ? `例如：阈值 ${multiplier.toFixed(2)}× 热核收缩版`
                : `例如：NMS ${nmsIou.toFixed(2)} 后处理重算版`
            }
          />
        </div>

        {/* 阈值倍率滑块（仅 heat 模式生效） */}
        {boxSource === "heat" && (
          <div className="grid gap-2 rounded-lg border bg-muted/25 p-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs font-medium">
                校准阈值倍率 (0.10× – 3.00×)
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

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label className="text-xs">出框来源 (box_source)</Label>
            <Select
              value={boxSource}
              onValueChange={(v) => setBoxSource(v as "heat" | "mask")}
            >
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="heat" disabled={!hasRawHeatmaps}>
                  heat（热核收缩直接出框与 Mask{hasRawHeatmaps ? "" : " · 无原始热图"}）
                </SelectItem>
                <SelectItem value="mask">mask（基于现有像素 Mask / 框重做后处理）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {boxSource === "heat" && (
            <>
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
              <div className="grid gap-1.5">
                <Label className="text-xs">热核保留比例 (heat_ratio)</Label>
                <NumericParamInput
                  step="0.05"
                  min={0.05}
                  max={0.95}
                  fallback={0.55}
                  value={heatRatio}
                  onChange={setHeatRatio}
                />
              </div>
            </>
          )}
          <div className="grid gap-1.5">
            <Label className="text-xs">NMS IoU 阈值 (nms_iou · 0 关闭)</Label>
            <NumericParamInput
              step="0.05"
              min={0}
              max={1.0}
              fallback={0.5}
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
              fallback={0.75}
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
              fallback={8}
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
