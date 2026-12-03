import { useState } from "react"

import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import type { PrelabelModelKey, VLMPreset } from "@/features/prelabel/api"
import { cn } from "@/lib/utils"

type Props = {
  model: PrelabelModelKey
  params: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
  vlmPresets?: VLMPreset[]
  projectClasses?: string[]
  compact?: boolean
  disabled?: boolean
}

export function CommaListInput({
  value,
  onChange,
  placeholder,
  disabled,
  className,
}: {
  value: string[]
  onChange: (next: string[]) => void
  placeholder?: string
  disabled?: boolean
  className?: string
}) {
  const joined = value.join(", ")
  const [text, setText] = useState(joined)
  const [focused, setFocused] = useState(false)

  return (
    <Input
      disabled={disabled}
      className={cn("h-8 text-xs", className)}
      value={focused ? text : joined}
      placeholder={placeholder}
      onFocus={() => {
        setText(joined)
        setFocused(true)
      }}
      onBlur={() => {
        setFocused(false)
        const parsed = text
          .split(/[,，]/)
          .map((s) => s.trim())
          .filter(Boolean)
        onChange(parsed)
        setText(parsed.join(", "))
      }}
      onChange={(e) => {
        const raw = e.target.value
        setText(raw)
        onChange(
          raw
            .split(/[,，]/)
            .map((s) => s.trim())
            .filter(Boolean)
        )
      }}
    />
  )
}

export function NumericParamInput({
  value,
  fallback,
  onChange,
  integer = false,
  min,
  max,
  step,
  disabled,
  className,
}: {
  value: number
  fallback: number
  onChange: (next: number) => void
  integer?: boolean
  min?: number
  max?: number
  step?: number | string
  disabled?: boolean
  className?: string
}) {
  const [text, setText] = useState(String(value))
  const [focused, setFocused] = useState(false)

  const clamp = (n: number) => {
    let v = integer ? Math.round(n) : n
    if (min !== undefined && v < min) v = min
    if (max !== undefined && v > max) v = max
    return v
  }

  return (
    <Input
      disabled={disabled}
      type="number"
      step={step}
      min={min}
      max={max}
      className={cn("h-8 text-xs", className)}
      value={focused ? text : String(value)}
      onFocus={() => {
        setText(String(value))
        setFocused(true)
      }}
      onBlur={() => {
        setFocused(false)
        const raw = text.trim()
        const parsed = integer ? parseInt(raw, 10) : parseFloat(raw)
        const finalVal = Number.isFinite(parsed) ? clamp(parsed) : fallback
        onChange(finalVal)
        setText(String(finalVal))
      }}
      onChange={(e) => {
        const raw = e.target.value
        setText(raw)
        const trimmed = raw.trim()
        if (trimmed === "" || trimmed === "-" || trimmed.endsWith(".")) return
        const parsed = integer ? parseInt(trimmed, 10) : parseFloat(trimmed)
        if (Number.isFinite(parsed)) {
          onChange(parsed)
        }
      }}
    />
  )
}

export function ModelParamsEditor({
  model,
  params,
  onChange,
  vlmPresets = [],
  projectClasses = [],
  compact = false,
  disabled = false,
}: Props) {
  const set = (key: string, value: unknown) => {
    if (disabled) return
    if (value === undefined) {
      const next = { ...params }
      delete next[key]
      onChange(next)
      return
    }
    onChange({ ...params, [key]: value })
  }

  const gridClass = compact
    ? "grid gap-2.5 grid-cols-2"
    : "grid gap-3 sm:grid-cols-2 lg:grid-cols-4"

  if (model === "dinov2") {
    const method = String(params.method ?? "subspacead")
    const batchZeroShot = Boolean(params.batch_zero_shot ?? false)
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className={cn("grid gap-1.5", compact && "col-span-2")}>
            <Label className="text-xs">异常建模方法</Label>
            <Select
              disabled={disabled}
              value={method}
              onValueChange={(v) => {
                if (disabled) return
                if (v === "memory_bank") {
                  onChange({ ...params, method: v, batch_zero_shot: false })
                } else {
                  set("method", v)
                }
              }}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="subspacead">SubspaceAD（PCA 子空间残差 · 推荐）</SelectItem>
                <SelectItem value="memory_bank">Memory Bank（最近邻余弦距离）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className={cn("grid gap-1.5", compact && "col-span-2")}>
            <Label className="text-xs">视觉骨干网络</Label>
            <Select
              disabled={disabled}
              value={String(params.backbone ?? "dinov2_vits14")}
              onValueChange={(v) => set("backbone", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="dinov2_vits14">DINOv2 ViT-S/14（默认内置）</SelectItem>
                <SelectItem value="dinov3_vits16">DINOv3 ViT-S/16（需可选权重）</SelectItem>
                <SelectItem value="dinov3_vitb16">DINOv3 ViT-B/16（需可选权重）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {method === "subspacead" && (
            <div className="grid gap-1.5">
              <Label className="text-xs">PCA 方差保留率 (pca_ev)</Label>
              <NumericParamInput
                disabled={disabled}
                step="0.01"
                min={0.7}
                max={0.999}
                fallback={0.99}
                value={Number(params.pca_ev ?? 0.99)}
                onChange={(v) => set("pca_ev", v)}
              />
            </div>
          )}
          <div className="grid gap-1.5">
            <Label className="text-xs">异常得分阈值 (0–1)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0.05}
              max={0.99}
              fallback={0.45}
              value={Number(params.score_threshold ?? 0.45)}
              onChange={(v) => set("score_threshold", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">每图最大候选框数</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={50}
              fallback={3}
              value={Number(params.max_boxes ?? 3)}
              onChange={(v) => set("max_boxes", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最小连通面积 (px²)</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={10}
              max={50000}
              fallback={120}
              value={Number(params.min_area ?? 120)}
              onChange={(v) => set("min_area", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">默认候选标签名</Label>
            <Input
              disabled={disabled}
              className="h-8 text-xs"
              value={String(params.default_label ?? "defect")}
              onChange={(e) => set("default_label", e.target.value)}
              placeholder="defect"
            />
          </div>
        </div>
        {method === "subspacead" && (
          <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5">
            <Label className="text-xs font-normal">
              零 OK 样本批量子空间模式（无需事先挑选 OK 正样本，直接在批次内拟合主子空间）
            </Label>
            <Switch
              size="sm"
              disabled={disabled}
              checked={batchZeroShot}
              onCheckedChange={(checked) => set("batch_zero_shot", checked)}
            />
          </div>
        )}
      </div>
    )
  }

  if (model === "anomalib") {
    return (
      <div className={gridClass}>
        <div className={cn("grid gap-1.5", compact && "col-span-2")}>
          <Label className="text-xs">异常检测算法</Label>
          <Select
            disabled={disabled}
            value={String(params.algorithm ?? "patchcore")}
            onValueChange={(v) => set("algorithm", v)}
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="patchcore">PatchCore（Coreset 记忆库 · 推荐）</SelectItem>
              <SelectItem value="anomalydino">AnomalyDINO（PCA 前景 + 多视角）</SelectItem>
              <SelectItem value="dinomaly">Dinomaly（多层瓶颈重构）</SelectItem>
              <SelectItem value="anomalyvfm">AnomalyVFM（基础模型多尺度重构）</SelectItem>
              <SelectItem value="winclip">WinCLIP（零/少样本窗口对比）</SelectItem>
              <SelectItem value="cfa">CFA（耦合超球体特征适应）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">异常得分阈值 (0–1)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={0.5}
            value={Number(params.score_threshold ?? 0.5)}
            onChange={(v) => set("score_threshold", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">每图最大候选框数</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={1}
            max={50}
            fallback={3}
            value={Number(params.max_boxes ?? 3)}
            onChange={(v) => set("max_boxes", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">最小连通面积 (px²)</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={10}
            max={50000}
            fallback={120}
            value={Number(params.min_area ?? 120)}
            onChange={(v) => set("min_area", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">默认候选标签名</Label>
          <Input
            disabled={disabled}
            className="h-8 text-xs"
            value={String(params.default_label ?? "defect")}
            onChange={(e) => set("default_label", e.target.value)}
            placeholder="defect"
          />
        </div>
      </div>
    )
  }

  if (model === "musc") {
    const rList = Array.isArray(params.r_list)
      ? (params.r_list as unknown[]).map((x) => String(x)).filter(Boolean)
      : ["1", "3", "5"]
    return (
      <div className={gridClass}>
        <div className="grid gap-1.5">
          <Label className="text-xs">互评批次大小 (batch_size)</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={2}
            max={64}
            fallback={16}
            value={Number(params.batch_size ?? 16)}
            onChange={(v) => set("batch_size", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">LNAMD 多尺度邻域 (r_list)</Label>
          <CommaListInput
            disabled={disabled}
            value={rList}
            onChange={(next) => {
              const nums = next
                .map((s) => parseInt(s, 10))
                .filter((n) => Number.isFinite(n) && n >= 1 && n <= 9)
              set("r_list", nums.length > 0 ? nums : [1, 3, 5])
            }}
            placeholder="1, 3, 5"
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">异常得分阈值 (0–1)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={0.45}
            value={Number(params.score_threshold ?? 0.45)}
            onChange={(v) => set("score_threshold", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">每图最大候选框数</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={1}
            max={50}
            fallback={3}
            value={Number(params.max_boxes ?? 3)}
            onChange={(v) => set("max_boxes", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">最小连通面积 (px²)</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={10}
            max={50000}
            fallback={120}
            value={Number(params.min_area ?? 120)}
            onChange={(v) => set("min_area", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">默认候选标签名</Label>
          <Input
            disabled={disabled}
            className="h-8 text-xs"
            value={String(params.default_label ?? "defect")}
            onChange={(e) => set("default_label", e.target.value)}
            placeholder="defect"
          />
        </div>
      </div>
    )
  }

  if (model === "llmdet" || model === "groundingdino") {
    const defaultMax = model === "llmdet" ? 25 : 20
    return (
      <div className={gridClass}>
        <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2 lg:col-span-4")}>
          <Label className="text-xs">
            文本提示词（英文词组，用 <code className="rounded bg-muted px-1">.</code> 分隔）
          </Label>
          <Input
            disabled={disabled}
            className="h-8 text-xs"
            value={String(params.caption ?? "defect . scratch . dent . stain")}
            onChange={(e) => set("caption", e.target.value)}
            placeholder="scratch . dent . crack . stain"
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">框阈值 (box_threshold)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.95}
            fallback={0.3}
            value={Number(params.box_threshold ?? 0.3)}
            onChange={(v) => set("box_threshold", v)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">文本阈值 (text_threshold)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.95}
            fallback={0.25}
            value={Number(params.text_threshold ?? 0.25)}
            onChange={(v) => set("text_threshold", v)}
          />
        </div>
        <div className={cn("grid gap-1.5", compact && "col-span-2")}>
          <Label className="text-xs">每图最大框数</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={1}
            max={100}
            fallback={defaultMax}
            value={Number(params.max_boxes ?? defaultMax)}
            onChange={(v) => set("max_boxes", v)}
          />
        </div>
      </div>
    )
  }

  if (model === "yoloe26") {
    const promptMode = String(params.prompt_mode ?? "text")
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className={cn("grid gap-1.5", compact && "col-span-2")}>
            <Label className="text-xs">提示模式 (prompt_mode)</Label>
            <Select
              disabled={disabled}
              value={promptMode}
              onValueChange={(v) => set("prompt_mode", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="text">文本开放词表（text）</SelectItem>
                <SelectItem value="visual">SAVPE 视觉范例框（visual）</SelectItem>
                <SelectItem value="prompt_free">免提示 4585 类（prompt_free）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {promptMode === "text" && (
            <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2 lg:col-span-3")}>
              <Label className="text-xs">目标类别列表（逗号分隔）</Label>
              <CommaListInput
                disabled={disabled}
                value={
                  Array.isArray(params.classes)
                    ? params.classes.map(String)
                    : typeof params.classes === "string"
                      ? params.classes
                          .split(/[,，\n]+/)
                          .map((s) => s.trim())
                          .filter(Boolean)
                      : ["defect", "scratch", "dent", "stain"]
                }
                onChange={(next) => set("classes", next)}
                placeholder="defect, scratch, dent, crack"
              />
            </div>
          )}
          <div className="grid gap-1.5">
            <Label className="text-xs">置信度阈值 (conf)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0.01}
              max={0.95}
              fallback={promptMode === "visual" ? 0.05 : 0.25}
              value={Number(params.conf ?? (promptMode === "visual" ? 0.05 : 0.25))}
              onChange={(v) => set("conf", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">NMS IoU 阈值</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0.1}
              max={0.95}
              fallback={0.5}
              value={Number(params.iou ?? 0.5)}
              onChange={(v) => set("iou", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">每图最大目标数</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={100}
              fallback={30}
              value={Number(params.max_boxes ?? 30)}
              onChange={(v) => set("max_boxes", v)}
            />
          </div>
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5">
          <Label className="text-xs font-normal">同时输出实例分割像素 Mask</Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.output_masks ?? true)}
            onCheckedChange={(checked) => set("output_masks", checked)}
          />
        </div>
      </div>
    )
  }

  if (model === "wevisone") {
    const task = String(params.task ?? "detection")
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className={cn("grid gap-1.5", compact && "col-span-2")}>
            <Label className="text-xs">视觉任务类型 (task)</Label>
            <Select disabled={disabled} value={task} onValueChange={(v) => set("task", v)}>
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="detection">detection（开放检测框）</SelectItem>
                <SelectItem value="referring">referring（复杂指代定位）</SelectItem>
                <SelectItem value="segmentation">segmentation（像素级分割）</SelectItem>
                <SelectItem value="matting">matting（精细前景抠图）</SelectItem>
                <SelectItem value="point">point（目标中心点位）</SelectItem>
                <SelectItem value="count_box">count_box（密集目标计数+框）</SelectItem>
                <SelectItem value="ocr">ocr（场景文本检测）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {task !== "ocr" && (
            <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2 lg:col-span-3")}>
              <Label className="text-xs">目标描述 / 类别查询 (query，支持中英文)</Label>
              <Input
                disabled={disabled}
                className="h-8 text-xs"
                value={String(params.query ?? "defect, scratch, dent")}
                onChange={(e) => set("query", e.target.value)}
                placeholder="例如：金属表面边缘崩缺、划痕、脏污"
              />
            </div>
          )}
          <div className="grid gap-1.5">
            <Label className="text-xs">最大输出目标数</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={100}
              fallback={30}
              value={Number(params.max_boxes ?? 30)}
              onChange={(v) => set("max_boxes", v)}
            />
          </div>
          {(task === "segmentation" || task === "matting") && (
            <div className="grid gap-1.5">
              <Label className="text-xs">Mask 二值化阈值</Label>
              <NumericParamInput
                disabled={disabled}
                step="0.05"
                min={0.1}
                max={0.95}
                fallback={0.5}
                value={Number(params.mask_threshold ?? 0.5)}
                onChange={(v) => set("mask_threshold", v)}
              />
            </div>
          )}
        </div>
        {(task === "segmentation" || task === "matting") && (
          <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5">
            <Label className="text-xs font-normal">用像素 Mask 外接矩形收紧检测框</Label>
            <Switch
              size="sm"
              disabled={disabled}
              checked={Boolean(params.tighten_boxes ?? true)}
              onCheckedChange={(checked) => set("tighten_boxes", checked)}
            />
          </div>
        )}
      </div>
    )
  }

  if (model === "locateanything") {
    const mode = String(params.mode ?? "detect")
    const genMode = String(params.generation_mode ?? "hybrid")
    const categories = Array.isArray(params.categories)
      ? (params.categories as unknown[]).map((x) => String(x)).filter(Boolean)
      : typeof params.categories === "string"
        ? params.categories
            .split(/[,，]/)
            .map((s) => s.trim())
            .filter(Boolean)
        : []
    return (
      <div className={gridClass}>
        <div className={cn("grid gap-1.5", compact && "col-span-2")}>
          <Label className="text-xs">定位模式</Label>
          <Select disabled={disabled} value={mode} onValueChange={(v) => set("mode", v)}>
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="detect">detect（多类别检测框）</SelectItem>
              <SelectItem value="ground">ground（短语指代定位）</SelectItem>
              <SelectItem value="point">point（目标点位定位）</SelectItem>
              <SelectItem value="detect_text">detect_text（文字区域检测）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className={cn("grid gap-1.5", compact && "col-span-2")}>
          <Label className="text-xs">解码模式 (generation_mode)</Label>
          <Select
            disabled={disabled}
            value={genMode}
            onValueChange={(v) => set("generation_mode", v)}
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="hybrid">hybrid（并行解码 · 推荐）</SelectItem>
              <SelectItem value="fast">fast（极速并行）</SelectItem>
              <SelectItem value="slow">slow（自回归精检）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        {mode === "ground" || mode === "point" ? (
          <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2")}>
            <Label className="text-xs">定位短语 (phrase)</Label>
            <Input
              disabled={disabled}
              className="h-8 text-xs"
              value={String(params.phrase ?? "")}
              onChange={(e) => set("phrase", e.target.value)}
              placeholder="edge chipping on metal surface"
            />
          </div>
        ) : mode === "detect" ? (
          <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2")}>
            <Label className="text-xs">目标类别列表（逗号分隔，自动拼接 &lt;/c&gt;）</Label>
            <CommaListInput
              disabled={disabled}
              value={categories}
              onChange={(next) => set("categories", next)}
              placeholder="defect, scratch, dent"
            />
          </div>
        ) : null}
        <div className={cn("grid gap-1.5", compact && "col-span-2")}>
          <Label className="text-xs">最大目标数</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={1}
            max={100}
            fallback={30}
            value={Number(params.max_boxes ?? 30)}
            onChange={(v) => set("max_boxes", v)}
          />
        </div>
      </div>
    )
  }

  if (model === "sam2") {
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">Mask 选取模式</Label>
          <Select
            disabled={disabled}
            value={String(params.mask_mode ?? "largest")}
            onValueChange={(v) => set("mask_mode", v)}
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="largest">largest（最大连通区域）</SelectItem>
              <SelectItem value="best">best（最高 IoU 掩码）</SelectItem>
              <SelectItem value="union">union（阈值以上合并）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">置信度阈值</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={0.5}
            value={Number(params.confidence_threshold ?? 0.5)}
            onChange={(v) => set("confidence_threshold", v)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">用 Mask 最小外接矩形收紧框</Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.tighten_boxes ?? true)}
            onCheckedChange={(checked) => set("tighten_boxes", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            上游无框时自动使用点位（points）作为分割提示
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.use_points ?? true)}
            onCheckedChange={(checked) => set("use_points", checked)}
          />
        </div>
      </div>
    )
  }

  if (model === "sam3") {
    const promptMode = String(params.prompt_mode ?? "box")
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="grid min-w-0 gap-1.5 sm:col-span-2">
          <Label className="text-xs">提示模式 (prompt_mode · 支持 PCS 概念分割)</Label>
          <Select
            disabled={disabled}
            value={promptMode}
            onValueChange={(v) => set("prompt_mode", v)}
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="box">box（基于上游候选框精修像素 Mask）</SelectItem>
              <SelectItem value="text">text（PCS 文本概念分割，无需上游框！）</SelectItem>
              <SelectItem value="exemplar">exemplar（视觉范例框→全图同类实例）</SelectItem>
              <SelectItem value="point">point（基于上游点位/框中心分割）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        {promptMode === "text" && (
          <div className="grid min-w-0 gap-1.5 sm:col-span-2">
            <Label className="text-xs">PCS 文本概念提示词（英文词组，逗号分隔）</Label>
            <Input
              disabled={disabled}
              className="h-8 text-xs"
              value={String(params.text_prompt ?? "defect, scratch")}
              onChange={(e) => set("text_prompt", e.target.value)}
              placeholder="scratch, dent, crack, stain"
            />
          </div>
        )}
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">Mask 选取模式</Label>
          <Select
            disabled={disabled}
            value={String(params.mask_mode ?? "largest")}
            onValueChange={(v) => set("mask_mode", v)}
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="largest">largest（最大连通区域）</SelectItem>
              <SelectItem value="best">best（最高分掩码）</SelectItem>
              <SelectItem value="union">union（阈值以上合并）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">置信度阈值</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={0.5}
            value={Number(params.confidence_threshold ?? 0.5)}
            onChange={(v) => set("confidence_threshold", v)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">用 Mask 最小外接矩形收紧框</Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.tighten_boxes ?? true)}
            onCheckedChange={(checked) => set("tighten_boxes", checked)}
          />
        </div>
      </div>
    )
  }

  // VLM 审核 / 直接定位
  const vlmMode = String(params.mode ?? "review")
  const isDirectMode =
    vlmMode === "detect" || vlmMode === "ground" || vlmMode === "point"
  const presetIdNum =
    typeof params.preset_id === "number" && params.preset_id > 0
      ? params.preset_id
      : null
  const selectedPreset = presetIdNum ? String(presetIdNum) : "default"
  const presetMissing =
    presetIdNum !== null && !vlmPresets.some((p) => p.id === presetIdNum)

  return (
    <div className="grid gap-3">
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="grid min-w-0 gap-1.5 sm:col-span-2">
          <Label className="text-xs">VLM 执行模式</Label>
          <Select disabled={disabled} value={vlmMode} onValueChange={(v) => set("mode", v)}>
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="review">review（复核上游候选框 + 投票去误报 + 归类）</SelectItem>
              <SelectItem value="detect">detect（直接定位输出检测框 · Qwen3.5 / Gemma 4）</SelectItem>
              <SelectItem value="ground">ground（按自然语言描述精准指代定位）</SelectItem>
              <SelectItem value="point">point（直接定位目标 2D 点位，可接 SAM 2.1/3）</SelectItem>
              <SelectItem value="whole_image">whole_image（整图 OK/NG 缺陷分类判定）</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="grid min-w-0 gap-1.5 sm:col-span-2">
          <Label className="text-xs">VLM 端点预设</Label>
          <Select
            disabled={disabled}
            value={selectedPreset}
            onValueChange={(v) =>
              set("preset_id", v === "default" ? undefined : Number(v))
            }
          >
            <SelectTrigger className="h-8 w-full min-w-0 text-xs">
              <SelectValue placeholder="使用默认预设" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="default">使用平台默认 VLM 预设</SelectItem>
              {presetMissing && (
                <SelectItem value={selectedPreset}>
                  VLM 预设 #{presetIdNum}（已不存在）
                </SelectItem>
              )}
              {vlmPresets.map((p) => (
                <SelectItem key={p.id} value={String(p.id)}>
                  {p.name} ({p.model})
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {isDirectMode ? (
          <>
            <div className="grid min-w-0 gap-1.5 sm:col-span-2">
              <Label className="text-xs">
                {vlmMode === "ground"
                  ? "自然语言指代描述 (detect_prompt)"
                  : vlmMode === "point"
                    ? "需定位点位的目标描述 (detect_prompt)"
                    : "待定位缺陷/目标描述 (detect_prompt)"}
              </Label>
              <Input
                disabled={disabled}
                className="h-8 text-xs"
                value={String(params.detect_prompt ?? "")}
                onChange={(e) => set("detect_prompt", e.target.value)}
                placeholder="例如：找出图中所有表面划痕、凹坑、脏污和边缘缺损"
              />
            </div>
            <div className="grid min-w-0 gap-1.5">
              <Label className="text-xs">坐标系格式 (coord_format)</Label>
              <Select
                disabled={disabled}
                value={String(params.coord_format ?? "auto")}
                onValueChange={(v) => set("coord_format", v)}
              >
                <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">auto（自动识别 0–1000 / 0–1 / Gemma）</SelectItem>
                  <SelectItem value="xyxy_1000">xyxy_1000（Qwen3.5 / Qwen3-VL / GLM）</SelectItem>
                  <SelectItem value="yxyx_1000">yxyx_1000（Gemma 4 / Gemini）</SelectItem>
                  <SelectItem value="pixel">pixel（原图像素坐标）</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="grid min-w-0 gap-1.5">
              <Label className="text-xs">最大输出目标数</Label>
              <NumericParamInput
                disabled={disabled}
                integer
                min={1}
                max={50}
                fallback={20}
                value={Number(params.max_boxes ?? 20)}
                onChange={(v) => set("max_boxes", v)}
              />
            </div>
          </>
        ) : (
          <div className="grid min-w-0 gap-1.5">
            <Label className="text-xs">投票次数（推荐 2 次防误报）</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={5}
              fallback={2}
              value={Number(params.votes ?? 2)}
              onChange={(v) => set("votes", v)}
            />
          </div>
        )}
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">后端并发数 (workers)</Label>
          <NumericParamInput
            disabled={disabled}
            integer
            min={1}
            max={16}
            fallback={4}
            value={Number(params.workers ?? 4)}
            onChange={(v) => set("workers", v)}
          />
        </div>
      </div>
      <div className="grid gap-1.5">
        <Label className="text-xs">缺陷定义与业务判定说明 (hint)</Label>
        <Textarea
          disabled={disabled}
          rows={2}
          className="text-xs"
          value={String(params.hint ?? "")}
          onChange={(e) => set("hint", e.target.value)}
          placeholder="说明正常品长什么样，哪些算真实缺陷，哪些反光/纹理不算缺陷…"
        />
        {projectClasses.length > 0 && (
          <p className="text-[11px] text-muted-foreground">
            已自动带入项目类别用于归类约束：{projectClasses.join("、")}
          </p>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-4">
        {!isDirectMode && (
          <>
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              <Switch
                size="sm"
                disabled={disabled}
                checked={Boolean(params.multi_image ?? false)}
                onCheckedChange={(checked) => set("multi_image", checked)}
              />
              原生多图发送（保持原始长宽比，避免拼图畸变）
            </label>
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              <Switch
                size="sm"
                disabled={disabled}
                checked={Boolean(params.whole_image_mode ?? false)}
                onCheckedChange={(checked) => set("whole_image_mode", checked)}
              />
              无框图片启用整图 OK/NG 判定
            </label>
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              <Switch
                size="sm"
                disabled={disabled}
                checked={Boolean(params.drop_rejected ?? true)}
                onCheckedChange={(checked) => set("drop_rejected", checked)}
              />
              生成审图任务时自动过滤 VLM 拒绝的误报框
            </label>
          </>
        )}
      </div>
    </div>
  )
}
