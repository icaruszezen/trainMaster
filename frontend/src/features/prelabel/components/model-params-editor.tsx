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

  if (model === "dinov2" || model === "anomalib") {
    const scoreDefault = model === "anomalib" ? 0.5 : 0.45
    return (
      <div className={gridClass}>
        {model === "anomalib" && (
          <div className={cn("grid gap-1.5", compact && "col-span-2")}>
            <Label className="text-xs">异常检测算法</Label>
            <Select
              disabled={disabled}
              value={String(params.algorithm ?? "patchcore")}
              onValueChange={(v) => set("algorithm", v)}
            >
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="patchcore">PatchCore（推荐）</SelectItem>
                <SelectItem value="anomalydino">AnomalyDINO</SelectItem>
                <SelectItem value="cfa">CFA</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        <div className="grid gap-1.5">
          <Label className="text-xs">异常得分阈值 (0–1)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={scoreDefault}
            value={Number(params.score_threshold ?? scoreDefault)}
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

  if (model === "groundingdino") {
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
            fallback={20}
            value={Number(params.max_boxes ?? 20)}
            onChange={(v) => set("max_boxes", v)}
          />
        </div>
      </div>
    )
  }

  if (model === "locateanything") {
    const mode = String(params.mode ?? "detect")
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
            </SelectContent>
          </Select>
        </div>
        {mode === "ground" ? (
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
        ) : (
          <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2")}>
            <Label className="text-xs">目标类别列表（逗号分隔）</Label>
            <CommaListInput
              disabled={disabled}
              value={categories}
              onChange={(next) => set("categories", next)}
              placeholder="defect, scratch, dent"
            />
          </div>
        )}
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

  if (model === "sam3") {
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

  // VLM 审核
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
        <Label className="text-xs">缺陷定义与判定提示词 (hint)</Label>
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
      </div>
    </div>
  )
}
