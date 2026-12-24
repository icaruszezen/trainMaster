import { useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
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
import type { Model as WarehouseModel } from "@/features/models/api"
import {
  DEFAULT_INDUSTRIAL_DEFECT_TYPES,
  type PrelabelStepModelKey,
  type VLMPreset,
} from "@/features/prelabel/api"
import { OpenCVParamsEditor } from "@/features/prelabel/components/opencv-params-editor"
import { cn } from "@/lib/utils"

type Props = {
  model: PrelabelStepModelKey
  params: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
  vlmPresets?: VLMPreset[]
  warehouseModels?: WarehouseModel[]
  projectClasses?: string[]
  mergeSourceLabels?: string[]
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
  warehouseModels,
  projectClasses = [],
  mergeSourceLabels = [],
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

  if (model === "dinov2" || model === "dinov3" || model === "anomalib") {
    const isDino = model === "dinov2" || model === "dinov3"
    const isDinoV3 = model === "dinov3"
    const method = String(
      params.method ?? (isDinoV3 ? "memory_bank" : "subspacead")
    )
    const backbone = String(
      params.backbone ?? (isDinoV3 ? "dinov3_vits16" : "dinov2_vits14")
    )
    const isPatch16 = isDino && backbone.startsWith("dinov3")
    const defaultImgSize = isPatch16 ? 512 : 518
    const resizeMode = String(
      params.resize_mode ?? (isDinoV3 ? "letterbox" : "stretch")
    )
    const batchZeroShot = Boolean(params.batch_zero_shot ?? false)
    const calMode = String(params.calibration_mode ?? "p99")
    const boxSource = String(params.box_source ?? (isDino ? "heat" : "mask"))
    const augFilter = String(params.aug_filter ?? "none")
    const alignImpl = String(params.align_impl ?? "none")
    const imgSizeOptions = isPatch16
      ? [
          { value: "448", label: "448（高速）" },
          { value: "512", label: "512（推荐默认）" },
          { value: "576", label: "576（中小缺陷增强）" },
          { value: "640", label: "640（细小缺陷高精度）" },
          { value: "704", label: "704（极细缺陷 · 高显存）" },
        ]
      : [
          { value: "448", label: "448（高速）" },
          { value: "518", label: "518（推荐默认）" },
          { value: "560", label: "560（中小缺陷增强）" },
          { value: "616", label: "616（细小缺陷高精度）" },
          { value: "686", label: "686（极细缺陷 · 高显存）" },
        ]
    const curImgSize = String(params.image_size ?? defaultImgSize)
    const hasCurImgSize = imgSizeOptions.some((o) => o.value === curImgSize)
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          {isDino ? (
            <>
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
                    <SelectItem value="memory_bank">Memory Bank（kNN 最近邻余弦距离）</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className={cn("grid gap-1.5", compact && "col-span-2")}>
                <Label className="text-xs">视觉骨干网络</Label>
                <Select
                  disabled={disabled}
                  value={backbone}
                  onValueChange={(v) => {
                    if (disabled) return
                    const nextPatch16 = v.startsWith("dinov3")
                    const curSizeNum = Number(params.image_size ?? defaultImgSize)
                    const nextSize = nextPatch16
                      ? curSizeNum % 16 === 0
                        ? curSizeNum
                        : 512
                      : curSizeNum % 14 === 0
                        ? curSizeNum
                        : 518
                    onChange({ ...params, backbone: v, image_size: nextSize })
                  }}
                >
                  <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="dinov2_vits14">DINOv2 ViT-S/14（默认内置）</SelectItem>
                    <SelectItem value="dinov2_vitb14">DINOv2 ViT-B/14（高精度）</SelectItem>
                    <SelectItem value="dinov3_vits16">DINOv3 ViT-S/16（lvd1689m）</SelectItem>
                    <SelectItem value="dinov3_vitb16">DINOv3 ViT-B/16（需可选权重）</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">缩放方式 (resize_mode)</Label>
                <Select
                  disabled={disabled}
                  value={resizeMode}
                  onValueChange={(v) => set("resize_mode", v)}
                >
                  <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="letterbox">Letterbox（保纵横比 · 推荐）</SelectItem>
                    <SelectItem value="stretch">直接拉伸（Stretch）</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </>
          ) : (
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
          )}

          <div className="grid gap-1.5">
            <Label className="text-xs">输入尺寸 (image_size)</Label>
            <Select
              disabled={disabled}
              value={curImgSize}
              onValueChange={(v) => set("image_size", Number(v))}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {!hasCurImgSize && (
                  <SelectItem value={curImgSize}>{curImgSize}（自定义）</SelectItem>
                )}
                {imgSizeOptions.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="grid gap-1.5">
            <Label className="text-xs">OK 阈值校准方式</Label>
            <Select
              disabled={disabled}
              value={calMode}
              onValueChange={(v) => {
                if (disabled) return
                onChange({
                  ...params,
                  calibration_mode: v,
                  auto_calibrate: v !== "manual",
                })
              }}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="p99">OK P99 分位自校准（推荐）</SelectItem>
                <SelectItem value="p95">OK P95 分位自校准（抗伪 OK 污染 · 纯 NG 推荐）</SelectItem>
                <SelectItem value="mean_sigma">OK 均值 + 3σ 自校准</SelectItem>
                <SelectItem value="manual">手动指定固定阈值</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {calMode === "manual" ? (
            <div className="grid gap-1.5">
              <Label className="text-xs">手动异常阈值</Label>
              <NumericParamInput
                disabled={disabled}
                step="0.05"
                min={0.01}
                max={100}
                fallback={isDino ? 0.45 : 0.5}
                value={Number(params.score_threshold ?? (isDino ? 0.45 : 0.5))}
                onChange={(v) => set("score_threshold", v)}
              />
            </div>
          ) : (
            <div className="grid gap-1.5">
              <Label className="text-xs">校准阈值倍率 (0.1–3.0×)</Label>
              <NumericParamInput
                disabled={disabled}
                step="0.1"
                min={0.1}
                max={3.0}
                fallback={1.0}
                value={Number(params.threshold_multiplier ?? 1.0)}
                onChange={(v) => set("threshold_multiplier", v)}
              />
            </div>
          )}

          <div className="grid gap-1.5">
            <Label className="text-xs">候选框来源 (box_source)</Label>
            <Select
              disabled={disabled}
              value={boxSource}
              onValueChange={(v) => set("box_source", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="mask">mask（连通域输出 → 交下游 SAM 精修）</SelectItem>
                <SelectItem value="heat">heat（热核收缩直接出框与 Mask · 免 SAM）</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {boxSource === "heat" && (
            <>
              <div className="grid gap-1.5">
                <Label className="text-xs">热核保留比例 (heat_ratio)</Label>
                <NumericParamInput
                  disabled={disabled}
                  step="0.05"
                  min={0.05}
                  max={0.95}
                  fallback={0.8}
                  value={Number(params.heat_ratio ?? 0.8)}
                  onChange={(v) => set("heat_ratio", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">最小热核占比 (min_core_ratio)</Label>
                <NumericParamInput
                  disabled={disabled}
                  step="0.05"
                  min={0}
                  max={1.0}
                  fallback={0.2}
                  value={Number(params.min_core_ratio ?? 0.2)}
                  onChange={(v) => set("min_core_ratio", v)}
                />
              </div>
            </>
          )}

          <div className="grid gap-1.5">
            <Label className="text-xs">局部峰值窗口 (peak_window)</Label>
            <Select
              disabled={disabled}
              value={String(params.peak_window ?? 3)}
              onValueChange={(v) => set("peak_window", Number(v))}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="3">3×3 局部峰值（灵敏）</SelectItem>
                <SelectItem value="5">5×5 局部峰值（抗噪）</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="grid gap-1.5">
            <Label className="text-xs">预处理去噪滤波 (aug_filter)</Label>
            <Select
              disabled={disabled}
              value={augFilter}
              onValueChange={(v) => set("aug_filter", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">关闭（原图推理）</SelectItem>
                <SelectItem value="mean">均值滤波（mean）</SelectItem>
                <SelectItem value="gaussian">高斯滤波（gaussian）</SelectItem>
                <SelectItem value="bilateral">双边保边滤波（bilateral）</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {augFilter !== "none" && (
            <div className="grid gap-1.5">
              <Label className="text-xs">滤波核尺寸（奇数）</Label>
              <NumericParamInput
                disabled={disabled}
                integer
                min={3}
                max={15}
                step={2}
                fallback={3}
                value={Number(params.aug_filter_kernel ?? 3)}
                onChange={(v) => {
                  const clamped = Math.max(3, Math.min(15, Math.round(v)))
                  const odd = clamped % 2 === 0 ? (clamped >= 15 ? 15 : clamped + 1) : clamped
                  set("aug_filter_kernel", odd)
                }}
              />
            </div>
          )}

          <div className="grid gap-1.5">
            <Label className="text-xs">位置自动对齐 (align_impl)</Label>
            <Select
              disabled={disabled}
              value={alignImpl}
              onValueChange={(v) => set("align_impl", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">关闭（固定工位推荐）</SelectItem>
                <SelectItem value="contour">轮廓外接矩形对齐（失败自动回退）</SelectItem>
                <SelectItem value="sift">SIFT 特征点仿射对齐（失败自动回退）</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {isDino && method === "subspacead" && (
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
            <Label className="text-xs">每图最大候选框数</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={50}
              fallback={10}
              value={Number(params.max_boxes ?? 10)}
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
        {isDino && method === "subspacead" && (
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
        <div className="grid gap-2.5 rounded-md border border-cyan-500/25 bg-cyan-500/5 p-3">
          <div className="flex items-center justify-between gap-2">
            <Label className="text-xs font-medium">
              稀缺 OK 自举 & 混杂工况分域建模
            </Label>
            <Switch
              size="sm"
              disabled={disabled}
              checked={Boolean(params.auto_bootstrap_ok ?? false)}
              onCheckedChange={(checked) => set("auto_bootstrap_ok", checked)}
            />
          </div>
          <p className="text-[11px] leading-relaxed text-muted-foreground">
            开启后自动从当前输入批次（如 YOLO 0-box 池）按子域提纯最低异常分 Bottom-K% 作为伪 OK 拟合，极少样本子域自动降级零 OK MuSc 互评。
          </p>
          <div className={gridClass}>
            <div className="grid gap-1.5">
              <Label className="text-xs">按子域分组拟合 (group_by)</Label>
              <Select
                disabled={disabled}
                value={String(params.group_by ?? "none") || "none"}
                onValueChange={(v) => set("group_by", v)}
              >
                <SelectTrigger className="h-8 bg-background text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">不分组（全批次统一拟合）</SelectItem>
                  <SelectItem value="domain_group">
                    domain_group（按上游工况分组独立建模）
                  </SelectItem>
                  <SelectItem value="folder">
                    folder（按相对路径目录独立建模）
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center justify-between gap-2 rounded-md border bg-background px-2.5 py-1.5">
              <Label className="text-xs font-normal">
                去反光掩码 (de_reflection)
              </Label>
              <Switch
                size="sm"
                disabled={disabled}
                checked={Boolean(params.de_reflection ?? false)}
                onCheckedChange={(checked) => set("de_reflection", checked)}
              />
            </div>
            {Boolean(params.auto_bootstrap_ok) && (
              <>
                <div className="grid gap-1.5">
                  <Label className="text-xs">伪 OK 提纯比例 (keep_ratio)</Label>
                  <NumericParamInput
                    disabled={disabled}
                    className="bg-background"
                    step="0.05"
                    min={0.1}
                    max={0.95}
                    fallback={0.7}
                    value={Number(params.bootstrap_keep_ratio ?? 0.7)}
                    onChange={(v) => set("bootstrap_keep_ratio", v)}
                  />
                </div>
                <div className="grid gap-1.5">
                  <Label className="text-xs">子域最少伪 OK 数 (min_ok)</Label>
                  <NumericParamInput
                    disabled={disabled}
                    className="bg-background"
                    integer
                    min={2}
                    max={200}
                    fallback={20}
                    value={Number(params.bootstrap_min_ok ?? 20)}
                    onChange={(v) => set("bootstrap_min_ok", v)}
                  />
                </div>
                <div className="grid gap-1.5">
                  <Label className="text-xs">子域上限伪 OK 数 (max_ok)</Label>
                  <NumericParamInput
                    disabled={disabled}
                    className="bg-background"
                    integer
                    min={5}
                    max={1000}
                    fallback={60}
                    value={Number(params.bootstrap_max_ok ?? 60)}
                    onChange={(v) => set("bootstrap_max_ok", v)}
                  />
                </div>
                <div className="grid gap-1.5">
                  <Label className="text-xs">样本不足兜底 (fallback)</Label>
                  <Select
                    disabled={disabled}
                    value={String(params.bootstrap_fallback ?? "musc")}
                    onValueChange={(v) => set("bootstrap_fallback", v)}
                  >
                    <SelectTrigger className="h-8 bg-background text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="musc">musc（自动降级零 OK MuSc 互评）</SelectItem>
                      <SelectItem value="external_ok">external_ok（回退外部 OK 池）</SelectItem>
                      <SelectItem value="skip">skip（跳过该子域）</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </>
            )}
          </div>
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
            Mask 无效或为空时直接丢弃候选框（drop_invalid_mask，推荐开启防误报）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.drop_invalid_mask ?? true)}
            onCheckedChange={(checked) => set("drop_invalid_mask", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            将非连通 Mask 区域拆分为独立缺陷框（split_components）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.split_components ?? false)}
            onCheckedChange={(checked) => set("split_components", checked)}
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
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            分割失败或低置信时回退上游热核掩码兜底（fallback_to_input_mask）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.fallback_to_input_mask ?? false)}
            onCheckedChange={(checked) => set("fallback_to_input_mask", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            合并所有框掩码取像素并集后按连通域统一出框（union_masks）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.union_masks ?? false)}
            onCheckedChange={(checked) => set("union_masks", checked)}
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
          <Label className="text-xs">置信度阈值 (sam_conf)</Label>
          <NumericParamInput
            disabled={disabled}
            step="0.05"
            min={0.05}
            max={0.99}
            fallback={0.2}
            value={Number(params.confidence_threshold ?? params.sam_conf ?? 0.5)}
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
            Mask 无效或为空时直接丢弃候选框（drop_invalid_mask，推荐开启防误报）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.drop_invalid_mask ?? true)}
            onCheckedChange={(checked) => set("drop_invalid_mask", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            将非连通 Mask 区域拆分为独立缺陷框（split_components）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.split_components ?? false)}
            onCheckedChange={(checked) => set("split_components", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            分割失败或低置信时回退上游热核掩码兜底（fallback_to_input_mask）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.fallback_to_input_mask ?? false)}
            onCheckedChange={(checked) => set("fallback_to_input_mask", checked)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">
            合并所有框掩码取像素并集后按连通域统一出框（union_masks）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.union_masks ?? false)}
            onCheckedChange={(checked) => set("union_masks", checked)}
          />
        </div>
      </div>
    )
  }

  if (model === "opencv") {
    return (
      <OpenCVParamsEditor
        params={params}
        onChange={onChange}
        compact={compact}
        disabled={disabled}
      />
    )
  }

  if (model === "domain_group") {
    const rawMode = String(params.mode ?? "folder_and_visual").trim().toLowerCase()
    const mode =
      rawMode === "hybrid"
        ? "folder_and_visual"
        : rawMode === "visual_kmeans"
          ? "auto_visual"
          : rawMode === "folder" || rawMode === "auto_visual" || rawMode === "folder_and_visual"
            ? rawMode
            : "folder_and_visual"
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className="grid gap-1.5 sm:col-span-2">
            <Label className="text-xs">工况分组策略 (mode)</Label>
            <Select
              disabled={disabled}
              value={mode}
              onValueChange={(v) => set("mode", v)}
            >
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="folder_and_visual">
                  folder_and_visual（先按目录初分，再按 DINOv2 特征与尺寸细分 · 推荐）
                </SelectItem>
                <SelectItem value="folder">
                  folder（仅按相对路径子目录划分）
                </SelectItem>
                <SelectItem value="auto_visual">
                  auto_visual（全批次纯 DINOv2 视觉特征 + 尺寸 K-Means 聚类）
                </SelectItem>
              </SelectContent>
            </Select>
          </div>
          {mode !== "auto_visual" && (
            <div className="grid gap-1.5 sm:col-span-2">
              <Label className="text-xs">目录键提取方式 (folder_key_mode)</Label>
              <Select
                disabled={disabled}
                value={
                  String(params.folder_key_mode ?? "full").trim().toLowerCase() === "leaf"
                    ? "leaf"
                    : "full"
                }
                onValueChange={(v) => set("folder_key_mode", v)}
              >
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="full">
                    full（保留完整父目录路径 · 默认）
                  </SelectItem>
                  <SelectItem value="leaf">
                    leaf（仅取末级目录名，跨日期/时段合并同一相机）
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
          )}
          {mode !== "folder" && (
            <>
              {mode === "folder_and_visual" && (
                <div className="grid gap-1.5">
                  <Label className="text-xs">单目录子簇上限 (clusters_per_folder)</Label>
                  <NumericParamInput
                    disabled={disabled}
                    integer
                    min={1}
                    max={64}
                    fallback={3}
                    value={Number(params.clusters_per_folder ?? 3)}
                    onChange={(v) => set("clusters_per_folder", v)}
                  />
                </div>
              )}
              <div className="grid gap-1.5">
                <Label className="text-xs">全局最大子域数 (max_clusters)</Label>
                <NumericParamInput
                  disabled={disabled}
                  integer
                  min={1}
                  max={256}
                  fallback={24}
                  value={Number(params.max_clusters ?? 24)}
                  onChange={(v) => set("max_clusters", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">最小子域样本数 (min_cluster_size)</Label>
                <NumericParamInput
                  disabled={disabled}
                  integer
                  min={2}
                  max={500}
                  fallback={12}
                  value={Number(params.min_cluster_size ?? 12)}
                  onChange={(v) => set("min_cluster_size", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">图像尺寸权重 (size_weight)</Label>
                <NumericParamInput
                  disabled={disabled}
                  step="0.05"
                  min={0}
                  max={2}
                  fallback={0.35}
                  value={Number(params.size_weight ?? 0.35)}
                  onChange={(v) => set("size_weight", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">特征输入尺寸 (image_size)</Label>
                <NumericParamInput
                  disabled={disabled}
                  integer
                  min={112}
                  max={518}
                  fallback={224}
                  value={Number(params.image_size ?? 224)}
                  onChange={(v) => set("image_size", v)}
                />
              </div>
            </>
          )}
        </div>
      </div>
    )
  }

  if (model === "yolo") {
    const selectedModelId = Number(params.model_id ?? 0)
    const hasPicker = warehouseModels !== undefined
    const matchedModel =
      hasPicker && selectedModelId > 0
        ? warehouseModels.find((m) => m.id === selectedModelId) ?? null
        : null
    const modelMissing = hasPicker && selectedModelId > 0 && !matchedModel
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className={cn("grid gap-1.5", hasPicker && "sm:col-span-2")}>
            <Label className="text-xs">
              {hasPicker ? "模型仓库 YOLO 权重（必选）" : "仓库模型 ID (model_id)"}
            </Label>
            {hasPicker ? (
              <>
                <Select
                  disabled={disabled}
                  value={selectedModelId > 0 ? String(selectedModelId) : "none"}
                  onValueChange={(v) =>
                    set("model_id", v === "none" ? undefined : Number(v))
                  }
                >
                  <SelectTrigger className="h-8 text-xs">
                    <SelectValue placeholder="请选择模型仓库中的 YOLO 模型" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="none">请选择模型仓库 YOLO 模型…</SelectItem>
                    {modelMissing && (
                      <SelectItem value={String(selectedModelId)}>
                        模型 #{selectedModelId}（已删除或不可用）
                      </SelectItem>
                    )}
                    {warehouseModels.map((m) => (
                      <SelectItem
                        key={m.id}
                        value={String(m.id)}
                        disabled={Boolean(m.file_missing)}
                      >
                        #{m.id} · {m.project.name} v{m.version} · {m.yolo_version}（
                        {m.task || "detect"}
                        {m.file_missing ? " · 权重文件缺失" : ""}）
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {warehouseModels.length === 0 && (
                  <p className="text-[11px] text-amber-700 dark:text-amber-300">
                    当前模型仓库暂无可用 YOLO 模型，请先前往「模型仓库」上传或训练模型。
                  </p>
                )}
                {matchedModel && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
                    <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
                      {matchedModel.task || "detect"}
                    </Badge>
                    <span>{matchedModel.file_name}</span>
                    {matchedModel.file_missing && (
                      <Badge
                        variant="outline"
                        className="h-4 border-destructive/50 px-1.5 text-[10px] text-destructive"
                      >
                        权重文件缺失
                      </Badge>
                    )}
                    {matchedModel.info?.class_names?.length > 0 && (
                      <span className="truncate">
                        · {matchedModel.info.class_names.length} 类（
                        {matchedModel.info.class_names.slice(0, 6).join(", ")}
                        {matchedModel.info.class_names.length > 6 ? "…" : ""}）
                      </span>
                    )}
                  </div>
                )}
              </>
            ) : (
              <NumericParamInput
                disabled={disabled}
                integer
                min={1}
                max={9999999}
                fallback={0}
                value={selectedModelId}
                onChange={(v) => set("model_id", v > 0 ? v : undefined)}
              />
            )}
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">置信度阈值 (conf)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.01"
              min={0.005}
              max={0.99}
              fallback={0.25}
              value={Number(params.conf ?? 0.25)}
              onChange={(v) => set("conf", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">NMS IoU (iou)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0.1}
              max={0.95}
              fallback={0.45}
              value={Number(params.iou ?? 0.45)}
              onChange={(v) => set("iou", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">推理尺寸 (imgsz)</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={160}
              max={2048}
              fallback={640}
              value={Number(params.imgsz ?? 640)}
              onChange={(v) => set("imgsz", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">单图最大框数 (max_det)</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={1000}
              fallback={100}
              value={Number(params.max_det ?? 100)}
              onChange={(v) => set("max_det", v)}
            />
          </div>
        </div>
      </div>
    )
  }

  if (model === "if_else") {
    return (
      <p className="text-xs text-muted-foreground">
        条件分支规则在可视化流水线编排器的节点检查器中配置（按上游数值或框数自动分流）。
      </p>
    )
  }

  if (model === "result_merge") {
    const strategy = String(params.strategy ?? "mask_union")
    const isMaskMerge = strategy === "mask_union" || strategy === "mask_intersection"
    const enabledMap =
      params.enabled_inputs && typeof params.enabled_inputs === "object"
        ? (params.enabled_inputs as Record<string, unknown>)
        : {}
    const labelsMap =
      params.branch_labels && typeof params.branch_labels === "object"
        ? (params.branch_labels as Record<string, unknown>)
        : {}
    const branchCount = Math.max(
      mergeSourceLabels.length,
      Object.keys(enabledMap).filter((k) => k.startsWith("boxes_")).length,
      Object.keys(labelsMap).filter((k) => k.startsWith("boxes_")).length
    )
    const branchSlots = Array.from({ length: branchCount }, (_, i) => {
      const key = `boxes_${i + 1}`
      const label =
        String(labelsMap[key] ?? "").trim() ||
        mergeSourceLabels[i] ||
        `输入分支 ${i + 1}`
      const active = enabledMap[key] !== false
      return { key, label, active }
    })
    const activeCount = branchSlots.filter((b) => b.active).length

    return (
      <div className="grid gap-3">
        {branchSlots.length > 0 && (
          <div className="grid gap-2 rounded-lg border border-sky-500/25 bg-sky-500/5 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Label className="text-xs font-medium">
                并行输出支路开关（停用支路将自动跳过其独占上游步骤）
              </Label>
              <Badge variant="secondary" className="text-[10px] tabular-nums">
                已启用 {activeCount} / {branchSlots.length} 路
              </Badge>
            </div>
            <div className="grid gap-2 sm:grid-cols-3">
              {branchSlots.map((slot) => (
                <div
                  key={slot.key}
                  className={cn(
                    "flex items-center justify-between gap-2 rounded-md border bg-background px-2.5 py-2 transition",
                    !slot.active && "border-dashed opacity-65"
                  )}
                >
                  <div className="min-w-0">
                    <div className="truncate text-xs font-medium">{slot.label}</div>
                    <div className="text-[10px] text-muted-foreground">
                      {slot.active ? "参与像素/框汇总" : "已停用 · 自动跳过"}
                    </div>
                  </div>
                  <Switch
                    size="sm"
                    disabled={disabled || (slot.active && activeCount <= 1)}
                    checked={slot.active}
                    onCheckedChange={(checked) => {
                      if (!checked && activeCount <= 1) return
                      const nextEnabled: Record<string, boolean> = {}
                      for (const b of branchSlots) {
                        nextEnabled[b.key] = b.key === slot.key ? checked : b.active
                      }
                      set("enabled_inputs", nextEnabled)
                    }}
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        <div className={gridClass}>
          <div className={cn("grid gap-1.5", compact ? "col-span-2" : "sm:col-span-2")}>
            <Label className="text-xs">多路汇总策略 (strategy)</Label>
            <Select
              disabled={disabled}
              value={strategy}
              onValueChange={(v) => set("strategy", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="mask_union">
                  mask_union（像素掩码并集 → 连通域出框 · 推荐）
                </SelectItem>
                <SelectItem value="mask_intersection">
                  mask_intersection（像素掩码交集 → 连通域出框 · 严过滤）
                </SelectItem>
                <SelectItem value="nms">nms（框级 NMS 去重）</SelectItem>
                <SelectItem value="wbf">wbf（框级加权框融合）</SelectItem>
                <SelectItem value="prefer_consensus">
                  prefer_consensus（优先保留多支路共识框，补足单路高分框）
                </SelectItem>
                <SelectItem value="triage_merge">
                  triage_merge（漏检分级汇总 · 互斥分支透传并保留 VLM 冲突状态）
                </SelectItem>
                <SelectItem value="concat">concat（直接拼接保留全部框）</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {isMaskMerge ? (
            <>
              <div className="grid gap-1.5">
                <Label className="text-xs">连通域最小面积 (px²)</Label>
                <NumericParamInput
                  disabled={disabled}
                  integer
                  min={0}
                  max={100000}
                  fallback={40}
                  value={Number(params.min_area ?? 40)}
                  onChange={(v) => set("min_area", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">默认融合标签名</Label>
                <Input
                  disabled={disabled}
                  className="h-8 text-xs"
                  value={String(params.default_label ?? "defect")}
                  onChange={(e) => set("default_label", e.target.value)}
                  placeholder="defect"
                />
              </div>
            </>
          ) : strategy !== "concat" && strategy !== "triage_merge" ? (
            <>
              <div className="grid gap-1.5">
                <Label className="text-xs">合并 IoU 阈值</Label>
                <NumericParamInput
                  disabled={disabled}
                  step="0.05"
                  min={0.1}
                  max={0.95}
                  fallback={0.5}
                  value={Number(params.iou_threshold ?? 0.5)}
                  onChange={(v) => set("iou_threshold", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">类别冲突处理</Label>
                <Select
                  disabled={disabled}
                  value={String(params.label_conflict ?? "highest_score")}
                  onValueChange={(v) => set("label_conflict", v)}
                >
                  <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="highest_score">取高置信度类别</SelectItem>
                    <SelectItem value="keep_all">按类分别 NMS</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </>
          ) : null}
        </div>
      </div>
    )
  }

  if (model === "box_filter") {
    return (
      <div className="grid gap-3">
        <div className={gridClass}>
          <div className="grid gap-1.5">
            <Label className="text-xs">NMS IoU 阈值 (nms_iou · 0 关闭)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0}
              max={1.0}
              fallback={0}
              value={Number(params.nms_iou ?? 0)}
              onChange={(v) => set("nms_iou", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">嵌套包含去重 (contain_thr · 0 关闭)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0}
              max={1.0}
              fallback={0.75}
              value={Number(params.contain_thr ?? 0.75)}
              onChange={(v) => set("contain_thr", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最小面积占比 (min_box_frac)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.0001"
              min={0}
              max={0.5}
              fallback={0.0002}
              value={Number(params.min_box_frac ?? 0.0002)}
              onChange={(v) => set("min_box_frac", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最大面积占比 (max_box_frac)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0.05}
              max={1.0}
              fallback={0.7}
              value={Number(params.max_box_frac ?? 0.7)}
              onChange={(v) => set("max_box_frac", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最小像素面积 (min_area)</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={0}
              max={100000}
              fallback={0}
              value={Number(params.min_area ?? 0)}
              onChange={(v) => set("min_area", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">单图最大框数 (max_boxes)</Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={100}
              fallback={8}
              value={Number(params.max_boxes ?? 8)}
              onChange={(v) => set("max_boxes", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最低置信度 (min_score)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0}
              max={1.0}
              fallback={0}
              value={Number(params.min_score ?? 0)}
              onChange={(v) => set("min_score", v)}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">最高置信度 (max_score)</Label>
            <NumericParamInput
              disabled={disabled}
              step="0.05"
              min={0}
              max={1.0}
              fallback={1.0}
              value={Number(params.max_score ?? 1.0)}
              onChange={(v) => set("max_score", v)}
            />
          </div>
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5">
          <Label className="text-xs font-normal">
            过滤已被上游（如 VLM）标记为拒绝的误报框（drop_rejected）
          </Label>
          <Switch
            size="sm"
            disabled={disabled}
            checked={Boolean(params.drop_rejected ?? true)}
            onCheckedChange={(checked) => set("drop_rejected", checked)}
          />
        </div>
      </div>
    )
  }

  // VLM 审核 / 直接定位
  const vlmMode = String(params.mode ?? "review")
  const isDirectMode =
    vlmMode === "detect" || vlmMode === "ground" || vlmMode === "point"
  const reviewProtocol = String(params.review_protocol ?? "strict_3img")
  const isStrict3Img = !isDirectMode && vlmMode !== "whole_image" && reviewProtocol !== "legacy_collage"
  const presetIdNum =
    typeof params.preset_id === "number" && params.preset_id > 0
      ? params.preset_id
      : null
  const selectedPreset = presetIdNum ? String(presetIdNum) : "default"
  const presetMissing =
    presetIdNum !== null && !vlmPresets.some((p) => p.id === presetIdNum)

  const cloudMode = String(params.cloud_mode ?? "off")
  const cloudPresetIdNum =
    typeof params.cloud_preset_id === "number" && params.cloud_preset_id > 0
      ? params.cloud_preset_id
      : null
  const selectedCloudPreset = cloudPresetIdNum ? String(cloudPresetIdNum) : "none"

  const resolvedDefectTypes: string[] = Array.isArray(params.types)
    ? (params.types as unknown[]).map((x) => String(x).trim()).filter(Boolean)
    : Array.isArray(params.defect_types)
      ? (params.defect_types as unknown[]).map((x) => String(x).trim()).filter(Boolean)
      : projectClasses.length > 0
        ? projectClasses
        : [...DEFAULT_INDUSTRIAL_DEFECT_TYPES]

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
              <SelectItem value="review">review（复核上游候选框 + 去误报 + 闭集缺陷分类）</SelectItem>
              <SelectItem value="detect">detect（直接定位输出检测框 · Qwen3.5 / Gemma 4）</SelectItem>
              <SelectItem value="ground">ground（按自然语言描述精准指代定位）</SelectItem>
              <SelectItem value="point">point（直接定位目标 2D 点位，可接 SAM 2.1/3）</SelectItem>
              <SelectItem value="whole_image">whole_image（整图 OK/NG 缺陷分类判定）</SelectItem>
            </SelectContent>
          </Select>
        </div>

        {vlmMode === "review" && (
          <div className="grid min-w-0 gap-1.5 sm:col-span-2">
            <Label className="text-xs">VLM 审核协议 (review_protocol)</Label>
            <Select
              disabled={disabled}
              value={reviewProtocol}
              onValueChange={(v) => set("review_protocol", v)}
            >
              <SelectTrigger className="h-8 w-full min-w-0 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="strict_3img">
                  strict_3img（严格三图独立发送 · 精确原框特写 · 工业质检推荐）
                </SelectItem>
                <SelectItem value="context_3img">
                  context_3img（3×上下文特写三图 · 同域伪 OK 局部对比 · 漏检/复核推荐）
                </SelectItem>
                <SelectItem value="legacy_collage">
                  legacy_collage（经典三栏拼图兼容模式）
                </SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}

        <div className="grid min-w-0 gap-1.5 sm:col-span-2">
          <Label className="text-xs">主 VLM 端点预设</Label>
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
            <Label className="text-xs">
              {isStrict3Img ? "投票次数（严格三图推荐 1 次）" : "投票次数（推荐 2 次防误报）"}
            </Label>
            <NumericParamInput
              disabled={disabled}
              integer
              min={1}
              max={5}
              fallback={isStrict3Img ? 1 : 2}
              value={Number(params.votes ?? (isStrict3Img ? 1 : 2))}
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

      {isStrict3Img ? (
        <div className="grid gap-3 rounded-md border border-violet-500/25 bg-violet-500/5 p-3">
          <div className="text-[11px] leading-relaxed text-violet-800 dark:text-violet-200">
            {reviewProtocol === "context_3img" ? (
              <>
                <strong>3× 上下文特写三图协议（context_3img）已启用：</strong>
                自动为微小缺陷外扩上下文特写（保证最小裁剪边长）、截取同子域伪 OK 相同相对区域对照，并附带绿框全图定位；支持保留 YOLO 原类或统一归为固定标签（如 <code>Other</code>）。
              </>
            ) : (
              <>
                <strong>严格三图工业审核协议已启用：</strong>
                系统提示词固定不可改（内置工业质检规则 + 每张 NG 自动匹配最相似 OK 正常品），3
                张带角标图片独立发送且 <code>IMAGE 3</code> 严格使用原框零外扩特写；倾斜/物品残缺仅作红色图级提醒，绝不污染缺陷类别；VLM
                解析失败自动保留框并标为「待人工复核」。
              </>
            )}
          </div>

          {reviewProtocol === "context_3img" && (
            <div className="grid gap-2.5 rounded-md border bg-background/70 p-2.5 sm:grid-cols-2">
              <div className="grid gap-1.5">
                <Label className="text-xs">上下文外扩倍数 (crop_expand)</Label>
                <NumericParamInput
                  disabled={disabled}
                  step="0.5"
                  min={1}
                  max={6}
                  fallback={3}
                  value={Number(params.crop_expand ?? 3)}
                  onChange={(v) => set("crop_expand", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">最小特写边长 px (min_crop_px)</Label>
                <NumericParamInput
                  disabled={disabled}
                  integer
                  min={64}
                  max={512}
                  fallback={140}
                  value={Number(params.min_crop_px ?? 140)}
                  onChange={(v) => set("min_crop_px", v)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label className="text-xs">
                  漏检固定归类标签 (fixed_label，留空则走闭集分类)
                </Label>
                <Input
                  disabled={disabled || Boolean(params.preserve_labels)}
                  className="h-8 text-xs"
                  value={String(params.fixed_label ?? "")}
                  onChange={(e) => set("fixed_label", e.target.value)}
                  placeholder="例如：Other"
                />
              </div>
              <div className="grid gap-2 self-center pt-1">
                <label className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Switch
                    size="sm"
                    disabled={disabled}
                    checked={Boolean(params.preserve_labels ?? false)}
                    onCheckedChange={(checked) => set("preserve_labels", checked)}
                  />
                  仅判真伪，保留上游 YOLO 原始类别 (preserve_labels)
                </label>
                <label className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Switch
                    size="sm"
                    disabled={disabled}
                    checked={Boolean(params.use_pseudo_ok_ref ?? false)}
                    onCheckedChange={(checked) =>
                      set("use_pseudo_ok_ref", checked)
                    }
                  />
                  自动取同工况子域伪 OK 作为对比参考
                </label>
              </div>
            </div>
          )}

          <div className="grid gap-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Label className="text-xs">闭集缺陷类型表 (types，严格校验，未命中归入「未分类」)</Label>
              <div className="flex items-center gap-1.5">
                {projectClasses.length > 0 && (
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={disabled}
                    onClick={() => set("types", [...projectClasses])}
                  >
                    带入项目类别 ({projectClasses.length})
                  </Button>
                )}
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  disabled={disabled}
                  onClick={() => set("types", [...DEFAULT_INDUSTRIAL_DEFECT_TYPES])}
                >
                  恢复默认 8 类
                </Button>
              </div>
            </div>
            <CommaListInput
              disabled={disabled}
              value={resolvedDefectTypes}
              onChange={(next) => set("types", next)}
              placeholder={DEFAULT_INDUSTRIAL_DEFECT_TYPES.join(", ")}
            />
          </div>

          <div className="grid gap-1.5">
            <Label className="text-xs">
              物体情况补充说明 (object_context · 可选，自动以「物体情况：…」追加到提示词)
            </Label>
            <Textarea
              disabled={disabled}
              rows={2}
              className="bg-background text-xs"
              value={String(params.object_context ?? "")}
              onChange={(e) => set("object_context", e.target.value)}
              placeholder="例如：铝合金压铸外壳，表面有均匀拉丝纹属正常；边缘倒角反光不算缺损，仅黑色油污/深划痕/崩边算真缺陷"
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div className="grid min-w-0 gap-1.5">
              <Label className="text-xs">云端复核兜底 (cloud_mode)</Label>
              <Select
                disabled={disabled}
                value={cloudMode}
                onValueChange={(v) => set("cloud_mode", v)}
              >
                <SelectTrigger className="h-8 w-full min-w-0 bg-background text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="off">off（仅本地 VLM）</SelectItem>
                  <SelectItem value="low">low（低置信度 / 解析失败自动云端复核）</SelectItem>
                  <SelectItem value="all">all（全部候选框交云端复核）</SelectItem>
                </SelectContent>
              </Select>
            </div>
            {cloudMode !== "off" && (
              <div className="grid min-w-0 gap-1.5">
                <Label className="text-xs">云端 VLM 预设 (cloud_preset_id)</Label>
                <Select
                  disabled={disabled}
                  value={selectedCloudPreset}
                  onValueChange={(v) =>
                    set("cloud_preset_id", v === "none" ? undefined : Number(v))
                  }
                >
                  <SelectTrigger className="h-8 w-full min-w-0 bg-background text-xs">
                    <SelectValue placeholder="请选择云端 VLM 预设" />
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
              <div className="grid min-w-0 gap-1.5">
                <Label className="text-xs">触发云端复核置信度阈值</Label>
                <NumericParamInput
                  disabled={disabled}
                  className="bg-background"
                  step="0.05"
                  min={0.1}
                  max={0.99}
                  fallback={0.7}
                  value={Number(params.cloud_conf_threshold ?? 0.7)}
                  onChange={(v) => set("cloud_conf_threshold", v)}
                />
              </div>
            )}
          </div>
        </div>
      ) : (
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
      )}

      <div className="flex flex-wrap items-center gap-4">
        {!isDirectMode && (
          <>
            {isStrict3Img ? (
              <label className="flex items-center gap-2 text-xs text-muted-foreground">
                <Switch
                  size="sm"
                  disabled={disabled}
                  checked={Boolean(params.disable_thinking ?? true)}
                  onCheckedChange={(checked) => set("disable_thinking", checked)}
                />
                关闭思考链（enable_thinking=false，推荐开启提速稳格式）
              </label>
            ) : (
              <label className="flex items-center gap-2 text-xs text-muted-foreground">
                <Switch
                  size="sm"
                  disabled={disabled}
                  checked={Boolean(params.multi_image ?? false)}
                  onCheckedChange={(checked) => set("multi_image", checked)}
                />
                原生多图发送（保持原始长宽比，避免拼图畸变）
              </label>
            )}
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
              过滤 VLM 拒绝的误报框（关闭则保留原框并标为「VLM 存疑」供人工快速复核）
            </label>
          </>
        )}
      </div>
    </div>
  )
}
