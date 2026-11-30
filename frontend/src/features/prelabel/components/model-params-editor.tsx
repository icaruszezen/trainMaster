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

type Props = {
  model: PrelabelModelKey
  params: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
  vlmPresets?: VLMPreset[]
  projectClasses?: string[]
}

export function ModelParamsEditor({
  model,
  params,
  onChange,
  vlmPresets = [],
  projectClasses = [],
}: Props) {
  const set = (key: string, value: unknown) => {
    onChange({ ...params, [key]: value })
  }

  if (model === "dinov2" || model === "anomalib") {
    return (
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {model === "anomalib" && (
          <div className="grid gap-1.5">
            <Label className="text-xs">异常检测算法</Label>
            <Select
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
          <Input
            type="number"
            step="0.05"
            min="0.05"
            max="0.99"
            className="h-8 text-xs"
            value={Number(params.score_threshold ?? (model === "anomalib" ? 0.5 : 0.45))}
            onChange={(e) => set("score_threshold", parseFloat(e.target.value) || 0.45)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">每图最大候选框数</Label>
          <Input
            type="number"
            min="1"
            max="50"
            className="h-8 text-xs"
            value={Number(params.max_boxes ?? 3)}
            onChange={(e) => set("max_boxes", parseInt(e.target.value, 10) || 3)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">最小连通面积 (px²)</Label>
          <Input
            type="number"
            min="10"
            max="50000"
            className="h-8 text-xs"
            value={Number(params.min_area ?? 120)}
            onChange={(e) => set("min_area", parseInt(e.target.value, 10) || 120)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">默认候选标签名</Label>
          <Input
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
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="grid gap-1.5 sm:col-span-2 lg:col-span-4">
          <Label className="text-xs">
            文本提示词（英文词组，用 <code className="rounded bg-muted px-1">.</code> 分隔）
          </Label>
          <Input
            className="h-8 text-xs"
            value={String(params.caption ?? "defect . scratch . dent . stain")}
            onChange={(e) => set("caption", e.target.value)}
            placeholder="scratch . dent . crack . stain"
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">框阈值 (box_threshold)</Label>
          <Input
            type="number"
            step="0.05"
            min="0.05"
            max="0.95"
            className="h-8 text-xs"
            value={Number(params.box_threshold ?? 0.3)}
            onChange={(e) => set("box_threshold", parseFloat(e.target.value) || 0.3)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">文本阈值 (text_threshold)</Label>
          <Input
            type="number"
            step="0.05"
            min="0.05"
            max="0.95"
            className="h-8 text-xs"
            value={Number(params.text_threshold ?? 0.25)}
            onChange={(e) => set("text_threshold", parseFloat(e.target.value) || 0.25)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label className="text-xs">每图最大框数</Label>
          <Input
            type="number"
            min="1"
            max="100"
            className="h-8 text-xs"
            value={Number(params.max_boxes ?? 20)}
            onChange={(e) => set("max_boxes", parseInt(e.target.value, 10) || 20)}
          />
        </div>
      </div>
    )
  }

  if (model === "locateanything") {
    const mode = String(params.mode ?? "detect")
    const rawCats = Array.isArray(params.categories)
      ? (params.categories as string[]).join(", ")
      : String(params.categories ?? "")
    return (
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="grid gap-1.5">
          <Label className="text-xs">定位模式</Label>
          <Select value={mode} onValueChange={(v) => set("mode", v)}>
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
          <div className="grid gap-1.5 sm:col-span-2">
            <Label className="text-xs">定位短语 (phrase)</Label>
            <Input
              className="h-8 text-xs"
              value={String(params.phrase ?? "")}
              onChange={(e) => set("phrase", e.target.value)}
              placeholder="edge chipping on metal surface"
            />
          </div>
        ) : (
          <div className="grid gap-1.5 sm:col-span-2">
            <Label className="text-xs">目标类别列表（逗号分隔）</Label>
            <Input
              className="h-8 text-xs"
              value={rawCats}
              onChange={(e) =>
                set(
                  "categories",
                  e.target.value
                    .split(",")
                    .map((s) => s.trim())
                    .filter(Boolean)
                )
              }
              placeholder="defect, scratch, dent"
            />
          </div>
        )}
        <div className="grid gap-1.5">
          <Label className="text-xs">最大目标数</Label>
          <Input
            type="number"
            min="1"
            max="100"
            className="h-8 text-xs"
            value={Number(params.max_boxes ?? 30)}
            onChange={(e) => set("max_boxes", parseInt(e.target.value, 10) || 30)}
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
          <Input
            type="number"
            step="0.05"
            min="0.05"
            max="0.99"
            className="h-8 text-xs"
            value={Number(params.confidence_threshold ?? 0.5)}
            onChange={(e) => set("confidence_threshold", parseFloat(e.target.value) || 0.5)}
          />
        </div>
        <div className="flex items-center justify-between gap-2 rounded-md border px-3 py-1.5 sm:col-span-2">
          <Label className="text-xs font-normal">用 Mask 最小外接矩形收紧框</Label>
          <Switch
            size="sm"
            checked={Boolean(params.tighten_boxes ?? true)}
            onCheckedChange={(checked) => set("tighten_boxes", checked)}
          />
        </div>
      </div>
    )
  }

  // VLM 审核
  const selectedPreset = params.preset_id ? String(params.preset_id) : "default"
  return (
    <div className="grid gap-3">
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="grid min-w-0 gap-1.5 sm:col-span-2">
          <Label className="text-xs">VLM 端点预设</Label>
          <Select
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
          <Input
            type="number"
            min="1"
            max="5"
            className="h-8 text-xs"
            value={Number(params.votes ?? 2)}
            onChange={(e) => set("votes", parseInt(e.target.value, 10) || 2)}
          />
        </div>
        <div className="grid min-w-0 gap-1.5">
          <Label className="text-xs">后端并发数 (workers)</Label>
          <Input
            type="number"
            min="1"
            max="16"
            className="h-8 text-xs"
            value={Number(params.workers ?? 4)}
            onChange={(e) => set("workers", parseInt(e.target.value, 10) || 4)}
          />
        </div>
      </div>
      <div className="grid gap-1.5">
        <Label className="text-xs">缺陷定义与判定提示词 (hint)</Label>
        <Textarea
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
            checked={Boolean(params.whole_image_mode ?? false)}
            onCheckedChange={(checked) => set("whole_image_mode", checked)}
          />
          无框图片启用整图 OK/NG 判定
        </label>
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          <Switch
            size="sm"
            checked={Boolean(params.drop_rejected ?? true)}
            onCheckedChange={(checked) => set("drop_rejected", checked)}
          />
          生成审图任务时自动过滤 VLM 拒绝的误报框
        </label>
      </div>
    </div>
  )
}
