import { useMemo, useState } from "react"
import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Play,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import type { ServeNodeSummary } from "@/features/prelabel/api"
import { OpenCVCodeEditor } from "@/features/prelabel/components/opencv-code-editor"
import {
  DEFAULT_OPENCV_STARTER_CODE,
  findOpenCVTemplate,
  OPENCV_CODE_TEMPLATES,
  OPENCV_TEMPLATE_CATEGORY_LABELS,
  type OpenCVTemplateCategory,
} from "@/features/prelabel/components/opencv-templates"
import { OpenCVTestDialog } from "@/features/prelabel/components/opencv-test-dialog"

type Props = {
  params: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
  compact?: boolean
  disabled?: boolean
  nodeTitle?: string
  defaultNodeId?: number | null
  serveNodes?: ServeNodeSummary[]
  showTestButton?: boolean
  onTemplateApplied?: (recommendedOutputs: string[]) => void
}

type KVValueType = "number" | "string" | "boolean"

function inferValueType(v: unknown): KVValueType {
  if (typeof v === "boolean") return "boolean"
  if (typeof v === "number") return "number"
  return "string"
}

export function OpenCVParamsEditor({
  params,
  onChange,
  compact = false,
  disabled = false,
  nodeTitle = "OpenCV 节点",
  defaultNodeId = null,
  serveNodes,
  showTestButton = true,
  onTemplateApplied,
}: Props) {
  const [studioOpen, setStudioOpen] = useState(false)
  const [contractOpen, setContractOpen] = useState(false)
  const [paramsMode, setParamsMode] = useState<"kv" | "json">("kv")
  const [jsonError, setJsonError] = useState("")

  const code = String(params.code ?? DEFAULT_OPENCV_STARTER_CODE)
  const templateKey = String(params.template_key ?? "passthrough")
  const timeoutSec = Number(params.timeout_seconds ?? 30)
  const defaultLabel = String(params.default_label ?? "defect")

  const userParams = useMemo<Record<string, unknown>>(() => {
    const raw = params.user_params
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      return raw as Record<string, unknown>
    }
    return {}
  }, [params.user_params])

  const [rawJson, setRawJson] = useState(() =>
    JSON.stringify(userParams, null, 2)
  )

  const set = (key: string, value: unknown) => {
    if (disabled) return
    onChange({ ...params, [key]: value })
  }

  const updateUserParams = (next: Record<string, unknown>) => {
    set("user_params", next)
    setRawJson(JSON.stringify(next, null, 2))
    setJsonError("")
  }

  const applyTemplate = (key: string) => {
    if (disabled) return
    const tpl = findOpenCVTemplate(key)
    if (!tpl) return
    const nextUserParams = { ...tpl.defaultUserParams }
    onChange({
      ...params,
      template_key: tpl.key,
      code: tpl.code,
      user_params: nextUserParams,
    })
    setRawJson(JSON.stringify(nextUserParams, null, 2))
    setJsonError("")
    onTemplateApplied?.(tpl.recommendedOutputs)
    toast.success(`已套用模板：${tpl.name}`)
  }

  const activeTemplate = findOpenCVTemplate(templateKey)
  const templateGroups: OpenCVTemplateCategory[] = [
    "starter",
    "preprocess",
    "detect",
    "postprocess",
  ]

  const kvEntries = Object.entries(userParams)

  return (
    <div className="grid gap-3">
      {/* Built-in Template Picker */}
      <div className="grid gap-1.5 rounded-lg border bg-cyan-500/[0.04] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <Label className="flex items-center gap-1.5 text-xs font-medium">
            <Sparkles className="size-3.5 text-cyan-600" />
            内置 OpenCV 算法代码模板
          </Label>
          {activeTemplate && (
            <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
              {activeTemplate.badge}
            </Badge>
          )}
        </div>
        <Select
          disabled={disabled}
          value={templateKey}
          onValueChange={applyTemplate}
        >
          <SelectTrigger className="h-8 text-xs">
            <SelectValue placeholder="一键套用常用 OpenCV 模板…" />
          </SelectTrigger>
          <SelectContent>
            {templateGroups.map((cat) => (
              <SelectGroup key={cat}>
                <SelectLabel className="text-[10px]">
                  {OPENCV_TEMPLATE_CATEGORY_LABELS[cat]}
                </SelectLabel>
                {OPENCV_CODE_TEMPLATES.filter((t) => t.category === cat).map(
                  (tpl) => (
                    <SelectItem key={tpl.key} value={tpl.key}>
                      {tpl.name}
                    </SelectItem>
                  )
                )}
              </SelectGroup>
            ))}
          </SelectContent>
        </Select>
        {activeTemplate && (
          <p className="text-[11px] leading-relaxed text-muted-foreground">
            {activeTemplate.description}
          </p>
        )}
      </div>

      {/* Inline Python + OpenCV Code Editor */}
      <div className="grid gap-1.5">
        <div className="flex items-center justify-between gap-2">
          <Label className="text-xs font-medium">Python + OpenCV 代码</Label>
          {showTestButton && (
            <Button
              type="button"
              size="xs"
              variant="secondary"
              className="h-6 gap-1 px-2 text-[11px]"
              onClick={() => setStudioOpen(true)}
            >
              <Play className="size-3 text-cyan-600" />
              单图试跑与调试
            </Button>
          )}
        </div>
        <OpenCVCodeEditor
          value={code}
          onChange={(next) => set("code", next)}
          disabled={disabled}
          minHeight={compact ? 190 : 260}
          maxHeight={compact ? 280 : 420}
          onOpenStudio={showTestButton ? () => setStudioOpen(true) : undefined}
        />
      </div>

      {/* Custom Script Parameters (user_params) */}
      <div className="grid gap-2 rounded-lg border bg-muted/20 p-2.5">
        <div className="flex items-center justify-between gap-2">
          <Label className="text-xs font-medium">
            自定义脚本参数（<code className="font-mono text-[11px]">params</code>）
          </Label>
          <div className="flex items-center gap-1">
            <div className="flex items-center rounded border bg-background p-0.5 text-[10px]">
              <button
                type="button"
                className={`rounded px-1.5 py-0.5 ${
                  paramsMode === "kv"
                    ? "bg-muted font-medium"
                    : "text-muted-foreground"
                }`}
                onClick={() => setParamsMode("kv")}
              >
                表单
              </button>
              <button
                type="button"
                className={`rounded px-1.5 py-0.5 ${
                  paramsMode === "json"
                    ? "bg-muted font-medium"
                    : "text-muted-foreground"
                }`}
                onClick={() => {
                  setRawJson(JSON.stringify(userParams, null, 2))
                  setJsonError("")
                  setParamsMode("json")
                }}
              >
                JSON
              </button>
            </div>
            {paramsMode === "kv" && !disabled && (
              <Button
                type="button"
                size="xs"
                variant="outline"
                className="h-6 gap-1 px-1.5 text-[10px]"
                onClick={() => {
                  let idx = kvEntries.length + 1
                  while (`param_${idx}` in userParams) idx++
                  updateUserParams({ ...userParams, [`param_${idx}`]: 0 })
                }}
              >
                <Plus className="size-3" />
                新增
              </Button>
            )}
          </div>
        </div>

        {paramsMode === "kv" ? (
          kvEntries.length === 0 ? (
            <p className="text-[11px] text-muted-foreground">
              暂无自定义参数；点击「新增」定义键值后，可在 Python 脚本中通过{" "}
              <code className="font-mono">params["key"]</code> 读取。
            </p>
          ) : (
            <div className="grid gap-1.5">
              {kvEntries.map(([k, v]) => {
                const vType = inferValueType(v)
                return (
                  <div
                    key={k}
                    className="grid grid-cols-[1fr_72px_1fr_24px] items-center gap-1.5"
                  >
                    <Input
                      disabled={disabled}
                      className="h-7 font-mono text-[11px]"
                      value={k}
                      onChange={(e) => {
                        const nk = e.target.value.trim()
                        if (!nk || nk === k) return
                        const next: Record<string, unknown> = {}
                        for (const [ok, ov] of Object.entries(userParams)) {
                          next[ok === k ? nk : ok] = ov
                        }
                        updateUserParams(next)
                      }}
                    />
                    <Select
                      disabled={disabled}
                      value={vType}
                      onValueChange={(nt) => {
                        const next = { ...userParams }
                        if (nt === "number") {
                          const n = Number(v)
                          next[k] = Number.isFinite(n) ? n : 0
                        } else if (nt === "boolean") {
                          next[k] = Boolean(v)
                        } else {
                          next[k] = String(v ?? "")
                        }
                        updateUserParams(next)
                      }}
                    >
                      <SelectTrigger className="h-7 px-1.5 text-[10px]">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="number">数值</SelectItem>
                        <SelectItem value="string">文本</SelectItem>
                        <SelectItem value="boolean">布尔</SelectItem>
                      </SelectContent>
                    </Select>
                    {vType === "boolean" ? (
                      <div className="flex h-7 items-center gap-1.5 px-1">
                        <Switch
                          size="sm"
                          disabled={disabled}
                          checked={Boolean(v)}
                          onCheckedChange={(checked) =>
                            updateUserParams({ ...userParams, [k]: checked })
                          }
                        />
                        <span className="font-mono text-[10px] text-muted-foreground">
                          {v ? "true" : "false"}
                        </span>
                      </div>
                    ) : vType === "number" ? (
                      <Input
                        type="number"
                        step="any"
                        disabled={disabled}
                        className="h-7 font-mono text-[11px]"
                        value={String(v)}
                        onChange={(e) => {
                          const parsed = Number(e.target.value)
                          updateUserParams({
                            ...userParams,
                            [k]: Number.isFinite(parsed) ? parsed : 0,
                          })
                        }}
                      />
                    ) : (
                      <Input
                        disabled={disabled}
                        className="h-7 text-[11px]"
                        value={String(v ?? "")}
                        onChange={(e) =>
                          updateUserParams({
                            ...userParams,
                            [k]: e.target.value,
                          })
                        }
                      />
                    )}
                    {!disabled ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="size-6 text-muted-foreground hover:text-destructive"
                        onClick={() => {
                          const next = { ...userParams }
                          delete next[k]
                          updateUserParams(next)
                        }}
                      >
                        <Trash2 className="size-3" />
                      </Button>
                    ) : (
                      <span />
                    )}
                  </div>
                )
              })}
            </div>
          )
        ) : (
          <div className="grid gap-1">
            <textarea
              disabled={disabled}
              rows={4}
              spellCheck={false}
              value={rawJson}
              onChange={(e) => {
                const text = e.target.value
                setRawJson(text)
                if (!text.trim()) {
                  setJsonError("")
                  set("user_params", {})
                  return
                }
                try {
                  const parsed: unknown = JSON.parse(text)
                  if (
                    !parsed ||
                    typeof parsed !== "object" ||
                    Array.isArray(parsed)
                  ) {
                    setJsonError("必须为 JSON 对象")
                    return
                  }
                  setJsonError("")
                  set("user_params", parsed as Record<string, unknown>)
                } catch (err) {
                  setJsonError(
                    err instanceof Error ? err.message : "JSON 语法错误"
                  )
                }
              }}
              className="w-full rounded-md border bg-background px-2.5 py-2 font-mono text-[11px] outline-none focus:border-primary"
            />
            {jsonError && (
              <span className="text-[11px] text-destructive">{jsonError}</span>
            )}
          </div>
        )}
      </div>

      {/* Execution Guardrails */}
      <div className="grid grid-cols-2 gap-2">
        <div className="grid gap-1">
          <Label className="text-xs">单图超时（秒）</Label>
          <Input
            type="number"
            disabled={disabled}
            min={1}
            max={120}
            className="h-8 text-xs tabular-nums"
            value={timeoutSec}
            onChange={(e) =>
              set(
                "timeout_seconds",
                Math.max(1, Math.min(120, Number(e.target.value) || 30))
              )
            }
          />
        </div>
        <div className="grid gap-1">
          <Label className="text-xs">默认缺陷类别名</Label>
          <Input
            disabled={disabled}
            className="h-8 text-xs"
            value={defaultLabel}
            placeholder="defect"
            onChange={(e) => set("default_label", e.target.value)}
          />
        </div>
      </div>

      {/* Standardized I/O Contract Reference */}
      <div className="rounded-lg border bg-muted/15">
        <button
          type="button"
          className="flex w-full items-center justify-between px-2.5 py-2 text-left text-[11px] font-medium text-muted-foreground hover:text-foreground"
          onClick={() => setContractOpen((v) => !v)}
        >
          <span className="flex items-center gap-1.5">
            <BookOpen className="size-3.5 text-cyan-600" />
            标准化输入输出契约速查（tm_cv）
          </span>
          {contractOpen ? (
            <ChevronDown className="size-3.5" />
          ) : (
            <ChevronRight className="size-3.5" />
          )}
        </button>
        {contractOpen && (
          <div className="grid gap-2 border-t px-2.5 py-2 text-[11px] text-muted-foreground">
            <div>
              <span className="font-semibold text-foreground">输入 inputs：</span>
              <code className="font-mono text-[10px]">
                image(BGR), ok_reference, ok_samples(paths), boxes, masks, heatmap(float32), points, prompt
              </code>
            </div>
            <div>
              <span className="font-semibold text-foreground">返回 dict：</span>
              <code className="font-mono text-[10px]">
                image, boxes, masks, heatmap, points, max_score, coord_transform, scalars
              </code>
            </div>
            <div>
              <span className="font-semibold text-foreground">内置助手：</span>
              <code className="font-mono text-[10px]">
                tm_cv.roi_crop / resize / warp_affine / warp_perspective / rotate / boxes_from_mask / boxes_from_contours / make_box
              </code>
            </div>
            <p className="text-[10px] leading-relaxed">
              省略 <code className="font-mono">boxes</code> 时：若返回{" "}
              <code className="font-mono">masks</code> 将自动推导紧致框，否则透传上游框；返回{" "}
              <code className="font-mono">coord_transform</code> 时下游标注自动逆映射回原图坐标系。
            </p>
          </div>
        )}
      </div>

      {showTestButton && (
        <OpenCVTestDialog
          open={studioOpen}
          onOpenChange={setStudioOpen}
          nodeTitle={nodeTitle}
          params={params}
          onChangeParams={onChange}
          readOnly={disabled}
          defaultNodeId={defaultNodeId}
          serveNodes={serveNodes}
        />
      )}
    </div>
  )
}
