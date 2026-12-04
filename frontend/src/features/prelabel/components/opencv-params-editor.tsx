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
  onApplyTemplate?: (
    nextParams: Record<string, unknown>,
    recommendedOutputs: string[]
  ) => void
}

type KVValueType = "number" | "string" | "boolean" | "json"

type KVRow = {
  id: string
  key: string
  type: KVValueType
  rawValue: string
  boolValue: boolean
  jsonValue: unknown
}

let kvRowSeq = 0
function nextKVRowId(): string {
  kvRowSeq += 1
  return `kv_${kvRowSeq}`
}

function inferValueType(v: unknown): KVValueType {
  if (typeof v === "boolean") return "boolean"
  if (typeof v === "number") return "number"
  if (v !== null && typeof v === "object") return "json"
  return "string"
}

function toKVRows(userParams: Record<string, unknown>): KVRow[] {
  return Object.entries(userParams).map(([k, v]) => {
    const type = inferValueType(v)
    return {
      id: nextKVRowId(),
      key: k,
      type,
      rawValue:
        type === "json"
          ? JSON.stringify(v)
          : type === "boolean"
            ? String(Boolean(v))
            : String(v ?? ""),
      boolValue: Boolean(v),
      jsonValue: v,
    }
  })
}

function serializeRowsToObject(rows: KVRow[]): {
  obj: Record<string, unknown>
  duplicateIds: Set<string>
  invalidNumberIds: Set<string>
  invalidJsonIds: Set<string>
} {
  const obj: Record<string, unknown> = {}
  const seenKeys = new Map<string, string>()
  const duplicateIds = new Set<string>()
  const invalidNumberIds = new Set<string>()
  const invalidJsonIds = new Set<string>()

  for (const row of rows) {
    const trimmedKey = row.key.trim()
    if (!trimmedKey) continue
    if (seenKeys.has(trimmedKey)) {
      duplicateIds.add(row.id)
      duplicateIds.add(seenKeys.get(trimmedKey)!)
      continue
    }
    seenKeys.set(trimmedKey, row.id)

    if (row.type === "boolean") {
      obj[trimmedKey] = row.boolValue
    } else if (row.type === "number") {
      const trimmedVal = row.rawValue.trim()
      const parsed = Number(trimmedVal)
      if (trimmedVal === "" || !Number.isFinite(parsed)) {
        invalidNumberIds.add(row.id)
        continue
      }
      obj[trimmedKey] = parsed
    } else if (row.type === "json") {
      try {
        obj[trimmedKey] = JSON.parse(row.rawValue)
      } catch {
        invalidJsonIds.add(row.id)
        obj[trimmedKey] = row.jsonValue
      }
    } else {
      obj[trimmedKey] = row.rawValue
    }
  }
  return { obj, duplicateIds, invalidNumberIds, invalidJsonIds }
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
  onApplyTemplate,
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

  const userParamsSig = useMemo(() => JSON.stringify(userParams), [userParams])
  const [syncedSig, setSyncedSig] = useState(userParamsSig)
  const [rows, setRows] = useState<KVRow[]>(() => toKVRows(userParams))
  const [rawJson, setRawJson] = useState(() =>
    JSON.stringify(userParams, null, 2)
  )

  // Synchronize KV rows & raw JSON when params.user_params changes externally
  // (e.g., template selection, undo/redo, or edits made inside OpenCVTestDialog).
  if (userParamsSig !== syncedSig) {
    setSyncedSig(userParamsSig)
    setRows(toKVRows(userParams))
    setRawJson(JSON.stringify(userParams, null, 2))
    setJsonError("")
  }

  const set = (key: string, value: unknown) => {
    if (disabled) return
    onChange({ ...params, [key]: value })
  }

  const commitRows = (nextRows: KVRow[]) => {
    setRows(nextRows)
    const { obj } = serializeRowsToObject(nextRows)
    setSyncedSig(JSON.stringify(obj))
    setRawJson(JSON.stringify(obj, null, 2))
    setJsonError("")
    set("user_params", obj)
  }

  const applyTemplate = (key: string) => {
    if (disabled) return
    const tpl = findOpenCVTemplate(key)
    if (!tpl) return
    const nextUserParams = { ...tpl.defaultUserParams }
    const nextParams: Record<string, unknown> = {
      ...params,
      template_key: tpl.key,
      code: tpl.code,
      user_params: nextUserParams,
    }
    setSyncedSig(JSON.stringify(nextUserParams))
    setRows(toKVRows(nextUserParams))
    setRawJson(JSON.stringify(nextUserParams, null, 2))
    setJsonError("")
    if (onApplyTemplate) {
      onApplyTemplate(nextParams, tpl.recommendedOutputs)
    } else {
      onChange(nextParams)
      onTemplateApplied?.(tpl.recommendedOutputs)
    }
    toast.success(`已套用模板：${tpl.name}`)
  }

  const activeTemplate = findOpenCVTemplate(templateKey)
  const templateGroups: OpenCVTemplateCategory[] = [
    "starter",
    "preprocess",
    "detect",
    "postprocess",
  ]

  const { duplicateIds, invalidNumberIds, invalidJsonIds } = useMemo(
    () => serializeRowsToObject(rows),
    [rows]
  )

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
                onClick={() => {
                  if (paramsMode !== "kv") {
                    setRows(toKVRows(userParams))
                  }
                  setParamsMode("kv")
                }}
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
                  const usedKeys = new Set(rows.map((r) => r.key.trim()))
                  let idx = rows.length + 1
                  while (usedKeys.has(`param_${idx}`)) idx++
                  const nextRows: KVRow[] = [
                    ...rows,
                    {
                      id: nextKVRowId(),
                      key: `param_${idx}`,
                      type: "number",
                      rawValue: "0",
                      boolValue: false,
                      jsonValue: 0,
                    },
                  ]
                  commitRows(nextRows)
                }}
              >
                <Plus className="size-3" />
                新增
              </Button>
            )}
          </div>
        </div>

        {paramsMode === "kv" ? (
          rows.length === 0 ? (
            <p className="text-[11px] text-muted-foreground">
              暂无自定义参数；点击「新增」定义键值后，可在 Python 脚本中通过{" "}
              <code className="font-mono">params["key"]</code> 读取。
            </p>
          ) : (
            <div className="grid gap-1.5">
              {rows.map((row) => {
                const isDup = duplicateIds.has(row.id)
                const isBadNum = invalidNumberIds.has(row.id)
                const isBadJson = invalidJsonIds.has(row.id)
                return (
                  <div
                    key={row.id}
                    className="grid grid-cols-[1fr_72px_1fr_24px] items-center gap-1.5"
                  >
                    <Input
                      disabled={disabled}
                      placeholder="参数键名"
                      className={`h-7 font-mono text-[11px] ${
                        isDup ? "border-destructive focus-visible:ring-destructive" : ""
                      }`}
                      value={row.key}
                      onChange={(e) => {
                        const nextKey = e.target.value
                        commitRows(
                          rows.map((r) =>
                            r.id === row.id ? { ...r, key: nextKey } : r
                          )
                        )
                      }}
                    />
                    <Select
                      disabled={disabled}
                      value={row.type}
                      onValueChange={(nt) => {
                        const nextType = nt as KVValueType
                        commitRows(
                          rows.map((r) => {
                            if (r.id !== row.id) return r
                            if (nextType === "number") {
                              const n = Number(r.rawValue)
                              const numStr = Number.isFinite(n) ? String(n) : "0"
                              return {
                                ...r,
                                type: "number",
                                rawValue: numStr,
                              }
                            }
                            if (nextType === "boolean") {
                              const b =
                                r.type === "boolean"
                                  ? r.boolValue
                                  : r.rawValue.trim().toLowerCase() === "true" ||
                                    r.rawValue.trim() === "1"
                              return {
                                ...r,
                                type: "boolean",
                                boolValue: b,
                                rawValue: String(b),
                              }
                            }
                            if (nextType === "json") {
                              return {
                                ...r,
                                type: "json",
                                rawValue:
                                  r.type === "json"
                                    ? r.rawValue
                                    : JSON.stringify(r.jsonValue ?? []),
                              }
                            }
                            return {
                              ...r,
                              type: "string",
                              rawValue:
                                r.type === "boolean"
                                  ? String(r.boolValue)
                                  : r.rawValue,
                            }
                          })
                        )
                      }}
                    >
                      <SelectTrigger className="h-7 px-1.5 text-[10px]">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="number">数值</SelectItem>
                        <SelectItem value="string">文本</SelectItem>
                        <SelectItem value="boolean">布尔</SelectItem>
                        {row.type === "json" && (
                          <SelectItem value="json">JSON</SelectItem>
                        )}
                      </SelectContent>
                    </Select>
                    {row.type === "boolean" ? (
                      <div className="flex h-7 items-center gap-1.5 px-1">
                        <Switch
                          size="sm"
                          disabled={disabled}
                          checked={row.boolValue}
                          onCheckedChange={(checked) =>
                            commitRows(
                              rows.map((r) =>
                                r.id === row.id
                                  ? {
                                      ...r,
                                      boolValue: checked,
                                      rawValue: String(checked),
                                    }
                                  : r
                              )
                            )
                          }
                        />
                        <span className="font-mono text-[10px] text-muted-foreground">
                          {row.boolValue ? "true" : "false"}
                        </span>
                      </div>
                    ) : row.type === "number" ? (
                      <Input
                        type="text"
                        inputMode="decimal"
                        disabled={disabled}
                        className={`h-7 font-mono text-[11px] ${
                          isBadNum
                            ? "border-destructive focus-visible:ring-destructive"
                            : ""
                        }`}
                        value={row.rawValue}
                        onChange={(e) => {
                          const val = e.target.value
                          commitRows(
                            rows.map((r) =>
                              r.id === row.id ? { ...r, rawValue: val } : r
                            )
                          )
                        }}
                      />
                    ) : row.type === "json" ? (
                      <Input
                        disabled={disabled}
                        className={`h-7 font-mono text-[11px] ${
                          isBadJson
                            ? "border-destructive focus-visible:ring-destructive"
                            : ""
                        }`}
                        value={row.rawValue}
                        onChange={(e) => {
                          const val = e.target.value
                          commitRows(
                            rows.map((r) =>
                              r.id === row.id ? { ...r, rawValue: val } : r
                            )
                          )
                        }}
                      />
                    ) : (
                      <Input
                        disabled={disabled}
                        className="h-7 text-[11px]"
                        value={row.rawValue}
                        onChange={(e) => {
                          const val = e.target.value
                          commitRows(
                            rows.map((r) =>
                              r.id === row.id ? { ...r, rawValue: val } : r
                            )
                          )
                        }}
                      />
                    )}
                    {!disabled ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="size-6 text-muted-foreground hover:text-destructive"
                        onClick={() =>
                          commitRows(rows.filter((r) => r.id !== row.id))
                        }
                      >
                        <Trash2 className="size-3" />
                      </Button>
                    ) : (
                      <span />
                    )}
                  </div>
                )
              })}
              {(duplicateIds.size > 0 ||
                invalidNumberIds.size > 0 ||
                invalidJsonIds.size > 0) && (
                <p className="text-[11px] text-destructive">
                  {duplicateIds.size > 0
                    ? "存在重复的参数键名，重复项不会覆盖已有键，请修改键名。"
                    : invalidNumberIds.size > 0
                      ? "请输入有效数值（例如 -1.5 或 120）。"
                      : "复合 JSON 值格式无效，请修正或切至 JSON 模式编辑。"}
                </p>
              )}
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
                  setSyncedSig("{}")
                  setRows([])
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
                  const obj = parsed as Record<string, unknown>
                  setJsonError("")
                  setSyncedSig(JSON.stringify(obj))
                  setRows(toKVRows(obj))
                  set("user_params", obj)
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
          onTemplateApplied={onTemplateApplied}
          onApplyTemplate={onApplyTemplate}
          readOnly={disabled}
          defaultNodeId={defaultNodeId}
          serveNodes={serveNodes}
        />
      )}
    </div>
  )
}
