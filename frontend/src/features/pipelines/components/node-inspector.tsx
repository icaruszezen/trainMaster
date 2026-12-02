import { useMemo } from "react"
import {
  AlertCircle,
  AlertTriangle,
  ArrowDownToLine,
  ArrowUpFromLine,
  Boxes,
  Copy,
  Cpu,
  Plus,
  Radio,
  Settings2,
  Trash2,
  X,
} from "lucide-react"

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
import { Separator } from "@/components/ui/separator"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import type { Model } from "@/features/models/api"
import type {
  ModelService,
  ServeNodeSummary,
  VLMPreset,
} from "@/features/prelabel/api"
import { ModelParamsEditor } from "@/features/prelabel/components/model-params-editor"
import {
  CONDITION_OPERATORS,
  getNodeAccent,
  getNodeSpec,
  NODE_ICONS,
  PORT_TYPE_BADGE_CLASSES,
  PORT_TYPE_DOT_CLASSES,
  PORT_TYPE_MAP,
  PORT_TYPES,
} from "@/features/pipelines/catalog"
import {
  getAvailableUpstreamVars,
  type UpstreamVariableOption,
} from "@/features/pipelines/graph-utils"
import {
  isPrelabelModelType,
  type ConditionRule,
  type InputBinding,
  type NodeBinding,
  type NodeSpec,
  type PipelineGraph,
  type PipelineNode,
  type PipelinePortType,
  type ValidationResult,
} from "@/features/pipelines/types"
import { cn } from "@/lib/utils"

type Props = {
  graph: PipelineGraph
  node: PipelineNode | null
  validation: ValidationResult
  catalog?: NodeSpec[]
  vlmPresets: VLMPreset[]
  services: ModelService[]
  serveNodes: ServeNodeSummary[]
  warehouseModels: Model[]
  readOnly?: boolean
  onChangeNode: (nodeId: string, updater: (node: PipelineNode) => PipelineNode) => void
  onDuplicateNode: (nodeId: string) => void
  onDeleteNode: (nodeId: string) => void
  onClose: () => void
}

const UNBOUND_SENTINEL = "__unbound__"
const STATIC_SENTINEL = "__static__"
const AUTO_SENTINEL = "__auto__"

function encodeVarRef(nodeId: string, outputKey: string) {
  return `${nodeId}::${outputKey}`
}

function decodeVarRef(raw: string): { nodeId: string; outputKey: string } | null {
  const idx = raw.indexOf("::")
  if (idx <= 0) return null
  return { nodeId: raw.slice(0, idx), outputKey: raw.slice(idx + 2) }
}

function PortTypeBadge({ type }: { type: PipelinePortType }) {
  const meta = PORT_TYPE_MAP[type]
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded border px-1.5 py-0 text-[10px] font-medium",
        PORT_TYPE_BADGE_CLASSES[type]
      )}
    >
      <span className={cn("size-1.5 rounded-full", PORT_TYPE_DOT_CLASSES[type])} />
      {meta?.label ?? type}
    </span>
  )
}

export function NodeInspector({
  graph,
  node,
  validation,
  catalog,
  vlmPresets,
  services,
  serveNodes,
  warehouseModels,
  readOnly = false,
  onChangeNode,
  onDuplicateNode,
  onDeleteNode,
  onClose,
}: Props) {
  const allUpstreamVars = useMemo(
    () => (node ? getAvailableUpstreamVars(graph, node.id) : []),
    [graph, node]
  )

  const nodeIssues = useMemo(() => {
    if (!node) return { errors: [], warnings: [] }
    return {
      errors: validation.errors.filter((i) => i.node_id === node.id),
      warnings: validation.warnings.filter((i) => i.node_id === node.id),
    }
  }, [validation, node])

  if (!node) {
    return (
      <aside className="flex h-full w-full flex-col items-center justify-center border-l bg-card/70 p-6 text-center">
        <Settings2 className="mb-3 size-8 text-muted-foreground/40" />
        <p className="text-sm font-medium">点击画布中的节点进行配置</p>
        <p className="mt-1 max-w-xs text-xs leading-relaxed text-muted-foreground">
          在右侧面板可查看并精细配置节点的上游输入变量映射、模型超参数、输出产物开关与运行时服务绑定。
        </p>
      </aside>
    )
  }

  const spec = getNodeSpec(node.type, catalog)
  const accent = getNodeAccent(node.type, catalog)
  const Icon = NODE_ICONS[node.type]

  const patchNode = (updater: (prev: PipelineNode) => PipelineNode) => {
    if (readOnly) return
    onChangeNode(node.id, updater)
  }

  const setInputBinding = (portKey: string, binding: InputBinding) => {
    patchNode((prev) => ({
      ...prev,
      inputs: {
        ...prev.inputs,
        [portKey]: binding,
      },
    }))
  }

  const setParam = (key: string, value: unknown) => {
    patchNode((prev) => ({
      ...prev,
      params: {
        ...prev.params,
        [key]: value,
      },
    }))
  }

  const setBinding = (patch: Partial<NodeBinding>) => {
    patchNode((prev) => ({
      ...prev,
      binding: {
        ...(prev.binding ?? { mode: "auto" }),
        ...patch,
      },
    }))
  }

  const renderUpstreamSelect = (
    current: InputBinding | undefined,
    allowedType: PipelinePortType | undefined,
    allowStatic: boolean,
    onSelect: (next: InputBinding) => void
  ) => {
    const candidates: UpstreamVariableOption[] = allowedType
      ? allUpstreamVars.filter((v) => v.portType === allowedType)
      : allUpstreamVars

    const currentValue =
      current?.mode === "ref" && current.source_node_id && current.source_output
        ? encodeVarRef(current.source_node_id, current.source_output)
        : current?.mode === "static" && allowStatic
          ? STATIC_SENTINEL
          : UNBOUND_SENTINEL

    // Preserve stale/invalid selection visibly so user sees why validation flagged it.
    const currentIsMissing =
      current?.mode === "ref" &&
      Boolean(current.source_node_id && current.source_output) &&
      !candidates.some(
        (c) =>
          c.nodeId === current.source_node_id &&
          c.outputKey === current.source_output
      )

    return (
      <div className="grid gap-1.5">
        <Select
          disabled={readOnly}
          value={currentValue}
          onValueChange={(v) => {
            if (v === UNBOUND_SENTINEL) {
              onSelect({ mode: "none" })
              return
            }
            if (v === STATIC_SENTINEL) {
              onSelect({
                mode: "static",
                static_value: current?.static_value ?? "",
              })
              return
            }
            const parsed = decodeVarRef(v)
            if (parsed) {
              onSelect({
                mode: "ref",
                source_node_id: parsed.nodeId,
                source_output: parsed.outputKey,
              })
            }
          }}
        >
          <SelectTrigger className="h-8 w-full min-w-0 overflow-hidden text-xs [&>span]:truncate">
            <SelectValue placeholder="选择上游输出变量…" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={UNBOUND_SENTINEL}>
              <span className="text-muted-foreground">不绑定</span>
            </SelectItem>
            {allowStatic && (
              <SelectItem value={STATIC_SENTINEL}>使用固定静态值…</SelectItem>
            )}
            {currentIsMissing && current?.source_node_id && current?.source_output && (
              <SelectItem
                value={encodeVarRef(current.source_node_id, current.source_output)}
              >
                ⚠ {current.source_node_id}.{current.source_output}（失效引用）
              </SelectItem>
            )}
            {candidates.length === 0 ? (
              <div className="px-2 py-1.5 text-[11px] text-muted-foreground">
                当前无兼容的上游已启用输出，请先连线或在上游节点开启对应输出
              </div>
            ) : (
              candidates.map((opt) => (
                <SelectItem
                  key={encodeVarRef(opt.nodeId, opt.outputKey)}
                  value={encodeVarRef(opt.nodeId, opt.outputKey)}
                >
                  <span className="flex items-center gap-1.5">
                    <span
                      className={cn(
                        "size-1.5 shrink-0 rounded-full",
                        PORT_TYPE_DOT_CLASSES[opt.portType]
                      )}
                    />
                    <span className="font-medium">{opt.nodeTitle}</span>
                    <span className="text-muted-foreground">·</span>
                    <span>{opt.outputLabel}</span>
                    <code className="text-[10px] text-muted-foreground">
                      ({opt.outputKey})
                    </code>
                  </span>
                </SelectItem>
              ))
            )}
          </SelectContent>
        </Select>

        {allowStatic && current?.mode === "static" && (
          <Input
            disabled={readOnly}
            className="h-8 text-xs"
            value={String(current.static_value ?? "")}
            onChange={(e) =>
              onSelect({ mode: "static", static_value: e.target.value })
            }
            placeholder="输入静态文本或数值…"
          />
        )}
      </div>
    )
  }

  // Filter resident services matching this node's model key.
  const matchingServices = services.filter((s) => s.model === node.type)
  const onlineNodes = serveNodes.filter((n) => n.online)
  const selectedServeNode =
    onlineNodes.find((n) => n.id === node.binding?.node_id) ?? null

  return (
    <aside className="flex h-full w-full flex-col border-l bg-card">
      {/* Sticky Drawer Header */}
      <div className={cn("flex items-center gap-2.5 px-4 py-3", accent.headerBg)}>
        <div
          className={cn(
            "flex size-8 shrink-0 items-center justify-center rounded-lg shadow-xs",
            accent.iconBox
          )}
        >
          <Icon className="size-4" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-semibold">
            {node.title || spec.short_name}
          </div>
          <div className="truncate text-[11px] text-muted-foreground">
            {spec.name} · <code className="text-[10px]">{node.id}</code>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {!readOnly && node.type !== "start" && (
            <>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-7"
                title="复制节点"
                onClick={() => onDuplicateNode(node.id)}
              >
                <Copy className="size-3.5" />
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-7 text-destructive hover:text-destructive"
                title="删除节点"
                onClick={() => onDeleteNode(node.id)}
              >
                <Trash2 className="size-3.5" />
              </Button>
            </>
          )}
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-7"
            title="收起属性面板"
            onClick={onClose}
          >
            <X className="size-3.5" />
          </Button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {/* Node-specific validation banners */}
        {(nodeIssues.errors.length > 0 || nodeIssues.warnings.length > 0) && (
          <div className="grid gap-1.5">
            {nodeIssues.errors.map((err, idx) => (
              <div
                key={`err-${idx}`}
                className="flex items-start gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-xs text-destructive"
              >
                <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
                <span>{err.message}</span>
              </div>
            ))}
            {nodeIssues.warnings.map((w, idx) => (
              <div
                key={`warn-${idx}`}
                className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-xs text-amber-800 dark:text-amber-200"
              >
                <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                <span>{w.message}</span>
              </div>
            ))}
          </div>
        )}

        {/* License warning if applicable */}
        {spec.license_warning && (
          <div className="rounded-lg border border-amber-500/35 bg-amber-500/5 px-2.5 py-2 text-[11px] text-amber-800 dark:text-amber-200">
            {spec.license_warning}
          </div>
        )}

        {/* Basic Info */}
        <div className="grid gap-2.5">
          <div className="grid gap-1.5">
            <Label className="text-xs">节点名称</Label>
            <Input
              disabled={readOnly}
              className="h-8 text-xs"
              value={node.title}
              onChange={(e) =>
                patchNode((prev) => ({ ...prev, title: e.target.value }))
              }
              placeholder={spec.short_name}
            />
          </div>
          <div className="grid gap-1.5">
            <Label className="text-xs">节点说明（可选）</Label>
            <Textarea
              disabled={readOnly}
              rows={2}
              className="min-h-[52px] text-xs"
              value={node.description ?? ""}
              onChange={(e) =>
                patchNode((prev) => ({ ...prev, description: e.target.value }))
              }
              placeholder={spec.description}
            />
          </div>
        </div>

        <Separator />

        {/* ========== START NODE: PIPELINE INPUTS ========== */}
        {node.type === "start" && (
          <div className="grid gap-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold">
                <ArrowUpFromLine className="size-3.5 text-emerald-600" />
                流水线外部输入槽位
              </div>
              {!readOnly && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1 px-2 text-[11px]"
                  onClick={() => {
                    patchNode((prev) => {
                      const customIdx =
                        prev.outputs.filter((o) => !o.builtin).length + 1
                      return {
                        ...prev,
                        outputs: [
                          ...prev.outputs,
                          {
                            key: `custom_input_${customIdx}`,
                            label: `自定义输入 ${customIdx}`,
                            type: "text",
                            enabled: true,
                            builtin: false,
                          },
                        ],
                      }
                    })
                  }}
                >
                  <Plus className="size-3" />
                  自定义变量
                </Button>
              )}
            </div>
            <p className="text-[11px] leading-relaxed text-muted-foreground">
              开启的输入槽位将成为下游节点可引用的上游变量（如{" "}
              <code className="rounded bg-muted px-1">开始.image</code>、
              <code className="rounded bg-muted px-1">开始.ok_samples</code>）。
            </p>

            <div className="grid gap-2">
              {node.outputs.map((field, idx) => (
                <div
                  key={`${field.key}-${idx}`}
                  className="grid gap-2 rounded-lg border bg-muted/20 p-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span className="truncate text-xs font-medium">
                        {field.label || field.key}
                      </span>
                      <PortTypeBadge type={field.type} />
                      {field.required && (
                        <Badge variant="secondary" className="h-4 px-1 text-[9px]">
                          必选
                        </Badge>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Switch
                        size="sm"
                        disabled={readOnly || Boolean(field.required)}
                        checked={field.enabled}
                        onCheckedChange={(checked) => {
                          patchNode((prev) => ({
                            ...prev,
                            outputs: prev.outputs.map((o, i) =>
                              i === idx ? { ...o, enabled: checked } : o
                            ),
                          }))
                        }}
                      />
                      {!readOnly && !field.builtin && (
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          className="size-6 text-muted-foreground hover:text-destructive"
                          onClick={() => {
                            patchNode((prev) => ({
                              ...prev,
                              outputs: prev.outputs.filter((_, i) => i !== idx),
                            }))
                          }}
                        >
                          <Trash2 className="size-3" />
                        </Button>
                      )}
                    </div>
                  </div>
                  {!field.builtin && (
                    <div className="grid grid-cols-3 gap-1.5">
                      <Input
                        disabled={readOnly}
                        className="h-7 text-[11px]"
                        value={field.key}
                        placeholder="变量 key"
                        onChange={(e) => {
                          const val = e.target.value.replace(/\s+/g, "_")
                          patchNode((prev) => ({
                            ...prev,
                            outputs: prev.outputs.map((o, i) =>
                              i === idx ? { ...o, key: val } : o
                            ),
                          }))
                        }}
                      />
                      <Input
                        disabled={readOnly}
                        className="h-7 text-[11px]"
                        value={field.label}
                        placeholder="显示名称"
                        onChange={(e) => {
                          const val = e.target.value
                          patchNode((prev) => ({
                            ...prev,
                            outputs: prev.outputs.map((o, i) =>
                              i === idx ? { ...o, label: val } : o
                            ),
                          }))
                        }}
                      />
                      <Select
                        disabled={readOnly}
                        value={field.type}
                        onValueChange={(t) => {
                          patchNode((prev) => ({
                            ...prev,
                            outputs: prev.outputs.map((o, i) =>
                              i === idx
                                ? { ...o, type: t as PipelinePortType }
                                : o
                            ),
                          }))
                        }}
                      >
                        <SelectTrigger className="h-7 text-[11px]">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {PORT_TYPES.map((pt) => (
                            <SelectItem key={pt.type} value={pt.type}>
                              {pt.label}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ========== END NODE: FINAL PIPELINE OUTPUTS ========== */}
        {node.type === "end" && (
          <div className="grid gap-4">
            <div className="grid gap-1.5">
              <Label className="text-xs">输出交付目标</Label>
              <Select
                disabled={readOnly}
                value={String(node.params?.sink_mode ?? "review_task")}
                onValueChange={(v) => setParam("sink_mode", v)}
              >
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="review_task">
                    生成「模型审图」任务（默认）
                  </SelectItem>
                  <SelectItem value="coco_export">
                    导出 COCO JSON + 像素掩码包
                  </SelectItem>
                  <SelectItem value="structured_output">
                    仅结构化结果输出（API / 分支放行）
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-2.5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5 text-xs font-semibold">
                  <ArrowDownToLine className="size-3.5 text-primary" />
                  最终输出字段映射
                </div>
                {!readOnly && (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-7 gap-1 px-2 text-[11px]"
                    onClick={() => {
                      patchNode((prev) => {
                        const idx = prev.outputs.length + 1
                        const key = `output_${idx}`
                        return {
                          ...prev,
                          outputs: [
                            ...prev.outputs,
                            {
                              key,
                              label: `输出产物 ${idx}`,
                              type: "boxes",
                              enabled: true,
                            },
                          ],
                          inputs: {
                            ...prev.inputs,
                            [key]: { mode: "none" },
                          },
                        }
                      })
                    }}
                  >
                    <Plus className="size-3" />
                    添加输出
                  </Button>
                )}
              </div>

              {node.outputs.length === 0 ? (
                <div className="rounded-lg border border-dashed p-4 text-center text-xs text-muted-foreground">
                  点击右上角「添加输出」来声明该结束节点要产出的结果字段。
                </div>
              ) : (
                node.outputs.map((outField, idx) => (
                  <div
                    key={`${outField.key}-${idx}`}
                    className="grid gap-2 rounded-lg border bg-muted/20 p-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <PortTypeBadge type={outField.type} />
                        <code className="text-[11px] text-muted-foreground">
                          {outField.key}
                        </code>
                      </div>
                      {!readOnly && (
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          className="size-6 text-muted-foreground hover:text-destructive"
                          onClick={() => {
                            patchNode((prev) => {
                              const nextInputs = { ...prev.inputs }
                              delete nextInputs[outField.key]
                              return {
                                ...prev,
                                outputs: prev.outputs.filter((_, i) => i !== idx),
                                inputs: nextInputs,
                              }
                            })
                          }}
                        >
                          <Trash2 className="size-3" />
                        </Button>
                      )}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <Input
                        disabled={readOnly}
                        className="h-7 text-[11px]"
                        value={outField.key}
                        placeholder="输出字段 key"
                        onChange={(e) => {
                          const newKey = e.target.value.replace(/\s+/g, "_")
                          const oldKey = outField.key
                          patchNode((prev) => {
                            const nextInputs = { ...prev.inputs }
                            if (oldKey !== newKey && nextInputs[oldKey]) {
                              nextInputs[newKey] = nextInputs[oldKey]
                              delete nextInputs[oldKey]
                            }
                            return {
                              ...prev,
                              outputs: prev.outputs.map((o, i) =>
                                i === idx ? { ...o, key: newKey } : o
                              ),
                              inputs: nextInputs,
                            }
                          })
                        }}
                      />
                      <Input
                        disabled={readOnly}
                        className="h-7 text-[11px]"
                        value={outField.label}
                        placeholder="显示名称"
                        onChange={(e) => {
                          const val = e.target.value
                          patchNode((prev) => ({
                            ...prev,
                            outputs: prev.outputs.map((o, i) =>
                              i === idx ? { ...o, label: val } : o
                            ),
                          }))
                        }}
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-[11px] text-muted-foreground">
                        数据来源（任一上游节点的已启用输出）
                      </Label>
                      {renderUpstreamSelect(
                        node.inputs?.[outField.key],
                        undefined,
                        false,
                        (nextBinding) => {
                          patchNode((prev) => {
                            let nextType = outField.type
                            if (
                              nextBinding.mode === "ref" &&
                              nextBinding.source_node_id &&
                              nextBinding.source_output
                            ) {
                              const found = allUpstreamVars.find(
                                (v) =>
                                  v.nodeId === nextBinding.source_node_id &&
                                  v.outputKey === nextBinding.source_output
                              )
                              if (found) nextType = found.portType
                            }
                            return {
                              ...prev,
                              outputs: prev.outputs.map((o, i) =>
                                i === idx ? { ...o, type: nextType } : o
                              ),
                              inputs: {
                                ...prev.inputs,
                                [outField.key]: nextBinding,
                              },
                            }
                          })
                        }
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* ========== STANDARD MODEL & CONTROL NODES: INPUTS ========== */}
        {node.type !== "start" && node.type !== "end" && node.type !== "if_else" && (
          <div className="grid gap-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold">
                <ArrowDownToLine className="size-3.5 text-primary" />
                接收上游输入（Inputs）
              </div>
              {node.type === "result_merge" && !readOnly && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1 px-2 text-[11px]"
                  onClick={() => {
                    patchNode((prev) => {
                      const existingKeys = Object.keys(prev.inputs).filter((k) =>
                        k.startsWith("boxes_")
                      )
                      const nextKey = `boxes_${existingKeys.length + 1}`
                      return {
                        ...prev,
                        inputs: { ...prev.inputs, [nextKey]: { mode: "none" } },
                      }
                    })
                  }}
                >
                  <Plus className="size-3" />
                  新增输入路
                </Button>
              )}
            </div>

            {node.type === "result_merge" ? (
              <div className="grid gap-2.5">
                {Object.keys(node.inputs)
                  .filter((k) => k.startsWith("boxes_"))
                  .sort()
                  .map((slotKey, idx) => (
                    <div
                      key={slotKey}
                      className="grid gap-1.5 rounded-lg border bg-muted/20 p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <span className="text-xs font-medium">
                            检测框路 {idx + 1}
                          </span>
                          <PortTypeBadge type="boxes" />
                          {idx < 2 && (
                            <Badge variant="secondary" className="h-4 px-1 text-[9px]">
                              必选
                            </Badge>
                          )}
                        </div>
                        {!readOnly && idx >= 2 && (
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            className="size-6 text-muted-foreground hover:text-destructive"
                            onClick={() => {
                              patchNode((prev) => {
                                const nextInputs = { ...prev.inputs }
                                delete nextInputs[slotKey]
                                return { ...prev, inputs: nextInputs }
                              })
                            }}
                          >
                            <Trash2 className="size-3" />
                          </Button>
                        )}
                      </div>
                      {renderUpstreamSelect(
                        node.inputs[slotKey],
                        "boxes",
                        false,
                        (b) => setInputBinding(slotKey, b)
                      )}
                    </div>
                  ))}
              </div>
            ) : (
              <div className="grid gap-2.5">
                {spec.inputs.map((inp) => {
                  const allowStatic =
                    inp.type === "text" ||
                    inp.type === "number" ||
                    inp.type === "boolean"
                  return (
                    <div
                      key={inp.key}
                      className="grid gap-1.5 rounded-lg border bg-muted/20 p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <span className="text-xs font-medium">{inp.label}</span>
                          <PortTypeBadge type={inp.type} />
                        </div>
                        <Badge
                          variant={inp.required ? "secondary" : "outline"}
                          className="h-4 px-1.5 text-[9px]"
                        >
                          {inp.required ? "必填" : "可选"}
                        </Badge>
                      </div>
                      {inp.description && (
                        <p className="text-[11px] text-muted-foreground">
                          {inp.description}
                        </p>
                      )}
                      {renderUpstreamSelect(
                        node.inputs?.[inp.key],
                        inp.type,
                        allowStatic,
                        (b) => setInputBinding(inp.key, b)
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        )}

        {/* ========== NODE PARAMETERS ========== */}
        {node.type !== "start" && node.type !== "end" && (
          <>
            <Separator />
            <div className="grid gap-3">
              <div className="flex items-center gap-1.5 text-xs font-semibold">
                <Settings2 className="size-3.5 text-primary" />
                节点参数配置
              </div>

              {/* 6 AI Prelabel models reuse ModelParamsEditor */}
              {isPrelabelModelType(node.type) && (
                <div className={cn(readOnly && "pointer-events-none opacity-80")}>
                  <ModelParamsEditor
                    model={node.type}
                    params={node.params ?? {}}
                    vlmPresets={vlmPresets}
                    onChange={(nextParams) => {
                      patchNode((prev) => {
                        const nextBinding = { ...(prev.binding ?? { mode: "auto" }) }
                        if (prev.type === "vlm") {
                          const pid = nextParams.preset_id
                          if (typeof pid === "number" && pid > 0) {
                            nextBinding.mode = "vlm_preset"
                            nextBinding.vlm_preset_id = pid
                          } else {
                            nextBinding.mode = "auto"
                            nextBinding.vlm_preset_id = null
                          }
                        }
                        return {
                          ...prev,
                          params: nextParams,
                          binding: nextBinding,
                        }
                      })
                    }}
                  />
                </div>
              )}

              {/* YOLO Warehouse Model Parameters */}
              {node.type === "yolo" && (
                <div className="grid gap-3">
                  <div className="grid gap-1.5 rounded-lg border bg-indigo-500/5 p-2.5">
                    <Label className="flex items-center gap-1.5 text-xs">
                      <Boxes className="size-3.5 text-indigo-600" />
                      绑定模型仓库权重（可选）
                    </Label>
                    <Select
                      disabled={readOnly}
                      value={
                        node.binding?.warehouse_model_id
                          ? String(node.binding.warehouse_model_id)
                          : AUTO_SENTINEL
                      }
                      onValueChange={(v) => {
                        if (v === AUTO_SENTINEL) {
                          setBinding({
                            mode: "auto",
                            warehouse_model_id: null,
                            warehouse_project_id: null,
                            warehouse_model_name: "",
                            warehouse_model_task: "",
                          })
                          return
                        }
                        const m = warehouseModels.find(
                          (item) => String(item.id) === v
                        )
                        if (m) {
                          setBinding({
                            mode: "warehouse_model",
                            warehouse_model_id: m.id,
                            warehouse_project_id: m.project.id,
                            warehouse_model_name: `${m.project.name} v${m.version} (${m.yolo_version})`,
                            warehouse_model_task: m.task || m.info?.task || "",
                          })
                          // Automatically toggle masks output for segment models.
                          if ((m.task || m.info?.task) === "segment") {
                            patchNode((prev) => ({
                              ...prev,
                              outputs: prev.outputs.map((o) =>
                                o.key === "masks" ? { ...o, enabled: true } : o
                              ),
                            }))
                          }
                        }
                      }}
                    >
                      <SelectTrigger className="h-8 text-xs">
                        <SelectValue placeholder="运行时再选择仓库模型" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value={AUTO_SENTINEL}>
                          运行时选择（不固定模型版本）
                        </SelectItem>
                        {warehouseModels.map((m) => (
                          <SelectItem key={m.id} value={String(m.id)}>
                            {m.project.name} v{m.version} · {m.yolo_version} ·{" "}
                            {m.task || "detect"}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    {node.binding?.warehouse_model_id && (() => {
                      const matched = warehouseModels.find(
                        (m) => m.id === node.binding?.warehouse_model_id
                      )
                      return matched ? (
                        <div className="flex flex-wrap items-center gap-1 pt-1 text-[10px] text-muted-foreground">
                          <Badge variant="outline" className="h-4 px-1 text-[9px]">
                            任务：{matched.task || "detect"}
                          </Badge>
                          {matched.info?.class_names?.length > 0 && (
                            <span className="truncate">
                              类别：{matched.info.class_names.slice(0, 6).join("、")}
                              {matched.info.class_names.length > 6 ? "…" : ""}
                            </span>
                          )}
                        </div>
                      ) : null
                    })()}
                  </div>

                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="grid gap-1">
                      <Label className="text-xs">置信度阈值 (conf)</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="0.05"
                        min="0.01"
                        max="0.99"
                        className="h-8 text-xs"
                        value={Number(node.params?.conf ?? 0.25)}
                        onChange={(e) =>
                          setParam("conf", parseFloat(e.target.value) || 0.25)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">NMS IoU 阈值</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="0.05"
                        min="0.05"
                        max="0.95"
                        className="h-8 text-xs"
                        value={Number(node.params?.iou ?? 0.45)}
                        onChange={(e) =>
                          setParam("iou", parseFloat(e.target.value) || 0.45)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">推理尺寸 (imgsz)</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="32"
                        min="128"
                        max="2048"
                        className="h-8 text-xs"
                        value={Number(node.params?.imgsz ?? 640)}
                        onChange={(e) =>
                          setParam("imgsz", parseInt(e.target.value, 10) || 640)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">最大检出数 (max_det)</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        min="1"
                        max="1000"
                        className="h-8 text-xs"
                        value={Number(node.params?.max_det ?? 100)}
                        onChange={(e) =>
                          setParam("max_det", parseInt(e.target.value, 10) || 100)
                        }
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Box Filter Parameters */}
              {node.type === "box_filter" && (
                <div className="grid gap-3">
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="grid gap-1">
                      <Label className="text-xs">最低置信度</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="0.05"
                        min="0"
                        max="1"
                        className="h-8 text-xs"
                        value={Number(node.params?.min_score ?? 0.3)}
                        onChange={(e) =>
                          setParam("min_score", parseFloat(e.target.value) || 0)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">最高置信度</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="0.05"
                        min="0"
                        max="1"
                        className="h-8 text-xs"
                        value={Number(node.params?.max_score ?? 1.0)}
                        onChange={(e) =>
                          setParam("max_score", parseFloat(e.target.value) || 1)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">最小框面积 (px²)</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        min="0"
                        className="h-8 text-xs"
                        value={Number(node.params?.min_area ?? 0)}
                        onChange={(e) =>
                          setParam("min_area", parseInt(e.target.value, 10) || 0)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">最大保留框数</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        min="1"
                        max="500"
                        className="h-8 text-xs"
                        value={Number(node.params?.max_boxes ?? 50)}
                        onChange={(e) =>
                          setParam("max_boxes", parseInt(e.target.value, 10) || 50)
                        }
                      />
                    </div>
                  </div>
                  <div className="grid gap-1">
                    <Label className="text-xs">仅保留类别（逗号分隔，留空不限）</Label>
                    <Input
                      disabled={readOnly}
                      className="h-8 text-xs"
                      value={
                        Array.isArray(node.params?.include_labels)
                          ? (node.params.include_labels as string[]).join(", ")
                          : ""
                      }
                      onChange={(e) =>
                        setParam(
                          "include_labels",
                          e.target.value
                            .split(",")
                            .map((s) => s.trim())
                            .filter(Boolean)
                        )
                      }
                      placeholder="scratch, crack, dent"
                    />
                  </div>
                  <div className="grid gap-1">
                    <Label className="text-xs">排除类别（逗号分隔）</Label>
                    <Input
                      disabled={readOnly}
                      className="h-8 text-xs"
                      value={
                        Array.isArray(node.params?.exclude_labels)
                          ? (node.params.exclude_labels as string[]).join(", ")
                          : ""
                      }
                      onChange={(e) =>
                        setParam(
                          "exclude_labels",
                          e.target.value
                            .split(",")
                            .map((s) => s.trim())
                            .filter(Boolean)
                        )
                      }
                      placeholder="reflection, dust"
                    />
                  </div>
                  <div className="flex items-center justify-between rounded-md border px-3 py-2">
                    <Label className="text-xs font-normal">
                      自动剔除 VLM 标记为拒绝的框
                    </Label>
                    <Switch
                      size="sm"
                      disabled={readOnly}
                      checked={Boolean(node.params?.drop_rejected ?? true)}
                      onCheckedChange={(v) => setParam("drop_rejected", v)}
                    />
                  </div>
                </div>
              )}

              {/* Result Merge Parameters */}
              {node.type === "result_merge" && (
                <div className="grid gap-3">
                  <div className="grid gap-1.5">
                    <Label className="text-xs">融合策略</Label>
                    <Select
                      disabled={readOnly}
                      value={String(node.params?.strategy ?? "nms")}
                      onValueChange={(v) => setParam("strategy", v)}
                    >
                      <SelectTrigger className="h-8 text-xs">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="nms">NMS 非极大值抑制去重（推荐）</SelectItem>
                        <SelectItem value="wbf">WBF 加权框融合</SelectItem>
                        <SelectItem value="concat">直接拼接保留全部框</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="grid gap-1">
                      <Label className="text-xs">合并 IoU 阈值</Label>
                      <Input
                        disabled={readOnly}
                        type="number"
                        step="0.05"
                        min="0.1"
                        max="0.95"
                        className="h-8 text-xs"
                        value={Number(node.params?.iou_threshold ?? 0.5)}
                        onChange={(e) =>
                          setParam("iou_threshold", parseFloat(e.target.value) || 0.5)
                        }
                      />
                    </div>
                    <div className="grid gap-1">
                      <Label className="text-xs">重框类别冲突处理</Label>
                      <Select
                        disabled={readOnly}
                        value={String(node.params?.label_conflict ?? "highest_score")}
                        onValueChange={(v) => setParam("label_conflict", v)}
                      >
                        <SelectTrigger className="h-8 text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="highest_score">取高置信度类别</SelectItem>
                          <SelectItem value="keep_all">按类分别 NMS</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                </div>
              )}

              {/* IF/ELSE Condition Builder */}
              {node.type === "if_else" && (() => {
                const conds = (
                  Array.isArray(node.params?.conditions)
                    ? node.params.conditions
                    : []
                ) as ConditionRule[]
                const updateConds = (next: ConditionRule[]) =>
                  setParam("conditions", next)

                return (
                  <div className="grid gap-3">
                    <div className="flex items-center justify-between gap-2">
                      <Label className="text-xs">多条件逻辑组合</Label>
                      <Select
                        disabled={readOnly}
                        value={String(node.params?.logical_operator ?? "and")}
                        onValueChange={(v) => setParam("logical_operator", v)}
                      >
                        <SelectTrigger className="h-7 w-36 text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="and">全部满足 (AND)</SelectItem>
                          <SelectItem value="or">任一满足 (OR)</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div className="grid gap-2">
                      {conds.map((c, idx) => {
                        const opMeta = CONDITION_OPERATORS.find(
                          (op) => op.value === c.operator
                        )
                        return (
                          <div
                            key={c.id || idx}
                            className="grid gap-2 rounded-lg border bg-muted/20 p-2.5"
                          >
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-medium">
                                条件 {idx + 1}
                              </span>
                              {!readOnly && conds.length > 1 && (
                                <Button
                                  type="button"
                                  variant="ghost"
                                  size="icon"
                                  className="size-6 text-muted-foreground hover:text-destructive"
                                  onClick={() =>
                                    updateConds(conds.filter((_, i) => i !== idx))
                                  }
                                >
                                  <Trash2 className="size-3" />
                                </Button>
                              )}
                            </div>

                            {renderUpstreamSelect(
                              c.source_node_id && c.source_output
                                ? {
                                    mode: "ref",
                                    source_node_id: c.source_node_id,
                                    source_output: c.source_output,
                                  }
                                : { mode: "none" },
                              undefined,
                              false,
                              (b) => {
                                updateConds(
                                  conds.map((item, i) =>
                                    i === idx
                                      ? {
                                          ...item,
                                          source_node_id: b.source_node_id ?? "",
                                          source_output: b.source_output ?? "",
                                        }
                                      : item
                                  )
                                )
                              }
                            )}

                            <div className="grid grid-cols-2 gap-1.5">
                              <Select
                                disabled={readOnly}
                                value={c.operator || "gt"}
                                onValueChange={(op) =>
                                  updateConds(
                                    conds.map((item, i) =>
                                      i === idx ? { ...item, operator: op } : item
                                    )
                                  )
                                }
                              >
                                <SelectTrigger className="h-8 text-xs">
                                  <SelectValue />
                                </SelectTrigger>
                                <SelectContent>
                                  {CONDITION_OPERATORS.map((op) => (
                                    <SelectItem key={op.value} value={op.value}>
                                      {op.label}
                                    </SelectItem>
                                  ))}
                                </SelectContent>
                              </Select>

                              {opMeta?.needsValue !== false && (
                                <Input
                                  disabled={readOnly}
                                  className="h-8 text-xs"
                                  value={c.value ?? ""}
                                  placeholder="比较值（如 0.5）"
                                  onChange={(e) =>
                                    updateConds(
                                      conds.map((item, i) =>
                                        i === idx
                                          ? { ...item, value: e.target.value }
                                          : item
                                      )
                                    )
                                  }
                                />
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>

                    {!readOnly && (
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="h-7 gap-1 text-xs"
                        onClick={() =>
                          updateConds([
                            ...conds,
                            {
                              id: `cond_${Date.now().toString(36)}`,
                              source_node_id: "",
                              source_output: "",
                              operator: "gt",
                              value: "0",
                            },
                          ])
                        }
                      >
                        <Plus className="size-3.5" />
                        添加条件规则
                      </Button>
                    )}
                  </div>
                )
              })()}
            </div>

            <Separator />

            {/* ========== OUTPUTS TOGGLE SECTION ========== */}
            <div className="grid gap-2.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold">
                <ArrowUpFromLine className="size-3.5 text-emerald-600" />
                节点输出产物（Outputs）
              </div>
              <p className="text-[11px] text-muted-foreground">
                勾选本节点向下游暴露的输出字段；关闭后下游节点将不可引用该字段。
              </p>
              <div className="grid gap-1.5">
                {node.outputs.map((outField, idx) => (
                  <div
                    key={outField.key}
                    className="flex items-center justify-between gap-2 rounded-lg border bg-muted/20 px-2.5 py-2"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-medium">
                          {outField.label || outField.key}
                        </span>
                        <PortTypeBadge type={outField.type} />
                      </div>
                      <code className="mt-0.5 block truncate text-[10px] text-muted-foreground">
                        {`{{${node.title || node.id}.${outField.key}}}`}
                      </code>
                    </div>
                    <Switch
                      size="sm"
                      disabled={readOnly}
                      checked={outField.enabled}
                      onCheckedChange={(checked) => {
                        patchNode((prev) => ({
                          ...prev,
                          outputs: prev.outputs.map((o, i) =>
                            i === idx ? { ...o, enabled: checked } : o
                          ),
                        }))
                      }}
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* ========== OPTIONAL RUNTIME BINDING FOR LOCAL AI MODELS ========== */}
            {spec.is_prelabel_model && spec.is_local_model && (
              <>
                <Separator />
                <div className="grid gap-2.5">
                  <div className="flex items-center gap-1.5 text-xs font-semibold">
                    <Radio className="size-3.5 text-emerald-600" />
                    运行时算力 / 服务绑定（可选）
                  </div>
                  <p className="text-[11px] text-muted-foreground">
                    默认「自动调度」：执行时自动复用兼容在线服务或排队分发至空闲算力节点；也可按需固定实例。
                  </p>
                  <Select
                    disabled={readOnly}
                    value={node.binding?.mode ?? "auto"}
                    onValueChange={(mode) => {
                      if (mode === "auto") {
                        setBinding({
                          mode: "auto",
                          service_id: null,
                          node_id: null,
                          device: "",
                        })
                      } else if (mode === "service") {
                        setBinding({
                          mode: "service",
                          node_id: null,
                          device: "",
                        })
                      } else if (mode === "node") {
                        setBinding({
                          mode: "node",
                          service_id: null,
                        })
                      }
                    }}
                  >
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="auto">
                        自动调度 / 优先复用在线服务（推荐）
                      </SelectItem>
                      <SelectItem value="service">
                        固定到已部署的模型在线服务 ({matchingServices.length})
                      </SelectItem>
                      <SelectItem value="node">
                        指定算力节点与 GPU 设备 ({onlineNodes.length} 在线)
                      </SelectItem>
                    </SelectContent>
                  </Select>

                  {node.binding?.mode === "service" && (
                    <Select
                      disabled={readOnly}
                      value={
                        node.binding?.service_id
                          ? String(node.binding.service_id)
                          : AUTO_SENTINEL
                      }
                      onValueChange={(v) =>
                        setBinding({
                          mode: "service",
                          service_id: v === AUTO_SENTINEL ? null : Number(v),
                        })
                      }
                    >
                      <SelectTrigger className="h-8 text-xs">
                        <SelectValue placeholder="选择常驻模型在线服务…" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value={AUTO_SENTINEL}>未指定</SelectItem>
                        {matchingServices.map((s) => (
                          <SelectItem key={s.id} value={String(s.id)}>
                            {s.name} ({s.node_name} · {s.device} ·{" "}
                            {s.status === "running" ? "运行中" : s.status})
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  )}

                  {node.binding?.mode === "node" && (
                    <div className="grid grid-cols-2 gap-2">
                      <Select
                        disabled={readOnly}
                        value={
                          node.binding?.node_id
                            ? String(node.binding.node_id)
                            : AUTO_SENTINEL
                        }
                        onValueChange={(v) =>
                          setBinding({
                            mode: "node",
                            node_id: v === AUTO_SENTINEL ? null : Number(v),
                            device: "",
                          })
                        }
                      >
                        <SelectTrigger className="h-8 text-xs">
                          <SelectValue placeholder="选择节点…" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value={AUTO_SENTINEL}>任意在线节点</SelectItem>
                          {onlineNodes.map((n) => (
                            <SelectItem key={n.id} value={String(n.id)}>
                              {n.name}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>

                      <Select
                        disabled={readOnly}
                        value={node.binding?.device || AUTO_SENTINEL}
                        onValueChange={(v) =>
                          setBinding({
                            mode: "node",
                            device: v === AUTO_SENTINEL ? "" : v,
                          })
                        }
                      >
                        <SelectTrigger className="h-8 text-xs">
                          <SelectValue placeholder="自动选卡" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value={AUTO_SENTINEL}>自动选择设备</SelectItem>
                          {(selectedServeNode?.gpus ?? []).map((g) => (
                            <SelectItem key={g.index} value={`cuda:${g.index}`}>
                              <span className="inline-flex items-center gap-1">
                                <Cpu className="size-3" />
                                cuda:{g.index} ({g.name})
                              </span>
                            </SelectItem>
                          ))}
                          <SelectItem value="cpu">cpu</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                </div>
              </>
            )}
          </>
        )}
      </div>
    </aside>
  )
}
