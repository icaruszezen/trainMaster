import type { PrelabelStepModelKey } from "@/features/prelabel/api"
import {
  modelProducesHeatmaps,
  modelProducesMasks,
  stepNeedsInputBoxes,
  stepNeedsOKSamples,
} from "@/features/prelabel/preset-helpers"
import {
  compareMultiInputKeys,
  conditionOperatorNeedsValue,
  defaultOperatorForPortType,
  findNodeSpec,
  getNodeSpec,
  isBooleanConditionOperator,
  isNumericConditionOperator,
  isPrimitivePortType,
  nextMultiInputKey,
  normalizeDeviceSpecifier,
  PORT_TYPE_MAP,
  VALID_PORT_TYPES,
} from "@/features/pipelines/catalog"
import {
  isPrelabelModelType,
  type ConditionRule,
  type InputBinding,
  type NodeOutputField,
  type NodePosition,
  type NodeSpec,
  type PipelineEdge,
  type PipelineGraph,
  type PipelineNode,
  type PipelineNodeType,
  type PipelinePortType,
  type PortSpec,
  type PrelabelCompilation,
  type ValidationIssue,
  type ValidationResult,
} from "@/features/pipelines/types"

const VALID_OPERATORS = new Set([
  "gt",
  "gte",
  "lt",
  "lte",
  "eq",
  "neq",
  "contains",
  "is_empty",
  "not_empty",
  "is_true",
  "is_false",
])

export type UpstreamVariableOption = {
  nodeId: string
  nodeTitle: string
  nodeType: PipelineNodeType
  outputKey: string
  outputLabel: string
  portType: PipelinePortType
  distance: number
}

export function cloneGraph(graph: PipelineGraph): PipelineGraph {
  return JSON.parse(JSON.stringify(graph)) as PipelineGraph
}

export function nextNodeId(
  type: PipelineNodeType,
  existingNodes: PipelineNode[]
): string {
  const existing = new Set(existingNodes.map((n) => n.id))
  for (let i = 1; i < 1000; i++) {
    const cand = `${type}_${i}`
    if (!existing.has(cand)) return cand
  }
  return `${type}_${Date.now()}`
}

export function createNode(
  type: PipelineNodeType,
  position: NodePosition,
  existingNodes: PipelineNode[],
  catalog?: NodeSpec[]
): PipelineNode {
  const spec = getNodeSpec(type, catalog)
  const id = nextNodeId(type, existingNodes)
  const sameCount = existingNodes.filter((n) => n.type === type).length
  const title =
    type === "start"
      ? "开始（输入）"
      : type === "end"
        ? sameCount === 0
          ? "结束（输出）"
          : `结束（分支 ${sameCount + 1}）`
        : sameCount === 0
          ? spec.short_name
          : `${spec.short_name} ${sameCount + 1}`

  const outputs: NodeOutputField[] = spec.outputs.map((ps) => ({
    key: ps.key,
    label: ps.label,
    type: ps.type,
    enabled: Boolean(ps.default_enabled),
    builtin: type !== "end",
    required: ps.required,
    description: ps.description,
  }))

  const inputs: Record<string, InputBinding> = {}
  if (type === "result_merge") {
    inputs.boxes_1 = { mode: "none" }
    inputs.boxes_2 = { mode: "none" }
  } else if (type === "end") {
    for (const o of outputs) {
      inputs[o.key] = { mode: "none" }
    }
  } else {
    for (const inp of spec.inputs) {
      inputs[inp.key] = { mode: "none" }
    }
  }

  return {
    id,
    type,
    title,
    description: "",
    position: {
      x: Math.round(position.x),
      y: Math.round(position.y),
    },
    inputs,
    outputs,
    params: JSON.parse(JSON.stringify(spec.default_params ?? {})) as Record<
      string,
      unknown
    >,
    binding: { mode: "auto" },
  }
}

export function createBlankGraph(catalog?: NodeSpec[]): PipelineGraph {
  const start = createNode("start", { x: 80, y: 200 }, [], catalog)
  const end = createNode("end", { x: 760, y: 200 }, [start], catalog)
  return {
    version: 1,
    nodes: [start, end],
    edges: [],
  }
}

export function buildAncestorDistances(
  graph: PipelineGraph,
  nodeId: string
): Map<string, number> {
  const inEdges = new Map<string, PipelineEdge[]>()
  for (const e of graph.edges) {
    const arr = inEdges.get(e.target) ?? []
    arr.push(e)
    inEdges.set(e.target, arr)
  }
  const dist = new Map<string, number>()
  const queue: { id: string; d: number }[] = [{ id: nodeId, d: 0 }]
  while (queue.length > 0) {
    const cur = queue.shift()!
    for (const e of inEdges.get(cur.id) ?? []) {
      const nextD = cur.d + 1
      const prev = dist.get(e.source)
      if (prev === undefined || nextD < prev) {
        dist.set(e.source, nextD)
        queue.push({ id: e.source, d: nextD })
      }
    }
  }
  return dist
}

export function getAvailableUpstreamVars(
  graph: PipelineGraph,
  nodeId: string,
  filterType?: PipelinePortType
): UpstreamVariableOption[] {
  const distances = buildAncestorDistances(graph, nodeId)
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]))
  const options: UpstreamVariableOption[] = []

  for (const [ancId, distance] of distances.entries()) {
    const anc = nodeMap.get(ancId)
    if (!anc) continue
    for (const o of anc.outputs) {
      if (!o.enabled || !o.key) continue
      if (filterType && o.type !== filterType) continue
      options.push({
        nodeId: anc.id,
        nodeTitle: anc.title || anc.id,
        nodeType: anc.type,
        outputKey: o.key,
        outputLabel: o.label || o.key,
        portType: o.type,
        distance,
      })
    }
  }

  options.sort((a, b) => {
    // Immediate upstream first, then start node / closer ancestors.
    if (a.distance !== b.distance) return a.distance - b.distance
    if (a.nodeType === "start" && b.nodeType !== "start") return -1
    if (b.nodeType === "start" && a.nodeType !== "start") return 1
    return a.nodeTitle.localeCompare(b.nodeTitle)
  })
  return options
}

/**
 * Adds a directed edge and smartly auto-binds any compatible unbound inputs on the
 * target node (preferring direct source outputs first, then start node standard inputs).
 */
export function connectNodesWithAutoBind(
  graph: PipelineGraph,
  sourceId: string,
  sourceHandle: string,
  targetId: string,
  catalog?: NodeSpec[]
): { graph: PipelineGraph; edgeId: string; boundSlots: string[]; error?: string } {
  const next = cloneGraph(graph)
  const src = next.nodes.find((n) => n.id === sourceId)
  const dst = next.nodes.find((n) => n.id === targetId)
  if (!src || !dst) {
    return { graph, edgeId: "", boundSlots: [], error: "找不到连线节点" }
  }
  if (sourceId === targetId) {
    return { graph, edgeId: "", boundSlots: [], error: "不能将节点连接到自身" }
  }
  if (src.type === "end") {
    return { graph, edgeId: "", boundSlots: [], error: "结束节点不能再连接下游" }
  }
  if (dst.type === "start") {
    return { graph, edgeId: "", boundSlots: [], error: "不能连入开始节点" }
  }
  const normalizedHandle =
    src.type === "if_else"
      ? sourceHandle === "false"
        ? "false"
        : "true"
      : "out"
  const exists = next.edges.some(
    (e) =>
      e.source === sourceId &&
      e.source_handle === normalizedHandle &&
      e.target === targetId
  )
  if (exists) {
    return { graph, edgeId: "", boundSlots: [], error: "已存在相同连线" }
  }

  // Prevent immediate cycle creation when connecting.
  const srcAncestors = buildAncestorDistances(next, sourceId)
  if (srcAncestors.has(targetId)) {
    return {
      graph,
      edgeId: "",
      boundSlots: [],
      error: "该连线会导致循环依赖（DAG 不允许回环）",
    }
  }

  const edgeId = `e_${sourceId}_${normalizedHandle}_${targetId}_${Date.now().toString(36)}`
  next.edges.push({
    id: edgeId,
    source: sourceId,
    source_handle: normalizedHandle,
    target: targetId,
    target_handle: "in",
  })

  const boundSlots: string[] = []
  const dstSpec = getNodeSpec(dst.type, catalog)

  // Ensure start node auto-enables ok_samples when connecting an OK-requiring anomaly model.
  const startNode = next.nodes.find((n) => n.type === "start")
  if (
    startNode &&
    isPrelabelModelType(dst.type) &&
    stepNeedsOKSamples(dst.type, dst.params) &&
    buildAncestorDistances(next, dst.id).has(startNode.id)
  ) {
    const okField = startNode.outputs.find((o) => o.key === "ok_samples")
    if (okField && !okField.enabled) {
      okField.enabled = true
    }
  }

  const refreshedAvail = getAvailableUpstreamVars(next, dst.id)
  const pickRefreshed = (
    portType: PipelinePortType,
    preferredKeys: string[]
  ): UpstreamVariableOption | undefined => {
    // 1. Direct source node with preferred key
    for (const pk of preferredKeys) {
      const m = refreshedAvail.find(
        (v) =>
          v.nodeId === sourceId &&
          v.portType === portType &&
          v.outputKey === pk
      )
      if (m) return m
    }
    // 2. Direct source node any matching type
    const directAny = refreshedAvail.find(
      (v) => v.nodeId === sourceId && v.portType === portType
    )
    if (directAny) return directAny
    // 3. Any upstream with preferred key (e.g. start.image / start.ok_samples)
    for (const pk of preferredKeys) {
      const m = refreshedAvail.find(
        (v) => v.portType === portType && v.outputKey === pk
      )
      if (m) return m
    }
    // 4. Nearest upstream of matching type
    return refreshedAvail.find((v) => v.portType === portType)
  }

  if (dst.type === "result_merge") {
    const boxVar = pickRefreshed("boxes", ["boxes"])
    if (boxVar) {
      const alreadyBound = Object.values(dst.inputs).some(
        (b) =>
          b.mode === "ref" &&
          b.source_node_id === boxVar.nodeId &&
          b.source_output === boxVar.outputKey
      )
      if (!alreadyBound) {
        const keys = Object.keys(dst.inputs)
          .filter((k) => k.startsWith("boxes_"))
          .sort((a, b) => compareMultiInputKeys(a, b, "boxes_"))
        const emptySlot = keys.find(
          (k) =>
            dst.inputs[k]?.mode !== "ref" ||
            !dst.inputs[k]?.source_node_id ||
            !dst.inputs[k]?.source_output
        )
        const targetKey = emptySlot ?? nextMultiInputKey(keys, "boxes_")
        dst.inputs[targetKey] = {
          mode: "ref",
          source_node_id: boxVar.nodeId,
          source_output: boxVar.outputKey,
        }
        boundSlots.push(targetKey)
      }
    }
  } else if (dst.type === "end") {
    for (const out of dst.outputs) {
      if (!out.enabled) continue
      const cur = dst.inputs[out.key]
      if (cur && cur.mode === "ref" && cur.source_node_id && cur.source_output) continue
      const candidate = pickRefreshed(out.type, [out.key, "boxes", "masks", "heatmap", "verdicts"])
      if (candidate) {
        dst.inputs[out.key] = {
          mode: "ref",
          source_node_id: candidate.nodeId,
          source_output: candidate.outputKey,
        }
        boundSlots.push(out.label || out.key)
      }
    }
  } else if (dst.type === "if_else") {
    const conds = (
      Array.isArray(dst.params.conditions) ? dst.params.conditions : []
    ) as ConditionRule[]
    if (conds.length > 0 && !conds[0].source_node_id) {
      const pref =
        pickRefreshed("number", ["max_score", "box_count"]) ??
        pickRefreshed("boxes", ["boxes"]) ??
        refreshedAvail.find((v) => v.nodeId === sourceId)
      if (pref) {
        const defaults = defaultOperatorForPortType(pref.portType)
        conds[0] = {
          ...conds[0],
          source_node_id: pref.nodeId,
          source_output: pref.outputKey,
          operator: defaults.operator,
          value: defaults.value,
        }
        dst.params.conditions = conds
        boundSlots.push("条件变量")
      }
    }
  } else {
    for (const inp of dstSpec.inputs) {
      const cur = dst.inputs[inp.key]
      if (
        cur &&
        ((cur.mode === "ref" && cur.source_node_id && cur.source_output) ||
          cur.mode === "static")
      ) {
        continue
      }
      // Only auto-bind optional inputs if the direct source provides a matching key,
      // or always auto-bind required inputs from any reachable upstream.
      const preferredKeys =
        inp.key === "image"
          ? ["image"]
          : inp.key === "ok_samples"
            ? ["ok_samples"]
            : inp.key === "ok_reference"
              ? ["ok_reference"]
              : inp.key === "boxes"
                ? ["boxes", "input_boxes"]
                : [inp.key]

      const candidate = inp.required
        ? pickRefreshed(inp.type, preferredKeys)
        : refreshedAvail.find(
            (v) =>
              (v.nodeId === sourceId || v.nodeType === "start") &&
              v.portType === inp.type &&
              preferredKeys.includes(v.outputKey)
          )
      if (candidate) {
        dst.inputs[inp.key] = {
          mode: "ref",
          source_node_id: candidate.nodeId,
          source_output: candidate.outputKey,
        }
        boundSlots.push(inp.label)
      }
    }
  }

  return { graph: next, edgeId, boundSlots }
}

/**
 * Summarizes which typed data ports flow along an edge (for crisp edge pill badges).
 */
export function describeEdgeDataFlows(
  graph: PipelineGraph,
  edge: PipelineEdge
): { labels: string[]; types: PipelinePortType[]; branchLabel?: string } {
  const src = graph.nodes.find((n) => n.id === edge.source)
  const dst = graph.nodes.find((n) => n.id === edge.target)
  const branchLabel =
    src?.type === "if_else"
      ? edge.source_handle === "false"
        ? "ELSE"
        : "IF"
      : undefined
  if (!src || !dst) return { labels: [], types: [], branchLabel }

  const outMap = new Map(src.outputs.map((o) => [o.key, o]))
  const labels: string[] = []
  const types: PipelinePortType[] = []

  const pushOutput = (outKey: string) => {
    const out = outMap.get(outKey)
    if (!out || !out.enabled) return
    const typeLabel = PORT_TYPE_MAP[out.type]?.label ?? out.label
    if (!labels.includes(typeLabel)) {
      labels.push(typeLabel)
      types.push(out.type)
    }
  }

  for (const b of Object.values(dst.inputs ?? {})) {
    if (b.mode === "ref" && b.source_node_id === src.id && b.source_output) {
      pushOutput(b.source_output)
    }
  }

  if (dst.type === "if_else" && Array.isArray(dst.params?.conditions)) {
    for (const c of dst.params.conditions as ConditionRule[]) {
      if (c.source_node_id === src.id && c.source_output) {
        pushOutput(c.source_output)
      }
    }
  }

  return { labels, types, branchLabel }
}

export const CANVAS_NODE_WIDTH = 276
export const CANVAS_COL_SPACING = 416
export const CANVAS_ROW_GAP = 64

const NODE_INNER_CONTENT_WIDTH = CANVAS_NODE_WIDTH - 24 // px-3 on both sides

function estimatePillWidth(label: string): number {
  let textW = 0
  for (const ch of label) {
    textW += ch.charCodeAt(0) > 127 ? 10.5 : 6
  }
  // 12px horizontal padding + 6px dot + 4px gap + 2px border
  return Math.min(NODE_INNER_CONTENT_WIDTH, Math.ceil(textW) + 24)
}

function estimateOutputPillRows(outputs: NodeOutputField[]): number {
  if (outputs.length === 0) return 1
  let rows = 1
  let curW = 0
  for (const o of outputs) {
    const w = estimatePillWidth(o.label || o.key)
    if (curW > 0 && curW + 4 + w > NODE_INNER_CONTENT_WIDTH) {
      rows += 1
      curW = w
    } else {
      curW = curW === 0 ? w : curW + 4 + w
    }
  }
  return rows
}

/**
 * Estimates the rendered pixel height of a node card on PipelineCanvas (with a small
 * safety buffer) so auto-layout, fitView, and minimap bounds never overlap or clip tall cards.
 */
export function estimateCanvasNodeHeight(
  node: PipelineNode,
  catalog?: NodeSpec[]
): number {
  const spec = getNodeSpec(node.type, catalog)
  const enabledOutputs = (node.outputs ?? []).filter((o) => o.enabled)

  let inputChipCount = 0
  if (node.type === "end") {
    inputChipCount = enabledOutputs.length
  } else if (node.type === "result_merge") {
    inputChipCount = Object.keys(node.inputs ?? {}).filter((k) =>
      k.startsWith("boxes_")
    ).length
  } else if (node.type !== "start" && node.type !== "if_else") {
    for (const inp of spec.inputs) {
      const b = node.inputs?.[inp.key]
      const hasRef = Boolean(
        b?.mode === "ref" && b.source_node_id && b.source_output
      )
      const hasStatic = Boolean(
        b?.mode === "static" &&
          b.static_value !== undefined &&
          String(b.static_value).trim() !== ""
      )
      const required = isNodeInputRequired(node, inp)
      if (!required && !hasRef && !hasStatic) continue
      inputChipCount += 1
    }
  }

  const sections: number[] = []
  if (node.type === "if_else") {
    sections.push(48)
  }
  if (node.type === "result_merge") {
    sections.push(28)
  }
  if (inputChipCount > 0) {
    sections.push(16 + inputChipCount * 30)
  }
  if (node.type !== "end") {
    const rows = estimateOutputPillRows(enabledOutputs)
    sections.push(16 + rows * 26)
  }

  const bodyContent =
    sections.reduce((acc, h) => acc + h, 0) +
    Math.max(0, sections.length - 1) * 8
  // 2px border + 52px header + 20px body vertical padding + 8px font-metrics buffer
  return 82 + bodyContent
}

/**
 * Layered Sugiyama-style auto-layout that spaces nodes cleanly from left to right
 * using estimated card heights and parent-barycenter vertical alignment.
 */
export function autoLayoutGraph(
  graph: PipelineGraph,
  catalog?: NodeSpec[]
): PipelineGraph {
  const next = cloneGraph(graph)
  if (next.nodes.length === 0) return next

  const nodeMap = new Map<string, PipelineNode>()
  const origIndex = new Map<string, number>()
  const origY = new Map<string, number>()
  const outEdges = new Map<string, PipelineEdge[]>()
  const inEdges = new Map<string, PipelineEdge[]>()
  const inDegree = new Map<string, number>()
  next.nodes.forEach((n, idx) => {
    nodeMap.set(n.id, n)
    origIndex.set(n.id, idx)
    origY.set(n.id, n.position.y)
    outEdges.set(n.id, [])
    inEdges.set(n.id, [])
    inDegree.set(n.id, 0)
  })
  for (const e of next.edges) {
    if (e.source === e.target) continue
    if (!outEdges.has(e.source) || !inDegree.has(e.target)) continue
    outEdges.get(e.source)!.push(e)
    inEdges.get(e.target)!.push(e)
    inDegree.set(e.target, (inDegree.get(e.target) ?? 0) + 1)
  }

  // Assign topological layers.
  const layer = new Map<string, number>()
  const queue: string[] = []
  for (const n of next.nodes) {
    if ((inDegree.get(n.id) ?? 0) === 0) {
      layer.set(n.id, 0)
      queue.push(n.id)
    }
  }
  const visited = new Set<string>()
  while (queue.length > 0) {
    const cur = queue.shift()!
    visited.add(cur)
    const curLayer = layer.get(cur) ?? 0
    for (const e of outEdges.get(cur) ?? []) {
      const nextLayer = Math.max(layer.get(e.target) ?? 0, curLayer + 1)
      layer.set(e.target, nextLayer)
      const deg = (inDegree.get(e.target) ?? 1) - 1
      inDegree.set(e.target, deg)
      if (deg === 0) queue.push(e.target)
    }
  }
  // Keep pseudo-OK VLM review nodes aligned strictly after anomaly modeling branches
  // (e.g. dino_c / cv_c / merge_c -> vlm_a / vlm_b / vlm_c) so auto-layout and
  // save-as-template preserve DINOv2-purified pseudo-OK reference ranking on compile.
  let maxAnomalyLayer = -1
  let maxPseudoOkVlmLayer = -1
  const pseudoOkVlmIds: string[] = []
  for (const n of next.nodes) {
    if (!visited.has(n.id)) continue
    const l = layer.get(n.id) ?? 0
    if (
      n.type === "dinov2" ||
      n.type === "dinov3" ||
      n.type === "anomalib" ||
      n.type === "musc"
    ) {
      maxAnomalyLayer = Math.max(maxAnomalyLayer, l)
    } else if (n.type === "vlm" && Boolean(n.params?.use_pseudo_ok_ref)) {
      pseudoOkVlmIds.push(n.id)
      maxPseudoOkVlmLayer = Math.max(maxPseudoOkVlmLayer, l)
    }
  }
  if (maxAnomalyLayer >= 0 && pseudoOkVlmIds.length > 0) {
    const targetVlmLayer = Math.max(maxAnomalyLayer + 1, maxPseudoOkVlmLayer)
    const propQueue: string[] = []
    for (const id of pseudoOkVlmIds) {
      if ((layer.get(id) ?? 0) < targetVlmLayer) {
        layer.set(id, targetVlmLayer)
        propQueue.push(id)
      }
    }
    while (propQueue.length > 0) {
      const cur = propQueue.shift()!
      const curL = layer.get(cur) ?? 0
      for (const e of outEdges.get(cur) ?? []) {
        if (!visited.has(e.target)) continue
        if ((layer.get(e.target) ?? 0) < curL + 1) {
          layer.set(e.target, curL + 1)
          propQueue.push(e.target)
        }
      }
    }
  }

  // Place any unvisited (cyclic) nodes cleanly at the end.
  let maxLayer = 0
  for (const l of layer.values()) maxLayer = Math.max(maxLayer, l)
  for (const n of next.nodes) {
    if (!visited.has(n.id)) {
      layer.set(n.id, maxLayer + 1)
    }
  }

  // Group by layer and compute per-node estimated heights.
  const columns = new Map<number, PipelineNode[]>()
  const heights = new Map<string, number>()
  for (const n of next.nodes) {
    const col = layer.get(n.id) ?? 0
    const arr = columns.get(col) ?? []
    arr.push(n)
    columns.set(col, arr)
    heights.set(n.id, estimateCanvasNodeHeight(n, catalog))
  }

  const startX = 64
  const minTopY = 56
  const placedCenterY = new Map<string, number>()
  const provisionalTopY = new Map<string, number>()
  const sortedCols = Array.from(columns.keys()).sort((a, b) => a - b)

  for (const colIdx of sortedCols) {
    const colNodes = columns.get(colIdx)!
    const desiredCenter = new Map<string, number>()
    const hasParentAnchor = new Map<string, boolean>()

    for (const n of colNodes) {
      const parentTargets: number[] = []
      for (const e of inEdges.get(n.id) ?? []) {
        const pCenter = placedCenterY.get(e.source)
        if (pCenter === undefined) continue
        const srcNode = nodeMap.get(e.source)
        const handleBias =
          srcNode?.type === "if_else"
            ? e.source_handle === "false"
              ? 40
              : -40
            : 0
        parentTargets.push(pCenter + handleBias)
      }
      if (parentTargets.length > 0) {
        const avg =
          parentTargets.reduce((sum, v) => sum + v, 0) / parentTargets.length
        desiredCenter.set(n.id, avg)
        hasParentAnchor.set(n.id, true)
      } else {
        desiredCenter.set(n.id, 0)
        hasParentAnchor.set(n.id, false)
      }
    }

    colNodes.sort((a, b) => {
      const aHas = hasParentAnchor.get(a.id) ?? false
      const bHas = hasParentAnchor.get(b.id) ?? false
      if (aHas && bHas) {
        const diff =
          (desiredCenter.get(a.id) ?? 0) - (desiredCenter.get(b.id) ?? 0)
        if (Math.abs(diff) > 1) return diff
      }
      const oy = (origY.get(a.id) ?? 0) - (origY.get(b.id) ?? 0)
      if (oy !== 0) return oy
      return (origIndex.get(a.id) ?? 0) - (origIndex.get(b.id) ?? 0)
    })

    // Place nodes around desired vertical anchors while guaranteeing >= CANVAS_ROW_GAP.
    const tops: number[] = []
    for (let i = 0; i < colNodes.length; i++) {
      const n = colNodes[i]
      const h = heights.get(n.id) ?? 180
      let top = (desiredCenter.get(n.id) ?? 0) - h / 2
      if (i > 0) {
        const prevH = heights.get(colNodes[i - 1].id) ?? 180
        top = Math.max(top, tops[i - 1] + prevH + CANVAS_ROW_GAP)
      }
      tops.push(top)
    }

    // Re-center the column block around the midpoint of its desired anchors so symmetric
    // fan-outs (e.g. 5 branches from start) stay balanced around their parent.
    const firstTop = tops[0]
    const lastBottom =
      tops[tops.length - 1] + (heights.get(colNodes[colNodes.length - 1].id) ?? 180)
    const actualMid = (firstTop + lastBottom) / 2
    const desiredMid =
      ((desiredCenter.get(colNodes[0].id) ?? 0) +
        (desiredCenter.get(colNodes[colNodes.length - 1].id) ?? 0)) /
      2
    const delta = desiredMid - actualMid

    for (let i = 0; i < colNodes.length; i++) {
      const n = colNodes[i]
      const h = heights.get(n.id) ?? 180
      const y = tops[i] + delta
      provisionalTopY.set(n.id, y)
      placedCenterY.set(n.id, y + h / 2)
    }
  }

  // Normalize global vertical offset so the top-most card starts cleanly at >= minTopY
  // and snap every card to the 8px canvas grid while strictly preserving >= CANVAS_ROW_GAP.
  let globalMinY = Infinity
  for (const y of provisionalTopY.values()) {
    if (y < globalMinY) globalMinY = y
  }
  const shiftY =
    globalMinY === Infinity ? 200 : Math.max(minTopY - globalMinY, 200)

  for (const colIdx of sortedCols) {
    const colNodes = columns.get(colIdx)!
    const x = Math.round((startX + colIdx * CANVAS_COL_SPACING) / 8) * 8
    let prevBottom = -Infinity
    for (const n of colNodes) {
      const h = heights.get(n.id) ?? 180
      const rawY = (provisionalTopY.get(n.id) ?? 0) + shiftY
      let snappedY = Math.max(minTopY, Math.round(rawY / 8) * 8)
      if (prevBottom !== -Infinity) {
        const minAllowedY = Math.ceil((prevBottom + CANVAS_ROW_GAP) / 8) * 8
        if (snappedY < minAllowedY) snappedY = minAllowedY
      }
      n.position = { x, y: snappedY }
      prevBottom = snappedY + h
    }
  }

  return next
}

/**
 * Full client-side DAG validator & prelabel compiler mirroring backend internal/pipeline/validate.go.
 */
export function validateGraphClient(
  graph: PipelineGraph,
  catalog?: NodeSpec[]
): ValidationResult {
  const errors: ValidationIssue[] = []
  const warnings: ValidationIssue[] = []

  const addErr = (
    code: string,
    message: string,
    extra?: { node_id?: string; edge_id?: string; port_key?: string }
  ) => errors.push({ severity: "error", code, message, ...extra })

  const addWarn = (
    code: string,
    message: string,
    extra?: { node_id?: string; edge_id?: string; port_key?: string }
  ) => warnings.push({ severity: "warning", code, message, ...extra })

  const nodeMap = new Map<string, PipelineNode>()
  const nodeOutputs = new Map<string, Map<string, NodeOutputField>>()
  const startNodes: PipelineNode[] = []
  const endNodes: PipelineNode[] = []

  for (const n of graph.nodes) {
    const id = n.id?.trim() ?? ""
    if (!id) {
      addErr("empty_node_id", "存在缺少 ID 的节点")
      continue
    }
    if (nodeMap.has(id)) {
      addErr("duplicate_node_id", `存在重复的节点 ID：${id}`, {
        node_id: id,
      })
      continue
    }
    if (!findNodeSpec(n.type, catalog)) {
      addErr("unknown_node_type", `节点「${n.title || id}」使用了未知类型：${String(n.type)}`, {
        node_id: id,
      })
    }
    nodeMap.set(id, n)
    if (n.type === "start") startNodes.push(n)
    if (n.type === "end") endNodes.push(n)

    const outMap = new Map<string, NodeOutputField>()
    for (const o of n.outputs ?? []) {
      const key = o.key?.trim() ?? ""
      if (!key) {
        addErr("empty_output_key", `节点「${n.title}」存在未命名的输出字段`, {
          node_id: id,
        })
        continue
      }
      if (outMap.has(key)) {
        addErr(
          "duplicate_output_key",
          `节点「${n.title}」的输出字段名重复：${key}`,
          { node_id: id, port_key: key }
        )
        continue
      }
      if (!VALID_PORT_TYPES.has(o.type)) {
        addErr(
          "invalid_port_type",
          `节点「${n.title}」的输出字段 ${key} 数据类型无效：${String(o.type)}`,
          { node_id: id, port_key: key }
        )
      }
      outMap.set(key, { ...o, key })
    }
    nodeOutputs.set(id, outMap)

    if (n.type === "start") {
      const img = outMap.get("image")
      if (!img || !img.enabled) {
        addErr(
          "start_missing_image",
          "开始节点必须启用「目标图片 (image)」输入槽位",
          { node_id: id, port_key: "image" }
        )
      } else if (img.type !== "image") {
        addErr(
          "start_invalid_image_type",
          "开始节点的「目标图片 (image)」槽位类型必须为图片 (image)",
          { node_id: id, port_key: "image" }
        )
      }
    }
  }

  if (startNodes.length === 0) {
    addErr("missing_start", "流水线必须包含 1 个「开始（输入）」节点")
  } else if (startNodes.length > 1) {
    for (const sn of startNodes.slice(1)) {
      addErr("multiple_starts", "流水线只能包含 1 个「开始（输入）」节点", {
        node_id: sn.id,
      })
    }
  }
  if (endNodes.length === 0) {
    addErr("missing_end", "流水线至少需要包含 1 个「结束（输出）」节点")
  }

  const outEdges = new Map<string, PipelineEdge[]>()
  const inEdges = new Map<string, PipelineEdge[]>()
  const seenEdge = new Set<string>()
  for (const id of nodeMap.keys()) {
    outEdges.set(id, [])
    inEdges.set(id, [])
  }

  for (const e of graph.edges) {
    const src = nodeMap.get(e.source)
    const dst = nodeMap.get(e.target)
    if (!src || !dst) {
      addErr("dangling_edge", "存在指向不存在节点的无效连线", {
        edge_id: e.id,
      })
      continue
    }
    if (e.source === e.target) {
      addErr("self_loop", `节点「${src.title}」不能连接到自身`, {
        node_id: src.id,
        edge_id: e.id,
      })
      continue
    }
    if (src.type === "end") {
      addErr("end_outgoing_edge", `结束节点「${src.title}」不能再连接下游节点`, {
        node_id: src.id,
        edge_id: e.id,
      })
      continue
    }
    if (dst.type === "start") {
      addErr("start_incoming_edge", `开始节点「${dst.title}」不能作为连线目标`, {
        node_id: dst.id,
        edge_id: e.id,
      })
      continue
    }
    const sh =
      e.source_handle?.trim() || (src.type === "if_else" ? "true" : "out")
    const th = e.target_handle?.trim() || "in"
    let handleInvalid = false
    if (src.type === "if_else") {
      if (sh !== "true" && sh !== "false") {
        addErr(
          "invalid_branch_handle",
          `条件分支节点「${src.title}」的连线出口必须是 IF 或 ELSE`,
          { node_id: src.id, edge_id: e.id }
        )
        handleInvalid = true
      }
    } else if (sh !== "out") {
      addErr(
        "invalid_source_handle",
        `节点「${src.title}」的连线出口标识无效：${sh}`,
        { node_id: src.id, edge_id: e.id }
      )
      handleInvalid = true
    }
    if (th !== "in") {
      addErr(
        "invalid_target_handle",
        `节点「${dst.title}」的连线入口标识无效：${th}`,
        { node_id: dst.id, edge_id: e.id }
      )
      handleInvalid = true
    }
    if (handleInvalid) {
      continue
    }
    const sig = `${e.source}|${sh}->${e.target}|${th}`
    if (seenEdge.has(sig)) {
      addWarn(
        "duplicate_edge",
        `节点「${src.title}」到「${dst.title}」存在重复连线`,
        { node_id: src.id, edge_id: e.id }
      )
      continue
    }
    seenEdge.add(sig)
    const normalizedEdge: PipelineEdge = {
      ...e,
      source_handle: sh,
      target_handle: th,
    }
    outEdges.get(e.source)!.push(normalizedEdge)
    inEdges.get(e.target)!.push(normalizedEdge)
  }

  // Kahn topological sort & cycle check.
  const inDeg = new Map<string, number>()
  for (const id of nodeMap.keys()) {
    inDeg.set(id, (inEdges.get(id) ?? []).length)
  }
  const sortByPos = (ids: string[]) =>
    ids.sort((a, b) => {
      const na = nodeMap.get(a)!
      const nb = nodeMap.get(b)!
      return na.position.x - nb.position.x || na.position.y - nb.position.y || a.localeCompare(b)
    })

  const ready = sortByPos(
    Array.from(inDeg.entries())
      .filter(([, d]) => d === 0)
      .map(([id]) => id)
  )
  const topo: string[] = []
  while (ready.length > 0) {
    const cur = ready.shift()!
    topo.push(cur)
    for (const e of outEdges.get(cur) ?? []) {
      const nextDeg = (inDeg.get(e.target) ?? 1) - 1
      inDeg.set(e.target, nextDeg)
      if (nextDeg === 0) {
        ready.push(e.target)
        sortByPos(ready)
      }
    }
  }
  if (topo.length !== nodeMap.size) {
    const cyclicIDs = sortByPos(
      Array.from(inDeg.entries())
        .filter(([, d]) => d > 0)
        .map(([id]) => id)
    )
    for (const id of cyclicIDs) {
      addErr(
        "cycle_detected",
        `流水线存在循环依赖（涉及节点「${nodeMap.get(id)?.title ?? id}」），请移除回环连线`,
        { node_id: id }
      )
    }
  }

  // Ancestors & reachability
  const ancestors = new Map<string, Set<string>>()
  for (const id of nodeMap.keys()) {
    const anc = new Set<string>()
    const q = [id]
    while (q.length > 0) {
      const cur = q.shift()!
      for (const e of inEdges.get(cur) ?? []) {
        if (!anc.has(e.source)) {
          anc.add(e.source)
          q.push(e.source)
        }
      }
    }
    ancestors.set(id, anc)
  }

  const reachableFromStart = new Set<string>()
  if (startNodes.length > 0) {
    const q = [startNodes[0].id]
    reachableFromStart.add(startNodes[0].id)
    while (q.length > 0) {
      const cur = q.shift()!
      for (const e of outEdges.get(cur) ?? []) {
        if (!reachableFromStart.has(e.target)) {
          reachableFromStart.add(e.target)
          q.push(e.target)
        }
      }
    }
  }

  const canReachEnd = new Set<string>()
  if (endNodes.length > 0) {
    const q = endNodes.map((n) => n.id)
    for (const n of endNodes) canReachEnd.add(n.id)
    while (q.length > 0) {
      const cur = q.shift()!
      for (const e of inEdges.get(cur) ?? []) {
        if (!canReachEnd.has(e.source)) {
          canReachEnd.add(e.source)
          q.push(e.source)
        }
      }
    }
  }

  const validateRef = (
    n: PipelineNode,
    portKey: string,
    expectedType: PipelinePortType | "",
    b: InputBinding | undefined,
    required: boolean,
    slotLabel: string
  ): NodeOutputField | null => {
    const binding = b ?? { mode: "none" }
    const mode = binding.mode || "none"
    if (mode === "none") {
      if (required) {
        addErr(
          "missing_required_input",
          `节点「${n.title}」缺少必填输入「${slotLabel}」的来源绑定`,
          { node_id: n.id, port_key: portKey }
        )
      }
      return null
    }
    if (mode === "static") {
      if (n.type === "end" || (expectedType !== "" && !isPrimitivePortType(expectedType))) {
        addErr(
          "static_not_supported",
          `节点「${n.title}」的输入「${slotLabel}」不支持静态值，请绑定上游输出变量`,
          { node_id: n.id, port_key: portKey }
        )
        return null
      }
      const empty =
        binding.static_value === undefined ||
        binding.static_value === null ||
        String(binding.static_value).trim() === ""
      if (required && empty) {
        addErr(
          "empty_static_input",
          `节点「${n.title}」的必填输入「${slotLabel}」静态值为空`,
          { node_id: n.id, port_key: portKey }
        )
      }
      return null
    }
    if (mode !== "ref") {
      addErr(
        "invalid_binding_mode",
        `节点「${n.title}」的输入「${slotLabel}」绑定模式无效：${String(mode)}`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    const srcNodeId = binding.source_node_id?.trim() ?? ""
    const srcOutKey = binding.source_output?.trim() ?? ""
    if (!srcNodeId || !srcOutKey) {
      if (required || srcNodeId !== "" || srcOutKey !== "") {
        addErr(
          "incomplete_input_binding",
          `节点「${n.title}」的输入「${slotLabel}」未完整指定上游节点与输出字段`,
          { node_id: n.id, port_key: portKey }
        )
      }
      return null
    }
    const srcNode = nodeMap.get(srcNodeId)
    if (!srcNode) {
      addErr(
        "missing_source_node",
        `节点「${n.title}」的输入「${slotLabel}」引用了不存在的节点`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    if (!ancestors.get(n.id)?.has(srcNodeId)) {
      addErr(
        "non_upstream_reference",
        `节点「${n.title}」的输入「${slotLabel}」引用了「${srcNode.title}」，但尚未建立上游连线路径`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    const srcOut = nodeOutputs.get(srcNodeId)?.get(srcOutKey)
    if (!srcOut) {
      addErr(
        "missing_source_output",
        `节点「${n.title}」的输入「${slotLabel}」引用了「${srcNode.title}」不存在的输出字段`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    if (!srcOut.enabled) {
      addErr(
        "disabled_source_output",
        `节点「${n.title}」的输入「${slotLabel}」引用的「${srcNode.title}.${srcOut.label}」已关闭`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    if (expectedType && srcOut.type !== expectedType) {
      addErr(
        "type_mismatch",
        `节点「${n.title}」的输入「${slotLabel}」期望 ${expectedType}，但「${srcNode.title}.${srcOut.label}」为 ${srcOut.type}`,
        { node_id: n.id, port_key: portKey }
      )
      return null
    }
    return srcOut
  }

  const seenValidated = new Set<string>()
  for (const n of graph.nodes) {
    const id = n.id?.trim() ?? ""
    if (!id || seenValidated.has(id)) continue
    seenValidated.add(id)

    const spec = findNodeSpec(n.type, catalog)
    if (!spec) continue

    if (n.type !== "start" && startNodes.length > 0 && !reachableFromStart.has(id)) {
      addWarn("unreachable_node", `节点「${n.title}」尚未从「开始」节点连入`, {
        node_id: id,
      })
    }
    if (n.type !== "end" && endNodes.length > 0 && !canReachEnd.has(id)) {
      addWarn("dead_end_node", `节点「${n.title}」尚未连接到任何「结束」节点`, {
        node_id: id,
      })
    }

    if (spec.is_local_model && n.binding?.mode === "node" && n.binding.device?.trim()) {
      if (normalizeDeviceSpecifier(n.binding.device) === null) {
        addErr(
          "invalid_device",
          `节点「${n.title}」指定的运行设备格式无效：${n.binding.device}（请使用 cuda:0、cuda:1 或 cpu）`,
          { node_id: id }
        )
      }
    }

    if (n.type === "start") {
      if ((outEdges.get(id) ?? []).length === 0) {
        addWarn("start_unconnected", "「开始」节点尚未连接下游节点", {
          node_id: id,
        })
      }
    } else if (n.type === "end") {
      let enabledCount = 0
      for (const o of n.outputs ?? []) {
        const key = o.key?.trim() ?? ""
        if (!key || !o.enabled) continue
        enabledCount++
        validateRef(n, key, o.type, n.inputs?.[key], true, o.label || key)
      }
      if (enabledCount === 0) {
        addWarn("end_no_outputs", `结束节点「${n.title}」尚未配置已启用的输出字段`, {
          node_id: id,
        })
      }
    } else if (n.type === "result_merge") {
      const prefix = spec.multi_input_prefix ?? "boxes_"
      const keys = Object.keys(n.inputs ?? {})
        .filter((k) => k.startsWith(prefix))
        .sort((a, b) => compareMultiInputKeys(a, b, prefix))
      let bound = 0
      const boundKeys: string[] = []
      keys.forEach((k, idx) => {
        const b = n.inputs[k]
        if (b?.mode === "ref" && b.source_node_id?.trim() && b.source_output?.trim()) {
          bound++
          boundKeys.push(k)
        }
        validateRef(n, k, "boxes", b, false, `检测框路 ${idx + 1}`)
      })
      const minIn = spec.min_multi_inputs ?? 2
      if (bound < minIn) {
        addErr(
          "merge_too_few_inputs",
          `多路结果合并节点「${n.title}」至少需要绑定 ${minIn} 路检测框输入（当前 ${bound} 路）`,
          { node_id: id, port_key: "boxes_1" }
        )
      }
      const strat = String(n.params?.strategy ?? "mask_union").trim().toLowerCase()
      const validStrats = new Set([
        "mask_union",
        "mask_intersection",
        "union",
        "intersection",
        "nms",
        "wbf",
        "concat",
        "prefer_consensus",
        "triage_merge",
      ])
      if (!validStrats.has(strat)) {
        addErr(
          "merge_invalid_strategy",
          `多路结果合并节点「${n.title}」的融合策略无效：${strat}`,
          { node_id: id }
        )
      }
      if (boundKeys.length > 0) {
        const enabledFlags = parseEnabledMergeBranches(n.params, keys.length)
        const anyActive = keys.some((k, idx) => {
          const b = n.inputs[k]
          return (
            b?.mode === "ref" &&
            b.source_node_id?.trim() &&
            b.source_output?.trim() &&
            enabledFlags[idx] !== false
          )
        })
        if (!anyActive) {
          addErr(
            "merge_all_disabled",
            `多路结果合并节点「${n.title}」至少需要启用 1 路输入分支`,
            { node_id: id, port_key: "boxes_1" }
          )
        }
      }
    } else if (n.type === "if_else") {
      const rawLogic = n.params?.logical_operator
      if (rawLogic !== undefined && rawLogic !== null) {
        const logic = String(rawLogic).trim().toLowerCase()
        if (logic !== "" && logic !== "and" && logic !== "or") {
          addErr(
            "ifelse_invalid_logic",
            `条件分支节点「${n.title}」的逻辑组合方式无效：${logic}（仅支持 and / or）`,
            { node_id: id }
          )
        }
      }
      const conds = (
        Array.isArray(n.params?.conditions) ? n.params.conditions : []
      ) as ConditionRule[]
      if (conds.length === 0) {
        addErr("ifelse_no_conditions", `条件分支节点「${n.title}」至少需要配置 1 条判断条件`, {
          node_id: id,
        })
      }
      conds.forEach((c, idx) => {
        const op = String(c.operator ?? "").trim()
        const opValid = VALID_OPERATORS.has(op)
        if (!opValid) {
          addErr(
            "ifelse_invalid_operator",
            `条件分支节点「${n.title}」第 ${idx + 1} 条规则运算符无效`,
            { node_id: id }
          )
        }
        const srcOut = validateRef(
          n,
          `cond_${idx + 1}`,
          "",
          {
            mode: "ref",
            source_node_id: c.source_node_id,
            source_output: c.source_output,
          },
          true,
          `条件 ${idx + 1} 判断变量`
        )
        if (opValid) {
          const valStr =
            c.value === undefined || c.value === null ? "" : String(c.value).trim()
          if (isNumericConditionOperator(op)) {
            if (srcOut && srcOut.type !== "number") {
              addErr(
                "ifelse_type_mismatch",
                `条件分支节点「${n.title}」第 ${idx + 1} 条规则的数值比较运算符仅适用于数值类型变量`,
                { node_id: id, port_key: `cond_${idx + 1}` }
              )
            }
            if (valStr === "") {
              addErr(
                "ifelse_invalid_value",
                `条件分支节点「${n.title}」第 ${idx + 1} 条规则缺少数值比较目标`,
                { node_id: id, port_key: `cond_${idx + 1}` }
              )
            } else if (!Number.isFinite(Number(valStr))) {
              addErr(
                "ifelse_invalid_value",
                `条件分支节点「${n.title}」第 ${idx + 1} 条规则比较值「${valStr}」不是有效数字`,
                { node_id: id, port_key: `cond_${idx + 1}` }
              )
            }
          } else if (isBooleanConditionOperator(op)) {
            if (srcOut && srcOut.type !== "boolean") {
              addErr(
                "ifelse_type_mismatch",
                `条件分支节点「${n.title}」第 ${idx + 1} 条规则的布尔运算符仅适用于布尔值类型变量`,
                { node_id: id, port_key: `cond_${idx + 1}` }
              )
            }
          } else if (conditionOperatorNeedsValue(op) && valStr === "") {
            addErr(
              "ifelse_empty_value",
              `条件分支节点「${n.title}」第 ${idx + 1} 条规则缺少比较值`,
              { node_id: id, port_key: `cond_${idx + 1}` }
            )
          }
        }
      })
      const outs = outEdges.get(id) ?? []
      const hasTrue = outs.some((e) => e.source_handle === "true")
      const hasFalse = outs.some((e) => e.source_handle === "false")
      if (!hasTrue && !hasFalse) {
        addWarn("ifelse_unconnected", `条件分支节点「${n.title}」尚未连接 IF 或 ELSE 分支`, {
          node_id: id,
        })
      } else if (!hasTrue || !hasFalse) {
        addWarn("ifelse_single_branch", `条件分支节点「${n.title}」仅连接了单侧分支`, {
          node_id: id,
        })
      }
    } else {
      for (const inp of spec.inputs) {
        const isRequired = isNodeInputRequired(n, inp)
        validateRef(
          n,
          inp.key,
          inp.type,
          n.inputs?.[inp.key],
          isRequired,
          inp.label
        )
      }
      if (n.type === "opencv") {
        if (String(n.params?.code ?? "").trim() === "") {
          addErr(
            "opencv_empty_code",
            `OpenCV 节点「${n.title}」的 Python 代码不能为空`,
            { node_id: id }
          )
        }
        if (n.params?.timeout_seconds !== undefined && n.params?.timeout_seconds !== null) {
          const ts = Number(n.params.timeout_seconds)
          if (Number.isFinite(ts) && (ts < 1 || ts > 120)) {
            addErr(
              "invalid_param_range",
              `OpenCV 节点「${n.title}」的单图超时时间 (${ts} 秒) 需在 1–120 秒之间`,
              { node_id: id }
            )
          }
        }
        if (n.binding?.mode === "service") {
          addErr(
            "opencv_service_not_supported",
            `OpenCV 节点「${n.title}」不支持绑定常驻模型服务，请使用自动调度或指定算力节点`,
            { node_id: id }
          )
        }
      }
      if (n.type === "box_filter") {
        const minScore = Number(n.params?.min_score)
        const maxScore = Number(n.params?.max_score)
        if (
          n.params?.min_score !== undefined &&
          n.params?.max_score !== undefined &&
          Number.isFinite(minScore) &&
          Number.isFinite(maxScore) &&
          minScore > maxScore
        ) {
          addErr(
            "invalid_param_range",
            `检测框后处理节点「${n.title}」的最低置信度 (${minScore.toFixed(2)}) 不能大于最高置信度 (${maxScore.toFixed(2)})`,
            { node_id: id }
          )
        }
        const minFrac = Number(n.params?.min_box_frac)
        const maxFrac = Number(n.params?.max_box_frac)
        if (
          n.params?.min_box_frac !== undefined &&
          n.params?.max_box_frac !== undefined &&
          Number.isFinite(minFrac) &&
          Number.isFinite(maxFrac) &&
          minFrac > 0 &&
          maxFrac > 0 &&
          minFrac > maxFrac
        ) {
          addErr(
            "invalid_param_range",
            `检测框后处理节点「${n.title}」的最小面积占比 (${minFrac}) 不能大于最大面积占比 (${maxFrac})`,
            { node_id: id }
          )
        }
      }
    }
  }

  const valid = errors.length === 0
  const topoOrder = topo.length === nodeMap.size ? topo : []
  const prelabel = compilePrelabelClient(
    graph,
    nodeMap,
    nodeOutputs,
    outEdges,
    inEdges,
    topoOrder,
    reachableFromStart,
    canReachEnd,
    valid,
    catalog
  )

  return {
    valid,
    errors,
    warnings,
    topological_order: topoOrder,
    prelabel_compatible: prelabel.compatible,
    prelabel,
  }
}

export function parseEnabledMergeBranches(
  params: Record<string, unknown> | undefined,
  branchCount: number
): boolean[] {
  const enabled = Array.from({ length: Math.max(0, branchCount) }, () => true)
  if (!params || branchCount <= 0) return enabled
  const rawMap = params.enabled_inputs
  if (rawMap && typeof rawMap === "object" && !Array.isArray(rawMap)) {
    const rec = rawMap as Record<string, unknown>
    for (let i = 0; i < branchCount; i++) {
      const key = `boxes_${i + 1}`
      if (key in rec && rec[key] !== undefined && rec[key] !== null) {
        const v = rec[key]
        if (typeof v === "boolean") enabled[i] = v
        else if (typeof v === "number") enabled[i] = v !== 0
        else {
          const s = String(v).trim().toLowerCase()
          enabled[i] = !(s === "false" || s === "0" || s === "no" || s === "off")
        }
      }
    }
  }
  if (Array.isArray(params.disabled_inputs)) {
    const dis = new Set(params.disabled_inputs.map((x) => String(x).trim()))
    for (let i = 0; i < branchCount; i++) {
      if (dis.has(`boxes_${i + 1}`)) enabled[i] = false
    }
  }
  return enabled
}

export function resolveDisabledDAGSteps<
  T extends {
    model: PrelabelStepModelKey
    params: Record<string, unknown>
    image_source_step?: number | null
    ok_samples_source_step?: number | null
    boxes_source_step?: number | null
    masks_source_step?: number | null
    heatmap_source_step?: number | null
    points_source_step?: number | null
    merge_source_steps?: number[]
    route_guards?: { if_step_index: number; branch: "true" | "false" }[]
    disabled?: boolean
  },
>(steps: T[]): T[] {
  const n = steps.length
  if (n === 0) return steps
  const hasMerge = steps.some(
    (s) => s.model === "result_merge" && (s.merge_source_steps?.length ?? 0) > 0
  )
  if (!hasMerge) return steps

  const needed = new Array<boolean>(n).fill(false)
  const markNeeded = (idx: number) => {
    if (idx < 0 || idx >= n || needed[idx]) return
    needed[idx] = true
    const st = steps[idx]
    for (const g of st.route_guards ?? []) {
      if (g.if_step_index >= 0 && g.if_step_index < idx) {
        markNeeded(g.if_step_index)
      }
    }
    if (st.model === "if_else" && Array.isArray(st.params?.compiled_conditions)) {
      for (const c of st.params.compiled_conditions as { source_step_index?: number }[]) {
        if (
          typeof c?.source_step_index === "number" &&
          c.source_step_index >= 0 &&
          c.source_step_index < idx
        ) {
          markNeeded(c.source_step_index)
        }
      }
    }
    if (typeof st.image_source_step === "number" && st.image_source_step >= 0 && st.image_source_step < idx) {
      markNeeded(st.image_source_step)
    }
    if (typeof st.ok_samples_source_step === "number" && st.ok_samples_source_step >= 0 && st.ok_samples_source_step < idx) {
      markNeeded(st.ok_samples_source_step)
    }
    if (typeof st.boxes_source_step === "number" && st.boxes_source_step >= 0 && st.boxes_source_step < idx) {
      markNeeded(st.boxes_source_step)
    }
    if (typeof st.masks_source_step === "number" && st.masks_source_step >= 0 && st.masks_source_step < idx) {
      markNeeded(st.masks_source_step)
    }
    if (typeof st.heatmap_source_step === "number" && st.heatmap_source_step >= 0 && st.heatmap_source_step < idx) {
      markNeeded(st.heatmap_source_step)
    }
    if (typeof st.points_source_step === "number" && st.points_source_step >= 0 && st.points_source_step < idx) {
      markNeeded(st.points_source_step)
    }
    if (st.model === "result_merge" && (st.merge_source_steps?.length ?? 0) > 0) {
      const enabled = parseEnabledMergeBranches(st.params, st.merge_source_steps!.length)
      st.merge_source_steps!.forEach((src, bi) => {
        if (enabled[bi] !== false && src >= 0 && src < idx) {
          markNeeded(src)
        }
      })
      return
    }
    if (
      idx > 0 &&
      st.model !== "if_else" &&
      st.model !== "domain_group" &&
      st.image_source_step == null &&
      st.ok_samples_source_step == null &&
      st.boxes_source_step == null &&
      st.masks_source_step == null &&
      st.heatmap_source_step == null &&
      st.points_source_step == null &&
      (st.route_guards?.length ?? 0) === 0
    ) {
      markNeeded(idx - 1)
    }
  }

  const consumed = new Array<boolean>(n).fill(false)
  steps.forEach((st, i) => {
    const markRef = (ref?: number | null) => {
      if (typeof ref === "number" && ref >= 0 && ref < i) consumed[ref] = true
    }
    markRef(st.image_source_step)
    markRef(st.ok_samples_source_step)
    markRef(st.boxes_source_step)
    markRef(st.masks_source_step)
    markRef(st.heatmap_source_step)
    markRef(st.points_source_step)
    for (const src of st.merge_source_steps ?? []) {
      if (src >= 0 && src < i) consumed[src] = true
    }
    for (const g of st.route_guards ?? []) {
      if (g.if_step_index >= 0 && g.if_step_index < i) consumed[g.if_step_index] = true
    }
    if (st.model === "if_else" && Array.isArray(st.params?.compiled_conditions)) {
      for (const c of st.params.compiled_conditions as { source_step_index?: number }[]) {
        if (
          typeof c?.source_step_index === "number" &&
          c.source_step_index >= 0 &&
          c.source_step_index < i
        ) {
          consumed[c.source_step_index] = true
        }
      }
    }
  })

  markNeeded(n - 1)
  for (let i = 0; i < n - 1; i++) {
    if (!consumed[i] || steps[i].model === "domain_group") markNeeded(i)
  }
  return steps.map((st, i) => ({
    ...st,
    disabled: !needed[i],
  }))
}

export function isNodeInputRequired(
  node: Pick<PipelineNode, "type" | "params" | "inputs">,
  inp: Pick<PortSpec, "key" | "required">
): boolean {
  let isRequired = Boolean(inp.required)
  // Mode-aware required overrides matching backend/internal/pipeline/validate.go.
  if (node.type === "dinov2" && inp.key === "ok_samples") {
    isRequired = stepNeedsOKSamples("dinov2", node.params)
  } else if (node.type === "dinov3" && inp.key === "ok_samples") {
    isRequired = stepNeedsOKSamples("dinov3", node.params)
  } else if (node.type === "anomalib" && inp.key === "ok_samples") {
    isRequired = stepNeedsOKSamples("anomalib", node.params)
  } else if (node.type === "sam3" && inp.key === "boxes") {
    const pm = String(node.params?.prompt_mode ?? "box").toLowerCase()
    const pts = node.inputs?.points
    const hasPoints = Boolean(
      pts?.mode === "ref" && pts.source_node_id && pts.source_output
    )
    isRequired =
      stepNeedsInputBoxes("sam3", node.params) && !(pm === "point" && hasPoints)
  } else if (node.type === "sam2" && inp.key === "boxes") {
    const pts = node.inputs?.points
    const hasPoints = Boolean(
      pts?.mode === "ref" && pts.source_node_id && pts.source_output
    )
    isRequired = !hasPoints
  } else if (node.type === "yoloe26" && inp.key === "boxes") {
    isRequired = stepNeedsInputBoxes("yoloe26", node.params)
  }
  return isRequired
}

const MAX_PRELABEL_COMPILED_STEPS = 24

function compilePrelabelClient(
  graph: PipelineGraph,
  nodeMap: Map<string, PipelineNode>,
  nodeOutputs: Map<string, Map<string, NodeOutputField>>,
  outEdges: Map<string, PipelineEdge[]>,
  inEdges: Map<string, PipelineEdge[]>,
  topo: string[],
  reachableFromStart: Set<string>,
  canReachEnd: Set<string>,
  graphValid: boolean,
  catalog?: NodeSpec[]
): PrelabelCompilation {
  const comp: PrelabelCompilation = {
    compatible: false,
    reasons: [],
    steps: [],
    needs_ok_samples: false,
    uses_vlm: false,
    produces_heatmaps: false,
    produces_masks: false,
    needs_input_boxes: false,
  }
  if (!graphValid) {
    comp.reasons.push("画布存在未解决的结构或输入绑定错误")
    return comp
  }

  let startNode: PipelineNode | undefined
  let endNode: PipelineNode | undefined
  let endCount = 0
  const nonPrelabel: string[] = []
  for (const n of graph.nodes) {
    if (n.type === "start") startNode = n
    else if (n.type === "end") {
      endCount++
      endNode = n
    } else if (
      !isPrelabelModelType(n.type) &&
      n.type !== "box_filter" &&
      n.type !== "result_merge" &&
      n.type !== "if_else"
    ) {
      const label = getNodeSpec(n.type, catalog).short_name
      if (!nonPrelabel.includes(label)) nonPrelabel.push(label)
    }
  }
  if (nonPrelabel.length > 0) {
    comp.reasons.push(
      `包含非预标注扩展节点（${nonPrelabel.join("、")}），当前智能预标注批量引擎仅支持内置 AI 模型、YOLO 仓库模型、工况分组、OpenCV Python、条件分支、框后处理与多路结果合并节点`
    )
  }
  if (endCount !== 1 || !endNode) {
    comp.reasons.push(
      `包含 ${endCount} 个结束节点（智能预标注批量任务仅支持单终点汇总交付）`
    )
  }
  if (!startNode) {
    comp.reasons.push("缺少开始节点")
    return comp
  }
  if (endNode && (inEdges.get(endNode.id)?.length ?? 0) !== 1) {
    comp.reasons.push(
      "多路并行分支需先经「多路结果合并 (result_merge)」汇聚后再连向唯一「结束」节点"
    )
  }

  for (const n of graph.nodes) {
    if (n.type !== "start" && !reachableFromStart.has(n.id)) {
      comp.reasons.push(`节点「${n.title}」未从「开始」节点连入，存在游离节点`)
      break
    }
    if (n.type !== "end" && !canReachEnd.has(n.id)) {
      comp.reasons.push(`节点「${n.title}」未连向「结束」节点，存在死分支`)
      break
    }
  }

  let chain: PipelineNode[] = []
  for (const id of topo) {
    const n = nodeMap.get(id)
    if (!n || n.type === "start" || n.type === "end") continue
    chain.push(n)
  }

  if (chain.length === 0) {
    comp.reasons.push("请至少在开始与结束节点之间放置 1 个 AI 模型节点")
  }
  if (chain.length > MAX_PRELABEL_COMPILED_STEPS) {
    comp.reasons.push(
      `模型步骤超过预标注单任务上限（最多 ${MAX_PRELABEL_COMPILED_STEPS} 步）`
    )
  }
  if (comp.reasons.length > 0) return comp

  if (endNode && (inEdges.get(endNode.id)?.length ?? 0) === 1) {
    const endPredID = inEdges.get(endNode.id)![0].source
    if (chain[chain.length - 1]?.id !== endPredID) {
      const predOuts = outEdges.get(endPredID) ?? []
      if (predOuts.length === 1 && predOuts[0].target === endNode.id) {
        const tail = chain.find((c) => c.id === endPredID)
        if (tail) {
          chain = [...chain.filter((c) => c.id !== endPredID), tail]
        }
      }
    }
  }

  const isDAG = chain.some(
    (n) =>
      (outEdges.get(n.id)?.length ?? 0) > 1 ||
      (inEdges.get(n.id)?.length ?? 0) > 1 ||
      n.type === "result_merge" ||
      n.type === "if_else"
  )

  const chainIdxByID = new Map<string, number>()
  chain.forEach((n, i) => chainIdxByID.set(n.id, i))

  // Precompute reachability from each if_else branch handle ("true" / "false")
  // so downstream nodes receive exact route_guards matching backend/internal/pipeline/validate.go.
  const reachableFrom = (starts: string[]): Set<string> => {
    const seen = new Set<string>()
    const queue = [...starts]
    for (const s of starts) seen.add(s)
    while (queue.length > 0) {
      const cur = queue.shift()!
      for (const e of outEdges.get(cur) ?? []) {
        if (!seen.has(e.target)) {
          seen.add(e.target)
          queue.push(e.target)
        }
      }
    }
    return seen
  }
  const ifElseReach = new Map<
    number,
    { trueSet: Set<string>; falseSet: Set<string> }
  >()
  chain.forEach((n, i) => {
    if (n.type !== "if_else") return
    const trueStarts: string[] = []
    const falseStarts: string[] = []
    for (const e of outEdges.get(n.id) ?? []) {
      const h = (e.source_handle || "true").trim()
      if (h === "false") falseStarts.push(e.target)
      else trueStarts.push(e.target)
    }
    ifElseReach.set(i, {
      trueSet: reachableFrom(trueStarts),
      falseSet: reachableFrom(falseStarts),
    })
  })

  const isAncestor = (srcID: string, dstID: string): boolean => {
    const seen = new Set<string>([dstID])
    const q = [dstID]
    while (q.length > 0) {
      const cur = q.shift()!
      for (const e of inEdges.get(cur) ?? []) {
        if (e.source === srcID) return true
        if (!seen.has(e.source)) {
          seen.add(e.source)
          q.push(e.source)
        }
      }
    }
    return false
  }

  const steps: PrelabelCompilation["steps"] = []
  chain.forEach((n, idx) => {
    const spec = getNodeSpec(n.type, catalog)
    const params = JSON.parse(JSON.stringify(n.params ?? {})) as Record<
      string,
      unknown
    >
    const bindingMode = n.binding?.mode ?? "auto"
    if (n.type === "vlm") {
      if (
        bindingMode === "vlm_preset" &&
        typeof n.binding?.vlm_preset_id === "number" &&
        n.binding.vlm_preset_id > 0
      ) {
        params.preset_id = n.binding.vlm_preset_id
      } else {
        delete params.preset_id
      }
    }
    if (n.type === "yolo") {
      if (
        typeof n.binding?.warehouse_model_id === "number" &&
        n.binding.warehouse_model_id > 0
      ) {
        params.model_id = n.binding.warehouse_model_id
      }
    }
    if (n.type === "if_else") {
      const rawConds = Array.isArray(params.conditions)
        ? (params.conditions as Record<string, unknown>[])
        : []
      const compiled: Record<string, unknown>[] = []
      for (const rc of rawConds) {
        const srcNodeId = String(rc.source_node_id ?? "").trim()
        const srcStep = chainIdxByID.get(srcNodeId)
        if (srcStep === undefined || srcStep >= idx) {
          comp.reasons.push(
            `条件分支节点「${n.title}」引用了非上游执行步骤的条件来源`
          )
          continue
        }
        compiled.push({
          source_step_index: srcStep,
          source_output: String(rc.source_output ?? "").trim(),
          operator: String(rc.operator ?? "gt").trim(),
          value: String(rc.value ?? ""),
        })
      }
      params.compiled_conditions = compiled
    }
    if (n.type === "opencv") {
      const promptB = n.inputs?.prompt
      if (
        promptB?.mode === "static" &&
        promptB.static_value !== undefined &&
        promptB.static_value !== null
      ) {
        params.prompt = String(promptB.static_value)
      }
    }

    let imageSourceStep: number | undefined
    const imageBinding = n.inputs?.image
    if (imageBinding?.mode === "ref" && imageBinding.source_node_id) {
      if (imageBinding.source_node_id !== startNode!.id) {
        const srcIdx = chainIdxByID.get(imageBinding.source_node_id)
        if (
          srcIdx !== undefined &&
          srcIdx < idx &&
          chain[srcIdx].type === "opencv" &&
          imageBinding.source_output === "image"
        ) {
          imageSourceStep = srcIdx
        } else if (
          srcIdx !== undefined &&
          srcIdx < idx &&
          chain[srcIdx].type === "domain_group" &&
          imageBinding.source_output === "image"
        ) {
          // domain_group transparently passes through the upstream image (or original start image).
          const upstreamImgStep = steps[srcIdx]?.image_source_step
          if (typeof upstreamImgStep === "number") {
            imageSourceStep = upstreamImgStep
          }
        } else {
          comp.reasons.push(
            `节点「${n.title}」的目标图片输入仅支持绑定「开始」原图或上游 OpenCV / 工况分组节点的「image」输出`
          )
        }
      }
    }

    let okSourceStep: number | undefined
    const okBinding = n.inputs?.ok_samples
    if (okBinding?.mode === "ref" && okBinding.source_node_id) {
      if (okBinding.source_node_id === startNode!.id) {
        if (n.type === "opencv") {
          comp.needs_ok_samples = true
        }
      } else {
        const srcIdx = chainIdxByID.get(okBinding.source_node_id)
        if (
          srcIdx !== undefined &&
          srcIdx < idx &&
          chain[srcIdx].type === "opencv" &&
          okBinding.source_output === "ok_samples"
        ) {
          okSourceStep = srcIdx
          steps[srcIdx].process_ok_samples = true
          comp.needs_ok_samples = true
        } else {
          comp.reasons.push(
            `节点「${n.title}」的 OK 正样本输入仅支持绑定「开始」节点或上游 OpenCV 节点的「预处理 OK 图集 (ok_samples)」输出`
          )
        }
      }
    }
    if (n.type === "opencv") {
      const okRefBinding = n.inputs?.ok_reference
      if (
        okRefBinding?.mode === "ref" &&
        okRefBinding.source_node_id === startNode!.id
      ) {
        comp.needs_ok_samples = true
      }
    }

    let boxesSourceStep: number | undefined
    const boxBinding = n.inputs?.boxes
    if (boxBinding?.mode === "ref" && boxBinding.source_node_id) {
      if (boxBinding.source_node_id === startNode!.id) {
        let onlyOpenCVBefore = true
        for (let prev = 0; prev < idx; prev++) {
          if (chain[prev].type !== "opencv") {
            onlyOpenCVBefore = false
            break
          }
        }
        if (idx === 0 || onlyOpenCVBefore) {
          const srcOut = nodeOutputs
            .get(startNode!.id)
            ?.get(boxBinding.source_output ?? "")
          if (srcOut?.type === "boxes") {
            comp.needs_input_boxes = true
            comp.suggested_box_source = "dataset_base"
          }
        } else {
          comp.reasons.push(
            `节点「${n.title}」在非首步直接引用「开始」已有候选框，请改用上游检测或汇总节点的输出框`
          )
        }
      } else {
        const srcIdx = chainIdxByID.get(boxBinding.source_node_id)
        if (srcIdx !== undefined && srcIdx < idx && (isDAG || srcIdx !== idx - 1)) {
          boxesSourceStep = srcIdx
        }
      }
    }

    let masksSourceStep: number | undefined
    const masksBinding = n.inputs?.masks
    if (masksBinding?.mode === "ref" && masksBinding.source_node_id) {
      const srcIdx = chainIdxByID.get(masksBinding.source_node_id)
      if (srcIdx !== undefined && srcIdx < idx) {
        masksSourceStep = srcIdx
      }
    }

    let heatmapSourceStep: number | undefined
    const hmBinding = n.inputs?.heatmap
    if (hmBinding?.mode === "ref" && hmBinding.source_node_id) {
      const srcIdx = chainIdxByID.get(hmBinding.source_node_id)
      if (srcIdx !== undefined && srcIdx < idx) {
        heatmapSourceStep = srcIdx
      }
    }

    let pointsSourceStep: number | undefined
    const pointsBinding = n.inputs?.points
    if (pointsBinding?.mode === "ref" && pointsBinding.source_node_id) {
      if (pointsBinding.source_node_id === startNode!.id) {
        comp.reasons.push(
          `节点「${n.title}」绑定了开始节点的外部点位输入，预标注引擎暂不支持从开始节点导入外部点位`
        )
      } else {
        const srcIdx = chainIdxByID.get(pointsBinding.source_node_id)
        if (srcIdx !== undefined && srcIdx < idx) {
          if (isDAG || srcIdx !== idx - 1) {
            pointsSourceStep = srcIdx
          }
          if (n.type === "sam2") {
            params.use_points = true
          }
        }
      }
    }

    let mergeSourceSteps: number[] | undefined
    let mergeSourceLabels: string[] | undefined
    if (n.type === "result_merge") {
      const prefix = spec.multi_input_prefix ?? "boxes_"
      const slotKeys = Object.keys(n.inputs ?? {})
        .filter((k) => k.startsWith(prefix))
        .sort((a, b) => compareMultiInputKeys(a, b, prefix))
      const origEnabled = parseEnabledMergeBranches(params, slotKeys.length)
      const origLabels =
        params.branch_labels && typeof params.branch_labels === "object"
          ? (params.branch_labels as Record<string, unknown>)
          : {}
      const normEnabled: Record<string, boolean> = {}
      const normLabels: Record<string, string> = {}
      const srcList: number[] = []
      const lblList: string[] = []

      slotKeys.forEach((k, slotIdx) => {
        const b = n.inputs[k]
        if (b?.mode !== "ref" || !b.source_node_id || !b.source_output) return
        if (b.source_node_id === startNode!.id) {
          comp.reasons.push(
            `多路结果合并节点「${n.title}」的输入「${k}」暂不支持直接引用「开始」节点`
          )
          return
        }
        const srcIdx = chainIdxByID.get(b.source_node_id)
        if (srcIdx === undefined || srcIdx >= idx) {
          comp.reasons.push(
            `多路结果合并节点「${n.title}」的输入「${k}」未指向有效上游步骤`
          )
          return
        }
        const normKey = `boxes_${srcList.length + 1}`
        normEnabled[normKey] = origEnabled[slotIdx] !== false
        const lbl =
          String(origLabels[k] ?? "").trim() || chain[srcIdx].title
        normLabels[normKey] = lbl
        srcList.push(srcIdx)
        lblList.push(lbl)
      })
      params.enabled_inputs = normEnabled
      params.branch_labels = normLabels
      mergeSourceSteps = srcList
      mergeSourceLabels = lblList

      const strat = String(params.strategy ?? "mask_union").trim().toLowerCase()
      if (
        strat === "mask_union" ||
        strat === "mask_intersection" ||
        strat === "union" ||
        strat === "intersection"
      ) {
        for (let prev = idx - 1; prev >= 0; prev--) {
          const pm = chain[prev].type
          const emitsHM =
            pm === "opencv"
              ? Boolean(nodeOutputs.get(chain[prev].id)?.get("heatmap")?.enabled)
              : modelProducesHeatmaps(pm as PrelabelStepModelKey)
          if (emitsHM && isAncestor(chain[prev].id, n.id)) {
            heatmapSourceStep = prev
            break
          }
        }
        comp.produces_masks = true
      }
    }

    const modelKey = n.type as PrelabelStepModelKey
    if (stepNeedsOKSamples(modelKey, params)) {
      comp.needs_ok_samples = true
    }
    if (n.type === "opencv") {
      const outs = nodeOutputs.get(n.id)
      if (outs?.get("heatmap")?.enabled) comp.produces_heatmaps = true
      if (outs?.get("masks")?.enabled) comp.produces_masks = true
    } else if (n.type !== "result_merge") {
      if (modelProducesHeatmaps(modelKey)) comp.produces_heatmaps = true
      if (modelProducesMasks(modelKey)) comp.produces_masks = true
    }
    if (n.type === "vlm") comp.uses_vlm = true
    if (idx === 0 && stepNeedsInputBoxes(modelKey, params)) {
      comp.needs_input_boxes = true
      comp.suggested_box_source = "dataset_base"
    }

    const routeGuards: { if_step_index: number; branch: "true" | "false" }[] = []
    for (const [ifIdx, sets] of ifElseReach.entries()) {
      if (ifIdx >= idx) continue
      const inTrue = sets.trueSet.has(n.id)
      const inFalse = sets.falseSet.has(n.id)
      if (inTrue && !inFalse) {
        routeGuards.push({ if_step_index: ifIdx, branch: "true" })
      } else if (inFalse && !inTrue) {
        routeGuards.push({ if_step_index: ifIdx, branch: "false" })
      }
    }

    const step: PrelabelCompilation["steps"][number] = {
      step_index: idx,
      node_key: n.id,
      title: n.title,
      model: modelKey,
      params,
      ...(imageSourceStep !== undefined ? { image_source_step: imageSourceStep } : {}),
      ...(okSourceStep !== undefined ? { ok_samples_source_step: okSourceStep } : {}),
      ...(boxesSourceStep !== undefined ? { boxes_source_step: boxesSourceStep } : {}),
      ...(masksSourceStep !== undefined ? { masks_source_step: masksSourceStep } : {}),
      ...(heatmapSourceStep !== undefined ? { heatmap_source_step: heatmapSourceStep } : {}),
      ...(pointsSourceStep !== undefined ? { points_source_step: pointsSourceStep } : {}),
      ...(mergeSourceSteps?.length ? { merge_source_steps: mergeSourceSteps } : {}),
      ...(mergeSourceLabels?.length ? { merge_source_labels: mergeSourceLabels } : {}),
      ...(routeGuards.length > 0 ? { route_guards: routeGuards } : {}),
    }
    if (spec.is_local_model) {
      if (
        n.type !== "opencv" &&
        n.type !== "yolo" &&
        n.type !== "domain_group" &&
        bindingMode === "service" &&
        typeof n.binding?.service_id === "number" &&
        n.binding.service_id > 0
      ) {
        step.service_id = n.binding.service_id
      } else if (bindingMode === "node" || bindingMode === "warehouse_model") {
        if (typeof n.binding?.node_id === "number" && n.binding.node_id > 0) {
          step.node_id = n.binding.node_id
          if (!comp.default_target_node_id) {
            comp.default_target_node_id = n.binding.node_id
          }
        }
        if (n.binding?.device?.trim()) {
          const normDev = normalizeDeviceSpecifier(n.binding.device)
          if (normDev) {
            step.device = normDev
            if (!comp.default_device) {
              comp.default_device = normDev
            }
          }
        }
      }
    }
    steps.push(step)
  })

  if (comp.reasons.length > 0) return comp
  comp.compatible = true
  comp.steps = resolveDisabledDAGSteps(steps)
  return comp
}

/**
 * Converts a prelabel step list (linear or multi-branch DAG) from NewPrelabelJobPage
 * into a valid visual node-based PipelineGraph so users can 1-click "另存为流水线模板".
 */
export function buildGraphFromPrelabelSteps(
  steps: {
    model: PrelabelStepModelKey
    title?: string
    params: Record<string, unknown>
    service_id?: number | null
    node_id?: number | null
    device?: string
    image_source_step?: number | null
    ok_samples_source_step?: number | null
    process_ok_samples?: boolean
    boxes_source_step?: number | null
    masks_source_step?: number | null
    heatmap_source_step?: number | null
    points_source_step?: number | null
    merge_source_steps?: number[]
    merge_source_labels?: string[]
    route_guards?: { if_step_index: number; branch: "true" | "false" }[]
  }[],
  options?: {
    hasInputBoxSource?: boolean
    targetNodeId?: number | null
    targetDevice?: string
  },
  catalog?: NodeSpec[]
): PipelineGraph {
  const needsOK = steps.some(
    (s) =>
      stepNeedsOKSamples(s.model, s.params) ||
      Boolean(s.process_ok_samples) ||
      (s.ok_samples_source_step != null && s.ok_samples_source_step >= 0)
  )
  const usesVLM = steps.some((s) => s.model === "vlm")
  const firstNeedsBoxes =
    steps.length > 0 &&
    (stepNeedsInputBoxes(steps[0].model, steps[0].params) ||
      (steps[0].model === "vlm" && Boolean(options?.hasInputBoxSource)))

  const isDAG = steps.some(
    (s) =>
      s.model === "result_merge" ||
      s.model === "if_else" ||
      (s.route_guards && s.route_guards.length > 0) ||
      (s.merge_source_steps && s.merge_source_steps.length > 0) ||
      s.boxes_source_step != null ||
      s.masks_source_step != null ||
      s.heatmap_source_step != null ||
      s.points_source_step != null
  )

  const nodes: PipelineNode[] = []
  const edges: PipelineEdge[] = []
  const edgeSeen = new Set<string>()
  const addEdge = (source: string, target: string, sourceHandle = "out") => {
    const key = `${source}:${sourceHandle}->${target}`
    if (source === target || edgeSeen.has(key)) return
    edgeSeen.add(key)
    edges.push({
      id: `e_${edges.length + 1}_${source}_${sourceHandle}_${target}`,
      source,
      source_handle: sourceHandle,
      target,
      target_handle: "in",
    })
  }

  const start = createNode("start", { x: 64, y: 200 }, nodes, catalog)
  start.outputs = start.outputs.map((o) => {
    if (o.key === "ok_samples") return { ...o, enabled: needsOK }
    if (o.key === "ok_reference") return { ...o, enabled: usesVLM }
    if (o.key === "input_boxes") return { ...o, enabled: firstNeedsBoxes }
    return o
  })
  nodes.push(start)

  let prevId = start.id
  const stepNodeByIndex: PipelineNode[] = []
  const stepGuardsByIndex: { if_step_index: number; branch: "true" | "false" }[][] = []
  let lastBoxNodeId = firstNeedsBoxes ? start.id : ""
  let lastBoxKey = firstNeedsBoxes ? "input_boxes" : ""
  let heatmapNodeId = ""
  let maskNodeId = ""
  let vlmNodeId = ""

  steps.forEach((st, idx) => {
    const node = createNode(
      st.model,
      { x: 64 + (idx + 1) * CANVAS_COL_SPACING, y: 200 },
      nodes,
      catalog
    )
    if (st.title?.trim()) {
      node.title = st.title.trim()
    }
    const clonedParams = JSON.parse(JSON.stringify(st.params ?? {})) as Record<
      string,
      unknown
    >
    node.params = { ...node.params, ...clonedParams }
    const stepParentIds = new Set<string>()
    const stepParentIndices = new Set<number>()
    const addStepParent = (srcIdx: number) => {
      if (srcIdx >= 0 && srcIdx < stepNodeByIndex.length) {
        stepParentIds.add(stepNodeByIndex[srcIdx].id)
        stepParentIndices.add(srcIdx)
      }
    }

    // Bind image + required/relevant inputs cleanly.
    if (st.model !== "box_filter" && st.model !== "result_merge" && st.model !== "if_else") {
      const prevIsDomainGroup =
        idx > 0 && stepNodeByIndex[idx - 1]?.type === "domain_group"
      const prevStep = idx > 0 ? steps[idx - 1] : null
      const prevGuardsCovered =
        prevIsDomainGroup &&
        (prevStep?.route_guards ?? []).every((pg) =>
          (st.route_guards ?? []).some(
            (g) => g.if_step_index === pg.if_step_index && g.branch === pg.branch
          )
        )
      const sameImageSrcAsPrevDG =
        prevIsDomainGroup &&
        prevGuardsCovered &&
        (st.image_source_step ?? null) === (prevStep?.image_source_step ?? null)

      const imgSrcNode =
        st.image_source_step != null &&
        st.image_source_step >= 0 &&
        st.image_source_step < stepNodeByIndex.length
          ? stepNodeByIndex[st.image_source_step]
          : null
      if (sameImageSrcAsPrevDG) {
        const dgNode = stepNodeByIndex[idx - 1]
        node.inputs.image = {
          mode: "ref",
          source_node_id: dgNode.id,
          source_output: "image",
        }
        addStepParent(idx - 1)
      } else if (imgSrcNode && (imgSrcNode.type === "opencv" || imgSrcNode.type === "domain_group")) {
        node.inputs.image = {
          mode: "ref",
          source_node_id: imgSrcNode.id,
          source_output: "image",
        }
        addStepParent(st.image_source_step!)
      } else {
        node.inputs.image = {
          mode: "ref",
          source_node_id: start.id,
          source_output: "image",
        }
        if (idx === 0) stepParentIds.add(start.id)
      }
    }

    if (st.model === "if_else") {
      const rawCompiled = Array.isArray(node.params.compiled_conditions)
        ? (node.params.compiled_conditions as {
            source_step_index?: number
            source_output?: string
            operator?: string
            value?: string
          }[])
        : []
      if (rawCompiled.length > 0) {
        const rebuilt: {
          id: string
          source_node_id: string
          source_output: string
          operator: string
          value: string
        }[] = []
        rawCompiled.forEach((rc, ci) => {
          const srcIdx = typeof rc.source_step_index === "number" ? rc.source_step_index : -1
          if (srcIdx >= 0 && srcIdx < stepNodeByIndex.length) {
            const srcNode = stepNodeByIndex[srcIdx]
            const outKey = String(rc.source_output ?? "box_count").trim() || "box_count"
            const op = String(rc.operator ?? "gt").trim() || "gt"
            // Ensure custom scalar outputs emitted by upstream OpenCV nodes (e.g. is_black_frame)
            // exist and are enabled on the rebuilt graph node so validation round-trips cleanly.
            const existingOut = srcNode.outputs.find((o) => o.key === outKey)
            if (existingOut) {
              existingOut.enabled = true
            } else if (srcNode.type === "opencv") {
              const inferredType: PipelinePortType =
                op === "is_true" || op === "is_false"
                  ? "boolean"
                  : op === "gt" || op === "gte" || op === "lt" || op === "lte"
                    ? "number"
                    : "text"
              srcNode.outputs.push({
                key: outKey,
                label: outKey,
                type: inferredType,
                enabled: true,
                builtin: false,
              })
            }
            rebuilt.push({
              id: `cond_${ci + 1}`,
              source_node_id: srcNode.id,
              source_output: outKey,
              operator: op,
              value: String(rc.value ?? ""),
            })
            addStepParent(srcIdx)
          }
        })
        if (rebuilt.length > 0) {
          node.params.conditions = rebuilt
        }
      }
      delete node.params.compiled_conditions
    }

    if (st.model === "opencv" && st.process_ok_samples) {
      node.inputs.ok_samples = {
        mode: "ref",
        source_node_id: start.id,
        source_output: "ok_samples",
      }
      node.outputs = node.outputs.map((o) =>
        o.key === "ok_samples" ? { ...o, enabled: true } : o
      )
      stepParentIds.add(start.id)
    }

    if (
      st.ok_samples_source_step != null &&
      st.ok_samples_source_step >= 0 &&
      st.ok_samples_source_step < stepNodeByIndex.length &&
      stepNodeByIndex[st.ok_samples_source_step].type === "opencv"
    ) {
      const okSrcNode = stepNodeByIndex[st.ok_samples_source_step]
      okSrcNode.outputs = okSrcNode.outputs.map((o) =>
        o.key === "ok_samples" ? { ...o, enabled: true } : o
      )
      if (!okSrcNode.inputs.ok_samples || okSrcNode.inputs.ok_samples.mode === "none") {
        okSrcNode.inputs.ok_samples = {
          mode: "ref",
          source_node_id: start.id,
          source_output: "ok_samples",
        }
      }
      node.inputs.ok_samples = {
        mode: "ref",
        source_node_id: okSrcNode.id,
        source_output: "ok_samples",
      }
      addStepParent(st.ok_samples_source_step)
    } else if (stepNeedsOKSamples(st.model, clonedParams)) {
      node.inputs.ok_samples = {
        mode: "ref",
        source_node_id: start.id,
        source_output: "ok_samples",
      }
    }

    if (modelProducesHeatmaps(st.model)) {
      heatmapNodeId = node.id
    }

    // Explicit DAG heatmap / masks / points sources.
    if (
      st.heatmap_source_step != null &&
      st.heatmap_source_step >= 0 &&
      st.heatmap_source_step < stepNodeByIndex.length &&
      st.model !== "result_merge"
    ) {
      const hmNode = stepNodeByIndex[st.heatmap_source_step]
      node.inputs.heatmap = {
        mode: "ref",
        source_node_id: hmNode.id,
        source_output: "heatmap",
      }
      addStepParent(st.heatmap_source_step)
    }
    if (
      st.masks_source_step != null &&
      st.masks_source_step >= 0 &&
      st.masks_source_step < stepNodeByIndex.length
    ) {
      const mNode = stepNodeByIndex[st.masks_source_step]
      mNode.outputs = mNode.outputs.map((o) =>
        o.key === "masks" ? { ...o, enabled: true } : o
      )
      node.inputs.masks = {
        mode: "ref",
        source_node_id: mNode.id,
        source_output: "masks",
      }
      addStepParent(st.masks_source_step)
    }
    if (
      st.points_source_step != null &&
      st.points_source_step >= 0 &&
      st.points_source_step < stepNodeByIndex.length
    ) {
      const pNode = stepNodeByIndex[st.points_source_step]
      pNode.outputs = pNode.outputs.map((o) =>
        o.key === "points" ? { ...o, enabled: true } : o
      )
      node.inputs.points = {
        mode: "ref",
        source_node_id: pNode.id,
        source_output: "points",
      }
      addStepParent(st.points_source_step)
    }

    if (st.model === "result_merge") {
      node.inputs = {}
      const mergeSources = (st.merge_source_steps ?? []).filter(
        (sIdx) => sIdx >= 0 && sIdx < stepNodeByIndex.length
      )
      mergeSources.forEach((sIdx, mi) => {
        const srcNode = stepNodeByIndex[sIdx]
        node.inputs[`boxes_${mi + 1}`] = {
          mode: "ref",
          source_node_id: srcNode.id,
          source_output: "boxes",
        }
        addStepParent(sIdx)
      })
      const strat = String(clonedParams.strategy ?? "mask_union").toLowerCase()
      if (strat === "mask_union" || strat === "mask_intersection") {
        maskNodeId = node.id
      }
    } else if (
      st.boxes_source_step != null &&
      st.boxes_source_step >= 0 &&
      st.boxes_source_step < stepNodeByIndex.length
    ) {
      const boxSrcNode = stepNodeByIndex[st.boxes_source_step]
      node.inputs.boxes = {
        mode: "ref",
        source_node_id: boxSrcNode.id,
        source_output: "boxes",
      }
      addStepParent(st.boxes_source_step)
    } else if (
      (st.model === "sam2" ||
        st.model === "box_filter" ||
        (!isDAG && st.model === "opencv" && idx > 0 && st.heatmap_source_step == null) ||
        (st.model === "sam3" &&
          String(clonedParams.prompt_mode ?? "box").toLowerCase() !== "text") ||
        (st.model === "vlm" &&
          String(clonedParams.mode ?? "review").toLowerCase() === "review")) &&
      lastBoxNodeId
    ) {
      node.inputs.boxes = {
        mode: "ref",
        source_node_id: lastBoxNodeId,
        source_output: lastBoxKey,
      }
      const lastBoxIdx = stepNodeByIndex.findIndex((n) => n.id === lastBoxNodeId)
      if (lastBoxIdx >= 0) {
        addStepParent(lastBoxIdx)
      } else {
        stepParentIds.add(lastBoxNodeId)
      }
    }

    if (st.model === "vlm") {
      node.inputs.ok_reference = {
        mode: "ref",
        source_node_id: start.id,
        source_output: "ok_reference",
      }
      vlmNodeId = node.id
      const pid = node.params.preset_id
      delete node.params.preset_id
      if (typeof pid === "number" && pid > 0) {
        node.binding = {
          mode: "vlm_preset",
          vlm_preset_id: pid,
        }
      }
    } else if (
      st.model === "box_filter" ||
      st.model === "result_merge" ||
      st.model === "if_else"
    ) {
      // Pure server-side step; no service or GPU node binding.
    } else if (st.model === "yolo") {
      const mid = Number(node.params.model_id ?? 0)
      delete node.params.model_id
      const resolvedNodeId = st.node_id ?? options?.targetNodeId ?? null
      const resolvedDevice = (st.device ?? options?.targetDevice ?? "").trim()
      if (Number.isFinite(mid) && mid > 0) {
        node.binding = {
          mode: "warehouse_model",
          warehouse_model_id: mid,
          ...(resolvedNodeId ? { node_id: resolvedNodeId } : {}),
          ...(resolvedDevice ? { device: resolvedDevice } : {}),
        }
      } else if (resolvedNodeId || resolvedDevice) {
        node.binding = {
          mode: "node",
          node_id: resolvedNodeId,
          device: resolvedDevice,
        }
      }
    } else if (
      st.model !== "opencv" &&
      st.model !== "domain_group" &&
      st.service_id &&
      st.service_id > 0
    ) {
      node.binding = { mode: "service", service_id: st.service_id }
    } else {
      const resolvedNodeId = st.node_id ?? options?.targetNodeId ?? null
      const resolvedDevice = (st.device ?? options?.targetDevice ?? "").trim()
      if (resolvedNodeId || resolvedDevice) {
        node.binding = {
          mode: "node",
          node_id: resolvedNodeId,
          device: resolvedDevice,
        }
      }
    }

    if (st.model === "opencv" && st.heatmap_source_step != null) {
      // OpenCV branch extracting masks from heatmap enables masks output by default.
      node.outputs = node.outputs.map((o) =>
        o.key === "masks" ? { ...o, enabled: true } : o
      )
    }
    if (st.model !== "result_merge" && modelProducesMasks(st.model)) {
      maskNodeId = node.id
    }

    if (st.model !== "domain_group" && st.model !== "if_else") {
      lastBoxNodeId = node.id
      lastBoxKey = "boxes"
    }
    const validGuards = (st.route_guards ?? []).filter(
      (g) => g.if_step_index >= 0 && g.if_step_index < stepNodeByIndex.length
    )
    stepNodeByIndex.push(node)
    stepGuardsByIndex.push(validGuards)
    nodes.push(node)

    if (isDAG) {
      // Connect governing if_else branch edges first when this step enters a conditional branch
      // whose guard is not already inherited from another explicit data parent.
      const guardKey = (g: { if_step_index: number; branch: string }) =>
        `${g.if_step_index}:${g.branch}`
      const satisfiedByOtherGuard = new Set<string>()
      for (const g of validGuards) {
        for (const ancestorG of stepGuardsByIndex[g.if_step_index] ?? []) {
          satisfiedByOtherGuard.add(guardKey(ancestorG))
        }
      }
      const satisfiedByDataParent = new Set<string>()
      for (const pIdx of stepParentIndices) {
        for (const pg of stepGuardsByIndex[pIdx] ?? []) {
          satisfiedByDataParent.add(guardKey(pg))
        }
      }
      const directGuards = validGuards.filter((g) => {
        const k = guardKey(g)
        return !satisfiedByOtherGuard.has(k) && !satisfiedByDataParent.has(k)
      })
      const maxDirectGuardIdx = directGuards.reduce(
        (acc, g) => Math.max(acc, g.if_step_index),
        -1
      )
      for (const g of directGuards) {
        addEdge(stepNodeByIndex[g.if_step_index].id, node.id, g.branch)
      }

      if (directGuards.length > 0) {
        // Only keep data-parent edges that live strictly downstream of the governing if_else;
        // upstream nodes (e.g. yolo_1 feeding vlm_a behind if_high) are already ancestors via if_else.
        for (const pIdx of stepParentIndices) {
          if (pIdx > maxDirectGuardIdx) {
            addEdge(stepNodeByIndex[pIdx].id, node.id)
          }
        }
      } else if (stepParentIds.size === 0) {
        addEdge(prevId, node.id)
      } else if (validGuards.length > 0) {
        // All route guards are inherited from one or more data parents; only connect parents
        // that satisfy every guard so unguarded ancestors (e.g. pre_roi feeding image into a
        // guarded VLM branch) never create bypass edges that strip route guards on recompile.
        const guardSet = new Set(validGuards.map(guardKey))
        let added = 0
        for (const pIdx of stepParentIndices) {
          const pGuardKeys = new Set((stepGuardsByIndex[pIdx] ?? []).map(guardKey))
          let coversAll = true
          for (const gk of guardSet) {
            if (!pGuardKeys.has(gk)) {
              coversAll = false
              break
            }
          }
          if (coversAll) {
            addEdge(stepNodeByIndex[pIdx].id, node.id)
            added++
          }
        }
        if (added === 0) {
          for (const pid of stepParentIds) {
            if (pid === start.id && stepParentIds.size > 1) continue
            addEdge(pid, node.id)
          }
        }
      } else {
        for (const pid of stepParentIds) {
          if (pid === start.id && stepParentIds.size > 1) continue
          addEdge(pid, node.id)
        }
      }
    } else {
      addEdge(prevId, node.id)
    }
    prevId = node.id
  })

  const end = createNode(
    "end",
    { x: 64 + (steps.length + 1) * CANVAS_COL_SPACING, y: 200 },
    nodes,
    catalog
  )
  end.outputs = []
  end.inputs = {}
  if (lastBoxNodeId && lastBoxNodeId !== start.id) {
    end.outputs.push({
      key: "final_boxes",
      label: "最终检测框",
      type: "boxes",
      enabled: true,
    })
    end.inputs.final_boxes = {
      mode: "ref",
      source_node_id: lastBoxNodeId,
      source_output: "boxes",
    }
  }
  if (maskNodeId) {
    end.outputs.push({
      key: "masks",
      label: "像素级掩码",
      type: "masks",
      enabled: true,
    })
    end.inputs.masks = {
      mode: "ref",
      source_node_id: maskNodeId,
      source_output: "masks",
    }
  }
  if (heatmapNodeId) {
    end.outputs.push({
      key: "heatmap",
      label: "异常热力图",
      type: "heatmap",
      enabled: true,
    })
    end.inputs.heatmap = {
      mode: "ref",
      source_node_id: heatmapNodeId,
      source_output: "heatmap",
    }
  }
  if (vlmNodeId) {
    end.outputs.push({
      key: "verdicts",
      label: "VLM 审核结论",
      type: "verdict",
      enabled: true,
    })
    end.inputs.verdicts = {
      mode: "ref",
      source_node_id: vlmNodeId,
      source_output: "verdicts",
    }
  }
  nodes.push(end)
  addEdge(prevId, end.id)

  const graph: PipelineGraph = { version: 1, nodes, edges }
  return isDAG ? autoLayoutGraph(graph, catalog) : graph
}
