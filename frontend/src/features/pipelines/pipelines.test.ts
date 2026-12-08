import { describe, expect, it } from "vitest"

import {
  getNodeAccent,
  getNodeIcon,
  getNodeSpec,
  nextMultiInputKey,
} from "@/features/pipelines/catalog"
import {
  createPanViewportUpdater,
  shouldStartCanvasPan,
  type CanvasPanState,
} from "@/features/pipelines/components/pipeline-canvas"
import {
  autoLayoutGraph,
  buildGraphFromPrelabelSteps,
  CANVAS_COL_SPACING,
  CANVAS_NODE_WIDTH,
  CANVAS_ROW_GAP,
  connectNodesWithAutoBind,
  createBlankGraph,
  createNode,
  describeEdgeDataFlows,
  estimateCanvasNodeHeight,
  isNodeInputRequired,
  resolveDisabledDAGSteps,
  validateGraphClient,
} from "@/features/pipelines/graph-utils"
import type { PipelineGraph } from "@/features/pipelines/types"

describe("pipeline graph utilities", () => {
  it("creates a blank graph with start and end nodes and detects missing connections", () => {
    const blank = createBlankGraph()
    expect(blank.nodes).toHaveLength(2)
    const val = validateGraphClient(blank)
    expect(val.valid).toBe(false)
    expect(val.prelabel_compatible).toBe(false)
  })

  it("auto-binds typed inputs when connecting start -> dinov2 -> vlm -> end and compiles for prelabel", () => {
    const start = createNode("start", { x: 60, y: 180 }, [])
    const dinov2 = createNode("dinov2", { x: 380, y: 180 }, [start])
    const vlm = createNode("vlm", { x: 700, y: 180 }, [start, dinov2])
    const end = createNode("end", { x: 1020, y: 180 }, [start, dinov2, vlm])

    let g: PipelineGraph = {
      version: 1,
      nodes: [start, dinov2, vlm, end],
      edges: [],
    }

    const r1 = connectNodesWithAutoBind(g, start.id, "out", dinov2.id)
    expect(r1.error).toBeUndefined()
    g = r1.graph
    // DINOv2 auto-enables start.ok_samples and binds both image and ok_samples.
    expect(g.nodes.find((n) => n.id === dinov2.id)?.inputs.image?.source_node_id).toBe(start.id)
    expect(g.nodes.find((n) => n.id === dinov2.id)?.inputs.ok_samples?.source_output).toBe("ok_samples")

    const r2 = connectNodesWithAutoBind(g, dinov2.id, "out", vlm.id)
    expect(r2.error).toBeUndefined()
    g = r2.graph
    expect(g.nodes.find((n) => n.id === vlm.id)?.inputs.boxes?.source_node_id).toBe(dinov2.id)
    expect(g.nodes.find((n) => n.id === vlm.id)?.inputs.image?.source_node_id).toBe(start.id)

    const r3 = connectNodesWithAutoBind(g, vlm.id, "out", end.id)
    expect(r3.error).toBeUndefined()
    g = r3.graph
    expect(g.nodes.find((n) => n.id === end.id)?.inputs.final_boxes?.source_node_id).toBe(vlm.id)

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps).toHaveLength(2)
    expect(val.prelabel.steps[0].model).toBe("dinov2")
    expect(val.prelabel.steps[1].model).toBe("vlm")
    expect(val.prelabel.needs_ok_samples).toBe(true)
    expect(val.prelabel.uses_vlm).toBe(true)

    const flow = describeEdgeDataFlows(g, g.edges[1])
    expect(flow.labels).toContain("检测框")
  })

  it("blocks cycle creation when connecting downstream back to upstream", () => {
    const start = createNode("start", { x: 60, y: 180 }, [])
    const gdino = createNode("groundingdino", { x: 380, y: 180 }, [start])
    const vlm = createNode("vlm", { x: 700, y: 180 }, [start, gdino])
    let g: PipelineGraph = { version: 1, nodes: [start, gdino, vlm], edges: [] }
    g = connectNodesWithAutoBind(g, start.id, "out", gdino.id).graph
    g = connectNodesWithAutoBind(g, gdino.id, "out", vlm.id).graph

    const cyclic = connectNodesWithAutoBind(g, vlm.id, "out", gdino.id)
    expect(cyclic.error).toContain("循环")
  })

  it("supports multi-branch DAG with result_merge and compiles it as prelabel-compatible parallel DAG", () => {
    const start = createNode("start", { x: 60, y: 200 }, [])
    const dinov2 = createNode("dinov2", { x: 360, y: 80 }, [start])
    const gdino = createNode("groundingdino", { x: 360, y: 320 }, [start, dinov2])
    const merge = createNode("result_merge", { x: 700, y: 200 }, [start, dinov2, gdino])
    const end = createNode("end", { x: 1020, y: 200 }, [start, dinov2, gdino, merge])
    let g: PipelineGraph = {
      version: 1,
      nodes: [start, dinov2, gdino, merge, end],
      edges: [],
    }
    g = connectNodesWithAutoBind(g, start.id, "out", dinov2.id).graph
    g = connectNodesWithAutoBind(g, start.id, "out", gdino.id).graph
    g = connectNodesWithAutoBind(g, dinov2.id, "out", merge.id).graph
    g = connectNodesWithAutoBind(g, gdino.id, "out", merge.id).graph
    g = connectNodesWithAutoBind(g, merge.id, "out", end.id).graph

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps).toHaveLength(3)
    const mergeStep = val.prelabel.steps.find((s) => s.model === "result_merge")
    expect(mergeStep?.merge_source_steps).toEqual([0, 1])

    const laidOut = autoLayoutGraph(g)
    const startX = laidOut.nodes.find((n) => n.id === start.id)!.position.x
    const mergeX = laidOut.nodes.find((n) => n.id === merge.id)!.position.x
    const endX = laidOut.nodes.find((n) => n.id === end.id)!.position.x
    expect(startX).toBeLessThan(mergeX)
    expect(mergeX).toBeLessThan(endX)
  })

  it("converts prelabel linear steps into a valid prelabel-compatible visual pipeline graph", () => {
    const stepParams = { algorithm: "patchcore", score_threshold: 0.5, nested: { a: 1 } }
    const g = buildGraphFromPrelabelSteps(
      [
        {
          model: "anomalib",
          params: stepParams,
          service_id: 9,
        },
        {
          model: "vlm",
          params: { votes: 2, preset_id: 3 },
        },
        {
          model: "sam3",
          params: { mask_mode: "largest", tighten_boxes: true },
          node_id: 4,
          device: "cuda:1",
        },
      ],
      { hasInputBoxSource: false, targetDevice: "cuda:0" }
    )

    // Mutating caller params must not mutate built graph.
    stepParams.nested.a = 999
    const anomNode = g.nodes.find((n) => n.type === "anomalib")!
    expect((anomNode.params.nested as { a: number }).a).toBe(1)

    // VLM preset_id must be moved out of node.params into binding.vlm_preset_id.
    const vlmNode = g.nodes.find((n) => n.type === "vlm")!
    expect(vlmNode.binding?.mode).toBe("vlm_preset")
    expect(vlmNode.binding?.vlm_preset_id).toBe(3)
    expect("preset_id" in vlmNode.params).toBe(false)

    // Per-step node_id/device preserved on SAM3.
    const samNode = g.nodes.find((n) => n.type === "sam3")!
    expect(samNode.binding?.mode).toBe("node")
    expect(samNode.binding?.node_id).toBe(4)
    expect(samNode.binding?.device).toBe("cuda:1")

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps).toHaveLength(3)
    expect(val.prelabel.steps[0].service_id).toBe(9)
    expect(val.prelabel.steps[1].params.preset_id).toBe(3)
    expect(val.prelabel.steps[2].node_id).toBe(4)
    expect(val.prelabel.steps[2].device).toBe("cuda:1")
    expect(val.prelabel.default_target_node_id).toBe(4)
    expect(val.prelabel.default_device).toBe("cuda:1")
    expect(val.prelabel.produces_heatmaps).toBe(true)
    expect(val.prelabel.produces_masks).toBe(true)
    expect(val.prelabel.uses_vlm).toBe(true)
  })

  it("autoLayoutGraph spaces 5+ parallel branches cleanly without vertical overlap", () => {
    const start = createNode("start", { x: 0, y: 0 }, [])
    const branches = [
      createNode("dinov2", { x: 0, y: 0 }, [start]),
      createNode("anomalib", { x: 0, y: 0 }, [start]),
      createNode("groundingdino", { x: 0, y: 0 }, [start]),
      createNode("yolo", { x: 0, y: 0 }, [start]),
      createNode("locateanything", { x: 0, y: 0 }, [start]),
    ]
    // Ensure unique IDs
    branches.forEach((b, i) => {
      b.id = `branch_${i}`
    })
    const g: PipelineGraph = {
      version: 1,
      nodes: [start, ...branches],
      edges: [
        ...branches.map((b, i) => ({
          id: `e_${i}`,
          source: start.id,
          source_handle: "out" as const,
          target: b.id,
          target_handle: "in" as const,
        })),
        // Defensive: self-loop should not break layout
        {
          id: "self_loop",
          source: branches[0].id,
          source_handle: "out" as const,
          target: branches[0].id,
          target_handle: "in" as const,
        },
      ],
    }

    const laidOut = autoLayoutGraph(g)
    const ys = branches
      .map((b) => laidOut.nodes.find((n) => n.id === b.id)!.position.y)
      .sort((a, b) => a - b)
    expect(ys[0]).toBeGreaterThanOrEqual(56)
    for (let i = 1; i < ys.length; i++) {
      expect(ys[i] - ys[i - 1]).toBeGreaterThanOrEqual(200)
    }
  })

  it("connectNodesWithAutoBind avoids result_merge slot overwrites, respects static inputs, and avoids enabling disconnected start.ok_samples", () => {
    const start = createNode("start", { x: 60, y: 180 }, [])
    const gd1 = createNode("groundingdino", { x: 360, y: 80 }, [start])
    const gd2 = createNode("groundingdino", { x: 360, y: 240 }, [start, gd1])
    const gd3 = createNode("groundingdino", { x: 360, y: 400 }, [start, gd1, gd2])
    const merge = createNode("result_merge", { x: 700, y: 200 }, [start, gd1, gd2, gd3])
    // Simulate boxes_1 and boxes_3 bound, boxes_2 deleted
    merge.inputs = {
      boxes_1: { mode: "ref", source_node_id: gd1.id, source_output: "boxes" },
      boxes_3: { mode: "ref", source_node_id: gd2.id, source_output: "boxes" },
    }
    let g: PipelineGraph = {
      version: 1,
      nodes: [start, gd1, gd2, gd3, merge],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: gd1.id, target_handle: "in" },
        { id: "e2", source: start.id, source_handle: "out", target: gd2.id, target_handle: "in" },
        { id: "e3", source: start.id, source_handle: "out", target: gd3.id, target_handle: "in" },
        { id: "e4", source: gd1.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e5", source: gd2.id, source_handle: "out", target: merge.id, target_handle: "in" },
      ],
    }

    // Connecting gd3 must NOT overwrite boxes_3!
    g = connectNodesWithAutoBind(g, gd3.id, "out", merge.id).graph
    const updatedMerge = g.nodes.find((n) => n.id === merge.id)!
    expect(updatedMerge.inputs.boxes_1?.source_node_id).toBe(gd1.id)
    expect(updatedMerge.inputs.boxes_3?.source_node_id).toBe(gd2.id)
    expect(Object.keys(updatedMerge.inputs)).toHaveLength(3)
    expect(Object.values(updatedMerge.inputs).some((b) => b.source_node_id === gd3.id)).toBe(true)

    // nextMultiInputKey picks the smallest unused slot without colliding with existing keys
    expect(nextMultiInputKey(["boxes_1", "boxes_3", "boxes_10"], "boxes_")).toBe("boxes_2")
    expect(nextMultiInputKey(["boxes_1", "boxes_2", "boxes_3"], "boxes_")).toBe("boxes_4")

    // Disconnected node connecting to dinov2 must NOT enable start.ok_samples
    const start2 = createNode("start", { x: 60, y: 180 }, [])
    const stray = createNode("groundingdino", { x: 360, y: 180 }, [start2])
    const dino = createNode("dinov2", { x: 660, y: 180 }, [start2, stray])
    const g2: PipelineGraph = { version: 1, nodes: [start2, stray, dino], edges: [] }
    const res2 = connectNodesWithAutoBind(g2, stray.id, "out", dino.id).graph
    const startOk = res2.nodes
      .find((n) => n.id === start2.id)!
      .outputs?.find((o) => o.key === "ok_samples")
    expect(startOk?.enabled).toBe(false)
  })

  it("matches backend validation & prelabel compilation rules for binding modes, cross-step boxes, if_else, and unknown node types", () => {
    // 1. Binding mode "auto" strips stale service/node/device/preset_id; "node" normalizes "0" -> "cuda:0"
    const start = createNode("start", { x: 60, y: 180 }, [])
    const gd = createNode("groundingdino", { x: 360, y: 180 }, [start])
    gd.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    gd.binding = { mode: "auto", service_id: 99, node_id: 88, device: "cuda:2" }

    const sam = createNode("sam3", { x: 660, y: 180 }, [start, gd])
    sam.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    sam.inputs.boxes = { mode: "ref", source_node_id: gd.id, source_output: "boxes" }
    sam.binding = { mode: "node", service_id: 99, node_id: 5, device: "0" }

    const vlm = createNode("vlm", { x: 960, y: 180 }, [start, gd, sam])
    vlm.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    vlm.inputs.boxes = { mode: "ref", source_node_id: sam.id, source_output: "boxes" }
    vlm.params = { ...vlm.params, preset_id: 999 }
    vlm.binding = { mode: "auto", vlm_preset_id: 77, service_id: 99, node_id: 5, device: "cuda:0" }

    const end = createNode("end", { x: 1260, y: 180 }, [start, gd, sam, vlm])
    end.inputs.final_boxes = { mode: "ref", source_node_id: vlm.id, source_output: "boxes" }

    const g: PipelineGraph = {
      version: 1,
      nodes: [start, gd, sam, vlm, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: gd.id, target_handle: "in" },
        { id: "e2", source: gd.id, source_handle: "out", target: sam.id, target_handle: "in" },
        { id: "e3", source: sam.id, source_handle: "out", target: vlm.id, target_handle: "in" },
        { id: "e4", source: vlm.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    }

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps[0].service_id).toBeUndefined()
    expect(val.prelabel.steps[0].node_id).toBeUndefined()
    expect(val.prelabel.steps[1].service_id).toBeUndefined()
    expect(val.prelabel.steps[1].node_id).toBe(5)
    expect(val.prelabel.steps[1].device).toBe("cuda:0")
    expect(val.prelabel.default_target_node_id).toBe(5)
    expect(val.prelabel.default_device).toBe("cuda:0")
    expect("preset_id" in val.prelabel.steps[2].params).toBe(false)
    expect(val.prelabel.steps[2].service_id).toBeUndefined()

    // 2. Step reading non-Start image (sam.mask_overlay) -> incompatible with prelabel
    const gNonStartImg: PipelineGraph = JSON.parse(JSON.stringify(g))
    const samOverlay = gNonStartImg.nodes[2].outputs.find((o) => o.key === "mask_overlay")
    if (samOverlay) samOverlay.enabled = true
    gNonStartImg.nodes[3].inputs.image = {
      mode: "ref",
      source_node_id: sam.id,
      source_output: "mask_overlay",
    }
    const valNonStartImg = validateGraphClient(gNonStartImg)
    expect(valNonStartImg.valid).toBe(true)
    expect(valNonStartImg.prelabel_compatible).toBe(false)

    // 3. Static on non-primitive, invalid device, box_filter min_score > max_score, if_else type mismatch
    const badStart = createNode("start", { x: 60, y: 180 }, [])
    badStart.outputs = [
      { key: "image", label: "图", type: "text", enabled: true },
      { key: "batch_id", label: "批次", type: "text", enabled: true },
    ]
    const badGd = createNode("groundingdino", { x: 360, y: 180 }, [badStart])
    badGd.inputs.image = { mode: "static", static_value: "x" }
    badGd.binding = { mode: "node", device: "tpu:0" }
    const badBf = createNode("box_filter", { x: 660, y: 180 }, [badStart, badGd])
    badBf.inputs.boxes = { mode: "ref", source_node_id: badGd.id, source_output: "boxes" }
    badBf.params = { min_score: 0.9, max_score: 0.2 }
    const badIf = createNode("if_else", { x: 960, y: 180 }, [badStart, badGd, badBf])
    badIf.params = {
      logical_operator: "xor",
      conditions: [
        { id: "c1", source_node_id: badStart.id, source_output: "batch_id", operator: "gt", value: "10" },
        { id: "c2", source_node_id: badBf.id, source_output: "box_count", operator: "gte", value: "not-a-num" },
      ],
    }
    const badEnd = createNode("end", { x: 1260, y: 180 }, [badStart, badGd, badBf, badIf])
    badEnd.outputs = [{ key: "final_boxes", label: "输出", type: "boxes", enabled: false }]
    const gBad: PipelineGraph = {
      version: 1,
      nodes: [badStart, badGd, badBf, badIf, badEnd],
      edges: [
        { id: "e1_ok", source: badStart.id, source_handle: "out", target: badGd.id, target_handle: "in" },
        { id: "e1", source: badStart.id, source_handle: "true", target: badGd.id, target_handle: "bad" as "in" },
        { id: "e2", source: badGd.id, source_handle: "out", target: badBf.id, target_handle: "in" },
        { id: "e3", source: badBf.id, source_handle: "out", target: badIf.id, target_handle: "in" },
        { id: "e4", source: badIf.id, source_handle: "true", target: badEnd.id, target_handle: "in" },
      ],
    }
    const valBad = validateGraphClient(gBad)
    const errCodes = new Set(valBad.errors.map((e) => e.code))
    expect(errCodes.has("start_invalid_image_type")).toBe(true)
    expect(errCodes.has("invalid_source_handle")).toBe(true)
    expect(errCodes.has("invalid_target_handle")).toBe(true)
    expect(errCodes.has("static_not_supported")).toBe(true)
    expect(errCodes.has("invalid_device")).toBe(true)
    expect(errCodes.has("invalid_param_range")).toBe(true)
    expect(errCodes.has("ifelse_invalid_logic")).toBe(true)
    expect(errCodes.has("ifelse_type_mismatch")).toBe(true)
    expect(errCodes.has("ifelse_invalid_value")).toBe(true)
    expect(valBad.warnings.some((w) => w.code === "end_no_outputs")).toBe(true)

    // 4. Unknown node type does not crash catalog helpers or validator
    const unknownType = "future_custom_node" as never
    expect(getNodeSpec(unknownType).type).toBe(unknownType)
    expect(getNodeAccent(unknownType)).toBeDefined()
    expect(getNodeIcon(unknownType)).toBeDefined()
    const valUnknown = validateGraphClient({
      version: 1,
      nodes: [
        createNode("start", { x: 0, y: 0 }, []),
        { id: "u1", type: unknownType, title: "Future", position: { x: 200, y: 0 }, inputs: {}, outputs: [], params: {} },
      ],
      edges: [],
    })
    expect(valUnknown.errors.some((e) => e.code === "unknown_node_type")).toBe(true)
  })

  it("compiles new 2026 models (LLMDet + SAM 2.1, MuSc zero-OK, SAM 3 PCS text, SubspaceAD zero-shot)", () => {
    const llmdetSam2 = buildGraphFromPrelabelSteps([
      { model: "llmdet", params: { caption: "scratch . dent" } },
      { model: "sam2", params: { tighten_boxes: true } },
    ])
    const v1 = validateGraphClient(llmdetSam2)
    expect(v1.valid).toBe(true)
    expect(v1.prelabel_compatible).toBe(true)
    expect(v1.prelabel.needs_ok_samples).toBe(false)
    expect(v1.prelabel.produces_masks).toBe(true)
    expect(v1.prelabel.steps.map((s) => s.model)).toEqual(["llmdet", "sam2"])

    const muscGraph = buildGraphFromPrelabelSteps([
      { model: "musc", params: { batch_size: 16 } },
    ])
    const v2 = validateGraphClient(muscGraph)
    expect(v2.valid).toBe(true)
    expect(v2.prelabel_compatible).toBe(true)
    expect(v2.prelabel.needs_ok_samples).toBe(false)
    expect(v2.prelabel.produces_heatmaps).toBe(true)

    const sam3Pcs = buildGraphFromPrelabelSteps([
      { model: "sam3", params: { prompt_mode: "text", text_prompt: "scratch" } },
    ])
    const v3 = validateGraphClient(sam3Pcs)
    expect(v3.valid).toBe(true)
    expect(v3.prelabel_compatible).toBe(true)
    expect(v3.prelabel.needs_input_boxes).toBe(false)
    expect(v3.prelabel.produces_masks).toBe(true)

    const subspaceZeroShot = buildGraphFromPrelabelSteps([
      { model: "dinov2", params: { method: "subspacead", batch_zero_shot: true } },
    ])
    const v4 = validateGraphClient(subspaceZeroShot)
    expect(v4.valid).toBe(true)
    expect(v4.prelabel_compatible).toBe(true)
    expect(v4.prelabel.needs_ok_samples).toBe(false)
    expect(v4.prelabel.produces_heatmaps).toBe(true)
  })

  it("evaluates mode-aware isNodeInputRequired and validates linear points alignment", () => {
    const start = createNode("start", { x: 60, y: 180 }, [])

    // 1. Anomalib WinCLIP vs PatchCore & DINOv2 memory_bank vs SubspaceAD zero-shot
    const anom = createNode("anomalib", { x: 360, y: 180 }, [start])
    const anomOkSlot = getNodeSpec("anomalib").inputs.find((i) => i.key === "ok_samples")!
    expect(isNodeInputRequired(anom, anomOkSlot)).toBe(true)
    anom.params = { ...anom.params, algorithm: "winclip" }
    expect(isNodeInputRequired(anom, anomOkSlot)).toBe(false)

    const dino = createNode("dinov2", { x: 360, y: 180 }, [start])
    const dinoOkSlot = getNodeSpec("dinov2").inputs.find((i) => i.key === "ok_samples")!
    dino.params = { method: "subspacead", batch_zero_shot: true }
    expect(isNodeInputRequired(dino, dinoOkSlot)).toBe(false)
    dino.params = { method: "memory_bank", batch_zero_shot: true }
    expect(isNodeInputRequired(dino, dinoOkSlot)).toBe(true)

    // 2. SAM 3 box mode vs point mode & YOLOE-26 visual mode
    const sam3 = createNode("sam3", { x: 660, y: 180 }, [start])
    const sam3BoxSlot = getNodeSpec("sam3").inputs.find((i) => i.key === "boxes")!
    sam3.inputs.points = { mode: "ref", source_node_id: "vlm_1", source_output: "points" }
    sam3.params = { prompt_mode: "box" }
    expect(isNodeInputRequired(sam3, sam3BoxSlot)).toBe(true)
    sam3.params = { prompt_mode: "point" }
    expect(isNodeInputRequired(sam3, sam3BoxSlot)).toBe(false)
    sam3.params = { prompt_mode: "text" }
    expect(isNodeInputRequired(sam3, sam3BoxSlot)).toBe(false)

    const yoloe = createNode("yoloe26", { x: 360, y: 180 }, [start])
    const yoloeBoxSlot = getNodeSpec("yoloe26").inputs.find((i) => i.key === "boxes")!
    yoloe.params = { prompt_mode: "text" }
    expect(isNodeInputRequired(yoloe, yoloeBoxSlot)).toBe(false)
    yoloe.params = { prompt_mode: "visual" }
    expect(isNodeInputRequired(yoloe, yoloeBoxSlot)).toBe(true)

    // 3. Linear points compilation: VLM(point) -> SAM2(points) compatible & forces use_points=true;
    //    non-adjacent points binding rejected for linear prelabel.
    const vlm = createNode("vlm", { x: 360, y: 180 }, [start])
    vlm.params = { ...vlm.params, task: "point", detect_prompt: "pinhole" }
    vlm.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    vlm.outputs = vlm.outputs.map((o) => (o.key === "points" ? { ...o, enabled: true } : o))

    const sam2 = createNode("sam2", { x: 660, y: 180 }, [start, vlm])
    sam2.params = { ...sam2.params, use_points: false }
    sam2.inputs = {
      image: { mode: "ref", source_node_id: start.id, source_output: "image" },
      points: { mode: "ref", source_node_id: vlm.id, source_output: "points" },
    }
    const end = createNode("end", { x: 960, y: 180 }, [start, vlm, sam2])
    end.inputs.final_boxes = { mode: "ref", source_node_id: sam2.id, source_output: "boxes" }

    const gPoints: PipelineGraph = {
      version: 1,
      nodes: [start, vlm, sam2, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: vlm.id, target_handle: "in" },
        { id: "e2", source: vlm.id, source_handle: "out", target: sam2.id, target_handle: "in" },
        { id: "e3", source: sam2.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    }
    const resPts = validateGraphClient(gPoints)
    expect(resPts.valid).toBe(true)
    expect(resPts.prelabel_compatible).toBe(true)
    expect(resPts.prelabel.steps[1].params.use_points).toBe(true)

    // Non-adjacent points: VLM -> LLMDet -> SAM2(points from VLM) compiles via points_source_step=0
    const ld = createNode("llmdet", { x: 510, y: 180 }, [start, vlm])
    ld.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    const gNonAdj: PipelineGraph = {
      version: 1,
      nodes: [start, vlm, ld, sam2, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: vlm.id, target_handle: "in" },
        { id: "e2", source: vlm.id, source_handle: "out", target: ld.id, target_handle: "in" },
        { id: "e3", source: ld.id, source_handle: "out", target: sam2.id, target_handle: "in" },
        { id: "e4", source: sam2.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    }
    const resNonAdj = validateGraphClient(gNonAdj)
    expect(resNonAdj.valid).toBe(true)
    expect(resNonAdj.prelabel_compatible).toBe(true)
    expect(resNonAdj.prelabel.steps[2].points_source_step).toBe(0)
  })

  it("compiles 3-branch parallel Python + result_merge DAG with disabled-branch skipping and roundtrip", () => {
    const start = createNode("start", { x: 40, y: 240 }, [])
    start.outputs = start.outputs.map((o) =>
      o.key === "ok_samples" || o.key === "ok_reference" ? { ...o, enabled: true } : o
    )
    const prep = createNode("opencv", { x: 340, y: 240 }, [start])
    prep.id = "py_prep"
    prep.title = "Python 前处理"
    prep.inputs = {
      image: { mode: "ref", source_node_id: start.id, source_output: "image" },
      ok_samples: { mode: "ref", source_node_id: start.id, source_output: "ok_samples" },
    }
    prep.outputs = prep.outputs.map((o) =>
      o.key === "ok_samples" ? { ...o, enabled: true } : o
    )

    const anom = createNode("anomalib", { x: 640, y: 240 }, [start, prep])
    anom.id = "anom"
    anom.inputs = {
      image: { mode: "ref", source_node_id: prep.id, source_output: "image" },
      ok_samples: { mode: "ref", source_node_id: prep.id, source_output: "ok_samples" },
    }

    const pySam = createNode("opencv", { x: 940, y: 60 }, [start, prep, anom])
    pySam.id = "py_sam_prompt"
    pySam.title = "Python SAM 提示框"
    pySam.inputs = {
      image: { mode: "ref", source_node_id: prep.id, source_output: "image" },
      heatmap: { mode: "ref", source_node_id: anom.id, source_output: "heatmap" },
    }
    pySam.outputs = pySam.outputs.map((o) => (o.key === "masks" ? { ...o, enabled: true } : o))

    const sam3 = createNode("sam3", { x: 1240, y: 60 }, [start, prep, anom, pySam])
    sam3.id = "sam3"
    sam3.inputs = {
      image: { mode: "ref", source_node_id: prep.id, source_output: "image" },
      boxes: { mode: "ref", source_node_id: pySam.id, source_output: "boxes" },
    }

    const pyHeat = createNode("opencv", { x: 1090, y: 240 }, [start, prep, anom, pySam, sam3])
    pyHeat.id = "py_heat"
    pyHeat.title = "Python heat 热核直出"
    pyHeat.inputs = {
      image: { mode: "ref", source_node_id: prep.id, source_output: "image" },
      heatmap: { mode: "ref", source_node_id: anom.id, source_output: "heatmap" },
    }
    pyHeat.outputs = pyHeat.outputs.map((o) => (o.key === "masks" ? { ...o, enabled: true } : o))

    const pyVis = createNode("opencv", { x: 1090, y: 420 }, [start, prep, anom, pySam, sam3, pyHeat])
    pyVis.id = "py_vis"
    pyVis.title = "Python vis 阈值二值化"
    pyVis.inputs = {
      image: { mode: "ref", source_node_id: prep.id, source_output: "image" },
      heatmap: { mode: "ref", source_node_id: anom.id, source_output: "heatmap" },
    }
    pyVis.outputs = pyVis.outputs.map((o) => (o.key === "masks" ? { ...o, enabled: true } : o))

    const merge = createNode("result_merge", { x: 1540, y: 240 }, [
      start, prep, anom, pySam, sam3, pyHeat, pyVis,
    ])
    merge.id = "merge"
    merge.inputs = {
      boxes_1: { mode: "ref", source_node_id: sam3.id, source_output: "boxes" },
      boxes_2: { mode: "ref", source_node_id: pyHeat.id, source_output: "boxes" },
      boxes_3: { mode: "ref", source_node_id: pyVis.id, source_output: "boxes" },
    }
    merge.params = {
      strategy: "mask_union",
      min_area: 40,
      enabled_inputs: { boxes_1: true, boxes_2: true, boxes_3: false },
      branch_labels: { boxes_1: "mask", boxes_2: "heat", boxes_3: "vis" },
    }

    const end = createNode("end", { x: 1840, y: 240 }, [
      start, prep, anom, pySam, sam3, pyHeat, pyVis, merge,
    ])
    end.inputs.final_boxes = { mode: "ref", source_node_id: merge.id, source_output: "boxes" }

    const g: PipelineGraph = {
      version: 1,
      nodes: [start, prep, anom, pySam, sam3, pyHeat, pyVis, merge, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: prep.id, target_handle: "in" },
        { id: "e2", source: prep.id, source_handle: "out", target: anom.id, target_handle: "in" },
        { id: "e3", source: anom.id, source_handle: "out", target: pySam.id, target_handle: "in" },
        { id: "e4", source: pySam.id, source_handle: "out", target: sam3.id, target_handle: "in" },
        { id: "e5", source: anom.id, source_handle: "out", target: pyHeat.id, target_handle: "in" },
        { id: "e6", source: anom.id, source_handle: "out", target: pyVis.id, target_handle: "in" },
        { id: "e7", source: sam3.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e8", source: pyHeat.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e9", source: pyVis.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e10", source: merge.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    }

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps).toHaveLength(7)
    expect(val.prelabel.produces_masks).toBe(true)
    const visStep = val.prelabel.steps.find((s) => s.node_key === "py_vis")
    const samStep = val.prelabel.steps.find((s) => s.node_key === "sam3")
    expect(visStep?.disabled).toBe(true)
    expect(samStep?.disabled).toBeFalsy()

    // Roundtrip through buildGraphFromPrelabelSteps produces a valid parallel DAG
    const rebuilt = buildGraphFromPrelabelSteps(val.prelabel.steps)
    const rebuiltVal = validateGraphClient(rebuilt)
    expect(rebuiltVal.valid).toBe(true)
    expect(rebuiltVal.prelabel_compatible).toBe(true)
    expect(rebuiltVal.prelabel.steps.some((s) => s.model === "result_merge")).toBe(true)

    // All branches disabled -> validation error merge_all_disabled
    const gAllOff: PipelineGraph = JSON.parse(JSON.stringify(g))
    const mNode = gAllOff.nodes.find((n) => n.id === "merge")!
    mNode.params.enabled_inputs = { boxes_1: false, boxes_2: false, boxes_3: false }
    const valAllOff = validateGraphClient(gAllOff)
    expect(valAllOff.valid).toBe(false)
    expect(valAllOff.errors.some((e) => e.code === "merge_all_disabled")).toBe(true)
  })

  it("validates OpenCV node contract, compiles intermediate image/ok_samples routing, and supports custom scalars in if_else", () => {
    const cvSpec = getNodeSpec("opencv")
    expect(cvSpec.is_prelabel_model).toBe(true)
    expect(cvSpec.is_local_model).toBe(true)

    // 1. OpenCV(image + ok_samples) -> Anomalib -> VLM(start.image) compiles with image_source_step & process_ok_samples
    const start = createNode("start", { x: 60, y: 180 }, [])
    start.outputs = start.outputs.map((o) =>
      o.key === "ok_samples" || o.key === "ok_reference" ? { ...o, enabled: true } : o
    )
    const cv = createNode("opencv", { x: 360, y: 180 }, [start])
    cv.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    cv.inputs.ok_samples = { mode: "ref", source_node_id: start.id, source_output: "ok_samples" }
    cv.inputs.prompt = { mode: "static", static_value: "crop_center" }
    cv.outputs = cv.outputs.map((o) =>
      o.key === "ok_samples" || o.key === "heatmap" ? { ...o, enabled: true } : o
    )
    cv.outputs.push({
      key: "blur_var",
      label: "清晰度",
      type: "number",
      enabled: true,
      builtin: false,
    })

    const anom = createNode("anomalib", { x: 660, y: 180 }, [start, cv])
    anom.inputs.image = { mode: "ref", source_node_id: cv.id, source_output: "image" }
    anom.inputs.ok_samples = { mode: "ref", source_node_id: cv.id, source_output: "ok_samples" }

    const end = createNode("end", { x: 960, y: 180 }, [start, cv, anom])
    end.inputs.final_boxes = { mode: "ref", source_node_id: anom.id, source_output: "boxes" }

    const g: PipelineGraph = {
      version: 1,
      nodes: [start, cv, anom, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: cv.id, target_handle: "in" },
        { id: "e2", source: cv.id, source_handle: "out", target: anom.id, target_handle: "in" },
        { id: "e3", source: anom.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    }
    const res = validateGraphClient(g)
    expect(res.valid).toBe(true)
    expect(res.prelabel_compatible).toBe(true)
    expect(res.prelabel.steps).toHaveLength(2)
    expect(res.prelabel.steps[0].model).toBe("opencv")
    expect(res.prelabel.steps[0].process_ok_samples).toBe(true)
    expect(res.prelabel.steps[0].params.prompt).toBe("crop_center")
    expect(res.prelabel.steps[1].image_source_step).toBe(0)
    expect(res.prelabel.steps[1].ok_samples_source_step).toBe(0)
    expect(res.prelabel.needs_ok_samples).toBe(true)
    expect(res.prelabel.produces_heatmaps).toBe(true)

    // 2. Roundtrip via buildGraphFromPrelabelSteps preserves image_source_step & ok_samples_source_step
    const rebuilt = buildGraphFromPrelabelSteps(res.prelabel.steps)
    const rebuiltVal = validateGraphClient(rebuilt)
    expect(rebuiltVal.valid).toBe(true)
    expect(rebuiltVal.prelabel_compatible).toBe(true)
    expect(rebuiltVal.prelabel.steps[0].process_ok_samples).toBe(true)
    expect(rebuiltVal.prelabel.steps[1].image_source_step).toBe(0)
    expect(rebuiltVal.prelabel.steps[1].ok_samples_source_step).toBe(0)

    // 3. Invalid empty code, timeout > 120, and service binding are caught
    const badCv = createNode("opencv", { x: 360, y: 180 }, [start])
    badCv.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    badCv.params = { code: "   ", timeout_seconds: 180 }
    badCv.binding = { mode: "service", service_id: 1 }
    const badVal = validateGraphClient({
      version: 1,
      nodes: [start, badCv, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: badCv.id, target_handle: "in" },
        { id: "e2", source: badCv.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    })
    const codes = new Set(badVal.errors.map((e) => e.code))
    expect(codes.has("opencv_empty_code")).toBe(true)
    expect(codes.has("invalid_param_range")).toBe(true)
    expect(codes.has("opencv_service_not_supported")).toBe(true)

    // 4. OpenCV binding Start.ok_reference sets needs_ok_samples=true matching Go compilePrelabel
    const refCv = createNode("opencv", { x: 360, y: 180 }, [start])
    refCv.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    refCv.inputs.ok_reference = {
      mode: "ref",
      source_node_id: start.id,
      source_output: "ok_reference",
    }
    const endRef = createNode("end", { x: 660, y: 180 }, [start, refCv])
    endRef.inputs.final_boxes = {
      mode: "ref",
      source_node_id: refCv.id,
      source_output: "boxes",
    }
    const refVal = validateGraphClient({
      version: 1,
      nodes: [start, refCv, endRef],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: refCv.id, target_handle: "in" },
        { id: "e2", source: refCv.id, source_handle: "out", target: endRef.id, target_handle: "in" },
      ],
    })
    expect(refVal.valid).toBe(true)
    expect(refVal.prelabel_compatible).toBe(true)
    expect(refVal.prelabel.needs_ok_samples).toBe(true)
  })

  it("compiles YOLO leak-mining triage DAG with domain_group, if_else route_guards, and auto_bootstrap_ok", () => {
    const start = createNode("start", { x: 40, y: 200 }, [])
    const dg = createNode("domain_group", { x: 260, y: 200 }, [start])
    dg.id = "domain"
    dg.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }

    const yolo = createNode("yolo", { x: 480, y: 200 }, [start, dg])
    yolo.id = "yolo_1"
    yolo.inputs.image = { mode: "ref", source_node_id: dg.id, source_output: "image" }
    yolo.binding = { mode: "warehouse_model", warehouse_model_id: 9 }

    const cond = createNode("if_else", { x: 700, y: 200 }, [start, dg, yolo])
    cond.id = "if_yolo"
    cond.params = {
      logical_operator: "and",
      conditions: [
        { id: "c1", source_node_id: yolo.id, source_output: "box_count", operator: "gt", value: "0" },
      ],
    }

    const vlmYolo = createNode("vlm", { x: 960, y: 80 }, [start, dg, yolo, cond])
    vlmYolo.id = "vlm_yolo"
    vlmYolo.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }
    vlmYolo.inputs.boxes = { mode: "ref", source_node_id: yolo.id, source_output: "boxes" }
    vlmYolo.params = { ...vlmYolo.params, review_protocol: "context_3img", drop_rejected: false, preserve_labels: true }

    const dino = createNode("dinov2", { x: 960, y: 320 }, [start, dg, yolo, cond, vlmYolo])
    dino.id = "dino_boot"
    dino.inputs.image = { mode: "ref", source_node_id: dg.id, source_output: "image" }
    dino.params = { ...dino.params, auto_bootstrap_ok: true, group_by: "domain_group" }

    const merge = createNode("result_merge", { x: 1220, y: 200 }, [start, dg, yolo, cond, vlmYolo, dino])
    merge.id = "triage_merge"
    merge.inputs = {
      boxes_1: { mode: "ref", source_node_id: vlmYolo.id, source_output: "boxes" },
      boxes_2: { mode: "ref", source_node_id: dino.id, source_output: "boxes" },
    }
    merge.params = { ...merge.params, strategy: "triage_merge" }

    const end = createNode("end", { x: 1460, y: 200 }, [start, dg, yolo, cond, vlmYolo, dino, merge])
    end.inputs.final_boxes = { mode: "ref", source_node_id: merge.id, source_output: "boxes" }

    const val = validateGraphClient({
      version: 1,
      nodes: [start, dg, yolo, cond, vlmYolo, dino, merge, end],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: dg.id, target_handle: "in" },
        { id: "e2", source: dg.id, source_handle: "out", target: yolo.id, target_handle: "in" },
        { id: "e3", source: yolo.id, source_handle: "out", target: cond.id, target_handle: "in" },
        { id: "e4", source: cond.id, source_handle: "true", target: vlmYolo.id, target_handle: "in" },
        { id: "e5", source: cond.id, source_handle: "false", target: dino.id, target_handle: "in" },
        { id: "e6", source: vlmYolo.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e7", source: dino.id, source_handle: "out", target: merge.id, target_handle: "in" },
        { id: "e8", source: merge.id, source_handle: "out", target: end.id, target_handle: "in" },
      ],
    })

    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.needs_ok_samples).toBe(false)
    const yoloStep = val.prelabel.steps.find((s) => s.node_key === "yolo_1")!
    expect(yoloStep.params.model_id).toBe(9)
    const ifStep = val.prelabel.steps.find((s) => s.node_key === "if_yolo")!
    expect(ifStep.params.compiled_conditions).toEqual([
      { source_step_index: yoloStep.step_index, source_output: "box_count", operator: "gt", value: "0" },
    ])
    const vlmStep = val.prelabel.steps.find((s) => s.node_key === "vlm_yolo")!
    const dinoStep = val.prelabel.steps.find((s) => s.node_key === "dino_boot")!
    const mergeStep = val.prelabel.steps.find((s) => s.node_key === "triage_merge")!
    expect(vlmStep.route_guards).toEqual([{ if_step_index: ifStep.step_index, branch: "true" }])
    expect(dinoStep.route_guards).toEqual([{ if_step_index: ifStep.step_index, branch: "false" }])
    expect(mergeStep.route_guards).toBeUndefined()
    expect(val.prelabel.steps.every((s) => !s.disabled)).toBe(true)
    expect(dg.params.mode).toBe("folder_and_visual")

    // Round-trip: saving compiled prelabel steps back into a visual PipelineGraph preserves
    // domain_group, YOLO warehouse_model binding, if_else conditions, and branch route_guards.
    const rebuilt = buildGraphFromPrelabelSteps(val.prelabel.steps)
    const rebuiltVal = validateGraphClient(rebuilt)
    expect(rebuiltVal.valid).toBe(true)
    expect(rebuiltVal.prelabel_compatible).toBe(true)
    expect(rebuiltVal.prelabel.steps).toHaveLength(val.prelabel.steps.length)
    const rebuiltYolo = rebuilt.nodes.find((n) => n.type === "yolo")!
    expect(rebuiltYolo.binding?.mode).toBe("warehouse_model")
    expect(rebuiltYolo.binding?.warehouse_model_id).toBe(9)
    const rebuiltVlmStep = rebuiltVal.prelabel.steps.find((s) => s.model === "vlm")!
    const rebuiltDinoStep = rebuiltVal.prelabel.steps.find((s) => s.model === "dinov2")!
    const rebuiltIfStep = rebuiltVal.prelabel.steps.find((s) => s.model === "if_else")!
    expect(rebuiltVlmStep.route_guards).toEqual([{ if_step_index: rebuiltIfStep.step_index, branch: "true" }])
    expect(rebuiltDinoStep.route_guards).toEqual([{ if_step_index: rebuiltIfStep.step_index, branch: "false" }])
  })

  it("buildGraphFromPrelabelSteps round-trips 12-step yolo_leak_triage DAG preserving filter_a and dino_c < vlm ordering", () => {
    const steps = [
      { model: "domain_group" as const, title: "工况分组", params: { mode: "folder_and_visual" } },
      { model: "yolo" as const, title: "YOLO 初检", params: { model_id: 12, conf: 0.05 } },
      {
        model: "if_else" as const,
        title: "高置信分流",
        params: {
          logical_operator: "and",
          compiled_conditions: [{ source_step_index: 1, source_output: "max_conf", operator: "gte", value: "0.25" }],
        },
      },
      {
        model: "box_filter" as const,
        title: "桶 A 高置信过滤",
        params: { min_score: 0.25, max_score: 1.0, max_boxes: 100, drop_rejected: true },
        boxes_source_step: 1,
        route_guards: [{ if_step_index: 2, branch: "true" as const }],
      },
      {
        model: "if_else" as const,
        title: "灰带分流",
        params: {
          logical_operator: "and",
          compiled_conditions: [{ source_step_index: 1, source_output: "max_conf", operator: "gte", value: "0.05" }],
        },
        route_guards: [{ if_step_index: 2, branch: "false" as const }],
      },
      {
        model: "dinov2" as const,
        title: "桶 C1 记忆库",
        params: { auto_bootstrap_ok: true, group_by: "domain_group" },
        route_guards: [
          { if_step_index: 2, branch: "false" as const },
          { if_step_index: 4, branch: "false" as const },
        ],
      },
      {
        model: "opencv" as const,
        title: "桶 C2 边缘黑帽",
        params: { code: "def process(image, context):\n    return {'boxes': []}\n" },
        route_guards: [
          { if_step_index: 2, branch: "false" as const },
          { if_step_index: 4, branch: "false" as const },
        ],
      },
      {
        model: "result_merge" as const,
        title: "桶 C 融合",
        params: {
          strategy: "nms",
          prefer_consensus: true,
          enabled_inputs: { boxes_1: true, boxes_2: true },
        },
        merge_source_steps: [5, 6],
        route_guards: [
          { if_step_index: 2, branch: "false" as const },
          { if_step_index: 4, branch: "false" as const },
        ],
      },
      {
        model: "vlm" as const,
        title: "桶 A 复核",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          drop_rejected: false,
          preserve_labels: true,
          use_pseudo_ok_ref: true,
        },
        boxes_source_step: 3,
        route_guards: [{ if_step_index: 2, branch: "true" as const }],
      },
      {
        model: "vlm" as const,
        title: "桶 B 灰带",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          fixed_label: "Other",
          use_pseudo_ok_ref: true,
        },
        boxes_source_step: 1,
        route_guards: [
          { if_step_index: 2, branch: "false" as const },
          { if_step_index: 4, branch: "true" as const },
        ],
      },
      {
        model: "vlm" as const,
        title: "桶 C 终审",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          fixed_label: "Other",
          use_pseudo_ok_ref: true,
        },
        boxes_source_step: 7,
        route_guards: [
          { if_step_index: 2, branch: "false" as const },
          { if_step_index: 4, branch: "false" as const },
        ],
      },
      {
        model: "result_merge" as const,
        title: "三桶汇聚",
        params: {
          strategy: "concat",
          triage_merge: true,
          enabled_inputs: { boxes_1: true, boxes_2: true, boxes_3: true },
        },
        merge_source_steps: [8, 9, 10],
      },
    ]

    const graph = buildGraphFromPrelabelSteps(steps)
    const val = validateGraphClient(graph)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.needs_ok_samples).toBe(false)
    expect(val.prelabel.steps).toHaveLength(12)
    // Non-mask concat/triage_merge must not falsely wire masks output on End.
    const endNode = graph.nodes.find((n) => n.type === "end")!
    expect(endNode.outputs.some((o) => o.key === "masks")).toBe(false)

    const compiled = val.prelabel.steps
    const filterStep = compiled.find((s) => s.model === "box_filter")!
    const dinoStep = compiled.find((s) => s.model === "dinov2")!
    const cvStep = compiled.find((s) => s.model === "opencv")!
    const mergeCStep = compiled.find((s) => s.model === "result_merge" && s.title === "桶 C 融合")!
    const finalMerge = compiled[compiled.length - 1]
    const vlmSteps = compiled.filter((s) => s.model === "vlm")
    expect(vlmSteps).toHaveLength(3)
    expect(filterStep.route_guards).toHaveLength(1)
    expect(filterStep.route_guards![0].branch).toBe("true")
    expect(vlmSteps.find((s) => s.title === "桶 A 复核")!.boxes_source_step).toBe(filterStep.step_index)
    // Even after autoLayoutGraph, dino_c, cv_c, and merge_c must strictly precede all three VLM steps!
    for (const vlm of vlmSteps) {
      expect(dinoStep.step_index).toBeLessThan(vlm.step_index)
      expect(cvStep.step_index).toBeLessThan(vlm.step_index)
      expect(mergeCStep.step_index).toBeLessThan(vlm.step_index)
    }
    expect(mergeCStep.heatmap_source_step).toBeUndefined()
    expect(finalMerge.heatmap_source_step).toBeUndefined()
    expect(finalMerge.model).toBe("result_merge")
    expect(finalMerge.route_guards).toBeUndefined()
    expect(dinoStep.route_guards).toHaveLength(2)
    expect(dinoStep.route_guards!.map((g) => g.branch)).toEqual(["false", "false"])

    // Disabling DINOv2 (boxes_1) in merge_c must cleanly disable dino_c without staying pinned.
    const toggled = resolveDisabledDAGSteps(
      compiled.map((s) =>
        s.step_index === mergeCStep.step_index
          ? { ...s, params: { ...s.params, enabled_inputs: { boxes_1: false, boxes_2: true } } }
          : s
      )
    )
    expect(toggled[dinoStep.step_index].disabled).toBe(true)
    expect(toggled[cvStep.step_index].disabled).toBe(false)
  })

  it("buildGraphFromPrelabelSteps round-trips 16-step yolo_leak_triage_plane DAG with pre_roi, is_black_frame, Bucket A 0.65 gate, and white_bg_box_filter", () => {
    const steps = [
      {
        model: "opencv" as const,
        title: "前处理 · 黑帧拦截 + cam8 ROI",
        params: { code: "def run(inputs, params, ctx):\n    return {'boxes': []}\n" },
      },
      {
        model: "if_else" as const,
        title: "纯黑帧拦截",
        params: {
          logical_operator: "and",
          compiled_conditions: [
            { source_step_index: 0, source_output: "is_black_frame", operator: "is_true", value: "" },
          ],
        },
      },
      {
        model: "box_filter" as const,
        title: "纯黑帧隔离",
        params: { min_score: 1.0, max_score: 1.0, max_boxes: 1, drop_rejected: true },
        boxes_source_step: 0,
        route_guards: [{ if_step_index: 1, branch: "true" as const }],
      },
      {
        model: "domain_group" as const,
        title: "工况分组 64",
        params: { mode: "folder_and_visual", max_clusters: 64, clusters_per_folder: 4 },
        image_source_step: 0,
        route_guards: [{ if_step_index: 1, branch: "false" as const }],
      },
      {
        model: "yolo" as const,
        title: "单模型 YOLO 初筛",
        params: { model_id: 9, conf: 0.05, imgsz: 640 },
        image_source_step: 0,
        route_guards: [{ if_step_index: 1, branch: "false" as const }],
      },
      {
        model: "if_else" as const,
        title: "桶 A 分流",
        params: {
          logical_operator: "and",
          compiled_conditions: [
            { source_step_index: 4, source_output: "max_conf", operator: "gte", value: "0.25" },
          ],
        },
        route_guards: [{ if_step_index: 1, branch: "false" as const }],
      },
      {
        model: "if_else" as const,
        title: "桶 A 0.65 门控",
        params: {
          logical_operator: "and",
          compiled_conditions: [
            { source_step_index: 4, source_output: "max_conf", operator: "gte", value: "0.65" },
          ],
        },
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "true" as const },
        ],
      },
      {
        model: "if_else" as const,
        title: "桶 B 分流",
        params: {
          logical_operator: "and",
          compiled_conditions: [
            { source_step_index: 4, source_output: "max_conf", operator: "gte", value: "0.05" },
          ],
        },
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "false" as const },
        ],
      },
      {
        model: "box_filter" as const,
        title: "桶 A1 高信直通 P2a",
        params: { min_score: 0.25, max_score: 1.0, max_boxes: 100, drop_rejected: true },
        boxes_source_step: 4,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "true" as const },
          { if_step_index: 6, branch: "true" as const },
        ],
      },
      {
        model: "box_filter" as const,
        title: "桶 A2 中信过滤",
        params: { min_score: 0.25, max_score: 1.0, max_boxes: 100, drop_rejected: true },
        boxes_source_step: 4,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "true" as const },
          { if_step_index: 6, branch: "false" as const },
        ],
      },
      {
        model: "dinov2" as const,
        title: "桶 C DINOv2",
        params: { auto_bootstrap_ok: true, group_by: "domain_group", de_reflection: false },
        image_source_step: 0,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "false" as const },
          { if_step_index: 7, branch: "false" as const },
        ],
      },
      {
        model: "opencv" as const,
        title: "桶 C 白边后滤",
        params: {
          code: "def run(inputs, params, ctx):\n    return {'boxes': inputs['boxes']}\n",
          skip_if_no_boxes: true,
        },
        boxes_source_step: 10,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "false" as const },
          { if_step_index: 7, branch: "false" as const },
        ],
      },
      {
        model: "vlm" as const,
        title: "桶 A2 中信 VLM",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          drop_rejected: false,
          preserve_labels: true,
          use_pseudo_ok_ref: true,
        },
        image_source_step: 0,
        boxes_source_step: 9,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "true" as const },
          { if_step_index: 6, branch: "false" as const },
        ],
      },
      {
        model: "vlm" as const,
        title: "桶 B 灰带 VLM",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          drop_rejected: true,
          fixed_label: "Other",
          use_pseudo_ok_ref: true,
        },
        image_source_step: 0,
        boxes_source_step: 4,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "false" as const },
          { if_step_index: 7, branch: "true" as const },
        ],
      },
      {
        model: "vlm" as const,
        title: "桶 C 不删框 VLM",
        params: {
          mode: "review",
          review_protocol: "context_3img",
          drop_rejected: false,
          fixed_label: "Other",
          use_pseudo_ok_ref: true,
        },
        image_source_step: 0,
        boxes_source_step: 11,
        route_guards: [
          { if_step_index: 1, branch: "false" as const },
          { if_step_index: 5, branch: "false" as const },
          { if_step_index: 7, branch: "false" as const },
        ],
      },
      {
        model: "result_merge" as const,
        title: "五路汇聚",
        params: {
          strategy: "concat",
          triage_merge: true,
          enabled_inputs: {
            boxes_1: true,
            boxes_2: true,
            boxes_3: true,
            boxes_4: true,
            boxes_5: true,
          },
        },
        merge_source_steps: [8, 12, 13, 14, 2],
      },
    ]

    const graph = buildGraphFromPrelabelSteps(steps)
    const val = validateGraphClient(graph)
    expect(val.errors).toEqual([])
    expect(val.warnings).toEqual([])
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.needs_ok_samples).toBe(false)
    expect(val.prelabel.steps).toHaveLength(16)

    const compiled = val.prelabel.steps
    const preStep = compiled[0]
    expect(preStep.model).toBe("opencv")
    const dinoStep = compiled.find((s) => s.model === "dinov2")!
    const whiteFilter = compiled.find((s) => s.title === "桶 C 白边后滤")!
    const vlmA = compiled.find((s) => s.title === "桶 A2 中信 VLM")!
    const vlmB = compiled.find((s) => s.title === "桶 B 灰带 VLM")!
    const vlmC = compiled.find((s) => s.title === "桶 C 不删框 VLM")!
    const finalMerge = compiled[compiled.length - 1]

    expect(vlmA.route_guards).toHaveLength(3)
    expect(vlmB.route_guards).toHaveLength(3)
    expect(vlmC.route_guards).toHaveLength(3)
    expect(vlmA.image_source_step).toBe(0)
    expect(vlmC.image_source_step).toBe(0)
    expect(whiteFilter.boxes_source_step).toBe(dinoStep.step_index)
    expect(whiteFilter.image_source_step).toBeUndefined()
    for (const vlm of [vlmA, vlmB, vlmC]) {
      expect(dinoStep.step_index).toBeLessThan(vlm.step_index)
      expect(whiteFilter.step_index).toBeLessThan(vlm.step_index)
    }
    expect(finalMerge.route_guards).toBeUndefined()
    expect(finalMerge.merge_source_steps).toHaveLength(5)

    // Auto-layout must leave generous horizontal & vertical clearance between ALL 18 cards
    // (including tall 5-input result_merge and multi-output opencv cards) with zero overlaps.
    for (let i = 0; i < graph.nodes.length; i++) {
      const a = graph.nodes[i]
      const hA = estimateCanvasNodeHeight(a)
      for (let j = i + 1; j < graph.nodes.length; j++) {
        const b = graph.nodes[j]
        const hB = estimateCanvasNodeHeight(b)
        const horizClear =
          a.position.x + CANVAS_NODE_WIDTH + 100 <= b.position.x ||
          b.position.x + CANVAS_NODE_WIDTH + 100 <= a.position.x
        const vertClear =
          a.position.y + hA + CANVAS_ROW_GAP <= b.position.y ||
          b.position.y + hB + CANVAS_ROW_GAP <= a.position.y
        expect(horizClear || vertClear).toBe(true)
      }
    }
  })

  it("autoLayoutGraph respects tall multi-input cards and places IF branch above ELSE branch", () => {
    const start = createNode("start", { x: 0, y: 0 }, [])
    const cond = createNode("if_else", { x: 0, y: 0 }, [start])
    const mergeTall = createNode("result_merge", { x: 0, y: 400 }, [start, cond])
    mergeTall.id = "merge_tall"
    mergeTall.inputs = {
      boxes_1: { mode: "ref", source_node_id: "a", source_output: "boxes" },
      boxes_2: { mode: "ref", source_node_id: "b", source_output: "boxes" },
      boxes_3: { mode: "ref", source_node_id: "c", source_output: "boxes" },
      boxes_4: { mode: "ref", source_node_id: "d", source_output: "boxes" },
      boxes_5: { mode: "ref", source_node_id: "e", source_output: "boxes" },
    }
    const filterBottom = createNode("box_filter", { x: 0, y: 0 }, [start, cond, mergeTall])
    filterBottom.id = "filter_bottom"

    const tallHeight = estimateCanvasNodeHeight(mergeTall)
    expect(tallHeight).toBeGreaterThanOrEqual(300)

    const laidOut = autoLayoutGraph({
      version: 1,
      nodes: [start, cond, mergeTall, filterBottom],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: cond.id, target_handle: "in" },
        { id: "e2", source: cond.id, source_handle: "true", target: mergeTall.id, target_handle: "in" },
        { id: "e3", source: cond.id, source_handle: "false", target: filterBottom.id, target_handle: "in" },
      ],
    })

    const condPos = laidOut.nodes.find((n) => n.id === cond.id)!.position
    const truePos = laidOut.nodes.find((n) => n.id === mergeTall.id)!.position
    const falsePos = laidOut.nodes.find((n) => n.id === filterBottom.id)!.position

    // Horizontal spacing must match CANVAS_COL_SPACING (>= 140px clear gap between 276px cards).
    expect(truePos.x - condPos.x).toBe(CANVAS_COL_SPACING)
    // IF (true) branch must sit above ELSE (false) branch even though its original y was larger,
    // and the vertical gap must clear the tall 5-input result_merge card height + CANVAS_ROW_GAP.
    expect(truePos.y).toBeLessThan(falsePos.y)
    expect(falsePos.y - (truePos.y + tallHeight)).toBeGreaterThanOrEqual(CANVAS_ROW_GAP)
  })
})

describe("pipeline canvas interaction helpers", () => {
  it("createPanViewportUpdater snapshots target coordinates eagerly so clearing panStateRef before React flushes never crashes", () => {
    const panStateRef: { current: CanvasPanState | null } = {
      current: {
        startClientX: 100,
        startClientY: 200,
        origX: 48,
        origY: 56,
      },
    }

    const updater = createPanViewportUpdater(panStateRef.current!, 135, 240)

    // Simulate pointerup / pointercancel / blur clearing the ref before React invokes the queued updater.
    panStateRef.current = null

    const prevViewport = { x: 48, y: 56, zoom: 0.92 }
    const nextViewport = updater(prevViewport)
    expect(nextViewport).toEqual({ x: 83, y: 96, zoom: 0.92 })

    // StrictMode / repeated invocation remains pure and returns the same reference when unchanged.
    expect(updater(prevViewport)).toEqual({ x: 83, y: 96, zoom: 0.92 })
    expect(updater(nextViewport)).toBe(nextViewport)
  })

  it("createPanViewportUpdater preserves concurrent zoom updates and ignores later mutations to the pan object", () => {
    const pan: CanvasPanState = {
      startClientX: 10,
      startClientY: 20,
      origX: 0,
      origY: 0,
    }
    const updater = createPanViewportUpdater(pan, 60, 80)
    pan.origX = 9999
    pan.origY = 9999

    expect(updater({ x: 0, y: 0, zoom: 1.25 })).toEqual({
      x: 50,
      y: 60,
      zoom: 1.25,
    })
  })

  it("shouldStartCanvasPan only enables panning for primary button on background or middle button", () => {
    expect(shouldStartCanvasPan(0, true)).toBe(true)
    expect(shouldStartCanvasPan(0, false)).toBe(false)
    expect(shouldStartCanvasPan(1, true)).toBe(true)
    expect(shouldStartCanvasPan(1, false)).toBe(true)
    // Right-click must not enter panning mode (contextmenu swallows pointerup).
    expect(shouldStartCanvasPan(2, true)).toBe(false)
    expect(shouldStartCanvasPan(2, false)).toBe(false)
  })
})
