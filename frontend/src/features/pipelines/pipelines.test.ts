import { describe, expect, it } from "vitest"

import {
  autoLayoutGraph,
  buildGraphFromPrelabelSteps,
  connectNodesWithAutoBind,
  createBlankGraph,
  createNode,
  describeEdgeDataFlows,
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

  it("supports multi-branch DAG with result_merge and marks it as non-linear DAG (valid, not prelabel compatible)", () => {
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
    expect(val.prelabel_compatible).toBe(false)
    expect(val.prelabel.reasons.length).toBeGreaterThan(0)

    const laidOut = autoLayoutGraph(g)
    const startX = laidOut.nodes.find((n) => n.id === start.id)!.position.x
    const mergeX = laidOut.nodes.find((n) => n.id === merge.id)!.position.x
    const endX = laidOut.nodes.find((n) => n.id === end.id)!.position.x
    expect(startX).toBeLessThan(mergeX)
    expect(mergeX).toBeLessThan(endX)
  })

  it("converts prelabel linear steps into a valid prelabel-compatible visual pipeline graph", () => {
    const g = buildGraphFromPrelabelSteps(
      [
        {
          model: "anomalib",
          params: { algorithm: "patchcore", score_threshold: 0.5 },
          service_id: 9,
        },
        {
          model: "vlm",
          params: { votes: 2, preset_id: 3 },
        },
        {
          model: "sam3",
          params: { mask_mode: "largest", tighten_boxes: true },
        },
      ],
      { hasInputBoxSource: false }
    )

    const val = validateGraphClient(g)
    expect(val.valid).toBe(true)
    expect(val.prelabel_compatible).toBe(true)
    expect(val.prelabel.steps).toHaveLength(3)
    expect(val.prelabel.steps[0].service_id).toBe(9)
    expect(val.prelabel.steps[1].params.preset_id).toBe(3)
    expect(val.prelabel.produces_heatmaps).toBe(true)
    expect(val.prelabel.produces_masks).toBe(true)
    expect(val.prelabel.uses_vlm).toBe(true)
  })
})
