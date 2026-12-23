import { describe, expect, it } from "vitest"

import {
  connectNodesWithAutoBind,
  createNode,
  validateGraphClient,
} from "@/features/pipelines/graph-utils"
import {
  buildTemplateFlowSteps,
  BUILTIN_PRESENTATION,
  extractTemplateSpecChips,
  getOrderedProcessingNodes,
  getSpotlightRank,
  getTemplateDisplayInfo,
  getTemplateScenario,
  isSpotlightTemplate,
  parseTemplateDisplayTitle,
} from "@/features/pipelines/presentation"
import type {
  PipelineGraph,
  PipelineTemplate,
} from "@/features/pipelines/types"

function makeTemplate(
  overrides: Partial<PipelineTemplate> & { graph?: PipelineGraph }
): PipelineTemplate {
  const start = createNode("start", { x: 40, y: 180 }, [])
  const dinov2 = createNode("dinov2", { x: 320, y: 180 }, [start])
  const end = createNode("end", { x: 640, y: 180 }, [start, dinov2])
  let defaultGraph: PipelineGraph = {
    version: 1,
    nodes: [start, dinov2, end],
    edges: [],
  }
  defaultGraph = connectNodesWithAutoBind(
    defaultGraph,
    start.id,
    "out",
    dinov2.id
  ).graph
  defaultGraph = connectNodesWithAutoBind(
    defaultGraph,
    dinov2.id,
    "out",
    end.id
  ).graph

  const graph = overrides.graph ?? defaultGraph
  const validation = overrides.validation ?? validateGraphClient(graph)

  return {
    id: 1,
    name: "测试流水线模板",
    description: "测试说明",
    category: "local",
    tags: [],
    graph,
    is_builtin: false,
    node_count: graph.nodes.length,
    is_valid: validation.valid,
    prelabel_compatible: validation.prelabel_compatible,
    model_keys: validation.prelabel.steps.map((s) => s.model),
    validation,
    created_at: "2026-12-08T00:00:00Z",
    updated_at: "2026-12-08T00:00:00Z",
    ...overrides,
  }
}

describe("pipeline presentation metadata & classification", () => {
  it("covers all 17 built-in template keys with exactly 4 spotlight flagships", () => {
    const expectedBuiltinKeys = [
      "builtin_industrial_autolabel_3branch_py",
      "builtin_industrial_autolabel_full",
      "builtin_dinov2_fast_autolabel",
      "builtin_dinov2_local",
      "builtin_anomalib_sam3",
      "builtin_groundingdino_local",
      "builtin_dinov2_vlm_sam3",
      "builtin_open_vocab_vlm",
      "builtin_parallel_ensemble_dag",
      "builtin_yolo_branch_dag",
      "builtin_llmdet_sam2_apache",
      "builtin_wevisone_allinone",
      "builtin_yoloe26_realtime",
      "builtin_musc_zero_ok",
      "builtin_vlm_direct_sam2",
      "builtin_yolo_leak_triage",
      "builtin_yolo_leak_triage_plane",
      "builtin_yolo_leak_triage_blued_plane",
    ]

    for (const key of expectedBuiltinKeys) {
      expect(BUILTIN_PRESENTATION[key], `missing presentation for ${key}`).toBeDefined()
      expect(BUILTIN_PRESENTATION[key].shortTitle.length).toBeGreaterThan(2)
      expect(BUILTIN_PRESENTATION[key].tagline.length).toBeGreaterThan(8)
    }

    const spotlights = Object.entries(BUILTIN_PRESENTATION)
      .filter(([, meta]) => Boolean(meta.spotlightRank))
      .sort((a, b) => (a[1].spotlightRank ?? 99) - (b[1].spotlightRank ?? 99))
      .map(([key]) => key)

    expect(spotlights).toEqual([
      "builtin_industrial_autolabel_3branch_py",
      "builtin_yolo_leak_triage_plane",
      "builtin_yolo_leak_triage",
      "builtin_musc_zero_ok",
    ])
  })

  it("parses overly verbose parenthetical titles while preserving short names intact", () => {
    expect(parseTemplateDisplayTitle("测试（v1）")).toEqual({
      title: "测试（v1）",
    })

    expect(
      parseTemplateDisplayTitle(
        "磁材平面漏检排查定制版（黑帧过滤 → YOLO → DINOv2 → VLM 审核）"
      )
    ).toEqual({
      title: "磁材平面漏检排查定制版",
      subtitle: "黑帧过滤 → YOLO → DINOv2 → VLM 审核",
    })

    expect(
      parseTemplateDisplayTitle(
        "Custom Surface Pipeline (Anomalib + SAM3 + VLM)"
      )
    ).toEqual({
      title: "Custom Surface Pipeline",
      subtitle: "Anomalib + SAM3 + VLM",
    })
  })

  it("infers the right business scenario for custom templates based on graph nodes", () => {
    // 1. Custom YOLO pipeline -> yolo_triage
    const s1 = createNode("start", { x: 40, y: 180 }, [])
    const yolo = createNode("yolo", { x: 320, y: 180 }, [s1])
    const e1 = createNode("end", { x: 640, y: 180 }, [s1, yolo])
    let gYolo: PipelineGraph = { version: 1, nodes: [s1, yolo, e1], edges: [] }
    gYolo = connectNodesWithAutoBind(gYolo, s1.id, "out", yolo.id).graph
    gYolo = connectNodesWithAutoBind(gYolo, yolo.id, "out", e1.id).graph
    expect(getTemplateScenario(makeTemplate({ graph: gYolo }))).toBe("yolo_triage")

    // 2. Custom DINOv2 with OK samples -> ok_anomaly
    expect(getTemplateScenario(makeTemplate({}))).toBe("ok_anomaly")

    // 3. Custom GroundingDINO without OK samples -> zero_ok
    const s3 = createNode("start", { x: 40, y: 180 }, [])
    const gdino = createNode("groundingdino", { x: 320, y: 180 }, [s3])
    const e3 = createNode("end", { x: 640, y: 180 }, [s3, gdino])
    let gZero: PipelineGraph = { version: 1, nodes: [s3, gdino, e3], edges: [] }
    gZero = connectNodesWithAutoBind(gZero, s3.id, "out", gdino.id).graph
    gZero = connectNodesWithAutoBind(gZero, gdino.id, "out", e3.id).graph
    expect(getTemplateScenario(makeTemplate({ graph: gZero }))).toBe("zero_ok")

    // 4. Non-prelabel IF/ELSE DAG -> dag_demo
    const s4 = createNode("start", { x: 40, y: 180 }, [])
    const cond = createNode("if_else", { x: 320, y: 180 }, [s4])
    const e4 = createNode("end", { x: 640, y: 180 }, [s4, cond])
    const gDag: PipelineGraph = {
      version: 1,
      nodes: [s4, cond, e4],
      edges: [
        { id: "e1", source: s4.id, source_handle: "out", target: cond.id, target_handle: "in" },
        { id: "e2", source: cond.id, source_handle: "true", target: e4.id, target_handle: "in" },
      ],
    }
    expect(
      getTemplateScenario(
        makeTemplate({
          graph: gDag,
          prelabel_compatible: false,
          category: "dag",
        })
      )
    ).toBe("dag_demo")
  })

  it("extracts curated display info, spotlight ranking, and high-signal spec chips", () => {
    const tpl = makeTemplate({
      is_builtin: true,
      builtin_key: "builtin_industrial_autolabel_3branch_py",
      name: "工业缺陷三路并行智能标注流水线（Python 前处理 → Anomalib → ...）",
      tags: ["推荐", "三路并行汇总"],
    })

    expect(isSpotlightTemplate(tpl)).toBe(true)
    expect(getSpotlightRank(tpl)).toBe(1)

    const info = getTemplateDisplayInfo(tpl)
    expect(info.title).toBe("工业缺陷三路并行智能标注")
    expect(info.scenario).toBe("ok_anomaly")
    expect(info.spotlightBadge).toContain("高精度")

    const steps = buildTemplateFlowSteps(tpl)
    expect(steps.some((s) => s.kind === "parallel")).toBe(true)

    const chips = extractTemplateSpecChips(tpl)
    expect(chips.map((c) => c.label)).toContain("需 OK 正样本")
    expect(chips.map((c) => c.label)).toContain("纯本地运行")
    // Must not emit noisy redundant "校验通过" chip
    expect(chips.map((c) => c.label)).not.toContain("校验通过")
  })

  it("collapses parallel result_merge branches cleanly in flow pills and excludes IO nodes from ordered list", () => {
    const start = createNode("start", { x: 40, y: 180 }, [])
    const dinov2 = createNode("dinov2", { x: 260, y: 80 }, [start])
    const gdino = createNode("groundingdino", { x: 260, y: 280 }, [start, dinov2])
    const merge = createNode("result_merge", { x: 520, y: 180 }, [start, dinov2, gdino])
    const filter = createNode("box_filter", { x: 760, y: 180 }, [start, dinov2, gdino, merge])
    const vlm = createNode("vlm", { x: 980, y: 180 }, [start, dinov2, gdino, merge, filter])
    const sam2 = createNode("sam2", { x: 1200, y: 180 }, [start, dinov2, gdino, merge, filter, vlm])
    const end = createNode("end", { x: 1420, y: 180 }, [start, dinov2, gdino, merge, filter, vlm, sam2])

    let g: PipelineGraph = {
      version: 1,
      nodes: [start, dinov2, gdino, merge, filter, vlm, sam2, end],
      edges: [],
    }
    g = connectNodesWithAutoBind(g, start.id, "out", dinov2.id).graph
    g = connectNodesWithAutoBind(g, start.id, "out", gdino.id).graph
    g = connectNodesWithAutoBind(g, dinov2.id, "out", merge.id).graph
    g = connectNodesWithAutoBind(g, gdino.id, "out", merge.id).graph
    g = connectNodesWithAutoBind(g, merge.id, "out", filter.id).graph
    g = connectNodesWithAutoBind(g, filter.id, "out", vlm.id).graph
    g = connectNodesWithAutoBind(g, vlm.id, "out", sam2.id).graph
    g = connectNodesWithAutoBind(g, sam2.id, "out", end.id).graph

    const tpl = makeTemplate({ graph: g })
    const pills = buildTemplateFlowSteps(tpl)
    expect(pills.some((p) => p.kind === "parallel" && p.label === "2 路并行汇总")).toBe(true)

    const chips = extractTemplateSpecChips(tpl)
    expect(chips.map((c) => c.label)).toContain("含 VLM 审核")
    expect(chips.map((c) => c.label)).toContain("多路并行")

    const ordered = getOrderedProcessingNodes(tpl)
    expect(ordered).toHaveLength(6)
    expect(ordered.every((n) => n.type !== "start" && n.type !== "end")).toBe(true)
  })

  it("distinguishes VLM direct detection from VLM review and surfaces commercial-friendly tags", () => {
    const start = createNode("start", { x: 40, y: 180 }, [])
    const vlm = createNode("vlm", { x: 320, y: 180 }, [start])
    vlm.params = { ...vlm.params, mode: "detect" }
    const end = createNode("end", { x: 640, y: 180 }, [start, vlm])

    let g: PipelineGraph = { version: 1, nodes: [start, vlm, end], edges: [] }
    g = connectNodesWithAutoBind(g, start.id, "out", vlm.id).graph
    g = connectNodesWithAutoBind(g, vlm.id, "out", end.id).graph

    const tpl = makeTemplate({ graph: g, tags: ["Apache-2.0"] })
    const chips = extractTemplateSpecChips(tpl)
    expect(chips.map((c) => c.label)).toContain("无需 OK 图")
    expect(chips.map((c) => c.label)).toContain("VLM 直接定位")
    expect(chips.map((c) => c.label)).toContain("商用友好")
  })
})
