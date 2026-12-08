import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it, vi } from "vitest"

import { PipelineCanvas } from "@/features/pipelines/components/pipeline-canvas"
import { createNode, validateGraphClient } from "@/features/pipelines/graph-utils"
import type { PipelineGraph } from "@/features/pipelines/types"

describe("PipelineCanvas card overflow containment", () => {
  it("clips card body and truncates long input sources inside 5-way result_merge and box_filter cards", () => {
    const start = createNode("start", { x: 48, y: 200 }, [])
    start.id = "start_1"
    start.title = "开始（多模态平面/长侧待审集）"

    const yolo = createNode("yolo", { x: 464, y: 200 }, [start])
    yolo.id = "yolo_1"
    yolo.title = "单模型 YOLO 低阈值初筛 (conf=0.05, 640)"
    yolo.inputs.image = { mode: "ref", source_node_id: start.id, source_output: "image" }

    const filter = createNode("box_filter", { x: 880, y: 200 }, [start, yolo])
    filter.id = "filter_a_mid"
    filter.title = "桶 A2 · 中信过滤 (0.25 ≤ conf < 0.65)"
    filter.inputs.boxes = { mode: "ref", source_node_id: yolo.id, source_output: "boxes" }

    const merge = createNode("result_merge", { x: 1296, y: 200 }, [start, yolo, filter])
    merge.id = "merge_final"
    merge.title = "五路结果汇聚与五级风险分桶"
    merge.params = {
      strategy: "triage_merge",
      enabled_inputs: {
        boxes_1: true,
        boxes_2: true,
        boxes_3: true,
      },
      branch_labels: {
        boxes_1: "桶 A1 · 高信直通 P2a",
        boxes_2: "桶 A2 · 中信 VLM 复核",
        boxes_3: "异常拦截 · 纯黑帧",
      },
    }
    merge.inputs = {
      boxes_1: { mode: "ref", source_node_id: yolo.id, source_output: "boxes" },
      boxes_2: { mode: "ref", source_node_id: filter.id, source_output: "boxes" },
      boxes_3: { mode: "ref", source_node_id: filter.id, source_output: "boxes" },
    }

    const graph: PipelineGraph = {
      version: 1,
      nodes: [start, yolo, filter, merge],
      edges: [
        { id: "e1", source: start.id, source_handle: "out", target: yolo.id, target_handle: "in" },
        { id: "e2", source: yolo.id, source_handle: "out", target: filter.id, target_handle: "in" },
        { id: "e3", source: filter.id, source_handle: "out", target: merge.id, target_handle: "in" },
      ],
    }

    const html = renderToStaticMarkup(
      <PipelineCanvas
        graph={graph}
        validation={validateGraphClient(graph)}
        selectedNodeId={null}
        selectedEdgeId={null}
        readOnly
        onSelectNode={vi.fn()}
        onSelectEdge={vi.fn()}
        onMoveNode={vi.fn()}
        onConnectNodes={vi.fn()}
        onDeleteEdge={vi.fn()}
        onDeleteNode={vi.fn()}
        onDropNewNode={vi.fn()}
        onAutoLayout={vi.fn()}
      />
    )

    // Card interior wrapper clips any overflowing content cleanly inside the card boundary.
    expect(html).toContain("w-full min-w-0 overflow-hidden rounded-[inherit]")
    // Card body must use constrained flex column rather than unconstrained implicit CSS grid.
    expect(html).not.toContain('class="grid gap-2 px-3 py-2.5 text-[11px]"')
    // Input source chips constrain both label and source with min-w-0 + truncate + full tooltip.
    expect(html).toContain("max-w-[46%] shrink-0 truncate font-medium")
    expect(html).toContain("min-w-0 flex-1 truncate text-right font-mono text-[10px]")
    expect(html).toContain("← 单模型 YOLO 低阈值初筛 (conf=0.05, 640).boxes")
    // triage_merge strategy renders its dedicated label instead of falling back to NMS.
    expect(html).toContain("漏检分级汇总")
  })
})
