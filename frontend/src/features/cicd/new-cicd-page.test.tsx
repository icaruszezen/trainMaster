import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { renderToStaticMarkup } from "react-dom/server"
import { MemoryRouter } from "react-router"
import { describe, expect, it } from "vitest"

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { dataVersionsQuery } from "@/features/data-versions/api"
import { datasetsQuery } from "@/features/datasets/api"
import { projectModelsQuery } from "@/features/models/api"
import { pipelineTemplatesQuery } from "@/features/pipelines/api"
import { prelabelVLMPresetsQuery } from "@/features/prelabel/api"
import { projectClassesQuery, projectsQuery } from "@/features/projects/api"
import { trainingTemplatesQuery } from "@/features/training/api"
import { computeNodesQuery } from "@/features/training/compute-api"

import { NewCICDPage, parseCICDOverrideImgsz } from "./new-cicd-page"

const LONG_TEMPLATE_NAME =
  "YOLO 单模型平面/长侧多模态漏检挖掘与高效审图（黑帧拦截 + cam8 ROI → 64 簇分层抽样 + 0.35 门控 + DINOv2 + 白边后滤 → VLM 不删框）"

function buildQueryClient() {
  const qc = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        staleTime: Infinity,
      },
    },
  })

  const seed = (queryKey: readonly unknown[], data: unknown) => {
    qc.setQueryData(queryKey as unknown[], data)
  }

  seed(projectsQuery().queryKey, {
    items: [{ id: 4, name: "示例镀锌平面检测项目" }],
    total: 1,
  })
  seed(pipelineTemplatesQuery({ compatible_only: true }).queryKey, {
    items: [
      {
        id: 16,
        name: LONG_TEMPLATE_NAME,
        builtin_key: "builtin_yolo_leak_triage",
        model_keys: ["yolo", "dinov2"],
        validation: { prelabel: { needs_ok_samples: false } },
      },
    ],
    total: 1,
  })
  seed(datasetsQuery().queryKey, {
    items: [
      { id: 21, name: "平面流水线标注测试（OK）", image_count: 87 },
      { id: 17, name: "示例原始缺陷数据集", image_count: 53414 },
    ],
    total: 2,
  })
  seed(prelabelVLMPresetsQuery().queryKey, { items: [], total: 0 })
  seed(trainingTemplatesQuery().queryKey, { items: [], total: 0 })
  seed(computeNodesQuery.queryKey, { items: [], total: 0 })
  seed(projectModelsQuery(4).queryKey, {
    items: [
      {
        id: 9,
        version: 9,
        yolo_version: "yolo26",
        file_name: "yolo26l-job9-best.pt",
      },
    ],
    total: 1,
  })
  seed(projectClassesQuery(4).queryKey, { items: [], total: 0 })
  seed(dataVersionsQuery(4).queryKey, { items: [], total: 0 })

  return qc
}

describe("SelectTrigger overflow protection", () => {
  it("constrains trigger width and truncates plain-text select values cleanly", () => {
    const html = renderToStaticMarkup(
      <Select defaultValue="1">
        <SelectTrigger>
          <SelectValue placeholder="请选择" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="1">{LONG_TEMPLATE_NAME}</SelectItem>
        </SelectContent>
      </Select>
    )

    const triggerMatch = html.match(/<button[^>]*data-slot="select-trigger"[^>]*>/)
    expect(triggerMatch).not.toBeNull()
    const triggerTag = triggerMatch![0]
    expect(triggerTag).toContain("max-w-full")
    expect(triggerTag).toContain("min-w-0")
    expect(triggerTag).toContain("overflow-hidden")
    expect(triggerTag).toContain("text-left")
    expect(triggerTag).toContain("*:data-[slot=select-value]:min-w-0")
    expect(triggerTag).toContain("*:data-[slot=select-value]:not-has-[*]:block")
    expect(triggerTag).toContain(
      "*:data-[slot=select-value]:not-has-[*]:truncate"
    )
  })
})

describe("NewCICDPage select layout", () => {
  it("gives every form SelectTrigger full column width and exposes full tooltips for long selections", () => {
    const qc = buildQueryClient()
    const html = renderToStaticMarkup(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={["/ai/cicd/new?project=4&template=16"]}>
          <NewCICDPage />
        </MemoryRouter>
      </QueryClientProvider>
    )

    const triggers = [
      ...html.matchAll(/<button[^>]*data-slot="select-trigger"[^>]*>/g),
    ].map((m) => m[0])

    // All 9 always-visible selects on the form must fill their grid columns
    // instead of expanding via w-fit and overflowing into adjacent fields.
    expect(triggers.length).toBeGreaterThanOrEqual(9)
    for (const trigger of triggers) {
      expect(trigger).toContain("w-full")
      expect(trigger).toContain("max-w-full")
      expect(trigger).toContain("min-w-0")
      expect(trigger).toContain("overflow-hidden")
      expect(trigger).not.toMatch(/\bw-fit\b/)
    }

    // Long AI pipeline template and initial model expose their full text on hover.
    expect(html).toContain(`title="${LONG_TEMPLATE_NAME}"`)
    expect(html).toContain('title="v9 · yolo26 · yolo26l-job9-best.pt"')
    // Stage-B data protection, narrow-strip rect training, and ROI domain alignment controls render.
    expect(html).toContain("基线人工真值写保护")
    expect(html).toContain("启用矩形批次训练")
    expect(html).toContain("预标注 pre_roi 裁剪域与训练域对齐策略")
  })

  it("renders baseline val pinning and auto baseline eval notice when a ready baseline data version exists", () => {
    const qc = buildQueryClient()
    const seed = qc.setQueryData.bind(qc) as (
      key: readonly unknown[],
      data: unknown
    ) => void
    seed(dataVersionsQuery(4).queryKey, {
      items: [
        {
          id: 12,
          version: 12,
          status: "ready",
          image_count: 1000,
          train_count: 800,
          val_count: 200,
          test_count: 0,
          note: "baseline-human",
        },
      ],
      total: 1,
    })

    const html = renderToStaticMarkup(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={["/cicd/new?project=4"]}>
          <NewCICDPage />
        </MemoryRouter>
      </QueryClientProvider>
    )

    expect(html).toContain("冻结基线人工 Val 验证集")
    expect(html).toContain("默认黄金评估集")
  })
})

describe("parseCICDOverrideImgsz", () => {
  it("supports empty, square integer, and rectangular [H, W] dimensions", () => {
    expect(parseCICDOverrideImgsz("")).toBeUndefined()
    expect(parseCICDOverrideImgsz("   ")).toBeUndefined()
    expect(parseCICDOverrideImgsz("640")).toBe(640)
    expect(parseCICDOverrideImgsz("1280")).toBe(1280)
    expect(parseCICDOverrideImgsz("640,1280")).toEqual([640, 1280])
    expect(parseCICDOverrideImgsz("640x1280")).toEqual([640, 1280])
    expect(parseCICDOverrideImgsz("[512, 1280]")).toEqual([512, 1280])
  })

  it("rejects non-multiples of 32, out-of-range, or malformed inputs", () => {
    expect(() => parseCICDOverrideImgsz("650")).toThrow(/32 的倍数/)
    expect(() => parseCICDOverrideImgsz("16")).toThrow(/32–4096/)
    expect(() => parseCICDOverrideImgsz("640, 5000")).toThrow(/32–4096/)
    expect(() => parseCICDOverrideImgsz("640,640,640")).toThrow(/格式无效/)
  })
})
