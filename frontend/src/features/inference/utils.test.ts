import { describe, expect, it } from "vitest"

import type { PredictResponse } from "@/features/inference/api"
import {
  buildBatchCsv,
  buildExportRecord,
  buildStoredZip,
  computeBatchSummary,
  crc32,
  estimateSvgLabelWidth,
  filterInferenceResult,
  getDetectionLabelAnchor,
  type TestImageItem,
} from "@/features/inference/utils"

function makeResult(overrides: Partial<PredictResponse> = {}): PredictResponse {
  return {
    request_id: "r1",
    model_id: 9,
    task: "detect",
    node_id: 1,
    node_name: "gpu-node-01",
    device: "cuda:0",
    device_name: "NVIDIA L40",
    cold_start: false,
    used_end2end: false,
    imgsz: [640, 640],
    conf_floor: 0.01,
    iou: 0.7,
    max_det: 300,
    width: 1000,
    height: 800,
    class_names: ["KeShang", "Zang"],
    detections: [
      { class_id: 0, label: "KeShang", confidence: 0.91, bbox: [10, 20, 100, 120] },
      { class_id: 1, label: "Zang", confidence: 0.42, bbox: [50, 60, 140, 160] },
      { class_id: 0, label: "KeShang", confidence: 0.12, bbox: [200, 200, 260, 260] },
    ],
    classifications: [],
    speed: {
      preprocess_ms: 1.0,
      inference_ms: 8.5,
      postprocess_ms: 0.5,
      total_ms: 10.0,
      model_load_ms: 0,
    },
    truncated: false,
    ...overrides,
  }
}

describe("inference utils", () => {
  it("filters detections instantaneously by conf, maxDet, and hiddenClasses", () => {
    const res = makeResult()
    const f1 = filterInferenceResult(res, 0.25, 300, new Set())
    expect(f1.thresholdDetections).toHaveLength(2)
    expect(f1.visibleDetections).toHaveLength(2)
    expect(f1.classCounts.get("KeShang")).toBe(1)
    expect(f1.classCounts.get("Zang")).toBe(1)

    const f2 = filterInferenceResult(res, 0.25, 300, new Set(["Zang"]))
    expect(f2.thresholdDetections).toHaveLength(2)
    expect(f2.visibleDetections).toHaveLength(1)
    expect(f2.visibleDetections[0].label).toBe("KeShang")

    const f3 = filterInferenceResult(res, 0.05, 1, new Set())
    expect(f3.visibleDetections).toHaveLength(1)
    expect(f3.visibleDetections[0].confidence).toBe(0.91)
  })

  it("computes batch summary and CSV matching live thresholds", () => {
    const file = new File(["x"], "sample_01.jpg", { type: "image/jpeg" })
    const items: TestImageItem[] = [
      {
        id: "1",
        file,
        name: "sample_01.jpg",
        size: 1,
        previewUrl: "blob:1",
        status: "done",
        result: makeResult(),
        error: null,
        paramSignature: "sig",
      },
      {
        id: "2",
        file,
        name: "sample_02.jpg",
        size: 1,
        previewUrl: "blob:2",
        status: "done",
        result: makeResult({
          detections: [{ class_id: 1, label: "Zang", confidence: 0.15, bbox: [1, 1, 10, 10] }],
          speed: { preprocess_ms: 1, inference_ms: 11.5, postprocess_ms: 0.5, total_ms: 13, model_load_ms: 0 },
        }),
        error: null,
        paramSignature: "sig",
      },
      {
        id: "3",
        file,
        name: "broken.jpg",
        size: 1,
        previewUrl: "blob:3",
        status: "error",
        result: null,
        error: "损坏的图片",
        paramSignature: "sig",
      },
    ]

    const summary = computeBatchSummary(items, 0.25, 300, new Set())
    expect(summary.total).toBe(3)
    expect(summary.done).toBe(2)
    expect(summary.failed).toBe(1)
    expect(summary.detectedCount).toBe(1)
    expect(summary.cleanCount).toBe(1)
    expect(summary.totalBoxes).toBe(2)
    expect(summary.avgInferenceMs).toBeCloseTo(10.0)

    const csv = buildBatchCsv(items, 0.25, 300, new Set())
    expect(csv.startsWith("\uFEFFfile_name,")).toBe(true)
    expect(csv).toContain("sample_01.jpg,done,detect,2,KeShang,0.9100")
    expect(csv).toContain("sample_02.jpg,done,detect,0,")
    expect(csv).toContain("broken.jpg,error")
  })

  it("builds a valid STORE zip archive with accurate CRC32", () => {
    const payload = new TextEncoder().encode("hello trainMaster 中文")
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926)

    const zipBytes = buildStoredZip([
      { name: "结果/summary.json", data: payload },
    ])
    const view = new DataView(zipBytes.buffer)
    // Local file header signature PK\x03\x04
    expect(view.getUint32(0, true)).toBe(0x04034b50)
    // End of central directory signature PK\x05\x06 at tail - 22
    expect(view.getUint32(zipBytes.length - 22, true)).toBe(0x06054b50)
    // Entry count = 1
    expect(view.getUint16(zipBytes.length - 12, true)).toBe(1)
  })

  it("excludes stale results on errored items from JSON/CSV exports", () => {
    const file = new File(["x"], "retry_failed.jpg", { type: "image/jpeg" })
    const failedWithStale: TestImageItem = {
      id: "err-1",
      file,
      name: "retry_failed.jpg",
      size: 1,
      previewUrl: "blob:err",
      status: "error",
      result: makeResult(),
      error: "节点已离线",
      paramSignature: "old-sig",
    }
    const rec = buildExportRecord(failedWithStale, 0.25, 300, new Set())
    expect("status" in rec && rec.status).toBe("error")
    expect("detections" in rec).toBe(false)

    const csv = buildBatchCsv([failedWithStale], 0.25, 300, new Set())
    expect(csv).toContain("retry_failed.jpg,error,,0,")
    expect(csv).not.toContain("KeShang")
  })

  it("estimates wider SVG tags for CJK labels and picks topmost vertex for OBB anchors", () => {
    const asciiW = estimateSvgLabelWidth("ABCD 99.0%", 14)
    const cjkW = estimateSvgLabelWidth("表面脏污 99.0%", 14)
    expect(cjkW).toBeGreaterThan(asciiW)

    const obbAnchor = getDetectionLabelAnchor({
      class_id: 0,
      label: "Chip",
      confidence: 0.88,
      bbox: [10, 20, 90, 80],
      obb: [
        [90, 75],
        [45, 18],
        [10, 50],
        [55, 82],
      ],
    })
    expect(obbAnchor).toEqual([45, 18])

    const boxAnchor = getDetectionLabelAnchor({
      class_id: 0,
      label: "KeShang",
      confidence: 0.9,
      bbox: [12, 34, 56, 78],
    })
    expect(boxAnchor).toEqual([12, 34])
  })
})
