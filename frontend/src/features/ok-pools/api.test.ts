import { describe, expect, it } from "vitest"

import {
  isAuditActive,
  okItemFileUrl,
  okItemHeatmapUrl,
  okItemThumbnailUrl,
  okPoolKeys,
} from "@/features/ok-pools/api"

describe("ok-pools api helpers", () => {
  it("identifies active audits accurately", () => {
    expect(isAuditActive({ status: "queued" })).toBe(true)
    expect(isAuditActive({ status: "running" })).toBe(true)
    expect(isAuditActive({ status: "succeeded" })).toBe(false)
    expect(isAuditActive({ status: "failed" })).toBe(false)
    expect(isAuditActive({ status: "canceled" })).toBe(false)
    expect(isAuditActive(null)).toBe(false)
    expect(isAuditActive(undefined)).toBe(false)
  })

  it("builds stable asset URLs and query keys", () => {
    expect(okItemThumbnailUrl(7, 42)).toBe(
      "/api/v1/datasets/7/images/42/thumbnail?w=360"
    )
    expect(okItemFileUrl(7, 42)).toBe("/api/v1/datasets/7/images/42/file")
    expect(okItemHeatmapUrl(4, 1, 99)).toBe(
      "/api/v1/projects/4/ok-pools/1/items/99/heatmap"
    )
    expect(okItemHeatmapUrl(4, 1, 99, "12/item_99.jpg")).toBe(
      "/api/v1/projects/4/ok-pools/1/items/99/heatmap?v=12%2Fitem_99.jpg"
    )
    expect(okPoolKeys.snapshotDiff(4, 1, 2, 3)).toEqual([
      "projects",
      4,
      "ok-pools",
      1,
      "snapshots",
      "diff",
      2,
      3,
    ])
  })
})
