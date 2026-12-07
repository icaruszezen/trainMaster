import { QueryClient } from "@tanstack/react-query"
import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, describe, expect, it, vi } from "vitest"

import {
  AI_BUCKET_ORDER,
  formatRiskScore,
  hasAIBucketCounts,
  isViewableAIAssetUrl,
  orderedAIBuckets,
  selectedBucketImageCount,
} from "@/features/reviews/ai-triage"
import {
  ALL_REVIEW_IMAGES,
  reviewSourceKeys,
  type ReviewSource,
} from "@/features/reviews/api"
import { batchMarkReviewImages } from "@/features/reviews/editor-api"
import {
  hasReviewFilters,
  parseReviewFilters,
  reviewWorkspacePath,
  updateReviewParams,
} from "@/features/reviews/params"
import { packageInput } from "@/features/reviews/review-format"
import { PrelabelAIMetadataCard } from "@/features/reviews/review-side-panel"

afterEach(() => {
  vi.restoreAllMocks()
})

describe("AI triage helpers and URL params", () => {
  it("parses, serializes, and clears ai_bucket and sort URL parameters", () => {
    const parsed = parseReviewFilters(
      new URLSearchParams("ai_bucket=p0_leak&sort=risk_desc&status=pending")
    )
    expect(parsed).toEqual({
      ...ALL_REVIEW_IMAGES,
      status: "pending",
      aiBucket: "p0_leak",
      sort: "risk_desc",
    })
    expect(hasReviewFilters(parsed)).toBe(true)

    // Invalid bucket and sort values are ignored safely.
    const invalid = parseReviewFilters(
      new URLSearchParams("ai_bucket=bogus&sort=random")
    )
    expect(invalid).toEqual(ALL_REVIEW_IMAGES)

    // Clearing back to defaults removes ai_bucket & sort from URL params.
    const cleared = updateReviewParams(
      new URLSearchParams("image=9&ai_bucket=p2_yolo_fp&sort=risk_desc"),
      { ...ALL_REVIEW_IMAGES, aiBucket: "all", sort: "position" }
    )
    expect(cleared.toString()).toBe("image=9")

    expect(
      reviewWorkspacePath(14, { aiBucket: "p0_leak", sort: "risk_desc" })
    ).toBe("/datasets/reviews/14/workspace?ai_bucket=p0_leak&sort=risk_desc")
  })

  it("builds packageInput with canonical AI bucket ordering and omits when all selected", () => {
    expect(
      packageInput(
        ["pending", "approved", "needs_sample"],
        null,
        AI_BUCKET_ORDER
      )
    ).toEqual({})

    expect(
      packageInput(["pending"], 7, ["p2_yolo_fp", "p0_leak", "p1_suspect"])
    ).toEqual({
      statuses: ["pending"],
      dataset_ids: [7],
      ai_buckets: ["p0_leak", "p1_suspect", "p2_yolo_fp"],
    })
  })

  it("computes bucket counts and risk formatting cleanly", () => {
    const counts = {
      p0_leak: 12,
      p1_suspect: 25,
      p2_yolo_fp: 8,
      p2_yolo_ok: 40,
      p3_ok: 200,
    }
    expect(hasAIBucketCounts(counts)).toBe(true)
    expect(hasAIBucketCounts(null)).toBe(false)
    expect(
      hasAIBucketCounts({
        p0_leak: 0,
        p1_suspect: 0,
        p2_yolo_fp: 0,
        p2_yolo_ok: 0,
        p3_ok: 0,
      })
    ).toBe(false)
    expect(orderedAIBuckets(["p3_ok", "p0_leak", "p2_yolo_fp"])).toEqual([
      "p0_leak",
      "p2_yolo_fp",
      "p3_ok",
    ])
    expect(selectedBucketImageCount(counts, ["p0_leak", "p1_suspect"])).toBe(37)
    expect(formatRiskScore(0.946)).toBe("0.95")
    expect(formatRiskScore(undefined)).toBe("")
  })

  it("enforces offline asset URL allowlist for local reviewer", () => {
    expect(
      isViewableAIAssetUrl("/api/v1/prelabel/jobs/4/artifacts/heatmaps/a.png", false)
    ).toBe(true)
    expect(
      isViewableAIAssetUrl("/api/v1/prelabel/jobs/4/artifacts/heatmaps/a.png", true)
    ).toBe(false)
    expect(
      isViewableAIAssetUrl("/api/review/ai-assets/heatmaps/j4_a.png", true)
    ).toBe(true)
    expect(
      isViewableAIAssetUrl("/api/review/ai-assets/review_panels/j4_b.jpg", true)
    ).toBe(true)
  })
})

describe("batchMarkReviewImages", () => {
  it("posts batch-status with source headers and invalidates review queries", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ updated: 42 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    )
    vi.stubGlobal("fetch", fetchMock)

    const qc = new QueryClient()
    const invalidateSpy = vi.spyOn(qc, "invalidateQueries")
    const localSource: ReviewSource = {
      key: ["local-review", "pkg-1"],
      base: "/api/review",
      headers: { "X-Package-Id": "pkg-1" },
    }

    const res = await batchMarkReviewImages(qc, localSource, {
      status: "approved",
      ai_bucket: "p3_ok",
      current_status: "pending",
    })
    expect(res).toEqual({ updated: 42 })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe("/api/review/batch-status")
    expect(init.method).toBe("POST")
    expect(new Headers(init.headers).get("X-Package-Id")).toBe("pkg-1")
    expect(JSON.parse(String(init.body))).toEqual({
      status: "approved",
      ai_bucket: "p3_ok",
      current_status: "pending",
    })
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: reviewSourceKeys.summary(localSource),
      exact: true,
    })
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: reviewSourceKeys.images(localSource),
    })
  })
})

describe("PrelabelAIMetadataCard triage & offline rendering", () => {
  it("renders triage bucket, subdomain, vlm_conflict badge, and offline _ai_assets heatmap & panel", () => {
    const html = renderToStaticMarkup(
      <PrelabelAIMetadataCard
        local
        aiMetadata={{
          triage_bucket: "p2_yolo_fp",
          risk_score: 0.68,
          domain_group: "side_A#1",
          heatmap_url: "/api/review/ai-assets/heatmaps/j42_1.png",
          max_score: 0.77,
          boxes: [
            {
              x1: 10,
              y1: 20,
              x2: 50,
              y2: 60,
              label: "KeShang",
              score: 0.81,
              review_status: "vlm_conflict",
              rejected: false,
              review_panel_url: "/api/review/ai-assets/review_panels/j42_0.jpg",
              vlm: {
                is_defect: false,
                type: "KeShang",
                reason: "疑似边缘反光，建议人工复核",
                confidence: 0.62,
                consistency: 1,
                votes: 1,
              },
            },
          ],
        }}
      />
    )
    expect(html).toContain("P2b 疑似误报")
    expect(html).toContain("风险分 0.68")
    expect(html).toContain("子域 side_A#1")
    expect(html).toContain("VLM 存疑，已保留原框")
    expect(html).toContain("疑似边缘反光，建议人工复核")
    expect(html).toContain("/api/review/ai-assets/heatmaps/j42_1.png")
    expect(html).toContain("/api/review/ai-assets/review_panels/j42_0.jpg")
  })
})
