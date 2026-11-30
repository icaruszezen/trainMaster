import { describe, expect, it } from "vitest"

import {
  prelabelArtifactUrl,
  prelabelJobImagesQuery,
  prelabelJobsQuery,
  prelabelKeys,
} from "@/features/prelabel/api"
import {
  reviewModelText,
  reviewModelTitle,
} from "@/features/reviews/review-format"

describe("prelabel api helpers", () => {
  it("builds stable query keys for jobs, presets, and models", () => {
    expect(prelabelKeys.models()).toEqual(["prelabel", "models"])
    expect(prelabelKeys.presets()).toEqual(["prelabel", "presets"])
    expect(prelabelKeys.vlmPresets()).toEqual(["prelabel", "vlm-presets"])
    expect(prelabelKeys.job(12)).toEqual(["prelabel", "job", 12])
  })

  it("encodes artifact URLs safely", () => {
    expect(prelabelArtifactUrl(7, "masks", "img_1 box 0.png")).toBe(
      "/api/v1/prelabel/jobs/7/artifacts/masks/img_1%20box%200.png"
    )
    expect(prelabelArtifactUrl(7, "heatmaps", "h1.png")).toBe(
      "/api/v1/prelabel/jobs/7/artifacts/heatmaps/h1.png"
    )
  })

  it("constructs jobs and job images query options with filters", () => {
    const jobsQ = prelabelJobsQuery({ status: "succeeded", q: "铝壳" })
    expect(jobsQ.queryKey).toEqual([
      "prelabel",
      "jobs",
      { status: "succeeded", q: "铝壳" },
    ])

    const imgsQ = prelabelJobImagesQuery(9, {
      role: "target",
      filter: "with_boxes",
      offset: 20,
      limit: 20,
    })
    expect(imgsQ.queryKey).toEqual([
      "prelabel",
      "job-images",
      9,
      { role: "target", filter: "with_boxes", offset: 20, limit: 20 },
    ])
  })
})

describe("prelabel review model formatting", () => {
  it("formats prelabel-generated review model snapshots cleanly without v0", () => {
    const ref = {
      project_name: "铝壳外观检测",
      version: 0,
      yolo_version: "prelabel",
      task: "detect",
      file_name: "dinov2 → vlm → sam3",
    }
    expect(reviewModelTitle(ref)).toBe("dinov2 → vlm → sam3")
    expect(reviewModelText(ref)).toBe("智能预标注")
  })

  it("falls back to 智能预标注 when prelabel file_name is empty", () => {
    const ref = {
      project_name: "智能预标注",
      version: 0,
      yolo_version: "prelabel",
      task: "detect",
      file_name: "",
    }
    expect(reviewModelTitle(ref)).toBe("智能预标注")
  })

  it("preserves regular YOLO model formatting", () => {
    expect(
      reviewModelTitle({ project_name: "焊点检测", version: 3 })
    ).toBe("焊点检测 v3")
    expect(
      reviewModelText({ yolo_version: "yolo11", task: "detect" })
    ).toContain("YOLO11")
  })
})
