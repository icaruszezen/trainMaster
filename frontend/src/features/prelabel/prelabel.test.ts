import { describe, expect, it } from "vitest"

import {
  buildServiceCurlSnippet,
  buildServicePythonSnippet,
  prelabelArtifactUrl,
  prelabelJobImagesQuery,
  prelabelJobsQuery,
  prelabelKeys,
  resolveServiceDirectUrl,
  resolveServiceProxyUrl,
  type ModelService,
} from "@/features/prelabel/api"
import {
  reviewModelText,
  reviewModelTitle,
} from "@/features/reviews/review-format"

describe("prelabel api helpers", () => {
  it("builds stable query keys for jobs, presets, models, and services", () => {
    expect(prelabelKeys.models()).toEqual(["prelabel", "models"])
    expect(prelabelKeys.presets()).toEqual(["prelabel", "presets"])
    expect(prelabelKeys.vlmPresets()).toEqual(["prelabel", "vlm-presets"])
    expect(prelabelKeys.services()).toEqual(["prelabel", "services", {}])
    expect(prelabelKeys.serveNodes()).toEqual(["prelabel", "serve-nodes"])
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

  it("resolves direct and proxy URLs and builds cURL/Python snippets", () => {
    const baseSvc: ModelService = {
      id: 5,
      name: "GroundingDINO-0",
      model: "groundingdino",
      node_id: 1,
      node_name: "gpu-server-01",
      node_address: "192.168.10.20",
      node_online: true,
      node_in_container: false,
      device: "cuda:0",
      actual_device: "cuda:0",
      port: 18100,
      desired_state: "running",
      status: "running",
      auto_start: true,
      idle_timeout_minutes: 0,
      default_params: { caption: "scratch . dent" },
      auth_enabled: true,
      has_api_key: true,
      direct_url: "http://192.168.10.20:18100",
      proxy_path: "/api/v1/prelabel/services/5",
      same_host_docker: false,
      memory_bank_size: 0,
      requests_total: 12,
      avg_latency_ms: 48.2,
      restart_count: 0,
      error: "",
      error_detail: "",
      config_version: 1,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    }

    expect(resolveServiceDirectUrl(baseSvc, "10.0.0.8")).toBe(
      "http://192.168.10.20:18100"
    )
    expect(
      resolveServiceDirectUrl(
        { ...baseSvc, same_host_docker: true, direct_url: "" },
        "10.0.0.8"
      )
    ).toBe("http://10.0.0.8:18100")
    expect(resolveServiceProxyUrl(baseSvc, "http://10.0.0.8:8080")).toBe(
      "http://10.0.0.8:8080/api/v1/prelabel/services/5"
    )

    const curlMultipart = buildServiceCurlSnippet(baseSvc, {
      mode: "multipart",
      channel: "direct",
      apiKey: "tm_pl_demo",
    })
    expect(curlMultipart).toContain("http://192.168.10.20:18100/predict")
    expect(curlMultipart).toContain("Authorization: Bearer tm_pl_demo")
    expect(curlMultipart).toContain('-F "file=@test.jpg"')

    const curlJson = buildServiceCurlSnippet(baseSvc, {
      mode: "json",
      channel: "proxy",
    })
    expect(curlJson).toContain("/api/v1/prelabel/services/5/predict")
    expect(curlJson).toContain("Content-Type: application/json")
    expect(curlJson).toContain("image_b64")

    const py = buildServicePythonSnippet(baseSvc, {
      channel: "direct",
      apiKey: "tm_pl_demo",
    })
    expect(py).toContain("http://192.168.10.20:18100/predict")
    expect(py).toContain("Authorization")
    expect(py).toContain("tm_pl_demo")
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
