import { describe, expect, it } from "vitest"

import {
  buildServiceCurlSnippet,
  buildServicePythonSnippet,
  DEFAULT_INDUSTRIAL_DEFECT_TYPES,
  prelabelArtifactUrl,
  prelabelCompare5Url,
  prelabelJobImagesQuery,
  prelabelJobReportUrl,
  prelabelJobsQuery,
  prelabelKeys,
  resolveServiceDirectUrl,
  resolveServiceProxyUrl,
  stepDisplayName,
  type ModelService,
  type WorkflowPreset,
} from "@/features/prelabel/api"
import {
  DEFAULT_HEATMAP_OPACITY,
  anomalyScoreToneClass,
  formatAnomalyScore,
  heatmapModelDisplayName,
  parseHeatmapOpacity,
} from "@/features/prelabel/components/heatmap-controls"
import { findOpenCVTemplate } from "@/features/prelabel/components/opencv-templates"
import {
  inverseMapBoxesWithTransform,
  inverseMapPointsWithTransform,
  projectResultToOriginalSpace,
} from "@/features/prelabel/coord-transform"
import {
  AI_CONFIG_PATH,
  aiConfigPath,
  isMovedConfigTab,
  isPrelabelModelKey,
  NEW_PRELABEL_JOB_PATH,
  parseAiConfigTab,
  parsePrelabelTab,
  PRELABEL_PATH,
  prelabelJobDetailPath,
  prelabelPlaygroundPath,
  resolveLegacyPrelabelRedirect,
} from "@/features/prelabel/paths"
import {
  groupWorkflowPresets,
  pickDefaultPresetKey,
  presetProducesHeatmaps,
  presetUsesVLM,
  remapDraftStepReferences,
  resolvePresetSteps,
  stepNeedsInputBoxes,
  stepNeedsOKSamples,
  stepUsesBatchMode,
} from "@/features/prelabel/preset-helpers"
import {
  reviewModelText,
  reviewModelTitle,
} from "@/features/reviews/review-format"

describe("prelabel and AI config paths", () => {
  it("builds canonical /ai/prelabel and /ai/config paths", () => {
    expect(PRELABEL_PATH).toBe("/ai/prelabel")
    expect(NEW_PRELABEL_JOB_PATH).toBe("/ai/prelabel/new")
    expect(AI_CONFIG_PATH).toBe("/ai/config")
    expect(prelabelJobDetailPath(42)).toBe("/ai/prelabel/42")
    expect(prelabelPlaygroundPath()).toBe("/ai/prelabel?tab=playground")
    expect(prelabelPlaygroundPath("sam3")).toBe(
      "/ai/prelabel?tab=playground&model=sam3"
    )
    expect(aiConfigPath()).toBe("/ai/config")
    expect(aiConfigPath("services")).toBe("/ai/config")
    expect(aiConfigPath("models")).toBe("/ai/config?tab=models")
    expect(aiConfigPath("llm")).toBe("/ai/config?tab=llm")
  })

  it("parses tabs and resolves legacy prelabel redirects accurately", () => {
    expect(parsePrelabelTab(null)).toBe("jobs")
    expect(parsePrelabelTab("playground")).toBe("playground")
    expect(parsePrelabelTab("unknown")).toBe("jobs")

    expect(parseAiConfigTab(null)).toBe("services")
    expect(parseAiConfigTab("services")).toBe("services")
    expect(parseAiConfigTab("models")).toBe("models")
    expect(parseAiConfigTab("llm")).toBe("llm")
    expect(parseAiConfigTab("vlm")).toBe("llm")

    expect(isMovedConfigTab("services")).toBe(true)
    expect(isMovedConfigTab("models")).toBe(true)
    expect(isMovedConfigTab("vlm")).toBe(true)
    expect(isMovedConfigTab("llm")).toBe(true)
    expect(isMovedConfigTab("jobs")).toBe(false)
    expect(isMovedConfigTab("playground")).toBe(false)

    expect(isPrelabelModelKey("dinov2")).toBe(true)
    expect(isPrelabelModelKey("invalid")).toBe(false)

    expect(resolveLegacyPrelabelRedirect(new URLSearchParams())).toBe(
      "/ai/prelabel"
    )
    expect(
      resolveLegacyPrelabelRedirect(new URLSearchParams("tab=services"))
    ).toBe("/ai/config")
    expect(
      resolveLegacyPrelabelRedirect(new URLSearchParams("tab=models"))
    ).toBe("/ai/config?tab=models")
    expect(
      resolveLegacyPrelabelRedirect(new URLSearchParams("tab=vlm"))
    ).toBe("/ai/config?tab=llm")
    expect(
      resolveLegacyPrelabelRedirect(
        new URLSearchParams("tab=playground&model=anomalib")
      )
    ).toBe("/ai/prelabel?tab=playground&model=anomalib")
  })
})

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

  it("constructs jobs and job images query options with filters and anomaly score sorting", () => {
    const jobsQ = prelabelJobsQuery({ status: "succeeded", q: "铝壳" })
    expect(jobsQ.queryKey).toEqual([
      "prelabel",
      "jobs",
      { status: "succeeded", q: "铝壳" },
    ])

    const imgsQ = prelabelJobImagesQuery(9, {
      role: "target",
      filter: "with_heatmaps",
      sort: "score_desc",
      offset: 20,
      limit: 20,
    })
    expect(imgsQ.queryKey).toEqual([
      "prelabel",
      "job-images",
      9,
      {
        role: "target",
        filter: "with_heatmaps",
        sort: "score_desc",
        offset: 20,
        limit: 20,
      },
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

describe("prelabel preset helpers and heatmap formatting", () => {
  const samplePresets: WorkflowPreset[] = [
    {
      key: "dinov2_local",
      name: "DINOv2 纯本地异常检测与热力图",
      badge: "纯本地推荐",
      category: "local",
      description: "",
      needs_ok_samples: true,
      uses_vlm: false,
      produces_heatmaps: true,
      steps: [
        { model: "dinov2", title: "DINOv2", params: { max_boxes: 3 } },
        { model: "sam3", optional: true, title: "SAM 3", params: { tighten_boxes: true } },
      ],
    },
    {
      key: "groundingdino_local",
      name: "GroundingDINO 纯本地开放词表检测",
      badge: "无需 OK 图",
      category: "local",
      description: "",
      needs_ok_samples: false,
      uses_vlm: false,
      produces_heatmaps: false,
      steps: [
        { model: "groundingdino", title: "GroundingDINO", params: { caption: "defect" } },
        { model: "sam3", optional: true, title: "SAM 3", params: { tighten_boxes: true } },
      ],
    },
    {
      key: "defect_recommended",
      name: "工业缺陷自动标注（DINOv2 → VLM）",
      badge: "VLM 复核",
      category: "vlm",
      description: "",
      needs_ok_samples: true,
      uses_vlm: true,
      produces_heatmaps: true,
      steps: [
        { model: "dinov2", title: "DINOv2", params: { max_boxes: 3 } },
        { model: "vlm", title: "VLM", params: { votes: 2 } },
        { model: "sam3", optional: true, title: "SAM 3", params: { tighten_boxes: true } },
      ],
    },
  ]

  it("groups pure-local and VLM presets cleanly and picks smart defaults", () => {
    const grouped = groupWorkflowPresets(samplePresets)
    expect(grouped.local.map((p) => p.key)).toEqual([
      "dinov2_local",
      "groundingdino_local",
    ])
    expect(grouped.vlm.map((p) => p.key)).toEqual(["defect_recommended"])
    expect(presetUsesVLM(samplePresets[0])).toBe(false)
    expect(presetProducesHeatmaps(samplePresets[0])).toBe(true)
    expect(presetUsesVLM(samplePresets[2])).toBe(true)

    expect(pickDefaultPresetKey(samplePresets, 0)).toBe("dinov2_local")
    expect(pickDefaultPresetKey(samplePresets, 1)).toBe("defect_recommended")
  })

  it("omits optional steps by default and includes them when toggled on", () => {
    const coreOnly = resolvePresetSteps(samplePresets[0])
    expect(coreOnly.map((s) => s.model)).toEqual(["dinov2"])

    const withSam3 = resolvePresetSteps(samplePresets[0], ["sam3"])
    expect(withSam3.map((s) => s.model)).toEqual(["dinov2", "sam3"])

    const gdWithClasses = resolvePresetSteps(samplePresets[1], [], ["scratch", "dent"])
    expect(gdWithClasses[0].params.caption).toBe("scratch . dent")
  })

  it("formats anomaly scores and resolves heatmap model display names", () => {
    expect(formatAnomalyScore(0.914)).toBe("0.91")
    expect(anomalyScoreToneClass(0.85)).toContain("rose")
    expect(anomalyScoreToneClass(0.85, "dark")).toContain("text-rose-200")
    expect(anomalyScoreToneClass(0.2)).toContain("emerald")
    expect(heatmapModelDisplayName("dinov2")).toBe("DINOv2 / SubspaceAD")
    expect(heatmapModelDisplayName("anomalib")).toBe("Anomalib")
    expect(heatmapModelDisplayName("musc")).toBe("MuSc 零 OK 互评")
    expect(isPrelabelModelKey("llmdet")).toBe(true)
    expect(isPrelabelModelKey("yoloe26")).toBe(true)
    expect(isPrelabelModelKey("wevisone")).toBe(true)
    expect(isPrelabelModelKey("sam2")).toBe(true)
    expect(isPrelabelModelKey("musc")).toBe(true)
  })

  it("parses persisted heatmap opacity safely without treating null as 0", () => {
    expect(parseHeatmapOpacity(null)).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity(undefined)).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("")).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("   ")).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("NaN")).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("-0.1")).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("1.5")).toBe(DEFAULT_HEATMAP_OPACITY)
    expect(parseHeatmapOpacity("0")).toBe(0)
    expect(parseHeatmapOpacity("0.75")).toBe(0.75)
    expect(parseHeatmapOpacity("1")).toBe(1)
  })

  it("evaluates mode-aware OK sample, input box, batch scheduling, and YOLOE-26 class array injection", () => {
    expect(stepNeedsOKSamples("dinov2", { method: "subspacead", batch_zero_shot: true })).toBe(false)
    expect(stepNeedsOKSamples("dinov2", { method: "memory_bank", batch_zero_shot: true })).toBe(true)
    expect(stepNeedsOKSamples("anomalib", { algorithm: "winclip" })).toBe(false)
    expect(stepNeedsOKSamples("anomalib", { algorithm: "patchcore" })).toBe(true)
    expect(stepNeedsOKSamples("musc", {})).toBe(false)

    expect(stepUsesBatchMode("musc", {})).toBe(true)
    expect(stepUsesBatchMode("dinov2", { method: "subspacead", batch_zero_shot: true })).toBe(true)
    expect(stepUsesBatchMode("dinov2", { method: "memory_bank", batch_zero_shot: true })).toBe(false)
    expect(stepUsesBatchMode("llmdet", {})).toBe(false)

    expect(stepNeedsInputBoxes("yoloe26", { prompt_mode: "visual" })).toBe(true)
    expect(
      stepNeedsInputBoxes("yoloe26", {
        prompt_mode: "visual",
        exemplar_boxes: [{ x1: 0, y1: 0, x2: 10, y2: 10 }],
      })
    ).toBe(false)
    expect(stepNeedsInputBoxes("yoloe26", { prompt_mode: "text" })).toBe(false)
    expect(stepNeedsInputBoxes("sam3", { prompt_mode: "text" })).toBe(false)
    expect(
      stepNeedsInputBoxes("sam3", {
        prompt_mode: "exemplar",
        exemplar_boxes: [[0, 0, 10, 10]],
      })
    ).toBe(false)

    const yoloePreset: WorkflowPreset = {
      key: "yoloe26_local",
      name: "YOLOE-26",
      badge: "实时",
      category: "local",
      description: "",
      needs_ok_samples: false,
      uses_vlm: false,
      produces_heatmaps: false,
      steps: [{ model: "yoloe26", title: "YOLOE-26", params: { prompt_mode: "text" } }],
    }
    const resolved = resolvePresetSteps(yoloePreset, [], ["scratch", "dent"])
    expect(resolved[0].params.classes).toEqual(["scratch", "dent"])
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

describe("industrial autolabel pipeline helpers", () => {
  it("builds compare5, report, and review_panels artifact URLs and displays box_filter labels", () => {
    expect(stepDisplayName("box_filter")).toBe("框后处理（NMS/包含/尺寸）")
    expect(stepDisplayName("anomalib")).toBe("Anomalib")
    expect(prelabelCompare5Url(15, 88, 360)).toBe(
      "/api/v1/prelabel/jobs/15/images/88/compare5?panel_width=360"
    )
    expect(prelabelJobReportUrl(15)).toBe("/api/v1/prelabel/jobs/15/report")
    expect(prelabelArtifactUrl(15, "review_panels", "img_88_box_0.jpg")).toBe(
      "/api/v1/prelabel/jobs/15/artifacts/review_panels/img_88_box_0.jpg"
    )
    expect(DEFAULT_INDUSTRIAL_DEFECT_TYPES).toHaveLength(8)
    expect(DEFAULT_INDUSTRIAL_DEFECT_TYPES).toContain("边缘不完整/缺损")
    expect(DEFAULT_INDUSTRIAL_DEFECT_TYPES).toContain("划痕")
  })

  it("prioritizes industrial_autolabel_full when VLM presets exist and injects project classes into VLM types", () => {
    const presets: WorkflowPreset[] = [
      {
        key: "dinov2_local",
        name: "DINOv2",
        badge: "本地",
        category: "local",
        description: "",
        needs_ok_samples: true,
        uses_vlm: false,
        produces_heatmaps: true,
        steps: [{ model: "dinov2", title: "DINOv2", params: {} }],
      },
      {
        key: "industrial_autolabel_full",
        name: "工业缺陷完整预标注",
        badge: "工业推荐",
        category: "vlm",
        description: "",
        needs_ok_samples: true,
        uses_vlm: true,
        produces_heatmaps: true,
        steps: [
          { model: "anomalib", title: "Anomalib", params: { algorithm: "patchcore" } },
          { model: "sam3", title: "SAM 3", params: { drop_invalid_mask: true } },
          { model: "box_filter", title: "框后处理", params: { min_box_frac: 0.0002 } },
          { model: "vlm", title: "VLM", params: { mode: "review", review_protocol: "strict_3img" } },
        ],
      },
    ]

    expect(pickDefaultPresetKey(presets, 1)).toBe("industrial_autolabel_full")
    expect(pickDefaultPresetKey(presets, 0)).toBe("dinov2_local")

    const resolved = resolvePresetSteps(presets[1], [], ["崩边", "深划痕"])
    expect(resolved.map((s) => s.model)).toEqual([
      "anomalib",
      "sam3",
      "box_filter",
      "vlm",
    ])
    expect(resolved[3].params.types).toEqual(["崩边", "深划痕"])
  })

  it("encodes compare5 cacheKey safely and marks box_filter as requiring input boxes", () => {
    expect(prelabelCompare5Url(15, 88, 360, "v2")).toBe(
      "/api/v1/prelabel/jobs/15/images/88/compare5?panel_width=360&v=v2"
    )
    expect(stepNeedsInputBoxes("box_filter", {})).toBe(true)
    expect(stepDisplayName("opencv")).toBe("OpenCV Python 脚本")
    expect(stepNeedsInputBoxes("opencv", {})).toBe(false)
  })

  it("inverse-maps OpenCV boxes/points and guards mismatched ROI overlays on original image view", () => {
    const roiAndResize = {
      type: "homography",
      // ROI offset (-40, -20) then 2x scale: x' = 2*(x - 40), y' = 2*(y - 20)
      matrix: [
        [2, 0, -80],
        [0, 2, -40],
        [0, 0, 1],
      ] as [
        [number, number, number],
        [number, number, number],
        [number, number, number],
      ],
      src_size: [200, 100] as [number, number],
      dst_size: [200, 120] as [number, number],
    }

    const mappedBoxes = inverseMapBoxesWithTransform(
      [{ x1: 20, y1: 20, x2: 100, y2: 60, label: "scratch", score: 0.9 }],
      roiAndResize
    )
    expect(mappedBoxes).toHaveLength(1)
    expect(mappedBoxes![0]).toMatchObject({ x1: 50, y1: 30, x2: 90, y2: 50 })

    const mappedPts = inverseMapPointsWithTransform([[40, 30]], roiAndResize)
    expect(mappedPts).toEqual([[60, 35]])

    const proj = projectResultToOriginalSpace(
      {
        model: "opencv",
        width: 200,
        height: 120,
        boxes: [{ x1: 20, y1: 20, x2: 100, y2: 60, label: "scratch", score: 0.9 }],
        points: [[40, 30]],
        output_image_b64: "iVBORw==",
        mask_overlay_b64: "iVBORw==",
        heatmap_b64: "iVBORw==",
        coord_transform: roiAndResize,
      },
      { width: 200, height: 100 }
    )
    expect(proj.inverseMapped).toBe(true)
    expect(proj.maskOverlayCompatible).toBe(false)
    expect(proj.heatmapCompatible).toBe(false)
    expect(proj.boxes[0]).toMatchObject({ x1: 50, y1: 30, x2: 90, y2: 50 })
    expect(proj.points).toEqual([[60, 35]])

    // Output size differs from original without coord_transform -> suppress mismatched overlays
    const unmapped = projectResultToOriginalSpace(
      {
        model: "opencv",
        width: 100,
        height: 60,
        boxes: [{ x1: 5, y1: 5, x2: 20, y2: 20, label: "d", score: 0.8 }],
        output_image_b64: "iVBORw==",
      },
      { width: 200, height: 100 }
    )
    expect(unmapped.unmappedGeometryWarning).toBe(true)
    expect(unmapped.boxes).toEqual([])
    expect(unmapped.maskOverlayCompatible).toBe(false)
    expect(unmapped.heatmapCompatible).toBe(false)
  })

  it("remaps OpenCV image_source_step and ok_samples_source_step cleanly on step reorder and deletion", () => {
    const initial = [
      { uid: "s0", model: "groundingdino" as const },
      { uid: "s1", model: "opencv" as const, process_ok_samples: true },
      {
        uid: "s2",
        model: "anomalib" as const,
        image_source_step: 1,
        ok_samples_source_step: 1,
      },
      { uid: "s3", model: "vlm" as const, image_source_step: 1 },
    ]

    // 1. Removing step 0 shifts references from 1 -> 0
    const afterRemoveFirst = remapDraftStepReferences(initial, initial.slice(1))
    expect(afterRemoveFirst[0].process_ok_samples).toBe(true)
    expect(afterRemoveFirst[1].image_source_step).toBe(0)
    expect(afterRemoveFirst[1].ok_samples_source_step).toBe(0)
    expect(afterRemoveFirst[2].image_source_step).toBe(0)

    // 2. Moving OpenCV step AFTER Anomalib clears invalid backward reference and clears process_ok_samples
    const swapped = [initial[0], initial[2], initial[1], initial[3]]
    const afterSwap = remapDraftStepReferences(initial, swapped)
    expect(afterSwap[1].image_source_step).toBeUndefined()
    expect(afterSwap[1].ok_samples_source_step).toBeUndefined()
    expect(afterSwap[2].process_ok_samples).toBeUndefined()
    expect(afterSwap[3].image_source_step).toBe(2)

    // 3. Deleting the OpenCV step clears all references pointing to it
    const withoutCV = initial.filter((s) => s.uid !== "s1")
    const afterDeleteCV = remapDraftStepReferences(initial, withoutCV)
    expect(afterDeleteCV[1].image_source_step).toBeUndefined()
    expect(afterDeleteCV[1].ok_samples_source_step).toBeUndefined()
    expect(afterDeleteCV[2].image_source_step).toBeUndefined()
  })

  it("supports yolo, domain_group, auto_bootstrap_ok, route_guards remap, and side_edge_blackhat template", () => {
    expect(isPrelabelModelKey("yolo")).toBe(true)
    expect(isPrelabelModelKey("domain_group")).toBe(true)
    expect(stepDisplayName("yolo")).toContain("YOLO")
    expect(stepDisplayName("domain_group")).toContain("工况分组")
    expect(stepDisplayName("if_else")).toContain("条件分支")

    expect(stepUsesBatchMode("domain_group")).toBe(true)
    expect(stepUsesBatchMode("dinov2", { auto_bootstrap_ok: true })).toBe(true)
    expect(stepUsesBatchMode("dinov2", { group_by: "none", method: "memory_bank" })).toBe(false)
    expect(stepUsesBatchMode("anomalib", { group_by: "none" })).toBe(false)
    expect(stepUsesBatchMode("anomalib", { group_by: "domain_group" })).toBe(true)
    expect(stepNeedsOKSamples("dinov2", { auto_bootstrap_ok: true })).toBe(false)
    expect(stepNeedsOKSamples("anomalib", { auto_bootstrap_ok: true })).toBe(false)

    const withGuards = [
      { uid: "g0", model: "domain_group" as const },
      { uid: "g1", model: "yolo" as const },
      {
        uid: "g2",
        model: "if_else" as const,
        params: {
          compiled_conditions: [
            { source_step_index: 1, source_output: "max_conf", operator: "gte", value: "0.25" },
          ],
        },
      },
      {
        uid: "g3",
        model: "dinov2" as const,
        route_guards: [{ if_step_index: 2, branch: "false" as const }],
      },
    ]
    const shifted = remapDraftStepReferences(withGuards, withGuards.slice(1))
    expect(shifted[1].params?.compiled_conditions).toEqual([
      { source_step_index: 0, source_output: "max_conf", operator: "gte", value: "0.25" },
    ])
    expect(shifted[2].route_guards).toEqual([{ if_step_index: 1, branch: "false" }])

    const tpl = findOpenCVTemplate("side_edge_blackhat")
    expect(tpl).toBeDefined()
    expect(tpl?.code).toContain("MORPH_BLACKHAT")
    expect(tpl?.defaultUserParams.label).toBe("Other")

    const roiTpl = findOpenCVTemplate("plane_cam8_roi_preprocess")
    expect(roiTpl).toBeDefined()
    expect(roiTpl?.category).toBe("preprocess")
    expect(roiTpl?.code).toContain("tm_cv.roi_crop")
    expect(roiTpl?.code).toContain("is_black_frame")
    expect(roiTpl?.code).toContain("edge_dark_frac")
    expect(roiTpl?.defaultUserParams.black_frame_luma_thresh).toBe(15.0)
    expect(roiTpl?.defaultUserParams.min_top_white_frac).toBe(0.55)
    expect(roiTpl?.defaultUserParams.edge_dark_frac).toBe(0.15)

    const wfTpl = findOpenCVTemplate("white_bg_box_filter")
    expect(wfTpl).toBeDefined()
    expect(wfTpl?.category).toBe("postprocess")
    expect(wfTpl?.code).toContain("dropped_white_bg")
    expect(wfTpl?.code).toContain("findContours")
    expect(wfTpl?.code).toContain("max_fg_overlap")
    expect(wfTpl?.defaultUserParams.white_luma_thresh).toBe(235.0)
    expect(wfTpl?.defaultUserParams.white_frac_thresh).toBe(0.88)
    expect(wfTpl?.defaultUserParams.std_thresh).toBe(18.0)
    expect(wfTpl?.defaultUserParams.fg_luma_thresh).toBe(220.0)
    expect(wfTpl?.defaultUserParams.max_fg_overlap).toBe(0.15)
    expect(wfTpl?.defaultUserParams.close_ksize).toBe(9)
  })
})


