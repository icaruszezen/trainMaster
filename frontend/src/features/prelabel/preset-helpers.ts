import type {
  PrelabelStepModelKey,
  PresetStep,
  WorkflowPreset,
} from "@/features/prelabel/api"

export function presetUsesVLM(preset: WorkflowPreset): boolean {
  if (typeof preset.uses_vlm === "boolean") {
    return preset.uses_vlm
  }
  return preset.steps.some((s) => s.model === "vlm")
}

export function presetProducesHeatmaps(preset: WorkflowPreset): boolean {
  if (typeof preset.produces_heatmaps === "boolean") {
    return preset.produces_heatmaps
  }
  return preset.steps.some((s) => modelProducesHeatmaps(s.model))
}

export function groupWorkflowPresets(presets: WorkflowPreset[]): {
  local: WorkflowPreset[]
  vlm: WorkflowPreset[]
} {
  const local: WorkflowPreset[] = []
  const vlm: WorkflowPreset[] = []
  for (const p of presets) {
    if (p.category === "vlm" || (p.category !== "local" && presetUsesVLM(p))) {
      vlm.push(p)
    } else {
      local.push(p)
    }
  }
  return { local, vlm }
}

/**
 * 为新建预标注向导挑选默认预设：
 * - 未配置任何 VLM 预设时默认使用无需 VLM 的纯本地预设（优先 dinov2_local），避免开箱报错；
 * - 已配置 VLM 预设时默认选用含 VLM 严格三图审核的工业推荐预设（优先 industrial_autolabel_full，其次 defect_recommended）。
 */
export function pickDefaultPresetKey(
  presets: WorkflowPreset[],
  vlmPresetsCount: number
): string {
  const { local, vlm } = groupWorkflowPresets(presets)
  if (vlmPresetsCount <= 0) {
    return (
      local.find((p) => p.key === "dinov2_local")?.key ??
      local[0]?.key ??
      presets[0]?.key ??
      "dinov2_local"
    )
  }
  return (
    vlm.find((p) => p.key === "industrial_autolabel_full")?.key ??
    vlm.find((p) => p.key === "defect_recommended")?.key ??
    vlm[0]?.key ??
    local[0]?.key ??
    "industrial_autolabel_full"
  )
}

/**
 * 按预设生成步骤列表：
 * - 核心步骤（optional !== true）始终包含；
 * - 可选步骤（optional === true，如 SAM 2.1 / SAM 3）默认关闭，仅当出现在 enabledOptionalModels 时加入。
 */
export function resolvePresetSteps(
  preset: WorkflowPreset,
  enabledOptionalModels: readonly PrelabelStepModelKey[] = [],
  projectClasses: readonly string[] = []
): PresetStep[] {
  const enabled = new Set(enabledOptionalModels)
  return preset.steps
    .filter((st) => !st.optional || enabled.has(st.model))
    .map((st) => {
      const injected: Record<string, unknown> = {}
      if (projectClasses.length > 0) {
        if (st.model === "groundingdino" || st.model === "llmdet") {
          injected.caption = projectClasses.join(" . ")
        } else if (st.model === "yoloe26" && (st.params.prompt_mode ?? "text") === "text") {
          injected.classes = [...projectClasses]
        } else if (st.model === "wevisone" && !st.params.query) {
          injected.query = projectClasses.join(", ")
        } else if (
          st.model === "sam3" &&
          st.params.prompt_mode === "text" &&
          !st.params.text_prompt
        ) {
          injected.text_prompt = projectClasses[0]
        } else if (st.model === "vlm") {
          injected.types = [...projectClasses]
        }
      }
      return {
        ...st,
        params: {
          ...st.params,
          ...injected,
        },
      }
    })
}

export function modelProducesHeatmaps(model: PrelabelStepModelKey): boolean {
  return model === "dinov2" || model === "anomalib" || model === "musc"
}

export function modelProducesMasks(model: PrelabelStepModelKey): boolean {
  return (
    model === "sam2" ||
    model === "sam3" ||
    model === "yoloe26" ||
    model === "wevisone"
  )
}

export function stepUsesBatchMode(
  model: PrelabelStepModelKey,
  params?: Record<string, unknown>
): boolean {
  if (model === "musc") return true
  if (model === "dinov2") {
    const method = String(params?.method ?? "subspacead").toLowerCase()
    return method !== "memory_bank" && Boolean(params?.batch_zero_shot)
  }
  return false
}

export function stepNeedsOKSamples(
  model: PrelabelStepModelKey,
  params?: Record<string, unknown>
): boolean {
  if (model === "anomalib") {
    return String(params?.algorithm ?? "patchcore").toLowerCase() !== "winclip"
  }
  if (model === "dinov2") {
    const method = String(params?.method ?? "subspacead").toLowerCase()
    return method === "memory_bank" || !params?.batch_zero_shot
  }
  return false
}

export function stepNeedsInputBoxes(
  model: PrelabelStepModelKey,
  params?: Record<string, unknown>
): boolean {
  if (model === "box_filter") return true
  if (model === "sam2") return true
  if (model === "sam3") {
    const mode = String(params?.prompt_mode ?? "box").toLowerCase()
    if (mode === "text") return false
    if (
      mode === "exemplar" &&
      Array.isArray(params?.exemplar_boxes) &&
      params.exemplar_boxes.length > 0
    ) {
      return false
    }
    return true
  }
  if (model === "yoloe26") {
    const mode = String(params?.prompt_mode ?? "text").toLowerCase()
    if (mode !== "visual") return false
    if (
      Array.isArray(params?.exemplar_boxes) &&
      params.exemplar_boxes.length > 0
    ) {
      return false
    }
    return true
  }
  return false
}
