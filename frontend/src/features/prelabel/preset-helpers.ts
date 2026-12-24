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
    vlm.find((p) => p.key === "industrial_autolabel_3branch_py")?.key ??
    vlm.find((p) => p.key === "industrial_autolabel_full")?.key ??
    vlm.find((p) => p.key === "defect_recommended")?.key ??
    vlm[0]?.key ??
    local[0]?.key ??
    "industrial_autolabel_3branch_py"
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
  return (
    model === "dinov2" ||
    model === "dinov3" ||
    model === "anomalib" ||
    model === "musc"
  )
}

export function modelProducesMasks(model: PrelabelStepModelKey): boolean {
  return (
    model === "sam2" ||
    model === "sam3" ||
    model === "yoloe26" ||
    model === "wevisone" ||
    model === "result_merge"
  )
}

export function stepUsesBatchMode(
  model: PrelabelStepModelKey,
  params?: Record<string, unknown>
): boolean {
  if (model === "musc" || model === "domain_group") return true
  const groupBy = String(params?.group_by ?? "none").trim().toLowerCase()
  const hasGrouping = groupBy !== "" && groupBy !== "none"
  if (model === "anomalib") {
    return Boolean(params?.auto_bootstrap_ok) || hasGrouping
  }
  if (model === "dinov2" || model === "dinov3") {
    if (Boolean(params?.auto_bootstrap_ok) || hasGrouping) {
      return true
    }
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
    if (params?.auto_bootstrap_ok) return false
    return String(params?.algorithm ?? "patchcore").toLowerCase() !== "winclip"
  }
  if (model === "dinov2" || model === "dinov3") {
    if (params?.auto_bootstrap_ok) return false
    const method = String(params?.method ?? "subspacead").toLowerCase()
    return method === "memory_bank" || !params?.batch_zero_shot
  }
  return false
}

export function stepNeedsInputBoxes(
  model: PrelabelStepModelKey,
  params?: Record<string, unknown>
): boolean {
  if (model === "box_filter" || model === "result_merge") return true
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

export type RemappableDraftStep = {
  uid: string
  model: PrelabelStepModelKey
  params?: Record<string, unknown>
  image_source_step?: number | null
  ok_samples_source_step?: number | null
  process_ok_samples?: boolean
  boxes_source_step?: number | null
  masks_source_step?: number | null
  heatmap_source_step?: number | null
  points_source_step?: number | null
  merge_source_steps?: number[]
  merge_source_labels?: string[]
  route_guards?: { if_step_index: number; branch: "true" | "false" }[]
  disabled?: boolean
}

/**
 * Re-indexes step reference pointers (`image_source_step`, `ok_samples_source_step`,
 * `boxes_source_step`, `masks_source_step`, `heatmap_source_step`, `points_source_step`,
 * `merge_source_steps`, and `process_ok_samples`) after reordering or deleting steps in
 * the New Prelabel Job editor so downstream steps never point to missing or later steps.
 */
export function remapDraftStepReferences<T extends RemappableDraftStep>(
  prevSteps: readonly T[],
  nextSteps: readonly T[]
): T[] {
  const newIndexByUid = new Map<string, number>()
  nextSteps.forEach((s, idx) => newIndexByUid.set(s.uid, idx))

  const prevOkConsumers = new Set<string>()
  for (const s of prevSteps) {
    if (
      typeof s.ok_samples_source_step === "number" &&
      s.ok_samples_source_step >= 0 &&
      s.ok_samples_source_step < prevSteps.length
    ) {
      prevOkConsumers.add(prevSteps[s.ok_samples_source_step].uid)
    }
  }

  const remapPointer = (
    oldIdx: number | null | undefined,
    newIdx: number,
    requireOpenCV = false
  ): number | undefined => {
    if (typeof oldIdx !== "number" || oldIdx < 0 || oldIdx >= prevSteps.length) {
      return undefined
    }
    const mapped = newIndexByUid.get(prevSteps[oldIdx].uid)
    if (mapped === undefined || mapped >= newIdx) return undefined
    if (requireOpenCV && nextSteps[mapped].model !== "opencv") return undefined
    return mapped
  }

  const nextOkConsumers = new Set<number>()
  const remapped = nextSteps.map((step, newIdx) => {
    const nextImgSrc = remapPointer(step.image_source_step, newIdx, true)
    const nextOkSrc = remapPointer(step.ok_samples_source_step, newIdx, true)
    if (nextOkSrc !== undefined) {
      nextOkConsumers.add(nextOkSrc)
    }
    const nextBoxesSrc = remapPointer(step.boxes_source_step, newIdx)
    const nextMasksSrc = remapPointer(step.masks_source_step, newIdx)
    const nextHeatmapSrc = remapPointer(step.heatmap_source_step, newIdx)
    const nextPointsSrc = remapPointer(step.points_source_step, newIdx)

    const updated: T = { ...step }
    const setOrDel = (
      key:
        | "image_source_step"
        | "ok_samples_source_step"
        | "boxes_source_step"
        | "masks_source_step"
        | "heatmap_source_step"
        | "points_source_step",
      val: number | undefined
    ) => {
      if (val !== undefined) {
        updated[key] = val
      } else {
        delete updated[key]
      }
    }
    setOrDel("image_source_step", nextImgSrc)
    setOrDel("ok_samples_source_step", nextOkSrc)
    setOrDel("boxes_source_step", nextBoxesSrc)
    setOrDel("masks_source_step", nextMasksSrc)
    setOrDel("heatmap_source_step", nextHeatmapSrc)
    setOrDel("points_source_step", nextPointsSrc)

    if (Array.isArray(step.merge_source_steps)) {
      const nextMerge: number[] = []
      const nextLabels: string[] = []
      const oldEnabled =
        step.params?.enabled_inputs && typeof step.params.enabled_inputs === "object"
          ? (step.params.enabled_inputs as Record<string, unknown>)
          : null
      const nextEnabled: Record<string, boolean> = {}
      const nextBranchLabels: Record<string, string> = {}

      step.merge_source_steps.forEach((oldSrc, bi) => {
        const mapped = remapPointer(oldSrc, newIdx)
        if (mapped === undefined) return
        const newKey = `boxes_${nextMerge.length + 1}`
        const oldKey = `boxes_${bi + 1}`
        const lbl = step.merge_source_labels?.[bi] ?? ""
        nextMerge.push(mapped)
        nextLabels.push(lbl)
        if (oldEnabled) {
          nextEnabled[newKey] = oldEnabled[oldKey] !== false
        }
        if (lbl) {
          nextBranchLabels[newKey] = lbl
        }
      })

      if (nextMerge.length > 0) {
        updated.merge_source_steps = nextMerge
        updated.merge_source_labels = nextLabels
        if (updated.params && oldEnabled) {
          updated.params = {
            ...updated.params,
            enabled_inputs: nextEnabled,
            branch_labels: nextBranchLabels,
          }
        }
      } else {
        delete updated.merge_source_steps
        delete updated.merge_source_labels
      }
    }

    if (Array.isArray(step.route_guards) && step.route_guards.length > 0) {
      const nextGuards: { if_step_index: number; branch: "true" | "false" }[] = []
      for (const g of step.route_guards) {
        const mapped = remapPointer(g.if_step_index, newIdx)
        if (mapped !== undefined && nextSteps[mapped].model === "if_else") {
          nextGuards.push({ if_step_index: mapped, branch: g.branch })
        }
      }
      if (nextGuards.length > 0) {
        updated.route_guards = nextGuards
      } else {
        delete updated.route_guards
      }
    }

    if (
      step.model === "if_else" &&
      updated.params &&
      Array.isArray(updated.params.compiled_conditions)
    ) {
      const nextConds: Record<string, unknown>[] = []
      for (const rawCond of updated.params.compiled_conditions as Record<string, unknown>[]) {
        const oldSrc =
          typeof rawCond?.source_step_index === "number" ? rawCond.source_step_index : undefined
        const mapped = remapPointer(oldSrc, newIdx)
        if (mapped !== undefined) {
          nextConds.push({ ...rawCond, source_step_index: mapped })
        }
      }
      updated.params = {
        ...updated.params,
        compiled_conditions: nextConds,
      }
    }

    return updated
  })

  return remapped.map((step, idx) => {
    if (step.model !== "opencv") return step
    if (nextOkConsumers.has(idx)) {
      return step.process_ok_samples ? step : { ...step, process_ok_samples: true }
    }
    if (step.process_ok_samples && prevOkConsumers.has(step.uid)) {
      const copy = { ...step }
      delete copy.process_ok_samples
      return copy
    }
    return step
  })
}

