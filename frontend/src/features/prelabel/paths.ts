/**
 * 智能预标注与 AI配置中心模块的路由地址与查询参数解析（与 config/navigation、router 保持一致）。
 */
import type { PrelabelModelKey } from "@/features/prelabel/api"

export const PRELABEL_PATH = "/ai/prelabel"
export const NEW_PRELABEL_JOB_PATH = "/ai/prelabel/new"
export const AI_CONFIG_PATH = "/ai/config"

export type PrelabelTab = "jobs" | "playground"
export type AiConfigTab = "services" | "models" | "llm"

const PRELABEL_MODEL_KEYS = new Set<string>([
  "dinov2",
  "dinov3",
  "anomalib",
  "musc",
  "llmdet",
  "groundingdino",
  "yoloe26",
  "wevisone",
  "locateanything",
  "sam2",
  "sam3",
  "vlm",
  "opencv",
  "yolo",
  "domain_group",
])

export function isPrelabelModelKey(
  value: string | null | undefined
): value is PrelabelModelKey {
  return Boolean(value && PRELABEL_MODEL_KEYS.has(value))
}

export function prelabelJobDetailPath(id: number): string {
  return `${PRELABEL_PATH}/${id}`
}

export function prelabelPlaygroundPath(model?: PrelabelModelKey): string {
  const params = new URLSearchParams()
  params.set("tab", "playground")
  if (model) {
    params.set("model", model)
  }
  return `${PRELABEL_PATH}?${params.toString()}`
}

export function aiConfigPath(tab?: AiConfigTab): string {
  if (!tab || tab === "services") {
    return AI_CONFIG_PATH
  }
  return `${AI_CONFIG_PATH}?tab=${tab}`
}

export function parsePrelabelTab(raw: string | null): PrelabelTab {
  return raw === "playground" ? "playground" : "jobs"
}

/**
 * 解析 AI配置中心的页签参数，兼容历史上 `/annotation/prelabel?tab=vlm` 的写法。
 */
export function parseAiConfigTab(raw: string | null): AiConfigTab {
  if (raw === "models") return "models"
  if (raw === "llm" || raw === "vlm") return "llm"
  return "services"
}

/**
 * 判断查询参数中的 tab 是否属于已迁移至「AI配置中心」的配置页签。
 */
export function isMovedConfigTab(raw: string | null): boolean {
  return raw === "services" || raw === "models" || raw === "llm" || raw === "vlm"
}

/**
 * 将历史 `/annotation/prelabel`（或携带旧配置 tab 的 `/ai/prelabel`）查询参数映射为新目标路径。
 */
export function resolveLegacyPrelabelRedirect(
  searchParams: URLSearchParams
): string {
  const rawTab = searchParams.get("tab")
  if (isMovedConfigTab(rawTab)) {
    return aiConfigPath(parseAiConfigTab(rawTab))
  }
  if (rawTab === "playground") {
    const rawModel = searchParams.get("model")
    return prelabelPlaygroundPath(
      isPrelabelModelKey(rawModel) ? rawModel : undefined
    )
  }
  return PRELABEL_PATH
}
