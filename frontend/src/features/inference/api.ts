/**
 * 在线推理测试 API 客户端（`/api/v1/inference`）。
 *
 * 与后端 `backend/internal/inference/types.go` 的 JSON 字段保持严格一致。
 */
import { queryOptions } from "@tanstack/react-query"

import { ApiError, apiGet, apiSend, parseErrorResponse } from "@/lib/api"

export type InferencePostprocess = "auto" | "nms" | "end2end"

export type Detection = {
  class_id: number
  label: string
  confidence: number
  /** `[x1, y1, x2, y2]` 像素坐标。 */
  bbox: [number, number, number, number]
  /** OBB 旋转框四顶点 `[[x, y], ...]`。 */
  obb?: [number, number][]
  /** OBB 旋转角（弧度）。 */
  angle?: number
  /** 实例分割轮廓多边形列表（像素坐标）。 */
  polygons?: [number, number][][]
  /** 姿态关键点 `[[x, y, conf], ...]`。 */
  keypoints?: [number, number, number][]
}

export type Classification = {
  class_id: number
  label: string
  confidence: number
}

export type SpeedMetrics = {
  preprocess_ms: number
  inference_ms: number
  postprocess_ms: number
  total_ms: number
  model_load_ms: number
}

export type PredictResponse = {
  request_id: string
  model_id: number
  task: string
  node_id: number
  node_name: string
  device: string
  device_name: string
  cold_start: boolean
  used_end2end: boolean
  imgsz: [number, number]
  conf_floor: number
  iou: number
  max_det: number
  width: number
  height: number
  class_names: string[]
  detections: Detection[]
  classifications: Classification[]
  speed: SpeedMetrics
  truncated: boolean
}

export type WorkerGPU = {
  index: number
  name: string
  memory_total_bytes: number | null
  memory_used_bytes: number | null
  memory_free_bytes: number | null
  utilization_percent: number | null
}

export type WarmModelState = {
  state: "idle" | "loading" | "ready" | string
  model_id: number
  model_title: string
  task: string
  device: string
  device_name: string
  loaded_at: string | null
  last_used_at: string | null
  idle_ttl_seconds: number
  idle_remaining_seconds: number
}

export type WorkerNode = {
  id: number
  name: string
  online: boolean
  inference_ready: boolean
  busy: boolean
  queue_depth: number
  gpus: WorkerGPU[]
  warm_model: WarmModelState | null
}

export type WorkersResponse = {
  workers_online: number
  nodes: WorkerNode[]
}

export type UnloadResponse = {
  unloaded_nodes: number[]
}

export type PredictRequestParams = {
  modelId: number
  file: File
  conf?: number
  iou?: number
  imgsz?: number | null
  maxDet?: number
  postprocess?: InferencePostprocess
  nodeId?: number | null
  device?: string
}

export const INFERENCE_PATH = "/models/inference"

export function inferenceModelPath(modelId: number) {
  return `${INFERENCE_PATH}?model_id=${modelId}`
}

export const inferenceKeys = {
  all: ["inference"] as const,
  workers: () => [...inferenceKeys.all, "workers"] as const,
}

export function inferenceWorkersQuery() {
  return queryOptions({
    queryKey: inferenceKeys.workers(),
    queryFn: ({ signal }) =>
      apiGet<WorkersResponse>("/api/v1/inference/workers", { signal }),
    refetchInterval: 5000,
    staleTime: 2000,
  })
}

export async function predictImage(
  params: PredictRequestParams,
  signal?: AbortSignal
): Promise<PredictResponse> {
  const form = new FormData()
  form.append("image", params.file, params.file.name || "image.png")
  form.append("model_id", String(params.modelId))
  if (params.conf !== undefined) {
    form.append("conf", String(params.conf))
  }
  if (params.iou !== undefined) {
    form.append("iou", String(params.iou))
  }
  if (params.imgsz !== undefined && params.imgsz !== null && params.imgsz > 0) {
    form.append("imgsz", String(params.imgsz))
  }
  if (params.maxDet !== undefined) {
    form.append("max_det", String(params.maxDet))
  }
  if (params.postprocess && params.postprocess !== "auto") {
    form.append("postprocess", params.postprocess)
  }
  if (params.nodeId !== undefined && params.nodeId !== null && params.nodeId > 0) {
    form.append("node_id", String(params.nodeId))
  }
  if (params.device && params.device !== "auto") {
    form.append("device", params.device)
  }

  let response: Response
  try {
    response = await fetch("/api/v1/inference/predict", {
      method: "POST",
      body: form,
      headers: { Accept: "application/json" },
      signal,
    })
  } catch (error) {
    if (signal?.aborted) {
      throw error
    }
    throw new ApiError(0, "network_error", "无法连接到服务器")
  }

  if (!response.ok) {
    throw await parseErrorResponse(response)
  }
  try {
    return (await response.json()) as PredictResponse
  } catch {
    throw new ApiError(
      response.status,
      "invalid_response",
      "服务器返回了无法解析的推理结果"
    )
  }
}

export function unloadInferenceWorker(nodeId?: number) {
  return apiSend<UnloadResponse>("POST", "/api/v1/inference/unload", {
    node_id: nodeId ?? 0,
  })
}
