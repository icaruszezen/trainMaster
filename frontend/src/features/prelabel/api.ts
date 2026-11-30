import { queryOptions } from "@tanstack/react-query"

import { apiGet, apiSend, apiUpload, type ListResponse } from "@/lib/api"

export type PrelabelModelKey =
  | "dinov2"
  | "groundingdino"
  | "sam3"
  | "vlm"
  | "locateanything"
  | "anomalib"

export type PrelabelJobStatus =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "canceled"

export type PrelabelBoxSourceKind =
  | "none"
  | "dataset_base"
  | "dataset_version"
  | "review"

export type VLMProtocol = "openai" | "anthropic"

export type WeightFileSpec = {
  path: string
  is_dir: boolean
  description: string
  approx_size: string
  download_url?: string
  hf_repo?: string
  ms_repo?: string
}

export type WeightFileStatus = WeightFileSpec & {
  present: boolean
  size_bytes: number
}

export type NodeModelReadiness = {
  node_id: number
  node_name: string
  runtime_ready: boolean
  weights_ready: boolean
  reason?: string
}

export type WeightDownload = {
  id: number
  model: PrelabelModelKey
  source: string
  status: PrelabelJobStatus
  stage: string
  progress_bytes: number
  total_bytes: number
  message: string
  error: string
  error_detail: string
  node?: { id: number; name: string } | null
  created_at: string
  updated_at: string
  started_at?: string | null
  finished_at?: string | null
}

export type ModelStatus = {
  key: PrelabelModelKey
  name: string
  category: "anomaly" | "detection" | "review" | "segmentation"
  description: string
  execution: "trainer" | "server"
  venv: string
  license: string
  commercial_restricted: boolean
  license_warning?: string
  needs_ok_samples: boolean
  needs_input_boxes: boolean
  supports_whole_image: boolean
  produces_boxes: boolean
  produces_masks: boolean
  produces_verdicts: boolean
  weights: WeightFileSpec[]
  download_hint?: string
  default_params: Record<string, unknown>
  weights_ready: boolean
  weight_files: WeightFileStatus[]
  models_dir: string
  runtime_ready_nodes: number
  full_ready_nodes: number
  workers_online: number
  active_download?: WeightDownload | null
  vlm_presets_count?: number
  node_details: NodeModelReadiness[]
}

export type PresetStep = {
  model: PrelabelModelKey
  optional?: boolean
  title: string
  params: Record<string, unknown>
}

export type WorkflowPreset = {
  key: string
  name: string
  badge: string
  description: string
  needs_ok_samples: boolean
  steps: PresetStep[]
}

export type VLMPreset = {
  id: number
  name: string
  protocol: VLMProtocol
  api_base: string
  api_key_masked: string
  has_api_key: boolean
  model: string
  default_votes: number
  timeout_seconds: number
  is_default: boolean
  created_at: string
  updated_at: string
}

export type CreateVLMPresetInput = {
  name: string
  protocol: VLMProtocol
  api_base: string
  api_key: string
  model: string
  default_votes: number
  timeout_seconds: number
  is_default: boolean
}

export type UpdateVLMPresetInput = Partial<CreateVLMPresetInput>

export type VLMTestResult = {
  ok: boolean
  latency_ms: number
  model: string
  reply?: string
  error?: string
}

export type MaskRLE = {
  size: [number, number]
  counts: string
}

export type VLMBoxVerdict = {
  is_defect: boolean
  type: string
  type_raw?: string
  reason: string
  severity?: string
  confidence: number
  consistency: number
  votes: number
}

export type ImageVerdict = {
  is_defect: boolean
  label: string
  reason: string
  severity?: string
  confidence: number
  consistency: number
  votes: number
}

export type PrelabelBox = {
  x1: number
  y1: number
  x2: number
  y2: number
  label: string
  score: number
  source_model?: string
  rejected?: boolean
  mask_path?: string
  mask_rle?: MaskRLE | null
  mask_area?: number
  mask_score?: number
  vlm?: VLMBoxVerdict | null
}

export type InputBoxSource = {
  kind: PrelabelBoxSourceKind
  version_ids?: Record<number, number>
  review_id?: number
}

export type PipelineStep = {
  step_index: number
  model: PrelabelModelKey
  params: Record<string, unknown>
}

export type StepSummary = {
  step_index: number
  model: PrelabelModelKey
  status: string
  input_boxes: number
  output_boxes: number
  rejected_boxes?: number
  masks_generated?: number
  elapsed_seconds?: number
}

export type JobSummary = {
  steps: StepSummary[]
  label_counts?: Record<string, number>
  review_auto_note?: string
}

export type JobCounts = {
  target_total: number
  target_done: number
  target_failed: number
  ok_samples: number
  images_with_boxes: number
  accepted_boxes: number
  rejected_boxes: number
  mask_count: number
}

export type JobDataset = {
  id: number
  name: string
  ok_all: boolean
  target_count: number
  ok_count: number
}

export type PrelabelJob = {
  id: number
  name: string
  description: string
  project: { id: number; name: string } | null
  preset_key: string
  input_box_source: InputBoxSource
  pipeline: PipelineStep[]
  reference_dataset_id: number | null
  reference_image_id: number | null
  status: PrelabelJobStatus
  current_step_index: number
  stage: string
  progress_done: number
  progress_total: number
  node: { id: number; name: string } | null
  attempts: number
  error: string
  error_detail: string
  summary: JobSummary
  generated_review: { id: number; name: string } | null
  counts: JobCounts
  datasets: JobDataset[]
  workers_online: number
  created_at: string
  updated_at: string
  started_at: string | null
  finished_at: string | null
}

export type PrelabelJobImage = {
  id: number
  job_id: number
  dataset_id: number
  dataset_name?: string
  image_id: number
  position: number
  rel_path: string
  file_name: string
  width: number | null
  height: number | null
  role: "target" | "ok_sample" | "ok_reference"
  status: "pending" | "done" | "failed"
  last_step_index: number
  error: string
  boxes: PrelabelBox[]
  step_outputs?: Record<string, unknown>
  image_verdict?: ImageVerdict | null
  heatmap_path?: string
  updated_at: string
}

export type CreateJobInput = {
  name?: string
  description?: string
  project_id?: number | null
  preset_key?: string
  dataset_ids: number[]
  ok_dataset_ids?: number[]
  ok_prefixes?: { dataset_id: number; prefix: string }[]
  ok_image_ids?: number[]
  reference_image_id?: number | null
  input_box_source?: InputBoxSource
  pipeline: { model: PrelabelModelKey; params: Record<string, unknown> }[]
}

export type InvokeInput = {
  dataset_id?: number
  image_id?: number
  image_b64?: string
  ok_dataset_id?: number
  ok_image_ids?: number[]
  reference_image_id?: number
  reference_b64?: string
  boxes?: PrelabelBox[]
  params?: Record<string, unknown>
  wait_seconds?: number
}

export type InvokeResult = {
  model: PrelabelModelKey
  width?: number
  height?: number
  boxes: PrelabelBox[]
  points?: [number, number][]
  image_verdict?: ImageVerdict | null
  max_score?: number | null
  heatmap_b64?: string
  mask_overlay_b64?: string
  elapsed_seconds?: number
  device?: string
  meta?: Record<string, unknown>
}

export type Invocation = {
  id: number
  model: PrelabelModelKey
  status: "queued" | "running" | "succeeded" | "failed"
  request: Record<string, unknown>
  result?: InvokeResult | null
  error: string
  error_detail: string
  node?: { id: number; name: string } | null
  created_at: string
  started_at?: string | null
  finished_at?: string | null
}

export type WeightUpload = {
  id: number
  model: PrelabelModelKey
  target_path: string
  file_name: string
  file_size: number
  received_bytes: number
  is_archive: boolean
  status: "uploading" | "completed" | "failed" | "canceled"
  error: string
  created_at: string
  updated_at: string
}

export type ExportTicket = {
  url: string
  file_name: string
  expires_at: string
}

export const MODEL_LABELS: Record<PrelabelModelKey, string> = {
  dinov2: "DINOv2",
  groundingdino: "GroundingDINO",
  sam3: "SAM 3",
  vlm: "VLM 审核",
  locateanything: "LocateAnything-3B",
  anomalib: "Anomalib",
}

export const prelabelKeys = {
  all: ["prelabel"] as const,
  models: () => [...prelabelKeys.all, "models"] as const,
  presets: () => [...prelabelKeys.all, "presets"] as const,
  vlmPresets: () => [...prelabelKeys.all, "vlm-presets"] as const,
  jobs: (filters?: { q?: string; status?: string }) =>
    [...prelabelKeys.all, "jobs", filters ?? {}] as const,
  job: (id: number) => [...prelabelKeys.all, "job", id] as const,
  jobImages: (
    id: number,
    params: { offset?: number; limit?: number; role?: string; filter?: string; q?: string }
  ) => [...prelabelKeys.all, "job-images", id, params] as const,
  invocations: (model?: string) =>
    [...prelabelKeys.all, "invocations", model ?? ""] as const,
}

export const prelabelModelsQuery = () =>
  queryOptions({
    queryKey: prelabelKeys.models(),
    queryFn: () => apiGet<ListResponse<ModelStatus>>("/api/v1/prelabel/models"),
    refetchInterval: 10_000,
  })

export const prelabelPresetsQuery = () =>
  queryOptions({
    queryKey: prelabelKeys.presets(),
    queryFn: () => apiGet<ListResponse<WorkflowPreset>>("/api/v1/prelabel/presets"),
  })

export const prelabelVLMPresetsQuery = () =>
  queryOptions({
    queryKey: prelabelKeys.vlmPresets(),
    queryFn: () => apiGet<ListResponse<VLMPreset>>("/api/v1/prelabel/vlm-presets"),
  })

export const prelabelJobsQuery = (filters?: { q?: string; status?: string }) => {
  const sp = new URLSearchParams()
  if (filters?.q) sp.set("q", filters.q)
  if (filters?.status && filters.status !== "all") sp.set("status", filters.status)
  const qs = sp.toString()
  return queryOptions({
    queryKey: prelabelKeys.jobs(filters),
    queryFn: () =>
      apiGet<ListResponse<PrelabelJob>>(
        `/api/v1/prelabel/jobs${qs ? `?${qs}` : ""}`
      ),
    refetchInterval: 5_000,
  })
}

export const prelabelJobQuery = (id: number) =>
  queryOptions({
    queryKey: prelabelKeys.job(id),
    queryFn: () => apiGet<PrelabelJob>(`/api/v1/prelabel/jobs/${id}`),
    refetchInterval: (query) => {
      const st = query.state.data?.status
      return st === "queued" || st === "running" ? 2_500 : false
    },
  })

export const prelabelJobImagesQuery = (
  id: number,
  params: { offset?: number; limit?: number; role?: string; filter?: string; q?: string }
) => {
  const sp = new URLSearchParams()
  if (params.offset) sp.set("offset", String(params.offset))
  if (params.limit) sp.set("limit", String(params.limit))
  if (params.role) sp.set("role", params.role)
  if (params.filter && params.filter !== "all") sp.set("filter", params.filter)
  if (params.q) sp.set("q", params.q)
  const qs = sp.toString()
  return queryOptions({
    queryKey: prelabelKeys.jobImages(id, params),
    queryFn: () =>
      apiGet<ListResponse<PrelabelJobImage>>(
        `/api/v1/prelabel/jobs/${id}/images${qs ? `?${qs}` : ""}`
      ),
  })
}

export const prelabelInvocationsQuery = (model?: string) => {
  const qs = model ? `?model=${encodeURIComponent(model)}&limit=15` : "?limit=15"
  return queryOptions({
    queryKey: prelabelKeys.invocations(model),
    queryFn: () => apiGet<ListResponse<Invocation>>(`/api/v1/prelabel/invocations${qs}`),
  })
}

export function createVLMPreset(input: CreateVLMPresetInput) {
  return apiSend<VLMPreset>("POST", "/api/v1/prelabel/vlm-presets", input)
}

export function updateVLMPreset(id: number, input: UpdateVLMPresetInput) {
  return apiSend<VLMPreset>("PATCH", `/api/v1/prelabel/vlm-presets/${id}`, input)
}

export function deleteVLMPreset(id: number) {
  return apiSend("DELETE", `/api/v1/prelabel/vlm-presets/${id}`)
}

export function testVLMPreset(id: number) {
  return apiSend<VLMTestResult>("POST", `/api/v1/prelabel/vlm-presets/${id}/test`)
}

export function testVLMAdhoc(input: {
  protocol: VLMProtocol
  api_base: string
  api_key: string
  model: string
  timeout_seconds?: number
}) {
  return apiSend<VLMTestResult>("POST", "/api/v1/prelabel/vlm-presets/test", input)
}

export function createPrelabelJob(input: CreateJobInput) {
  return apiSend<PrelabelJob>("POST", "/api/v1/prelabel/jobs", input)
}

export function cancelPrelabelJob(id: number) {
  return apiSend<PrelabelJob>("POST", `/api/v1/prelabel/jobs/${id}/cancel`)
}

export function retryPrelabelJob(id: number) {
  return apiSend<PrelabelJob>("POST", `/api/v1/prelabel/jobs/${id}/retry`)
}

export function deletePrelabelJob(id: number) {
  return apiSend("DELETE", `/api/v1/prelabel/jobs/${id}`)
}

export function createPrelabelJobExport(id: number) {
  return apiSend<ExportTicket>("POST", `/api/v1/prelabel/jobs/${id}/exports`)
}

export function invokePrelabelModel(model: PrelabelModelKey, input: InvokeInput) {
  return apiSend<Invocation>("POST", `/api/v1/prelabel/models/${model}/invoke`, input)
}

export function getPrelabelInvocation(id: number) {
  return apiGet<Invocation>(`/api/v1/prelabel/invocations/${id}`)
}

export function startWeightDownload(model: PrelabelModelKey, source = "auto") {
  return apiSend<WeightDownload>(
    "POST",
    `/api/v1/prelabel/models/${model}/weights/download`,
    { source }
  )
}

export function deleteModelWeights(model: PrelabelModelKey) {
  return apiSend("DELETE", `/api/v1/prelabel/models/${model}/weights`)
}

export async function uploadModelWeightFile(
  model: PrelabelModelKey,
  targetPath: string,
  file: File,
  isArchive: boolean,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal
): Promise<WeightUpload> {
  const started = await apiSend<WeightUpload>(
    "POST",
    `/api/v1/prelabel/models/${model}/weights/uploads`,
    {
      target_path: targetPath,
      file_name: file.name,
      file_size: file.size,
      is_archive: isArchive,
    },
    { signal }
  )
  const chunkSize = 8 * 1024 * 1024
  let offset = 0
  try {
    while (offset < file.size) {
      const end = Math.min(file.size, offset + chunkSize)
      const slice = file.slice(offset, end)
      const currentOffset = offset
      await apiUpload<WeightUpload>(
        "PUT",
        `/api/v1/prelabel/models/${model}/weights/uploads/${started.id}?offset=${currentOffset}`,
        slice,
        {
          signal,
          contentType: "application/octet-stream",
          onProgress: (loaded) => {
            if (onProgress && file.size > 0) {
              onProgress(Math.min(99, Math.round(((currentOffset + loaded) / file.size) * 100)))
            }
          },
        }
      )
      offset = end
    }
    const committed = await apiSend<WeightUpload>(
      "POST",
      `/api/v1/prelabel/models/${model}/weights/uploads/${started.id}/commit`,
      undefined,
      { signal }
    )
    onProgress?.(100)
    return committed
  } catch (err) {
    void apiSend(
      "POST",
      `/api/v1/prelabel/models/${model}/weights/uploads/${started.id}/cancel`
    ).catch(() => {})
    throw err
  }
}

export function prelabelArtifactUrl(
  jobId: number,
  kind: "masks" | "heatmaps",
  fileName: string
) {
  return `/api/v1/prelabel/jobs/${jobId}/artifacts/${kind}/${encodeURIComponent(fileName)}`
}
