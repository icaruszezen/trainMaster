import { queryOptions } from "@tanstack/react-query"

import { apiGet, apiSend, apiUpload, type ListResponse } from "@/lib/api"

export type PrelabelModelKey =
  | "dinov2"
  | "dinov3"
  | "anomalib"
  | "musc"
  | "llmdet"
  | "groundingdino"
  | "yoloe26"
  | "wevisone"
  | "locateanything"
  | "sam2"
  | "sam3"
  | "vlm"
  | "opencv"
  | "yolo"
  | "domain_group"

export type PrelabelStepModelKey =
  | PrelabelModelKey
  | "box_filter"
  | "result_merge"
  | "if_else"

export type RouteGuard = {
  if_step_index: number
  branch: "true" | "false"
}

export type CoordTransform = {
  type: "identity" | "roi" | "resize" | "affine" | "homography" | string
  matrix: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ]
  src_size?: [number, number]
  dst_size?: [number, number]
}

export const DEFAULT_INDUSTRIAL_DEFECT_TYPES: readonly string[] = [
  "边缘不完整/缺损",
  "凹陷",
  "磕碰",
  "开裂",
  "划痕",
  "脏污",
  "刮伤",
  "异物",
]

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
  optional?: boolean
  alternatives?: string[]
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
  category: "anomaly" | "detection" | "review" | "segmentation" | "vision"
  description: string
  execution: "trainer" | "server"
  venv: string
  license: string
  commercial_restricted: boolean
  license_warning?: string
  needs_ok_samples: boolean
  needs_input_boxes: boolean
  supports_whole_image: boolean
  supports_batch_mode?: boolean
  produces_boxes: boolean
  produces_masks: boolean
  produces_heatmaps?: boolean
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
  running_services_count?: number
  active_download?: WeightDownload | null
  vlm_presets_count?: number
  node_details: NodeModelReadiness[]
}

export type PresetStep = {
  model: PrelabelStepModelKey
  optional?: boolean
  title: string
  node_key?: string
  params: Record<string, unknown>
  image_source_step?: number | null
  ok_samples_source_step?: number | null
  process_ok_samples?: boolean
  boxes_source_step?: number | null
  masks_source_step?: number | null
  heatmap_source_step?: number | null
  points_source_step?: number | null
  merge_source_steps?: number[]
  merge_source_labels?: string[]
  route_guards?: RouteGuard[]
  disabled?: boolean
}

export type WorkflowPreset = {
  key: string
  name: string
  badge: string
  category?: "local" | "vlm"
  description: string
  needs_ok_samples: boolean
  uses_vlm?: boolean
  produces_heatmaps?: boolean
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

export type VLMPose = {
  offset: "none" | "slight" | "medium" | "large" | string
  rotation_deg: number
  shift?: string
}

export type VLMComplete = {
  complete: boolean
  missing_part?: string
}

export type ImageFlag = {
  kind: "tilt" | "incomplete" | string
  text: string
  offset?: string
  rotation_deg?: number | null
  shift?: string
  missing_part?: string
}

export type HeatStats = {
  min: number
  mean: number
  max: number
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
  review_status?:
    | "vlm_labeled"
    | "vlm_dropped"
    | "needs_review"
    | "vlm_conflict"
    | string
  pose?: VLMPose | null
  complete?: VLMComplete | null
  panel?: string
  used_cloud?: boolean
}

export type VLMBoxRecord = {
  box_id: number
  bbox: [number, number, number, number]
  is_defect: boolean
  status:
    | "vlm_labeled"
    | "vlm_dropped"
    | "needs_review"
    | "vlm_conflict"
    | string
  type: string
  confidence: number
  reason: string
  pose?: VLMPose | null
  complete?: VLMComplete | null
  panel?: string
  ok_ref_file?: string
  _sys?: string
  _usr?: string
  _text?: string
  system_prompt?: string
  user_prompt?: string
  raw_reply?: string
  used_cloud?: boolean
  votes?: number
  error?: string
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
  sources?: string[]
  review_status?:
    | "vlm_labeled"
    | "vlm_dropped"
    | "needs_review"
    | "vlm_conflict"
    | string
  rejected?: boolean
  mask_path?: string
  mask_rle?: MaskRLE | null
  mask_area?: number
  mask_score?: number
  heat_stats?: HeatStats | null
  vlm?: VLMBoxVerdict | null
}

export type InputBoxSource = {
  kind: PrelabelBoxSourceKind
  version_ids?: Record<number, number>
  review_id?: number
}

export type PipelineStep = {
  step_index: number
  node_key?: string
  title?: string
  model: PrelabelStepModelKey
  params: Record<string, unknown>
  service_id?: number | null
  node_id?: number | null
  device?: string
  image_source_step?: number | null
  ok_samples_source_step?: number | null
  process_ok_samples?: boolean
  boxes_source_step?: number | null
  masks_source_step?: number | null
  heatmap_source_step?: number | null
  points_source_step?: number | null
  merge_source_steps?: number[]
  merge_source_labels?: string[]
  route_guards?: RouteGuard[]
  disabled?: boolean
}

export type DataCheckSummary = {
  ok_total: number
  ok_unique: number
  ok_duplicates_removed: number
  ng_total: number
  warnings?: string[]
  defect_types?: string[]
}

export type CalibrationInfo = {
  method?: string
  mode?: string
  ok_count: number
  ok_dedup_removed?: number
  ok_peak_p50?: number
  ok_peak_p95?: number
  ok_peak_p99?: number
  ok_p50?: number
  ok_p95?: number
  ok_p99?: number
  ok_mean?: number
  ok_std?: number
  threshold: number
  multiplier?: number
  effective_threshold: number
  ok_recheck_fp_images: number
  ok_recheck_fp_boxes: number
  ok_recheck_rate?: number
  model?: string
  algorithm?: string
  backbone?: string
  image_size?: number
}

export type FunnelMetrics = {
  ok_total: number
  ok_unique: number
  ok_duplicates_removed?: number
  ok_recheck_fp_images: number
  ok_recheck_fp_boxes: number
  ng_total: number
  detected_images: number
  detection_rate: number
  candidate_boxes: number
  avg_boxes_per_image: number
  vlm_kept_boxes: number
  vlm_pass_rate: number
  vlm_dropped_boxes: number
  needs_review_boxes: number
  images_with_labels: number
  masks_generated: number
  flagged_images: number
  tilt_images: number
  incomplete_images: number
}

export type AnnotationVersion = {
  id: number
  job_id: number
  version_no: number
  name: string
  kind: "initial" | "threshold_recompute" | "vlm_relabel" | string
  source_ann_id?: number | null
  is_active: boolean
  vlm_labeled: boolean
  params?: Record<string, unknown>
  summary?: Record<string, unknown>
  funnel?: FunnelMetrics | null
  generated_review?: { id: number; name: string } | null
  created_at: string
}

export type RecomputeBoxesInput = {
  name?: string
  source_ann_id?: number | null
  box_source?: "heat" | "mask" | "vis"
  box_sources?: ("mask" | "heat" | "vis")[]
  combine_mode?: "union" | "intersection"
  threshold_multiplier?: number | null
  threshold_override?: number | null
  heat_ratio?: number | null
  min_core_ratio?: number | null
  vis_thr?: number | null
  peak_window?: number
  nms_iou?: number | null
  contain_thr?: number | null
  min_box_frac?: number | null
  max_box_frac?: number | null
  min_area?: number | null
  max_boxes?: number
  default_label?: string
}

export type VLMRelabelInput = {
  name?: string
  source_ann_id?: number | null
  preset_id?: number | null
  cloud_preset_id?: number | null
  cloud_mode?: "off" | "low" | "all"
  cloud_conf_threshold?: number | null
  types?: string[]
  object_context?: string
  prompt?: string
  votes?: number
  workers?: number
  disable_thinking?: boolean | null
}

export type SyncReviewInput = {
  annotation_id?: number | null
  name?: string
}

export type PrelabelExportWhat = "all" | "coco" | "yolo" | "masks" | "report"

export type StepSummary = {
  step_index: number
  model: PrelabelStepModelKey
  status: string
  input_boxes: number
  output_boxes: number
  rejected_boxes?: number
  needs_review_boxes?: number
  masks_generated?: number
  flagged_images?: number
  elapsed_seconds?: number
  service_id?: number | null
  device?: string
  calibration?: CalibrationInfo | null
}

export type JobSummary = {
  steps: StepSummary[]
  label_counts?: Record<string, number>
  review_auto_note?: string
  vlm_labeled?: boolean
  vlm_types?: string[]
  vlm_prompt?: string
  funnel?: FunnelMetrics | null
}

export type JobCounts = {
  target_total: number
  target_done: number
  target_failed: number
  ok_samples: number
  images_with_boxes: number
  accepted_boxes: number
  rejected_boxes: number
  needs_review_boxes?: number
  mask_count: number
  heatmap_count?: number
  raw_heatmap_count?: number
  flagged_images?: number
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
  pipeline_template_id?: number | null
  pipeline_template_name?: string
  input_box_source: InputBoxSource
  pipeline: PipelineStep[]
  reference_dataset_id: number | null
  reference_image_id: number | null
  target_node_id?: number | null
  target_device?: string
  service_bindings?: Record<string, number>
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
  data_check?: DataCheckSummary | null
  calibration?: CalibrationInfo | null
  funnel?: FunnelMetrics | null
  active_annotation_id?: number | null
  annotations_count?: number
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
  source_boxes?: PrelabelBox[]
  step_outputs?: Record<string, unknown>
  image_verdict?: ImageVerdict | null
  heatmap_path?: string
  raw_heatmap_path?: string
  nearest_ok_dataset_id?: number | null
  nearest_ok_image_id?: number | null
  nearest_ok_score?: number | null
  image_flags?: ImageFlag[]
  pose_summary?: VLMPose | null
  complete_summary?: VLMComplete | null
  vlm_records?: VLMBoxRecord[]
  max_score?: number | null
  domain_group?: string
  route_flags?: Record<string, boolean>
  triage_bucket?: string
  risk_score?: number
  updated_at: string
}

export type CreateJobInput = {
  name?: string
  description?: string
  project_id?: number | null
  preset_key?: string
  pipeline_template_id?: number | null
  pipeline_template_name?: string
  dataset_ids: number[]
  ok_dataset_ids?: number[]
  ok_prefixes?: { dataset_id: number; prefix: string }[]
  ok_image_ids?: number[]
  reference_image_id?: number | null
  input_box_source?: InputBoxSource
  pipeline: {
    node_key?: string
    title?: string
    model: PrelabelStepModelKey
    params: Record<string, unknown>
    service_id?: number | null
    node_id?: number | null
    device?: string
    image_source_step?: number | null
    ok_samples_source_step?: number | null
    process_ok_samples?: boolean
    boxes_source_step?: number | null
    masks_source_step?: number | null
    heatmap_source_step?: number | null
    points_source_step?: number | null
    merge_source_steps?: number[]
    merge_source_labels?: string[]
    disabled?: boolean
  }[]
  target_node_id?: number | null
  target_device?: string
  service_bindings?: Record<string, number>
  prefer_service?: boolean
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
  points?: [number, number][]
  params?: Record<string, unknown>
  wait_seconds?: number
  service_id?: number
  prefer_service?: boolean
  node_id?: number
  device?: string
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
  output_image_b64?: string
  coord_transform?: CoordTransform | null
  scalars?: Record<string, number | string | boolean>
  logs?: string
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
  target_node_id?: number | null
  target_device?: string
  service_id?: number | null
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

export type ModelServiceStatus =
  | "stopped"
  | "starting"
  | "syncing_weights"
  | "loading"
  | "running"
  | "stopping"
  | "failed"

export type ModelService = {
  id: number
  name: string
  model: PrelabelModelKey
  node_id: number
  node_name: string
  node_address: string
  node_online: boolean
  node_in_container: boolean
  device: string
  actual_device: string
  gpu_name?: string
  port: number
  desired_state: "running" | "stopped"
  status: ModelServiceStatus
  auto_start: boolean
  idle_timeout_minutes: number
  default_params: Record<string, unknown>
  ok_dataset_id?: number | null
  ok_dataset_name?: string
  ok_image_ids?: number[]
  auth_enabled: boolean
  api_key_masked?: string
  api_key?: string
  has_api_key: boolean
  advertised_host?: string
  direct_url: string
  proxy_path: string
  same_host_docker: boolean
  memory_bank_size: number
  requests_total: number
  avg_latency_ms: number
  last_request_at?: string | null
  restart_count: number
  error: string
  error_detail: string
  log_tail?: string
  config_version: number
  started_at?: string | null
  stopped_at?: string | null
  last_heartbeat_at?: string | null
  created_at: string
  updated_at: string
}

export type CreateModelServiceInput = {
  name?: string
  model: PrelabelModelKey
  node_id: number
  device: string
  port?: number
  auto_start?: boolean
  start_immediately?: boolean
  idle_timeout_minutes?: number
  default_params?: Record<string, unknown>
  ok_dataset_id?: number | null
  ok_image_ids?: number[]
  auth_enabled?: boolean
  api_key?: string
}

export type UpdateModelServiceInput = {
  name?: string
  device?: string
  port?: number
  auto_start?: boolean
  idle_timeout_minutes?: number
  default_params?: Record<string, unknown>
  ok_dataset_id?: number
  ok_image_ids?: number[]
  auth_enabled?: boolean
  api_key?: string
}

export type ServiceBadge = {
  id: number
  name: string
  model: PrelabelModelKey
  device: string
  port: number
  status: ModelServiceStatus
}

export type ServeNodeGPU = {
  index: number
  name: string
  memory_total_bytes?: number | null
  memory_used_bytes?: number | null
  memory_free_bytes?: number | null
  utilization_percent?: number | null
  temperature_c?: number | null
  process_count?: number | null
  services: ServiceBadge[]
}

export type ServeNodeSummary = {
  id: number
  name: string
  hostname: string
  address: string
  online: boolean
  in_container: boolean
  accelerator: string
  serve_host: string
  serve_port_min: number
  serve_port_max: number
  suggested_port: number
  used_ports: number[]
  gpus: ServeNodeGPU[]
  cpu_services: ServiceBadge[]
  capabilities: Record<
    string,
    {
      runtime_ready: boolean
      weights_ready: boolean
      venv_path?: string
      missing?: string[]
      reason?: string
    }
  >
}

export const MODEL_LABELS: Record<PrelabelModelKey, string> = {
  dinov2: "DINOv2 / SubspaceAD",
  dinov3: "DINOv3",
  anomalib: "Anomalib",
  musc: "MuSc 零 OK 互评",
  llmdet: "LLMDet",
  groundingdino: "GroundingDINO",
  yoloe26: "YOLOE-26",
  wevisone: "WeVisOne-VL",
  locateanything: "LocateAnything-3B",
  sam2: "SAM 2.1",
  sam3: "SAM 3",
  vlm: "VLM 视觉大模型",
  opencv: "OpenCV Python 脚本",
  yolo: "YOLO 仓库模型",
  domain_group: "自动工况分组",
}

export const STEP_LABELS: Record<PrelabelStepModelKey, string> = {
  ...MODEL_LABELS,
  box_filter: "框后处理（NMS/包含/尺寸）",
  result_merge: "多路结果合并（掩码并/交/NMS）",
  if_else: "条件分支（IF / ELSE）",
}

export function stepDisplayName(model: PrelabelStepModelKey | string): string {
  return (STEP_LABELS as Record<string, string>)[model] ?? model
}

export const prelabelKeys = {
  all: ["prelabel"] as const,
  models: () => [...prelabelKeys.all, "models"] as const,
  presets: () => [...prelabelKeys.all, "presets"] as const,
  vlmPresets: () => [...prelabelKeys.all, "vlm-presets"] as const,
  services: (filters?: { model?: string; node_id?: number; status?: string }) =>
    [...prelabelKeys.all, "services", filters ?? {}] as const,
  serveNodes: () => [...prelabelKeys.all, "serve-nodes"] as const,
  jobs: (filters?: { q?: string; status?: string }) =>
    [...prelabelKeys.all, "jobs", filters ?? {}] as const,
  job: (id: number) => [...prelabelKeys.all, "job", id] as const,
  jobAnnotations: (id: number) => [...prelabelKeys.all, "job-annotations", id] as const,
  jobImages: (
    id: number,
    params: {
      offset?: number
      limit?: number
      role?: string
      filter?: string
      sort?: string
      q?: string
    }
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

export const prelabelJobAnnotationsQuery = (id: number) =>
  queryOptions({
    queryKey: prelabelKeys.jobAnnotations(id),
    queryFn: () =>
      apiGet<ListResponse<AnnotationVersion>>(`/api/v1/prelabel/jobs/${id}/annotations`),
  })

export const prelabelJobImagesQuery = (
  id: number,
  params: {
    offset?: number
    limit?: number
    role?: string
    filter?: string
    sort?: "position" | "score_desc" | "risk_desc"
    q?: string
  }
) => {
  const sp = new URLSearchParams()
  if (params.offset) sp.set("offset", String(params.offset))
  if (params.limit) sp.set("limit", String(params.limit))
  if (params.role) sp.set("role", params.role)
  if (params.filter && params.filter !== "all") sp.set("filter", params.filter)
  if (params.sort && params.sort !== "position") sp.set("sort", params.sort)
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

export function activatePrelabelJobAnnotation(jobId: number, annId: number) {
  return apiSend<AnnotationVersion>(
    "POST",
    `/api/v1/prelabel/jobs/${jobId}/annotations/${annId}/activate`
  )
}

export function recomputePrelabelJobBoxes(jobId: number, input: RecomputeBoxesInput) {
  return apiSend<AnnotationVersion>(
    "POST",
    `/api/v1/prelabel/jobs/${jobId}/recompute-boxes`,
    input
  )
}

export function startPrelabelJobVLMRelabel(jobId: number, input: VLMRelabelInput) {
  return apiSend<PrelabelJob>("POST", `/api/v1/prelabel/jobs/${jobId}/vlm-relabel`, input)
}

export function syncPrelabelJobReview(jobId: number, input: SyncReviewInput = {}) {
  return apiSend<{ id: number; name: string }>(
    "POST",
    `/api/v1/prelabel/jobs/${jobId}/sync-review`,
    input
  )
}

export function createPrelabelJobExport(id: number, what: PrelabelExportWhat = "all") {
  const qs = what && what !== "all" ? `?what=${encodeURIComponent(what)}` : ""
  return apiSend<ExportTicket>("POST", `/api/v1/prelabel/jobs/${id}/exports${qs}`, { what })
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
  kind: "masks" | "heatmaps" | "review_panels",
  fileName: string
) {
  return `/api/v1/prelabel/jobs/${jobId}/artifacts/${kind}/${encodeURIComponent(fileName)}`
}

export function prelabelCompare5Url(jobId: number, jobImageId: number, panelWidth = 340, cacheKey?: string | number) {
  const sp = new URLSearchParams({ panel_width: String(panelWidth) })
  if (cacheKey !== undefined && cacheKey !== "") sp.set("v", String(cacheKey))
  return `/api/v1/prelabel/jobs/${jobId}/images/${jobImageId}/compare5?${sp.toString()}`
}

export function prelabelJobReportUrl(jobId: number) {
  return `/api/v1/prelabel/jobs/${jobId}/report`
}

// ---- Persistent model services ----

export const prelabelServicesQuery = (filters?: {
  model?: string
  node_id?: number
  status?: string
}) => {
  const sp = new URLSearchParams()
  if (filters?.model) sp.set("model", filters.model)
  if (filters?.node_id) sp.set("node_id", String(filters.node_id))
  if (filters?.status && filters.status !== "all") sp.set("status", filters.status)
  const qs = sp.toString()
  return queryOptions({
    queryKey: prelabelKeys.services(filters),
    queryFn: () =>
      apiGet<ListResponse<ModelService>>(
        `/api/v1/prelabel/services${qs ? `?${qs}` : ""}`
      ),
    refetchInterval: 4_000,
  })
}

export const prelabelServeNodesQuery = () =>
  queryOptions({
    queryKey: prelabelKeys.serveNodes(),
    queryFn: () => apiGet<ListResponse<ServeNodeSummary>>("/api/v1/prelabel/services/nodes"),
    refetchInterval: 5_000,
  })

export function createModelService(input: CreateModelServiceInput) {
  return apiSend<ModelService>("POST", "/api/v1/prelabel/services", input)
}

export function updateModelService(id: number, input: UpdateModelServiceInput) {
  return apiSend<ModelService>("PATCH", `/api/v1/prelabel/services/${id}`, input)
}

export function deleteModelService(id: number) {
  return apiSend("DELETE", `/api/v1/prelabel/services/${id}`)
}

export function startModelService(id: number) {
  return apiSend<ModelService>("POST", `/api/v1/prelabel/services/${id}/start`)
}

export function stopModelService(id: number) {
  return apiSend<ModelService>("POST", `/api/v1/prelabel/services/${id}/stop`)
}

export function restartModelService(id: number) {
  return apiSend<ModelService>("POST", `/api/v1/prelabel/services/${id}/restart`)
}

export function rotateModelServiceKey(id: number) {
  return apiSend<ModelService>("POST", `/api/v1/prelabel/services/${id}/rotate-key`)
}

export function revealModelServiceKey(id: number) {
  return apiSend<ModelService>("POST", `/api/v1/prelabel/services/${id}/reveal-key`)
}

export type ServicePredictResponse = {
  ok: boolean
  error?: string
  model?: PrelabelModelKey
  device?: string
  width?: number
  height?: number
  boxes?: PrelabelBox[]
  points?: [number, number][]
  max_score?: number | null
  heatmap_b64?: string
  mask_overlay_b64?: string
  elapsed_seconds?: number
}

export async function testModelServicePredict(
  serviceId: number,
  body: FormData | Record<string, unknown>,
  apiKey?: string
): Promise<{ status: number; data: ServicePredictResponse }> {
  const headers: Record<string, string> = {}
  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`
  }
  const isForm = typeof FormData !== "undefined" && body instanceof FormData
  if (!isForm) {
    headers["Content-Type"] = "application/json"
  }
  const resp = await fetch(`/api/v1/prelabel/services/${serviceId}/predict`, {
    method: "POST",
    headers,
    body: isForm ? body : JSON.stringify(body),
  })
  const text = await resp.text()
  let parsed: ServicePredictResponse
  try {
    parsed = JSON.parse(text) as ServicePredictResponse
  } catch {
    parsed = { ok: false, error: text || `HTTP ${resp.status}` }
  }
  return { status: resp.status, data: parsed }
}

/** 根据当前浏览器访问域名与服务信息解析对外直连 URL（兼容同机 Docker 与远端裸机节点）。 */
export function resolveServiceDirectUrl(
  svc: Pick<ModelService, "direct_url" | "same_host_docker" | "port" | "node_address">,
  currentHostname?: string
): string {
  if (svc.direct_url) return svc.direct_url
  const host =
    currentHostname ??
    (typeof window !== "undefined" && window.location.hostname
      ? window.location.hostname
      : "127.0.0.1")
  const formattedHost = host.includes(":") && !host.startsWith("[") ? `[${host}]` : host
  return `http://${formattedHost}:${svc.port}`
}

/** 解析平台反向代理完整 URL。 */
export function resolveServiceProxyUrl(
  svc: Pick<ModelService, "proxy_path">,
  currentOrigin?: string
): string {
  const origin =
    currentOrigin ??
    (typeof window !== "undefined" && window.location.origin ? window.location.origin : "")
  return `${origin}${svc.proxy_path}`
}

export function buildServiceCurlSnippet(
  svc: ModelService,
  opts: { mode: "multipart" | "json"; channel: "direct" | "proxy"; apiKey?: string }
): string {
  const base =
    opts.channel === "direct" ? resolveServiceDirectUrl(svc) : resolveServiceProxyUrl(svc)
  const keyVal = opts.apiKey || "<YOUR_API_KEY>"
  const authLine = svc.auth_enabled ? ` \\\n  -H "Authorization: Bearer ${keyVal}"` : ""
  const paramsJson = JSON.stringify(svc.default_params ?? {})

  const needsPromptBoxes =
    svc.model === "sam2" ||
    (svc.model === "sam3" &&
      String(svc.default_params?.prompt_mode ?? "box").toLowerCase() !== "text")

  if (opts.mode === "multipart") {
    const extraBoxes = needsPromptBoxes
      ? ` \\\n  -F 'boxes=[{"x1":120,"y1":80,"x2":360,"y2":290,"label":"defect"}]'`
      : ""
    return `curl -X POST "${base}/predict"${authLine} \\\n  -F "file=@test.jpg" \\\n  -F 'params=${paramsJson}'${extraBoxes}`
  }

  const bodyObj: Record<string, unknown> = {
    image_b64: "<BASE64_ENCODED_IMAGE>",
    params: svc.default_params ?? {},
  }
  if (needsPromptBoxes) {
    bodyObj.boxes = [{ x1: 120, y1: 80, x2: 360, y2: 290, label: "defect" }]
  }
  return `curl -X POST "${base}/predict"${authLine} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(bodyObj)}'`
}

export function buildServicePythonSnippet(
  svc: ModelService,
  opts: { channel: "direct" | "proxy"; apiKey?: string }
): string {
  const base =
    opts.channel === "direct" ? resolveServiceDirectUrl(svc) : resolveServiceProxyUrl(svc)
  const keyVal = opts.apiKey || "<YOUR_API_KEY>"
  const headersLine = svc.auth_enabled
    ? `headers = {"Authorization": "Bearer ${keyVal}"}\n`
    : "headers = {}\n"
  const dataDict: Record<string, string> = {
    params: JSON.stringify(svc.default_params ?? {}),
  }
  const needsPromptBoxes =
    svc.model === "sam2" ||
    (svc.model === "sam3" &&
      String(svc.default_params?.prompt_mode ?? "box").toLowerCase() !== "text")
  if (needsPromptBoxes) {
    dataDict.boxes = JSON.stringify([
      { x1: 120, y1: 80, x2: 360, y2: 290, label: "defect" },
    ])
  }
  return `import requests

url = "${base}/predict"
${headersLine}with open("test.jpg", "rb") as f:
    resp = requests.post(
        url,
        headers=headers,
        files={"file": ("test.jpg", f, "image/jpeg")},
        data=${JSON.stringify(dataDict, null, 8)},
        timeout=60,
    )
resp.raise_for_status()
print(resp.json())`
}

