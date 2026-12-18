import type { Augmentation, SplitConfig, TrainingScope } from "@/features/data-versions/api"
import type { PrelabelBox, VLMBoxRecord } from "@/features/prelabel/api"

export type CICDStatus =
  | "draft"
  | "running"
  | "waiting_review"
  | "paused"
  | "completed"
  | "stopped"
  | "failed"

export type CICDRoundStatus =
  | "queued"
  | "running"
  | "waiting_review"
  | "succeeded"
  | "failed"
  | "canceled"
  | "skipped_converged"

export type CICDRoundStage =
  | ""
  | "class_profiling"
  | "baseline_eval"
  | "prelabeling"
  | "vlm_labeling"
  | "waiting_review"
  | "merging_dataset"
  | "building_dataversion"
  | "training"
  | "evaluating"
  | "exporting"
  | "completed"

export type PromotionStatus =
  | "pending"
  | "promoted"
  | "rejected_regression"
  | "skipped"

export type AutomationMode = "auto" | "human_gate"
export type InitStrategy = "base_finetune" | "chain_finetune" | "scratch"
export type PreROIDomainPolicy =
  | "align_yolo_original"
  | "keep_template"
  | "disable_roi_crop"

export type OKPrefixSpec = {
  dataset_id: number
  prefix: string
}

export type OKSelectionConfig = {
  ok_dataset_ids?: number[]
  ok_image_ids?: number[]
  ok_prefixes?: OKPrefixSpec[]
  reference_image_id?: number | null
}

export type VLMClassOverride = {
  display_name?: string
  visual_description?: string
  distinguishing_tips?: string
}

export type VLMRelabelConfig = {
  target_buckets: string[]
  enabled_classes: string[]
  class_overrides?: Record<string, VLMClassOverride>
  auto_summarize_profiles: boolean
  samples_per_class: number
  vlm_preset_id?: number | null
  cloud_preset_id?: number | null
  cloud_mode: "off" | "low" | "all"
  cloud_conf_threshold: number
  min_confidence: number
  votes: number
  workers: number
  crop_expand: number
  min_crop_px: number
  object_context: string
  disable_thinking: boolean
  skip_first_pass_rejected?: boolean
  skip_previously_mined?: boolean
  allow_solo_gray_band?: boolean
}

export type DataSourceInput = {
  dataset_id: number
  include_base: boolean
  version_ids: number[]
  scope: TrainingScope | ""
}

export type DataConfig = {
  baseline_data_version_id?: number | null
  baseline_sources?: DataSourceInput[]
  freeze_baseline_val?: boolean
  protect_baseline_annotations?: boolean
  include_p2_yolo_ok: boolean
  include_p3_ok_negatives: boolean
  p3_ok_max_per_round: number
  p3_ok_pos_ratio?: number
  max_p0_per_round?: number
  baseline_repeat_weight?: number
  skip_pseudo_augmentation?: boolean
  merge_iou_threshold: number
  min_box_side_px?: number
  min_box_area_px?: number
  enable_granularity_filter?: boolean
  fragment_merge_gap_px?: number
  split: SplitConfig
  scope: TrainingScope
  include_empty: boolean
  ignore_labels?: string[]
  augmentation?: Augmentation | null
}

export type TrainingConfig = {
  init_strategy: InitStrategy
  yolo_version?: string
  model_scale?: string
  template_id?: number | null
  params_override?: Record<string, unknown>
  pre_roi_domain_policy?: PreROIDomainPolicy
  sync_prelabel_imgsz?: boolean
}

export type RegressionGateConfig = {
  enabled: boolean
  primary_metric: "map50" | "map50_95" | "f1"
  max_drop: number
  max_overkill_delta: number
  max_escape_delta: number
  min_improve_delta: number
}

export type EvalSourceInput = {
  type: "data_version" | "datasets" | ""
  data_version_id?: number
  splits?: string[]
  datasets?: Array<{
    dataset_id: number
    include_base?: boolean
    version_ids?: number[]
    image_mode?: "annotated" | "background" | "all"
    include_empty?: boolean
  }>
}

export type EvaluationConfig = {
  enabled: boolean
  disable_auto_baseline_eval?: boolean
  auto_baseline_fallback?: boolean
  source: EvalSourceInput
  options: {
    conf?: number
    iou?: number
    batch?: number
    device?: string
  }
  gate: RegressionGateConfig
}

export type DeliveryConfig = {
  auto_export_onnx: boolean
  imgsz?: number[]
  dynamic?: boolean
  postprocess?: string
  opset?: number
}

export type LoopConfig = {
  automation_mode: AutomationMode
  max_rounds: number
  min_new_p0_images: number
  patience_rounds: number
}

export type ComputeConfig = {
  target_node_id?: number | null
  target_device?: string
}

export type TriageSummary = {
  total_images: number
  p0_leak: number
  p1_suspect: number
  p2_yolo_fp: number
  p2_yolo_ok: number
  p3_ok: number
  untriaged?: number
}

export type VLMLabelSummary = {
  target_images: number
  input_boxes: number
  accepted_boxes: number
  rejected_boxes: number
  accepted_images: number
  new_images: number
  failed_images: number
  skipped_first_pass_boxes?: number
  skipped_protected_images?: number
  skipped_mined_images?: number
  skipped_solo_gray_images?: number
  class_counts: Record<string, number>
}

export type DatasetSummary = {
  merged_images: number
  p0_merged_images: number
  p0_truncated_images?: number
  p2a_merged_images: number
  p3_ok_merged_images: number
  skipped_protected_images?: number
  dropped_tiny_boxes?: number
  dedup_dropped_boxes?: number
  merged_fragment_boxes?: number
  total_images: number
  train_count: number
  val_count: number
  test_count: number
  data_version_number: number
}

export type TrainingSummary = {
  best_epoch?: number | null
  map50?: number | null
  map50_95?: number | null
  precision?: number | null
  recall?: number | null
  best_fitness?: number | null
}

export type EvalSummary = {
  has_data?: boolean
  map50: number
  map50_95: number
  precision: number
  recall: number
  f1: number
  overkill_rate: number
  escape_rate: number
}

export type CICDModelRef = {
  id: number
  version: number
  yolo_version: string
  file_name?: string
}

export type CICDDatasetRef = {
  id: number
  name: string
  image_count: number
}

export type CICDRound = {
  id: number
  cicd_id: number
  round_no: number
  status: CICDRoundStatus
  stage: CICDRoundStage
  input_model_id?: number | null
  input_model?: CICDModelRef | null
  prelabel_job_id?: number | null
  review_id?: number | null
  dataset_version_ids: Record<string, number>
  data_version_id?: number | null
  training_job_id?: number | null
  output_model_id?: number | null
  output_model?: CICDModelRef | null
  evaluation_id?: number | null
  export_id?: number | null
  triage_summary: TriageSummary
  vlm_label_summary: VLMLabelSummary
  dataset_summary: DatasetSummary
  training_summary: TrainingSummary
  eval_summary: EvalSummary
  promotion_status: PromotionStatus
  promotion_reason: string
  error: string
  error_detail: string
  created_at: string
  updated_at: string
  started_at?: string | null
  finished_at?: string | null
}

export type CICDTrendPoint = {
  round_no: number
  label: string
  p0_leak?: number | null
  p1_suspect?: number | null
  p2_yolo_ok?: number | null
  vlm_accepted_boxes?: number | null
  train_map50?: number | null
  train_map50_95?: number | null
  eval_map50?: number | null
  eval_map50_95?: number | null
  eval_f1?: number | null
  overkill_rate?: number | null
  escape_rate?: number | null
  promotion_status?: PromotionStatus | ""
}

export type CICDPipeline = {
  id: number
  project_id: number
  project_name: string
  name: string
  description: string
  status: CICDStatus
  pipeline_template_id?: number | null
  pipeline_template_name: string
  yolo_node_ids: string[]
  mining_dataset_ids: number[]
  mining_datasets: CICDDatasetRef[]
  ok_selection: OKSelectionConfig
  initial_model_id?: number | null
  initial_model?: CICDModelRef | null
  current_model_id?: number | null
  current_model?: CICDModelRef | null
  best_model_id?: number | null
  best_model?: CICDModelRef | null
  baseline_evaluation_id?: number | null
  baseline_eval_summary: EvalSummary
  vlm_relabel_config: VLMRelabelConfig
  data_config: DataConfig
  training_config: TrainingConfig
  evaluation_config: EvaluationConfig
  delivery_config: DeliveryConfig
  loop_config: LoopConfig
  compute_config: ComputeConfig
  target_max_rounds: number
  current_round: number
  completed_rounds: number
  no_improve_streak: number
  stop_reason: string
  error: string
  error_detail: string
  latest_round?: CICDRound | null
  created_at: string
  updated_at: string
  started_at?: string | null
  finished_at?: string | null
}

export type CICDPipelineDetail = CICDPipeline & {
  rounds: CICDRound[]
  trend: CICDTrendPoint[]
}

export type CICDRoundVLMItem = {
  id: number
  round_id: number
  dataset_id: number
  image_id: number
  prelabel_image_id?: number | null
  rel_path: string
  file_name: string
  source_bucket: string
  risk_score: number
  input_boxes: PrelabelBox[]
  classified_boxes: PrelabelBox[]
  vlm_records: VLMBoxRecord[]
  accepted_count: number
  rejected_count: number
  status: "pending" | "done" | "failed"
  error?: string
  thumbnail_url: string
  file_url: string
}

export type CreateCICDPipelineInput = {
  project_id: number
  name: string
  description: string
  pipeline_template_id: number
  yolo_node_ids?: string[]
  mining_dataset_ids: number[]
  ok_selection: OKSelectionConfig
  initial_model_id: number
  vlm_relabel_config: VLMRelabelConfig
  data_config: DataConfig
  training_config: TrainingConfig
  evaluation_config: EvaluationConfig
  delivery_config: DeliveryConfig
  loop_config: LoopConfig
  compute_config: ComputeConfig
  start_immediately: boolean
}

export type StartCICDInput = {
  additional_rounds?: number
  append_dataset_ids?: number[]
}
