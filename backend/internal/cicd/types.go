// Package cicd orchestrates automated Model CI/CD iteration loops on top of
// existing AI pipeline templates, targeted VLM true-label classification,
// cumulative dataset review versioning, frozen DataVersions, YOLO retraining,
// optional golden model evaluation with anti-regression gating, and ONNX export.
package cicd

import (
	"errors"
	"fmt"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

// Domain sentinel errors mapped to HTTP statuses in internal/httpapi.
var (
	ErrNotFound = errors.New("not found")
	ErrInvalid  = errors.New("invalid")
	ErrConflict = errors.New("conflict")
)

// Error wraps a sentinel Kind with a user-facing Chinese message.
type Error struct {
	Kind    error
	Message string
}

func (e *Error) Error() string { return e.Message }
func (e *Error) Unwrap() error { return e.Kind }

func newError(kind error, format string, args ...any) error {
	return &Error{Kind: kind, Message: fmt.Sprintf(format, args...)}
}

// Pipeline statuses.
const (
	StatusDraft         = "draft"
	StatusRunning       = "running"
	StatusWaitingReview = "waiting_review"
	StatusPaused        = "paused"
	StatusCompleted     = "completed"
	StatusStopped       = "stopped"
	StatusFailed        = "failed"
)

// Round statuses.
const (
	RoundQueued           = "queued"
	RoundRunning          = "running"
	RoundWaitingReview    = "waiting_review"
	RoundSucceeded        = "succeeded"
	RoundFailed           = "failed"
	RoundCanceled         = "canceled"
	RoundSkippedConverged = "skipped_converged"
)

// Round stages.
const (
	StageClassProfiling      = "class_profiling"
	StageBaselineEval        = "baseline_eval"
	StagePrelabeling         = "prelabeling"
	StageVLMLabeling         = "vlm_labeling"
	StageWaitingReview       = "waiting_review"
	StageMergingDataset      = "merging_dataset"
	StageBuildingDataVersion = "building_dataversion"
	StageTraining            = "training"
	StageEvaluating          = "evaluating"
	StageExporting           = "exporting"
	StageCompleted           = "completed"
)

// Promotion statuses.
const (
	PromotionPending            = "pending"
	PromotionPromoted           = "promoted"
	PromotionRejectedRegression = "rejected_regression"
	PromotionSkipped            = "skipped"
)

// Automation modes.
const (
	AutomationAuto      = "auto"
	AutomationHumanGate = "human_gate"
)

// Weight inheritance strategies.
const (
	InitStrategyBaseFinetune  = "base_finetune"
	InitStrategyChainFinetune = "chain_finetune"
	InitStrategyScratch       = "scratch"
)

// OKSelectionConfig mirrors prelabel's optional OK positive sample selection
// when the chosen AI pipeline template needs explicit OK samples.
type OKSelectionConfig struct {
	OKDatasetIDs     []int64                 `json:"ok_dataset_ids,omitempty"`
	OKImageIDs       []int64                 `json:"ok_image_ids,omitempty"`
	OKPrefixes       []prelabel.OKPrefixSpec `json:"ok_prefixes,omitempty"`
	ReferenceImageID *int64                  `json:"reference_image_id,omitempty"`
}

// VLMClassOverride allows per-pipeline manual Chinese description fallback or
// override on top of the project-level class visual profile.
type VLMClassOverride struct {
	DisplayName        string `json:"display_name,omitempty"`
	VisualDescription  string `json:"visual_description,omitempty"`
	DistinguishingTips string `json:"distinguishing_tips,omitempty"`
}

// Pre-ROI domain alignment policies for YOLO inference vs full-frame training.
const (
	PreROIDomainAlignYOLOOriginal = "align_yolo_original"
	PreROIDomainKeepTemplate      = "keep_template"
	PreROIDomainDisableCrop       = "disable_roi_crop"
)

// VLMRelabelConfig configures the post-triage VLM true-label classification step.
type VLMRelabelConfig struct {
	TargetBuckets         []string                    `json:"target_buckets"`  // default ["p0_leak"]
	EnabledClasses        []string                    `json:"enabled_classes"` // project defect classes to classify into
	ClassOverrides        map[string]VLMClassOverride `json:"class_overrides,omitempty"`
	AutoSummarizeProfiles bool                        `json:"auto_summarize_profiles"` // default true: auto-generate missing profiles from labeled project data
	SamplesPerClass       int                         `json:"samples_per_class"`       // default 4 (1..6)
	VLMPresetID           *int64                      `json:"vlm_preset_id,omitempty"`
	CloudPresetID         *int64                      `json:"cloud_preset_id,omitempty"`
	CloudMode             string                      `json:"cloud_mode"`           // off | low | all
	CloudConfThreshold    float64                     `json:"cloud_conf_threshold"` // default 0.70
	MinConfidence         float64                     `json:"min_confidence"`       // default 0.60
	Votes                 int                         `json:"votes"`                // default 1
	Workers               int                         `json:"workers"`              // default 4
	CropExpand            float64                     `json:"crop_expand"`          // default 3.0
	MinCropPx             int                         `json:"min_crop_px"`          // default 140
	ObjectContext         string                      `json:"object_context"`
	DisableThinking       bool                        `json:"disable_thinking"`
	SkipFirstPassRejected *bool                       `json:"skip_first_pass_rejected,omitempty"` // default true: skip boxes already rejected by first-pass VLM
	SkipPreviouslyMined   *bool                       `json:"skip_previously_mined,omitempty"`    // default true: skip images already ingested in prior CI/CD rounds
	AllowSoloGrayBand     bool                        `json:"allow_solo_gray_band,omitempty"`     // default false: demote solo YOLO gray-band to P1 in auto mode
}

// SkipFirstPassRejectedEnabled reports whether boxes rejected by a first-pass
// VLM step (vlm_conflict / is_defect=false) are skipped during CI/CD second-pass classification.
func (c VLMRelabelConfig) SkipFirstPassRejectedEnabled() bool {
	return c.SkipFirstPassRejected == nil || *c.SkipFirstPassRejected
}

// SkipPreviouslyMinedEnabled reports whether images already ingested in prior
// rounds are excluded from redundant VLM re-mining.
func (c VLMRelabelConfig) SkipPreviouslyMinedEnabled() bool {
	return c.SkipPreviouslyMined == nil || *c.SkipPreviouslyMined
}

// DataConfig configures how baseline datasets and newly mined review versions
// combine into a frozen DataVersion each round.
type DataConfig struct {
	BaselineDataVersionID      *int64                    `json:"baseline_data_version_id,omitempty"`
	BaselineSources            []dataversion.SourceInput `json:"baseline_sources,omitempty"`
	FreezeBaselineVal          *bool                     `json:"freeze_baseline_val,omitempty"`          // default true when BaselineDataVersionID is set
	ProtectBaselineAnnotations *bool                     `json:"protect_baseline_annotations,omitempty"` // default true: protect human baseline annotations from mining overwrite
	IncludeP2YoloOK            bool                      `json:"include_p2_yolo_ok"`
	IncludeP3OKNegatives       bool                      `json:"include_p3_ok_negatives"`
	P3OKMaxPerRound            int                       `json:"p3_ok_max_per_round"`       // default 200 when IncludeP3OKNegatives is true
	P3OKPosRatio               float64                   `json:"p3_ok_pos_ratio,omitempty"` // >0 dynamically caps P3_OK by ceil(posCount * ratio)
	MaxP0PerRound              int                       `json:"max_p0_per_round,omitempty"`
	BaselineRepeatWeight       int                       `json:"baseline_repeat_weight,omitempty"`   // 1..5: oversample baseline human train images
	SkipPseudoAugmentation     *bool                     `json:"skip_pseudo_augmentation,omitempty"` // default true: apply offline augmentation only to baseline human images
	MergeIoUThreshold          float64                   `json:"merge_iou_threshold"`                // default 0.50 for cross-round & intra-image IoU dedup
	MinBoxSidePx               int                       `json:"min_box_side_px,omitempty"`          // default 4
	MinBoxAreaPx               int                       `json:"min_box_area_px,omitempty"`          // default 16
	EnableGranularityFilter    *bool                     `json:"enable_granularity_filter,omitempty"`
	FragmentMergeGapPx         int                       `json:"fragment_merge_gap_px,omitempty"` // default 12 when granularity filter enabled; <0 disables
	Split                      dataversion.SplitConfig   `json:"split"`
	Scope                      string                    `json:"scope"`         // default "annotated"
	IncludeEmpty               bool                      `json:"include_empty"` // default true
	IgnoreLabels               []string                  `json:"ignore_labels,omitempty"`
	Augmentation               *dataversion.Augmentation `json:"augmentation,omitempty"`
}

func (c DataConfig) FreezeBaselineValEnabled() bool {
	return c.BaselineDataVersionID != nil && *c.BaselineDataVersionID > 0 && (c.FreezeBaselineVal == nil || *c.FreezeBaselineVal)
}

func (c DataConfig) ProtectBaselineAnnotationsEnabled() bool {
	return c.ProtectBaselineAnnotations == nil || *c.ProtectBaselineAnnotations
}

func (c DataConfig) SkipPseudoAugmentationEnabled() bool {
	return c.SkipPseudoAugmentation == nil || *c.SkipPseudoAugmentation
}

func (c DataConfig) GranularityFilterEnabled() bool {
	return c.EnableGranularityFilter == nil || *c.EnableGranularityFilter
}

// TrainingConfig configures per-round YOLO retraining.
type TrainingConfig struct {
	InitStrategy       string         `json:"init_strategy"` // base_finetune | chain_finetune | scratch
	YOLOVersion        string         `json:"yolo_version,omitempty"`
	ModelScale         string         `json:"model_scale,omitempty"`
	TemplateID         *int64         `json:"template_id,omitempty"`
	ParamsOverride     map[string]any `json:"params_override,omitempty"`
	PreROIDomainPolicy string         `json:"pre_roi_domain_policy,omitempty"` // align_yolo_original (default) | keep_template | disable_roi_crop
	SyncPrelabelImgsz  *bool          `json:"sync_prelabel_imgsz,omitempty"`   // default true: sync training imgsz/rect onto prelabel YOLO node
}

func (c TrainingConfig) SyncPrelabelImgszEnabled() bool {
	return c.SyncPrelabelImgsz == nil || *c.SyncPrelabelImgsz
}

func (c TrainingConfig) EffectivePreROIDomainPolicy() string {
	switch c.PreROIDomainPolicy {
	case PreROIDomainKeepTemplate, PreROIDomainDisableCrop, PreROIDomainAlignYOLOOriginal:
		return c.PreROIDomainPolicy
	default:
		return PreROIDomainAlignYOLOOriginal
	}
}

// RegressionGateConfig controls optional anti-regression rejection after evaluation.
type RegressionGateConfig struct {
	Enabled          bool    `json:"enabled"`
	PrimaryMetric    string  `json:"primary_metric"`     // map50 | map50_95 | f1
	MaxDrop          float64 `json:"max_drop"`           // e.g. 0.01 allows up to 1% drop before rejecting
	MaxOverkillDelta float64 `json:"max_overkill_delta"` // 0 = disabled; e.g. 0.02 rejects if overkill increases > 2%
	MaxEscapeDelta   float64 `json:"max_escape_delta"`   // 0 = disabled
	MinImproveDelta  float64 `json:"min_improve_delta"`  // e.g. 0.002 for patience streak
}

// EvaluationConfig configures optional golden evaluation & regression gating.
type EvaluationConfig struct {
	Enabled                 bool                    `json:"enabled"`
	DisableAutoBaselineEval bool                    `json:"disable_auto_baseline_eval,omitempty"`
	AutoBaselineFallback    bool                    `json:"auto_baseline_fallback,omitempty"`
	Source                  evaluation.SourceInput  `json:"source"`
	Options                 evaluation.OptionsInput `json:"options"`
	Gate                    RegressionGateConfig    `json:"gate"`
}

// DeliveryConfig configures optional automatic ONNX delivery for promoted models.
type DeliveryConfig struct {
	AutoExportONNX bool   `json:"auto_export_onnx"`
	ImgSize        []int  `json:"imgsz,omitempty"`
	Dynamic        *bool  `json:"dynamic,omitempty"`
	Postprocess    string `json:"postprocess,omitempty"`
	Opset          *int   `json:"opset,omitempty"`
}

// ONNXRequest converts DeliveryConfig into a model.ExportRequest.
func (d DeliveryConfig) ONNXRequest() model.ExportRequest {
	return model.ExportRequest{
		Format:      "onnx",
		ImgSize:     d.ImgSize,
		Dynamic:     d.Dynamic,
		Postprocess: d.Postprocess,
		Opset:       d.Opset,
	}
}

// LoopConfig controls automation mode and convergence / stopping criteria.
type LoopConfig struct {
	AutomationMode string `json:"automation_mode"`   // auto | human_gate
	MaxRounds      int    `json:"max_rounds"`        // default 3
	MinNewP0Images int    `json:"min_new_p0_images"` // default 5 (early stop when accepted P0 images < threshold)
	PatienceRounds int    `json:"patience_rounds"`   // 0 = disabled; stop after K consecutive non-improving rounds
}

// ComputeConfig pins compute node and GPU device consistently across AI
// pipeline execution, YOLO training, and model evaluation.
type ComputeConfig struct {
	TargetNodeID *int64 `json:"target_node_id,omitempty"`
	TargetDevice string `json:"target_device,omitempty"` // e.g. "0", "cuda:0", "2", "cpu"
}

// ---- Per-round structured telemetry snapshots ----

type TriageSummary struct {
	TotalImages int `json:"total_images"`
	P0Leak      int `json:"p0_leak"`
	P1Suspect   int `json:"p1_suspect"`
	P2YoloFP    int `json:"p2_yolo_fp"`
	P2YoloOK    int `json:"p2_yolo_ok"`
	P3OK        int `json:"p3_ok"`
	Untriaged   int `json:"untriaged,omitempty"`
}

type VLMLabelSummary struct {
	TargetImages           int            `json:"target_images"`
	InputBoxes             int            `json:"input_boxes"`
	AcceptedBoxes          int            `json:"accepted_boxes"`
	RejectedBoxes          int            `json:"rejected_boxes"`
	AcceptedImages         int            `json:"accepted_images"`
	NewImages              int            `json:"new_images"`
	FailedImages           int            `json:"failed_images"`
	SkippedFirstPassBoxes  int            `json:"skipped_first_pass_boxes,omitempty"`
	SkippedProtectedImages int            `json:"skipped_protected_images,omitempty"`
	SkippedMinedImages     int            `json:"skipped_mined_images,omitempty"`
	SkippedSoloGrayImages  int            `json:"skipped_solo_gray_images,omitempty"`
	ClassCounts            map[string]int `json:"class_counts"`
}

type DatasetSummary struct {
	MergedImages           int `json:"merged_images"`
	P0MergedImages         int `json:"p0_merged_images"`
	P0TruncatedImages      int `json:"p0_truncated_images,omitempty"`
	P2aMergedImages        int `json:"p2a_merged_images"`
	P3OKMergedImages       int `json:"p3_ok_merged_images"`
	SkippedProtectedImages int `json:"skipped_protected_images,omitempty"`
	DroppedTinyBoxes       int `json:"dropped_tiny_boxes,omitempty"`
	DedupDroppedBoxes      int `json:"dedup_dropped_boxes,omitempty"`
	MergedFragmentBoxes    int `json:"merged_fragment_boxes,omitempty"`
	TotalImages            int `json:"total_images"`
	TrainCount             int `json:"train_count"`
	ValCount               int `json:"val_count"`
	TestCount              int `json:"test_count"`
	DataVersionNumber      int `json:"data_version_number"`
}

type TrainingSummary struct {
	BestEpoch   *int     `json:"best_epoch,omitempty"`
	MAP50       *float64 `json:"map50,omitempty"`
	MAP50_95    *float64 `json:"map50_95,omitempty"`
	Precision   *float64 `json:"precision,omitempty"`
	Recall      *float64 `json:"recall,omitempty"`
	BestFitness *float64 `json:"best_fitness,omitempty"`
}

type EvalSummary struct {
	HasData      bool    `json:"has_data,omitempty"`
	MAP50        float64 `json:"map50"`
	MAP50_95     float64 `json:"map50_95"`
	Precision    float64 `json:"precision"`
	Recall       float64 `json:"recall"`
	F1           float64 `json:"f1"`
	OverkillRate float64 `json:"overkill_rate"`
	EscapeRate   float64 `json:"escape_rate"`
}

// ModelRef is a lightweight model reference embedded in Pipeline / Round DTOs.
type ModelRef struct {
	ID          int64  `json:"id"`
	Version     int    `json:"version"`
	YOLOVersion string `json:"yolo_version"`
	FileName    string `json:"file_name,omitempty"`
}

// DatasetRef summarizes a mining pool dataset.
type DatasetRef struct {
	ID         int64  `json:"id"`
	Name       string `json:"name"`
	ImageCount int    `json:"image_count"`
}

// Round is one executed iteration of a Model CI/CD pipeline.
type Round struct {
	ID                int64           `json:"id"`
	CICDID            int64           `json:"cicd_id"`
	RoundNo           int             `json:"round_no"`
	Status            string          `json:"status"`
	Stage             string          `json:"stage"`
	InputModelID      *int64          `json:"input_model_id,omitempty"`
	InputModel        *ModelRef       `json:"input_model,omitempty"`
	PrelabelJobID     *int64          `json:"prelabel_job_id,omitempty"`
	ReviewID          *int64          `json:"review_id,omitempty"`
	DatasetVersionIDs map[int64]int64 `json:"dataset_version_ids"`
	DataVersionID     *int64          `json:"data_version_id,omitempty"`
	TrainingJobID     *int64          `json:"training_job_id,omitempty"`
	OutputModelID     *int64          `json:"output_model_id,omitempty"`
	OutputModel       *ModelRef       `json:"output_model,omitempty"`
	EvaluationID      *int64          `json:"evaluation_id,omitempty"`
	ExportID          *int64          `json:"export_id,omitempty"`
	TriageSummary     TriageSummary   `json:"triage_summary"`
	VLMLabelSummary   VLMLabelSummary `json:"vlm_label_summary"`
	DatasetSummary    DatasetSummary  `json:"dataset_summary"`
	TrainingSummary   TrainingSummary `json:"training_summary"`
	EvalSummary       EvalSummary     `json:"eval_summary"`
	PromotionStatus   string          `json:"promotion_status"`
	PromotionReason   string          `json:"promotion_reason"`
	Error             string          `json:"error"`
	ErrorDetail       string          `json:"error_detail"`
	CreatedAt         time.Time       `json:"created_at"`
	UpdatedAt         time.Time       `json:"updated_at"`
	StartedAt         *time.Time      `json:"started_at,omitempty"`
	FinishedAt        *time.Time      `json:"finished_at,omitempty"`
}

// TrendPoint powers cross-round convergence & model quality charts in the UI.
type TrendPoint struct {
	RoundNo          int      `json:"round_no"` // 0 = baseline anchor when baseline eval exists
	Label            string   `json:"label"`
	P0Leak           *int     `json:"p0_leak,omitempty"`
	P1Suspect        *int     `json:"p1_suspect,omitempty"`
	P2YoloOK         *int     `json:"p2_yolo_ok,omitempty"`
	VLMAcceptedBoxes *int     `json:"vlm_accepted_boxes,omitempty"`
	TrainMAP50       *float64 `json:"train_map50,omitempty"`
	TrainMAP50_95    *float64 `json:"train_map50_95,omitempty"`
	EvalMAP50        *float64 `json:"eval_map50,omitempty"`
	EvalMAP50_95     *float64 `json:"eval_map50_95,omitempty"`
	EvalF1           *float64 `json:"eval_f1,omitempty"`
	OverkillRate     *float64 `json:"overkill_rate,omitempty"`
	EscapeRate       *float64 `json:"escape_rate,omitempty"`
	PromotionStatus  string   `json:"promotion_status,omitempty"`
}

// Pipeline is a persisted Model CI/CD configuration & live status summary.
type Pipeline struct {
	ID                   int64             `json:"id"`
	ProjectID            int64             `json:"project_id"`
	ProjectName          string            `json:"project_name"`
	Name                 string            `json:"name"`
	Description          string            `json:"description"`
	Status               string            `json:"status"`
	PipelineTemplateID   *int64            `json:"pipeline_template_id,omitempty"`
	PipelineTemplateName string            `json:"pipeline_template_name"`
	PipelineGraph        pipeline.Graph    `json:"pipeline_graph,omitempty"`
	YOLONodeIDs          []string          `json:"yolo_node_ids"`
	MiningDatasetIDs     []int64           `json:"mining_dataset_ids"`
	MiningDatasets       []DatasetRef      `json:"mining_datasets"`
	OKSelection          OKSelectionConfig `json:"ok_selection"`
	InitialModelID       *int64            `json:"initial_model_id,omitempty"`
	InitialModel         *ModelRef         `json:"initial_model,omitempty"`
	CurrentModelID       *int64            `json:"current_model_id,omitempty"`
	CurrentModel         *ModelRef         `json:"current_model,omitempty"`
	BestModelID          *int64            `json:"best_model_id,omitempty"`
	BestModel            *ModelRef         `json:"best_model,omitempty"`
	BaselineEvaluationID *int64            `json:"baseline_evaluation_id,omitempty"`
	BaselineEvalSummary  EvalSummary       `json:"baseline_eval_summary"`
	VLMRelabelConfig     VLMRelabelConfig  `json:"vlm_relabel_config"`
	DataConfig           DataConfig        `json:"data_config"`
	TrainingConfig       TrainingConfig    `json:"training_config"`
	EvaluationConfig     EvaluationConfig  `json:"evaluation_config"`
	DeliveryConfig       DeliveryConfig    `json:"delivery_config"`
	LoopConfig           LoopConfig        `json:"loop_config"`
	ComputeConfig        ComputeConfig     `json:"compute_config"`
	TargetMaxRounds      int               `json:"target_max_rounds"`
	CurrentRound         int               `json:"current_round"`
	CompletedRounds      int               `json:"completed_rounds"`
	NoImproveStreak      int               `json:"no_improve_streak"`
	StopReason           string            `json:"stop_reason"`
	Error                string            `json:"error"`
	ErrorDetail          string            `json:"error_detail"`
	LatestRound          *Round            `json:"latest_round,omitempty"`
	CreatedAt            time.Time         `json:"created_at"`
	UpdatedAt            time.Time         `json:"updated_at"`
	StartedAt            *time.Time        `json:"started_at,omitempty"`
	FinishedAt           *time.Time        `json:"finished_at,omitempty"`
}

// PipelineDetail is returned by GET /api/v1/cicd/{id}.
type PipelineDetail struct {
	Pipeline
	Rounds []Round      `json:"rounds"`
	Trend  []TrendPoint `json:"trend"`
}

// RoundVLMItem is one image row in GET /api/v1/cicd/{id}/rounds/{roundNo}/vlm-items.
type RoundVLMItem struct {
	ID              int64                   `json:"id"`
	RoundID         int64                   `json:"round_id"`
	DatasetID       int64                   `json:"dataset_id"`
	ImageID         int64                   `json:"image_id"`
	PrelabelImageID *int64                  `json:"prelabel_image_id,omitempty"`
	RelPath         string                  `json:"rel_path"`
	FileName        string                  `json:"file_name"`
	SourceBucket    string                  `json:"source_bucket"`
	RiskScore       float64                 `json:"risk_score"`
	InputBoxes      []prelabel.Box          `json:"input_boxes"`
	ClassifiedBoxes []prelabel.Box          `json:"classified_boxes"`
	VLMRecords      []prelabel.VLMBoxRecord `json:"vlm_records"`
	AcceptedCount   int                     `json:"accepted_count"`
	RejectedCount   int                     `json:"rejected_count"`
	Status          string                  `json:"status"`
	Error           string                  `json:"error,omitempty"`
	ThumbnailURL    string                  `json:"thumbnail_url"`
	FileURL         string                  `json:"file_url"`
}

// RoundVLMItemList is paginated output of ListRoundVLMItems.
type RoundVLMItemList struct {
	Items []RoundVLMItem `json:"items"`
	Total int            `json:"total"`
}

// ---- API input structs ----

type CreateInput struct {
	ProjectID          int64             `json:"project_id"`
	Name               string            `json:"name"`
	Description        string            `json:"description"`
	PipelineTemplateID int64             `json:"pipeline_template_id"`
	YOLONodeIDs        []string          `json:"yolo_node_ids,omitempty"`
	MiningDatasetIDs   []int64           `json:"mining_dataset_ids"`
	OKSelection        OKSelectionConfig `json:"ok_selection"`
	InitialModelID     int64             `json:"initial_model_id"`
	VLMRelabelConfig   VLMRelabelConfig  `json:"vlm_relabel_config"`
	DataConfig         DataConfig        `json:"data_config"`
	TrainingConfig     TrainingConfig    `json:"training_config"`
	EvaluationConfig   EvaluationConfig  `json:"evaluation_config"`
	DeliveryConfig     DeliveryConfig    `json:"delivery_config"`
	LoopConfig         LoopConfig        `json:"loop_config"`
	ComputeConfig      ComputeConfig     `json:"compute_config"`
	StartImmediately   bool              `json:"start_immediately"`
}

type UpdateInput struct {
	Name             *string            `json:"name,omitempty"`
	Description      *string            `json:"description,omitempty"`
	MiningDatasetIDs []int64            `json:"mining_dataset_ids,omitempty"`
	AppendDatasetIDs []int64            `json:"append_dataset_ids,omitempty"`
	OKSelection      *OKSelectionConfig `json:"ok_selection,omitempty"`
	VLMRelabelConfig *VLMRelabelConfig  `json:"vlm_relabel_config,omitempty"`
	DataConfig       *DataConfig        `json:"data_config,omitempty"`
	TrainingConfig   *TrainingConfig    `json:"training_config,omitempty"`
	EvaluationConfig *EvaluationConfig  `json:"evaluation_config,omitempty"`
	DeliveryConfig   *DeliveryConfig    `json:"delivery_config,omitempty"`
	LoopConfig       *LoopConfig        `json:"loop_config,omitempty"`
	ComputeConfig    *ComputeConfig     `json:"compute_config,omitempty"`
}

type StartInput struct {
	AdditionalRounds int     `json:"additional_rounds,omitempty"`
	AppendDatasetIDs []int64 `json:"append_dataset_ids,omitempty"`
}

type ListFilter struct {
	ProjectID int64
	Status    string
	Search    string
}

type VLMItemFilter struct {
	AcceptedOnly bool
	Search       string
	Offset       int
	Limit        int
}
