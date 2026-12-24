package prelabel

import (
	"encoding/json"
	"math"
	"strings"
	"time"
)

// Task kinds registered as model.TaskSource with model.Service.
const (
	TaskKindInvoke         = "prelabel_invoke"
	TaskKindStep           = "prelabel_step"
	TaskKindWeightDownload = "prelabel_weight_download"
)

// Supported model identifiers.
const (
	ModelDINOv2         = "dinov2"
	ModelDINOv3         = "dinov3"
	ModelAnomalib       = "anomalib"
	ModelMuSc           = "musc"
	ModelLLMDet         = "llmdet"
	ModelGroundingDINO  = "groundingdino"
	ModelYOLOE26        = "yoloe26"
	ModelWeVisOne       = "wevisone"
	ModelLocateAnything = "locateanything"
	ModelSAM2           = "sam2"
	ModelSAM3           = "sam3"
	ModelVLM            = "vlm"
	ModelOpenCV         = "opencv"
	ModelYOLO           = "yolo"         // warehouse YOLO model inference step
	ModelDomainGroup    = "domain_group" // visual / folder domain clustering step
	ModelIfElse         = "if_else"      // deterministic server-side per-image conditional routing step
	ModelBoxFilter      = "box_filter"   // deterministic server-side box post-processing step
	ModelResultMerge    = "result_merge" // deterministic server-side multi-branch mask/box merge step
)

// Per-box VLM review statuses.
const (
	ReviewStatusVLMLabeled  = "vlm_labeled"
	ReviewStatusVLMDropped  = "vlm_dropped"
	ReviewStatusVLMConflict = "vlm_conflict" // VLM disagreed while drop_rejected=false preserved the original box
	ReviewStatusNeedsReview = "needs_review"
)

// AI triage priority buckets shared with the unified review workbench.
const (
	TriageBucketP0Leak    = "p0_leak"
	TriageBucketP1Suspect = "p1_suspect"
	TriageBucketP2YoloFP  = "p2_yolo_fp"
	TriageBucketP2YoloOK  = "p2_yolo_ok"
	TriageBucketP3OK      = "p3_ok"
)

// Non-destructive annotation snapshot kinds on a prelabel job.
const (
	AnnotationKindInitial            = "initial"
	AnnotationKindThresholdRecompute = "threshold_recompute"
	AnnotationKindVLMRelabel         = "vlm_relabel"
)

// Job and invocation statuses.
const (
	StatusQueued    = "queued"
	StatusRunning   = "running"
	StatusSucceeded = "succeeded"
	StatusFailed    = "failed"
	StatusCanceled  = "canceled"
	StatusSkipped   = "skipped"
)

// Job image roles.
const (
	RoleTarget      = "target"
	RoleOKSample    = "ok_sample"
	RoleOKReference = "ok_reference"
)

// Job image processing statuses.
const (
	ImagePending = "pending"
	ImageDone    = "done"
	ImageFailed  = "failed"
)

// Input box sources when a standalone downstream step (VLM, SAM 2.1, or SAM 3 box mode) starts
// without an upstream detector.
const (
	BoxSourceNone           = "none"
	BoxSourceDatasetBase    = "dataset_base"
	BoxSourceDatasetVersion = "dataset_version"
	BoxSourceReview         = "review"
)

// VLM API protocols.
const (
	ProtocolOpenAI    = "openai"
	ProtocolAnthropic = "anthropic"
)

// WeightFileSpec defines one required (or optional) weight file or directory under /data/prelabel/models/.
type WeightFileSpec struct {
	Path         string   `json:"path"`                   // relative to models root, e.g. "dinov2_vits14_pretrain.pth" or "sam3/sam3.pt"
	IsDir        bool     `json:"is_dir"`                 // true when a non-empty directory is expected (e.g. bert-base-uncased)
	Optional     bool     `json:"optional,omitempty"`     // true when this file unlocks extra modes without blocking base readiness
	Alternatives []string `json:"alternatives,omitempty"` // acceptable alternative relative paths (e.g. sam3/sam3.1_multiplex.pt)
	Description  string   `json:"description"`            // human-readable Chinese note
	ApproxSize   string   `json:"approx_size"`            // e.g. "85 MB"
	DownloadURL  string   `json:"download_url,omitempty"`
	HFRepo       string   `json:"hf_repo,omitempty"`
	MSRepo       string   `json:"ms_repo,omitempty"`
}

// WeightFileStatus reports local presence and size of one weight entry.
type WeightFileStatus struct {
	WeightFileSpec
	Present   bool  `json:"present"`
	SizeBytes int64 `json:"size_bytes"`
}

// ModelSpec describes one of the 11 supported pre-annotation models.
type ModelSpec struct {
	Key                  string           `json:"key"`
	Name                 string           `json:"name"`
	Category             string           `json:"category"` // "anomaly", "detection", "review", "segmentation"
	Description          string           `json:"description"`
	Execution            string           `json:"execution"` // "trainer" or "server"
	Venv                 string           `json:"venv"`      // "prelabel-core", "prelabel-locate", "prelabel-anomalib", "prelabel-vlm", ""
	License              string           `json:"license"`
	CommercialRestricted bool             `json:"commercial_restricted"`
	LicenseWarning       string           `json:"license_warning,omitempty"`
	NeedsOKSamples       bool             `json:"needs_ok_samples"`
	NeedsInputBoxes      bool             `json:"needs_input_boxes"`
	SupportsWholeImage   bool             `json:"supports_whole_image"`
	SupportsBatchMode    bool             `json:"supports_batch_mode,omitempty"`
	ProducesBoxes        bool             `json:"produces_boxes"`
	ProducesMasks        bool             `json:"produces_masks"`
	ProducesHeatmaps     bool             `json:"produces_heatmaps"`
	ProducesVerdicts     bool             `json:"produces_verdicts"`
	Weights              []WeightFileSpec `json:"weights"`
	DownloadHint         string           `json:"download_hint,omitempty"`
	DefaultParams        map[string]any   `json:"default_params"`
}

// ModelStatus extends ModelSpec with live readiness across platform storage & training nodes.
type ModelStatus struct {
	ModelSpec
	WeightsReady         bool                 `json:"weights_ready"`
	WeightFiles          []WeightFileStatus   `json:"weight_files"`
	ModelsDir            string               `json:"models_dir"`
	RuntimeReadyNodes    int                  `json:"runtime_ready_nodes"`
	FullReadyNodes       int                  `json:"full_ready_nodes"`
	WorkersOnline        int                  `json:"workers_online"`
	RunningServicesCount int                  `json:"running_services_count"`
	ActiveDownload       *WeightDownload      `json:"active_download,omitempty"`
	VLMPresetsCount      int                  `json:"vlm_presets_count,omitempty"`
	NodeDetails          []NodeModelReadiness `json:"node_details"`
}

// NodeModelReadiness summarizes one online node's readiness for a model.
type NodeModelReadiness struct {
	NodeID       int64  `json:"node_id"`
	NodeName     string `json:"node_name"`
	RuntimeReady bool   `json:"runtime_ready"`
	WeightsReady bool   `json:"weights_ready"`
	Reason       string `json:"reason,omitempty"`
}

// PresetStep is one step in a recommended workflow preset.
type PresetStep struct {
	Model               string         `json:"model"`
	Optional            bool           `json:"optional,omitempty"`
	Title               string         `json:"title"`
	NodeKey             string         `json:"node_key,omitempty"`
	Params              map[string]any `json:"params"`
	ImageSourceStep     *int           `json:"image_source_step,omitempty"`
	OKSamplesSourceStep *int           `json:"ok_samples_source_step,omitempty"`
	ProcessOKSamples    bool           `json:"process_ok_samples,omitempty"`
	BoxesSourceStep     *int           `json:"boxes_source_step,omitempty"`
	MasksSourceStep     *int           `json:"masks_source_step,omitempty"`
	HeatmapSourceStep   *int           `json:"heatmap_source_step,omitempty"`
	PointsSourceStep    *int           `json:"points_source_step,omitempty"`
	MergeSourceSteps    []int          `json:"merge_source_steps,omitempty"`
	MergeSourceLabels   []string       `json:"merge_source_labels,omitempty"`
	RouteGuards         []RouteGuard   `json:"route_guards,omitempty"`
	Disabled            bool           `json:"disabled,omitempty"`
}

// WorkflowPreset describes one recommended flow template (users can customize or run any single model).
type WorkflowPreset struct {
	Key              string       `json:"key"`
	Name             string       `json:"name"`
	Badge            string       `json:"badge"`
	Category         string       `json:"category"` // "local" or "vlm"
	Description      string       `json:"description"`
	NeedsOKSamples   bool         `json:"needs_ok_samples"`
	UsesVLM          bool         `json:"uses_vlm"`
	ProducesHeatmaps bool         `json:"produces_heatmaps"`
	Steps            []PresetStep `json:"steps"`
}

// ---- VLM presets ----

// VLMPreset is a saved VLM endpoint configuration (api_key is never returned verbatim).
type VLMPreset struct {
	ID             int64     `json:"id"`
	Name           string    `json:"name"`
	Protocol       string    `json:"protocol"`
	APIBase        string    `json:"api_base"`
	APIKeyMasked   string    `json:"api_key_masked"`
	HasAPIKey      bool      `json:"has_api_key"`
	Model          string    `json:"model"`
	DefaultVotes   int       `json:"default_votes"`
	TimeoutSeconds int       `json:"timeout_seconds"`
	IsDefault      bool      `json:"is_default"`
	CreatedAt      time.Time `json:"created_at"`
	UpdatedAt      time.Time `json:"updated_at"`
}

// CreateVLMPresetInput creates a saved VLM preset.
type CreateVLMPresetInput struct {
	Name           string `json:"name"`
	Protocol       string `json:"protocol"`
	APIBase        string `json:"api_base"`
	APIKey         string `json:"api_key"`
	Model          string `json:"model"`
	DefaultVotes   int    `json:"default_votes"`
	TimeoutSeconds int    `json:"timeout_seconds"`
	IsDefault      bool   `json:"is_default"`
}

// UpdateVLMPresetInput updates a saved VLM preset; nil fields stay unchanged.
type UpdateVLMPresetInput struct {
	Name           *string `json:"name"`
	Protocol       *string `json:"protocol"`
	APIBase        *string `json:"api_base"`
	APIKey         *string `json:"api_key"` // "" clears or ignored if nil; non-empty replaces
	Model          *string `json:"model"`
	DefaultVotes   *int    `json:"default_votes"`
	TimeoutSeconds *int    `json:"timeout_seconds"`
	IsDefault      *bool   `json:"is_default"`
}

// VLMRuntimeConfig holds resolved credentials used to issue a VLM HTTP call.
type VLMRuntimeConfig struct {
	PresetID       int64  `json:"preset_id,omitempty"`
	Protocol       string `json:"protocol"`
	APIBase        string `json:"api_base"`
	APIKey         string `json:"api_key,omitempty"`
	Model          string `json:"model"`
	Votes          int    `json:"votes"`
	TimeoutSeconds int    `json:"timeout_seconds"`
}

// VLMTestInput tests connectivity against either a saved preset or ad-hoc fields.
type VLMTestInput struct {
	PresetID       int64  `json:"preset_id,omitempty"`
	Protocol       string `json:"protocol,omitempty"`
	APIBase        string `json:"api_base,omitempty"`
	APIKey         string `json:"api_key,omitempty"`
	Model          string `json:"model,omitempty"`
	TimeoutSeconds int    `json:"timeout_seconds,omitempty"`
}

// VLMTestResult reports the outcome of a VLM connectivity check.
type VLMTestResult struct {
	OK        bool   `json:"ok"`
	LatencyMS int64  `json:"latency_ms"`
	Model     string `json:"model"`
	Reply     string `json:"reply,omitempty"`
	Error     string `json:"error,omitempty"`
}

// ---- Boxes, verdicts, pipeline & jobs ----

// MaskRLE is a COCO RLE segmentation object.
type MaskRLE struct {
	Size   [2]int `json:"size"` // [height, width]
	Counts string `json:"counts"`
}

// VLMPose records whole-object pose deviation relative to the OK reference image
// (auxiliary image-level warning only, never written to defect types/classes).
type VLMPose struct {
	Offset      string  `json:"offset"`       // none | slight | medium | large
	RotationDeg float64 `json:"rotation_deg"` // clockwise positive
	Shift       string  `json:"shift"`        // 上/下/左/右/无
}

// VLMComplete records whole-object completeness (auxiliary image-level warning only).
type VLMComplete struct {
	Complete    bool   `json:"complete"`
	MissingPart string `json:"missing_part"`
}

// ImageFlag is an aggregated image-level warning displayed in red text (never a defect class).
type ImageFlag struct {
	Kind        string   `json:"kind"` // "tilt" | "incomplete"
	Text        string   `json:"text"`
	Offset      string   `json:"offset,omitempty"`
	RotationDeg *float64 `json:"rotation_deg,omitempty"`
	Shift       string   `json:"shift,omitempty"`
	MissingPart string   `json:"missing_part,omitempty"`
}

// HeatStats summarizes raw anomaly heatmap statistics inside a bounding box.
type HeatStats struct {
	Min  float64 `json:"min"`
	Mean float64 `json:"mean"`
	Max  float64 `json:"max"`
}

// VLMBoxRecord stores the complete auditable VLM review trace for one candidate box.
type VLMBoxRecord struct {
	BoxID        int          `json:"box_id"`
	BBox         [4]float64   `json:"bbox"` // [x, y, w, h]
	IsDefect     bool         `json:"is_defect"`
	Status       string       `json:"status"` // vlm_labeled | vlm_dropped | needs_review
	Type         string       `json:"type"`
	Confidence   float64      `json:"confidence"`
	Reason       string       `json:"reason"`
	Pose         *VLMPose     `json:"pose,omitempty"`
	Complete     *VLMComplete `json:"complete,omitempty"`
	Panel        string       `json:"panel,omitempty"`       // relative file under review_panels/
	OKRefFile    string       `json:"ok_ref_file,omitempty"` // matched OK reference filename
	SystemPrompt string       `json:"_sys,omitempty"`
	UserPrompt   string       `json:"_usr,omitempty"`
	RawReply     string       `json:"_text,omitempty"`
	UsedCloud    bool         `json:"used_cloud,omitempty"`
	Votes        int          `json:"votes,omitempty"`
	Error        string       `json:"error,omitempty"`
}

// VLMBoxVerdict is the VLM review result for one candidate box.
type VLMBoxVerdict struct {
	IsDefect     bool         `json:"is_defect"`
	Type         string       `json:"type"`
	TypeRaw      string       `json:"type_raw,omitempty"`
	Reason       string       `json:"reason"`
	Severity     string       `json:"severity,omitempty"`
	Confidence   float64      `json:"confidence"`
	Consistency  float64      `json:"consistency"`
	Votes        int          `json:"votes"`
	ReviewStatus string       `json:"review_status,omitempty"` // vlm_labeled | vlm_dropped | needs_review
	Pose         *VLMPose     `json:"pose,omitempty"`
	Complete     *VLMComplete `json:"complete,omitempty"`
	Panel        string       `json:"panel,omitempty"`
	UsedCloud    bool         `json:"used_cloud,omitempty"`
}

// ImageVerdict is the whole-image VLM classification result when running without boxes.
type ImageVerdict struct {
	IsDefect    bool    `json:"is_defect"`
	Label       string  `json:"label"`
	Reason      string  `json:"reason"`
	Severity    string  `json:"severity,omitempty"`
	Confidence  float64 `json:"confidence"`
	Consistency float64 `json:"consistency"`
	Votes       int     `json:"votes"`
}

// Box is one detected / reviewed / segmented bounding box during pre-annotation.
type Box struct {
	X1           float64        `json:"x1"`
	Y1           float64        `json:"y1"`
	X2           float64        `json:"x2"`
	Y2           float64        `json:"y2"`
	Label        string         `json:"label"`
	Score        float64        `json:"score"`
	SourceModel  string         `json:"source_model,omitempty"`
	Sources      []string       `json:"sources,omitempty"`
	ReviewStatus string         `json:"review_status,omitempty"` // vlm_labeled | vlm_dropped | needs_review
	Rejected     bool           `json:"rejected,omitempty"`
	MaskPath     string         `json:"mask_path,omitempty"`
	MaskRLE      *MaskRLE       `json:"mask_rle,omitempty"`
	MaskArea     float64        `json:"mask_area,omitempty"`
	MaskScore    float64        `json:"mask_score,omitempty"`
	HeatStats    *HeatStats     `json:"heat_stats,omitempty"`
	VLM          *VLMBoxVerdict `json:"vlm,omitempty"`
}

// InputBoxSource selects where existing boxes are read from when the first step
// is a standalone VLM or SAM 3 step.
type InputBoxSource struct {
	Kind       string          `json:"kind"` // none, dataset_base, dataset_version, review
	VersionIDs map[int64]int64 `json:"version_ids,omitempty"`
	ReviewID   int64           `json:"review_id,omitempty"`
}

// RouteGuard restricts execution of a compiled DAG step to images that matched a specific
// upstream if_else branch ("true" or "false").
type RouteGuard struct {
	IfStepIndex int    `json:"if_step_index"`
	Branch      string `json:"branch"` // "true" | "false"
}

// PipelineStep is one ordered step in a pre-annotation job (supports linear, parallel, and conditional DAG execution).
type PipelineStep struct {
	StepIndex           int            `json:"step_index"`
	NodeKey             string         `json:"node_key,omitempty"` // optional canvas node ID
	Title               string         `json:"title,omitempty"`    // optional human-readable step title
	Model               string         `json:"model"`
	Params              map[string]any `json:"params"`
	ServiceID           *int64         `json:"service_id,omitempty"`             // optional pinned resident model service
	NodeID              *int64         `json:"node_id,omitempty"`                // optional pinned compute node (on-demand)
	Device              string         `json:"device,omitempty"`                 // optional GPU device ("cuda:0", "cpu", etc.)
	ImageSourceStep     *int           `json:"image_source_step,omitempty"`      // nil/-1 => original image; >=0 => output image from step N
	OKSamplesSourceStep *int           `json:"ok_samples_source_step,omitempty"` // nil/-1 => original OK samples; >=0 => processed OK samples from step N
	ProcessOKSamples    bool           `json:"process_ok_samples,omitempty"`     // true when downstream binds this opencv step's ok_samples output
	BoxesSourceStep     *int           `json:"boxes_source_step,omitempty"`      // nil => previous step (linear default); >=0 => boxes from step N
	MasksSourceStep     *int           `json:"masks_source_step,omitempty"`      // nil => previous/boxes step; >=0 => masks from step N
	HeatmapSourceStep   *int           `json:"heatmap_source_step,omitempty"`    // nil => latest raw heatmap; >=0 => raw heatmap from step N
	PointsSourceStep    *int           `json:"points_source_step,omitempty"`     // nil => previous step; >=0 => points from step N
	MergeSourceSteps    []int          `json:"merge_source_steps,omitempty"`     // ordered upstream step indices for result_merge
	MergeSourceLabels   []string       `json:"merge_source_labels,omitempty"`    // optional branch labels aligned with merge_source_steps
	RouteGuards         []RouteGuard   `json:"route_guards,omitempty"`           // upstream if_else branch predicates that must hold for an image to run this step
	Disabled            bool           `json:"disabled,omitempty"`               // true when exclusive upstream of disabled merge branch (auto-skipped)
}

// ProjectRef names a project associated with a pre-annotation job.
type ProjectRef struct {
	ID   int64  `json:"id"`
	Name string `json:"name"`
}

// NodeRef names a compute node.
type NodeRef struct {
	ID   int64  `json:"id"`
	Name string `json:"name"`
}

// ReviewRef links a pre-annotation job to the auto-generated model review task.
type ReviewRef struct {
	ID   int64  `json:"id"`
	Name string `json:"name"`
}

// JobDataset describes one dataset selected in a pre-annotation job.
type JobDataset struct {
	ID          int64  `json:"id"`
	Name        string `json:"name"`
	OKAll       bool   `json:"ok_all"`
	TargetCount int    `json:"target_count"`
	OKCount     int    `json:"ok_count"`
}

// DataCheckSummary captures Stage 1 input validation results (OK sample sufficiency & deduplication).
type DataCheckSummary struct {
	OKTotal             int      `json:"ok_total"`
	OKUnique            int      `json:"ok_unique"`
	OKDuplicatesRemoved int      `json:"ok_duplicates_removed"`
	NGTotal             int      `json:"ng_total"`
	Warnings            []string `json:"warnings,omitempty"`
}

// CalibrationInfo captures Stage 2 OK-set raw anomaly score calibration & OK recheck metrics.
type CalibrationInfo struct {
	Model              string  `json:"model,omitempty"`
	Algorithm          string  `json:"algorithm,omitempty"`
	Backbone           string  `json:"backbone,omitempty"`
	ImageSize          int     `json:"image_size,omitempty"`
	Method             string  `json:"method,omitempty"` // p99 | mean_sigma | fixed
	RawScoreScale      bool    `json:"raw_score_scale,omitempty"`
	Threshold          float64 `json:"threshold"`
	EffectiveThreshold float64 `json:"effective_threshold"`
	Multiplier         float64 `json:"multiplier,omitempty"`
	OKCount            int     `json:"ok_count"`
	OKDedupRemoved     int     `json:"ok_dedup_removed,omitempty"`
	OKPeakP50          float64 `json:"ok_peak_p50,omitempty"`
	OKPeakP95          float64 `json:"ok_peak_p95,omitempty"`
	OKPeakP99          float64 `json:"ok_peak_p99,omitempty"`
	OKMean             float64 `json:"ok_mean,omitempty"`
	OKStd              float64 `json:"ok_std,omitempty"`
	OKRecheckFPImages  int     `json:"ok_recheck_fp_images"`
	OKRecheckFPBoxes   int     `json:"ok_recheck_fp_boxes"`
	OKRecheckRate      float64 `json:"ok_recheck_rate"`
	AugFilter          string  `json:"aug_filter,omitempty"`
	AugFilterKernel    int     `json:"aug_filter_kernel,omitempty"`
	AlignImpl          string  `json:"align_impl,omitempty"`
}

// UnmarshalJSON accepts both canonical Go field names and legacy/Python aliases
// (mode, ok_p50/ok_p95/ok_p99, fixed -> manual) and backfills ok_recheck_rate when omitted.
func (c *CalibrationInfo) UnmarshalJSON(data []byte) error {
	type alias CalibrationInfo
	type compat struct {
		alias
		LegacyMode  string   `json:"mode,omitempty"`
		LegacyOKP50 *float64 `json:"ok_p50,omitempty"`
		LegacyOKP95 *float64 `json:"ok_p95,omitempty"`
		LegacyOKP99 *float64 `json:"ok_p99,omitempty"`
	}
	var aux compat
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	*c = CalibrationInfo(aux.alias)
	if c.Method == "" && aux.LegacyMode != "" {
		c.Method = aux.LegacyMode
	}
	if strings.EqualFold(strings.TrimSpace(c.Method), "fixed") {
		c.Method = "manual"
	}
	if c.OKPeakP50 == 0 && aux.LegacyOKP50 != nil {
		c.OKPeakP50 = *aux.LegacyOKP50
	}
	if c.OKPeakP95 == 0 && aux.LegacyOKP95 != nil {
		c.OKPeakP95 = *aux.LegacyOKP95
	}
	if c.OKPeakP99 == 0 && aux.LegacyOKP99 != nil {
		c.OKPeakP99 = *aux.LegacyOKP99
	}
	if c.OKCount > 0 && c.OKRecheckRate == 0 && c.OKRecheckFPImages > 0 {
		c.OKRecheckRate = math.Round((float64(c.OKRecheckFPImages)/float64(c.OKCount))*10000) / 10000
	}
	return nil
}

// FunnelMetrics tracks end-to-end conversion through the industrial pre-annotation funnel.
type FunnelMetrics struct {
	NGTotal             int     `json:"ng_total"`
	DetectedImages      int     `json:"detected_images"`
	DetectionRate       float64 `json:"detection_rate"`
	CandidateBoxes      int     `json:"candidate_boxes"`
	AvgBoxesPerImage    float64 `json:"avg_boxes_per_image"`
	VLMKeptBoxes        int     `json:"vlm_kept_boxes"`
	VLMPassRate         float64 `json:"vlm_pass_rate"`
	VLMDroppedBoxes     int     `json:"vlm_dropped_boxes"`
	NeedsReviewBoxes    int     `json:"needs_review_boxes"`
	ImagesWithLabels    int     `json:"images_with_labels"`
	MasksGenerated      int     `json:"masks_generated"`
	FlaggedImages       int     `json:"flagged_images"`
	TiltImages          int     `json:"tilt_images"`
	IncompleteImages    int     `json:"incomplete_images"`
	OKTotal             int     `json:"ok_total"`
	OKUnique            int     `json:"ok_unique"`
	OKDuplicatesRemoved int     `json:"ok_duplicates_removed"`
	OKRecheckFPImages   int     `json:"ok_recheck_fp_images"`
	OKRecheckFPBoxes    int     `json:"ok_recheck_fp_boxes"`
}

// JobCounts aggregates target and OK image counts for a job.
type JobCounts struct {
	TargetTotal      int `json:"target_total"`
	TargetDone       int `json:"target_done"`
	TargetFailed     int `json:"target_failed"`
	OKSamples        int `json:"ok_samples"`
	ImagesWithBoxes  int `json:"images_with_boxes"`
	AcceptedBoxes    int `json:"accepted_boxes"`
	RejectedBoxes    int `json:"rejected_boxes"`
	NeedsReviewBoxes int `json:"needs_review_boxes"`
	MaskCount        int `json:"mask_count"`
	HeatmapCount     int `json:"heatmap_count"`
	RawHeatmapCount  int `json:"raw_heatmap_count"`
	FlaggedImages    int `json:"flagged_images"`
}

// StepSummary tracks stats recorded when each step completes.
type StepSummary struct {
	StepIndex        int              `json:"step_index"`
	Model            string           `json:"model"`
	Status           string           `json:"status"`
	InputBoxes       int              `json:"input_boxes"`
	OutputBoxes      int              `json:"output_boxes"`
	RejectedBoxes    int              `json:"rejected_boxes,omitempty"`
	NeedsReviewBoxes int              `json:"needs_review_boxes,omitempty"`
	FlaggedImages    int              `json:"flagged_images,omitempty"`
	MasksGenerated   int              `json:"masks_generated,omitempty"`
	ElapsedSeconds   float64          `json:"elapsed_seconds,omitempty"`
	ServiceID        *int64           `json:"service_id,omitempty"`
	Device           string           `json:"device,omitempty"`
	Calibration      *CalibrationInfo `json:"calibration,omitempty"`
}

// JobSummary holds structured summary stats for a pre-annotation job.
type JobSummary struct {
	Steps          []StepSummary  `json:"steps"`
	LabelCounts    map[string]int `json:"label_counts,omitempty"`
	ReviewAutoNote string         `json:"review_auto_note,omitempty"`
	VLMLabeled     bool           `json:"vlm_labeled,omitempty"`
	VLMTypes       []string       `json:"vlm_types,omitempty"`
	VLMPrompt      string         `json:"vlm_prompt,omitempty"`
	Funnel         *FunnelMetrics `json:"funnel,omitempty"`
}

// AnnotationVersion represents one non-destructive annotation snapshot belonging to a job.
type AnnotationVersion struct {
	ID              int64          `json:"id"`
	JobID           int64          `json:"job_id"`
	VersionNo       int            `json:"version_no"`
	Name            string         `json:"name"`
	Kind            string         `json:"kind"` // initial | threshold_recompute | vlm_relabel
	SourceAnnID     *int64         `json:"source_ann_id,omitempty"`
	IsActive        bool           `json:"is_active"`
	VLMLabeled      bool           `json:"vlm_labeled"`
	Params          map[string]any `json:"params"`
	Summary         map[string]any `json:"summary"`
	Funnel          *FunnelMetrics `json:"funnel,omitempty"`
	GeneratedReview *ReviewRef     `json:"generated_review,omitempty"`
	CreatedAt       time.Time      `json:"created_at"`
}

// RecomputeBoxesInput triggers fast threshold/post-processing re-extraction from saved raw anomaly heatmaps.
type RecomputeBoxesInput struct {
	Name                string   `json:"name,omitempty"`
	SourceAnnID         *int64   `json:"source_ann_id,omitempty"`
	ThresholdMultiplier *float64 `json:"threshold_multiplier,omitempty"` // 0..3x calibrated threshold
	ThresholdOverride   *float64 `json:"threshold_override,omitempty"`   // explicit raw threshold
	Threshold           *float64 `json:"threshold,omitempty"`            // alias for threshold_override
	BoxSource           string   `json:"box_source,omitempty"`           // legacy single source: "heat" | "mask" | "vis"
	BoxSources          []string `json:"box_sources,omitempty"`          // multi-source subset of ["mask", "heat", "vis"]
	CombineMode         string   `json:"combine_mode,omitempty"`         // "union" (default) | "intersection"
	HeatRatio           *float64 `json:"heat_ratio,omitempty"`           // 0..1, smaller => larger box (default 0.80)
	MinCoreRatio        *float64 `json:"min_core_ratio,omitempty"`       // 0..1, filter tiny heat cores (default 0.20)
	VisThr              *int     `json:"vis_thr,omitempty"`              // 0..255, whole-image min-max binary threshold (default 200)
	PeakWindow          int      `json:"peak_window,omitempty"`          // 3 or 5
	NMSIoU              *float64 `json:"nms_iou,omitempty"`              // 0 = off, 0.3-0.5
	ContainThr          *float64 `json:"contain_thr,omitempty"`          // 0 = off, e.g. 0.9
	MinBoxFrac          *float64 `json:"min_box_frac,omitempty"`         // e.g. 0.0002
	MaxBoxFrac          *float64 `json:"max_box_frac,omitempty"`         // e.g. 0.7
	MinArea             *int     `json:"min_area,omitempty"`
	MaxBoxes            *int     `json:"max_boxes,omitempty"`
	DefaultLabel        string   `json:"default_label,omitempty"`
}

// VLMRelabelInput runs independent strict/context 3-image VLM audit on a source annotation snapshot,
// producing a brand new non-destructive labeled annotation version.
type VLMRelabelInput struct {
	SourceAnnID        *int64   `json:"source_ann_id,omitempty"` // defaults to latest non-VLM or active snapshot
	Name               string   `json:"name,omitempty"`
	PresetID           *int64   `json:"preset_id,omitempty"`
	CloudPresetID      *int64   `json:"cloud_preset_id,omitempty"`
	CloudMode          string   `json:"cloud_mode,omitempty"` // off | low | all
	CloudConfThreshold *float64 `json:"cloud_conf_threshold,omitempty"`
	ReviewProtocol     string   `json:"review_protocol,omitempty"` // strict_3img | context_3img
	CropExpand         *float64 `json:"crop_expand,omitempty"`
	MinCropPx          *int     `json:"min_crop_px,omitempty"`
	DropRejected       *bool    `json:"drop_rejected,omitempty"`
	PreserveLabels     *bool    `json:"preserve_labels,omitempty"`
	FixedLabel         string   `json:"fixed_label,omitempty"`
	Types              []string `json:"types,omitempty"`
	ObjectContext      string   `json:"object_context,omitempty"`
	Prompt             string   `json:"prompt,omitempty"` // alias for object_context
	Votes              int      `json:"votes,omitempty"`
	Workers            int      `json:"workers,omitempty"`
	DisableThinking    *bool    `json:"disable_thinking,omitempty"`
}

// SyncReviewInput creates a linked human review task from a chosen (or active) annotation snapshot.
type SyncReviewInput struct {
	AnnotationID *int64 `json:"annotation_id,omitempty"`
	Name         string `json:"name,omitempty"`
}

// Job is a batch pre-annotation job.
type Job struct {
	ID                   int64             `json:"id"`
	Name                 string            `json:"name"`
	Description          string            `json:"description"`
	Project              *ProjectRef       `json:"project"`
	PresetKey            string            `json:"preset_key"`
	PipelineTemplateID   *int64            `json:"pipeline_template_id,omitempty"`
	PipelineTemplateName string            `json:"pipeline_template_name,omitempty"`
	InputBoxSource       InputBoxSource    `json:"input_box_source"`
	Pipeline             []PipelineStep    `json:"pipeline"`
	ReferenceDatasetID   *int64            `json:"reference_dataset_id"`
	ReferenceImageID     *int64            `json:"reference_image_id"`
	TargetNodeID         *int64            `json:"target_node_id,omitempty"`
	TargetDevice         string            `json:"target_device,omitempty"`
	ServiceBindings      map[string]int64  `json:"service_bindings,omitempty"`
	Status               string            `json:"status"`
	CurrentStepIndex     int               `json:"current_step_index"`
	Stage                string            `json:"stage"`
	ProgressDone         int               `json:"progress_done"`
	ProgressTotal        int               `json:"progress_total"`
	Node                 *NodeRef          `json:"node"`
	Attempts             int               `json:"attempts"`
	Error                string            `json:"error"`
	ErrorDetail          string            `json:"error_detail"`
	Summary              JobSummary        `json:"summary"`
	DataCheck            *DataCheckSummary `json:"data_check,omitempty"`
	Calibration          *CalibrationInfo  `json:"calibration,omitempty"`
	Funnel               *FunnelMetrics    `json:"funnel,omitempty"`
	ActiveAnnotationID   *int64            `json:"active_annotation_id,omitempty"`
	AnnotationsCount     int               `json:"annotations_count"`
	GeneratedReview      *ReviewRef        `json:"generated_review"`
	Counts               JobCounts         `json:"counts"`
	Datasets             []JobDataset      `json:"datasets"`
	WorkersOnline        int               `json:"workers_online"`
	CreatedAt            time.Time         `json:"created_at"`
	UpdatedAt            time.Time         `json:"updated_at"`
	StartedAt            *time.Time        `json:"started_at"`
	FinishedAt           *time.Time        `json:"finished_at"`
}

// JobImage represents one image inside a pre-annotation job.
type JobImage struct {
	ID                 int64                      `json:"id"`
	JobID              int64                      `json:"job_id"`
	DatasetID          int64                      `json:"dataset_id"`
	DatasetName        string                     `json:"dataset_name,omitempty"`
	ImageID            int64                      `json:"image_id"`
	Position           int                        `json:"position"`
	RelPath            string                     `json:"rel_path"`
	FileName           string                     `json:"file_name"`
	Width              *int                       `json:"width"`
	Height             *int                       `json:"height"`
	Role               string                     `json:"role"`
	Status             string                     `json:"status"`
	LastStepIndex      int                        `json:"last_step_index"`
	Error              string                     `json:"error"`
	Boxes              []Box                      `json:"boxes"`
	SourceBoxes        []Box                      `json:"source_boxes,omitempty"`
	StepOutputs        map[string]json.RawMessage `json:"step_outputs,omitempty"`
	ImageVerdict       *ImageVerdict              `json:"image_verdict,omitempty"`
	HeatmapPath        string                     `json:"heatmap_path,omitempty"`
	RawHeatmapPath     string                     `json:"raw_heatmap_path,omitempty"`
	MaxScore           *float64                   `json:"max_score,omitempty"`
	NearestOKDatasetID *int64                     `json:"nearest_ok_dataset_id,omitempty"`
	NearestOKImageID   *int64                     `json:"nearest_ok_image_id,omitempty"`
	NearestOKScore     *float64                   `json:"nearest_ok_score,omitempty"`
	ImageFlags         []ImageFlag                `json:"image_flags,omitempty"`
	PoseSummary        *VLMPose                   `json:"pose_summary,omitempty"`
	CompleteSummary    *VLMComplete               `json:"complete_summary,omitempty"`
	VLMRecords         []VLMBoxRecord             `json:"vlm_records,omitempty"`
	DomainGroup        string                     `json:"domain_group,omitempty"`
	RouteFlags         map[string]any             `json:"route_flags,omitempty"`
	TriageBucket       string                     `json:"triage_bucket,omitempty"`
	RiskScore          float64                    `json:"risk_score,omitempty"`
	UpdatedAt          time.Time                  `json:"updated_at"`
}

// CreateJobInput creates a new batch pre-annotation job.
type CreateJobInput struct {
	Name                 string           `json:"name"`
	Description          string           `json:"description"`
	ProjectID            *int64           `json:"project_id"`
	PresetKey            string           `json:"preset_key"`
	PipelineTemplateID   *int64           `json:"pipeline_template_id,omitempty"`
	PipelineTemplateName string           `json:"pipeline_template_name,omitempty"`
	DatasetIDs           []int64          `json:"dataset_ids"`
	OKDatasetIDs         []int64          `json:"ok_dataset_ids"`     // entire datasets marked as OK positive samples
	OKPrefixes           []OKPrefixSpec   `json:"ok_prefixes"`        // subfolder prefixes marked as OK positive samples
	OKImageIDs           []int64          `json:"ok_image_ids"`       // individually picked OK positive sample image IDs
	ReferenceImageID     *int64           `json:"reference_image_id"` // optional specific OK reference image for VLM
	InputBoxSource       InputBoxSource   `json:"input_box_source"`
	Pipeline             []PipelineStep   `json:"pipeline"`
	TargetNodeID         *int64           `json:"target_node_id,omitempty"`
	TargetDevice         string           `json:"target_device,omitempty"`
	ServiceBindings      map[string]int64 `json:"service_bindings,omitempty"` // step_index -> service_id
	PreferService        *bool            `json:"prefer_service,omitempty"`   // nil/true: auto-reuse running service when compatible
}

// OKPrefixSpec marks all images inside dataset_id whose rel_path starts with prefix as OK samples.
type OKPrefixSpec struct {
	DatasetID int64  `json:"dataset_id"`
	Prefix    string `json:"prefix"`
}

// UpdateJobInput updates a job's name or description.
type UpdateJobInput struct {
	Name        *string `json:"name"`
	Description *string `json:"description"`
}

// ListJobsQuery filters batch pre-annotation jobs.
type ListJobsQuery struct {
	Search    string
	Status    string
	ProjectID int64
	DatasetID int64
}

// JobImagesQuery filters images in a job.
type JobImagesQuery struct {
	Offset int
	Limit  int
	Role   string // target, ok_sample, ok_reference, all
	Filter string // all, with_boxes, without_boxes, rejected, failed, with_masks, with_heatmaps
	Sort   string // position (default), score_desc
	Search string
}

// ---- Standalone single-model invocations ----

// InvokeInput invokes a single model on one image (API & interactive playground).
type InvokeInput struct {
	Model            string         `json:"model"`
	DatasetID        int64          `json:"dataset_id,omitempty"`
	ImageID          int64          `json:"image_id,omitempty"`
	ImageB64         string         `json:"image_b64,omitempty"`
	OKDatasetID      int64          `json:"ok_dataset_id,omitempty"`
	OKImageIDs       []int64        `json:"ok_image_ids,omitempty"`
	ReferenceImageID int64          `json:"reference_image_id,omitempty"`
	ReferenceB64     string         `json:"reference_b64,omitempty"`
	Boxes            []Box          `json:"boxes,omitempty"`
	Points           [][2]float64   `json:"points,omitempty"`
	Params           map[string]any `json:"params,omitempty"`
	WaitSeconds      int            `json:"wait_seconds,omitempty"`   // 0..120; synchronous wait for trainer result
	ServiceID        *int64         `json:"service_id,omitempty"`     // explicitly route to this running resident service
	PreferService    *bool          `json:"prefer_service,omitempty"` // nil/true: reuse running service when available
	NodeID           *int64         `json:"node_id,omitempty"`        // optional target compute node for on-demand run
	Device           string         `json:"device,omitempty"`         // optional target device ("cuda:0", "cpu", etc.)
}

// InvokeResult holds the structured output of a single-model invocation.
type InvokeResult struct {
	Model          string          `json:"model"`
	Width          int             `json:"width,omitempty"`
	Height         int             `json:"height,omitempty"`
	Boxes          []Box           `json:"boxes"`
	Points         [][2]float64    `json:"points,omitempty"`
	ImageVerdict   *ImageVerdict   `json:"image_verdict,omitempty"`
	MaxScore       *float64        `json:"max_score,omitempty"`
	HeatmapB64     string          `json:"heatmap_b64,omitempty"`
	MaskOverlayB64 string          `json:"mask_overlay_b64,omitempty"`
	OutputImageB64 string          `json:"output_image_b64,omitempty"`
	CoordTransform *CoordTransform `json:"coord_transform,omitempty"`
	Scalars        map[string]any  `json:"scalars,omitempty"`
	Logs           string          `json:"logs,omitempty"`
	ElapsedSeconds float64         `json:"elapsed_seconds,omitempty"`
	Device         string          `json:"device,omitempty"`
	Meta           map[string]any  `json:"meta,omitempty"`
}

// Invocation records one standalone single-model call.
type Invocation struct {
	ID           int64           `json:"id"`
	Model        string          `json:"model"`
	Status       string          `json:"status"`
	Request      json.RawMessage `json:"request"`
	Result       *InvokeResult   `json:"result,omitempty"`
	Error        string          `json:"error"`
	ErrorDetail  string          `json:"error_detail"`
	Node         *NodeRef        `json:"node,omitempty"`
	TargetNodeID *int64          `json:"target_node_id,omitempty"`
	TargetDevice string          `json:"target_device,omitempty"`
	ServiceID    *int64          `json:"service_id,omitempty"`
	CreatedAt    time.Time       `json:"created_at"`
	StartedAt    *time.Time      `json:"started_at,omitempty"`
	FinishedAt   *time.Time      `json:"finished_at,omitempty"`
}

// ---- Weight uploads & online downloads ----

// StartWeightUploadInput initiates a chunked upload for a pre-annotation model weight.
type StartWeightUploadInput struct {
	TargetPath string `json:"target_path"` // e.g. "dinov2_vits14_pretrain.pth" or "bert-base-uncased"
	FileName   string `json:"file_name"`
	FileSize   int64  `json:"file_size"`
	IsArchive  bool   `json:"is_archive"` // zip/tar.gz extracted into TargetPath directory
}

// WeightUpload tracks a chunked weight upload.
type WeightUpload struct {
	ID            int64     `json:"id"`
	Model         string    `json:"model"`
	TargetPath    string    `json:"target_path"`
	FileName      string    `json:"file_name"`
	FileSize      int64     `json:"file_size"`
	ReceivedBytes int64     `json:"received_bytes"`
	IsArchive     bool      `json:"is_archive"`
	Status        string    `json:"status"`
	Error         string    `json:"error"`
	CreatedAt     time.Time `json:"created_at"`
	UpdatedAt     time.Time `json:"updated_at"`
}

// WeightDownload tracks an online weight download job.
type WeightDownload struct {
	ID            int64      `json:"id"`
	Model         string     `json:"model"`
	Source        string     `json:"source"` // "auto", "mirror", "official", "modelscope"
	Status        string     `json:"status"`
	Stage         string     `json:"stage"`
	ProgressBytes int64      `json:"progress_bytes"`
	TotalBytes    int64      `json:"total_bytes"`
	Message       string     `json:"message"`
	Error         string     `json:"error"`
	ErrorDetail   string     `json:"error_detail"`
	Node          *NodeRef   `json:"node,omitempty"`
	CreatedAt     time.Time  `json:"created_at"`
	UpdatedAt     time.Time  `json:"updated_at"`
	StartedAt     *time.Time `json:"started_at,omitempty"`
	FinishedAt    *time.Time `json:"finished_at,omitempty"`
}

// ---- Trainer node agent task payloads ----

// NodeModelCapability is reported by a training node for each local model.
type NodeModelCapability struct {
	RuntimeReady bool     `json:"runtime_ready"`
	WeightsReady bool     `json:"weights_ready"`
	VenvPath     string   `json:"venv_path,omitempty"`
	Missing      []string `json:"missing,omitempty"`
	Reason       string   `json:"reason,omitempty"`
}

// NodeCapabilitiesInput is posted by training nodes to advertise prelabel support.
type NodeCapabilitiesInput struct {
	ModelsDir    string                         `json:"models_dir"`
	Capabilities map[string]NodeModelCapability `json:"capabilities"`
	ServeHost    string                         `json:"serve_host,omitempty"`
	ServePortMin int                            `json:"serve_port_min,omitempty"`
	ServePortMax int                            `json:"serve_port_max,omitempty"`
}

// StepTaskImage describes an image sent to the training node during a prelabel_step.
type StepTaskImage struct {
	ID                  int64           `json:"id"` // prelabel_job_images.id
	DatasetID           int64           `json:"dataset_id"`
	ImageID             int64           `json:"image_id"`
	RelPath             string          `json:"rel_path"`
	FileName            string          `json:"file_name"`
	Role                string          `json:"role"`
	DomainGroup         string          `json:"domain_group,omitempty"`
	Width               *int            `json:"width"`
	Height              *int            `json:"height"`
	Boxes               []Box           `json:"boxes,omitempty"`
	Points              [][2]float64    `json:"points,omitempty"`
	URL                 string          `json:"url"`
	RawHeatmapURL       string          `json:"raw_heatmap_url,omitempty"`
	MaskURLs            []string        `json:"mask_urls,omitempty"`
	InputCoordTransform *CoordTransform `json:"input_coord_transform,omitempty"`
}

// StepWarehouseModel describes a model-warehouse YOLO checkpoint downloaded by the trainer
// when executing a ModelYOLO step.
type StepWarehouseModel struct {
	ID          int64    `json:"id"`
	ProjectID   int64    `json:"project_id"`
	Version     int      `json:"version"`
	YOLOVersion string   `json:"yolo_version"`
	Task        string   `json:"task"`
	FileName    string   `json:"file_name"`
	SizeBytes   int64    `json:"size_bytes"`
	SHA256      string   `json:"sha256"`
	ClassNames  []string `json:"class_names"`
}

// StepTask is handed to a training node when it claims a prelabel_step task.
type StepTask struct {
	Kind             string              `json:"kind"` // TaskKindStep
	ID               int64               `json:"id"`   // job ID
	StepIndex        int                 `json:"step_index"`
	Model            string              `json:"model"`
	Device           string              `json:"device,omitempty"`
	Params           map[string]any      `json:"params"`
	Calibration      *CalibrationInfo    `json:"calibration,omitempty"`
	WarehouseModel   *StepWarehouseModel `json:"warehouse_model,omitempty"`
	ModelURL         string              `json:"model_url,omitempty"`
	LeaseSeconds     int                 `json:"lease_seconds"`
	OKImages         []StepTaskImage     `json:"ok_images"`
	ProcessOKSamples bool                `json:"process_ok_samples,omitempty"`
	OKResultsURL     string              `json:"ok_results_url,omitempty"`
	TargetCount      int                 `json:"target_count"`
	Remaining        int                 `json:"remaining"`
	ImagesURL        string              `json:"images_url"`
	WeightsURL       string              `json:"weights_url"`
	ProgressURL      string              `json:"progress_url"`
	ResultsURL       string              `json:"results_url"`
	CompleteURL      string              `json:"complete_url"`
	FailURL          string              `json:"fail_url"`
}

// StepOKResultItem is one preprocessed OK sample image uploaded by an OpenCV step.
type StepOKResultItem struct {
	ID             int64  `json:"id"` // prelabel_job_images.id
	OK             bool   `json:"ok"`
	OutputImageB64 string `json:"output_image_b64,omitempty"`
	Error          string `json:"error,omitempty"`
}

// StepTaskImagesPage is a paginated list of remaining target images for a step.
type StepTaskImagesPage struct {
	Items     []StepTaskImage `json:"items"`
	Remaining int             `json:"remaining"`
}

// StepResultItem is one target image's output uploaded by the training node.
type StepResultItem struct {
	ID                 int64           `json:"id"` // prelabel_job_images.id
	OK                 bool            `json:"ok"`
	Width              int             `json:"width,omitempty"`
	Height             int             `json:"height,omitempty"`
	OrigWidth          int             `json:"orig_width,omitempty"`
	OrigHeight         int             `json:"orig_height,omitempty"`
	BoxesPassthrough   bool            `json:"boxes_passthrough,omitempty"`
	Boxes              []Box           `json:"boxes"`
	Points             [][2]float64    `json:"points,omitempty"`
	MasksB64           []string        `json:"masks_b64,omitempty"`             // aligned with Boxes for mask-producing models (SAM 2.1/3, YOLOE-26, WeVisOne-VL, OpenCV)
	HeatmapB64         string          `json:"heatmap_b64,omitempty"`           // optional PNG heatmap from DINOv2 / Anomalib / MuSc / OpenCV
	RawHeatmapB64      string          `json:"raw_heatmap_b64,omitempty"`       // gzip-compressed float32 raw score map for instant re-thresholding
	RawHeatmapShape    [2]int          `json:"raw_heatmap_shape,omitempty"`     // [grid_h, grid_w]
	OutputImageB64     string          `json:"output_image_b64,omitempty"`      // optional processed image PNG emitted by OpenCV node
	CoordTransform     *CoordTransform `json:"coord_transform,omitempty"`       // optional 3x3 forward coordinate transform emitted by OpenCV node
	Scalars            map[string]any  `json:"scalars,omitempty"`               // optional scalar outputs emitted by OpenCV node
	Logs               string          `json:"logs,omitempty"`                  // optional captured stdout logs from OpenCV node
	NearestOKDatasetID *int64          `json:"nearest_ok_dataset_id,omitempty"` // matched OK reference dataset ID
	NearestOKImageID   *int64          `json:"nearest_ok_image_id,omitempty"`   // matched OK reference dataset_images.id
	NearestOKScore     *float64        `json:"nearest_ok_score,omitempty"`      // cosine similarity with nearest OK
	DomainGroup        string          `json:"domain_group,omitempty"`          // assigned visual/folder subdomain group
	Aligned            bool            `json:"aligned,omitempty"`
	MaxScore           *float64        `json:"max_score,omitempty"`
	Error              string          `json:"error,omitempty"`
}

// StepResultsReceipt acknowledges a batch of step results.
type StepResultsReceipt struct {
	LeaseSeconds int `json:"lease_seconds"`
	Accepted     int `json:"accepted"`
	Remaining    int `json:"remaining"`
}

// InvokeTask is handed to a training node when it claims a prelabel_invoke task.
type InvokeTask struct {
	Kind           string              `json:"kind"` // TaskKindInvoke
	ID             int64               `json:"id"`   // invocation ID
	Model          string              `json:"model"`
	Device         string              `json:"device,omitempty"`
	Params         map[string]any      `json:"params"`
	ImageURL       string              `json:"image_url,omitempty"`
	ImageB64       string              `json:"image_b64,omitempty"`
	RelPath        string              `json:"rel_path,omitempty"`
	FileName       string              `json:"file_name,omitempty"`
	ReferenceURL   string              `json:"reference_url,omitempty"`
	ReferenceB64   string              `json:"reference_b64,omitempty"`
	OKImages       []StepTaskImage     `json:"ok_images,omitempty"`
	Boxes          []Box               `json:"boxes,omitempty"`
	Points         [][2]float64        `json:"points,omitempty"`
	WarehouseModel *StepWarehouseModel `json:"warehouse_model,omitempty"`
	ModelURL       string              `json:"model_url,omitempty"`
	WeightsURL     string              `json:"weights_url"`
	LeaseSeconds   int                 `json:"lease_seconds"`
	CompleteURL    string              `json:"complete_url"`
	FailURL        string              `json:"fail_url"`
}

// WeightDownloadTask is handed to a training node to pull weights into shared or local models_dir.
type WeightDownloadTask struct {
	Kind         string           `json:"kind"` // TaskKindWeightDownload
	ID           int64            `json:"id"`
	Model        string           `json:"model"`
	Source       string           `json:"source"`
	Files        []WeightFileSpec `json:"files"`
	LeaseSeconds int              `json:"lease_seconds"`
	ProgressURL  string           `json:"progress_url"`
	CompleteURL  string           `json:"complete_url"`
	FailURL      string           `json:"fail_url"`
}

// ExportTicket is returned when preparing a COCO / YOLO / masks / HTML report ZIP download.
type ExportTicket struct {
	URL       string    `json:"url"`
	FileName  string    `json:"file_name"`
	What      string    `json:"what,omitempty"` // all | coco | yolo | masks | report
	ExpiresAt time.Time `json:"expires_at"`
}

// ---- Persistent model serving deployments ----

// Model service desired states.
const (
	ServiceDesiredRunning = "running"
	ServiceDesiredStopped = "stopped"
)

// Model service runtime statuses.
const (
	ServiceStatusStopped        = "stopped"
	ServiceStatusStarting       = "starting"
	ServiceStatusSyncingWeights = "syncing_weights"
	ServiceStatusLoading        = "loading"
	ServiceStatusRunning        = "running"
	ServiceStatusStopping       = "stopping"
	ServiceStatusFailed         = "failed"
)

// ModelService represents a persistent pre-annotation model HTTP API service
// deployed on a chosen compute node and GPU (or CPU) with an open port.
type ModelService struct {
	ID                 int64          `json:"id"`
	Name               string         `json:"name"`
	Model              string         `json:"model"`
	NodeID             int64          `json:"node_id"`
	NodeName           string         `json:"node_name"`
	NodeAddress        string         `json:"node_address"`
	NodeOnline         bool           `json:"node_online"`
	NodeInContainer    bool           `json:"node_in_container"`
	Device             string         `json:"device"`
	ActualDevice       string         `json:"actual_device"`
	GPUName            string         `json:"gpu_name,omitempty"`
	Port               int            `json:"port"`
	DesiredState       string         `json:"desired_state"`
	Status             string         `json:"status"`
	AutoStart          bool           `json:"auto_start"`
	IdleTimeoutMinutes int            `json:"idle_timeout_minutes"`
	DefaultParams      map[string]any `json:"default_params"`
	OKDatasetID        *int64         `json:"ok_dataset_id,omitempty"`
	OKDatasetName      string         `json:"ok_dataset_name,omitempty"`
	OKImageIDs         []int64        `json:"ok_image_ids,omitempty"`
	AuthEnabled        bool           `json:"auth_enabled"`
	APIKeyMasked       string         `json:"api_key_masked,omitempty"`
	APIKey             string         `json:"api_key,omitempty"` // populated only on create / rotate / explicit reveal
	HasAPIKey          bool           `json:"has_api_key"`
	AdvertisedHost     string         `json:"advertised_host,omitempty"`
	DirectURL          string         `json:"direct_url"`
	ProxyPath          string         `json:"proxy_path"`
	SameHostDocker     bool           `json:"same_host_docker"`
	MemoryBankSize     int            `json:"memory_bank_size"`
	RequestsTotal      int64          `json:"requests_total"`
	AvgLatencyMS       float64        `json:"avg_latency_ms"`
	LastRequestAt      *time.Time     `json:"last_request_at,omitempty"`
	RestartCount       int            `json:"restart_count"`
	Error              string         `json:"error"`
	ErrorDetail        string         `json:"error_detail"`
	LogTail            string         `json:"log_tail,omitempty"`
	ConfigVersion      int64          `json:"config_version"`
	StartedAt          *time.Time     `json:"started_at,omitempty"`
	StoppedAt          *time.Time     `json:"stopped_at,omitempty"`
	LastHeartbeatAt    *time.Time     `json:"last_heartbeat_at,omitempty"`
	CreatedAt          time.Time      `json:"created_at"`
	UpdatedAt          time.Time      `json:"updated_at"`
}

// CreateServiceInput deploys a new persistent prelabel model service.
type CreateServiceInput struct {
	Name               string         `json:"name"`
	Model              string         `json:"model"`
	NodeID             int64          `json:"node_id"`
	Device             string         `json:"device"` // e.g. "cuda:0", "cuda:1", "cpu"
	Port               int            `json:"port"`   // 0 = auto-assign within node's serve port range
	AutoStart          *bool          `json:"auto_start,omitempty"`
	StartImmediately   *bool          `json:"start_immediately,omitempty"` // nil/true => desired_state=running
	IdleTimeoutMinutes int            `json:"idle_timeout_minutes,omitempty"`
	DefaultParams      map[string]any `json:"default_params,omitempty"`
	OKDatasetID        *int64         `json:"ok_dataset_id,omitempty"`
	OKImageIDs         []int64        `json:"ok_image_ids,omitempty"`
	AuthEnabled        bool           `json:"auth_enabled"`
	APIKey             string         `json:"api_key,omitempty"` // empty when auth_enabled=true auto-generates
}

// UpdateServiceInput modifies a service's configuration (increments config_version).
type UpdateServiceInput struct {
	Name               *string         `json:"name,omitempty"`
	Device             *string         `json:"device,omitempty"`
	Port               *int            `json:"port,omitempty"`
	AutoStart          *bool           `json:"auto_start,omitempty"`
	IdleTimeoutMinutes *int            `json:"idle_timeout_minutes,omitempty"`
	DefaultParams      *map[string]any `json:"default_params,omitempty"`
	OKDatasetID        *int64          `json:"ok_dataset_id,omitempty"` // 0 clears
	OKImageIDs         *[]int64        `json:"ok_image_ids,omitempty"`
	AuthEnabled        *bool           `json:"auth_enabled,omitempty"`
	APIKey             *string         `json:"api_key,omitempty"`
}

// ListServicesQuery filters persistent model services.
type ListServicesQuery struct {
	Model  string
	NodeID int64
	Status string
}

// ServiceBadge is a compact summary of a service deployed on a GPU or node.
type ServiceBadge struct {
	ID     int64  `json:"id"`
	Name   string `json:"name"`
	Model  string `json:"model"`
	Device string `json:"device"`
	Port   int    `json:"port"`
	Status string `json:"status"`
}

// ServeNodeGPU describes one GPU card on a training node with live VRAM usage and deployed services.
type ServeNodeGPU struct {
	Index              int64          `json:"index"`
	Name               string         `json:"name"`
	MemoryTotalBytes   *int64         `json:"memory_total_bytes,omitempty"`
	MemoryUsedBytes    *int64         `json:"memory_used_bytes,omitempty"`
	MemoryFreeBytes    *int64         `json:"memory_free_bytes,omitempty"`
	UtilizationPercent *float64       `json:"utilization_percent,omitempty"`
	TemperatureC       *float64       `json:"temperature_c,omitempty"`
	ProcessCount       *int64         `json:"process_count,omitempty"`
	Services           []ServiceBadge `json:"services"`
}

// ServeNodeSummary describes a compute node for the deployment node/GPU picker.
type ServeNodeSummary struct {
	ID            int64                          `json:"id"`
	Name          string                         `json:"name"`
	Hostname      string                         `json:"hostname"`
	Address       string                         `json:"address"`
	Online        bool                           `json:"online"`
	InContainer   bool                           `json:"in_container"`
	Accelerator   string                         `json:"accelerator"`
	ServeHost     string                         `json:"serve_host"`
	ServePortMin  int                            `json:"serve_port_min"`
	ServePortMax  int                            `json:"serve_port_max"`
	SuggestedPort int                            `json:"suggested_port"`
	UsedPorts     []int                          `json:"used_ports"`
	GPUs          []ServeNodeGPU                 `json:"gpus"`
	CPUServices   []ServiceBadge                 `json:"cpu_services"`
	Capabilities  map[string]NodeModelCapability `json:"capabilities"`
}

// DesiredServiceSpec is handed to a training node via GET /api/v1/compute/agent/prelabel/services/desired.
type DesiredServiceSpec struct {
	ID                 int64           `json:"id"`
	Name               string          `json:"name"`
	Model              string          `json:"model"`
	Device             string          `json:"device"`
	Port               int             `json:"port"`
	DesiredState       string          `json:"desired_state"`
	AutoStart          bool            `json:"auto_start"`
	IdleTimeoutMinutes int             `json:"idle_timeout_minutes"`
	DefaultParams      map[string]any  `json:"default_params"`
	AuthEnabled        bool            `json:"auth_enabled"`
	APIKey             string          `json:"api_key,omitempty"`
	ConfigVersion      int64           `json:"config_version"`
	WeightsURL         string          `json:"weights_url"`
	OKImages           []StepTaskImage `json:"ok_images,omitempty"`
}

// AgentServiceStatusReport is posted by a training node for one deployed service.
type AgentServiceStatusReport struct {
	ID             int64      `json:"id"`
	ConfigVersion  int64      `json:"config_version"`
	Status         string     `json:"status"`
	ActualDevice   string     `json:"actual_device,omitempty"`
	AdvertisedHost string     `json:"advertised_host,omitempty"`
	MemoryBankSize int        `json:"memory_bank_size"`
	RequestsTotal  int64      `json:"requests_total"`
	AvgLatencyMS   float64    `json:"avg_latency_ms"`
	LastRequestAt  *time.Time `json:"last_request_at,omitempty"`
	RestartCount   int        `json:"restart_count"`
	IdleStopped    bool       `json:"idle_stopped,omitempty"`
	Error          string     `json:"error,omitempty"`
	ErrorDetail    string     `json:"error_detail,omitempty"`
	LogTail        string     `json:"log_tail,omitempty"`
}

// AgentServiceStatusBatch wraps reports sent by a training node.
type AgentServiceStatusBatch struct {
	ServeHost    string                     `json:"serve_host,omitempty"`
	ServePortMin int                        `json:"serve_port_min,omitempty"`
	ServePortMax int                        `json:"serve_port_max,omitempty"`
	Services     []AgentServiceStatusReport `json:"services"`
}
