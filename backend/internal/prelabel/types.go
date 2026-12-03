package prelabel

import (
	"encoding/json"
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
)

// Job and invocation statuses.
const (
	StatusQueued    = "queued"
	StatusRunning   = "running"
	StatusSucceeded = "succeeded"
	StatusFailed    = "failed"
	StatusCanceled  = "canceled"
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
	Model    string         `json:"model"`
	Optional bool           `json:"optional,omitempty"`
	Title    string         `json:"title"`
	Params   map[string]any `json:"params"`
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

// VLMBoxVerdict is the VLM review result for one candidate box.
type VLMBoxVerdict struct {
	IsDefect    bool    `json:"is_defect"`
	Type        string  `json:"type"`
	TypeRaw     string  `json:"type_raw,omitempty"`
	Reason      string  `json:"reason"`
	Severity    string  `json:"severity,omitempty"`
	Confidence  float64 `json:"confidence"`
	Consistency float64 `json:"consistency"`
	Votes       int     `json:"votes"`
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
	X1          float64        `json:"x1"`
	Y1          float64        `json:"y1"`
	X2          float64        `json:"x2"`
	Y2          float64        `json:"y2"`
	Label       string         `json:"label"`
	Score       float64        `json:"score"`
	SourceModel string         `json:"source_model,omitempty"`
	Rejected    bool           `json:"rejected,omitempty"`
	MaskPath    string         `json:"mask_path,omitempty"`
	MaskRLE     *MaskRLE       `json:"mask_rle,omitempty"`
	MaskArea    float64        `json:"mask_area,omitempty"`
	MaskScore   float64        `json:"mask_score,omitempty"`
	VLM         *VLMBoxVerdict `json:"vlm,omitempty"`
}

// InputBoxSource selects where existing boxes are read from when the first step
// is a standalone VLM or SAM 3 step.
type InputBoxSource struct {
	Kind       string          `json:"kind"` // none, dataset_base, dataset_version, review
	VersionIDs map[int64]int64 `json:"version_ids,omitempty"`
	ReviewID   int64           `json:"review_id,omitempty"`
}

// PipelineStep is one ordered step in a pre-annotation job.
type PipelineStep struct {
	StepIndex int            `json:"step_index"`
	Model     string         `json:"model"`
	Params    map[string]any `json:"params"`
	ServiceID *int64         `json:"service_id,omitempty"` // optional pinned resident model service
	NodeID    *int64         `json:"node_id,omitempty"`    // optional pinned compute node (on-demand)
	Device    string         `json:"device,omitempty"`     // optional GPU device ("cuda:0", "cpu", etc.)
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

// JobCounts aggregates target and OK image counts for a job.
type JobCounts struct {
	TargetTotal     int `json:"target_total"`
	TargetDone      int `json:"target_done"`
	TargetFailed    int `json:"target_failed"`
	OKSamples       int `json:"ok_samples"`
	ImagesWithBoxes int `json:"images_with_boxes"`
	AcceptedBoxes   int `json:"accepted_boxes"`
	RejectedBoxes   int `json:"rejected_boxes"`
	MaskCount       int `json:"mask_count"`
	HeatmapCount    int `json:"heatmap_count"`
}

// StepSummary tracks stats recorded when each step completes.
type StepSummary struct {
	StepIndex      int     `json:"step_index"`
	Model          string  `json:"model"`
	Status         string  `json:"status"`
	InputBoxes     int     `json:"input_boxes"`
	OutputBoxes    int     `json:"output_boxes"`
	RejectedBoxes  int     `json:"rejected_boxes,omitempty"`
	MasksGenerated int     `json:"masks_generated,omitempty"`
	ElapsedSeconds float64 `json:"elapsed_seconds,omitempty"`
	ServiceID      *int64  `json:"service_id,omitempty"`
	Device         string  `json:"device,omitempty"`
}

// JobSummary holds structured summary stats for a pre-annotation job.
type JobSummary struct {
	Steps          []StepSummary  `json:"steps"`
	LabelCounts    map[string]int `json:"label_counts,omitempty"`
	ReviewAutoNote string         `json:"review_auto_note,omitempty"`
}

// Job is a batch pre-annotation job.
type Job struct {
	ID                   int64            `json:"id"`
	Name                 string           `json:"name"`
	Description          string           `json:"description"`
	Project              *ProjectRef      `json:"project"`
	PresetKey            string           `json:"preset_key"`
	PipelineTemplateID   *int64           `json:"pipeline_template_id,omitempty"`
	PipelineTemplateName string           `json:"pipeline_template_name,omitempty"`
	InputBoxSource       InputBoxSource   `json:"input_box_source"`
	Pipeline             []PipelineStep   `json:"pipeline"`
	ReferenceDatasetID   *int64           `json:"reference_dataset_id"`
	ReferenceImageID     *int64           `json:"reference_image_id"`
	TargetNodeID         *int64           `json:"target_node_id,omitempty"`
	TargetDevice         string           `json:"target_device,omitempty"`
	ServiceBindings      map[string]int64 `json:"service_bindings,omitempty"`
	Status               string           `json:"status"`
	CurrentStepIndex     int              `json:"current_step_index"`
	Stage                string           `json:"stage"`
	ProgressDone         int              `json:"progress_done"`
	ProgressTotal        int              `json:"progress_total"`
	Node                 *NodeRef         `json:"node"`
	Attempts             int              `json:"attempts"`
	Error                string           `json:"error"`
	ErrorDetail          string           `json:"error_detail"`
	Summary              JobSummary       `json:"summary"`
	GeneratedReview      *ReviewRef       `json:"generated_review"`
	Counts               JobCounts        `json:"counts"`
	Datasets             []JobDataset     `json:"datasets"`
	WorkersOnline        int              `json:"workers_online"`
	CreatedAt            time.Time        `json:"created_at"`
	UpdatedAt            time.Time        `json:"updated_at"`
	StartedAt            *time.Time       `json:"started_at"`
	FinishedAt           *time.Time       `json:"finished_at"`
}

// JobImage represents one image inside a pre-annotation job.
type JobImage struct {
	ID            int64                      `json:"id"`
	JobID         int64                      `json:"job_id"`
	DatasetID     int64                      `json:"dataset_id"`
	DatasetName   string                     `json:"dataset_name,omitempty"`
	ImageID       int64                      `json:"image_id"`
	Position      int                        `json:"position"`
	RelPath       string                     `json:"rel_path"`
	FileName      string                     `json:"file_name"`
	Width         *int                       `json:"width"`
	Height        *int                       `json:"height"`
	Role          string                     `json:"role"`
	Status        string                     `json:"status"`
	LastStepIndex int                        `json:"last_step_index"`
	Error         string                     `json:"error"`
	Boxes         []Box                      `json:"boxes"`
	StepOutputs   map[string]json.RawMessage `json:"step_outputs,omitempty"`
	ImageVerdict  *ImageVerdict              `json:"image_verdict,omitempty"`
	HeatmapPath   string                     `json:"heatmap_path,omitempty"`
	MaxScore      *float64                   `json:"max_score,omitempty"`
	UpdatedAt     time.Time                  `json:"updated_at"`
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
	Model          string         `json:"model"`
	Width          int            `json:"width,omitempty"`
	Height         int            `json:"height,omitempty"`
	Boxes          []Box          `json:"boxes"`
	Points         [][2]float64   `json:"points,omitempty"`
	ImageVerdict   *ImageVerdict  `json:"image_verdict,omitempty"`
	MaxScore       *float64       `json:"max_score,omitempty"`
	HeatmapB64     string         `json:"heatmap_b64,omitempty"`
	MaskOverlayB64 string         `json:"mask_overlay_b64,omitempty"`
	ElapsedSeconds float64        `json:"elapsed_seconds,omitempty"`
	Device         string         `json:"device,omitempty"`
	Meta           map[string]any `json:"meta,omitempty"`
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
	ID        int64        `json:"id"` // prelabel_job_images.id
	DatasetID int64        `json:"dataset_id"`
	ImageID   int64        `json:"image_id"`
	RelPath   string       `json:"rel_path"`
	FileName  string       `json:"file_name"`
	Role      string       `json:"role"`
	Width     *int         `json:"width"`
	Height    *int         `json:"height"`
	Boxes     []Box        `json:"boxes,omitempty"`
	Points    [][2]float64 `json:"points,omitempty"`
	URL       string       `json:"url"`
}

// StepTask is handed to a training node when it claims a prelabel_step task.
type StepTask struct {
	Kind         string          `json:"kind"` // TaskKindStep
	ID           int64           `json:"id"`   // job ID
	StepIndex    int             `json:"step_index"`
	Model        string          `json:"model"`
	Device       string          `json:"device,omitempty"`
	Params       map[string]any  `json:"params"`
	LeaseSeconds int             `json:"lease_seconds"`
	OKImages     []StepTaskImage `json:"ok_images"`
	TargetCount  int             `json:"target_count"`
	Remaining    int             `json:"remaining"`
	ImagesURL    string          `json:"images_url"`
	WeightsURL   string          `json:"weights_url"`
	ProgressURL  string          `json:"progress_url"`
	ResultsURL   string          `json:"results_url"`
	CompleteURL  string          `json:"complete_url"`
	FailURL      string          `json:"fail_url"`
}

// StepTaskImagesPage is a paginated list of remaining target images for a step.
type StepTaskImagesPage struct {
	Items     []StepTaskImage `json:"items"`
	Remaining int             `json:"remaining"`
}

// StepResultItem is one target image's output uploaded by the training node.
type StepResultItem struct {
	ID         int64        `json:"id"` // prelabel_job_images.id
	OK         bool         `json:"ok"`
	Width      int          `json:"width,omitempty"`
	Height     int          `json:"height,omitempty"`
	Boxes      []Box        `json:"boxes"`
	Points     [][2]float64 `json:"points,omitempty"`
	MasksB64   []string     `json:"masks_b64,omitempty"`   // aligned with Boxes for mask-producing models (SAM 2.1/3, YOLOE-26, WeVisOne-VL)
	HeatmapB64 string       `json:"heatmap_b64,omitempty"` // optional PNG heatmap from DINOv2 / Anomalib / MuSc
	MaxScore   *float64     `json:"max_score,omitempty"`
	Error      string       `json:"error,omitempty"`
}

// StepResultsReceipt acknowledges a batch of step results.
type StepResultsReceipt struct {
	LeaseSeconds int `json:"lease_seconds"`
	Accepted     int `json:"accepted"`
	Remaining    int `json:"remaining"`
}

// InvokeTask is handed to a training node when it claims a prelabel_invoke task.
type InvokeTask struct {
	Kind         string          `json:"kind"` // TaskKindInvoke
	ID           int64           `json:"id"`   // invocation ID
	Model        string          `json:"model"`
	Device       string          `json:"device,omitempty"`
	Params       map[string]any  `json:"params"`
	ImageURL     string          `json:"image_url,omitempty"`
	ImageB64     string          `json:"image_b64,omitempty"`
	OKImages     []StepTaskImage `json:"ok_images,omitempty"`
	Boxes        []Box           `json:"boxes,omitempty"`
	Points       [][2]float64    `json:"points,omitempty"`
	WeightsURL   string          `json:"weights_url"`
	LeaseSeconds int             `json:"lease_seconds"`
	CompleteURL  string          `json:"complete_url"`
	FailURL      string          `json:"fail_url"`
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

// ExportTicket is returned when preparing a COCO + masks ZIP download.
type ExportTicket struct {
	URL       string    `json:"url"`
	FileName  string    `json:"file_name"`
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
