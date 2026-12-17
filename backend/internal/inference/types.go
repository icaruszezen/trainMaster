package inference

import (
	"errors"
	"fmt"
	"time"
)

// Error kinds returned by Service and mapped to HTTP status codes in httpapi.
var (
	ErrNotFound    = errors.New("not found")
	ErrInvalid     = errors.New("invalid")
	ErrBadRequest  = errors.New("bad request")
	ErrConflict    = errors.New("conflict")
	ErrUnavailable = errors.New("unavailable")
	ErrTimeout     = errors.New("timeout")
	ErrTooLarge    = errors.New("too large")
)

// Error carries a classified Kind and a user-facing Chinese message.
type Error struct {
	Kind    error
	Message string
	Detail  string
}

func (e *Error) Error() string { return e.Message }
func (e *Error) Unwrap() error { return e.Kind }

func newError(kind error, format string, args ...any) *Error {
	return &Error{Kind: kind, Message: fmt.Sprintf(format, args...)}
}

// Bounds and defaults shared by Predict and AgentPoll.
const (
	MaxImageBytes      = 50 << 20 // 50 MiB
	MaxClaimWait       = 30 * time.Second
	DefaultConfFloor   = 0.01
	DefaultIoU         = 0.7
	DefaultMaxDet      = 300
	MinConf            = 0.001
	MaxConf            = 1.0
	MinIoU             = 0.1
	MaxIoU             = 0.95
	MinMaxDet          = 1
	MaxMaxDet          = 1000
	MinImgSize         = 32
	MaxImgSize         = 4096
	ImgSizeStride      = 32
	PredictTimeout     = 180 * time.Second
	UnloadTimeout      = 15 * time.Second
	WorkerActiveTTL    = 60 * time.Second
	MaxQueuedPerNode   = 64
	PostprocessAuto    = "auto"
	PostprocessNMS     = "nms"
	PostprocessEnd2End = "end2end"
)

// PredictInput is the normalized request from the browser to run single-image inference.
type PredictInput struct {
	ModelID     int64
	ImageBytes  []byte
	FileName    string
	ContentType string
	Conf        *float64 // nil → DefaultConfFloor (0.01)
	IoU         *float64 // nil → DefaultIoU (0.7)
	ImgSize     []int    // nil → model training size; 1 → square; 2 → [h, w]
	MaxDet      *int     // nil → DefaultMaxDet (300)
	Postprocess string   // "", "auto", "nms", "end2end"
	NodeID      int64    // 0 → auto
	Device      string   // "", "auto", "cpu", "cuda:0", "0"
}

// PredictResponse is the JSON returned to the browser for a single-image inference.
type PredictResponse struct {
	RequestID       string           `json:"request_id"`
	ModelID         int64            `json:"model_id"`
	Task            string           `json:"task"`
	NodeID          int64            `json:"node_id"`
	NodeName        string           `json:"node_name"`
	Device          string           `json:"device"`
	DeviceName      string           `json:"device_name"`
	ColdStart       bool             `json:"cold_start"`
	UsedEnd2End     bool             `json:"used_end2end"`
	ImgSize         [2]int           `json:"imgsz"`
	ConfFloor       float64          `json:"conf_floor"`
	IoU             float64          `json:"iou"`
	MaxDet          int              `json:"max_det"`
	Width           int              `json:"width"`
	Height          int              `json:"height"`
	ClassNames      []string         `json:"class_names"`
	Detections      []Detection      `json:"detections"`
	Classifications []Classification `json:"classifications"`
	Speed           SpeedMetrics     `json:"speed"`
	Truncated       bool             `json:"truncated"`
}

// Detection represents one predicted object (detect / segment / obb / pose).
type Detection struct {
	ClassID    int            `json:"class_id"`
	Label      string         `json:"label"`
	Confidence float64        `json:"confidence"`
	BBox       [4]float64     `json:"bbox"`                // [x1, y1, x2, y2] in pixel coordinates
	OBB        [][2]float64   `json:"obb,omitempty"`       // 4 corner points [[x,y], ...] for obb
	Angle      *float64       `json:"angle,omitempty"`     // rotation angle (radians) for obb
	Polygons   [][][2]float64 `json:"polygons,omitempty"`  // contour polygons in pixel coordinates for segment
	Keypoints  [][3]float64   `json:"keypoints,omitempty"` // [[x, y, conf], ...] for pose
}

// Classification represents one class probability entry for classify models.
type Classification struct {
	ClassID    int     `json:"class_id"`
	Label      string  `json:"label"`
	Confidence float64 `json:"confidence"`
}

// SpeedMetrics reports per-stage inference latency in milliseconds.
type SpeedMetrics struct {
	PreprocessMS  float64 `json:"preprocess_ms"`
	InferenceMS   float64 `json:"inference_ms"`
	PostprocessMS float64 `json:"postprocess_ms"`
	TotalMS       float64 `json:"total_ms"`
	ModelLoadMS   float64 `json:"model_load_ms"`
}

// WorkersResponse lists online compute nodes and their interactive inference worker states.
type WorkersResponse struct {
	WorkersOnline int          `json:"workers_online"`
	Nodes         []WorkerNode `json:"nodes"`
}

// WorkerNode merges compute node hardware/metrics with live InferenceWorker state.
type WorkerNode struct {
	ID             int64           `json:"id"`
	Name           string          `json:"name"`
	Online         bool            `json:"online"`
	InferenceReady bool            `json:"inference_ready"`
	Busy           bool            `json:"busy"`
	QueueDepth     int             `json:"queue_depth"`
	GPUs           []WorkerGPU     `json:"gpus"`
	WarmModel      *WarmModelState `json:"warm_model"`
}

// WorkerGPU describes one GPU on a compute node with live memory/utilization metrics.
type WorkerGPU struct {
	Index              int      `json:"index"`
	Name               string   `json:"name"`
	MemoryTotalBytes   *int64   `json:"memory_total_bytes"`
	MemoryUsedBytes    *int64   `json:"memory_used_bytes"`
	MemoryFreeBytes    *int64   `json:"memory_free_bytes"`
	UtilizationPercent *float64 `json:"utilization_percent"`
}

// WarmModelState describes the model currently warm-loaded on a trainer's InferenceWorker.
type WarmModelState struct {
	State                string     `json:"state"` // "idle", "loading", "ready"
	ModelID              int64      `json:"model_id"`
	ModelTitle           string     `json:"model_title"`
	Task                 string     `json:"task"`
	Device               string     `json:"device"`
	DeviceName           string     `json:"device_name"`
	LoadedAt             *time.Time `json:"loaded_at"`
	LastUsedAt           *time.Time `json:"last_used_at"`
	IdleTTLSeconds       int        `json:"idle_ttl_seconds"`
	IdleRemainingSeconds int        `json:"idle_remaining_seconds"`
}

// UnloadResponse lists nodes whose warm inference model was unloaded.
type UnloadResponse struct {
	UnloadedNodes []int64 `json:"unloaded_nodes"`
}

// ---- Trainer Agent Protocol Types ----

const (
	CommandKindInfer  = "infer"
	CommandKindUnload = "unload"
)

// AgentCapabilities describes whether the trainer node has torch + ultralytics available.
type AgentCapabilities struct {
	Torch       bool `json:"torch"`
	Ultralytics bool `json:"ultralytics"`
}

// AgentWarmState is reported by the trainer on each poll and result callback.
type AgentWarmState struct {
	State          string     `json:"state"` // "idle", "loading", "ready"
	ModelID        int64      `json:"model_id"`
	SHA256         string     `json:"sha256"`
	Task           string     `json:"task"`
	Device         string     `json:"device"`
	DeviceName     string     `json:"device_name"`
	LoadedAt       *time.Time `json:"loaded_at"`
	LastUsedAt     *time.Time `json:"last_used_at"`
	IdleTTLSeconds int        `json:"idle_ttl_seconds"`
}

// AgentPollInput is sent by the trainer to POST /api/v1/compute/agent/inference/poll.
type AgentPollInput struct {
	NodeKey      string            `json:"node_key"`
	WaitSeconds  float64           `json:"wait_seconds"`
	Capabilities AgentCapabilities `json:"capabilities"`
	Busy         bool              `json:"busy"`
	WarmState    *AgentWarmState   `json:"warm_state"`
}

// AgentPollResponse is returned from POST /api/v1/compute/agent/inference/poll.
type AgentPollResponse struct {
	Command *AgentCommand `json:"command"`
}

// AgentCommand is handed to the trainer when an inference or unload request is ready.
type AgentCommand struct {
	Kind      string               `json:"kind"` // "infer" | "unload"
	RequestID string               `json:"request_id"`
	Model     *AgentCommandModel   `json:"model,omitempty"`
	Options   *AgentCommandOptions `json:"options,omitempty"`
	ImageURL  string               `json:"image_url,omitempty"`
	ResultURL string               `json:"result_url"`
}

// AgentCommandModel carries the weights metadata for the trainer to cache/verify.
type AgentCommandModel struct {
	ID          int64  `json:"id"`
	ProjectID   int64  `json:"project_id"`
	Version     int    `json:"version"`
	YOLOVersion string `json:"yolo_version"`
	Task        string `json:"task"`
	FileName    string `json:"file_name"`
	SizeBytes   int64  `json:"size_bytes"`
	SHA256      string `json:"sha256"`
	DownloadURL string `json:"download_url"`
}

// AgentCommandOptions carries the normalized inference options sent to the trainer.
type AgentCommandOptions struct {
	Conf        float64 `json:"conf"`
	IoU         float64 `json:"iou"`
	ImgSize     [2]int  `json:"imgsz"`
	MaxDet      int     `json:"max_det"`
	Postprocess string  `json:"postprocess"` // "auto", "nms", "end2end"
	Device      string  `json:"device"`      // "auto", "cpu", "cuda:0", ...
}

// AgentResultInput is posted by the trainer to POST /api/v1/compute/agent/inference/requests/{id}/result.
type AgentResultInput struct {
	OK        bool                `json:"ok"`
	Error     string              `json:"error,omitempty"`
	Detail    string              `json:"detail,omitempty"`
	Result    *AgentPredictResult `json:"result,omitempty"`
	WarmState *AgentWarmState     `json:"warm_state,omitempty"`
}

// AgentPredictResult is the inference payload returned by the trainer runner.
type AgentPredictResult struct {
	Task            string           `json:"task"`
	Device          string           `json:"device"`
	DeviceName      string           `json:"device_name"`
	ColdStart       bool             `json:"cold_start"`
	UsedEnd2End     bool             `json:"used_end2end"`
	ImgSize         [2]int           `json:"imgsz"`
	Width           int              `json:"width"`
	Height          int              `json:"height"`
	ClassNames      []string         `json:"class_names"`
	Detections      []Detection      `json:"detections"`
	Classifications []Classification `json:"classifications"`
	Speed           SpeedMetrics     `json:"speed"`
	Truncated       bool             `json:"truncated"`
}
