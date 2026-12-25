package okpool

import (
	"encoding/json"
	"time"
)

// TaskKindAudit is the TaskSource kind claimed by training nodes for OK pool purification audits.
const TaskKindAudit = "ok_pool_audit"

// Pool item lifecycle states (two-stage curation: staging -> verified / rejected).
const (
	StatusStaging  = "staging"
	StatusVerified = "verified"
	StatusRejected = "rejected"
)

// Item source provenance kinds.
const (
	SourceManualUpload     = "manual_upload"
	SourceDatasetEmpty     = "dataset_empty"
	SourceDatasetSubfolder = "dataset_subfolder"
	SourceReviewP3OK       = "review_p3_ok"
	SourceReviewP2FP       = "review_p2_fp"
	SourceReviewManualOK   = "review_manual_ok"
	SourceUnlabeledScreen  = "unlabeled_screen"
	SourceOther            = "other"
)

// Audit scopes and statuses.
const (
	ScopeStaging  = "staging"
	ScopeVerified = "verified"
	ScopeAll      = "all"

	AuditQueued    = "queued"
	AuditRunning   = "running"
	AuditSucceeded = "succeeded"
	AuditFailed    = "failed"
	AuditCanceled  = "canceled"
)

// Domain extraction modes.
const (
	DomainModeLeafFolder = "leaf_folder"
	DomainModeRegex      = "regex"
	DomainModeManual     = "manual"
	DomainModeFlat       = "flat"
)

// DomainRule configures how rel_path is mapped to a camera/lighting domain_key.
type DomainRule struct {
	Mode          string `json:"mode"`                     // leaf_folder | regex | manual | flat
	Regex         string `json:"regex,omitempty"`          // used when mode == "regex"
	DefaultDomain string `json:"default_domain,omitempty"` // fallback domain name (defaults to "default")
}

// DomainStat summarizes per-domain sample coverage inside one OK pool.
type DomainStat struct {
	DomainKey         string `json:"domain_key"`
	StagingCount      int    `json:"staging_count"`
	VerifiedCount     int    `json:"verified_count"`
	VerifiedKeptCount int    `json:"verified_kept_count"`
	RejectedCount     int    `json:"rejected_count"`
	DedupDroppedCount int    `json:"dedup_dropped_count"`
	BelowMinimum      bool   `json:"below_minimum"`
}

// Pool is a project-scoped OK sample repository.
type Pool struct {
	ID               int64        `json:"id"`
	ProjectID        int64        `json:"project_id"`
	Name             string       `json:"name"`
	Description      string       `json:"description"`
	DomainRule       DomainRule   `json:"domain_rule"`
	MinDomainSamples int          `json:"min_domain_samples"`
	SnapshotSeq      int          `json:"snapshot_seq"`
	StagingCount     int          `json:"staging_count"`
	VerifiedCount    int          `json:"verified_count"`
	RejectedCount    int          `json:"rejected_count"`
	DomainCount      int          `json:"domain_count"`
	BelowMinDomains  int          `json:"below_min_domains"`
	Domains          []DomainStat `json:"domains"`
	LatestAudit      *Audit       `json:"latest_audit,omitempty"`
	LatestSnapshot   *Snapshot    `json:"latest_snapshot,omitempty"`
	CreatedAt        time.Time    `json:"created_at"`
	UpdatedAt        time.Time    `json:"updated_at"`
}

// PoolItem is one zero-copy image reference inside an OK pool.
type PoolItem struct {
	ID             int64           `json:"id"`
	PoolID         int64           `json:"pool_id"`
	DatasetID      int64           `json:"dataset_id"`
	DatasetName    string          `json:"dataset_name"`
	ImageID        int64           `json:"image_id"`
	RelPath        string          `json:"rel_path"`
	FileName       string          `json:"file_name"`
	Width          *int            `json:"width"`
	Height         *int            `json:"height"`
	DomainKey      string          `json:"domain_key"`
	Status         string          `json:"status"`
	SourceKind     string          `json:"source_kind"`
	SourceMeta     json.RawMessage `json:"source_meta"`
	LOOScore       *float64        `json:"loo_score"`
	LOORankPct     *float64        `json:"loo_rank_pct"`
	DedupClusterID string          `json:"dedup_cluster_id"`
	IsDedupKept    bool            `json:"is_dedup_kept"`
	HasHeatmap     bool            `json:"has_heatmap"`
	AuditHeatmap   string          `json:"audit_heatmap,omitempty"`
	Note           string          `json:"note"`
	VerifiedAt     *time.Time      `json:"verified_at,omitempty"`
	CreatedAt      time.Time       `json:"created_at"`
	UpdatedAt      time.Time       `json:"updated_at"`
}

// Audit is an asynchronous dedup + DINO LOO outlier audit run on a pool.
type Audit struct {
	ID            int64           `json:"id"`
	PoolID        int64           `json:"pool_id"`
	Scope         string          `json:"scope"`
	DomainKeys    []string        `json:"domain_keys"`
	Options       json.RawMessage `json:"options"`
	Status        string          `json:"status"`
	Stage         string          `json:"stage"`
	ProgressDone  int             `json:"progress_done"`
	ProgressTotal int             `json:"progress_total"`
	TargetNodeID  *int64          `json:"target_node_id,omitempty"`
	TargetDevice  string          `json:"target_device"`
	NodeID        *int64          `json:"node_id,omitempty"`
	NodeName      string          `json:"node_name,omitempty"`
	Attempts      int             `json:"attempts"`
	Summary       json.RawMessage `json:"summary"`
	Error         string          `json:"error"`
	ErrorDetail   string          `json:"error_detail,omitempty"`
	CreatedAt     time.Time       `json:"created_at"`
	UpdatedAt     time.Time       `json:"updated_at"`
	StartedAt     *time.Time      `json:"started_at,omitempty"`
	FinishedAt    *time.Time      `json:"finished_at,omitempty"`
}

// AuditTask is the payload returned to a claiming compute node.
type AuditTask struct {
	Kind         string          `json:"kind"`
	ID           int64           `json:"id"`
	PoolID       int64           `json:"pool_id"`
	Device       string          `json:"device,omitempty"`
	Options      map[string]any  `json:"options"`
	WeightsURL   string          `json:"weights_url,omitempty"`
	Items        []AuditTaskItem `json:"items"`
	LeaseSeconds int             `json:"lease_seconds"`
	ProgressURL  string          `json:"progress_url"`
	CompleteURL  string          `json:"complete_url"`
	FailURL      string          `json:"fail_url"`
}

// AuditTaskItem describes one image to inspect inside an audit task.
type AuditTaskItem struct {
	ItemID    int64  `json:"item_id"`
	DatasetID int64  `json:"dataset_id"`
	ImageID   int64  `json:"image_id"`
	DomainKey string `json:"domain_key"`
	RelPath   string `json:"rel_path"`
	URL       string `json:"url"`
}

// AuditProgressInput is posted periodically by the trainer to report stage/progress and renew its lease.
type AuditProgressInput struct {
	Stage         string `json:"stage"`
	ProgressDone  int    `json:"progress_done"`
	ProgressTotal int    `json:"progress_total"`
}

// AuditCompleteItem carries per-item dedup + LOO metrics (and optional Top-K heatmap JPEG) from the trainer.
type AuditCompleteItem struct {
	ItemID         int64    `json:"item_id"`
	DomainKey      string   `json:"domain_key"`
	LOOScore       *float64 `json:"loo_score"`
	LOORankPct     *float64 `json:"loo_rank_pct"`
	DedupClusterID string   `json:"dedup_cluster_id"`
	IsDedupKept    bool     `json:"is_dedup_kept"`
	HeatmapB64     string   `json:"heatmap_b64,omitempty"`
	Error          string   `json:"error,omitempty"`
}

// AuditCompleteInput finishes an audit task and writes all computed metrics to ok_pool_items.
type AuditCompleteInput struct {
	Items   []AuditCompleteItem `json:"items"`
	Summary map[string]any      `json:"summary"`
}

// AuditFailInput fails an audit task.
type AuditFailInput struct {
	Error     string `json:"error"`
	Detail    string `json:"detail"`
	Retryable bool   `json:"retryable"`
}

// Snapshot is an immutable ok-v1/v2 frozen version of verified OK samples.
type Snapshot struct {
	ID           int64          `json:"id"`
	PoolID       int64          `json:"pool_id"`
	ProjectID    int64          `json:"project_id"`
	Version      int            `json:"version"`
	Description  string         `json:"description"`
	ImageCount   int            `json:"image_count"`
	DomainCounts map[string]int `json:"domain_counts"`
	ManifestHash string         `json:"manifest_hash"`
	CreatedAt    time.Time      `json:"created_at"`
}

// DomainDiff records image count deltas for one domain between two snapshots.
type DomainDiff struct {
	Added     int `json:"added"`
	Removed   int `json:"removed"`
	Unchanged int `json:"unchanged"`
}

// SnapshotDiff compares two snapshots of the same OK pool.
type SnapshotDiff struct {
	BaseSnapshotID   int64                 `json:"base_snapshot_id"`
	BaseVersion      int                   `json:"base_version"`
	TargetSnapshotID int64                 `json:"target_snapshot_id"`
	TargetVersion    int                   `json:"target_version"`
	AddedCount       int                   `json:"added_count"`
	RemovedCount     int                   `json:"removed_count"`
	UnchangedCount   int                   `json:"unchanged_count"`
	PerDomain        map[string]DomainDiff `json:"per_domain"`
}

// ---- Inputs & Import Summaries ----

type CreatePoolInput struct {
	Name             string      `json:"name"`
	Description      string      `json:"description"`
	DomainRule       *DomainRule `json:"domain_rule,omitempty"`
	MinDomainSamples *int        `json:"min_domain_samples,omitempty"`
}

type UpdatePoolInput struct {
	Name             *string     `json:"name,omitempty"`
	Description      *string     `json:"description,omitempty"`
	DomainRule       *DomainRule `json:"domain_rule,omitempty"`
	MinDomainSamples *int        `json:"min_domain_samples,omitempty"`
	RecomputeDomains bool        `json:"recompute_domains,omitempty"`
}

type ListItemsQuery struct {
	Status        string
	DomainKey     string
	Search        string
	Sort          string // "loo_desc" (default) | "loo_asc" | "newest"
	OnlyDedupKept bool
	Page          int
	PageSize      int
}

type ListItemsResult struct {
	Items    []PoolItem `json:"items"`
	Total    int        `json:"total"`
	Page     int        `json:"page"`
	PageSize int        `json:"page_size"`
}

type ImportDatasetInput struct {
	DatasetID          int64   `json:"dataset_id"`
	AnnotationState    string  `json:"annotation_state"` // "empty" | "none" | "all"
	PathPrefix         string  `json:"path_prefix"`
	LeafFolder         string  `json:"leaf_folder"`
	ImageIDs           []int64 `json:"image_ids"`
	TargetStatus       string  `json:"target_status"` // "verified" | "staging"
	SourceKindOverride string  `json:"source_kind_override,omitempty"`
	DomainOverride     string  `json:"domain_override"`
	MaxPerDomain       int     `json:"max_per_domain"`
}

// UploadDatasetRef identifies the project's dedicated dataset used for directly uploaded pure OK images.
type UploadDatasetRef struct {
	DatasetID   int64  `json:"dataset_id"`
	DatasetName string `json:"dataset_name"`
	Created     bool   `json:"created"`
}

type ImportReviewInput struct {
	ReviewIDs       []int64  `json:"review_ids"`
	IncludeManualOK bool     `json:"include_manual_ok"`
	Consensus       string   `json:"consensus"`      // "intersection" | "union" (AI triage buckets only)
	TriageBuckets   []string `json:"triage_buckets"` // e.g. ["p3_ok", "p2_yolo_fp"]
	TargetStatus    string   `json:"target_status"`  // defaults to "verified" for manual-only, else "staging"
	DomainOverride  string   `json:"domain_override"`
	MaxPerDomain    int      `json:"max_per_domain"` // AI triage buckets only
}

type ImportResult struct {
	Imported         int            `json:"imported"`
	PromotedExisting int            `json:"promoted_existing"`
	SkippedExisting  int            `json:"skipped_existing"`
	Matched          int            `json:"matched"`
	TargetStatus     string         `json:"target_status"`
	DomainCounts     map[string]int `json:"domain_counts"`
}

type BatchActionInput struct {
	ItemIDs   []int64 `json:"item_ids"`
	Action    string  `json:"action"` // "promote" | "reject" | "stage" | "delete" | "set_domain"
	DomainKey string  `json:"domain_key,omitempty"`
	Note      string  `json:"note,omitempty"`
}

type BatchActionResult struct {
	Affected int `json:"affected"`
}

type PromoteSafeInput struct {
	DomainKey         string   `json:"domain_key,omitempty"`
	MaxLOOScore       *float64 `json:"max_loo_score,omitempty"`
	MaxLOORankPct     *float64 `json:"max_loo_rank_pct,omitempty"` // e.g. 90 => promote bottom 90%, leave top 10% for manual check
	ExcludeDuplicates bool     `json:"exclude_duplicates"`
}

type PromoteSafeResult struct {
	Promoted int `json:"promoted"`
}

type CreateAuditInput struct {
	Scope             string   `json:"scope"` // staging | verified | all
	DomainKeys        []string `json:"domain_keys"`
	Backbone          string   `json:"backbone"`    // dinov3_vits16 | dinov3_vitb16 | dinov2_vits14 | dinov2_vitb14
	ResizeMode        string   `json:"resize_mode"` // letterbox | stretch
	ImageSize         int      `json:"image_size"`
	DedupSimThreshold float64  `json:"dedup_sim_threshold"`
	KNNK              int      `json:"knn_k"`
	MaxMemoryTokens   int      `json:"max_memory_tokens"`
	TopKHeatmaps      *int     `json:"top_k_heatmaps,omitempty"`
	TargetNodeID      *int64   `json:"target_node_id,omitempty"`
	TargetDevice      string   `json:"target_device"`
}

type CreateSnapshotInput struct {
	Description       string   `json:"description"`
	IncludeDuplicates bool     `json:"include_duplicates"`
	DomainKeys        []string `json:"domain_keys"`
}

// ImportSourceDataset summarizes one project dataset as an OK import candidate.
type ImportSourceDataset struct {
	ID             int64        `json:"id"`
	Name           string       `json:"name"`
	ImageCount     int          `json:"image_count"`
	EmptyCount     int          `json:"empty_count"`
	AnnotatedCount int          `json:"annotated_count"`
	NoneCount      int          `json:"none_count"`
	LeafFolders    []FolderInfo `json:"leaf_folders"`
}

type FolderInfo struct {
	Name       string `json:"name"`
	Total      int    `json:"total"`
	EmptyCount int    `json:"empty_count"`
}

// ImportSourceReview summarizes one ready review (manual OK count + triage bucket counts) as an OK import candidate.
type ImportSourceReview struct {
	ID            int64     `json:"id"`
	Name          string    `json:"name"`
	SourceKind    string    `json:"source_kind"`
	TotalCount    int       `json:"total_count"`
	ManualOKCount int       `json:"manual_ok_count"`
	P3OKCount     int       `json:"p3_ok_count"`
	P2FPCount     int       `json:"p2_yolo_fp_count"`
	CreatedAt     time.Time `json:"created_at"`
}

type ImportSources struct {
	Datasets []ImportSourceDataset `json:"datasets"`
	Reviews  []ImportSourceReview  `json:"reviews"`
}
