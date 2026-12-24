// Package pipeline manages visual node-based AI workflow templates (AI 流水线模板),
// including node I/O catalogs, DAG validation, prelabel compilation, built-in
// starter templates, and JSON import/export.
package pipeline

import (
	"errors"
	"fmt"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

// Domain sentinel errors mapped to HTTP statuses in internal/httpapi.
var (
	ErrNotFound  = errors.New("not found")
	ErrInvalid   = errors.New("invalid")
	ErrConflict  = errors.New("conflict")
	ErrForbidden = errors.New("forbidden")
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

// Node types supported in AI pipeline templates.
const (
	NodeStart          = "start"
	NodeEnd            = "end"
	NodeDINOv2         = prelabel.ModelDINOv2
	NodeDINOv3         = prelabel.ModelDINOv3
	NodeAnomalib       = prelabel.ModelAnomalib
	NodeMuSc           = prelabel.ModelMuSc
	NodeLLMDet         = prelabel.ModelLLMDet
	NodeGroundingDINO  = prelabel.ModelGroundingDINO
	NodeYOLOE26        = prelabel.ModelYOLOE26
	NodeWeVisOne       = prelabel.ModelWeVisOne
	NodeLocateAnything = prelabel.ModelLocateAnything
	NodeSAM2           = prelabel.ModelSAM2
	NodeSAM3           = prelabel.ModelSAM3
	NodeVLM            = prelabel.ModelVLM
	NodeOpenCV         = prelabel.ModelOpenCV
	NodeYOLO           = prelabel.ModelYOLO
	NodeDomainGroup    = prelabel.ModelDomainGroup
	NodeBoxFilter      = "box_filter"
	NodeResultMerge    = "result_merge"
	NodeIfElse         = prelabel.ModelIfElse
)

// Node categories for palette grouping.
const (
	NodeCategoryIO      = "io"
	NodeCategoryAI      = "ai_model"
	NodeCategoryRepo    = "repo_model"
	NodeCategoryControl = "control"
)

// Typed port / variable data types.
const (
	PortImage     = "image"
	PortImageList = "image_list"
	PortBoxes     = "boxes"
	PortMasks     = "masks"
	PortHeatmap   = "heatmap"
	PortPoints    = "points"
	PortVerdict   = "verdict"
	PortNumber    = "number"
	PortText      = "text"
	PortBoolean   = "boolean"
)

// Template categories.
const (
	CategoryLocal  = "local"
	CategoryVLM    = "vlm"
	CategoryDAG    = "dag"
	CategoryCustom = "custom"
)

// Input binding modes.
const (
	BindRef    = "ref"
	BindStatic = "static"
	BindNone   = "none"
)

// Edge handles.
const (
	HandleOut   = "out"
	HandleIn    = "in"
	HandleTrue  = "true"
	HandleFalse = "false"
)

// PortSpec defines one typed input or output slot in the node catalog.
type PortSpec struct {
	Key            string `json:"key"`
	Label          string `json:"label"`
	Type           string `json:"type"`
	Required       bool   `json:"required,omitempty"`
	DefaultEnabled bool   `json:"default_enabled,omitempty"`
	Description    string `json:"description,omitempty"`
}

// NodeSpec describes one of the 17 supported pipeline node types.
type NodeSpec struct {
	Type                 string         `json:"type"`
	Name                 string         `json:"name"`
	ShortName            string         `json:"short_name"`
	Category             string         `json:"category"`
	Description          string         `json:"description"`
	AccentColor          string         `json:"accent_color"`
	IsPrelabelModel      bool           `json:"is_prelabel_model,omitempty"`
	IsLocalModel         bool           `json:"is_local_model,omitempty"`
	CommercialRestricted bool           `json:"commercial_restricted,omitempty"`
	LicenseWarning       string         `json:"license_warning,omitempty"`
	Inputs               []PortSpec     `json:"inputs"`
	Outputs              []PortSpec     `json:"outputs"`
	OutputHandles        []string       `json:"output_handles"`
	AcceptsMultiInputs   bool           `json:"accepts_multi_inputs,omitempty"`
	MultiInputPrefix     string         `json:"multi_input_prefix,omitempty"`
	MultiInputType       string         `json:"multi_input_type,omitempty"`
	MinMultiInputs       int            `json:"min_multi_inputs,omitempty"`
	DefaultParams        map[string]any `json:"default_params"`
}

// Position stores 2D canvas coordinates of a node.
type Position struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// InputBinding defines how one node input slot receives its value.
type InputBinding struct {
	Mode         string `json:"mode"` // ref, static, none
	SourceNodeID string `json:"source_node_id,omitempty"`
	SourceOutput string `json:"source_output,omitempty"`
	StaticValue  any    `json:"static_value,omitempty"`
}

// NodeOutputField represents an output variable declared on a node
// (including toggleable built-in outputs, Start custom inputs, and End outputs).
type NodeOutputField struct {
	Key         string `json:"key"`
	Label       string `json:"label"`
	Type        string `json:"type"`
	Enabled     bool   `json:"enabled"`
	Builtin     bool   `json:"builtin,omitempty"`
	Required    bool   `json:"required,omitempty"`
	Description string `json:"description,omitempty"`
}

// NodeBinding stores optional runtime resource pins on a model node.
type NodeBinding struct {
	Mode               string `json:"mode,omitempty"` // auto, service, node, vlm_preset, warehouse_model
	ServiceID          *int64 `json:"service_id,omitempty"`
	NodeID             *int64 `json:"node_id,omitempty"`
	Device             string `json:"device,omitempty"`
	VLMPresetID        *int64 `json:"vlm_preset_id,omitempty"`
	WarehouseModelID   *int64 `json:"warehouse_model_id,omitempty"`
	WarehouseProjectID *int64 `json:"warehouse_project_id,omitempty"`
	WarehouseModelName string `json:"warehouse_model_name,omitempty"`
	WarehouseModelTask string `json:"warehouse_model_task,omitempty"`
}

// Node is one node instance on the pipeline canvas.
type Node struct {
	ID          string                  `json:"id"`
	Type        string                  `json:"type"`
	Title       string                  `json:"title"`
	Description string                  `json:"description,omitempty"`
	Position    Position                `json:"position"`
	Inputs      map[string]InputBinding `json:"inputs"`
	Outputs     []NodeOutputField       `json:"outputs"`
	Params      map[string]any          `json:"params"`
	Binding     NodeBinding             `json:"binding,omitempty"`
}

// Edge connects an upstream node output handle to a downstream node input handle.
type Edge struct {
	ID           string `json:"id"`
	Source       string `json:"source"`
	SourceHandle string `json:"source_handle"` // out, true, false
	Target       string `json:"target"`
	TargetHandle string `json:"target_handle"` // in
}

// Graph is the serialized DAG representation stored in ai_pipeline_templates.graph.
type Graph struct {
	Version int    `json:"version"`
	Nodes   []Node `json:"nodes"`
	Edges   []Edge `json:"edges"`
}

// ValidationIssue is one error or warning produced by graph validation.
type ValidationIssue struct {
	Severity string `json:"severity"` // error, warning
	Code     string `json:"code"`
	NodeID   string `json:"node_id,omitempty"`
	EdgeID   string `json:"edge_id,omitempty"`
	PortKey  string `json:"port_key,omitempty"`
	Message  string `json:"message"`
}

// PrelabelCompilation holds the compiled linear prelabel steps when a pipeline
// template is directly compatible with batch pre-annotation.
type PrelabelCompilation struct {
	Compatible        bool                    `json:"compatible"`
	Reasons           []string                `json:"reasons"`
	Steps             []prelabel.PipelineStep `json:"steps"`
	NeedsOKSamples    bool                    `json:"needs_ok_samples"`
	UsesVLM           bool                    `json:"uses_vlm"`
	ProducesHeatmaps  bool                    `json:"produces_heatmaps"`
	ProducesMasks     bool                    `json:"produces_masks"`
	NeedsInputBoxes   bool                    `json:"needs_input_boxes"`
	SuggestedBoxSrc   string                  `json:"suggested_box_source,omitempty"`
	DefaultTargetNode *int64                  `json:"default_target_node_id,omitempty"`
	DefaultDevice     string                  `json:"default_device,omitempty"`
}

// ValidationResult summarizes graph validity and prelabel compatibility.
type ValidationResult struct {
	Valid              bool                `json:"valid"`
	Errors             []ValidationIssue   `json:"errors"`
	Warnings           []ValidationIssue   `json:"warnings"`
	TopologicalOrder   []string            `json:"topological_order"`
	PrelabelCompatible bool                `json:"prelabel_compatible"`
	Prelabel           PrelabelCompilation `json:"prelabel"`
}

// Template is a persisted AI pipeline template returned by the API.
type Template struct {
	ID                 int64            `json:"id"`
	Name               string           `json:"name"`
	Description        string           `json:"description"`
	Category           string           `json:"category"`
	Tags               []string         `json:"tags"`
	Graph              Graph            `json:"graph"`
	IsBuiltin          bool             `json:"is_builtin"`
	BuiltinKey         string           `json:"builtin_key,omitempty"`
	NodeCount          int              `json:"node_count"`
	IsValid            bool             `json:"is_valid"`
	PrelabelCompatible bool             `json:"prelabel_compatible"`
	ModelKeys          []string         `json:"model_keys"`
	Validation         ValidationResult `json:"validation"`
	CreatedAt          time.Time        `json:"created_at"`
	UpdatedAt          time.Time        `json:"updated_at"`
}

// ListTemplatesQuery filters templates in ListTemplates.
type ListTemplatesQuery struct {
	Search         string
	Category       string
	CompatibleOnly bool
	ValidOnly      bool
}

// CreateTemplateInput creates a new custom pipeline template.
type CreateTemplateInput struct {
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Category    string   `json:"category"`
	Tags        []string `json:"tags"`
	Graph       Graph    `json:"graph"`
}

// UpdateTemplateInput partially updates a custom pipeline template.
type UpdateTemplateInput struct {
	Name        *string   `json:"name,omitempty"`
	Description *string   `json:"description,omitempty"`
	Category    *string   `json:"category,omitempty"`
	Tags        *[]string `json:"tags,omitempty"`
	Graph       *Graph    `json:"graph,omitempty"`
}

// CloneTemplateInput optionally overrides name/description when duplicating a template.
type CloneTemplateInput struct {
	Name        string `json:"name,omitempty"`
	Description string `json:"description,omitempty"`
}

// ExportPayload is the versioned JSON envelope used for template export & import.
type ExportPayload struct {
	Format      string    `json:"format"`
	Version     int       `json:"version"`
	ExportedAt  time.Time `json:"exported_at"`
	Name        string    `json:"name"`
	Description string    `json:"description"`
	Category    string    `json:"category"`
	Tags        []string  `json:"tags"`
	Graph       Graph     `json:"graph"`
}

// ImportTemplateInput imports a template JSON envelope (optionally overriding name).
type ImportTemplateInput struct {
	Format      string   `json:"format,omitempty"`
	Version     int      `json:"version,omitempty"`
	Name        string   `json:"name,omitempty"`
	Description string   `json:"description,omitempty"`
	Category    string   `json:"category,omitempty"`
	Tags        []string `json:"tags,omitempty"`
	Graph       Graph    `json:"graph"`
}

// PortTypeMeta describes one port data type for UI rendering.
type PortTypeMeta struct {
	Type  string `json:"type"`
	Label string `json:"label"`
	Color string `json:"color"`
}

// NodeCatalogResponse is returned by GET /api/v1/pipelines/node-catalog.
type NodeCatalogResponse struct {
	Nodes     []NodeSpec     `json:"nodes"`
	PortTypes []PortTypeMeta `json:"port_types"`
}
