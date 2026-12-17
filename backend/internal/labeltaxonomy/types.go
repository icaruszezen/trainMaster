package labeltaxonomy

import "time"

// Domain constants shared with the frontend (frontend/src/features/labels/).
const (
	KindGroup = "group"
	KindClass = "class"

	MaxNodes            = 1000
	MaxDepth            = 4
	MaxAliasesPerNode   = 50
	MaxTaxonomyNameRune = 64
	MaxGroupNameRune    = 100
	MaxDisplayNameRune  = 80
	MaxDescriptionRune  = 800
	MaxTipsRune         = 800
	MaxTaxDescRune      = 500
	ExportSchemaVersion = 1
)

// ValidHotkeys lists all 20 conflict-free class hotkey slots in display order.
var ValidHotkeys = []string{
	"1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
	"Shift+1", "Shift+2", "Shift+3", "Shift+4", "Shift+5",
	"Shift+6", "Shift+7", "Shift+8", "Shift+9", "Shift+0",
}

// Taxonomy is the summary representation of one reusable label taxonomy.
type Taxonomy struct {
	ID                 int64     `json:"id"`
	Name               string    `json:"name"`
	Description        string    `json:"description"`
	StrictMode         bool      `json:"strict_mode"`
	ClassCount         int       `json:"class_count"`
	ActiveClassCount   int       `json:"active_class_count"`
	ArchivedClassCount int       `json:"archived_class_count"`
	GroupCount         int       `json:"group_count"`
	AliasCount         int       `json:"alias_count"`
	HotkeyCount        int       `json:"hotkey_count"`
	BoundProjectCount  int       `json:"bound_project_count"`
	CreatedAt          time.Time `json:"created_at"`
	UpdatedAt          time.Time `json:"updated_at"`
}

// ProjectRef identifies a live project bound to a label taxonomy.
type ProjectRef struct {
	ID         int64    `json:"id"`
	Name       string   `json:"name"`
	ClassCount int      `json:"class_count"`
	ClassNames []string `json:"class_names"`
}

// Node is one item (pure folder group or selectable defect class) in a taxonomy tree.
type Node struct {
	ID                 int64     `json:"id"`
	TaxonomyID         int64     `json:"taxonomy_id"`
	ParentID           *int64    `json:"parent_id"`
	Kind               string    `json:"kind"` // group | class
	Name               string    `json:"name"`
	DisplayName        string    `json:"display_name"`
	Color              string    `json:"color"`
	Hotkey             string    `json:"hotkey"`
	Aliases            []string  `json:"aliases"`
	Description        string    `json:"description"`
	DistinguishingTips string    `json:"distinguishing_tips"`
	Archived           bool      `json:"archived"`
	SortOrder          int       `json:"sort_order"`
	Depth              int       `json:"depth"`      // 1..MaxDepth
	GroupPath          []string  `json:"group_path"` // ancestor labels from root to immediate parent
	CreatedAt          time.Time `json:"created_at"`
	UpdatedAt          time.Time `json:"updated_at"`
}

// TaxonomyDetail is the complete taxonomy payload with ordered tree nodes,
// optimistic concurrency version, and currently bound projects.
type TaxonomyDetail struct {
	Taxonomy
	Version       string       `json:"version"`
	Nodes         []Node       `json:"nodes"`
	BoundProjects []ProjectRef `json:"bound_projects"`
}

// CreateInput creates a new empty (or seeded) label taxonomy.
type CreateInput struct {
	Name        string             `json:"name"`
	Description string             `json:"description"`
	StrictMode  bool               `json:"strict_mode"`
	Nodes       []ReplaceNodeInput `json:"nodes,omitempty"`
}

// UpdateInput updates taxonomy-level metadata.
type UpdateInput struct {
	Name        *string `json:"name,omitempty"`
	Description *string `json:"description,omitempty"`
	StrictMode  *bool   `json:"strict_mode,omitempty"`
	BaseVersion *string `json:"base_version,omitempty"`
}

// CreateNodeInput appends one group or class node to a taxonomy.
type CreateNodeInput struct {
	ParentID           *int64   `json:"parent_id,omitempty"`
	Kind               string   `json:"kind"`
	Name               string   `json:"name"`
	DisplayName        string   `json:"display_name,omitempty"`
	Color              string   `json:"color,omitempty"`
	Hotkey             string   `json:"hotkey,omitempty"`
	Aliases            []string `json:"aliases,omitempty"`
	Description        string   `json:"description,omitempty"`
	DistinguishingTips string   `json:"distinguishing_tips,omitempty"`
	Archived           bool     `json:"archived,omitempty"`
	SortOrder          *int     `json:"sort_order,omitempty"`
	BaseVersion        *string  `json:"base_version,omitempty"`
}

// UpdateNodeInput patches one existing node in a taxonomy.
type UpdateNodeInput struct {
	ParentIDSet        bool      `json:"-"`
	ParentID           *int64    `json:"parent_id,omitempty"`
	Kind               *string   `json:"kind,omitempty"`
	Name               *string   `json:"name,omitempty"`
	DisplayName        *string   `json:"display_name,omitempty"`
	Color              *string   `json:"color,omitempty"`
	Hotkey             *string   `json:"hotkey,omitempty"`
	Aliases            *[]string `json:"aliases,omitempty"`
	Description        *string   `json:"description,omitempty"`
	DistinguishingTips *string   `json:"distinguishing_tips,omitempty"`
	Archived           *bool     `json:"archived,omitempty"`
	SortOrder          *int      `json:"sort_order,omitempty"`
	BaseVersion        *string   `json:"base_version,omitempty"`
}

// ReplaceNodeInput represents one node in a full-tree save / reorder / import.
// Key and ParentKey identify nodes within the request payload (e.g. stringified
// existing ID or client-generated temp key).
type ReplaceNodeInput struct {
	ID                 *int64   `json:"id,omitempty"`
	Key                string   `json:"key,omitempty"`
	ParentID           *int64   `json:"parent_id,omitempty"`
	ParentKey          string   `json:"parent_key,omitempty"`
	Kind               string   `json:"kind"`
	Name               string   `json:"name"`
	DisplayName        string   `json:"display_name,omitempty"`
	Color              string   `json:"color,omitempty"`
	Hotkey             string   `json:"hotkey,omitempty"`
	Aliases            []string `json:"aliases,omitempty"`
	Description        string   `json:"description,omitempty"`
	DistinguishingTips string   `json:"distinguishing_tips,omitempty"`
	Archived           bool     `json:"archived,omitempty"`
	SortOrder          int      `json:"sort_order,omitempty"`
}

// ExportNode is the portable nested tree format used in JSON export/import.
type ExportNode struct {
	Kind               string       `json:"kind"`
	Name               string       `json:"name"`
	DisplayName        string       `json:"display_name,omitempty"`
	Color              string       `json:"color,omitempty"`
	Hotkey             string       `json:"hotkey,omitempty"`
	Aliases            []string     `json:"aliases,omitempty"`
	Description        string       `json:"description,omitempty"`
	DistinguishingTips string       `json:"distinguishing_tips,omitempty"`
	Archived           bool         `json:"archived,omitempty"`
	Children           []ExportNode `json:"children,omitempty"`
}

// ExportPayload is the portable JSON file structure for a label taxonomy.
type ExportPayload struct {
	SchemaVersion int          `json:"schema_version"`
	Name          string       `json:"name"`
	Description   string       `json:"description,omitempty"`
	StrictMode    bool         `json:"strict_mode,omitempty"`
	Nodes         []ExportNode `json:"nodes"`
}

// ExtractFromProjectInput creates a taxonomy from an existing project's classes
// and VLM visual profiles.
type ExtractFromProjectInput struct {
	ProjectID   int64  `json:"project_id"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	StrictMode  bool   `json:"strict_mode,omitempty"`
	BindProject bool   `json:"bind_project,omitempty"`
}

// ImportClassesTxtResult reports how many classes were added or skipped when
// importing a classes.txt list into an existing taxonomy.
type ImportClassesTxtResult struct {
	Taxonomy TaxonomyDetail `json:"taxonomy"`
	Added    int            `json:"added"`
	Skipped  int            `json:"skipped"`
}

// ClassMeta carries resolved taxonomy metadata for one class name, consumed by
// projects, datasets, reviews, class profiles, and data versions.
type ClassMeta struct {
	NodeID             int64    `json:"node_id"`
	Name               string   `json:"name"`
	DisplayName        string   `json:"display_name"`
	Color              string   `json:"color"`
	Hotkey             string   `json:"hotkey"`
	Aliases            []string `json:"aliases"`
	GroupPath          []string `json:"group_path"`
	Description        string   `json:"description"`
	DistinguishingTips string   `json:"distinguishing_tips"`
	Archived           bool     `json:"archived"`
	SortOrder          int      `json:"sort_order"`
}

// ResolvedMeta is the complete resolved lookup for one taxonomy.
type ResolvedMeta struct {
	TaxonomyID       int64                `json:"taxonomy_id"`
	TaxonomyName     string               `json:"taxonomy_name"`
	StrictMode       bool                 `json:"strict_mode"`
	ByName           map[string]ClassMeta `json:"-"`
	Ordered          []ClassMeta          `json:"-"`
	AliasToCanonical map[string]string    `json:"-"`
}

// ProfilePushItem carries VLM/manual visual profile text pushed from a project
// back into matching class nodes of its bound taxonomy.
type ProfilePushItem struct {
	ClassName          string
	DisplayName        string
	VisualDescription  string
	DistinguishingTips string
}

// ProfilePushResult summarizes a push-to-taxonomy operation.
type ProfilePushResult struct {
	Updated int `json:"updated"`
	Skipped int `json:"skipped"`
}
