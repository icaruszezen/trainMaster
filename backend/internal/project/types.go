package project

import "time"

// The JSON field names of the types in this file are the API contract with
// the frontend (frontend/src/features/projects/api.ts); do not rename them.

// Project groups the datasets of one inspection task. Its counters are
// totals over those datasets, computed when the project is read.
type Project struct {
	ID             int64     `json:"id"`
	Name           string    `json:"name"`
	Description    string    `json:"description"`
	DatasetCount   int       `json:"dataset_count"`
	ImageCount     int       `json:"image_count"`
	AnnotatedCount int       `json:"annotated_count"` // VOC file with >= 1 object
	EmptyCount     int       `json:"empty_count"`     // VOC file with 0 objects
	InvalidCount   int       `json:"invalid_count"`   // VOC file that cannot be parsed
	ObjectCount    int       `json:"object_count"`
	TotalBytes     int64     `json:"total_bytes"`
	Covers         []Cover   `json:"covers"`       // up to 4 images of its datasets for the card mosaic
	ModelCount     int       `json:"model_count"`  // models in the project's model repository
	LatestModel    *ModelRef `json:"latest_model"` // the model with the highest version; nil without models
	// DataVersionCount counts the project's data versions (数据版本, package
	// dataversion) that are not in the recycle bin, in any state.
	DataVersionCount int `json:"data_version_count"`
	// LatestDataVersion is the data version with the highest version
	// number that is not in the recycle bin; nil without one.
	LatestDataVersion *DataVersionRef `json:"latest_data_version"`
	LabelTaxonomyID   *int64          `json:"label_taxonomy_id"`
	LabelTaxonomyName string          `json:"label_taxonomy_name"`
	CreatedAt         time.Time       `json:"created_at"`
	UpdatedAt         time.Time       `json:"updated_at"` // also changes when datasets are added or removed
}

// ModelRef is the latest model of a project (internal/model has the
// rest).
type ModelRef struct {
	ID          int64     `json:"id"`
	Version     int       `json:"version"`
	YOLOVersion string    `json:"yolo_version"`
	CreatedAt   time.Time `json:"created_at"`
}

// DataVersionRef is the latest data version of a project
// (internal/dataversion has the rest).
type DataVersionRef struct {
	ID        int64     `json:"id"`
	Version   int       `json:"version"`
	Status    string    `json:"status"` // queued, building, ready or failed
	CreatedAt time.Time `json:"created_at"`
}

// Cover is an image of one of the project's datasets, with the version of
// its file for cache-busting thumbnail URLs.
type Cover struct {
	DatasetID int64  `json:"dataset_id"`
	ID        int64  `json:"id"`
	Version   string `json:"version"`
}

// Label is one label of a project's datasets with its totals.
type Label struct {
	Name         string `json:"name"`
	ObjectCount  int    `json:"object_count"`
	ImageCount   int    `json:"image_count"`
	DatasetCount int    `json:"dataset_count"` // datasets with at least one object of the label
}

// Class is an entry of a project's class list.
type Class struct {
	Name  string `json:"name"`
	Color string `json:"color"` // "#rrggbb", or "" for the color derived from the name
}
