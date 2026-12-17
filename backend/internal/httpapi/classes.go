package httpapi

import (
	"net/http"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
)

// Class list API: the class list of a project (/api/v1/projects/{id}/classes,
// see projectRoutes) and the classes a dataset's projects offer when
// annotating it (GET /api/v1/datasets/{id}/classes, see datasetRoutes).

// classListResponse is a project's class list: a List of classes with the
// version of the list, which a replacement names as its base_version.
type classListResponse struct {
	List[project.EnrichedClass]
	Version  string               `json:"version"`
	Taxonomy *project.TaxonomyRef `json:"taxonomy,omitempty"`
}

func newClassListResponse(l project.EnrichedClassList) classListResponse {
	return classListResponse{
		List:     NewList(l.Classes, len(l.Classes)),
		Version:  l.Version,
		Taxonomy: l.Taxonomy,
	}
}

func (s *server) listProjectClasses(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	list, err := s.projects.ListClassesEnriched(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, newClassListResponse(list))
}

type setClassesRequest struct {
	Classes *[]project.Class `json:"classes"`
	// BaseVersion is the version of the list the edit started from;
	// without it the list is replaced whatever it is now.
	BaseVersion *string `json:"base_version"`
}

func (s *server) setProjectClasses(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req setClassesRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if req.Classes == nil {
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少 classes（类别列表，清空时为 []）")
		return
	}
	if _, err := s.projects.SetClasses(r.Context(), id, *req.Classes, req.BaseVersion); err != nil {
		s.projectError(w, r, err)
		return
	}
	list, err := s.projects.ListClassesEnriched(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, newClassListResponse(list))
}

type addClassRequest struct {
	Name  *string `json:"name"`
	Color string  `json:"color"`
}

// addProjectClass appends a class to the list unless it has one of that
// name, without replacing the rest of the list.
func (s *server) addProjectClass(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req addClassRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if req.Name == nil {
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少 name（类别名称）")
		return
	}
	if _, err := s.projects.AddClass(r.Context(), id, project.Class{Name: *req.Name, Color: req.Color}); err != nil {
		s.projectError(w, r, err)
		return
	}
	list, err := s.projects.ListClassesEnriched(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, newClassListResponse(list))
}

type datasetClassesResponse struct {
	List[project.EnrichedClass]
	StrictMode bool `json:"strict_mode,omitempty"`
}

// listDatasetClasses lists the classes of the dataset's projects, merged
// with live label taxonomy metadata (project.Service.DatasetClassesEnriched).
func (s *server) listDatasetClasses(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	res, err := s.projects.DatasetClassesEnriched(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, datasetClassesResponse{
		List:       NewList(res.Classes, len(res.Classes)),
		StrictMode: res.StrictMode,
	})
}

type bindProjectTaxonomyRequest struct {
	TaxonomyID     *int64 `json:"taxonomy_id"`
	SyncNewClasses bool   `json:"sync_new_classes,omitempty"`
}

func (s *server) bindProjectLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req bindProjectTaxonomyRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.projects.BindTaxonomy(r.Context(), id, req.TaxonomyID, req.SyncNewClasses)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *server) getProjectLabelTaxonomyDiff(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	diff, err := s.projects.TaxonomySyncDiff(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, diff)
}

func (s *server) syncProjectLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req project.SyncFromTaxonomyInput
	if !decodeJSON(w, r, &req) {
		return
	}
	list, err := s.projects.SyncFromTaxonomy(r.Context(), id, req)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, newClassListResponse(list))
}

type pushClassProfilesToTaxonomyRequest struct {
	ClassNames []string `json:"class_names,omitempty"`
	Overwrite  bool     `json:"overwrite,omitempty"`
}

func (s *server) pushProjectClassProfilesToTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req pushClassProfilesToTaxonomyRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	res, err := s.projects.PushClassProfilesToTaxonomy(r.Context(), id, s.labelTaxonomies, req.ClassNames, req.Overwrite)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) listProjectClassProfiles(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	items, err := s.projects.ListClassProfiles(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

type upsertClassProfilesRequest struct {
	Items []project.UpsertClassProfileInput `json:"items"`
}

func (s *server) upsertProjectClassProfiles(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req upsertClassProfilesRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	items, err := s.projects.UpsertClassProfiles(r.Context(), id, req.Items)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

type autoGenerateClassProfilesRequest struct {
	ClassNames      []string `json:"class_names,omitempty"`
	VLMPresetID     *int64   `json:"vlm_preset_id,omitempty"`
	SamplesPerClass int      `json:"samples_per_class,omitempty"`
	ObjectContext   string   `json:"object_context,omitempty"`
	OnlyMissing     bool     `json:"only_missing,omitempty"`
	DisableThinking *bool    `json:"disable_thinking,omitempty"`
}

func (s *server) autoGenerateProjectClassProfiles(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req autoGenerateClassProfilesRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	res, err := s.prelabel.SummarizeProjectClassProfiles(r.Context(), prelabel.SummarizeClassProfilesInput{
		ProjectID:       id,
		ClassNames:      req.ClassNames,
		VLMPresetID:     req.VLMPresetID,
		SamplesPerClass: req.SamplesPerClass,
		ObjectContext:   req.ObjectContext,
		OnlyMissing:     req.OnlyMissing,
		DisableThinking: req.DisableThinking,
	})
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}
