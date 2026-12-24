package httpapi

import (
	"errors"
	"net/http"
	"strconv"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
)

// Project API: /api/v1/projects, and PUT /api/v1/datasets/{id}/projects.
// The JSON shapes are defined by the types in internal/project; this file
// maps HTTP onto project.Service. The models of a project are served by
// models.go.

func (s *server) projectRoutes(r chi.Router) {
	r.Get("/", s.listProjects)
	r.Post("/", s.createProject)
	r.Route("/{projectID}", func(r chi.Router) {
		r.Get("/", s.getProject)
		r.Patch("/", s.updateProject)
		r.Delete("/", s.deleteProject)
		r.Get("/labels", s.listProjectLabels)
		r.Get("/classes", s.listProjectClasses)
		r.Put("/classes", s.setProjectClasses)
		r.Post("/classes", s.addProjectClass)
		r.Put("/label-taxonomy", s.bindProjectLabelTaxonomy)
		r.Get("/label-taxonomy/diff", s.getProjectLabelTaxonomyDiff)
		r.Post("/label-taxonomy/sync", s.syncProjectLabelTaxonomy)
		r.Get("/class-profiles", s.listProjectClassProfiles)
		r.Put("/class-profiles", s.upsertProjectClassProfiles)
		if s.labelTaxonomies != nil {
			r.Post("/class-profiles/push-to-taxonomy", s.pushProjectClassProfilesToTaxonomy)
		}
		if s.prelabel != nil {
			r.Post("/class-profiles/auto-generate", s.autoGenerateProjectClassProfiles)
		}
		r.Get("/datasets", s.listProjectDatasets)
		r.Post("/datasets", s.addProjectDatasets)
		r.Delete("/datasets/{datasetID}", s.removeProjectDataset)
		if s.models != nil {
			r.Get("/models", s.listProjectModels)
		}
		if s.okPools != nil {
			s.projectOKPoolRoutes(r)
		}
	})
}

// projectError writes the response for an error returned by
// project.Service (or dataset.Service, for the dataset lists).
func (s *server) projectError(w http.ResponseWriter, r *http.Request, err error) {
	var pe *project.Error
	if errors.As(err, &pe) {
		status, code := projectErrorStatus(pe.Kind)
		writeError(w, status, code, pe.Message)
		return
	}
	var le *labeltaxonomy.Error
	if errors.As(err, &le) {
		s.labelTaxonomyError(w, r, err)
		return
	}
	s.datasetError(w, r, err)
}

func projectErrorStatus(kind error) (int, string) {
	switch kind {
	case project.ErrNotFound:
		return http.StatusNotFound, codeNotFound
	case project.ErrInvalid:
		return http.StatusUnprocessableEntity, codeValidationFailed
	case project.ErrConflict, project.ErrHasModels, project.ErrHasDataVersions, project.ErrHasTrainingJobs, project.ErrHasEvaluations:
		return http.StatusConflict, codeConflict
	case project.ErrNameTaken:
		return http.StatusConflict, codeNameTaken
	}
	return http.StatusInternalServerError, codeInternal
}

// projectID parses {projectID}. It answers 404 for invalid IDs.
func projectID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, ok := pathID(r, "projectID")
	if !ok {
		notFoundMessage(w, "项目不存在")
	}
	return id, ok
}

func (s *server) listProjects(w http.ResponseWriter, r *http.Request) {
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	items, err := s.projects.ListProjects(r.Context(), search)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

type createProjectRequest struct {
	Name        string  `json:"name"`
	Description string  `json:"description"`
	DatasetIDs  []int64 `json:"dataset_ids"`
}

func (s *server) createProject(w http.ResponseWriter, r *http.Request) {
	var req createProjectRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.projects.CreateProject(r.Context(), project.CreateProjectInput{
		Name: req.Name, Description: req.Description, DatasetIDs: req.DatasetIDs,
	})
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, p)
}

func (s *server) getProject(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	p, err := s.projects.GetProject(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

type updateProjectRequest struct {
	Name        *string `json:"name"`
	Description *string `json:"description"`
}

func (s *server) updateProject(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req updateProjectRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.projects.UpdateProject(r.Context(), id, project.UpdateProjectInput{
		Name: req.Name, Description: req.Description,
	})
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

// deleteProject deletes a project; one with models only with
// ?delete_models=true, which moves the models to the recycle bin first, and
// one with data versions only with ?delete_data_versions=true, which moves
// the ready ones to the bin and removes the others (stopping a build). The
// project stays in the bin with what went there (see package project). A
// delete that would be refused changes nothing: it is checked first.
func (s *server) deleteProject(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	deleteModels, ok := boolQuery(w, r, "delete_models")
	if !ok {
		return
	}
	deleteDataVersions, ok := boolQuery(w, r, "delete_data_versions")
	if !ok {
		return
	}
	deleteTrainingJobs, ok := boolQuery(w, r, "delete_training_jobs")
	if !ok {
		return
	}
	deleteEvaluations, ok := boolQuery(w, r, "delete_evaluations")
	if !ok {
		return
	}
	deleteModels = deleteModels && s.models != nil
	deleteDataVersions = deleteDataVersions && s.dataVersions != nil
	deleteTrainingJobs = deleteTrainingJobs && s.training != nil
	deleteEvaluations = deleteEvaluations && s.evaluations != nil
	if err := s.projects.CheckDeleteFull(r.Context(), id, deleteModels, deleteDataVersions, deleteTrainingJobs, deleteEvaluations); err != nil {
		s.projectError(w, r, err)
		return
	}
	if deleteEvaluations {
		if err := s.evaluations.DeleteProjectEvaluations(r.Context(), id); err != nil {
			s.evaluationError(w, r, err)
			return
		}
	}
	if deleteTrainingJobs {
		if err := s.training.DeleteProjectJobs(r.Context(), id); err != nil {
			s.trainingError(w, r, err)
			return
		}
	}
	if deleteDataVersions {
		if err := s.dataVersions.DeleteProjectVersions(r.Context(), id); err != nil {
			s.dataVersionError(w, r, err)
			return
		}
	}
	if deleteModels {
		if err := s.models.DeleteProjectModels(r.Context(), id); err != nil {
			s.modelError(w, r, err)
			return
		}
	}
	// A model or data version added after they were moved makes this fail
	// with 409; deleting again moves it too.
	if err := s.projects.DeleteProject(r.Context(), id); err != nil {
		s.projectError(w, r, err)
		return
	}
	// Deleted for good, the project's folders are empty; in the bin, they
	// hold what is there and stay.
	if s.models != nil {
		s.models.RemoveProjectFolder(r.Context(), id)
	}
	if s.dataVersions != nil {
		s.dataVersions.RemoveProjectFolder(id)
	}
	w.WriteHeader(http.StatusNoContent)
}

// boolQuery parses an optional true / false query parameter (default
// false).
func boolQuery(w http.ResponseWriter, r *http.Request, name string) (value, ok bool) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return false, true
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		badRequest(w, "参数 "+name+" 无效，应为 true 或 false")
		return false, false
	}
	return b, true
}

func (s *server) listProjectLabels(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	items, err := s.projects.ListLabels(r.Context(), id)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

// listProjectDatasets is GET /api/v1/datasets?project_id={id}, except that
// it answers 404 for a project that does not exist.
func (s *server) listProjectDatasets(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	if err := s.projects.Exists(r.Context(), id); err != nil {
		s.projectError(w, r, err)
		return
	}
	items, err := s.datasets.ListDatasets(r.Context(), dataset.DatasetQuery{ProjectID: id})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

type projectDatasetsRequest struct {
	DatasetIDs []int64 `json:"dataset_ids"`
}

func (s *server) addProjectDatasets(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	var req projectDatasetsRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.projects.AddDatasets(r.Context(), id, req.DatasetIDs)
	if err != nil {
		s.projectError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *server) removeProjectDataset(w http.ResponseWriter, r *http.Request) {
	id, ok := projectID(w, r)
	if !ok {
		return
	}
	datasetID, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	if err := s.projects.RemoveDataset(r.Context(), id, datasetID); err != nil {
		s.projectError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

type datasetProjectsRequest struct {
	ProjectIDs []int64 `json:"project_ids"`
}

// setDatasetProjects replaces the projects of a dataset and returns the
// updated dataset.
func (s *server) setDatasetProjects(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	var req datasetProjectsRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if req.ProjectIDs == nil {
		// Leaving the field out must not silently remove every project.
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少 project_ids")
		return
	}
	if err := s.projects.SetDatasetProjects(r.Context(), id, req.ProjectIDs); err != nil {
		s.projectError(w, r, err)
		return
	}
	d, err := s.datasets.GetDataset(r.Context(), id)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, d)
}
