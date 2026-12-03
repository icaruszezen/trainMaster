package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
)

func (s *server) pipelineRoutes(r chi.Router) {
	r.Get("/node-catalog", s.getPipelineNodeCatalog)
	r.Get("/", s.listPipelineTemplates)
	r.Post("/", s.createPipelineTemplate)
	r.Post("/validate", s.validatePipelineGraph)
	r.Post("/import", s.importPipelineTemplate)
	r.Route("/{templateID}", func(r chi.Router) {
		r.Get("/", s.getPipelineTemplate)
		r.Patch("/", s.updatePipelineTemplate)
		r.Delete("/", s.deletePipelineTemplate)
		r.Post("/clone", s.clonePipelineTemplate)
		r.Get("/export", s.exportPipelineTemplate)
	})
}

func (s *server) pipelineError(w http.ResponseWriter, r *http.Request, err error) {
	var pe *pipeline.Error
	if errors.As(err, &pe) {
		switch pe.Kind {
		case pipeline.ErrNotFound:
			writeError(w, http.StatusNotFound, codeNotFound, pe.Message)
		case pipeline.ErrInvalid:
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, pe.Message)
		case pipeline.ErrConflict:
			writeError(w, http.StatusConflict, codeConflict, pe.Message)
		case pipeline.ErrForbidden:
			writeError(w, http.StatusForbidden, "forbidden", pe.Message)
		default:
			writeError(w, http.StatusInternalServerError, codeInternal, msgInternalError)
		}
		return
	}
	s.unexpectedError(w, r, err)
}

func pipelineTemplateID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, err := strconv.ParseInt(chi.URLParam(r, "templateID"), 10, 64)
	if err != nil || id <= 0 {
		writeError(w, http.StatusBadRequest, codeBadRequest, "流水线模板 ID 格式不正确")
		return 0, false
	}
	return id, true
}

func (s *server) getPipelineNodeCatalog(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.pipelines.NodeCatalog())
}

func (s *server) listPipelineTemplates(w http.ResponseWriter, r *http.Request) {
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	category, ok := textParam(w, r, "category")
	if !ok {
		return
	}
	compatibleOnly := strings.EqualFold(r.URL.Query().Get("compatible_only"), "true") ||
		r.URL.Query().Get("compatible_only") == "1"
	validOnly := strings.EqualFold(r.URL.Query().Get("valid_only"), "true") ||
		r.URL.Query().Get("valid_only") == "1"

	items, err := s.pipelines.ListTemplates(r.Context(), pipeline.ListTemplatesQuery{
		Search:         search,
		Category:       category,
		CompatibleOnly: compatibleOnly,
		ValidOnly:      validOnly,
	})
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) getPipelineTemplate(w http.ResponseWriter, r *http.Request) {
	id, ok := pipelineTemplateID(w, r)
	if !ok {
		return
	}
	tpl, err := s.pipelines.GetTemplate(r.Context(), id)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, tpl)
}

func (s *server) createPipelineTemplate(w http.ResponseWriter, r *http.Request) {
	var req pipeline.CreateTemplateInput
	if !decodeJSON(w, r, &req) {
		return
	}
	tpl, err := s.pipelines.CreateTemplate(r.Context(), req)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, tpl)
}

func (s *server) updatePipelineTemplate(w http.ResponseWriter, r *http.Request) {
	id, ok := pipelineTemplateID(w, r)
	if !ok {
		return
	}
	var req pipeline.UpdateTemplateInput
	if !decodeJSON(w, r, &req) {
		return
	}
	tpl, err := s.pipelines.UpdateTemplate(r.Context(), id, req)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, tpl)
}

func (s *server) deletePipelineTemplate(w http.ResponseWriter, r *http.Request) {
	id, ok := pipelineTemplateID(w, r)
	if !ok {
		return
	}
	if err := s.pipelines.DeleteTemplate(r.Context(), id); err != nil {
		s.pipelineError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) clonePipelineTemplate(w http.ResponseWriter, r *http.Request) {
	id, ok := pipelineTemplateID(w, r)
	if !ok {
		return
	}
	var req pipeline.CloneTemplateInput
	if r.Body != nil {
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxJSONBody))
		err := dec.Decode(&req)
		if err == nil && dec.More() {
			err = errors.New("trailing data after the JSON value")
		}
		if err != nil && !errors.Is(err, io.EOF) {
			var tooLarge *http.MaxBytesError
			if errors.As(err, &tooLarge) {
				writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "请求内容过大")
			} else {
				badRequest(w, msgMalformedRequest)
			}
			return
		}
	}
	tpl, err := s.pipelines.CloneTemplate(r.Context(), id, req)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, tpl)
}

func (s *server) validatePipelineGraph(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Graph pipeline.Graph `json:"graph"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	norm, res, err := s.pipelines.Validate(req.Graph)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"graph":      norm,
		"validation": res,
	})
}

func (s *server) exportPipelineTemplate(w http.ResponseWriter, r *http.Request) {
	id, ok := pipelineTemplateID(w, r)
	if !ok {
		return
	}
	payload, err := s.pipelines.ExportTemplate(r.Context(), id)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	if r.URL.Query().Get("download") == "1" {
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="pipeline-%d.json"`, id))
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *server) importPipelineTemplate(w http.ResponseWriter, r *http.Request) {
	var req pipeline.ImportTemplateInput
	if !decodeJSON(w, r, &req) {
		return
	}
	tpl, err := s.pipelines.ImportTemplate(r.Context(), req)
	if err != nil {
		s.pipelineError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, tpl)
}
