package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
)

// Label taxonomy API: /api/v1/annotation/labels.
func (s *server) labelTaxonomyRoutes(r chi.Router) {
	r.Get("/", s.listLabelTaxonomies)
	r.Post("/", s.createLabelTaxonomy)
	r.Post("/import", s.importLabelTaxonomyJSON)
	r.Post("/from-project", s.extractLabelTaxonomyFromProject)
	r.Route("/{taxonomyID}", func(r chi.Router) {
		r.Get("/", s.getLabelTaxonomy)
		r.Patch("/", s.updateLabelTaxonomy)
		r.Delete("/", s.deleteLabelTaxonomy)
		r.Post("/duplicate", s.duplicateLabelTaxonomy)
		r.Get("/export", s.exportLabelTaxonomy)
		r.Post("/import-classes", s.importLabelTaxonomyClassesTxt)
		r.Put("/nodes", s.replaceLabelTaxonomyNodes)
		r.Post("/nodes", s.createLabelTaxonomyNode)
		r.Patch("/nodes/{nodeID}", s.updateLabelTaxonomyNode)
		r.Delete("/nodes/{nodeID}", s.deleteLabelTaxonomyNode)
	})
}

func (s *server) labelTaxonomyError(w http.ResponseWriter, r *http.Request, err error) {
	var le *labeltaxonomy.Error
	if errors.As(err, &le) {
		switch le.Kind {
		case labeltaxonomy.ErrNotFound:
			writeError(w, http.StatusNotFound, codeNotFound, le.Message)
		case labeltaxonomy.ErrInvalid:
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, le.Message)
		case labeltaxonomy.ErrNameTaken:
			writeError(w, http.StatusConflict, codeNameTaken, le.Message)
		case labeltaxonomy.ErrConflict:
			writeError(w, http.StatusConflict, codeConflict, le.Message)
		default:
			writeError(w, http.StatusInternalServerError, codeInternal, le.Message)
		}
		return
	}
	s.log.Error("label taxonomy request failed", "request_id", RequestID(r.Context()), "err", err)
	writeError(w, http.StatusInternalServerError, codeInternal, "服务器内部错误")
}

func taxonomyID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, ok := pathID(r, "taxonomyID")
	if !ok {
		notFoundMessage(w, "标签体系不存在")
	}
	return id, ok
}

func taxonomyNodeID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, ok := pathID(r, "nodeID")
	if !ok {
		notFoundMessage(w, "标签节点不存在")
	}
	return id, ok
}

func (s *server) listLabelTaxonomies(w http.ResponseWriter, r *http.Request) {
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	items, err := s.labelTaxonomies.List(r.Context(), search)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	var in labeltaxonomy.CreateInput
	if !decodeJSON(w, r, &in) {
		return
	}
	detail, err := s.labelTaxonomies.Create(r.Context(), in)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

func (s *server) getLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	detail, err := s.labelTaxonomies.Get(r.Context(), id)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) updateLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	var in labeltaxonomy.UpdateInput
	if !decodeJSON(w, r, &in) {
		return
	}
	detail, err := s.labelTaxonomies.Update(r.Context(), id, in)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) deleteLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	if err := s.labelTaxonomies.Delete(r.Context(), id); err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

type duplicateLabelTaxonomyRequest struct {
	Name string `json:"name"`
}

func (s *server) duplicateLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	var req duplicateLabelTaxonomyRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	detail, err := s.labelTaxonomies.Duplicate(r.Context(), id, req.Name)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

type importLabelTaxonomyRequest struct {
	Name    string                      `json:"name"`
	Payload labeltaxonomy.ExportPayload `json:"payload"`
}

func (s *server) importLabelTaxonomyJSON(w http.ResponseWriter, r *http.Request) {
	var raw json.RawMessage
	if !decodeJSON(w, r, &raw) {
		return
	}
	// Accept either wrapped {name, payload} or direct ExportPayload JSON.
	var wrapped struct {
		Name    string                       `json:"name"`
		Payload *labeltaxonomy.ExportPayload `json:"payload"`
	}
	if err := json.Unmarshal(raw, &wrapped); err == nil && wrapped.Payload != nil {
		detail, err := s.labelTaxonomies.ImportJSON(r.Context(), *wrapped.Payload, wrapped.Name)
		if err != nil {
			s.labelTaxonomyError(w, r, err)
			return
		}
		writeJSON(w, http.StatusCreated, detail)
		return
	}
	var payload labeltaxonomy.ExportPayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		badRequest(w, "标签体系 JSON 格式无效")
		return
	}
	detail, err := s.labelTaxonomies.ImportJSON(r.Context(), payload, "")
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

func (s *server) extractLabelTaxonomyFromProject(w http.ResponseWriter, r *http.Request) {
	var in labeltaxonomy.ExtractFromProjectInput
	if !decodeJSON(w, r, &in) {
		return
	}
	detail, err := s.labelTaxonomies.ExtractFromProject(r.Context(), in)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

func (s *server) exportLabelTaxonomy(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	format := strings.TrimSpace(strings.ToLower(r.URL.Query().Get("format")))
	if format == "" {
		format = "json"
	}
	switch format {
	case "json":
		payload, err := s.labelTaxonomies.ExportJSON(r.Context(), id)
		if err != nil {
			s.labelTaxonomyError(w, r, err)
			return
		}
		data, err := json.MarshalIndent(payload, "", "  ")
		if err != nil {
			s.labelTaxonomyError(w, r, err)
			return
		}
		data = append(data, '\n')
		fileName := sanitizeDownloadName(payload.Name, fmt.Sprintf("taxonomy-%d", id)) + ".json"
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Content-Disposition", attachmentDisposition(fileName))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(data)
	case "classes_txt", "txt":
		includeArchived, ok := boolQuery(w, r, "include_archived")
		if !ok {
			return
		}
		name, content, err := s.labelTaxonomies.ExportClassesTxt(r.Context(), id, includeArchived)
		if err != nil {
			s.labelTaxonomyError(w, r, err)
			return
		}
		fileName := sanitizeDownloadName(name, fmt.Sprintf("taxonomy-%d", id)) + "-classes.txt"
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.Header().Set("Content-Disposition", attachmentDisposition(fileName))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(content))
	default:
		badRequest(w, "不支持的导出格式，可选值：json、classes_txt")
	}
}

func sanitizeDownloadName(name, fallback string) string {
	s := strings.TrimSpace(name)
	if s == "" {
		return fallback
	}
	r := strings.NewReplacer("/", "_", "\\", "_", ":", "_", "*", "_", "?", "_", "\"", "_", "<", "_", ">", "_", "|", "_")
	s = strings.TrimSpace(r.Replace(s))
	if s == "" {
		return fallback
	}
	return s
}

type importClassesTxtRequest struct {
	Text     string `json:"text"`
	ParentID *int64 `json:"parent_id,omitempty"`
}

func (s *server) importLabelTaxonomyClassesTxt(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	var req importClassesTxtRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.labelTaxonomies.ImportClassesTxt(r.Context(), id, req.Text, req.ParentID)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

type replaceTaxonomyNodesRequest struct {
	Nodes       *[]labeltaxonomy.ReplaceNodeInput `json:"nodes"`
	BaseVersion *string                           `json:"base_version,omitempty"`
}

func (s *server) replaceLabelTaxonomyNodes(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	var req replaceTaxonomyNodesRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if req.Nodes == nil {
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少 nodes（节点列表）")
		return
	}
	detail, err := s.labelTaxonomies.ReplaceNodes(r.Context(), id, *req.Nodes, req.BaseVersion)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) createLabelTaxonomyNode(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	var in labeltaxonomy.CreateNodeInput
	if !decodeJSON(w, r, &in) {
		return
	}
	detail, err := s.labelTaxonomies.CreateNode(r.Context(), id, in)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

func (s *server) updateLabelTaxonomyNode(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	nodeID, ok := taxonomyNodeID(w, r)
	if !ok {
		return
	}
	var raw map[string]json.RawMessage
	if !decodeJSON(w, r, &raw) {
		return
	}
	buf, err := json.Marshal(raw)
	if err != nil {
		badRequest(w, "请求体格式无效")
		return
	}
	var in labeltaxonomy.UpdateNodeInput
	dec := json.NewDecoder(bytes.NewReader(buf))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		badRequest(w, "请求体包含无效字段")
		return
	}
	if _, hasParent := raw["parent_id"]; hasParent {
		in.ParentIDSet = true
	}
	detail, err := s.labelTaxonomies.UpdateNode(r.Context(), id, nodeID, in)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) deleteLabelTaxonomyNode(w http.ResponseWriter, r *http.Request) {
	id, ok := taxonomyID(w, r)
	if !ok {
		return
	}
	nodeID, ok := taxonomyNodeID(w, r)
	if !ok {
		return
	}
	promote, ok := boolQuery(w, r, "promote_children")
	if !ok {
		return
	}
	var baseVersion *string
	if v := strings.TrimSpace(r.URL.Query().Get("base_version")); v != "" {
		baseVersion = &v
	}
	detail, err := s.labelTaxonomies.DeleteNode(r.Context(), id, nodeID, promote, baseVersion)
	if err != nil {
		s.labelTaxonomyError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}
