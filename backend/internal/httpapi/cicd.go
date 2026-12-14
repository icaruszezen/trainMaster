package httpapi

import (
	"errors"
	"net/http"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/cicd"
)

// Model CI/CD API: /api/v1/cicd.
func (s *server) cicdRoutes(r chi.Router) {
	r.Get("/", s.listCICDPipelines)
	r.Post("/", s.createCICDPipeline)
	r.Route("/{cicdID}", func(r chi.Router) {
		r.Get("/", s.getCICDPipeline)
		r.Patch("/", s.updateCICDPipeline)
		r.Delete("/", s.deleteCICDPipeline)
		r.Post("/start", s.startCICDPipeline)
		r.Post("/pause", s.pauseCICDPipeline)
		r.Post("/resume", s.resumeCICDPipeline)
		r.Post("/stop", s.stopCICDPipeline)
		r.Route("/rounds/{roundNo}", func(r chi.Router) {
			r.Post("/approve", s.approveCICDRound)
			r.Post("/retry", s.retryCICDRound)
			r.Post("/promote", s.promoteCICDRound)
			r.Get("/vlm-items", s.listCICDRoundVLMItems)
		})
	})
}

func (s *server) cicdError(w http.ResponseWriter, r *http.Request, err error) {
	var ce *cicd.Error
	if errors.As(err, &ce) {
		switch ce.Kind {
		case cicd.ErrNotFound:
			writeError(w, http.StatusNotFound, codeNotFound, ce.Message)
		case cicd.ErrInvalid:
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, ce.Message)
		case cicd.ErrConflict:
			writeError(w, http.StatusConflict, codeConflict, ce.Message)
		default:
			writeError(w, http.StatusInternalServerError, codeInternal, ce.Message)
		}
		return
	}
	s.log.Error("cicd api error", "path", r.URL.Path, "err", err)
	writeError(w, http.StatusInternalServerError, codeInternal, "服务器内部错误")
}

func cicdID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, ok := pathID(r, "cicdID")
	if !ok {
		notFoundMessage(w, "模型 CI/CD 任务不存在")
	}
	return id, ok
}

func cicdRoundNo(w http.ResponseWriter, r *http.Request) (int, bool) {
	raw := chi.URLParam(r, "roundNo")
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		notFoundMessage(w, "迭代轮次编号无效")
		return 0, false
	}
	return n, true
}

func (s *server) listCICDPipelines(w http.ResponseWriter, r *http.Request) {
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	var projectID int64
	if raw := strings.TrimSpace(r.URL.Query().Get("project_id")); raw != "" {
		v, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || v <= 0 {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "project_id 参数无效")
			return
		}
		projectID = v
	}
	items, err := s.cicd.List(r.Context(), cicd.ListFilter{
		ProjectID: projectID,
		Status:    strings.TrimSpace(r.URL.Query().Get("status")),
		Search:    search,
	})
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createCICDPipeline(w http.ResponseWriter, r *http.Request) {
	var req cicd.CreateInput
	if !decodeJSON(w, r, &req) {
		return
	}
	detail, err := s.cicd.Create(r.Context(), req)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, detail)
}

func (s *server) getCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.Get(r.Context(), id)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) updateCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	var req cicd.UpdateInput
	if !decodeJSON(w, r, &req) {
		return
	}
	detail, err := s.cicd.Update(r.Context(), id, req)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) deleteCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	if err := s.cicd.Delete(r.Context(), id); err != nil {
		s.cicdError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) startCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	var req cicd.StartInput
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	detail, err := s.cicd.StartRun(r.Context(), id, req)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) pauseCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.Pause(r.Context(), id)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) resumeCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.Resume(r.Context(), id)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) stopCICDPipeline(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.StopRun(r.Context(), id)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) approveCICDRound(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	roundNo, ok := cicdRoundNo(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.ApproveRound(r.Context(), id, roundNo)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) retryCICDRound(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	roundNo, ok := cicdRoundNo(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.RetryRound(r.Context(), id, roundNo)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) promoteCICDRound(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	roundNo, ok := cicdRoundNo(w, r)
	if !ok {
		return
	}
	detail, err := s.cicd.PromoteRound(r.Context(), id, roundNo)
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) listCICDRoundVLMItems(w http.ResponseWriter, r *http.Request) {
	id, ok := cicdID(w, r)
	if !ok {
		return
	}
	roundNo, ok := cicdRoundNo(w, r)
	if !ok {
		return
	}
	q := r.URL.Query()
	offset, _ := strconv.Atoi(q.Get("offset"))
	limit, _ := strconv.Atoi(q.Get("limit"))
	acceptedOnly := q.Get("accepted_only") == "true" || q.Get("accepted_only") == "1"
	search := strings.TrimSpace(q.Get("search"))
	if !utf8.ValidString(search) || strings.ContainsRune(search, 0) {
		badRequest(w, "参数 search 无效：搜索内容包含无效字符")
		return
	}
	res, err := s.cicd.ListRoundVLMItems(r.Context(), id, roundNo, cicd.VLMItemFilter{
		AcceptedOnly: acceptedOnly,
		Search:       search,
		Offset:       offset,
		Limit:        limit,
	})
	if err != nil {
		s.cicdError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}
