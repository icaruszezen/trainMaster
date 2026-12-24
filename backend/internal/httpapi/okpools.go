package httpapi

import (
	"errors"
	"net/http"
	"strconv"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/okpool"
)

const maxOKAuditCompleteBytes = 64 << 20 // 64 MiB for audit result batch + Top-K heatmaps

func (s *server) projectOKPoolRoutes(r chi.Router) {
	r.Get("/ok-pools", s.listProjectOKPools)
	r.Post("/ok-pools", s.createProjectOKPool)
	r.Get("/ok-pools/import-sources", s.listProjectOKImportSources)
	r.Route("/ok-pools/{poolID}", func(r chi.Router) {
		r.Get("/", s.getProjectOKPool)
		r.Patch("/", s.updateProjectOKPool)
		r.Delete("/", s.deleteProjectOKPool)
		r.Get("/items", s.listOKPoolItems)
		r.Get("/items/{itemID}/heatmap", s.serveOKPoolItemHeatmap)
		r.Post("/items/batch", s.batchOKPoolItems)
		r.Post("/items/promote-safe", s.promoteSafeOKPoolItems)
		r.Post("/ensure-upload-dataset", s.ensureOKPoolUploadDataset)
		r.Post("/import/dataset", s.importOKPoolFromDataset)
		r.Post("/import/reviews", s.importOKPoolFromReviews)
		r.Get("/audits", s.listOKPoolAudits)
		r.Post("/audits", s.createOKPoolAudit)
		r.Get("/audits/{auditID}", s.getOKPoolAudit)
		r.Post("/audits/{auditID}/cancel", s.cancelOKPoolAudit)
		r.Get("/snapshots", s.listOKPoolSnapshots)
		r.Post("/snapshots", s.createOKPoolSnapshot)
		r.Get("/snapshots/diff", s.diffOKPoolSnapshots)
		r.Get("/snapshots/{snapshotID}", s.getOKPoolSnapshot)
	})
}

func (s *server) agentOKAuditRoutes(r chi.Router) {
	r.Route("/ok-audits/{auditID}", func(r chi.Router) {
		r.Post("/progress", s.agentOKAuditProgress)
		r.Post("/complete", s.agentOKAuditComplete)
		r.Post("/fail", s.agentOKAuditFail)
	})
}

func (s *server) okPoolError(w http.ResponseWriter, r *http.Request, err error) {
	var oe *okpool.Error
	if errors.As(err, &oe) {
		status, code := okPoolErrorStatus(oe.Kind)
		writeError(w, status, code, oe.Message)
		return
	}
	s.unexpectedError(w, r, err)
}

func okPoolErrorStatus(kind error) (int, string) {
	switch kind {
	case okpool.ErrNotFound:
		return http.StatusNotFound, codeNotFound
	case okpool.ErrInvalid:
		return http.StatusUnprocessableEntity, codeValidationFailed
	case okpool.ErrConflict:
		return http.StatusConflict, codeConflict
	case okpool.ErrBadRequest:
		return http.StatusBadRequest, codeBadRequest
	}
	return http.StatusInternalServerError, codeInternal
}

func (s *server) listProjectOKPools(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	items, err := s.okPools.ListPools(r.Context(), pid)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createProjectOKPool(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	var req okpool.CreatePoolInput
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.okPools.CreatePool(r.Context(), pid, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, p)
}

func (s *server) listProjectOKImportSources(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	sources, err := s.okPools.ListImportSources(r.Context(), pid)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, sources)
}

func (s *server) getProjectOKPool(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	p, err := s.okPools.GetPool(r.Context(), pid, poolID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *server) updateProjectOKPool(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.UpdatePoolInput
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.okPools.UpdatePool(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *server) deleteProjectOKPool(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	if err := s.okPools.DeletePool(r.Context(), pid, poolID); err != nil {
		s.okPoolError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) listOKPoolItems(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	q := r.URL.Query()
	page, _ := strconv.Atoi(q.Get("page"))
	pageSize, _ := strconv.Atoi(q.Get("page_size"))
	onlyKept := strings.EqualFold(q.Get("only_dedup_kept"), "true") || q.Get("only_dedup_kept") == "1"

	res, err := s.okPools.ListItems(r.Context(), pid, poolID, okpool.ListItemsQuery{
		Status:        q.Get("status"),
		DomainKey:     q.Get("domain_key"),
		Search:        search,
		Sort:          q.Get("sort"),
		OnlyDedupKept: onlyKept,
		Page:          page,
		PageSize:      pageSize,
	})
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) serveOKPoolItemHeatmap(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	itemID, ok := pathIDOr404(w, r, "itemID", "样本不存在")
	if !ok {
		return
	}
	f, fi, err := s.okPools.OpenItemHeatmap(r.Context(), pid, poolID, itemID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", "image/jpeg")
	w.Header().Set("Cache-Control", "no-cache")
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) batchOKPoolItems(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.BatchActionInput
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.okPools.BatchItems(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) promoteSafeOKPoolItems(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.PromoteSafeInput
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.okPools.PromoteSafeStaging(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) ensureOKPoolUploadDataset(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	ref, err := s.okPools.EnsureUploadDataset(r.Context(), pid, poolID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, ref)
}

func (s *server) importOKPoolFromDataset(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.ImportDatasetInput
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.okPools.ImportFromDataset(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) importOKPoolFromReviews(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.ImportReviewInput
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.okPools.ImportFromReviews(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) listOKPoolAudits(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	items, err := s.okPools.ListAudits(r.Context(), pid, poolID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createOKPoolAudit(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.CreateAuditInput
	if !decodeJSON(w, r, &req) {
		return
	}
	a, err := s.okPools.CreateAudit(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, a)
}

func (s *server) getOKPoolAudit(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	auditID, ok := pathIDOr404(w, r, "auditID", "净化体检任务不存在")
	if !ok {
		return
	}
	a, err := s.okPools.GetAudit(r.Context(), pid, poolID, auditID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, a)
}

func (s *server) cancelOKPoolAudit(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	auditID, ok := pathIDOr404(w, r, "auditID", "净化体检任务不存在")
	if !ok {
		return
	}
	a, err := s.okPools.CancelAudit(r.Context(), pid, poolID, auditID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, a)
}

func (s *server) listOKPoolSnapshots(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	items, err := s.okPools.ListSnapshots(r.Context(), pid, poolID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createOKPoolSnapshot(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	var req okpool.CreateSnapshotInput
	if !decodeJSON(w, r, &req) {
		return
	}
	snap, err := s.okPools.CreateSnapshot(r.Context(), pid, poolID, req)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, snap)
}

func (s *server) getOKPoolSnapshot(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	snapID, ok := pathIDOr404(w, r, "snapshotID", "OK 快照不存在")
	if !ok {
		return
	}
	snap, err := s.okPools.GetSnapshot(r.Context(), pid, poolID, snapID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (s *server) diffOKPoolSnapshots(w http.ResponseWriter, r *http.Request) {
	pid, ok := projectID(w, r)
	if !ok {
		return
	}
	poolID, ok := pathIDOr404(w, r, "poolID", "OK 样本库不存在")
	if !ok {
		return
	}
	baseID, ok := idQueryParam(w, r, "base_id", "基线快照")
	if !ok || baseID == 0 {
		if ok {
			badRequest(w, "缺少参数 base_id")
		}
		return
	}
	targetID, ok := idQueryParam(w, r, "target_id", "目标快照")
	if !ok || targetID == 0 {
		if ok {
			badRequest(w, "缺少参数 target_id")
		}
		return
	}
	diff, err := s.okPools.DiffSnapshots(r.Context(), pid, poolID, baseID, targetID)
	if err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, diff)
}

// ---- Compute Node Agent Callbacks for ok_pool_audit ----

func (s *server) agentOKAuditProgress(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	auditID, ok := pathIDOr404(w, r, "auditID", "净化体检任务不存在")
	if !ok {
		return
	}
	var req okpool.AuditProgressInput
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.okPools.ReportAuditProgress(r.Context(), nodeID, auditID, req); err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentOKAuditComplete(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	auditID, ok := pathIDOr404(w, r, "auditID", "净化体检任务不存在")
	if !ok {
		return
	}
	var req okpool.AuditCompleteInput
	if !decodeJSONWithLimit(w, r, &req, maxOKAuditCompleteBytes) {
		return
	}
	if err := s.okPools.CompleteAudit(r.Context(), nodeID, auditID, req); err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentOKAuditFail(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	auditID, ok := pathIDOr404(w, r, "auditID", "净化体检任务不存在")
	if !ok {
		return
	}
	var req okpool.AuditFailInput
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.okPools.FailAudit(r.Context(), nodeID, auditID, req); err != nil {
		s.okPoolError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
