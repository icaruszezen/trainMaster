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

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

const (
	maxPrelabelPayloadBytes = 32 << 20 // 32 MiB for base64 single-image invokes or mask batches
	maxWeightChunkUpload    = 64 << 20 // 64 MiB per weight chunk
)

func (s *server) prelabelRoutes(r chi.Router) {
	r.Get("/presets", s.listPrelabelPresets)

	r.Route("/models", func(r chi.Router) {
		r.Get("/", s.listPrelabelModels)
		r.Route("/{modelKey}", func(r chi.Router) {
			r.Post("/invoke", s.invokePrelabelModel)
			r.Route("/weights", func(r chi.Router) {
				r.Delete("/", s.deletePrelabelWeights)
				r.Post("/download", s.startPrelabelWeightDownload)
				r.Get("/downloads/{downloadID}", s.getPrelabelWeightDownload)
				r.Route("/uploads", func(r chi.Router) {
					r.Post("/", s.startPrelabelWeightUpload)
					r.Route("/{uploadID}", func(r chi.Router) {
						r.Get("/", s.getPrelabelWeightUpload)
						r.Put("/", s.putPrelabelWeightChunk)
						r.Post("/commit", s.commitPrelabelWeightUpload)
						r.Post("/cancel", s.cancelPrelabelWeightUpload)
					})
				})
			})
		})
	})

	r.Route("/vlm-presets", func(r chi.Router) {
		r.Get("/", s.listPrelabelVLMPresets)
		r.Post("/", s.createPrelabelVLMPreset)
		r.Post("/test", s.testPrelabelVLM)
		r.Route("/{presetID}", func(r chi.Router) {
			r.Patch("/", s.updatePrelabelVLMPreset)
			r.Delete("/", s.deletePrelabelVLMPreset)
			r.Post("/test", s.testPrelabelVLMPreset)
		})
	})

	r.Route("/invocations", func(r chi.Router) {
		r.Get("/", s.listPrelabelInvocations)
		r.Get("/{invocationID}", s.getPrelabelInvocation)
	})

	r.Route("/jobs", func(r chi.Router) {
		r.Get("/", s.listPrelabelJobs)
		r.Post("/", s.createPrelabelJob)
		r.Route("/{jobID}", func(r chi.Router) {
			r.Get("/", s.getPrelabelJob)
			r.Patch("/", s.updatePrelabelJob)
			r.Delete("/", s.deletePrelabelJob)
			r.Post("/cancel", s.cancelPrelabelJob)
			r.Post("/retry", s.retryPrelabelJob)
			r.Get("/images", s.listPrelabelJobImages)
			r.Get("/images/{jobImageID}/compare5", s.getPrelabelJobImageCompare5)
			r.Get("/annotations", s.listPrelabelJobAnnotations)
			r.Post("/annotations/{annID}/activate", s.activatePrelabelJobAnnotation)
			r.Post("/recompute-boxes", s.recomputePrelabelJobBoxes)
			r.Post("/vlm-relabel", s.startPrelabelJobVLMRelabel)
			r.Post("/sync-review", s.syncPrelabelJobReview)
			r.Get("/report", s.getPrelabelJobReport)
			r.Get("/artifacts/{kind}/{fileName}", s.getPrelabelJobArtifact)
			r.Post("/exports", s.createPrelabelJobExport)
			r.Get("/exports/{token}", s.downloadPrelabelJobExport)
		})
	})

	r.Route("/services", func(r chi.Router) {
		r.Get("/", s.listPrelabelServices)
		r.Post("/", s.createPrelabelService)
		r.Get("/nodes", s.listPrelabelServeNodes)
		r.Route("/{serviceID}", func(r chi.Router) {
			r.Get("/", s.getPrelabelService)
			r.Patch("/", s.updatePrelabelService)
			r.Delete("/", s.deletePrelabelService)
			r.Post("/start", s.startPrelabelService)
			r.Post("/stop", s.stopPrelabelService)
			r.Post("/restart", s.restartPrelabelService)
			r.Post("/rotate-key", s.rotatePrelabelServiceKey)
			r.Post("/reveal-key", s.revealPrelabelServiceKey)
			// Reverse-proxy endpoints forwarding directly to the trainer node's open HTTP port.
			r.Get("/health", s.proxyPrelabelService("health"))
			r.Get("/info", s.proxyPrelabelService("info"))
			r.Get("/docs", s.proxyPrelabelService("docs"))
			r.Post("/predict", s.proxyPrelabelService("predict"))
			r.Post("/v1/predict", s.proxyPrelabelService("v1/predict"))
			r.Post("/memory-bank", s.proxyPrelabelService("memory-bank"))
			r.Delete("/memory-bank", s.proxyPrelabelService("memory-bank"))
		})
	})
}

func (s *server) prelabelError(w http.ResponseWriter, r *http.Request, err error) {
	var pe *prelabel.Error
	if errors.As(err, &pe) {
		status, code := prelabelErrorStatus(pe.Kind)
		writeError(w, status, code, pe.Message)
		return
	}
	s.unexpectedError(w, r, err)
}

func prelabelErrorStatus(kind error) (int, string) {
	switch kind {
	case prelabel.ErrNotFound:
		return http.StatusNotFound, codeNotFound
	case prelabel.ErrInvalid:
		return http.StatusUnprocessableEntity, codeValidationFailed
	case prelabel.ErrConflict:
		return http.StatusConflict, codeConflict
	case prelabel.ErrBadRequest:
		return http.StatusBadRequest, codeBadRequest
	case prelabel.ErrInsufficientStorage:
		return http.StatusInsufficientStorage, codeInsufficientStorage
	case prelabel.ErrUploadOffsetMismatch:
		return http.StatusConflict, codeUploadOffsetMismatch
	}
	return http.StatusInternalServerError, codeInternal
}

func decodeJSONWithLimit(w http.ResponseWriter, r *http.Request, dst any, limit int64) bool {
	body := http.MaxBytesReader(w, r.Body, limit)
	dec := json.NewDecoder(body)
	if err := dec.Decode(dst); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "请求内容过大")
			return false
		}
		badRequest(w, msgMalformedRequest)
		return false
	}
	return true
}

func (s *server) listPrelabelPresets(w http.ResponseWriter, _ *http.Request) {
	items := s.prelabel.ListPresets()
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) listPrelabelModels(w http.ResponseWriter, r *http.Request) {
	items, err := s.prelabel.ListModels(r.Context())
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

// ---- VLM presets ----

func (s *server) listPrelabelVLMPresets(w http.ResponseWriter, r *http.Request) {
	items, err := s.prelabel.ListVLMPresets(r.Context())
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createPrelabelVLMPreset(w http.ResponseWriter, r *http.Request) {
	var req prelabel.CreateVLMPresetInput
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.prelabel.CreateVLMPreset(r.Context(), req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, p)
}

func (s *server) updatePrelabelVLMPreset(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "presetID", "VLM 预设不存在")
	if !ok {
		return
	}
	var req prelabel.UpdateVLMPresetInput
	if !decodeJSON(w, r, &req) {
		return
	}
	p, err := s.prelabel.UpdateVLMPreset(r.Context(), id, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *server) deletePrelabelVLMPreset(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "presetID", "VLM 预设不存在")
	if !ok {
		return
	}
	if err := s.prelabel.DeleteVLMPreset(r.Context(), id); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) testPrelabelVLM(w http.ResponseWriter, r *http.Request) {
	var req prelabel.VLMTestInput
	if !decodeJSON(w, r, &req) {
		return
	}
	res, err := s.prelabel.TestVLM(r.Context(), req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) testPrelabelVLMPreset(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "presetID", "VLM 预设不存在")
	if !ok {
		return
	}
	res, err := s.prelabel.TestVLM(r.Context(), prelabel.VLMTestInput{PresetID: id})
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

// ---- Weights ----

func (s *server) startPrelabelWeightUpload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	var req prelabel.StartWeightUploadInput
	if !decodeJSON(w, r, &req) {
		return
	}
	up, err := s.prelabel.StartWeightUpload(r.Context(), modelKey, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, up)
}

func (s *server) getPrelabelWeightUpload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	uploadID, ok := pathIDOr404(w, r, "uploadID", "权重上传记录不存在")
	if !ok {
		return
	}
	up, err := s.prelabel.GetWeightUpload(r.Context(), modelKey, uploadID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, up)
}

func (s *server) putPrelabelWeightChunk(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	uploadID, ok := pathIDOr404(w, r, "uploadID", "权重上传记录不存在")
	if !ok {
		return
	}
	rawOff := strings.TrimSpace(r.URL.Query().Get("offset"))
	offset, err := strconv.ParseInt(rawOff, 10, 64)
	if err != nil || offset < 0 {
		badRequest(w, "缺少或无效的 offset 参数")
		return
	}
	up, err := s.prelabel.AppendWeightChunk(r.Context(), modelKey, uploadID, offset, http.MaxBytesReader(w, r.Body, maxWeightChunkUpload+1))
	if err != nil {
		// Drain unread bytes so browsers receive the error cleanly.
		_, _ = io.Copy(io.Discard, io.LimitReader(r.Body, 4<<20))
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, up)
}

func (s *server) commitPrelabelWeightUpload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	uploadID, ok := pathIDOr404(w, r, "uploadID", "权重上传记录不存在")
	if !ok {
		return
	}
	up, err := s.prelabel.CommitWeightUpload(r.Context(), modelKey, uploadID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, up)
}

func (s *server) cancelPrelabelWeightUpload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	uploadID, ok := pathIDOr404(w, r, "uploadID", "权重上传记录不存在")
	if !ok {
		return
	}
	up, err := s.prelabel.CancelWeightUpload(r.Context(), modelKey, uploadID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, up)
}

func (s *server) deletePrelabelWeights(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	if err := s.prelabel.DeleteModelWeights(r.Context(), modelKey); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) startPrelabelWeightDownload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	var req struct {
		Source string `json:"source"`
	}
	if r.ContentLength != 0 {
		_ = decodeJSON(w, r, &req)
	}
	wd, err := s.prelabel.StartWeightDownload(r.Context(), modelKey, req.Source)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusAccepted, wd)
}

func (s *server) getPrelabelWeightDownload(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	downloadID, ok := pathIDOr404(w, r, "downloadID", "权重下载任务不存在")
	if !ok {
		return
	}
	wd, err := s.prelabel.GetWeightDownload(r.Context(), modelKey, downloadID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, wd)
}

// ---- Standalone model invocations ----

func (s *server) invokePrelabelModel(w http.ResponseWriter, r *http.Request) {
	modelKey := chi.URLParam(r, "modelKey")
	var req prelabel.InvokeInput
	if !decodeJSONWithLimit(w, r, &req, maxPrelabelPayloadBytes) {
		return
	}
	inv, err := s.prelabel.InvokeModel(r.Context(), modelKey, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	status := http.StatusOK
	if inv.Status == prelabel.StatusQueued || inv.Status == prelabel.StatusRunning {
		status = http.StatusAccepted
	}
	writeJSON(w, status, inv)
}

func (s *server) listPrelabelInvocations(w http.ResponseWriter, r *http.Request) {
	limit, ok := intParam(w, r, "limit", 20, 1, 100)
	if !ok {
		return
	}
	items, err := s.prelabel.ListInvocations(r.Context(), r.URL.Query().Get("model"), limit)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) getPrelabelInvocation(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "invocationID", "单图调用记录不存在")
	if !ok {
		return
	}
	inv, err := s.prelabel.GetInvocation(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, inv)
}

// ---- Batch pre-annotation jobs ----

func (s *server) listPrelabelJobs(w http.ResponseWriter, r *http.Request) {
	q := prelabel.ListJobsQuery{
		Search: strings.TrimSpace(r.URL.Query().Get("q")),
		Status: strings.TrimSpace(r.URL.Query().Get("status")),
	}
	if v := strings.TrimSpace(r.URL.Query().Get("project_id")); v != "" {
		id, err := strconv.ParseInt(v, 10, 64)
		if err != nil || id <= 0 {
			badRequest(w, "project_id 参数无效")
			return
		}
		q.ProjectID = id
	}
	if v := strings.TrimSpace(r.URL.Query().Get("dataset_id")); v != "" {
		id, err := strconv.ParseInt(v, 10, 64)
		if err != nil || id <= 0 {
			badRequest(w, "dataset_id 参数无效")
			return
		}
		q.DatasetID = id
	}
	items, err := s.prelabel.ListJobs(r.Context(), q)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createPrelabelJob(w http.ResponseWriter, r *http.Request) {
	var req prelabel.CreateJobInput
	if !decodeJSON(w, r, &req) {
		return
	}
	job, err := s.prelabel.CreateJob(r.Context(), req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *server) getPrelabelJob(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	job, err := s.prelabel.GetJob(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *server) updatePrelabelJob(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	var req prelabel.UpdateJobInput
	if !decodeJSON(w, r, &req) {
		return
	}
	job, err := s.prelabel.UpdateJob(r.Context(), id, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *server) deletePrelabelJob(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	if err := s.prelabel.DeleteJob(r.Context(), id); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) cancelPrelabelJob(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	job, err := s.prelabel.CancelJob(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *server) retryPrelabelJob(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	job, err := s.prelabel.RetryJob(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *server) listPrelabelJobImages(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	offset, ok := intParam(w, r, "offset", 0, 0, 10_000_000)
	if !ok {
		return
	}
	limit, ok := intParam(w, r, "limit", 60, 1, 200)
	if !ok {
		return
	}
	items, total, err := s.prelabel.ListJobImages(r.Context(), id, prelabel.JobImagesQuery{
		Offset: offset,
		Limit:  limit,
		Role:   strings.TrimSpace(r.URL.Query().Get("role")),
		Filter: strings.TrimSpace(r.URL.Query().Get("filter")),
		Sort:   strings.TrimSpace(r.URL.Query().Get("sort")),
		Search: strings.TrimSpace(r.URL.Query().Get("q")),
	})
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, total))
}

func (s *server) getPrelabelJobArtifact(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	kind := chi.URLParam(r, "kind")
	fileName := chi.URLParam(r, "fileName")
	f, fi, err := s.prelabel.OpenJobArtifact(id, kind, fileName)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	defer f.Close()
	lowerName := strings.ToLower(fi.Name())
	if kind == "review_panels" || strings.HasSuffix(lowerName, ".jpg") || strings.HasSuffix(lowerName, ".jpeg") {
		w.Header().Set("Content-Type", "image/jpeg")
	} else {
		w.Header().Set("Content-Type", "image/png")
	}
	w.Header().Set("Cache-Control", "private, max-age=3600")
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) getPrelabelJobImageCompare5(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	imgID, ok := pathIDOr404(w, r, "jobImageID", "预标注图片不存在")
	if !ok {
		return
	}
	panelW, ok := intParam(w, r, "panel_width", 360, 160, 640)
	if !ok {
		return
	}
	data, err := s.prelabel.RenderCompare5JPEG(r.Context(), jobID, imgID, panelW)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.Header().Set("Content-Type", "image/jpeg")
	w.Header().Set("Cache-Control", "private, max-age=60")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (s *server) listPrelabelJobAnnotations(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	items, err := s.prelabel.ListJobAnnotations(r.Context(), jobID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) activatePrelabelJobAnnotation(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	annID, ok := pathIDOr404(w, r, "annID", "标注版本不存在")
	if !ok {
		return
	}
	job, err := s.prelabel.ActivateJobAnnotation(r.Context(), jobID, annID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *server) recomputePrelabelJobBoxes(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	var req prelabel.RecomputeBoxesInput
	if r.ContentLength != 0 {
		if !decodeJSON(w, r, &req) {
			return
		}
	}
	ann, err := s.prelabel.RecomputeJobBoxes(r.Context(), jobID, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, ann)
}

func (s *server) startPrelabelJobVLMRelabel(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	var req prelabel.VLMRelabelInput
	if r.ContentLength != 0 {
		if !decodeJSON(w, r, &req) {
			return
		}
	}
	job, err := s.prelabel.StartJobVLMRelabel(r.Context(), jobID, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *server) syncPrelabelJobReview(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	var req prelabel.SyncReviewInput
	if r.ContentLength != 0 {
		if !decodeJSON(w, r, &req) {
			return
		}
	}
	ref, err := s.prelabel.SyncJobReviewFromAnnotation(r.Context(), jobID, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, ref)
}

func (s *server) getPrelabelJobReport(w http.ResponseWriter, r *http.Request) {
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	htmlBytes, err := s.prelabel.RenderJobHTMLReport(r.Context(), jobID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(htmlBytes)
}

func (s *server) createPrelabelJobExport(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	what := strings.TrimSpace(r.URL.Query().Get("what"))
	if what == "" && r.ContentLength != 0 {
		var body struct {
			What string `json:"what"`
		}
		if json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&body) == nil && body.What != "" {
			what = strings.TrimSpace(body.What)
		}
	}
	ticket, err := s.prelabel.CreateExportWithOptions(r.Context(), id, what)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, ticket)
}

func (s *server) downloadPrelabelJobExport(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	token := chi.URLParam(r, "token")
	fileName, err := s.prelabel.LookupExport(id, token)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, fileName))
	if _, err := s.prelabel.StreamExport(r.Context(), id, token, w); err != nil {
		// Headers were already sent if streaming started; only log/ignore mid-stream errors.
		s.log.Warn("stream prelabel export failed", "job_id", id, "err", err)
	}
}

// ---- Persistent model services ----

func (s *server) listPrelabelServices(w http.ResponseWriter, r *http.Request) {
	q := prelabel.ListServicesQuery{
		Model:  strings.TrimSpace(r.URL.Query().Get("model")),
		Status: strings.TrimSpace(r.URL.Query().Get("status")),
	}
	if raw := strings.TrimSpace(r.URL.Query().Get("node_id")); raw != "" {
		id, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || id <= 0 {
			badRequest(w, "node_id 参数无效")
			return
		}
		q.NodeID = id
	}
	items, err := s.prelabel.ListServices(r.Context(), q)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) listPrelabelServeNodes(w http.ResponseWriter, r *http.Request) {
	items, err := s.prelabel.ListServeNodes(r.Context())
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) createPrelabelService(w http.ResponseWriter, r *http.Request) {
	var req prelabel.CreateServiceInput
	if !decodeJSON(w, r, &req) {
		return
	}
	svc, err := s.prelabel.CreateService(r.Context(), req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, svc)
}

func (s *server) getPrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.GetService(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) updatePrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	var req prelabel.UpdateServiceInput
	if !decodeJSON(w, r, &req) {
		return
	}
	svc, err := s.prelabel.UpdateService(r.Context(), id, req)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) deletePrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	if err := s.prelabel.DeleteService(r.Context(), id); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *server) startPrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.StartService(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) stopPrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.StopService(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) restartPrelabelService(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.RestartService(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) rotatePrelabelServiceKey(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.RotateServiceAPIKey(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) revealPrelabelServiceKey(w http.ResponseWriter, r *http.Request) {
	id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
	if !ok {
		return
	}
	svc, err := s.prelabel.RevealServiceAPIKey(r.Context(), id)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, svc)
}

func (s *server) proxyPrelabelService(subPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := pathIDOr404(w, r, "serviceID", "预标注模型服务不存在")
		if !ok {
			return
		}
		if err := s.prelabel.ProxyServiceRequest(r.Context(), w, r, id, subPath); err != nil {
			s.prelabelError(w, r, err)
		}
	}
}
