package httpapi

import (
	"net/http"
	"strconv"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

// Training node callbacks for intelligent pre-annotation, mounted under
// /api/v1/compute/agent/prelabel (behind requireNodeToken).
func (s *server) agentPrelabelRoutes(r chi.Router) {
	r.Route("/prelabel", func(r chi.Router) {
		r.Post("/capabilities", s.agentPrelabelCapabilities)
		r.Get("/dataset-images/{datasetID}/{imageID}/file", s.agentPrelabelDatasetImage)
		r.Get("/weights/{modelKey}", s.agentPrelabelWeightList)
		r.Get("/weights/{modelKey}/file", s.agentPrelabelWeightFile)

		r.Route("/jobs/{jobID}", func(r chi.Router) {
			r.Get("/step-images/{file}", s.agentPrelabelStepImageFile)
			r.Get("/step-ok-images/{file}", s.agentPrelabelStepOKImageFile)
			r.Get("/artifacts/{kind}/{file}", s.agentPrelabelJobArtifact)
			r.Route("/steps/{stepIndex}", func(r chi.Router) {
				r.Get("/model", s.agentPrelabelStepModel)
				r.Get("/images", s.agentPrelabelStepImages)
				r.Post("/progress", s.agentPrelabelStepProgress)
				r.Post("/ok-results", s.agentPrelabelStepOKResults)
				r.Post("/results", s.agentPrelabelStepResults)
				r.Post("/complete", s.agentPrelabelStepComplete)
				r.Post("/fail", s.agentPrelabelStepFail)
			})
		})

		r.Route("/invocations/{invocationID}", func(r chi.Router) {
			r.Get("/model", s.agentPrelabelInvokeModel)
			r.Post("/complete", s.agentPrelabelInvokeComplete)
			r.Post("/fail", s.agentPrelabelInvokeFail)
		})

		r.Route("/weight-downloads/{downloadID}", func(r chi.Router) {
			r.Post("/progress", s.agentPrelabelWeightDownloadProgress)
			r.Post("/complete", s.agentPrelabelWeightDownloadComplete)
			r.Post("/fail", s.agentPrelabelWeightDownloadFail)
		})

		r.Route("/services", func(r chi.Router) {
			r.Get("/desired", s.agentPrelabelServicesDesired)
			r.Post("/status", s.agentPrelabelServicesStatus)
		})
	})
}

func (s *server) agentPrelabelNode(w http.ResponseWriter, r *http.Request) (int64, bool) {
	key := r.Header.Get(nodeKeyHeader)
	if key == "" {
		badRequest(w, "缺少请求头 "+nodeKeyHeader)
		return 0, false
	}
	return s.agentNode(w, r, key)
}

func (s *server) agentPrelabelCapabilities(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	var req prelabel.NodeCapabilitiesInput
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.prelabel.ReportCapabilities(r.Context(), nodeID, req); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelDatasetImage(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	datasetID, ok := pathIDOr404(w, r, "datasetID", "数据集不存在")
	if !ok {
		return
	}
	imageID, ok := pathIDOr404(w, r, "imageID", "图片不存在")
	if !ok {
		return
	}
	f, err := s.datasets.OpenImage(r.Context(), datasetID, imageID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	serveImageFile(w, r, f)
}

func (s *server) agentPrelabelWeightList(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	modelKey := chi.URLParam(r, "modelKey")
	files, err := s.prelabel.ListWeightFiles(modelKey)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(files, len(files)))
}

func (s *server) agentPrelabelWeightFile(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	rel := r.URL.Query().Get("path")
	f, fi, err := s.prelabel.OpenWeightFile(rel)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", "application/octet-stream")
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) agentPrelabelStepParams(w http.ResponseWriter, r *http.Request) (jobID int64, stepIdx int, nodeID int64, ok bool) {
	nodeID, ok = s.agentPrelabelNode(w, r)
	if !ok {
		return 0, 0, 0, false
	}
	jobID, ok = pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return 0, 0, 0, false
	}
	idx, err := strconv.Atoi(chi.URLParam(r, "stepIndex"))
	if err != nil || idx < 0 {
		notFoundMessage(w, "步骤序号无效")
		return 0, 0, 0, false
	}
	return jobID, idx, nodeID, true
}

func (s *server) agentPrelabelStepModel(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	f, err := s.prelabel.OpenStepModel(r.Context(), jobID, stepIdx, nodeID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	serveModelFile(w, r, f)
}

func (s *server) agentPrelabelStepImages(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var after int64
	if v := r.URL.Query().Get("after"); v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil || n < 0 {
			badRequest(w, "参数 after 无效")
			return
		}
		after = n
	}
	limit, ok := intParam(w, r, "limit", 200, 1, 500)
	if !ok {
		return
	}
	page, err := s.prelabel.ListStepImages(r.Context(), jobID, stepIdx, nodeID, after, limit)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, page)
}

func (s *server) agentPrelabelStepProgress(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var req struct {
		Stage string `json:"stage"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	lease, err := s.prelabel.ReportStepProgress(r.Context(), jobID, stepIdx, nodeID, req.Stage)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, leaseResponse{LeaseSeconds: lease})
}

func (s *server) agentPrelabelStepImageFile(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	file := chi.URLParam(r, "file")
	f, fi, err := s.prelabel.OpenAgentJobArtifact(jobID, "step_images", file)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", "image/png")
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) agentPrelabelStepOKImageFile(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	file := chi.URLParam(r, "file")
	f, fi, err := s.prelabel.OpenAgentJobArtifact(jobID, "step_ok_images", file)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", "image/png")
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) agentPrelabelJobArtifact(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.agentPrelabelNode(w, r); !ok {
		return
	}
	jobID, ok := pathIDOr404(w, r, "jobID", "预标注任务不存在")
	if !ok {
		return
	}
	kind := chi.URLParam(r, "kind")
	file := chi.URLParam(r, "file")
	f, fi, err := s.prelabel.OpenAgentJobArtifact(jobID, kind, file)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	defer f.Close()
	if kind == "masks" || kind == "heatmaps" {
		w.Header().Set("Content-Type", "image/png")
	} else {
		w.Header().Set("Content-Type", "application/octet-stream")
	}
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func (s *server) agentPrelabelStepOKResults(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var req struct {
		Results []prelabel.StepOKResultItem `json:"results"`
	}
	if !decodeJSONWithLimit(w, r, &req, maxPrelabelPayloadBytes) {
		return
	}
	receipt, err := s.prelabel.SubmitStepOKResults(r.Context(), jobID, stepIdx, nodeID, req.Results)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

func (s *server) agentPrelabelStepResults(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var req struct {
		Results []prelabel.StepResultItem `json:"results"`
	}
	if !decodeJSONWithLimit(w, r, &req, maxPrelabelPayloadBytes) {
		return
	}
	receipt, err := s.prelabel.SubmitStepResults(r.Context(), jobID, stepIdx, nodeID, req.Results)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

func (s *server) agentPrelabelStepComplete(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var req prelabel.StepSummary
	if r.ContentLength != 0 {
		if !decodeJSON(w, r, &req) {
			return
		}
	}
	if err := s.prelabel.CompleteStep(r.Context(), jobID, stepIdx, nodeID, req); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelStepFail(w http.ResponseWriter, r *http.Request) {
	jobID, stepIdx, nodeID, ok := s.agentPrelabelStepParams(w, r)
	if !ok {
		return
	}
	var req struct {
		Error     string `json:"error"`
		Detail    string `json:"detail"`
		Retryable bool   `json:"retryable"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.prelabel.FailStep(r.Context(), jobID, stepIdx, nodeID, req.Error, req.Detail, req.Retryable); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelInvokeModel(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	invID, ok := pathIDOr404(w, r, "invocationID", "单图调用记录不存在")
	if !ok {
		return
	}
	f, err := s.prelabel.OpenInvokeModel(r.Context(), invID, nodeID)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	serveModelFile(w, r, f)
}

func (s *server) agentPrelabelInvokeComplete(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	invID, ok := pathIDOr404(w, r, "invocationID", "单图调用记录不存在")
	if !ok {
		return
	}
	var req prelabel.InvokeResult
	if !decodeJSONWithLimit(w, r, &req, maxPrelabelPayloadBytes) {
		return
	}
	if err := s.prelabel.CompleteInvocation(r.Context(), invID, nodeID, req); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelInvokeFail(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	invID, ok := pathIDOr404(w, r, "invocationID", "单图调用记录不存在")
	if !ok {
		return
	}
	var req struct {
		Error     string `json:"error"`
		Detail    string `json:"detail"`
		Retryable bool   `json:"retryable"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.prelabel.FailInvocation(r.Context(), invID, nodeID, req.Error, req.Detail, req.Retryable); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelWeightDownloadProgress(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	dlID, ok := pathIDOr404(w, r, "downloadID", "权重下载任务不存在")
	if !ok {
		return
	}
	var req struct {
		Stage         string `json:"stage"`
		Message       string `json:"message"`
		ProgressBytes int64  `json:"progress_bytes"`
		TotalBytes    int64  `json:"total_bytes"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	lease, err := s.prelabel.ReportWeightDownloadProgress(r.Context(), dlID, nodeID, req.Stage, req.Message, req.ProgressBytes, req.TotalBytes)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, leaseResponse{LeaseSeconds: lease})
}

func (s *server) agentPrelabelWeightDownloadComplete(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	dlID, ok := pathIDOr404(w, r, "downloadID", "权重下载任务不存在")
	if !ok {
		return
	}
	var req struct {
		Message string `json:"message"`
	}
	if r.ContentLength != 0 {
		_ = decodeJSON(w, r, &req)
	}
	if err := s.prelabel.CompleteWeightDownload(r.Context(), dlID, nodeID, req.Message); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelWeightDownloadFail(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	dlID, ok := pathIDOr404(w, r, "downloadID", "权重下载任务不存在")
	if !ok {
		return
	}
	var req struct {
		Error     string `json:"error"`
		Detail    string `json:"detail"`
		Retryable bool   `json:"retryable"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	if err := s.prelabel.FailWeightDownload(r.Context(), dlID, nodeID, req.Error, req.Detail, req.Retryable); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *server) agentPrelabelServicesDesired(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	boot := r.URL.Query().Get("boot") == "1" || r.URL.Query().Get("boot") == "true"
	if !boot {
		waitSec, ok := intParam(w, r, "wait_seconds", 0, 0, 25)
		if !ok {
			return
		}
		if waitSec > 0 {
			s.prelabel.WaitNodeServiceChange(r.Context(), nodeID, time.Duration(waitSec)*time.Second)
		}
	}
	items, err := s.prelabel.GetNodeDesiredServices(r.Context(), nodeID, boot)
	if err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) agentPrelabelServicesStatus(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentPrelabelNode(w, r)
	if !ok {
		return
	}
	var req prelabel.AgentServiceStatusBatch
	if !decodeJSONWithLimit(w, r, &req, maxPrelabelPayloadBytes) {
		return
	}
	if err := s.prelabel.ReportNodeServicesStatus(r.Context(), nodeID, req); err != nil {
		s.prelabelError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
