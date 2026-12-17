package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/inference"
)

// Interactive inference testing API:
//   - Browser: /api/v1/inference/{workers, predict, unload}
//   - Trainer node: /api/v1/compute/agent/inference/{poll, models/{modelID}/file, requests/{requestID}/{image, result}}

const maxPredictMultipartBytes = inference.MaxImageBytes + (2 << 20) // image cap + form overhead

func (s *server) inferenceRoutes(r chi.Router) {
	r.Get("/workers", s.listInferenceWorkers)
	r.Post("/predict", s.runInferencePredict)
	r.Post("/unload", s.unloadInferenceWorker)
}

func (s *server) agentInferenceRoutes(r chi.Router) {
	r.Route("/inference", func(r chi.Router) {
		r.Post("/poll", s.agentInferencePoll)
		r.Get("/models/{modelID}/file", s.agentInferenceModelFile)
		r.Route("/requests/{requestID}", func(r chi.Router) {
			r.Get("/image", s.agentInferenceRequestImage)
			r.Post("/result", s.agentInferenceRequestResult)
		})
	})
}

func (s *server) inferenceError(w http.ResponseWriter, r *http.Request, err error) {
	if errors.Is(err, context.Canceled) {
		return
	}
	var ie *inference.Error
	if errors.As(err, &ie) {
		status, code := inferenceErrorStatus(ie.Kind)
		if ie.Detail != "" && s.log != nil {
			s.log.Warn("inference request failed",
				"path", r.URL.Path, "code", code, "message", ie.Message, "detail", ie.Detail)
		}
		writeError(w, status, code, ie.Message)
		return
	}
	s.unexpectedError(w, r, err)
}

func inferenceErrorStatus(kind error) (int, string) {
	switch kind {
	case inference.ErrNotFound:
		return http.StatusNotFound, codeNotFound
	case inference.ErrInvalid:
		return http.StatusUnprocessableEntity, codeValidationFailed
	case inference.ErrBadRequest:
		return http.StatusBadRequest, codeBadRequest
	case inference.ErrConflict:
		return http.StatusConflict, codeConflict
	case inference.ErrUnavailable:
		return http.StatusServiceUnavailable, codeServiceUnavailable
	case inference.ErrTimeout:
		return http.StatusGatewayTimeout, codeTimeout
	case inference.ErrTooLarge:
		return http.StatusRequestEntityTooLarge, codePayloadTooLarge
	}
	return http.StatusInternalServerError, codeInternal
}

// ---- browser handlers ----

func (s *server) listInferenceWorkers(w http.ResponseWriter, r *http.Request) {
	res, err := s.inference.ListWorkers(r.Context())
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) runInferencePredict(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxPredictMultipartBytes)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "上传图片体积超出限制（单张最大 50 MiB）")
			return
		}
		badRequest(w, "请使用 multipart/form-data 上传图片与推理参数")
		return
	}
	if r.MultipartForm != nil {
		defer r.MultipartForm.RemoveAll()
	}

	file, hdr, err := r.FormFile("image")
	if err != nil {
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少图片文件字段 image")
		return
	}
	defer file.Close()

	imgBytes, err := io.ReadAll(io.LimitReader(file, inference.MaxImageBytes+1))
	if err != nil {
		badRequest(w, "读取上传图片失败")
		return
	}
	if len(imgBytes) > inference.MaxImageBytes {
		writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "单张图片大小不能超过 50 MiB")
		return
	}

	modelIDVal, err := parseRequiredInt64Field(r.FormValue("model_id"))
	if err != nil || modelIDVal <= 0 {
		writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "缺少有效的模型 ID（model_id）")
		return
	}

	in := inference.PredictInput{
		ModelID:     modelIDVal,
		ImageBytes:  imgBytes,
		FileName:    hdr.Filename,
		ContentType: hdr.Header.Get("Content-Type"),
		Postprocess: r.FormValue("postprocess"),
		Device:      r.FormValue("device"),
	}

	if raw := strings.TrimSpace(r.FormValue("conf")); raw != "" {
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "置信度阈值 conf 格式无效")
			return
		}
		in.Conf = &v
	}
	if raw := strings.TrimSpace(r.FormValue("iou")); raw != "" {
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "IoU 阈值 iou 格式无效")
			return
		}
		in.IoU = &v
	}
	if raw := strings.TrimSpace(r.FormValue("max_det")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "最大检测数 max_det 格式无效")
			return
		}
		in.MaxDet = &v
	}
	if raw := strings.TrimSpace(r.FormValue("node_id")); raw != "" && !strings.EqualFold(raw, "auto") && raw != "0" {
		v, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || v < 0 {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "节点 ID（node_id）格式无效")
			return
		}
		in.NodeID = v
	}
	if raw := strings.TrimSpace(r.FormValue("imgsz")); raw != "" && !strings.EqualFold(raw, "auto") {
		dims, ok := parseFormImgSize(raw)
		if !ok {
			writeError(w, http.StatusUnprocessableEntity, codeValidationFailed, "输入尺寸 imgsz 应为整数或 高,宽（如 640 或 640,640）")
			return
		}
		in.ImgSize = dims
	}

	// Release any multipart temp file on disk immediately before blocking on GPU inference.
	_ = file.Close()
	if r.MultipartForm != nil {
		_ = r.MultipartForm.RemoveAll()
	}

	res, err := s.inference.Predict(r.Context(), in)
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

type unloadInferenceRequest struct {
	NodeID int64 `json:"node_id"`
}

func (s *server) unloadInferenceWorker(w http.ResponseWriter, r *http.Request) {
	var req unloadInferenceRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	res, err := s.inference.Unload(r.Context(), req.NodeID)
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

// ---- agent handlers ----

func (s *server) agentInferenceNode(w http.ResponseWriter, r *http.Request, bodyNodeKey string) (int64, bool) {
	key := strings.TrimSpace(bodyNodeKey)
	if key == "" {
		key = strings.TrimSpace(r.Header.Get(nodeKeyHeader))
	}
	if key == "" {
		badRequest(w, "缺少请求头 "+nodeKeyHeader)
		return 0, false
	}
	return s.agentNode(w, r, key)
}

func (s *server) agentInferencePoll(w http.ResponseWriter, r *http.Request) {
	var req inference.AgentPollInput
	if !decodeJSON(w, r, &req) {
		return
	}
	nodeID, ok := s.agentInferenceNode(w, r, req.NodeKey)
	if !ok {
		return
	}
	cmd, err := s.inference.AgentPoll(r.Context(), nodeID, req)
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, inference.AgentPollResponse{Command: cmd})
}

func (s *server) agentInferenceModelFile(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentInferenceNode(w, r, "")
	if !ok {
		return
	}
	s.inference.TouchWorker(nodeID)
	id, ok := modelID(w, r)
	if !ok {
		return
	}
	f, err := s.inference.OpenAgentModelFile(r.Context(), id)
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	serveModelFile(w, r, f)
}

func (s *server) agentInferenceRequestImage(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentInferenceNode(w, r, "")
	if !ok {
		return
	}
	reqID := strings.TrimSpace(chi.URLParam(r, "requestID"))
	if reqID == "" {
		notFoundMessage(w, "推理请求不存在")
		return
	}
	raw, ct, err := s.inference.AgentRequestImage(nodeID, reqID)
	if err != nil {
		s.inferenceError(w, r, err)
		return
	}
	w.Header().Set("Content-Type", ct)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(raw)
}

func (s *server) agentInferenceRequestResult(w http.ResponseWriter, r *http.Request) {
	nodeID, ok := s.agentInferenceNode(w, r, "")
	if !ok {
		return
	}
	reqID := strings.TrimSpace(chi.URLParam(r, "requestID"))
	if reqID == "" {
		notFoundMessage(w, "推理请求不存在")
		return
	}
	// Segment polygons for high-res images with 300+ detections can be several MB.
	r.Body = http.MaxBytesReader(w, r.Body, 32<<20)
	var req inference.AgentResultInput
	dec := json.NewDecoder(r.Body)
	err := dec.Decode(&req)
	if err == nil && dec.More() {
		err = errors.New("trailing data after the JSON value")
	}
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "推理结果体积超出上限")
			return
		}
		badRequest(w, msgMalformedRequest)
		return
	}
	if err := s.inference.AgentReportResult(nodeID, reqID, req); err != nil {
		s.inferenceError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func parseRequiredInt64Field(raw string) (int64, error) {
	return strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
}

func parseFormImgSize(raw string) ([]int, bool) {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "[") {
		var arr []int
		if err := json.Unmarshal([]byte(s), &arr); err != nil || len(arr) == 0 || len(arr) > 2 {
			return nil, false
		}
		return arr, true
	}
	parts := strings.FieldsFunc(s, func(r rune) bool { return r == ',' || r == 'x' || r == 'X' || r == '×' })
	if len(parts) == 0 || len(parts) > 2 {
		return nil, false
	}
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil {
			return nil, false
		}
		out = append(out, v)
	}
	return out, true
}
