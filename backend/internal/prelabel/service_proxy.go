package prelabel

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

func (s *Service) serviceHTTPClient() *http.Client {
	if s.httpClient != nil {
		return s.httpClient
	}
	return &http.Client{Timeout: 5 * time.Minute}
}

// ProxyServiceRequest forwards an HTTP call from the platform gateway
// (/api/v1/prelabel/services/{id}/<subpath>) to the trainer node's open port.
func (s *Service) ProxyServiceRequest(ctx context.Context, w http.ResponseWriter, r *http.Request, serviceID int64, subPath string) error {
	svc, _, err := s.getServiceWithSecret(ctx, serviceID)
	if err != nil {
		return err
	}
	if svc.Status != ServiceStatusRunning {
		return newError(ErrConflict, "模型服务当前状态为 %s，尚未就绪运行", svc.Status)
	}
	base, err := serviceInternalBaseURL(svc)
	if err != nil {
		return err
	}
	cleanSub := "/" + strings.TrimLeft(strings.TrimSpace(subPath), "/")
	targetURL := base + cleanSub
	if r.URL.RawQuery != "" {
		targetURL += "?" + r.URL.RawQuery
	}

	var bodyReader io.Reader
	var contentLen int64
	if r.Body != nil && r.Method != http.MethodGet && r.Method != http.MethodHead {
		if r.ContentLength >= 0 {
			bodyReader = r.Body
			contentLen = r.ContentLength
		} else {
			// Buffer chunked requests up to 64 MiB so upstream HTTP/1.0/1.1 servers always get Content-Length.
			buf, rerr := io.ReadAll(io.LimitReader(r.Body, (64<<20)+1))
			if rerr != nil {
				return rerr
			}
			if len(buf) > 64<<20 {
				return &Error{Kind: ErrInvalid, Message: "请求体过大（上限 64 MiB）"}
			}
			bodyReader = bytes.NewReader(buf)
			contentLen = int64(len(buf))
		}
	}

	req, err := http.NewRequestWithContext(ctx, r.Method, targetURL, bodyReader)
	if err != nil {
		return err
	}
	if bodyReader != nil {
		req.ContentLength = contentLen
	}
	if ct := r.Header.Get("Content-Type"); ct != "" {
		req.Header.Set("Content-Type", ct)
	}
	if acc := r.Header.Get("Accept"); acc != "" {
		req.Header.Set("Accept", acc)
	}
	if auth := r.Header.Get("Authorization"); auth != "" {
		req.Header.Set("Authorization", auth)
	}
	if key := r.Header.Get("X-API-Key"); key != "" {
		req.Header.Set("X-API-Key", key)
	}

	resp, err := s.serviceHTTPClient().Do(req)
	if err != nil {
		return newError(ErrConflict, "无法连接训练节点开放端口（%s）：%s", base, err.Error())
	}
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
	return nil
}

type servedPredictPayload struct {
	ImageB64    string         `json:"image_b64"`
	Boxes       []Box          `json:"boxes,omitempty"`
	Points      [][2]float64   `json:"points,omitempty"`
	Params      map[string]any `json:"params,omitempty"`
	OKImagesB64 []string       `json:"ok_images_b64,omitempty"`
}

type servedPredictResponse struct {
	OK              bool           `json:"ok"`
	Error           string         `json:"error,omitempty"`
	Model           string         `json:"model,omitempty"`
	Device          string         `json:"device,omitempty"`
	Width           int            `json:"width,omitempty"`
	Height          int            `json:"height,omitempty"`
	Boxes           []Box          `json:"boxes"`
	Points          [][2]float64   `json:"points,omitempty"`
	MasksB64        []string       `json:"masks_b64,omitempty"`
	MaxScore        *float64       `json:"max_score,omitempty"`
	HeatmapB64      string         `json:"heatmap_b64,omitempty"`
	RawHeatmapB64   string         `json:"raw_heatmap_b64,omitempty"`
	RawHeatmapShape [2]int         `json:"raw_heatmap_shape,omitempty"`
	NearestOKIndex  *int           `json:"nearest_ok_index,omitempty"`
	NearestOKScore  *float64       `json:"nearest_ok_score,omitempty"`
	MaskOverlayB64  string         `json:"mask_overlay_b64,omitempty"`
	ElapsedSeconds  float64        `json:"elapsed_seconds,omitempty"`
	Scalars         map[string]any `json:"scalars,omitempty"`
	Meta            map[string]any `json:"meta,omitempty"`
}

// callServicePredict issues a direct HTTP POST /predict to a running resident model service.
func (s *Service) callServicePredict(
	ctx context.Context,
	svc ModelService,
	apiKey string,
	imageBytes []byte,
	boxes []Box,
	params map[string]any,
	okImagesBytes [][]byte,
) (servedPredictResponse, error) {
	return s.callServicePredictWithPoints(ctx, svc, apiKey, imageBytes, boxes, nil, params, okImagesBytes)
}

func (s *Service) callServicePredictWithPoints(
	ctx context.Context,
	svc ModelService,
	apiKey string,
	imageBytes []byte,
	boxes []Box,
	points [][2]float64,
	params map[string]any,
	okImagesBytes [][]byte,
) (servedPredictResponse, error) {
	base, err := serviceInternalBaseURL(svc)
	if err != nil {
		return servedPredictResponse{}, err
	}
	payload := servedPredictPayload{
		ImageB64: base64.StdEncoding.EncodeToString(imageBytes),
		Boxes:    boxes,
		Points:   points,
		Params:   params,
	}
	if len(okImagesBytes) > 0 {
		payload.OKImagesB64 = make([]string, 0, len(okImagesBytes))
		for _, raw := range okImagesBytes {
			payload.OKImagesB64 = append(payload.OKImagesB64, base64.StdEncoding.EncodeToString(raw))
		}
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return servedPredictResponse{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/predict", bytes.NewReader(body))
	if err != nil {
		return servedPredictResponse{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if svc.AuthEnabled && apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := s.serviceHTTPClient().Do(req)
	if err != nil {
		return servedPredictResponse{}, fmt.Errorf("连接常驻模型服务（%s）失败：%w", base, err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return servedPredictResponse{}, err
	}
	var out servedPredictResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		if resp.StatusCode >= 400 {
			return servedPredictResponse{}, fmt.Errorf("模型服务返回 HTTP %d：%s", resp.StatusCode, strings.TrimSpace(string(raw)))
		}
		return servedPredictResponse{}, fmt.Errorf("解析模型服务响应失败：%w", err)
	}
	if resp.StatusCode >= 400 || !out.OK {
		msg := strings.TrimSpace(out.Error)
		if msg == "" {
			msg = fmt.Sprintf("模型服务返回 HTTP %d", resp.StatusCode)
		}
		return servedPredictResponse{}, fmt.Errorf("%s", msg)
	}
	if out.Boxes == nil {
		out.Boxes = []Box{}
	}
	return out, nil
}

// callServiceMemoryBank updates a running DINOv2 / Anomalib service's OK memory bank before batch inference
// and returns any Stage 2 OK calibration metadata reported by the service.
func (s *Service) callServiceMemoryBank(ctx context.Context, svc ModelService, apiKey string, okImagesBytes [][]byte) (*CalibrationInfo, error) {
	base, err := serviceInternalBaseURL(svc)
	if err != nil {
		return nil, err
	}
	encoded := make([]string, 0, len(okImagesBytes))
	for _, raw := range okImagesBytes {
		encoded = append(encoded, base64.StdEncoding.EncodeToString(raw))
	}
	body, err := json.Marshal(map[string]any{"ok_images_b64": encoded})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/memory-bank", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if svc.AuthEnabled && apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := s.serviceHTTPClient().Do(req)
	if err != nil {
		return nil, fmt.Errorf("刷新模型服务 OK 记忆库失败：%w", err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("刷新模型服务 OK 记忆库失败（HTTP %d）：%s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var parsed struct {
		Calibration *CalibrationInfo `json:"calibration"`
	}
	if len(raw) > 2 && json.Unmarshal(raw, &parsed) == nil && parsed.Calibration != nil &&
		(parsed.Calibration.Threshold > 0 || parsed.Calibration.OKCount > 0) {
		return parsed.Calibration, nil
	}
	return nil, nil
}
