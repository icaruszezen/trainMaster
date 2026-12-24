package prelabel

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
)

func makeTestPNG(t *testing.T, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	return buf.Bytes()
}

func TestCatalogAndPresets(t *testing.T) {
	if len(ModelCatalog) != 15 {
		t.Fatalf("ModelCatalog has %d entries, want 15", len(ModelCatalog))
	}
	allModels := []string{
		ModelDINOv2, ModelDINOv3, ModelAnomalib, ModelMuSc,
		ModelLLMDet, ModelGroundingDINO, ModelYOLOE26, ModelWeVisOne, ModelLocateAnything,
		ModelSAM2, ModelSAM3, ModelVLM, ModelOpenCV, ModelYOLO, ModelDomainGroup,
	}
	for _, key := range allModels {
		spec, ok := FindModelSpec(key)
		if !ok {
			t.Errorf("missing model %q in catalog", key)
			continue
		}
		wantHeatmap := key == ModelDINOv2 || key == ModelDINOv3 || key == ModelAnomalib || key == ModelMuSc || key == ModelOpenCV
		if spec.ProducesHeatmaps != wantHeatmap {
			t.Errorf("model %q ProducesHeatmaps=%v want %v", key, spec.ProducesHeatmaps, wantHeatmap)
		}
		wantMasks := key == ModelSAM2 || key == ModelSAM3 || key == ModelYOLOE26 || key == ModelWeVisOne || key == ModelOpenCV || key == ModelYOLO
		if ModelProducesMasks(key) != wantMasks {
			t.Errorf("model %q ModelProducesMasks=%v want %v", key, ModelProducesMasks(key), wantMasks)
		}
	}
	var localCount, vlmCount, localHeatmapCount int
	for _, preset := range RecommendedPresets {
		if preset.Category != "local" && preset.Category != "vlm" {
			t.Errorf("preset %q has invalid category %q", preset.Key, preset.Category)
		}
		hasVLM := false
		hasHeatmap := false
		steps := make([]PipelineStep, len(preset.Steps))
		for i, ps := range preset.Steps {
			if ps.Model == ModelVLM {
				hasVLM = true
			}
			if spec, ok := FindModelSpec(ps.Model); ok && spec.ProducesHeatmaps {
				hasHeatmap = true
			}
			steps[i] = PipelineStep{Model: ps.Model, Params: ps.Params}
		}
		if preset.UsesVLM != hasVLM {
			t.Errorf("preset %q UsesVLM=%v does not match steps hasVLM=%v", preset.Key, preset.UsesVLM, hasVLM)
		}
		if preset.ProducesHeatmaps != hasHeatmap {
			t.Errorf("preset %q ProducesHeatmaps=%v does not match steps hasHeatmap=%v", preset.Key, preset.ProducesHeatmaps, hasHeatmap)
		}
		if preset.UsesVLM {
			vlmCount++
		} else {
			localCount++
			if preset.ProducesHeatmaps {
				localHeatmapCount++
			}
		}
		norm, err := normalizePipeline(steps)
		if err != nil {
			t.Errorf("preset %q failed normalizePipeline: %v", preset.Key, err)
		}
		if len(norm) != len(preset.Steps) {
			t.Errorf("preset %q normalized len=%d want %d", preset.Key, len(norm), len(preset.Steps))
		}
	}
	if localCount < 8 {
		t.Errorf("expected at least 8 pure-local (non-VLM) presets, got %d", localCount)
	}
	if localHeatmapCount < 3 {
		t.Errorf("expected at least 3 pure-local heatmap presets (DINOv2 + Anomalib + MuSc), got %d", localHeatmapCount)
	}
	if vlmCount < 4 {
		t.Errorf("expected at least 4 VLM presets, got %d", vlmCount)
	}
}

func TestExtractStepAnomalyMeta(t *testing.T) {
	if score, model := extractStepAnomalyMeta(nil); score != nil || model != "" {
		t.Fatalf("expected nil score for empty stepOutputs, got %v %q", score, model)
	}
	outputs := map[string]json.RawMessage{
		"0": json.RawMessage(`{"model":"dinov2","max_score":0.73,"boxes":[]}`),
		"1": json.RawMessage(`{"model":"vlm","boxes":[]}`),
		"2": json.RawMessage(`{"model":"anomalib","max_score":0.89,"boxes":[]}`),
	}
	score, model := extractStepAnomalyMeta(outputs)
	if score == nil || *score != 0.89 || model != "anomalib" {
		t.Fatalf("extractStepAnomalyMeta got (%v, %q), want (0.89, anomalib)", score, model)
	}
}

func TestNormalizeInputBoxSource(t *testing.T) {
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceNone}, ModelSAM3); err == nil {
		t.Fatal("expected SAM 3 with box source none to fail validation")
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceNone}, ModelSAM2); err == nil {
		t.Fatal("expected SAM 2.1 with box source none to fail validation")
	}
	if _, err := normalizeInputBoxSourceForStep(InputBoxSource{Kind: BoxSourceNone}, PipelineStep{
		Model:  ModelSAM3,
		Params: map[string]any{"prompt_mode": "text", "text_prompt": "scratch"},
	}); err != nil {
		t.Fatalf("SAM 3 PCS text mode with box source none should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceDatasetBase}, ModelSAM3); err != nil {
		t.Fatalf("SAM 3 with dataset_base should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceDatasetBase}, ModelSAM2); err != nil {
		t.Fatalf("SAM 2.1 with dataset_base should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceNone}, ModelVLM); err != nil {
		t.Fatalf("VLM whole-image mode with none should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceReview, ReviewID: 0}, ModelVLM); err == nil {
		t.Fatal("expected BoxSourceReview without review_id to fail")
	}
	if StepRequiresOKSamples(ModelDINOv2, map[string]any{"batch_zero_shot": true}) {
		t.Fatal("DINOv2 SubspaceAD batch_zero_shot=true should not require OK samples")
	}
	if !StepRequiresOKSamples(ModelDINOv2, nil) {
		t.Fatal("DINOv2 default mode should require OK samples")
	}
	if StepRequiresOKSamples(ModelMuSc, nil) {
		t.Fatal("MuSc should never require OK samples")
	}
}

func TestMaskAPIKey(t *testing.T) {
	if got := maskAPIKey(""); got != "" {
		t.Errorf("empty key masked as %q", got)
	}
	if got := maskAPIKey("short"); got != "****" {
		t.Errorf("short key masked as %q, want ****", got)
	}
	if got := maskAPIKey("sk-1234567890abcd"); got != "sk-1****abcd" {
		t.Errorf("long key masked as %q, want sk-1****abcd", got)
	}
}

func TestBuildReviewPanelAndVLMVoting(t *testing.T) {
	targetBytes := makeTestPNG(t, 200, 160, color.RGBA{R: 180, G: 180, B: 180, A: 255})
	refBytes := makeTestPNG(t, 200, 160, color.RGBA{R: 175, G: 175, B: 175, A: 255})
	targetImg, err := decodeImageBytes(targetBytes)
	if err != nil {
		t.Fatalf("decode target: %v", err)
	}
	refImg, err := decodeImageBytes(refBytes)
	if err != nil {
		t.Fatalf("decode ref: %v", err)
	}

	panel3, err := buildReviewPanel(targetImg, refImg, Box{X1: 40, Y1: 30, X2: 90, Y2: 80, Label: "defect"})
	if err != nil || len(panel3) < 100 {
		t.Fatalf("buildReviewPanel 3-panel failed: %v len=%d", err, len(panel3))
	}
	panel2, err := buildReviewPanel(targetImg, nil, Box{X1: 40, Y1: 30, X2: 90, Y2: 80})
	if err != nil || len(panel2) < 100 {
		t.Fatalf("buildReviewPanel 2-panel failed: %v len=%d", err, len(panel2))
	}
	whole, err := buildWholeImagePanel(targetImg, refImg)
	if err != nil || len(whole) < 100 {
		t.Fatalf("buildWholeImagePanel failed: %v len=%d", err, len(whole))
	}

	// 1. Mock OpenAI-compatible VLM endpoint with consistent 2-vote defect verdict.
	var calls atomic.Int32
	openaiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Header.Get("Authorization") != "Bearer test-secret" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"message": map[string]any{
					"content": `{"is_defect": true, "type": "边缘缺损", "type_raw": "边缘缺口", "reason": "与正常参考图相比右侧边缘缺失", "severity": "high", "confidence": 0.94}`,
				},
			}},
		})
	}))
	defer openaiSrv.Close()

	svc := &Service{httpClient: openaiSrv.Client()}
	cfg := VLMRuntimeConfig{
		Protocol:       ProtocolOpenAI,
		APIBase:        openaiSrv.URL,
		APIKey:         "test-secret",
		Model:          "Qwen/Qwen3-VL-32B-Instruct",
		Votes:          2,
		TimeoutSeconds: 10,
	}
	verdict, err := svc.reviewBoxWithVLM(context.Background(), cfg, targetImg, refImg, Box{X1: 40, Y1: 30, X2: 90, Y2: 80}, "边缘缺口算缺陷", []string{"边缘缺损", "污渍"})
	if err != nil {
		t.Fatalf("reviewBoxWithVLM openai: %v", err)
	}
	if !verdict.IsDefect || verdict.Type != "边缘缺损" || verdict.Consistency != 1.0 || calls.Load() != 2 {
		t.Fatalf("unexpected openai verdict: %+v (calls=%d)", verdict, calls.Load())
	}

	// 2. Mock Anthropic VLM endpoint with split vote (1 true, 1 false -> rejected under 2-vote consensus).
	var anthropicCalls atomic.Int32
	anthropicSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := anthropicCalls.Add(1)
		if r.Header.Get("x-api-key") != "ant-key" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		content := `{"is_defect": true, "type": "污渍", "reason": "疑似污渍", "severity": "low", "confidence": 0.6}`
		if n == 2 {
			content = `{"is_defect": false, "type": "正常", "reason": "属于正常反光", "severity": "none", "confidence": 0.85}`
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"content": []map[string]any{{"type": "text", "text": content}},
		})
	}))
	defer anthropicSrv.Close()

	svcAnt := &Service{httpClient: anthropicSrv.Client()}
	antCfg := VLMRuntimeConfig{
		Protocol:       ProtocolAnthropic,
		APIBase:        anthropicSrv.URL,
		APIKey:         "ant-key",
		Model:          "claude-sonnet",
		Votes:          2,
		TimeoutSeconds: 10,
	}
	verdict2, err := svcAnt.reviewBoxWithVLM(context.Background(), antCfg, targetImg, nil, Box{X1: 10, Y1: 10, X2: 50, Y2: 50}, "", nil)
	if err != nil {
		t.Fatalf("reviewBoxWithVLM anthropic: %v", err)
	}
	if verdict2.IsDefect || verdict2.Consistency != 0.5 {
		t.Fatalf("expected split 2-vote to reject with 0.5 consistency, got %+v", verdict2)
	}
}

func TestWeightArchiveExtractAndProbe(t *testing.T) {
	dir := t.TempDir()
	zipPath := filepath.Join(dir, "bert.zip")
	f, err := os.Create(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	fw, _ := zw.Create("bert-base-uncased/config.json")
	_, _ = fw.Write([]byte(`{"model_type":"bert"}`))
	_ = zw.Close()
	_ = f.Close()

	dest := filepath.Join(dir, "models", "bert-base-uncased")
	if err := extractWeightArchive(zipPath, "bert.zip", dest); err != nil {
		t.Fatalf("extractWeightArchive: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dest, "config.json")); err != nil {
		t.Fatalf("expected unwrapped config.json in %s: %v", dest, err)
	}

	// Add groundingdino weight so GroundingDINO becomes fully ready.
	gdinoPath := filepath.Join(dir, "models", "groundingdino_swint_ogc.pth")
	if err := os.WriteFile(gdinoPath, []byte("fake-weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	spec, _ := FindModelSpec(ModelGroundingDINO)
	ready, files := probeWeights(filepath.Join(dir, "models"), spec)
	if !ready || len(files) != 2 || !files[0].Present || !files[1].Present {
		t.Fatalf("expected GroundingDINO ready, got ready=%v files=%+v", ready, files)
	}
}

func TestServeDeviceAndPortHelpers(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{"", "cuda:0", false},
		{"cpu", "cpu", false},
		{"CPU", "cpu", false},
		{"0", "cuda:0", false},
		{"2", "cuda:2", false},
		{"cuda:1", "cuda:1", false},
		{"CUDA:3", "cuda:3", false},
		{"mps", "", true},
		{"cuda:-1", "", true},
		{"cuda:99", "", true},
	}
	for _, tc := range cases {
		got, err := normalizeServeDevice(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Errorf("normalizeServeDevice(%q) expected error, got %q", tc.in, got)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("normalizeServeDevice(%q) = (%q, %v), want (%q, nil)", tc.in, got, err, tc.want)
		}
	}

	if idx, ok := parseCUDAIndex("cuda:2"); !ok || idx != 2 {
		t.Errorf("parseCUDAIndex(cuda:2) = (%d, %v), want (2, true)", idx, ok)
	}
	if _, ok := parseCUDAIndex("cpu"); ok {
		t.Errorf("parseCUDAIndex(cpu) expected false")
	}

	if got := pickFreePort(18100, 18102, []int{18100, 18101}); got != 18102 {
		t.Errorf("pickFreePort = %d, want 18102", got)
	}
	if got := pickFreePort(18100, 18101, []int{18100, 18101}); got != 18102 {
		t.Errorf("pickFreePort overflow = %d, want 18102", got)
	}

	if !isLikelyDockerInternalIP("172.18.0.4") || !isLikelyDockerInternalIP("172.31.255.1") {
		t.Error("expected 172.16.0.0/12 to be detected as likely Docker internal IP")
	}
	if isLikelyDockerInternalIP("192.168.1.50") || isLikelyDockerInternalIP("10.0.0.5") || isLikelyDockerInternalIP("172.32.0.1") {
		t.Error("non-Docker-bridge IP misclassified as Docker internal IP")
	}

	key := generateServiceAPIKey()
	if len(key) < 24 || key[:6] != "tm_pl_" {
		t.Errorf("unexpected generated API key format: %q", key)
	}
}

func TestCallServicePredictAndMemoryBank(t *testing.T) {
	var sawAuth string
	var sawPath string
	var sawOKCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuth = r.Header.Get("Authorization")
		sawPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/predict":
			var req servedPredictPayload
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			sawOKCount = len(req.OKImagesB64)
			_ = json.NewEncoder(w).Encode(servedPredictResponse{
				OK:             true,
				Model:          ModelGroundingDINO,
				Device:         "cuda:1",
				Width:          64,
				Height:         64,
				ElapsedSeconds: 0.12,
				Scalars:        map[string]any{"effective_threshold": 0.24},
				Boxes: []Box{{
					X1: 5, Y1: 6, X2: 40, Y2: 42, Label: "scratch", Score: 0.92, SourceModel: ModelGroundingDINO,
				}},
			})
		case "/memory-bank":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":       true,
				"ok_count": 3,
				"calibration": map[string]any{
					"method":          "ok_p99",
					"threshold":       0.42,
					"ok_count":        3,
					"ok_peak_p50":     0.18,
					"ok_peak_p95":     0.33,
					"ok_peak_p99":     0.38,
					"ok_recheck_rate": 0.0,
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	// Parse host & port from httptest.Server URL ("http://127.0.0.1:<port>").
	var host string
	var port int
	if u := srv.Listener.Addr().String(); u != "" {
		var portStr string
		for i := len(u) - 1; i >= 0; i-- {
			if u[i] == ':' {
				host = u[:i]
				portStr = u[i+1:]
				break
			}
		}
		for _, c := range portStr {
			port = port*10 + int(c-'0')
		}
	}

	svc := &Service{httpClient: srv.Client()}
	ms := ModelService{
		ID:          7,
		Model:       ModelGroundingDINO,
		NodeAddress: host,
		Port:        port,
		AuthEnabled: true,
		Status:      ServiceStatusRunning,
	}

	pngBytes := makeTestPNG(t, 64, 64, color.RGBA{R: 120, G: 120, B: 120, A: 255})
	resp, err := svc.callServicePredict(context.Background(), ms, "tm_pl_secret", pngBytes, nil, map[string]any{"caption": "scratch"}, [][]byte{pngBytes})
	if err != nil {
		t.Fatalf("callServicePredict: %v", err)
	}
	if sawAuth != "Bearer tm_pl_secret" || sawPath != "/predict" || sawOKCount != 1 {
		t.Fatalf("unexpected request metadata: auth=%q path=%q ok=%d", sawAuth, sawPath, sawOKCount)
	}
	if !resp.OK || len(resp.Boxes) != 1 || resp.Boxes[0].Label != "scratch" || resp.Device != "cuda:1" {
		t.Fatalf("unexpected predict response: %+v", resp)
	}
	if thr, ok := resp.Scalars["effective_threshold"].(float64); !ok || thr != 0.24 {
		t.Fatalf("expected scalars.effective_threshold=0.24, got %+v", resp.Scalars)
	}

	cal, err := svc.callServiceMemoryBank(context.Background(), ms, "tm_pl_secret", [][]byte{pngBytes, pngBytes, pngBytes})
	if err != nil {
		t.Fatalf("callServiceMemoryBank: %v", err)
	}
	if sawPath != "/memory-bank" {
		t.Fatalf("unexpected memory bank path=%q", sawPath)
	}
	if cal == nil || cal.Method != "ok_p99" || cal.OKCount != 3 || cal.Threshold != 0.42 {
		t.Fatalf("unexpected memory bank calibration: %+v", cal)
	}
}

func TestStripThinkBlocksAndVLMDirectDetect(t *testing.T) {
	// 1. stripThinkBlocks handles <think> and <thought> wrappers.
	raw := `<think>先观察右下角，疑似有划痕</think>{"is_defect": true, "type": "划痕", "reason": "清晰划痕", "severity": "high", "confidence": 0.91}`
	v, err := parseVLMVerdictJSON(raw)
	if err != nil {
		t.Fatalf("parseVLMVerdictJSON with <think>: %v", err)
	}
	if !v.IsDefect || v.Type != "划痕" {
		t.Fatalf("unexpected verdict after stripping <think>: %+v", v)
	}

	rawThought := "<thought>thinking step...</thought>\n```json\n{\"boxes\": [{\"label\": \"crack\", \"bbox_2d\": [100, 200, 400, 600], \"confidence\": 0.88}]}\n```"
	boxes, pts, err := parseVLMDetectJSON(rawThought, 1000, 500, "auto", "Qwen/Qwen3.5-27B", nil, 20)
	if err != nil {
		t.Fatalf("parseVLMDetectJSON auto 0-1000: %v", err)
	}
	if len(pts) != 0 || len(boxes) != 1 {
		t.Fatalf("expected 1 box, 0 points, got boxes=%+v pts=%+v", boxes, pts)
	}
	if boxes[0].X1 != 100 || boxes[0].Y1 != 100 || boxes[0].X2 != 400 || boxes[0].Y2 != 300 || boxes[0].Label != "crack" {
		t.Fatalf("unexpected scaled 0-1000 box: %+v", boxes[0])
	}

	// 2. Gemma 4 yxyx_1000 format: [ymin, xmin, ymax, xmax]
	gemmaRaw := `{"boxes": [{"label": "stain", "box_2d": [200, 100, 600, 400]}]}`
	gBoxes, _, err := parseVLMDetectJSON(gemmaRaw, 1000, 500, "yxyx_1000", "google/gemma-4-26b-a4b-it", nil, 20)
	if err != nil {
		t.Fatalf("parseVLMDetectJSON yxyx_1000: %v", err)
	}
	if len(gBoxes) != 1 || gBoxes[0].X1 != 100 || gBoxes[0].Y1 != 100 || gBoxes[0].X2 != 400 || gBoxes[0].Y2 != 300 {
		t.Fatalf("unexpected Gemma yxyx_1000 box: %+v", gBoxes)
	}

	// 3. Point mode converts points to pixels without fabricating synthetic boxes.
	ptRaw := `<think>定位孔洞</think>{"points": [{"label": "pinhole", "point": [500, 500], "confidence": 0.9}]}`
	pBoxes, pPts, err := parseVLMDetectJSON(ptRaw, 200, 100, "auto", "Qwen/Qwen3.5-27B", nil, 20)
	if err != nil {
		t.Fatalf("parseVLMDetectJSON point: %v", err)
	}
	if len(pPts) != 1 || pPts[0][0] != 100 || pPts[0][1] != 50 || len(pBoxes) != 0 {
		t.Fatalf("unexpected point result: boxes=%+v pts=%+v", pBoxes, pPts)
	}

	// 4. End-to-end detectWithVLM HTTP mock + multi-image review HTTP mock.
	var sawImages int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if msgs, ok := payload["messages"].([]any); ok && len(msgs) > 0 {
			if m0, ok := msgs[0].(map[string]any); ok {
				if content, ok := m0["content"].([]any); ok {
					count := 0
					for _, part := range content {
						if pm, ok := part.(map[string]any); ok && pm["type"] == "image_url" {
							count++
						}
					}
					sawImages = count
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"message": map[string]any{
					"content": `<think>reasoning</think>{"boxes": [{"label": "划痕", "bbox_2d": [100, 100, 500, 500], "confidence": 0.92}], "is_defect": true, "type": "划痕", "reason": "ok", "confidence": 0.92}`,
				},
			}},
		})
	}))
	defer srv.Close()

	svc := &Service{httpClient: srv.Client()}
	cfg := VLMRuntimeConfig{
		Protocol:       ProtocolOpenAI,
		APIBase:        srv.URL,
		APIKey:         "k",
		Model:          "Qwen/Qwen3.5-27B",
		Votes:          1,
		TimeoutSeconds: 10,
	}
	imgBytes := makeTestPNG(t, 200, 100, color.RGBA{R: 128, G: 128, B: 128, A: 255})
	img, _ := decodeImageBytes(imgBytes)

	detBoxes, _, err := svc.detectWithVLM(context.Background(), cfg, img, img, "detect", "划痕", "", "auto", []string{"划痕"}, 10)
	if err != nil {
		t.Fatalf("detectWithVLM: %v", err)
	}
	if len(detBoxes) != 1 || sawImages != 2 {
		t.Fatalf("expected 1 box and 2 multi-images (target+ref), got boxes=%d sawImages=%d", len(detBoxes), sawImages)
	}

	verdict, err := svc.reviewBoxWithVLMOpts(context.Background(), cfg, img, img, Box{X1: 20, Y1: 20, X2: 80, Y2: 80}, "", []string{"划痕"}, true)
	if err != nil || !verdict.IsDefect || sawImages != 3 {
		t.Fatalf("multi_image review expected 3 separate images and defect verdict, got err=%v verdict=%+v sawImages=%d", err, verdict, sawImages)
	}
}

func TestProbeWeightsOptionalAndAlternatives(t *testing.T) {
	dir := t.TempDir()

	// 1. SAM 3 becomes ready with alternative sam3.1_multiplex.pt weight.
	sam3Spec, _ := FindModelSpec(ModelSAM3)
	altPath := filepath.Join(dir, "sam3", "sam3.1_multiplex.pt")
	if err := os.MkdirAll(filepath.Dir(altPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(altPath, []byte("sam31"), 0o644); err != nil {
		t.Fatal(err)
	}
	ready, files := probeWeights(dir, sam3Spec)
	if !ready || len(files) != 1 || !files[0].Present {
		t.Fatalf("expected SAM 3 ready via sam3.1_multiplex.pt alternative, got ready=%v files=%+v", ready, files)
	}

	// 2. YOLOE-26 becomes ready with ONLY the primary yoloe-26s-seg.pt (optional weights missing).
	yoloeSpec, _ := FindModelSpec(ModelYOLOE26)
	yoloePath := filepath.Join(dir, "yoloe26", "yoloe-26s-seg.pt")
	if err := os.MkdirAll(filepath.Dir(yoloePath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(yoloePath, []byte("yoloe"), 0o644); err != nil {
		t.Fatal(err)
	}
	readyY, filesY := probeWeights(dir, yoloeSpec)
	if !readyY || len(filesY) != 3 || !filesY[0].Present || filesY[1].Present || !filesY[1].Optional {
		t.Fatalf("expected YOLOE-26 ready with optional weights absent, got ready=%v files=%+v", readyY, filesY)
	}
}

func TestStepRequiresBatchAndCatalogFixes(t *testing.T) {
	// 1. Catalog repos & aligned defaults.
	if spec, ok := FindModelSpec(ModelLLMDet); !ok || spec.Weights[0].MSRepo != "" {
		t.Fatalf("LLMDet should not reference incompatible MMDetection ModelScope repo, got %+v", spec)
	} else if spec.DefaultParams["max_boxes"] != 25 {
		t.Fatalf("LLMDet default max_boxes = %v, want 25", spec.DefaultParams["max_boxes"])
	}
	if spec, ok := FindModelSpec(ModelWeVisOne); !ok || spec.Weights[0].MSRepo != "tencent-community/WeVisOne-VL-4B" {
		t.Fatalf("WeVisOne MSRepo = %+v, want tencent-community/WeVisOne-VL-4B", spec)
	}
	if spec, ok := FindModelSpec(ModelMuSc); !ok || spec.DefaultParams["score_threshold"] != 0.45 {
		t.Fatalf("MuSc default score_threshold = %v, want 0.45", spec.DefaultParams["score_threshold"])
	}
	if spec, ok := FindModelSpec(ModelSAM2); !ok || spec.DefaultParams["use_points"] != true {
		t.Fatalf("SAM 2.1 default use_points = %v, want true", spec.DefaultParams["use_points"])
	}

	// 2. Mode-aware OK sample requirements.
	if StepRequiresOKSamples(ModelAnomalib, map[string]any{"algorithm": "winclip"}) {
		t.Fatal("Anomalib WinCLIP should not require OK samples")
	}
	if !StepRequiresOKSamples(ModelAnomalib, map[string]any{"algorithm": "patchcore"}) {
		t.Fatal("Anomalib PatchCore should require OK samples")
	}
	if !StepRequiresOKSamples(ModelDINOv2, map[string]any{"method": "memory_bank", "batch_zero_shot": true}) {
		t.Fatal("DINOv2 memory_bank must still require OK samples even if batch_zero_shot=true")
	}

	// 3. Batch-mode scheduling detection.
	if !StepUsesBatchMode(ModelMuSc, nil) {
		t.Fatal("MuSc should always use batch mode")
	}
	if !StepUsesBatchMode(ModelDINOv2, map[string]any{"method": "subspacead", "batch_zero_shot": true}) {
		t.Fatal("DINOv2 SubspaceAD batch_zero_shot=true should use batch mode")
	}
	if StepUsesBatchMode(ModelDINOv2, map[string]any{"method": "memory_bank", "batch_zero_shot": true}) {
		t.Fatal("DINOv2 memory_bank should NOT use batch zero-shot mode")
	}
	if StepUsesBatchMode(ModelLLMDet, nil) {
		t.Fatal("LLMDet should not use batch mode")
	}

	// 4. Mode-aware input box requirements (YOLOE-26 visual & SAM 3 exemplar).
	if !StepRequiresInputBoxes(ModelYOLOE26, map[string]any{"prompt_mode": "visual"}) {
		t.Fatal("YOLOE-26 visual mode without inline exemplar_boxes should require input boxes")
	}
	if StepRequiresInputBoxes(ModelYOLOE26, map[string]any{
		"prompt_mode":    "visual",
		"exemplar_boxes": []Box{{X1: 1, Y1: 2, X2: 10, Y2: 20}},
	}) {
		t.Fatal("YOLOE-26 visual mode with inline []Box exemplar_boxes should not require upstream boxes")
	}
	if StepRequiresInputBoxes(ModelYOLOE26, map[string]any{"prompt_mode": "text"}) {
		t.Fatal("YOLOE-26 text mode should not require input boxes")
	}
	if _, err := normalizeInputBoxSourceForStep(InputBoxSource{Kind: BoxSourceNone}, PipelineStep{
		Model:  ModelYOLOE26,
		Params: map[string]any{"prompt_mode": "visual"},
	}); err == nil {
		t.Fatal("expected YOLOE-26 visual mode with none box source to fail validation")
	}
}

func TestVLMDetectRescalingAndEdgeCases(t *testing.T) {
	// 1. Pixel-space coordinates returned on a resized large image (4000x3000 sent as 1280x960) rescale cleanly.
	pixelRaw := `{"boxes": [{"label": "dent", "bbox_2d": [640, 480, 1280, 960], "confidence": 0.9}]}`
	boxes, _, err := parseVLMDetectJSONWithSentSize(pixelRaw, 4000, 3000, 1280, 960, "pixel", "gpt-4o", nil, 20)
	if err != nil || len(boxes) != 1 {
		t.Fatalf("parseVLMDetectJSONWithSentSize pixel: err=%v boxes=%+v", err, boxes)
	}
	if boxes[0].X1 != 2000 || boxes[0].Y1 != 1500 || boxes[0].X2 != 4000 || boxes[0].Y2 != 3000 {
		t.Fatalf("expected rescaled [2000,1500,4000,3000], got %+v", boxes[0])
	}

	// 2. Explicit xyxy_1000 must NOT mis-scale tiny [0,0,1,1] box as 0..1 normalized floats.
	tinyRaw := `{"boxes": [{"label": "dot", "bbox_2d": [0, 0, 1, 1]}]}`
	tinyBoxes, _, err := parseVLMDetectJSON(tinyRaw, 2000, 1000, "xyxy_1000", "Qwen/Qwen3-VL", nil, 20)
	if err != nil || len(tinyBoxes) != 1 {
		t.Fatalf("parseVLMDetectJSON tiny xyxy_1000: err=%v boxes=%+v", err, tinyBoxes)
	}
	if tinyBoxes[0].X2 != 2 || tinyBoxes[0].Y2 != 1 {
		t.Fatalf("expected [0,0,2,1] for xyxy_1000 [0,0,1,1], got %+v", tinyBoxes[0])
	}

	// 3. Prose containing bracketed citation [1] before JSON array parses cleanly.
	proseRaw := `参考图[1]对比结果如下：[{"label": "crack", "bbox_2d": [100, 200, 500, 600], "confidence": 0.85}]`
	pBoxes, _, err := parseVLMDetectJSON(proseRaw, 1000, 500, "auto", "Qwen/Qwen3.5-27B", nil, 20)
	if err != nil || len(pBoxes) != 1 || pBoxes[0].X1 != 100 || pBoxes[0].Y2 != 300 {
		t.Fatalf("expected prose+JSON parse success, got err=%v boxes=%+v", err, pBoxes)
	}

	// 4. UTF-8 safe stripThinkBlocks with unclosed </think> after multi-byte Chinese text.
	stripped := stripThinkBlocks("推理过程：检测完成</THINK>{\"is_defect\": false}")
	if stripped != `{"is_defect": false}` {
		t.Fatalf("stripThinkBlocks UTF-8 unclosed tag got %q", stripped)
	}

	// 5. Thinking VLM empty content + reasoning_content + finish_reason=length returns clear diagnostic error.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "length",
				"message": map[string]any{
					"content":           "",
					"reasoning_content": "长思考链耗尽了 max_tokens...",
				},
			}},
		})
	}))
	defer srv.Close()
	svc := &Service{httpClient: srv.Client()}
	cfg := VLMRuntimeConfig{
		Protocol:       ProtocolOpenAI,
		APIBase:        srv.URL,
		APIKey:         "k",
		Model:          "Qwen/Qwen3-VL-Thinking",
		TimeoutSeconds: 10,
	}
	_, err = svc.callVLMAPIMulti(context.Background(), cfg, "detect defect", nil, 2048)
	if err == nil || !bytes.Contains([]byte(err.Error()), []byte("finish_reason=length")) {
		t.Fatalf("expected actionable finish_reason=length diagnostic error, got %v", err)
	}
}

func TestOpenCVNormalizePipeline(t *testing.T) {
	// 1. Valid OpenCV preprocessing -> Anomalib consuming preprocessed image & ok_samples.
	imgSrc := 0
	okSrc := 0
	norm, err := normalizePipeline([]PipelineStep{
		{
			Model:            ModelOpenCV,
			Params:           map[string]any{"code": "def run(inputs, params, ctx):\n    return {'image': inputs['image']}\n", "timeout_seconds": 25},
			ProcessOKSamples: true,
		},
		{
			Model:               ModelAnomalib,
			Params:              map[string]any{"algorithm": "patchcore"},
			ImageSourceStep:     &imgSrc,
			OKSamplesSourceStep: &okSrc,
		},
	})
	if err != nil {
		t.Fatalf("normalizePipeline valid OpenCV+Anomalib failed: %v", err)
	}
	if len(norm) != 2 || !norm[0].ProcessOKSamples || norm[1].ImageSourceStep == nil || *norm[1].ImageSourceStep != 0 || norm[1].OKSamplesSourceStep == nil || *norm[1].OKSamplesSourceStep != 0 {
		t.Fatalf("unexpected normalized steps: %+v", norm)
	}

	// 2. Empty code fails validation.
	if _, err := normalizePipeline([]PipelineStep{{Model: ModelOpenCV, Params: map[string]any{"code": "   "}}}); err == nil {
		t.Fatal("expected empty OpenCV code to fail normalizePipeline")
	}

	// 3. Resident service binding fails validation for OpenCV.
	sid := int64(7)
	if _, err := normalizePipeline([]PipelineStep{{Model: ModelOpenCV, ServiceID: &sid, Params: map[string]any{"code": "def run(i,p,c): return {}"}}}); err == nil {
		t.Fatal("expected OpenCV step with service_id to fail normalizePipeline")
	}

	// 4. ImageSourceStep pointing to a non-OpenCV step fails validation.
	if _, err := normalizePipeline([]PipelineStep{
		{Model: ModelGroundingDINO, Params: map[string]any{"caption": "defect"}},
		{Model: ModelSAM2, ImageSourceStep: &imgSrc},
	}); err == nil {
		t.Fatal("expected ImageSourceStep referencing groundingdino to fail")
	}

	// 5. Zero-weight OpenCV model rejects weight upload/delete/download operations.
	if _, err := validateWeightTarget(ModelOpenCV, "anything.pt"); err == nil {
		t.Fatal("expected validateWeightTarget to reject zero-weight opencv")
	}
	svc := &Service{}
	if err := svc.DeleteModelWeights(context.Background(), ModelOpenCV); err == nil {
		t.Fatal("expected DeleteModelWeights to reject zero-weight opencv")
	}
	if _, err := svc.StartWeightDownload(context.Background(), ModelOpenCV, "auto"); err == nil {
		t.Fatal("expected StartWeightDownload to reject zero-weight opencv")
	}

	// 6. stepBoundServiceID never routes an OpenCV step to a resident service.
	cvSteps := []PipelineStep{{Model: ModelOpenCV, Params: map[string]any{"code": "def run(i,p,c): return {}"}}}
	if got := stepBoundServiceID(cvSteps, map[string]int64{"0": 99}, 0); got != 0 {
		t.Fatalf("expected stepBoundServiceID=0 for opencv step, got %d", got)
	}
}
