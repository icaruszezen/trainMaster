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
	if len(ModelCatalog) != 6 {
		t.Fatalf("ModelCatalog has %d entries, want 6", len(ModelCatalog))
	}
	for _, key := range []string{ModelDINOv2, ModelGroundingDINO, ModelSAM3, ModelVLM, ModelLocateAnything, ModelAnomalib} {
		if _, ok := FindModelSpec(key); !ok {
			t.Errorf("missing model %q in catalog", key)
		}
	}
	for _, preset := range RecommendedPresets {
		steps := make([]PipelineStep, len(preset.Steps))
		for i, ps := range preset.Steps {
			steps[i] = PipelineStep{Model: ps.Model, Params: ps.Params}
		}
		norm, err := normalizePipeline(steps)
		if err != nil {
			t.Errorf("preset %q failed normalizePipeline: %v", preset.Key, err)
		}
		if len(norm) != len(preset.Steps) {
			t.Errorf("preset %q normalized len=%d want %d", preset.Key, len(norm), len(preset.Steps))
		}
	}
}

func TestNormalizeInputBoxSource(t *testing.T) {
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceNone}, ModelSAM3); err == nil {
		t.Fatal("expected SAM 3 with box source none to fail validation")
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceDatasetBase}, ModelSAM3); err != nil {
		t.Fatalf("SAM 3 with dataset_base should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceNone}, ModelVLM); err != nil {
		t.Fatalf("VLM whole-image mode with none should succeed: %v", err)
	}
	if _, err := normalizeInputBoxSource(InputBoxSource{Kind: BoxSourceReview, ReviewID: 0}, ModelVLM); err == nil {
		t.Fatal("expected BoxSourceReview without review_id to fail")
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
