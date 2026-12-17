package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/inference"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

type stubInferenceModels struct {
	m model.Model
}

func (s stubInferenceModels) GetModel(_ context.Context, id int64) (model.Model, error) {
	if id != s.m.ID {
		return model.Model{}, &model.Error{Kind: model.ErrNotFound, Message: "模型不存在"}
	}
	return s.m, nil
}

func (s stubInferenceModels) OpenModelFile(_ context.Context, _ int64) (*model.File, error) {
	return nil, &model.Error{Kind: model.ErrNotFound, Message: "模型文件不存在"}
}

type stubInferenceCompute struct {
	nodes []compute.Node
}

func (s stubInferenceCompute) List(_ context.Context) ([]compute.Node, error) {
	return s.nodes, nil
}

func TestInferenceHTTPEndpoints(t *testing.T) {
	imgsz := 640
	m := model.Model{
		ID:          7,
		Project:     model.ProjectRef{ID: 2, Name: "示例项目"},
		Version:     3,
		YOLOVersion: "yolo26",
		Task:        "detect",
		FileName:    "best.pt",
		SizeBytes:   1024,
		SHA256:      "deadbeef",
		Info:        model.Info{Task: "detect", ImageSize: &imgsz, ClassNames: []string{"defect"}},
	}
	node := compute.Node{
		ID:     11,
		Name:   "gpu-node",
		Status: compute.StatusOnline,
		Hardware: compute.Hardware{
			GPUs: []compute.GPU{{Index: compute.Null[int64]{V: 0, Valid: true}, Name: "NVIDIA L40", MemoryTotalBytes: compute.Null[int64]{V: 48 << 30, Valid: true}}},
		},
	}

	infSvc := inference.NewService(inference.Options{
		Models:         stubInferenceModels{m: m},
		Compute:        stubInferenceCompute{nodes: []compute.Node{node}},
		Logger:         slog.New(slog.DiscardHandler),
		PredictTimeout: 5 * time.Second,
	})
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	h := NewHandler(Options{
		Logger:    slog.New(slog.DiscardHandler),
		DB:        fakeDB{},
		Storage:   st,
		StartedAt: time.Now(),
		Inference: infSvc,
	})

	// 1. Workers list before any worker polls -> 0 ready.
	rec := serve(h, http.MethodGet, "/api/v1/inference/workers")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /workers status=%d body=%s", rec.Code, rec.Body.String())
	}
	wr := decode[inference.WorkersResponse](t, rec)
	if wr.WorkersOnline != 0 || len(wr.Nodes) != 1 || wr.Nodes[0].InferenceReady {
		t.Fatalf("unexpected workers before poll: %+v", wr)
	}

	// 2. Register worker directly on service and handle one predict over HTTP multipart.
	_, _ = infSvc.AgentPoll(context.Background(), 11, inference.AgentPollInput{
		WaitSeconds:  0,
		Capabilities: inference.AgentCapabilities{Torch: true, Ultralytics: true},
	})

	go func() {
		cmd, err := infSvc.AgentPoll(context.Background(), 11, inference.AgentPollInput{
			WaitSeconds:  5,
			Capabilities: inference.AgentCapabilities{Torch: true, Ultralytics: true},
		})
		if err != nil || cmd == nil {
			return
		}
		_ = infSvc.AgentReportResult(11, cmd.RequestID, inference.AgentResultInput{
			OK: true,
			Result: &inference.AgentPredictResult{
				Task:       "detect",
				Device:     "cuda:0",
				DeviceName: "NVIDIA L40",
				Width:      640,
				Height:     480,
				ClassNames: []string{"defect"},
				Detections: []inference.Detection{
					{ClassID: 0, Label: "defect", Confidence: 0.88, BBox: [4]float64{1, 2, 30, 40}},
				},
				Speed: inference.SpeedMetrics{InferenceMS: 6.2, TotalMS: 7.5},
			},
		})
	}()
	time.Sleep(20 * time.Millisecond)

	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	_ = mw.WriteField("model_id", "7")
	_ = mw.WriteField("conf", "0.01")
	_ = mw.WriteField("iou", "0.7")
	_ = mw.WriteField("imgsz", "640")
	fw, _ := mw.CreateFormFile("image", "sample.jpg")
	_, _ = fw.Write([]byte("raw-image-bytes"))
	_ = mw.Close()

	req := httptest.NewRequest(http.MethodPost, "/api/v1/inference/predict", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /predict status=%d body=%s", rec.Code, rec.Body.String())
	}
	pr := decode[inference.PredictResponse](t, rec)
	if pr.ModelID != 7 || pr.NodeID != 11 || len(pr.Detections) != 1 || pr.Detections[0].Confidence != 0.88 {
		t.Fatalf("unexpected predict response: %+v", pr)
	}

	// 3. Invalid model_id -> 422
	var badBody bytes.Buffer
	bmw := multipart.NewWriter(&badBody)
	bfw, _ := bmw.CreateFormFile("image", "a.jpg")
	_, _ = bfw.Write([]byte("abc"))
	_ = bmw.Close()
	req = httptest.NewRequest(http.MethodPost, "/api/v1/inference/predict", &badBody)
	req.Header.Set("Content-Type", bmw.FormDataContentType())
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("expected 422 for missing model_id, got %d (%s)", rec.Code, rec.Body.String())
	}

	// 4. Unload when idle -> 200 with empty list
	req = httptest.NewRequest(http.MethodPost, "/api/v1/inference/unload", bytes.NewReader([]byte(`{}`)))
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /unload status=%d body=%s", rec.Code, rec.Body.String())
	}
	var ur inference.UnloadResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &ur); err != nil {
		t.Fatal(err)
	}
	if len(ur.UnloadedNodes) != 0 {
		t.Fatalf("expected empty unloaded_nodes, got %v", ur.UnloadedNodes)
	}

	// 5. Negative node_id on Unload -> 422
	req = httptest.NewRequest(http.MethodPost, "/api/v1/inference/unload", bytes.NewReader([]byte(`{"node_id": -1}`)))
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("expected 422 for negative unload node_id, got %d (%s)", rec.Code, rec.Body.String())
	}

	// 6. Case-insensitive "AUTO" for imgsz and node_id is accepted and succeeds end-to-end.
	var autoBody bytes.Buffer
	amw := multipart.NewWriter(&autoBody)
	_ = amw.WriteField("model_id", "7")
	_ = amw.WriteField("imgsz", "AUTO")
	_ = amw.WriteField("node_id", "AUTO")
	afw, _ := amw.CreateFormFile("image", "b.jpg")
	_, _ = afw.Write([]byte("raw"))
	_ = amw.Close()
	go func() {
		cmd, err := infSvc.AgentPoll(context.Background(), 11, inference.AgentPollInput{
			WaitSeconds:  2,
			Capabilities: inference.AgentCapabilities{Torch: true, Ultralytics: true},
		})
		if err == nil && cmd != nil {
			_ = infSvc.AgentReportResult(11, cmd.RequestID, inference.AgentResultInput{
				OK:     true,
				Result: &inference.AgentPredictResult{Task: "detect", Width: 64, Height: 64},
			})
		}
	}()
	time.Sleep(20 * time.Millisecond)
	req = httptest.NewRequest(http.MethodPost, "/api/v1/inference/predict", &autoBody)
	req.Header.Set("Content-Type", amw.FormDataContentType())
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for AUTO imgsz/node_id, got %d (%s)", rec.Code, rec.Body.String())
	}
}
