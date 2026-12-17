package inference

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
)

type fakeModelStore struct {
	mu     sync.Mutex
	models map[int64]model.Model
}

func (f *fakeModelStore) GetModel(_ context.Context, id int64) (model.Model, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	m, ok := f.models[id]
	if !ok {
		return model.Model{}, &model.Error{Kind: model.ErrNotFound, Message: "模型不存在"}
	}
	return m, nil
}

func (f *fakeModelStore) OpenModelFile(_ context.Context, id int64) (*model.File, error) {
	return nil, &model.Error{Kind: model.ErrNotFound, Message: "模型文件不存在"}
}

type fakeComputeStore struct {
	mu    sync.Mutex
	nodes []compute.Node
}

func (f *fakeComputeStore) List(_ context.Context) ([]compute.Node, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]compute.Node, len(f.nodes))
	copy(out, f.nodes)
	return out, nil
}

func makeTestNode(id int64, name string, freeVRAMGB int64) compute.Node {
	total := int64(48) << 30
	used := total - (freeVRAMGB << 30)
	if used < 0 {
		used = 0
	}
	return compute.Node{
		ID:     id,
		Name:   name,
		Status: compute.StatusOnline,
		Hardware: compute.Hardware{
			GPUs: []compute.GPU{
				{
					Index:            compute.Null[int64]{V: 0, Valid: true},
					Name:             "NVIDIA L40",
					MemoryTotalBytes: compute.Null[int64]{V: total, Valid: true},
				},
			},
		},
		Metrics: &compute.Metrics{
			GPUs: []compute.GPUMetrics{
				{
					Index:              compute.Null[int64]{V: 0, Valid: true},
					MemoryTotalBytes:   compute.Null[int64]{V: total, Valid: true},
					MemoryUsedBytes:    compute.Null[int64]{V: used, Valid: true},
					UtilizationPercent: compute.Null[float64]{V: 5.0, Valid: true},
				},
			},
		},
	}
}

func makeTestModel(id int64) model.Model {
	imgsz := 640
	return model.Model{
		ID:          id,
		Project:     model.ProjectRef{ID: 4, Name: "镀锌平面"},
		Version:     int(id),
		YOLOVersion: "yolo26",
		Task:        "detect",
		FileName:    "best.pt",
		SizeBytes:   50 << 20,
		SHA256:      "abc123",
		Info: model.Info{
			Task:       "detect",
			ImageSize:  &imgsz,
			ClassNames: []string{"KeShang", "Zang"},
		},
	}
}

func TestPredictRoundTripAndRouting(t *testing.T) {
	models := &fakeModelStore{models: map[int64]model.Model{
		9: makeTestModel(9),
	}}
	nodes := &fakeComputeStore{nodes: []compute.Node{
		makeTestNode(1, "node-low-vram", 8),
		makeTestNode(2, "node-high-vram", 40),
	}}

	svc := NewService(Options{
		Models:         models,
		Compute:        nodes,
		Logger:         slog.New(slog.DiscardHandler),
		PredictTimeout: 5 * time.Second,
	})

	// Register both workers as ready; node 1 has less free VRAM, node 2 has more.
	for _, nid := range []int64{1, 2} {
		cmd, err := svc.AgentPoll(context.Background(), nid, AgentPollInput{
			WaitSeconds:  0,
			Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
		})
		if err != nil || cmd != nil {
			t.Fatalf("initial poll node %d: cmd=%v err=%v", nid, cmd, err)
		}
	}

	// Start worker 2 long-polling.
	workerDone := make(chan error, 1)
	go func() {
		cmd, err := svc.AgentPoll(context.Background(), 2, AgentPollInput{
			WaitSeconds:  5,
			Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
		})
		if err != nil {
			workerDone <- err
			return
		}
		if cmd == nil || cmd.Kind != CommandKindInfer {
			workerDone <- errors.New("expected infer command on node 2")
			return
		}
		raw, ct, err := svc.AgentRequestImage(2, cmd.RequestID)
		if err != nil || string(raw) != "fake-jpeg" || ct != "image/jpeg" {
			workerDone <- errors.New("unexpected image payload")
			return
		}
		now := time.Now().UTC()
		workerDone <- svc.AgentReportResult(2, cmd.RequestID, AgentResultInput{
			OK: true,
			Result: &AgentPredictResult{
				Task:        "detect",
				Device:      "cuda:0",
				DeviceName:  "NVIDIA L40",
				ColdStart:   true,
				UsedEnd2End: false,
				ImgSize:     [2]int{640, 640},
				Width:       1280,
				Height:      720,
				ClassNames:  []string{"KeShang", "Zang"},
				Detections: []Detection{
					{ClassID: 0, Label: "KeShang", Confidence: 0.92, BBox: [4]float64{10, 20, 100, 120}},
				},
				Speed: SpeedMetrics{PreprocessMS: 1.1, InferenceMS: 8.5, PostprocessMS: 0.7, TotalMS: 10.3, ModelLoadMS: 1500},
			},
			WarmState: &AgentWarmState{
				State:          "ready",
				ModelID:        9,
				SHA256:         "abc123",
				Task:           "detect",
				Device:         "cuda:0",
				DeviceName:     "NVIDIA L40",
				LoadedAt:       &now,
				LastUsedAt:     &now,
				IdleTTLSeconds: 600,
			},
		})
	}()

	// Give poll goroutine a moment to register waiter (though queuing works either way).
	time.Sleep(20 * time.Millisecond)

	res, err := svc.Predict(context.Background(), PredictInput{
		ModelID:     9,
		ImageBytes:  []byte("fake-jpeg"),
		ContentType: "image/jpeg",
	})
	if err != nil {
		t.Fatalf("Predict failed: %v", err)
	}
	if err := <-workerDone; err != nil {
		t.Fatalf("worker error: %v", err)
	}
	if res.NodeID != 2 || res.NodeName != "node-high-vram" {
		t.Fatalf("expected node 2 (highest free VRAM), got %d (%s)", res.NodeID, res.NodeName)
	}
	if !res.ColdStart || len(res.Detections) != 1 || res.Detections[0].Label != "KeShang" {
		t.Fatalf("unexpected response: %+v", res)
	}

	// Verify ListWorkers reports warm model on node 2.
	workers, err := svc.ListWorkers(context.Background())
	if err != nil {
		t.Fatalf("ListWorkers failed: %v", err)
	}
	if workers.WorkersOnline != 2 {
		t.Fatalf("WorkersOnline = %d, want 2", workers.WorkersOnline)
	}
	var node2 *WorkerNode
	for i := range workers.Nodes {
		if workers.Nodes[i].ID == 2 {
			node2 = &workers.Nodes[i]
		}
	}
	if node2 == nil || node2.WarmModel == nil || node2.WarmModel.ModelID != 9 || node2.WarmModel.ModelTitle != "镀锌平面 v9" {
		t.Fatalf("unexpected node2 warm model: %+v", node2)
	}

	// Now make node 1 have MORE free VRAM than node 2, but node 2 still has model 9 warm -> should still route to node 2!
	nodes.mu.Lock()
	nodes.nodes[0] = makeTestNode(1, "node-low-vram", 45)
	nodes.nodes[1] = makeTestNode(2, "node-high-vram", 20)
	nodes.mu.Unlock()

	pickedID, _, err := svc.pickTargetNode(context.Background(), makeTestModel(9), 0, "auto")
	if err != nil || pickedID != 2 {
		t.Fatalf("expected warm-hit routing to node 2, got %d (err=%v)", pickedID, err)
	}
}

func TestUnloadAndOrphanedCommandFailFast(t *testing.T) {
	models := &fakeModelStore{models: map[int64]model.Model{1: makeTestModel(1)}}
	nodes := &fakeComputeStore{nodes: []compute.Node{makeTestNode(1, "gpu-node-01", 40)}}
	svc := NewService(Options{
		Models:         models,
		Compute:        nodes,
		Logger:         slog.New(slog.DiscardHandler),
		PredictTimeout: 5 * time.Second,
		UnloadTimeout:  5 * time.Second,
	})

	now := time.Now().UTC()
	_, _ = svc.AgentPoll(context.Background(), 1, AgentPollInput{
		WaitSeconds:  0,
		Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
		WarmState: &AgentWarmState{
			State:          "ready",
			ModelID:        1,
			Device:         "cuda:0",
			LoadedAt:       &now,
			LastUsedAt:     &now,
			IdleTTLSeconds: 600,
		},
	})

	// Unload flow.
	go func() {
		cmd, err := svc.AgentPoll(context.Background(), 1, AgentPollInput{
			WaitSeconds:  5,
			Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
			WarmState: &AgentWarmState{
				State:          "ready",
				ModelID:        1,
				Device:         "cuda:0",
				LoadedAt:       &now,
				LastUsedAt:     &now,
				IdleTTLSeconds: 600,
			},
		})
		if err == nil && cmd != nil && cmd.Kind == CommandKindUnload {
			_ = svc.AgentReportResult(1, cmd.RequestID, AgentResultInput{
				OK:        true,
				WarmState: &AgentWarmState{State: "idle"},
			})
		}
	}()
	time.Sleep(20 * time.Millisecond)

	unloaded, err := svc.Unload(context.Background(), 0)
	if err != nil {
		t.Fatalf("Unload failed: %v", err)
	}
	if len(unloaded.UnloadedNodes) != 1 || unloaded.UnloadedNodes[0] != 1 {
		t.Fatalf("unexpected unloaded nodes: %+v", unloaded.UnloadedNodes)
	}

	// Orphaned command fail-fast: worker claims infer command, crashes without reporting, then reconnects with busy=false.
	predictErrCh := make(chan error, 1)
	go func() {
		_, err := svc.Predict(context.Background(), PredictInput{
			ModelID:    1,
			ImageBytes: []byte("img"),
		})
		predictErrCh <- err
	}()
	time.Sleep(20 * time.Millisecond)

	cmd, err := svc.AgentPoll(context.Background(), 1, AgentPollInput{
		WaitSeconds:  1,
		Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
	})
	if err != nil || cmd == nil {
		t.Fatalf("expected claimed command, got cmd=%v err=%v", cmd, err)
	}
	// Simulate worker restart polling again with busy=false.
	_, err = svc.AgentPoll(context.Background(), 1, AgentPollInput{
		WaitSeconds:  0,
		Capabilities: AgentCapabilities{Torch: true, Ultralytics: true},
		Busy:         false,
	})
	if err != nil {
		t.Fatalf("re-poll failed: %v", err)
	}
	select {
	case perr := <-predictErrCh:
		if !errors.Is(perr, ErrConflict) {
			t.Fatalf("expected ErrConflict fail-fast, got %v", perr)
		}
	case <-time.After(time.Second):
		t.Fatal("Predict did not fail fast after orphaned worker reconnect")
	}
}

func TestNormalizeOptionsValidation(t *testing.T) {
	m := makeTestModel(1)
	badIoU := 0.05
	if _, err := normalizeOptions(m, PredictInput{IoU: &badIoU}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for low iou, got %v", err)
	}
	if _, err := normalizeOptions(m, PredictInput{ImgSize: []int{650}}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for non-multiple-of-32 imgsz, got %v", err)
	}
	if _, err := normalizeOptions(m, PredictInput{Postprocess: "weird"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for unknown postprocess, got %v", err)
	}
	if _, err := normalizeOptions(m, PredictInput{Device: "tpu:0"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for bad device, got %v", err)
	}
	opts, err := normalizeOptions(m, PredictInput{Device: "2", Postprocess: "end2end"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.Device != "cuda:2" || opts.Postprocess != "end2end" || opts.ImgSize != [2]int{640, 640} {
		t.Fatalf("unexpected normalized options: %+v", opts)
	}
}
