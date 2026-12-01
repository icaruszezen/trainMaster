package prelabel

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/database"
	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

type integrationEnv struct {
	db       *database.DB
	st       *storage.Storage
	datasets *dataset.Service
	projects *project.Service
	models   *model.Service
	reviews  *review.Service
	svc      *Service
}

func newIntegrationEnv(t *testing.T, httpClient *http.Client) *integrationEnv {
	t.Helper()
	db := dbtest.New(t)
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	ds := dataset.NewService(dataset.Options{DB: db.Pool, Storage: st, Logger: log})
	proj := project.NewService(project.Options{DB: db.Pool, Logger: log})
	mod := model.NewService(model.Options{DB: db.Pool, Storage: st, Logger: log})
	rev := review.NewService(review.Options{
		DB: db.Pool, Storage: st, Logger: log,
		Datasets: ds, Models: mod, Projects: proj,
	})
	svc := NewService(Options{
		DB: db.Pool, Storage: st, Logger: log,
		Datasets: ds, Projects: proj, Models: mod, Reviews: rev,
		HTTPClient: httpClient,
	})
	t.Cleanup(svc.Stop)
	return &integrationEnv{
		db: db, st: st, datasets: ds, projects: proj, models: mod, reviews: rev, svc: svc,
	}
}

func makeColoredPNG(t testing.TB, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, c)
		}
	}
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func floatPtr(v float64) *float64 { return &v }

func (e *integrationEnv) addDatasetWithImages(t *testing.T, name, dirName string, rels []string) (int64, map[string]int64) {
	t.Helper()
	ctx := context.Background()
	var dsID int64
	if err := e.db.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin) VALUES ($1, $2, 'upload') RETURNING id`, name, dirName).Scan(&dsID); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(e.st.Dir(storage.Datasets), dirName)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	ids := map[string]int64{}
	for idx, rel := range rels {
		w, h := 200, 150
		data := makeColoredPNG(t, w, h, color.RGBA{uint8(40 + idx*30), 80, 120, 255})
		p := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		fi, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		var imgID int64
		if err := e.db.QueryRow(ctx, `INSERT INTO dataset_images (dataset_id, rel_path, size_bytes, mod_time, width, height, sort_key)
			VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id`,
			dsID, rel, fi.Size(), time.UnixMicro(fi.ModTime().UnixMicro()), w, h, dataset.ImageSortKey(rel)).Scan(&imgID); err != nil {
			t.Fatal(err)
		}
		ids[rel] = imgID
	}
	return dsID, ids
}

func (e *integrationEnv) addNodeWithPrelabelCaps(t *testing.T, key string) int64 {
	t.Helper()
	ctx := context.Background()
	var nodeID int64
	if err := e.db.QueryRow(ctx, `INSERT INTO compute_nodes (node_key, name, hardware) VALUES ($1, $1, '{}') RETURNING id`, key).Scan(&nodeID); err != nil {
		t.Fatal(err)
	}
	caps := NodeCapabilitiesInput{
		ModelsDir: "/data/prelabel/models",
		Capabilities: map[string]NodeModelCapability{
			ModelDINOv2:         {RuntimeReady: true, WeightsReady: true},
			ModelGroundingDINO:  {RuntimeReady: true, WeightsReady: true},
			ModelSAM3:           {RuntimeReady: true, WeightsReady: true},
			ModelLocateAnything: {RuntimeReady: true, WeightsReady: true},
			ModelAnomalib:       {RuntimeReady: true, WeightsReady: true},
		},
	}
	if err := e.svc.ReportCapabilities(ctx, nodeID, caps); err != nil {
		t.Fatalf("ReportCapabilities: %v", err)
	}
	return nodeID
}

func TestIntegrationPrelabelEndToEnd(t *testing.T) {
	var callNum atomic.Int32
	vlmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(string(body), "确认服务连通") {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]any{"content": "OK"}},
				},
			})
			return
		}
		n := callNum.Add(1)
		var verdict map[string]any
		if n == 1 {
			verdict = map[string]any{
				"is_defect":  true,
				"type":       "scratch",
				"type_raw":   "表面划痕",
				"reason":     "金属边缘存在清晰线性划伤，与OK样片差异显著",
				"severity":   "moderate",
				"confidence": 0.94,
			}
		} else {
			verdict = map[string]any{
				"is_defect":  false,
				"type":       "normal",
				"type_raw":   "正常反光",
				"reason":     "高亮反光区域，不属于真实表面缺陷",
				"severity":   "",
				"confidence": 0.88,
			}
		}
		raw, _ := json.Marshal(verdict)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": string(raw)}},
			},
		})
	}))
	defer vlmServer.Close()

	env := newIntegrationEnv(t, vlmServer.Client())
	ctx := context.Background()

	// 1. VLM preset CRUD + masking + connectivity test.
	preset, err := env.svc.CreateVLMPreset(ctx, CreateVLMPresetInput{
		Name:           "测试 VLM",
		Protocol:       ProtocolOpenAI,
		APIBase:        vlmServer.URL + "/v1",
		APIKey:         "sk-super-secret-12345678",
		Model:          "qwen3-vl-plus",
		DefaultVotes:   1,
		TimeoutSeconds: 15,
		IsDefault:      true,
	})
	if err != nil {
		t.Fatalf("CreateVLMPreset: %v", err)
	}
	if strings.Contains(preset.APIKeyMasked, "super-secret") {
		t.Fatalf("API key leaked in masked view: %q", preset.APIKeyMasked)
	}
	testRes, err := env.svc.TestVLM(ctx, VLMTestInput{PresetID: preset.ID})
	if err != nil || !testRes.OK {
		t.Fatalf("TestVLM failed: res=%+v err=%v", testRes, err)
	}

	// 2. Project, dataset (2 OK + 2 NG target images), and compute node.
	var projID int64
	if err := env.db.QueryRow(ctx, "INSERT INTO projects (name) VALUES ('铝壳质检') RETURNING id").Scan(&projID); err != nil {
		t.Fatal(err)
	}
	dsID, imgIDs := env.addDatasetWithImages(t, "铝壳批次A", "shell-batch-a", []string{
		"ok/ok_01.png", "ok/ok_02.png", "ng/ng_01.png", "ng/ng_02.png",
	})
	nodeID := env.addNodeWithPrelabelCaps(t, "gpu-node-1")

	// 3. Create 3-step pre-annotation job: DINOv2 -> VLM -> SAM 3.
	okRefImgID := imgIDs["ok/ok_01.png"]
	job, err := env.svc.CreateJob(ctx, CreateJobInput{
		Name:             "铝壳缺陷全流程预标注",
		Description:      "集成测试任务",
		ProjectID:        &projID,
		PresetKey:        "defect_recommended",
		DatasetIDs:       []int64{dsID},
		OKImageIDs:       []int64{imgIDs["ok/ok_01.png"], imgIDs["ok/ok_02.png"]},
		ReferenceImageID: &okRefImgID,
		Pipeline: []PipelineStep{
			{Model: ModelDINOv2, Params: map[string]any{"top_percent": 3.0, "max_boxes": 5}},
			{Model: ModelVLM, Params: map[string]any{"preset_id": preset.ID, "votes": 1, "workers": 1, "defect_types": []string{"scratch", "dent"}, "use_ok_reference": true}},
			{Model: ModelSAM3, Params: map[string]any{"tighten_boxes": true, "mask_mode": "largest"}},
		},
	})
	if err != nil {
		t.Fatalf("CreateJob: %v", err)
	}
	if job.Counts.OKSamples != 2 || job.Counts.TargetTotal != 2 {
		t.Fatalf("unexpected counts: %+v", job.Counts)
	}

	// 4. Step 0: trainer claims DINOv2 step.
	claimed, err := env.models.ClaimTask(ctx, nodeID, []string{TaskKindStep}, 0)
	if err != nil || claimed == nil {
		t.Fatalf("claim step 0: task=%v err=%v", claimed, err)
	}
	step0, ok := claimed.(*StepTask)
	if !ok || step0.Model != ModelDINOv2 || step0.StepIndex != 0 {
		t.Fatalf("unexpected step0 task: %#v", claimed)
	}
	if len(step0.OKImages) != 2 {
		t.Fatalf("expected 2 OK images, got %d", len(step0.OKImages))
	}
	page0, err := env.svc.ListStepImages(ctx, job.ID, 0, nodeID, 0, 50)
	if err != nil || len(page0.Items) != 2 {
		t.Fatalf("ListStepImages step0: items=%d err=%v", len(page0.Items), err)
	}
	heatmapB64 := base64.StdEncoding.EncodeToString(makeColoredPNG(t, 32, 32, color.RGBA{255, 80, 0, 255}))
	_, err = env.svc.SubmitStepResults(ctx, job.ID, 0, nodeID, []StepResultItem{
		{
			ID: page0.Items[0].ID, OK: true, Width: 200, Height: 150, MaxScore: floatPtr(0.91), HeatmapB64: heatmapB64,
			Boxes: []Box{
				{X1: 20, Y1: 30, X2: 110, Y2: 95, Label: "anomaly", Score: 0.91, SourceModel: ModelDINOv2},
				{X1: 130, Y1: 15, X2: 180, Y2: 55, Label: "anomaly", Score: 0.52, SourceModel: ModelDINOv2},
			},
		},
		{
			ID: page0.Items[1].ID, OK: true, Width: 200, Height: 150, MaxScore: floatPtr(0.45), HeatmapB64: heatmapB64,
			Boxes: []Box{
				{X1: 40, Y1: 40, X2: 90, Y2: 80, Label: "anomaly", Score: 0.45, SourceModel: ModelDINOv2},
			},
		},
	})
	if err != nil {
		t.Fatalf("SubmitStepResults step0: %v", err)
	}
	if err := env.svc.CompleteStep(ctx, job.ID, 0, nodeID, StepSummary{ElapsedSeconds: 1.2}); err != nil {
		t.Fatalf("CompleteStep step0: %v", err)
	}

	// 5. Step 1 (VLM) executes automatically in Go backend and advances to step 2 (SAM 3).
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		j, err := env.svc.GetJob(ctx, job.ID)
		if err != nil {
			t.Fatal(err)
		}
		if j.Status == StatusFailed {
			t.Fatalf("job failed during VLM step: %s (%s)", j.Error, j.ErrorDetail)
		}
		if j.CurrentStepIndex == 2 && j.Status == StatusQueued {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	afterVLM, err := env.svc.GetJob(ctx, job.ID)
	if err != nil {
		t.Fatal(err)
	}
	if afterVLM.CurrentStepIndex != 2 || afterVLM.Status != StatusQueued {
		t.Fatalf("expected step 2 queued after VLM, got step=%d status=%s", afterVLM.CurrentStepIndex, afterVLM.Status)
	}

	// 6. Step 2: trainer claims SAM 3 step, receives only accepted VLM boxes.
	claimed2, err := env.models.ClaimTask(ctx, nodeID, []string{TaskKindStep}, 0)
	if err != nil || claimed2 == nil {
		t.Fatalf("claim step 2: task=%v err=%v", claimed2, err)
	}
	step2, ok := claimed2.(*StepTask)
	if !ok || step2.Model != ModelSAM3 || step2.StepIndex != 2 {
		t.Fatalf("unexpected step2 task: %#v", claimed2)
	}
	page2, err := env.svc.ListStepImages(ctx, job.ID, 2, nodeID, 0, 50)
	if err != nil || len(page2.Items) != 2 {
		t.Fatalf("ListStepImages step2: items=%d err=%v", len(page2.Items), err)
	}
	if len(page2.Items[0].Boxes) != 1 || page2.Items[0].Boxes[0].Label != "scratch" || page2.Items[0].Boxes[0].VLM == nil {
		t.Fatalf("expected 1 accepted scratch box with VLM verdict on ng_01, got %+v", page2.Items[0].Boxes)
	}
	if len(page2.Items[1].Boxes) != 0 {
		t.Fatalf("expected 0 active boxes on ng_02 after VLM rejection, got %+v", page2.Items[1].Boxes)
	}

	maskB64 := base64.StdEncoding.EncodeToString(makeColoredPNG(t, 200, 150, color.RGBA{255, 255, 255, 255}))
	tightened := page2.Items[0].Boxes[0]
	tightened.X1, tightened.Y1, tightened.X2, tightened.Y2 = 24, 34, 106, 90
	tightened.MaskArea = 2850
	tightened.MaskScore = 0.96
	tightened.MaskRLE = &MaskRLE{Size: [2]int{150, 200}, Counts: "100 50 29850"}

	_, err = env.svc.SubmitStepResults(ctx, job.ID, 2, nodeID, []StepResultItem{
		{
			ID: page2.Items[0].ID, OK: true, Width: 200, Height: 150,
			Boxes: []Box{tightened}, MasksB64: []string{maskB64},
		},
		{
			ID: page2.Items[1].ID, OK: true, Width: 200, Height: 150,
			Boxes: []Box{}, MasksB64: []string{},
		},
	})
	if err != nil {
		t.Fatalf("SubmitStepResults step2: %v", err)
	}
	if err := env.svc.CompleteStep(ctx, job.ID, 2, nodeID, StepSummary{ElapsedSeconds: 0.9}); err != nil {
		t.Fatalf("CompleteStep step2: %v", err)
	}

	// 7. Verify job succeeded and auto-created a ready model review task!
	finalJob, err := env.svc.GetJob(ctx, job.ID)
	if err != nil {
		t.Fatal(err)
	}
	if finalJob.Status != StatusSucceeded || finalJob.GeneratedReview == nil {
		t.Fatalf("expected succeeded job with GeneratedReview, got status=%s review=%+v err=%s",
			finalJob.Status, finalJob.GeneratedReview, finalJob.Error)
	}
	if finalJob.Counts.AcceptedBoxes != 1 || finalJob.Counts.RejectedBoxes != 2 || finalJob.Counts.MaskCount != 1 || finalJob.Counts.HeatmapCount != 2 {
		t.Fatalf("unexpected final counts: %+v", finalJob.Counts)
	}

	// Verify ListJobImages heatmap filter, max_score hydration, and score_desc sorting.
	hmImgs, hmTotal, err := env.svc.ListJobImages(ctx, job.ID, JobImagesQuery{
		Role:   RoleTarget,
		Filter: "with_heatmaps",
		Sort:   "score_desc",
		Limit:  10,
	})
	if err != nil || hmTotal != 2 || len(hmImgs) != 2 {
		t.Fatalf("ListJobImages with_heatmaps: len=%d total=%d err=%v", len(hmImgs), hmTotal, err)
	}
	if hmImgs[0].MaxScore == nil || hmImgs[1].MaxScore == nil || *hmImgs[0].MaxScore < *hmImgs[1].MaxScore {
		t.Fatalf("expected descending max_score order, got %+v and %+v", hmImgs[0].MaxScore, hmImgs[1].MaxScore)
	}

	rev, err := env.reviews.GetReview(ctx, finalJob.GeneratedReview.ID)
	if err != nil {
		t.Fatalf("GetReview: %v", err)
	}
	if rev.SourceKind != review.SourceKindPrelabel || rev.PrelabelJobID == nil || *rev.PrelabelJobID != job.ID {
		t.Fatalf("unexpected review source metadata: %+v", rev)
	}
	if rev.Status != review.StatusReady || rev.Counts.Total != 2 || rev.Counts.Pending != 2 {
		t.Fatalf("expected ready review with 2 pending target images (OK samples excluded), got status=%s counts=%+v", rev.Status, rev.Counts)
	}
	if _, err := env.reviews.RetryReview(ctx, rev.ID); err == nil {
		t.Fatalf("expected RetryReview to reject prelabel review")
	}

	revImgs, _, err := env.reviews.ListImages(ctx, rev.ID, review.ImageQuery{Limit: 10})
	if err != nil || len(revImgs) != 2 {
		t.Fatalf("ListImages: len=%d err=%v", len(revImgs), err)
	}
	img1Detail, err := env.reviews.GetImage(ctx, rev.ID, revImgs[0].ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(img1Detail.Objects) != 1 || img1Detail.Objects[0].Name != "scratch" || img1Detail.Objects[0].Xmin != 24 {
		t.Fatalf("unexpected VOC objects on ng_01: %+v", img1Detail.Objects)
	}
	if len(img1Detail.AIMetadata) == 0 || !strings.Contains(string(img1Detail.AIMetadata), "金属边缘存在清晰线性划伤") || !strings.Contains(string(img1Detail.AIMetadata), "masks/") || !strings.Contains(string(img1Detail.AIMetadata), "heatmaps/") {
		t.Fatalf("expected AI metadata with VLM reason, mask_url, and heatmap_url, got: %s", string(img1Detail.AIMetadata))
	}
	var img1Meta struct {
		HeatmapURL   string   `json:"heatmap_url"`
		HeatmapModel string   `json:"heatmap_model"`
		MaxScore     *float64 `json:"max_score"`
	}
	if err := json.Unmarshal(img1Detail.AIMetadata, &img1Meta); err != nil || img1Meta.MaxScore == nil || *img1Meta.MaxScore != 0.91 || img1Meta.HeatmapModel != ModelDINOv2 {
		t.Fatalf("expected AI metadata max_score=0.91 and heatmap_model=dinov2, got: %+v (raw=%s err=%v)", img1Meta, string(img1Detail.AIMetadata), err)
	}
	img2Detail, err := env.reviews.GetImage(ctx, rev.ID, revImgs[1].ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(img2Detail.Objects) != 0 {
		t.Fatalf("expected 0 VOC objects on ng_02 (rejected by VLM), got %+v", img2Detail.Objects)
	}
	var img2Meta struct {
		Boxes []struct {
			Rejected bool `json:"rejected"`
		} `json:"boxes"`
	}
	if err := json.Unmarshal(img2Detail.AIMetadata, &img2Meta); err != nil || len(img2Meta.Boxes) != 1 || !img2Meta.Boxes[0].Rejected {
		t.Fatalf("expected rejected box metadata on ng_02, got: %s (err=%v)", string(img2Detail.AIMetadata), err)
	}

	// 8. Verify COCO + RLE + masks/*.png + heatmaps/*.png + summary.json ZIP export.
	ticket, err := env.svc.CreateExport(ctx, job.ID)
	if err != nil {
		t.Fatalf("CreateExport: %v", err)
	}
	parts := strings.Split(ticket.URL, "/")
	token := parts[len(parts)-1]
	var zipBuf bytes.Buffer
	if _, err := env.svc.StreamExport(ctx, job.ID, token, &zipBuf); err != nil {
		t.Fatalf("StreamExport: %v", err)
	}
	zr, err := zip.NewReader(bytes.NewReader(zipBuf.Bytes()), int64(zipBuf.Len()))
	if err != nil {
		t.Fatalf("open export zip: %v", err)
	}
	files := map[string]bool{}
	for _, f := range zr.File {
		files[f.Name] = true
	}
	if !files["coco.json"] || !files["summary.json"] {
		t.Fatalf("missing required export files: %v", files)
	}
	hasMask := false
	hasHeatmap := false
	for name := range files {
		if strings.HasPrefix(name, "masks/") && strings.HasSuffix(name, ".png") {
			hasMask = true
		}
		if strings.HasPrefix(name, "heatmaps/") && strings.HasSuffix(name, ".png") {
			hasHeatmap = true
		}
	}
	if !hasMask {
		t.Fatalf("expected masks/*.png in export zip, got files: %v", files)
	}
	if !hasHeatmap {
		t.Fatalf("expected heatmaps/*.png in export zip, got files: %v", files)
	}
}

func TestIntegrationPrelabelStandaloneInvoke(t *testing.T) {
	vlmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		raw, _ := json.Marshal(map[string]any{
			"is_defect":  true,
			"label":      "oil_stain",
			"reason":     "表面可见明显油污痕迹",
			"severity":   "mild",
			"confidence": 0.87,
		})
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": string(raw)}},
			},
		})
	}))
	defer vlmServer.Close()

	env := newIntegrationEnv(t, vlmServer.Client())
	ctx := context.Background()

	preset, err := env.svc.CreateVLMPreset(ctx, CreateVLMPresetInput{
		Name: "独立调用 VLM", Protocol: ProtocolOpenAI,
		APIBase: vlmServer.URL + "/v1", APIKey: "sk-key-1234", Model: "qwen-vl",
		DefaultVotes: 1, TimeoutSeconds: 10, IsDefault: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	imgB64 := base64.StdEncoding.EncodeToString(makeColoredPNG(t, 64, 64, color.RGBA{100, 100, 100, 255}))

	// 1. Direct VLM standalone whole-image invocation on Go backend.
	inv, err := env.svc.InvokeModel(ctx, ModelVLM, InvokeInput{
		ImageB64: imgB64,
		Params:   map[string]any{"preset_id": preset.ID, "votes": 1, "defect_types": []string{"oil_stain", "scratch"}},
	})
	if err != nil {
		t.Fatalf("InvokeModel(vlm): %v", err)
	}
	if inv.Status != StatusSucceeded || inv.Result == nil || inv.Result.ImageVerdict == nil || !inv.Result.ImageVerdict.IsDefect {
		t.Fatalf("unexpected VLM invocation result: %+v", inv)
	}

	// 2. Queued local GPU model invocation via compute agent.
	nodeID := env.addNodeWithPrelabelCaps(t, "gpu-node-2")
	invGD, err := env.svc.InvokeModel(ctx, ModelGroundingDINO, InvokeInput{
		ImageB64:    imgB64,
		Params:      map[string]any{"caption": "scratch . dent ."},
		WaitSeconds: 0,
	})
	if err != nil {
		t.Fatalf("InvokeModel(groundingdino): %v", err)
	}
	if invGD.Status != StatusQueued {
		t.Fatalf("expected queued invocation, got %s", invGD.Status)
	}
	claimed, err := env.models.ClaimTask(ctx, nodeID, []string{TaskKindInvoke}, 0)
	if err != nil || claimed == nil {
		t.Fatalf("claim invoke: task=%v err=%v", claimed, err)
	}
	invTask, ok := claimed.(*InvokeTask)
	if !ok || invTask.ID != invGD.ID || invTask.Model != ModelGroundingDINO {
		t.Fatalf("unexpected InvokeTask: %#v", claimed)
	}
	if err := env.svc.CompleteInvocation(ctx, invGD.ID, nodeID, InvokeResult{
		Model: ModelGroundingDINO, Width: 64, Height: 64, ElapsedSeconds: 0.42,
		Boxes: []Box{{X1: 5, Y1: 10, X2: 45, Y2: 50, Label: "scratch", Score: 0.79, SourceModel: ModelGroundingDINO}},
	}); err != nil {
		t.Fatalf("CompleteInvocation: %v", err)
	}
	done, err := env.svc.GetInvocation(ctx, invGD.ID)
	if err != nil {
		t.Fatal(err)
	}
	if done.Status != StatusSucceeded || done.Result == nil || len(done.Result.Boxes) != 1 || done.Result.Boxes[0].Label != "scratch" {
		t.Fatalf("unexpected completed invocation: %+v", done)
	}
}

func TestIntegrationPrelabelModelServicesLifecycleAndRouting(t *testing.T) {
	// Start a mock resident model HTTP server on a free loopback port.
	var predictCalls atomic.Int32
	mockServe := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/health":
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "ready": true})
		case "/predict":
			predictCalls.Add(1)
			if r.Header.Get("Authorization") == "" {
				http.Error(w, `{"ok":false,"error":"unauthorized"}`, http.StatusUnauthorized)
				return
			}
			_ = json.NewEncoder(w).Encode(servedPredictResponse{
				OK:             true,
				Model:          ModelGroundingDINO,
				Device:         "cuda:1",
				Width:          64,
				Height:         64,
				ElapsedSeconds: 0.08,
				Boxes: []Box{{
					X1: 8, Y1: 12, X2: 52, Y2: 48, Label: "dent", Score: 0.91, SourceModel: ModelGroundingDINO,
				}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockServe.Close()

	// Extract ephemeral port of mockServe.
	addr := mockServe.Listener.Addr().String()
	colonIdx := strings.LastIndex(addr, ":")
	mockHost := addr[:colonIdx]
	mockPort := 0
	for _, c := range addr[colonIdx+1:] {
		mockPort = mockPort*10 + int(c-'0')
	}

	env := newIntegrationEnv(t, mockServe.Client())
	ctx := context.Background()

	// Insert two online compute nodes: node1 with 2 GPUs, node2 with 1 GPU.
	hw2GPU := `{"in_container":false,"gpus":[{"index":0,"name":"NVIDIA GeForce RTX 4090","memory_total_bytes":25769803776},{"index":1,"name":"NVIDIA GeForce RTX 4090","memory_total_bytes":25769803776}]}`
	met2GPU := `{"gpus":[{"index":0,"memory_used_bytes":10737418240,"memory_total_bytes":25769803776,"utilization_percent":42,"temperature_c":61,"process_count":1},{"index":1,"memory_used_bytes":1073741824,"memory_total_bytes":25769803776,"utilization_percent":5,"temperature_c":40,"process_count":0}]}`
	var node1, node2 int64
	if err := env.db.QueryRow(ctx, `INSERT INTO compute_nodes (node_key, name, hostname, address, last_seen_at, hardware, metrics)
		VALUES ('gpu-a', 'GPU-Server-A', 'gpu-a', $1, now(), $2::jsonb, $3::jsonb) RETURNING id`,
		mockHost, hw2GPU, met2GPU).Scan(&node1); err != nil {
		t.Fatal(err)
	}
	if err := env.db.QueryRow(ctx, `INSERT INTO compute_nodes (node_key, name, hostname, address, last_seen_at, hardware)
		VALUES ('gpu-b', 'GPU-Server-B', 'gpu-b', '10.0.0.22', now(), '{"in_container":false,"gpus":[{"index":0,"name":"RTX 3090"}]}'::jsonb) RETURNING id`).Scan(&node2); err != nil {
		t.Fatal(err)
	}
	for _, nid := range []int64{node1, node2} {
		if err := env.svc.ReportCapabilities(ctx, nid, NodeCapabilitiesInput{
			ModelsDir:    "/data/prelabel/models",
			ServePortMin: 18100,
			ServePortMax: 18120,
			Capabilities: map[string]NodeModelCapability{
				ModelGroundingDINO: {RuntimeReady: true, WeightsReady: true},
				ModelDINOv2:        {RuntimeReady: true, WeightsReady: true},
				ModelSAM3:          {RuntimeReady: true, WeightsReady: true},
			},
		}); err != nil {
			t.Fatalf("ReportCapabilities(%d): %v", nid, err)
		}
	}

	// 1. ListServeNodes reports GPUs, free VRAM, and suggested port 18100.
	nodes, err := env.svc.ListServeNodes(ctx)
	if err != nil {
		t.Fatalf("ListServeNodes: %v", err)
	}
	if len(nodes) != 2 || nodes[0].SuggestedPort != 18100 || len(nodes[0].GPUs) != 2 {
		t.Fatalf("unexpected serve nodes: %+v", nodes)
	}
	if nodes[0].GPUs[1].MemoryFreeBytes == nil || *nodes[0].GPUs[1].MemoryFreeBytes <= 20<<30 {
		t.Fatalf("expected GPU 1 free VRAM > 20GiB, got %+v", nodes[0].GPUs[1])
	}

	// 2. Create service pinned to node1 cuda:1 on mockPort with API key auth.
	autoTrue := true
	autoFalse := false
	svc1, err := env.svc.CreateService(ctx, CreateServiceInput{
		Name:        "GroundingDINO 主力卡",
		Model:       ModelGroundingDINO,
		NodeID:      node1,
		Device:      "cuda:1",
		Port:        mockPort,
		AutoStart:   &autoTrue,
		AuthEnabled: true,
	})
	if err != nil {
		t.Fatalf("CreateService svc1: %v", err)
	}
	if svc1.APIKey == "" || !svc1.HasAPIKey || svc1.Port != mockPort || svc1.Device != "cuda:1" {
		t.Fatalf("unexpected created service: %+v", svc1)
	}

	// Port conflict on same node must return ErrConflict.
	_, conflictErr := env.svc.CreateService(ctx, CreateServiceInput{
		Model:  ModelSAM3,
		NodeID: node1,
		Device: "cuda:0",
		Port:   mockPort,
	})
	var pe *Error
	if !errors.As(conflictErr, &pe) || pe.Kind != ErrConflict {
		t.Fatalf("expected ErrConflict on duplicate (node, port), got %v", conflictErr)
	}

	// Reveal & rotate key.
	revealed, err := env.svc.RevealServiceAPIKey(ctx, svc1.ID)
	if err != nil || revealed.APIKey != svc1.APIKey {
		t.Fatalf("RevealServiceAPIKey: got %q want %q err=%v", revealed.APIKey, svc1.APIKey, err)
	}
	rotated, err := env.svc.RotateServiceAPIKey(ctx, svc1.ID)
	if err != nil || rotated.APIKey == "" || rotated.APIKey == svc1.APIKey {
		t.Fatalf("RotateServiceAPIKey failed: %+v err=%v", rotated, err)
	}

	// Second service on node1 with auto_start=false and auto-selected port 18100.
	svc2, err := env.svc.CreateService(ctx, CreateServiceInput{
		Model:     ModelSAM3,
		NodeID:    node1,
		Device:    "cuda:0",
		AutoStart: &autoFalse,
	})
	if err != nil {
		t.Fatalf("CreateService svc2: %v", err)
	}
	if svc2.Port != 18100 {
		t.Fatalf("expected auto-assigned port 18100, got %d", svc2.Port)
	}

	// 3. Trainer boot=1 desired list stops auto_start=false services and leaves auto_start=true running.
	desiredBoot, err := env.svc.GetNodeDesiredServices(ctx, node1, true)
	if err != nil {
		t.Fatalf("GetNodeDesiredServices(boot=true): %v", err)
	}
	if len(desiredBoot) != 2 {
		t.Fatalf("expected 2 desired entries for node1, got %+v", desiredBoot)
	}
	byID := map[int64]DesiredServiceSpec{}
	for _, d := range desiredBoot {
		byID[d.ID] = d
	}
	if byID[svc1.ID].DesiredState != ServiceDesiredRunning || byID[svc2.ID].DesiredState != ServiceDesiredStopped {
		t.Fatalf("expected svc1=running and svc2=stopped on boot, got %+v", desiredBoot)
	}
	svc2AfterBoot, err := env.svc.GetService(ctx, svc2.ID)
	if err != nil || svc2AfterBoot.DesiredState != ServiceDesiredStopped || svc2AfterBoot.Status != ServiceStatusStopped {
		t.Fatalf("expected svc2 stopped after boot, got %+v err=%v", svc2AfterBoot, err)
	}

	// 4. Report svc1 as running, verify ListModels running_services_count & direct InvokeModel routing.
	if err := env.svc.ReportNodeServicesStatus(ctx, node1, AgentServiceStatusBatch{
		Services: []AgentServiceStatusReport{{
			ID:            svc1.ID,
			ConfigVersion: byID[svc1.ID].ConfigVersion,
			Status:        ServiceStatusRunning,
			ActualDevice:  "cuda:1",
			RequestsTotal: 5,
			AvgLatencyMS:  82.5,
		}},
	}); err != nil {
		t.Fatalf("ReportNodeServicesStatus: %v", err)
	}

	models, err := env.svc.ListModels(ctx)
	if err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	gdRunning := 0
	for _, m := range models {
		if m.Key == ModelGroundingDINO {
			gdRunning = m.RunningServicesCount
		}
	}
	if gdRunning != 1 {
		t.Fatalf("expected GroundingDINO running_services_count=1, got %d", gdRunning)
	}

	// Invoke with prefer_service=true -> routes straight to mockServe without queuing!
	imgB64 := base64.StdEncoding.EncodeToString(makeColoredPNG(t, 64, 64, color.RGBA{90, 90, 90, 255}))
	preferTrue := true
	invDirect, err := env.svc.InvokeModel(ctx, ModelGroundingDINO, InvokeInput{
		ImageB64:      imgB64,
		Params:        map[string]any{"caption": "dent"},
		PreferService: &preferTrue,
	})
	if err != nil {
		t.Fatalf("InvokeModel via resident service: %v", err)
	}
	if invDirect.Status != StatusSucceeded || invDirect.ServiceID == nil || *invDirect.ServiceID != svc1.ID || predictCalls.Load() != 1 {
		t.Fatalf("expected direct resident invocation, got %+v calls=%d", invDirect, predictCalls.Load())
	}

	// ProxyServiceRequest forwards /health cleanly.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/v1/prelabel/services/1/health", nil)
	if err := env.svc.ProxyServiceRequest(ctx, rec, req, svc1.ID, "/health"); err != nil {
		t.Fatalf("ProxyServiceRequest: %v", err)
	}
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"ready":true`) {
		t.Fatalf("unexpected proxied response: code=%d body=%s", rec.Code, rec.Body.String())
	}

	// Invoke with prefer_service=false pinned to node2 + cuda:0 -> node1 must NOT claim it, node2 DOES claim it.
	preferFalse := false
	invPinned, err := env.svc.InvokeModel(ctx, ModelGroundingDINO, InvokeInput{
		ImageB64:      imgB64,
		PreferService: &preferFalse,
		NodeID:        &node2,
		Device:        "cuda:0",
		WaitSeconds:   0,
	})
	if err != nil {
		t.Fatalf("InvokeModel pinned: %v", err)
	}
	if claimedByWrongNode, err := env.models.ClaimTask(ctx, node1, []string{TaskKindInvoke}, 0); err != nil || claimedByWrongNode != nil {
		t.Fatalf("node1 should not claim task pinned to node2: task=%#v err=%v", claimedByWrongNode, err)
	}
	claimedByTarget, err := env.models.ClaimTask(ctx, node2, []string{TaskKindInvoke}, 0)
	if err != nil || claimedByTarget == nil {
		t.Fatalf("node2 should claim its pinned invoke task: task=%#v err=%v", claimedByTarget, err)
	}
	if task, ok := claimedByTarget.(*InvokeTask); !ok || task.ID != invPinned.ID || task.Device != "cuda:0" {
		t.Fatalf("unexpected claimed InvokeTask: %#v", claimedByTarget)
	}

	// 5. Idle timeout report flips desired_state & status to stopped.
	if err := env.svc.ReportNodeServicesStatus(ctx, node1, AgentServiceStatusBatch{
		Services: []AgentServiceStatusReport{{
			ID:            svc1.ID,
			ConfigVersion: byID[svc1.ID].ConfigVersion,
			Status:        ServiceStatusStopped,
			IdleStopped:   true,
		}},
	}); err != nil {
		t.Fatalf("ReportNodeServicesStatus idle_stopped: %v", err)
	}
	svc1Idle, err := env.svc.GetService(ctx, svc1.ID)
	if err != nil || svc1Idle.DesiredState != ServiceDesiredStopped || svc1Idle.Status != ServiceStatusStopped {
		t.Fatalf("expected svc1 idle-stopped, got %+v err=%v", svc1Idle, err)
	}
}
