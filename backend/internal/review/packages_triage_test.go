package review

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/reviewfile"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func TestImageQueryValidateTriageAndSort(t *testing.T) {
	valid := []ImageQuery{
		{},
		{AIBucket: FilterAll, Sort: SortPosition},
		{AIBucket: reviewfile.AIBucketP0Leak, Sort: SortRiskDesc},
		{AIBucket: reviewfile.AIBucketP1Suspect, Sort: SortRiskDesc},
		{AIBucket: reviewfile.AIBucketP2YoloFP},
		{AIBucket: reviewfile.AIBucketP2YoloOK},
		{AIBucket: reviewfile.AIBucketP3OK},
	}
	for _, q := range valid {
		if err := q.validate(); err != nil {
			t.Errorf("expected valid query %+v, got error: %v", q, err)
		}
	}

	invalid := []ImageQuery{
		{AIBucket: "invalid_bucket"},
		{Sort: "random"},
	}
	for _, q := range invalid {
		if err := q.validate(); err == nil {
			t.Errorf("expected invalid query %+v to fail validation", q)
		}
	}
}

func TestNormalizeAIBucketsAndParsePrelabelArtifactURL(t *testing.T) {
	got, err := normalizeAIBuckets([]string{"p3_ok", "p0_leak", "p3_ok", "p1_suspect"})
	if err != nil {
		t.Fatalf("normalizeAIBuckets: %v", err)
	}
	want := []string{"p0_leak", "p1_suspect", "p3_ok"}
	if !slices.Equal(got, want) {
		t.Fatalf("normalizeAIBuckets = %v, want %v", got, want)
	}
	if _, err := normalizeAIBuckets([]string{"p0_leak", "bogus"}); err == nil {
		t.Fatalf("expected invalid bucket to fail")
	}

	jid, kind, file, ok := parsePrelabelArtifactURL("/api/v1/prelabel/jobs/42/artifacts/heatmaps/img_1.png")
	if !ok || jid != 42 || kind != "heatmaps" || file != "img_1.png" {
		t.Fatalf("parsePrelabelArtifactURL(heatmap) = (%d, %q, %q, %v)", jid, kind, file, ok)
	}
	jid, kind, file, ok = parsePrelabelArtifactURL("/api/v1/prelabel/jobs/7/artifacts/review_panels/box_2.jpg")
	if !ok || jid != 7 || kind != "review_panels" || file != "box_2.jpg" {
		t.Fatalf("parsePrelabelArtifactURL(panel) = (%d, %q, %q, %v)", jid, kind, file, ok)
	}
	for _, bad := range []string{
		"",
		"/api/v1/prelabel/jobs/0/artifacts/heatmaps/a.png",
		"/api/v1/prelabel/jobs/42/artifacts/masks/a.png",
		"/api/v1/prelabel/jobs/42/artifacts/heatmaps/..",
		"/api/v1/other/42/artifacts/heatmaps/a.png",
	} {
		if _, _, _, ok := parsePrelabelArtifactURL(bad); ok {
			t.Errorf("expected parsePrelabelArtifactURL(%q) to return false", bad)
		}
	}
}

func TestPackAIAssetsRewritesURLsAndCopiesFiles(t *testing.T) {
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	jobDir := filepath.Join(st.Dir(storage.Prelabel), "jobs", "job-42")
	hmDir := filepath.Join(jobDir, "heatmaps")
	panelDir := filepath.Join(jobDir, "review_panels")
	if err := os.MkdirAll(hmDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(panelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	hmBytes := []byte("fake-heatmap-png")
	panelBytes := []byte("fake-panel-jpg")
	if err := os.WriteFile(filepath.Join(hmDir, "img_1.png"), hmBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(panelDir, "p_0.jpg"), panelBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	pkg := &Package{
		s:             &Service{storage: st},
		top:           "审图-9-测试",
		writtenAssets: map[string]bool{},
	}

	rawMeta := []byte(`{
		"triage_bucket":"p0_leak",
		"risk_score":0.92,
		"heatmap_url":"/api/v1/prelabel/jobs/42/artifacts/heatmaps/img_1.png",
		"boxes":[
			{"review_status":"vlm_labeled","review_panel_url":"/api/v1/prelabel/jobs/42/artifacts/review_panels/p_0.jpg"},
			{"review_status":"vlm_conflict","review_panel_url":"/api/v1/prelabel/jobs/42/artifacts/review_panels/missing.jpg"}
		]
	}`)

	var zipBuf bytes.Buffer
	zw := zip.NewWriter(&zipBuf)
	rewritten, hmAsset, panelAssets, err := pkg.packAIAssets(zw, rawMeta)
	if err != nil {
		t.Fatalf("packAIAssets: %v", err)
	}
	// Calling again with same artifact should deduplicate in zip.
	if _, _, _, err := pkg.packAIAssets(zw, rawMeta); err != nil {
		t.Fatalf("second packAIAssets: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	if hmAsset != "_ai_assets/heatmaps/j42_img_1.png" {
		t.Fatalf("hmAsset = %q", hmAsset)
	}
	if panelAssets["0"] != "_ai_assets/review_panels/j42_p_0.jpg" {
		t.Fatalf("panelAssets = %+v", panelAssets)
	}
	if _, exists := panelAssets["1"]; exists {
		t.Fatalf("missing panel should not be added to panelAssets: %+v", panelAssets)
	}

	var decoded struct {
		HeatmapURL string `json:"heatmap_url"`
		Boxes      []struct {
			ReviewPanelURL string `json:"review_panel_url"`
		} `json:"boxes"`
	}
	if err := json.Unmarshal(rewritten, &decoded); err != nil {
		t.Fatalf("unmarshal rewritten meta: %v", err)
	}
	if decoded.HeatmapURL != "/api/review/ai-assets/heatmaps/j42_img_1.png" {
		t.Fatalf("rewritten heatmap_url = %q", decoded.HeatmapURL)
	}
	if len(decoded.Boxes) != 2 || decoded.Boxes[0].ReviewPanelURL != "/api/review/ai-assets/review_panels/j42_p_0.jpg" {
		t.Fatalf("rewritten boxes = %+v", decoded.Boxes)
	}

	zr, err := zip.NewReader(bytes.NewReader(zipBuf.Bytes()), int64(zipBuf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if len(zr.File) != 2 {
		t.Fatalf("expected 2 deduplicated asset entries in zip, got %d", len(zr.File))
	}

	// Verify packageReadme includes AI bucket labels when specified.
	readme := string(packageReadme(&reviewfile.Manifest{
		Review:   reviewfile.ManifestReview{ID: 9, Name: "漏检复核"},
		Model:    reviewfile.ModelRef{ProjectName: "鸿浩侧面", Version: 1, YOLOVersion: "yolo11", Task: "detect"},
		Datasets: []reviewfile.ManifestDataset{{ID: 1, Name: "ds1", Folder: "ds1"}},
	}, []string{reviewfile.StatusPending}, []string{reviewfile.AIBucketP0Leak, reviewfile.AIBucketP1Suspect}, time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)))
	if !strings.Contains(readme, "AI 优先级分桶：P0 高危漏检、P1 边界存疑") {
		t.Fatalf("README missing AI bucket summary:\n%s", readme)
	}
}

func TestIntegrationTriageFilterSortBatchPackageAndRecycle(t *testing.T) {
	e := newTestEnv(t)
	ctx := context.Background()

	dsID := e.addDataset(t, "triage-ds", "triage_ds",
		testImage{rel: "a.png"},
		testImage{rel: "b.png"},
		testImage{rel: "c.png"},
		testImage{rel: "d.png"},
		testImage{rel: "e.png"},
		testImage{rel: "f.png"},
	)
	dsImgByPath := map[string]int64{}
	rows, err := e.db.Query(ctx, "SELECT rel_path, id FROM dataset_images WHERE dataset_id = $1", dsID)
	if err != nil {
		t.Fatal(err)
	}
	for rows.Next() {
		var rel string
		var id int64
		if err := rows.Scan(&rel, &id); err != nil {
			rows.Close()
			t.Fatal(err)
		}
		dsImgByPath[rel] = id
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}

	var jobID int64
	if err := e.db.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, status, pipeline)
		VALUES ('triage_review_job', 'succeeded', '[]'::jsonb) RETURNING id`).Scan(&jobID); err != nil {
		t.Fatal(err)
	}

	// Create prelabel heatmap & review panel artifacts for c.png so package packing exercises _ai_assets.
	jobDir := filepath.Join(e.st.Dir(storage.Prelabel), "jobs", fmt.Sprintf("job-%d", jobID))
	if err := os.MkdirAll(filepath.Join(jobDir, "heatmaps"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(jobDir, "review_panels"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jobDir, "heatmaps", "c_hm.png"), pngImage(t, 16, 16), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jobDir, "review_panels", "c_panel.jpg"), []byte("panel-jpg-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}

	cMeta := json.RawMessage(fmt.Sprintf(`{
		"triage_bucket":"p0_leak",
		"risk_score":0.95,
		"heatmap_url":"/api/v1/prelabel/jobs/%d/artifacts/heatmaps/c_hm.png",
		"boxes":[{"review_status":"vlm_labeled","review_panel_url":"/api/v1/prelabel/jobs/%d/artifacts/review_panels/c_panel.jpg"}]
	}`, jobID, jobID))

	r, err := e.svc.CreateFromPrelabel(ctx, CreatePrelabelReviewInput{
		PrelabelJobID: jobID,
		Name:          "分桶审图验证",
		PrelabelRef:   PrelabelRef{JobID: jobID, JobName: "triage_review_job", PresetKey: "yolo_leak_triage", Models: []string{"yolo", "dinov2", "vlm"}, StepCount: 11},
		ClassNames:    []string{"KeShang", "Other"},
		DatasetIDs:    []int64{dsID},
		Images: []PrelabelImageInput{
			{DatasetID: dsID, ImageID: dsImgByPath["a.png"], AIBucket: reviewfile.AIBucketP3OK, AIRiskScore: 0.05},
			{DatasetID: dsID, ImageID: dsImgByPath["b.png"], Boxes: []ResultBox{box("Other", 0.70, 2, 2, 12, 12)}, AIBucket: reviewfile.AIBucketP1Suspect, AIRiskScore: 0.70},
			{DatasetID: dsID, ImageID: dsImgByPath["c.png"], Boxes: []ResultBox{box("Other", 0.95, 4, 4, 18, 18)}, AIMetadata: cMeta, AIBucket: reviewfile.AIBucketP0Leak, AIRiskScore: 0.95},
			{DatasetID: dsID, ImageID: dsImgByPath["d.png"], Boxes: []ResultBox{box("Other", 0.70, 3, 3, 14, 14)}, AIBucket: reviewfile.AIBucketP1Suspect, AIRiskScore: 0.70},
			{DatasetID: dsID, ImageID: dsImgByPath["e.png"], AIBucket: reviewfile.AIBucketP3OK, AIRiskScore: 0.12},
			{DatasetID: dsID, ImageID: dsImgByPath["f.png"], Boxes: []ResultBox{box("KeShang", 0.62, 5, 5, 20, 20)}, AIBucket: reviewfile.AIBucketP2YoloFP, AIRiskScore: 0.48},
		},
	})
	if err != nil {
		t.Fatalf("CreateFromPrelabel: %v", err)
	}

	// 1. BucketCounts on review and dataset.
	wantBuckets := BucketCounts{P0Leak: 1, P1Suspect: 2, P2YoloFP: 1, P2YoloOK: 0, P3OK: 2}
	if r.Counts.BucketCounts == nil || *r.Counts.BucketCounts != wantBuckets {
		t.Fatalf("review bucket_counts = %+v, want %+v", r.Counts.BucketCounts, wantBuckets)
	}
	if len(r.Datasets) != 1 || r.Datasets[0].Counts.BucketCounts == nil || *r.Datasets[0].Counts.BucketCounts != wantBuckets {
		t.Fatalf("dataset bucket_counts = %+v, want %+v", r.Datasets[0].Counts.BucketCounts, wantBuckets)
	}

	// 2. Listing by ai_bucket and sort=risk_desc (including tied risk score 0.70 tie-broken by position ASC).
	byPos := e.images(t, r.ID, ImageQuery{Sort: SortPosition})
	if got := paths(byPos); !slices.Equal(got, []string{"a.png", "b.png", "c.png", "d.png", "e.png", "f.png"}) {
		t.Fatalf("position order = %v", got)
	}
	byRisk := e.images(t, r.ID, ImageQuery{Sort: SortRiskDesc})
	if got := paths(byRisk); !slices.Equal(got, []string{"c.png", "b.png", "d.png", "f.png", "e.png", "a.png"}) {
		t.Fatalf("risk_desc order = %v, want [c b d f e a]", got)
	}
	if got := paths(e.images(t, r.ID, ImageQuery{AIBucket: reviewfile.AIBucketP0Leak})); !slices.Equal(got, []string{"c.png"}) {
		t.Fatalf("p0_leak filter = %v", got)
	}
	if got := paths(e.images(t, r.ID, ImageQuery{AIBucket: reviewfile.AIBucketP1Suspect, Sort: SortRiskDesc})); !slices.Equal(got, []string{"b.png", "d.png"}) {
		t.Fatalf("p1_suspect risk_desc = %v", got)
	}
	if got := paths(e.images(t, r.ID, ImageQuery{AIBucket: reviewfile.AIBucketP3OK, Sort: SortRiskDesc})); !slices.Equal(got, []string{"e.png", "a.png"}) {
		t.Fatalf("p3_ok risk_desc = %v", got)
	}

	imgByPath := map[string]Image{}
	for _, img := range byPos {
		imgByPath[img.Path] = img
	}

	// 3. Neighbor navigation under sort=risk_desc (tied scores, boundaries, bucket filter, non-matching current image).
	nbB, err := e.svc.ImageNeighbors(ctx, r.ID, imgByPath["b.png"].ID, ImageQuery{Sort: SortRiskDesc})
	if err != nil || nbB.Position != 1 || !nbB.Matches || nbB.Total != 6 || nbB.Prev == nil || nbB.Prev.Path != "c.png" || nbB.Next == nil || nbB.Next.Path != "d.png" {
		t.Fatalf("risk_desc neighbors(b.png) = %+v, err=%v", nbB, err)
	}
	nbD, err := e.svc.ImageNeighbors(ctx, r.ID, imgByPath["d.png"].ID, ImageQuery{Sort: SortRiskDesc})
	if err != nil || nbD.Position != 2 || !nbD.Matches || nbD.Total != 6 || nbD.Prev == nil || nbD.Prev.Path != "b.png" || nbD.Next == nil || nbD.Next.Path != "f.png" {
		t.Fatalf("risk_desc neighbors(d.png) = %+v, err=%v", nbD, err)
	}
	nbC, err := e.svc.ImageNeighbors(ctx, r.ID, imgByPath["c.png"].ID, ImageQuery{Sort: SortRiskDesc})
	if err != nil || nbC.Position != 0 || !nbC.Matches || nbC.Prev != nil || nbC.Next == nil || nbC.Next.Path != "b.png" {
		t.Fatalf("risk_desc neighbors(c.png) = %+v, err=%v", nbC, err)
	}
	nbAFiltered, err := e.svc.ImageNeighbors(ctx, r.ID, imgByPath["a.png"].ID, ImageQuery{AIBucket: reviewfile.AIBucketP3OK, Sort: SortRiskDesc})
	if err != nil || nbAFiltered.Position != 1 || !nbAFiltered.Matches || nbAFiltered.Total != 2 || nbAFiltered.Prev == nil || nbAFiltered.Prev.Path != "e.png" || nbAFiltered.Next != nil {
		t.Fatalf("p3_ok risk_desc neighbors(a.png) = %+v, err=%v", nbAFiltered, err)
	}
	// Non-matching image (b.png, risk 0.70) inside p3_ok risk_desc view: 0 p3_ok images have score > 0.70, next is e.png (0.12).
	nbNonMatch, err := e.svc.ImageNeighbors(ctx, r.ID, imgByPath["b.png"].ID, ImageQuery{AIBucket: reviewfile.AIBucketP3OK, Sort: SortRiskDesc})
	if err != nil || nbNonMatch.Position != 0 || nbNonMatch.Matches || nbNonMatch.Total != 2 || nbNonMatch.Prev != nil || nbNonMatch.Next == nil || nbNonMatch.Next.Path != "e.png" {
		t.Fatalf("p3_ok risk_desc neighbors(non-matching b.png) = %+v, err=%v", nbNonMatch, err)
	}

	// 4. BatchSetStatus: batch-approve pending p3_ok images without touching needs_sample or other buckets.
	if _, err := e.svc.BatchSetStatus(ctx, r.ID, BatchStatusInput{Status: reviewfile.StatusApproved}); err == nil {
		t.Fatalf("expected BatchSetStatus without filter to fail")
	} else {
		wantKind(t, err, ErrInvalid, "至少需要指定")
	}
	for _, badRisk := range []float64{-0.1, 1.5, math.NaN(), math.Inf(1)} {
		v := badRisk
		if _, err := e.svc.BatchSetStatus(ctx, r.ID, BatchStatusInput{Status: reviewfile.StatusApproved, MaxRiskScore: &v}); err == nil {
			t.Fatalf("expected BatchSetStatus(max_risk_score=%v) to fail", badRisk)
		} else {
			wantKind(t, err, ErrInvalid, "max_risk_score")
		}
	}
	if _, err := e.svc.SetStatus(ctx, r.ID, imgByPath["e.png"].ID, reviewfile.StatusNeedsSample); err != nil {
		t.Fatal(err)
	}
	batchRes, err := e.svc.BatchSetStatus(ctx, r.ID, BatchStatusInput{
		AIBucket: reviewfile.AIBucketP3OK,
		Status:   reviewfile.StatusApproved,
	})
	if err != nil {
		t.Fatalf("BatchSetStatus(p3_ok -> approved): %v", err)
	}
	if batchRes.Updated != 1 {
		t.Fatalf("BatchSetStatus updated = %d, want 1 (only pending a.png)", batchRes.Updated)
	}
	if d := e.detail(t, r.ID, imgByPath["a.png"].ID); d.Status != reviewfile.StatusApproved || d.ReviewedAt == nil {
		t.Fatalf("a.png after batch approve = %+v", d.Image)
	}
	if d := e.detail(t, r.ID, imgByPath["e.png"].ID); d.Status != reviewfile.StatusNeedsSample {
		t.Fatalf("e.png must remain needs_sample, got %q", d.Status)
	}
	if d := e.detail(t, r.ID, imgByPath["c.png"].ID); d.Status != reviewfile.StatusPending {
		t.Fatalf("c.png (p0_leak) must remain pending, got %q", d.Status)
	}

	// 5. Bucket-filtered CreatePackage + download + manifest/asset verification.
	zipData, ticket := e.downloadPackage(t, r.ID, PackageInput{
		AIBuckets: []string{reviewfile.AIBucketP0Leak, reviewfile.AIBucketP2YoloFP},
	})
	if ticket.ImageCount != 2 {
		t.Fatalf("bucket-filtered package ImageCount = %d, want 2", ticket.ImageCount)
	}
	_, content := zipEntries(t, zipData)
	top := strings.TrimSuffix(ticket.FileName, ".zip")
	m := packageManifest(t, content, top)
	if len(m.Images) != 2 {
		t.Fatalf("manifest images len = %d, want 2", len(m.Images))
	}
	if m.Images[0].SourcePath != "c.png" || m.Images[0].AIBucket != reviewfile.AIBucketP0Leak || m.Images[0].AIRiskScore != 0.95 {
		t.Fatalf("manifest image[0] = %+v", m.Images[0])
	}
	if m.Images[1].SourcePath != "f.png" || m.Images[1].AIBucket != reviewfile.AIBucketP2YoloFP || m.Images[1].AIRiskScore != 0.48 {
		t.Fatalf("manifest image[1] = %+v", m.Images[1])
	}
	hmEntry := top + "/" + m.Images[0].HeatmapAsset
	panelEntry := top + "/" + m.Images[0].PanelAssets["0"]
	if m.Images[0].HeatmapAsset == "" || len(content[hmEntry]) == 0 {
		t.Fatalf("missing packed heatmap asset %q", hmEntry)
	}
	if m.Images[0].PanelAssets["0"] == "" || len(content[panelEntry]) == 0 {
		t.Fatalf("missing packed review panel asset %q", panelEntry)
	}
	if !strings.Contains(string(m.Images[0].AIMetadata), "/api/review/ai-assets/heatmaps/") ||
		!strings.Contains(string(m.Images[0].AIMetadata), "/api/review/ai-assets/review_panels/") {
		t.Fatalf("manifest ai_metadata URLs not rewritten: %s", string(m.Images[0].AIMetadata))
	}
	if readme := string(content[top+"/"+reviewfile.ReadmeFile]); !strings.Contains(readme, "P0 高危漏检") || !strings.Contains(readme, "P2b 疑似误报") {
		t.Fatalf("package README missing bucket info:\n%s", readme)
	}

	// 6. Dataset recycle and restore must preserve ai_bucket, ai_risk_score, ai_metadata, status, and BucketCounts.
	if err := e.datasets.DeleteDataset(ctx, dsID, false); err != nil {
		t.Fatalf("DeleteDataset: %v", err)
	}
	if during := e.review(t, r.ID); during.Counts.Total != 0 || during.Counts.BucketCounts != nil {
		t.Fatalf("review while dataset in bin = %+v", during.Counts)
	}
	if _, err := e.datasets.RestoreDataset(ctx, dsID, dataset.RestoreInput{}); err != nil {
		t.Fatalf("RestoreDataset: %v", err)
	}
	restored := e.review(t, r.ID)
	if restored.Status != StatusReady || restored.Counts.Total != 6 || restored.Counts.BucketCounts == nil || *restored.Counts.BucketCounts != wantBuckets {
		t.Fatalf("review after restore: status=%q counts=%+v", restored.Status, restored.Counts)
	}
	restoredRisk := e.images(t, r.ID, ImageQuery{Sort: SortRiskDesc})
	if got := paths(restoredRisk); !slices.Equal(got, []string{"c.png", "b.png", "d.png", "f.png", "e.png", "a.png"}) {
		t.Fatalf("risk_desc order after restore = %v", got)
	}
	dC := e.detail(t, r.ID, imgByPath["c.png"].ID)
	if dC.AIBucket != reviewfile.AIBucketP0Leak || dC.AIRiskScore != 0.95 || len(dC.AIMetadata) == 0 {
		t.Fatalf("c.png triage fields lost after restore: %+v", dC)
	}
	if dA := e.detail(t, r.ID, imgByPath["a.png"].ID); dA.AIBucket != reviewfile.AIBucketP3OK || dA.AIRiskScore != 0.05 || dA.Status != reviewfile.StatusApproved {
		t.Fatalf("a.png state lost after restore: %+v", dA.Image)
	}
	if dE := e.detail(t, r.ID, imgByPath["e.png"].ID); dE.AIBucket != reviewfile.AIBucketP3OK || dE.AIRiskScore != 0.12 || dE.Status != reviewfile.StatusNeedsSample {
		t.Fatalf("e.png state lost after restore: %+v", dE.Image)
	}
}
