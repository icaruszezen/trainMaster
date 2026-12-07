package reviewer

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/reviewfile"
)

func buildTriageZipPackage(t *testing.T, dir string) string {
	t.Helper()
	tp := newTestPackage()
	tp.images = []testImage{
		{id: 201, datasetID: 11, source: "p3_low.png"},
		{id: 202, datasetID: 11, source: "p0_high.png", predictions: []reviewfile.Prediction{pred("Other", 0.88, 2, 2, 16, 16)}},
		{id: 203, datasetID: 11, source: "p2_fp.png", predictions: []reviewfile.Prediction{pred("scratch", 0.55, 4, 4, 18, 18)}},
		{id: 204, datasetID: 12, source: "p1_mid.png", predictions: []reviewfile.Prediction{pred("Other", 0.62, 5, 5, 19, 19)}},
		{id: 205, datasetID: 12, source: "p2_ok.png", predictions: []reviewfile.Prediction{pred("dent", 0.91, 3, 3, 20, 20)}},
		{id: 206, datasetID: 12, source: "p3_second.png"},
	}

	m, files := tp.build(t)
	heatmapBytes := pngBytes(t, 16, 16)
	panelBytes := pngBytes(t, 24, 12)

	// Attach triage buckets, risk scores, AI metadata, and packaged AI assets.
	triageMeta := map[int64]struct {
		bucket string
		risk   float64
		hm     string
		panels map[string]string
		meta   string
	}{
		201: {reviewfile.AIBucketP3OK, 0.02, "", nil, `{"triage_bucket":"p3_ok","risk_score":0.02,"domain_group":"side_a#0"}`},
		202: {
			reviewfile.AIBucketP0Leak, 0.95,
			"_ai_assets/heatmaps/202.png",
			map[string]string{"box_0": "_ai_assets/review_panels/202_0.png"},
			`{"triage_bucket":"p0_leak","risk_score":0.95,"domain_group":"side_a#0","heatmap_url":"/api/review/ai-assets/heatmaps/202.png","boxes":[{"review_status":"vlm_labeled","vlm_reason":"边缘疑似漏检磕伤","review_panel_url":"/api/review/ai-assets/review_panels/202_0.png"}]}`,
		},
		203: {
			reviewfile.AIBucketP2YoloFP, 0.65,
			"",
			map[string]string{"box_0": "_ai_assets/review_panels/203_0.png"},
			`{"triage_bucket":"p2_yolo_fp","risk_score":0.65,"boxes":[{"review_status":"vlm_conflict","vlm_reason":"VLM判定疑似反光误报","review_panel_url":"/api/review/ai-assets/review_panels/203_0.png"}]}`,
		},
		204: {reviewfile.AIBucketP1Suspect, 0.72, "", nil, `{"triage_bucket":"p1_suspect","risk_score":0.72}`},
		205: {reviewfile.AIBucketP2YoloOK, 0.30, "", nil, `{"triage_bucket":"p2_yolo_ok","risk_score":0.30}`},
		206: {reviewfile.AIBucketP3OK, 0.05, "", nil, `{"triage_bucket":"p3_ok","risk_score":0.05}`},
	}

	for i := range m.Images {
		tm := triageMeta[m.Images[i].ID]
		m.Images[i].AIBucket = tm.bucket
		m.Images[i].AIRiskScore = tm.risk
		m.Images[i].HeatmapAsset = tm.hm
		m.Images[i].PanelAssets = tm.panels
		m.Images[i].AIMetadata = json.RawMessage(tm.meta)
	}

	top := reviewfile.PackageFolder(tp.reviewID, tp.name) + "/"
	var b bytes.Buffer
	zw := zip.NewWriter(&b)
	add := func(name string, data []byte) {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	add(top+reviewfile.ReadmeFile, []byte("AI 分桶审图包"))
	for _, img := range m.Images {
		if data, ok := files[img.Path]; ok {
			add(top+img.Path, data)
		}
		if data, ok := files[img.Annotation]; ok {
			add(top+img.Annotation, data)
		}
	}
	add(top+"_ai_assets/heatmaps/202.png", heatmapBytes)
	add(top+"_ai_assets/review_panels/202_0.png", panelBytes)
	add(top+"_ai_assets/review_panels/203_0.png", panelBytes)

	var mb bytes.Buffer
	if err := reviewfile.WriteManifest(&mb, m); err != nil {
		t.Fatal(err)
	}
	add(top+reviewfile.ManifestFile, mb.Bytes())
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	zipPath := filepath.Join(dir, "triage-package.zip")
	if err := os.WriteFile(zipPath, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return zipPath
}

func TestOfflineReviewerTriageAssetsSortAndBatchStatus(t *testing.T) {
	ts := newTestServer(t)
	zipPath := buildTriageZipPackage(t, t.TempDir())
	sess := ts.open(zipPath)
	extractedDir := sess.Package.Path

	// 1. GET /api/review returns bucket counts.
	var rev Summary
	if code := ts.do(http.MethodGet, "/api/review", nil, &rev); code != http.StatusOK {
		t.Fatalf("GET /api/review status=%d", code)
	}
	if rev.Counts.BucketCounts == nil {
		t.Fatalf("expected non-nil bucket_counts, got nil")
	}
	wantBuckets := BucketCounts{P0Leak: 1, P1Suspect: 1, P2YoloFP: 1, P2YoloOK: 1, P3OK: 2}
	if *rev.Counts.BucketCounts != wantBuckets {
		t.Fatalf("bucket_counts = %+v, want %+v", *rev.Counts.BucketCounts, wantBuckets)
	}

	// 2. List sorted by risk_desc.
	var listResp struct {
		Items []Image `json:"items"`
		Total int     `json:"total"`
	}
	if code := ts.do(http.MethodGet, "/api/review/images"+query("sort", "risk_desc"), nil, &listResp); code != http.StatusOK {
		t.Fatalf("GET /api/review/images sort=risk_desc status=%d", code)
	}
	gotOrder := ids(listResp.Items)
	wantOrder := []int64{202, 204, 203, 205, 206, 201}
	if !slices.Equal(gotOrder, wantOrder) {
		t.Fatalf("risk_desc order = %v, want %v", gotOrder, wantOrder)
	}
	if listResp.Items[0].AIBucket != reviewfile.AIBucketP0Leak || listResp.Items[0].AIRiskScore != 0.95 {
		t.Fatalf("top item triage mismatch: %+v", listResp.Items[0])
	}

	// 3. Filter by ai_bucket + risk_desc.
	listResp.Items = nil
	if code := ts.do(http.MethodGet, "/api/review/images"+query("ai_bucket", "p3_ok", "sort", "risk_desc"), nil, &listResp); code != http.StatusOK {
		t.Fatalf("GET /api/review/images ai_bucket=p3_ok status=%d", code)
	}
	if !slices.Equal(ids(listResp.Items), []int64{206, 201}) {
		t.Fatalf("p3_ok filtered order = %v, want [206 201]", ids(listResp.Items))
	}

	// 4. Neighbors follow risk_desc ordering.
	var nb Neighbors
	if code := ts.do(http.MethodGet, "/api/review/images/204/neighbors"+query("sort", "risk_desc"), nil, &nb); code != http.StatusOK {
		t.Fatalf("GET neighbors status=%d", code)
	}
	if nb.Position != 1 || nb.Total != 6 || nb.Prev == nil || nb.Prev.ID != 202 || nb.Next == nil || nb.Next.ID != 203 {
		t.Fatalf("neighbors(204, risk_desc) = %+v, want pos=1 prev=202 next=203", nb)
	}

	// 5. Image detail exposes ai_metadata, ai_bucket, ai_risk_score.
	var detail ImageDetail
	if code := ts.do(http.MethodGet, "/api/review/images/202", nil, &detail); code != http.StatusOK {
		t.Fatalf("GET /api/review/images/202 status=%d", code)
	}
	if detail.AIBucket != reviewfile.AIBucketP0Leak || detail.AIRiskScore != 0.95 {
		t.Fatalf("detail triage fields mismatch: %+v", detail)
	}
	if len(detail.AIMetadata) == 0 || !bytes.Contains(detail.AIMetadata, []byte("边缘疑似漏检磕伤")) {
		t.Fatalf("detail ai_metadata missing VLM rationale: %s", detail.AIMetadata)
	}

	// 6. Packaged AI assets are extracted and served via /api/review/ai-assets/{kind}/{file}.
	resp, data := ts.get("/api/review/ai-assets/heatmaps/202.png")
	if resp.StatusCode != http.StatusOK || len(data) == 0 {
		t.Fatalf("GET heatmap asset status=%d len=%d", resp.StatusCode, len(data))
	}
	resp, data = ts.get("/api/review/ai-assets/review_panels/202_0.png")
	if resp.StatusCode != http.StatusOK || len(data) == 0 {
		t.Fatalf("GET review panel asset status=%d len=%d", resp.StatusCode, len(data))
	}
	// Reject invalid asset kind & traversal.
	resp, _ = ts.get("/api/review/ai-assets/other/202.png")
	if resp.StatusCode == http.StatusOK {
		t.Fatalf("expected invalid asset kind to fail, got 200")
	}
	resp, _ = ts.get("/api/review/ai-assets/heatmaps/..%2Freview.json")
	if resp.StatusCode == http.StatusOK {
		t.Fatalf("expected asset traversal to fail, got 200")
	}

	// 7. POST /api/review/batch-status rejects invalid max_risk_score, then approves pending p3_ok images and persists across reopen.
	if code := ts.do(http.MethodPost, "/api/review/batch-status", map[string]any{
		"status":         reviewfile.StatusApproved,
		"max_risk_score": 1.5,
	}, nil); code != http.StatusUnprocessableEntity {
		t.Fatalf("POST /api/review/batch-status with max_risk_score=1.5 status=%d, want 422", code)
	}
	var batchRes BatchStatusResult
	if code := ts.do(http.MethodPost, "/api/review/batch-status", map[string]any{
		"status":         reviewfile.StatusApproved,
		"ai_bucket":      reviewfile.AIBucketP3OK,
		"current_status": reviewfile.StatusPending,
	}, &batchRes); code != http.StatusOK {
		t.Fatalf("POST /api/review/batch-status status=%d", code)
	}
	if batchRes.Updated != 2 {
		t.Fatalf("batchRes = %+v, want updated=2", batchRes)
	}
	var revAfter Summary
	if code := ts.do(http.MethodGet, "/api/review", nil, &revAfter); code != http.StatusOK {
		t.Fatalf("GET /api/review after batch status=%d", code)
	}
	if revAfter.Counts.Approved != 2 || revAfter.Counts.Pending != 4 {
		t.Fatalf("counts after batch = %+v, want approved=2 pending=4", revAfter.Counts)
	}

	// Close first server's package lock, then reopen the extracted folder in a fresh server
	// to verify review-progress.json persistence.
	if code := ts.do(http.MethodPost, "/api/close", nil, nil); code != http.StatusNoContent {
		t.Fatalf("POST /api/close status=%d", code)
	}
	ts2 := newTestServer(t)
	ts2.open(extractedDir)
	var rev2 Summary
	if code := ts2.do(http.MethodGet, "/api/review", nil, &rev2); code != http.StatusOK {
		t.Fatalf("reopen GET /api/review status=%d", code)
	}
	if rev2.Counts.Approved != 2 || rev2.Counts.Pending != 4 {
		t.Fatalf("reopened counts = %+v, want approved=2 pending=4", rev2.Counts)
	}

	// 8. Export results zip: verifies batch-approved statuses are exported and bulky _ai_assets/ai_metadata are stripped.
	var expRes ExportResult
	if code := ts2.do(http.MethodPost, "/api/export", nil, &expRes); code != http.StatusOK {
		t.Fatalf("POST /api/export status=%d", code)
	}
	if expRes.StatusChanges != 2 || expRes.Counts.Approved != 2 {
		t.Fatalf("export result unexpected: %+v", expRes)
	}
	zr, err := zip.OpenReader(expRes.Path)
	if err != nil {
		t.Fatalf("open exported results zip: %v", err)
	}
	defer zr.Close()
	var exportedManifest *reviewfile.Manifest
	for _, f := range zr.File {
		if filepath.Base(f.Name) == reviewfile.ManifestFile {
			rc, err := f.Open()
			if err != nil {
				t.Fatal(err)
			}
			exportedManifest, err = reviewfile.ReadManifest(rc, 1<<20)
			_ = rc.Close()
			if err != nil {
				t.Fatalf("ReadManifest(exported results): %v", err)
			}
		}
	}
	if exportedManifest == nil {
		t.Fatalf("exported results zip missing review.json")
	}
	for _, img := range exportedManifest.Images {
		if img.HeatmapAsset != "" || len(img.PanelAssets) != 0 || len(img.AIMetadata) != 0 {
			t.Errorf("exported results image %d should strip bulky AI assets/metadata, got hm=%q panels=%v meta=%s",
				img.ID, img.HeatmapAsset, img.PanelAssets, img.AIMetadata)
		}
		if img.ID == 201 || img.ID == 206 {
			if img.Status != reviewfile.StatusApproved {
				t.Errorf("exported P3 image %d status = %q, want approved", img.ID, img.Status)
			}
		}
	}
}
