package reviewer

import (
	"archive/zip"
	"net/http"
	"slices"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/reviewfile"
)

func TestOfflineReviewerOKSampleLifecycle(t *testing.T) {
	ts := newTestServer(t)
	zipPath := buildTriageZipPackage(t, t.TempDir())
	sess := ts.open(zipPath)
	extractedDir := sess.Package.Path

	// 1. Image 202 has a prediction box -> marking OK must be rejected (422).
	var errResp map[string]any
	if code := ts.do(http.MethodPut, "/api/review/images/202/ok-sample", map[string]any{"ok_sample": true}, &errResp); code != http.StatusUnprocessableEntity {
		t.Fatalf("PUT ok-sample on boxed image 202: status=%d, want 422 (%+v)", code, errResp)
	}

	// 2. Image 201 has 0 boxes and status=pending -> marking OK sets ok_sample=true AND status=approved.
	var detail ImageDetail
	if code := ts.do(http.MethodPut, "/api/review/images/201/ok-sample", map[string]any{"ok_sample": true}, &detail); code != http.StatusOK {
		t.Fatalf("PUT ok-sample on 201: status=%d", code)
	}
	if !detail.OKSample || detail.Status != reviewfile.StatusApproved || detail.ReviewedAt == nil {
		t.Fatalf("201 after ok_sample=true: %+v", detail)
	}

	// 3. Image 206 marked needs_sample first, then marked OK -> preserves needs_sample.
	if code := ts.do(http.MethodPut, "/api/review/images/206/status", map[string]any{"status": reviewfile.StatusNeedsSample}, &detail); code != http.StatusOK {
		t.Fatalf("PUT status needs_sample on 206: status=%d", code)
	}
	if code := ts.do(http.MethodPut, "/api/review/images/206/ok-sample", map[string]any{"ok_sample": true}, &detail); code != http.StatusOK {
		t.Fatalf("PUT ok-sample on 206: status=%d", code)
	}
	if !detail.OKSample || detail.Status != reviewfile.StatusNeedsSample {
		t.Fatalf("206 after ok_sample=true on needs_sample: %+v", detail)
	}

	// 4. Filter by ok_sample=ok & check summary counts.
	var listResp struct {
		Items []Image `json:"items"`
		Total int     `json:"total"`
	}
	if code := ts.do(http.MethodGet, "/api/review/images"+query("ok_sample", "ok"), nil, &listResp); code != http.StatusOK {
		t.Fatalf("GET ok_sample=ok status=%d", code)
	}
	if !slices.Equal(ids(listResp.Items), []int64{201, 206}) || listResp.Total != 2 {
		t.Fatalf("ok_sample=ok = %v (total=%d), want [201 206]", ids(listResp.Items), listResp.Total)
	}
	var rev Summary
	if code := ts.do(http.MethodGet, "/api/review", nil, &rev); code != http.StatusOK {
		t.Fatalf("GET /api/review status=%d", code)
	}
	if rev.Counts.OKSample != 2 {
		t.Fatalf("Counts.OKSample = %d, want 2", rev.Counts.OKSample)
	}

	// 5. Drawing a box on 206 auto-clears ok_sample.
	if code := ts.do(http.MethodPut, "/api/review/images/206/annotation", map[string]any{
		"force":   true,
		"objects": []dataset.AnnotationObject{{Name: "scratch", Xmin: 1, Ymin: 1, Xmax: 10, Ymax: 10}},
	}, &detail); code != http.StatusOK {
		t.Fatalf("PUT annotation on 206: status=%d", code)
	}
	if detail.OKSample {
		t.Fatalf("expected 206 ok_sample to auto-clear when box saved, got %+v", detail)
	}

	// 6. Close and reopen extracted folder -> ok_sample persists from review-progress.json.
	if code := ts.do(http.MethodPost, "/api/close", nil, nil); code != http.StatusNoContent {
		t.Fatalf("POST /api/close status=%d", code)
	}
	ts.open(extractedDir)
	if code := ts.do(http.MethodGet, "/api/review/images/201", nil, &detail); code != http.StatusOK {
		t.Fatalf("GET 201 after reopen status=%d", code)
	}
	if !detail.OKSample || detail.Status != reviewfile.StatusApproved {
		t.Fatalf("201 after reopen = %+v", detail)
	}

	// 7. Export results zip includes ok_sample=true and reports ok_sample_changes=1.
	var exp ExportResult
	if code := ts.do(http.MethodPost, "/api/export", nil, &exp); code != http.StatusOK {
		t.Fatalf("POST /api/export status=%d", code)
	}
	if exp.OKSampleChanges != 1 || exp.Counts.OKSample != 1 {
		t.Fatalf("unexpected export result: %+v", exp)
	}

	zr, err := zip.OpenReader(exp.Path)
	if err != nil {
		t.Fatalf("open exported zip: %v", err)
	}
	defer zr.Close()
	var m *reviewfile.Manifest
	for _, f := range zr.File {
		if f.Name[len(f.Name)-len(reviewfile.ManifestFile):] == reviewfile.ManifestFile {
			rc, err := f.Open()
			if err != nil {
				t.Fatal(err)
			}
			m, err = reviewfile.ReadManifest(rc, maxManifestBytes)
			rc.Close()
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if m == nil {
		t.Fatalf("exported manifest missing")
	}
	for _, mi := range m.Images {
		if mi.ID == 201 && !mi.OKSample {
			t.Fatalf("exported manifest 201 ok_sample=false, want true")
		}
		if mi.ID == 206 && mi.OKSample {
			t.Fatalf("exported manifest 206 ok_sample=true, want false")
		}
	}
}
