package httpapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/okpool"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func TestOKPoolsHTTPEndpointsAndAgentCallbacks(t *testing.T) {
	db := dbtest.New(t)
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	log := slog.New(slog.DiscardHandler)

	datasets := dataset.NewService(dataset.Options{DB: db.Pool, Storage: st, Logger: log})
	projects := project.NewService(project.Options{DB: db.Pool, Logger: log})
	models := model.NewService(model.Options{DB: db.Pool, Storage: st, Logger: log})
	compSvc := compute.NewService(compute.Options{DB: db.Pool, Logger: log})
	okPoolSvc := okpool.NewService(okpool.Options{
		DB: db.Pool, Storage: st, Datasets: datasets, Projects: projects, Models: models, Logger: log,
	})

	const token = "test-node-token"
	h := NewHandler(Options{
		Logger:    log,
		DB:        db,
		Storage:   st,
		Datasets:  datasets,
		Projects:  projects,
		Models:    models,
		Compute:   compSvc,
		OKPools:   okPoolSvc,
		NodeToken: token,
	})

	ds, err := datasets.CreateDataset(ctx, dataset.CreateDatasetInput{Name: "http_ok_ds"})
	if err != nil {
		t.Fatal(err)
	}
	proj, err := projects.CreateProject(ctx, project.CreateProjectInput{
		Name:       "http_ok_proj",
		DatasetIDs: []int64{ds.ID},
	})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	for i, rel := range []string{"cam_1/ok_a.jpg", "cam_1/ok_b.jpg"} {
		if _, err := db.Pool.Exec(ctx, `INSERT INTO dataset_images
			(dataset_id, rel_path, size_bytes, mod_time, width, height, annotation_state, sort_key)
			VALUES ($1, $2, 512, $3, 600, 200, 'none', $4)`,
			ds.ID, rel, now, dataset.ImageSortKey(rel)); err != nil {
			t.Fatalf("seed img %d: %v", i, err)
		}
	}

	// 1. GET /ok-pools auto-creates default pool.
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/v1/projects/%d/ok-pools", proj.ID), nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET ok-pools status=%d body=%s", rec.Code, rec.Body.String())
	}
	var listResp struct {
		Items []okpool.Pool `json:"items"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil || len(listResp.Items) != 1 {
		t.Fatalf("decode pools: err=%v items=%d", err, len(listResp.Items))
	}
	poolID := listResp.Items[0].ID

	// 2. Import from dataset into staging.
	impBody := fmt.Sprintf(`{"dataset_id":%d,"annotation_state":"none","target_status":"staging"}`, ds.ID)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, fmt.Sprintf("/api/v1/projects/%d/ok-pools/%d/import/dataset", proj.ID, poolID), bytes.NewBufferString(impBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("import dataset status=%d body=%s", rec.Code, rec.Body.String())
	}

	// 3. promote-safe with empty criteria returns 422.
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, fmt.Sprintf("/api/v1/projects/%d/ok-pools/%d/items/promote-safe", proj.ID, poolID), bytes.NewBufferString(`{}`)))
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("empty promote-safe status=%d body=%s, want 422", rec.Code, rec.Body.String())
	}

	// 4. Register node, create audit, claim via TaskSource, complete with heatmap, verify Cache-Control header.
	node, err := compSvc.Register(ctx, compute.RegisterInput{
		NodeKey: "http-ok-node", Name: "node-1", Hostname: "h1", AgentVersion: "0.9.0",
		Hardware: &compute.Hardware{},
	}, "127.0.0.1")
	if err != nil {
		t.Fatal(err)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, fmt.Sprintf("/api/v1/projects/%d/ok-pools/%d/audits", proj.ID, poolID), bytes.NewBufferString(`{"scope":"staging","backbone":"dinov3_vits16"}`)))
	if rec.Code != http.StatusCreated {
		t.Fatalf("create audit status=%d body=%s", rec.Code, rec.Body.String())
	}

	claimed, err := okPoolSvc.ClaimAudit(ctx, node.NodeID)
	if err != nil || claimed == nil || len(claimed.Items) != 2 {
		t.Fatalf("ClaimAudit: (%+v, %v)", claimed, err)
	}

	fakeJPG := base64.StdEncoding.EncodeToString([]byte{0xFF, 0xD8, 0xFF, 0xD9})
	s0, p0 := 0.15, 0.0
	s1, p1 := 0.85, 100.0
	completePayload, _ := json.Marshal(okpool.AuditCompleteInput{
		Items: []okpool.AuditCompleteItem{
			{ItemID: claimed.Items[0].ItemID, DomainKey: "cam_1", LOOScore: &s0, LOORankPct: &p0, IsDedupKept: true},
			{ItemID: claimed.Items[1].ItemID, DomainKey: "cam_1", LOOScore: &s1, LOORankPct: &p1, IsDedupKept: true, HeatmapB64: fakeJPG},
		},
		Summary: map[string]any{"total": 2},
	})
	reqComplete := httptest.NewRequest(http.MethodPost, claimed.CompleteURL, bytes.NewReader(completePayload))
	reqComplete.Header.Set("Authorization", "Bearer "+token)
	reqComplete.Header.Set(nodeKeyHeader, "http-ok-node")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, reqComplete)
	if rec.Code != http.StatusOK {
		t.Fatalf("agent complete status=%d body=%s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/v1/projects/%d/ok-pools/%d/items/%d/heatmap", proj.ID, poolID, claimed.Items[1].ItemID), nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET heatmap status=%d body=%s", rec.Code, rec.Body.String())
	}
	if cc := rec.Header().Get("Cache-Control"); cc != "no-cache" {
		t.Fatalf("heatmap Cache-Control=%q, want %q", cc, "no-cache")
	}
}
