package okpool

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"path"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func TestIntegrationOKPoolLifecycle(t *testing.T) {
	db := dbtest.New(t)
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	dsSvc := dataset.NewService(dataset.Options{DB: db.Pool, Storage: st, Logger: log})
	projSvc := project.NewService(project.Options{DB: db.Pool, Logger: log})
	modSvc := model.NewService(model.Options{DB: db.Pool, Storage: st, Logger: log})
	compSvc := compute.NewService(compute.Options{DB: db.Pool, Logger: log})
	svc := NewService(Options{
		DB:       db.Pool,
		Storage:  st,
		Datasets: dsSvc,
		Projects: projSvc,
		Models:   modSvc,
		Logger:   log,
	})

	ctx := context.Background()

	// 1. Create a dataset + project and seed images across two camera leaf folders.
	ds, err := dsSvc.CreateDataset(ctx, dataset.CreateDatasetInput{Name: "鸿浩平面测试集"})
	if err != nil {
		t.Fatalf("CreateDataset: %v", err)
	}
	proj, err := projSvc.CreateProject(ctx, project.CreateProjectInput{
		Name:       "北京鸿浩_镀锌_平面_测试",
		DatasetIDs: []int64{ds.ID},
	})
	if err != nil {
		t.Fatalf("CreateProject: %v", err)
	}

	// Seed 5 images: 2 empty in cam11, 3 unannotated in cam11/cam12 for review triage import.
	seedImages := []struct {
		rel   string
		state string
	}{
		{"2026-11-10-14/NG/camera_11_train/ok_empty_1.jpg", "empty"},
		{"2026-11-10-14/NG/camera_11_train/ok_empty_2.jpg", "empty"},
		{"2026-11-10-14/NG/camera_11_train/p3_1.jpg", "none"},
		{"2026-11-10-14/NG/camera_12_train/p3_2.jpg", "none"},
		{"2026-11-10-14/NG/camera_12_train/p2_fp_1.jpg", "none"},
	}
	var imgIDs []int64
	now := time.Now().UTC()
	for i, img := range seedImages {
		var id int64
		if err := db.Pool.QueryRow(ctx, `INSERT INTO dataset_images
			(dataset_id, rel_path, size_bytes, mod_time, width, height, annotation_state, sort_key)
			VALUES ($1, $2, 1024, $3, 900, 300, $4, $5) RETURNING id`,
			ds.ID, img.rel, now, img.state, dataset.ImageSortKey(img.rel)).Scan(&id); err != nil {
			t.Fatalf("seed image %d: %v", i, err)
		}
		imgIDs = append(imgIDs, id)
	}
	_, _ = db.Pool.Exec(ctx, `UPDATE datasets SET image_count = 5, empty_count = 2 WHERE id = $1`, ds.ID)

	// Seed two ready reviews so we can test multi-review intersection on p3_ok + p2_yolo_fp.
	var r1ID, r2ID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO reviews (name, project_id, model_ref, options, status, source_kind)
		VALUES ('Review 17', $1, '{}', '{}', 'ready', 'prelabel') RETURNING id`, proj.ID).Scan(&r1ID); err != nil {
		t.Fatalf("seed review 1: %v", err)
	}
	if err := db.Pool.QueryRow(ctx, `INSERT INTO reviews (name, project_id, model_ref, options, status, source_kind)
		VALUES ('Review 23', $1, '{}', '{}', 'ready', 'prelabel') RETURNING id`, proj.ID).Scan(&r2ID); err != nil {
		t.Fatalf("seed review 2: %v", err)
	}
	for _, rid := range []int64{r1ID, r2ID} {
		if _, err := db.Pool.Exec(ctx, `INSERT INTO review_datasets (review_id, dataset_id, position, folder, dataset_name)
			VALUES ($1, $2, 0, 'ds1', $3)`, rid, ds.ID, ds.Name); err != nil {
			t.Fatalf("seed review_dataset %d: %v", rid, err)
		}
	}
	// imgIDs[2]: p3_ok in BOTH r1 & r2 (consensus)
	// imgIDs[3]: p3_ok in r1 only (excluded by intersection, included by union)
	// imgIDs[4]: p2_yolo_fp in BOTH r1 & r2
	posByReview := map[int64]int{}
	for _, row := range []struct {
		rid    int64
		idx    int
		bucket string
	}{
		{r1ID, 2, "p3_ok"},
		{r2ID, 2, "p3_ok"},
		{r1ID, 3, "p3_ok"},
		{r1ID, 4, "p2_yolo_fp"},
		{r2ID, 4, "p2_yolo_fp"},
	} {
		pos := posByReview[row.rid]
		posByReview[row.rid] = pos + 1
		rel := seedImages[row.idx].rel
		fn := path.Base(rel)
		if _, err := db.Pool.Exec(ctx, `INSERT INTO review_images
			(review_id, dataset_id, image_id, position, rel_path, file_name, package_path, annotation_path, image_version, status, ai_metadata)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'v1', 'pending', jsonb_build_object('triage_bucket', $9::text))`,
			row.rid, ds.ID, imgIDs[row.idx], pos, rel, fn, "ds1/"+rel, fmt.Sprintf("ds1/ann_%d.xml", pos), row.bucket); err != nil {
			t.Fatalf("seed review_image: %v", err)
		}
	}

	// 2. ListPools auto-creates default pool.
	pools, err := svc.ListPools(ctx, proj.ID)
	if err != nil || len(pools) != 1 {
		t.Fatalf("ListPools got (%d, %v), want 1", len(pools), err)
	}
	pool := pools[0]

	// 3. ListImportSources exposes dataset empty counts + leaf folders + review buckets.
	sources, err := svc.ListImportSources(ctx, proj.ID)
	if err != nil {
		t.Fatalf("ListImportSources: %v", err)
	}
	if len(sources.Datasets) != 1 || sources.Datasets[0].EmptyCount != 2 || len(sources.Datasets[0].LeafFolders) != 2 {
		t.Fatalf("unexpected import source datasets: %+v", sources.Datasets)
	}
	if len(sources.Reviews) != 2 {
		t.Fatalf("unexpected import source reviews: %+v", sources.Reviews)
	}

	// 4. Import empty images directly into verified pool.
	imp1, err := svc.ImportFromDataset(ctx, proj.ID, pool.ID, ImportDatasetInput{
		DatasetID:       ds.ID,
		AnnotationState: "empty",
	})
	if err != nil {
		t.Fatalf("ImportFromDataset: %v", err)
	}
	if imp1.Imported != 2 || imp1.TargetStatus != StatusVerified || imp1.DomainCounts["camera_11_train"] != 2 {
		t.Fatalf("unexpected dataset import result: %+v", imp1)
	}

	// 5. Import multi-review intersection of p3_ok + p2_yolo_fp into staging pool.
	imp2, err := svc.ImportFromReviews(ctx, proj.ID, pool.ID, ImportReviewInput{
		ReviewIDs:     []int64{r1ID, r2ID},
		Consensus:     "intersection",
		TriageBuckets: []string{"p3_ok", "p2_yolo_fp"},
	})
	if err != nil {
		t.Fatalf("ImportFromReviews: %v", err)
	}
	// Only imgIDs[2] (cam11 p3_ok) and imgIDs[4] (cam12 p2_yolo_fp) exist in BOTH reviews!
	if imp2.Imported != 2 || imp2.TargetStatus != StatusStaging {
		t.Fatalf("unexpected review intersection import: %+v", imp2)
	}
	if imp2.DomainCounts["camera_11_train"] != 1 || imp2.DomainCounts["camera_12_train"] != 1 {
		t.Fatalf("unexpected domain counts: %+v", imp2.DomainCounts)
	}

	// 6. Queue & claim an ok_pool_audit via compute node, report progress, complete with heatmap.
	node, err := compSvc.Register(ctx, compute.RegisterInput{
		NodeKey:      "test-node-key",
		Name:         "csn-t40-test",
		Hostname:     "test",
		AgentVersion: "0.9.0",
		Hardware:     &compute.Hardware{},
	}, "127.0.0.1")
	if err != nil {
		t.Fatalf("register compute node: %v", err)
	}
	audit, err := svc.CreateAudit(ctx, proj.ID, pool.ID, CreateAuditInput{
		Scope:        ScopeStaging,
		Backbone:     "dinov3_vits16",
		ResizeMode:   "letterbox",
		TargetNodeID: &node.NodeID,
		TargetDevice: "cuda:0",
	})
	if err != nil {
		t.Fatalf("CreateAudit: %v", err)
	}
	if audit.ProgressTotal != 2 || audit.Status != AuditQueued {
		t.Fatalf("unexpected audit: %+v", audit)
	}

	claimed, err := svc.ClaimAudit(ctx, node.NodeID)
	if err != nil || claimed == nil {
		t.Fatalf("ClaimAudit: (%+v, %v)", claimed, err)
	}
	if claimed.Kind != TaskKindAudit || len(claimed.Items) != 2 || claimed.Device != "cuda:0" {
		t.Fatalf("unexpected claimed task: %+v", claimed)
	}
	if err := svc.ReportAuditProgress(ctx, node.NodeID, claimed.ID, AuditProgressInput{
		Stage: "extracting", ProgressDone: 1, ProgressTotal: 2,
	}); err != nil {
		t.Fatalf("ReportAuditProgress: %v", err)
	}

	lowScore, lowPct := 0.18, 0.0
	highScore, highPct := 0.88, 100.0
	fakeJPEG := base64.StdEncoding.EncodeToString([]byte{0xFF, 0xD8, 0xFF, 0xD9})
	if err := svc.CompleteAudit(ctx, node.NodeID, claimed.ID, AuditCompleteInput{
		Items: []AuditCompleteItem{
			{ItemID: claimed.Items[0].ItemID, DomainKey: claimed.Items[0].DomainKey, LOOScore: &lowScore, LOORankPct: &lowPct, IsDedupKept: true},
			{ItemID: claimed.Items[1].ItemID, DomainKey: claimed.Items[1].DomainKey, LOOScore: &highScore, LOORankPct: &highPct, IsDedupKept: true, HeatmapB64: fakeJPEG},
		},
		Summary: map[string]any{"total": 2, "dedup_dropped": 0},
	}); err != nil {
		t.Fatalf("CompleteAudit: %v", err)
	}

	// Verify heatmap file can be opened safely.
	hf, _, err := svc.OpenItemHeatmap(ctx, proj.ID, pool.ID, claimed.Items[1].ItemID)
	if err != nil {
		t.Fatalf("OpenItemHeatmap: %v", err)
	}
	raw, _ := io.ReadAll(hf)
	_ = hf.Close()
	if len(raw) != 4 {
		t.Fatalf("unexpected heatmap len %d", len(raw))
	}

	// Verify ListItems sorts highest LOO outlier first.
	stagingList, err := svc.ListItems(ctx, proj.ID, pool.ID, ListItemsQuery{Status: StatusStaging})
	if err != nil || len(stagingList.Items) != 2 {
		t.Fatalf("ListItems staging: (%+v, %v)", stagingList, err)
	}
	if stagingList.Items[0].ID != claimed.Items[1].ItemID || !stagingList.Items[0].HasHeatmap {
		t.Fatalf("expected highest LOO item first with heatmap, got %+v", stagingList.Items[0])
	}

	// 7. PromoteSafeStaging rejects empty criteria, then promotes only the low-risk item (loo_rank_pct <= 80).
	if _, err := svc.PromoteSafeStaging(ctx, proj.ID, pool.ID, PromoteSafeInput{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for empty PromoteSafeStaging, got %v", err)
	}
	maxPct := 80.0
	promo, err := svc.PromoteSafeStaging(ctx, proj.ID, pool.ID, PromoteSafeInput{
		MaxLOORankPct:     &maxPct,
		ExcludeDuplicates: true,
	})
	if err != nil || promo.Promoted != 1 {
		t.Fatalf("PromoteSafeStaging: (%+v, %v)", promo, err)
	}

	// 8. Freeze snapshot ok-v1, then promote the remaining item and freeze ok-v2, then diff them.
	snap1, err := svc.CreateSnapshot(ctx, proj.ID, pool.ID, CreateSnapshotInput{Description: "首批基线快照"})
	if err != nil {
		t.Fatalf("CreateSnapshot v1: %v", err)
	}
	if snap1.Version != 1 || snap1.ImageCount != 3 {
		t.Fatalf("unexpected snap1: %+v", snap1)
	}

	if _, err := svc.BatchItems(ctx, proj.ID, pool.ID, BatchActionInput{
		ItemIDs: []int64{claimed.Items[1].ItemID},
		Action:  "promote",
	}); err != nil {
		t.Fatalf("BatchItems promote: %v", err)
	}
	snap2, err := svc.CreateSnapshot(ctx, proj.ID, pool.ID, CreateSnapshotInput{Description: "补充 cam12 样本"})
	if err != nil {
		t.Fatalf("CreateSnapshot v2: %v", err)
	}
	if snap2.Version != 2 || snap2.ImageCount != 4 {
		t.Fatalf("unexpected snap2: %+v", snap2)
	}

	diff, err := svc.DiffSnapshots(ctx, proj.ID, pool.ID, snap1.ID, snap2.ID)
	if err != nil {
		t.Fatalf("DiffSnapshots: %v", err)
	}
	if diff.AddedCount != 1 || diff.RemovedCount != 0 || diff.UnchangedCount != 3 {
		t.Fatalf("unexpected diff: %+v", diff)
	}

	// 8b. Reassign domain of one item -> snapshot v3 diff must show -1 from old domain and +1 in new domain.
	if _, err := svc.BatchItems(ctx, proj.ID, pool.ID, BatchActionInput{
		ItemIDs:   []int64{claimed.Items[1].ItemID},
		Action:    "set_domain",
		DomainKey: "camera_13_train",
	}); err != nil {
		t.Fatalf("BatchItems set_domain: %v", err)
	}
	snap3, err := svc.CreateSnapshot(ctx, proj.ID, pool.ID, CreateSnapshotInput{Description: "调整域归属"})
	if err != nil {
		t.Fatalf("CreateSnapshot v3: %v", err)
	}
	diffMove, err := svc.DiffSnapshots(ctx, proj.ID, pool.ID, snap2.ID, snap3.ID)
	if err != nil {
		t.Fatalf("DiffSnapshots move: %v", err)
	}
	if diffMove.AddedCount != 1 || diffMove.RemovedCount != 1 || diffMove.UnchangedCount != 3 {
		t.Fatalf("unexpected domain-move diff: %+v", diffMove)
	}
	if diffMove.PerDomain["camera_12_train"].Removed != 1 || diffMove.PerDomain["camera_13_train"].Added != 1 {
		t.Fatalf("unexpected domain-move per_domain: %+v", diffMove.PerDomain)
	}

	// 8c. MaxPerDomain on repeat import skips existing items and imports new items up to limit.
	impRepeat, err := svc.ImportFromDataset(ctx, proj.ID, pool.ID, ImportDatasetInput{
		DatasetID:       ds.ID,
		AnnotationState: "none",
		MaxPerDomain:    1,
	})
	if err != nil {
		t.Fatalf("repeat ImportFromDataset: %v", err)
	}
	// imgIDs[3] (camera_12_train/p3_2.jpg) was not imported by intersection earlier, so it MUST be imported now.
	if impRepeat.Imported != 1 {
		t.Fatalf("expected 1 newly imported item on repeat with MaxPerDomain=1, got %+v", impRepeat)
	}

	// 8d. Audit cancel + CompleteAudit TOCTOU protection, plus explicit TopKHeatmaps=0.
	zero := 0
	audit2, err := svc.CreateAudit(ctx, proj.ID, pool.ID, CreateAuditInput{
		Scope:        ScopeAll,
		Backbone:     "dinov3_vits16",
		TopKHeatmaps: &zero,
		TargetNodeID: &node.NodeID,
	})
	if err != nil {
		t.Fatalf("CreateAudit #2: %v", err)
	}
	// Duplicate concurrent audit must return ErrConflict.
	if _, err := svc.CreateAudit(ctx, proj.ID, pool.ID, CreateAuditInput{Scope: ScopeAll}); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict for concurrent audit, got %v", err)
	}
	claimed2, err := svc.ClaimAudit(ctx, node.NodeID)
	if err != nil || claimed2 == nil {
		t.Fatalf("ClaimAudit #2: (%+v, %v)", claimed2, err)
	}
	if gotTopK, ok := claimed2.Options["top_k_heatmaps"].(float64); !ok || gotTopK != 0 {
		t.Fatalf("expected top_k_heatmaps=0, got %#v", claimed2.Options["top_k_heatmaps"])
	}
	if _, err := svc.CancelAudit(ctx, proj.ID, pool.ID, audit2.ID); err != nil {
		t.Fatalf("CancelAudit: %v", err)
	}
	if err := svc.CompleteAudit(ctx, node.NodeID, audit2.ID, AuditCompleteInput{
		Items: []AuditCompleteItem{{ItemID: claimed2.Items[0].ItemID, IsDedupKept: true}},
	}); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict completing canceled audit, got %v", err)
	}
	if err := svc.FailAudit(ctx, node.NodeID, audit2.ID, AuditFailInput{Error: "late fail", Retryable: true}); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict failing canceled audit, got %v", err)
	}

	// 9. EnsureUploadDataset creates dedicated project OK dataset once and reuses it.
	ref1, err := svc.EnsureUploadDataset(ctx, proj.ID, pool.ID)
	if err != nil || !ref1.Created {
		t.Fatalf("EnsureUploadDataset #1: (%+v, %v)", ref1, err)
	}
	ref2, err := svc.EnsureUploadDataset(ctx, proj.ID, pool.ID)
	if err != nil || ref2.Created || ref2.DatasetID != ref1.DatasetID {
		t.Fatalf("EnsureUploadDataset #2: (%+v, %v)", ref2, err)
	}
}
