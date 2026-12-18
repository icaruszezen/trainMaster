package cicd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/database"
	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
	"github.com/icaruszezen/trainmaster/backend/internal/training"
)

type cicdTestEnv struct {
	db           *database.DB
	st           *storage.Storage
	projects     *project.Service
	datasets     *dataset.Service
	models       *model.Service
	reviews      *review.Service
	prelabel     *prelabel.Service
	pipelines    *pipeline.Service
	dataVersions *dataversion.Service
	training     *training.Service
	evaluations  *evaluation.Service
	svc          *Service
}

func newCICDTestEnv(t *testing.T) *cicdTestEnv {
	t.Helper()
	db := dbtest.New(t)
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	datasets := dataset.NewService(dataset.Options{DB: db.Pool, Storage: st, Logger: log})
	projects := project.NewService(project.Options{DB: db.Pool, Logger: log})
	models := model.NewService(model.Options{DB: db.Pool, Storage: st, Logger: log})
	dataVersions := dataversion.NewService(dataversion.Options{
		DB: db.Pool, Storage: st, Logger: log, Datasets: datasets, Projects: projects,
	})
	evaluations := evaluation.NewService(evaluation.ServiceOptions{
		DB: db.Pool, Storage: st, Logger: log, Projects: projects, Datasets: datasets, DataVersions: dataVersions, Models: models,
	})
	reviews := review.NewService(review.Options{
		DB: db.Pool, Storage: st, Logger: log, Datasets: datasets, Models: models, Projects: projects,
	})
	prelabelSvc := prelabel.NewService(prelabel.Options{
		DB: db.Pool, Storage: st, Logger: log, Datasets: datasets, Projects: projects, Models: models, Reviews: reviews,
	})
	pipelineSvc := pipeline.NewService(pipeline.Options{DB: db.Pool, Logger: log})
	if err := pipelineSvc.Start(context.Background()); err != nil {
		t.Fatalf("pipeline Start: %v", err)
	}
	trainingSvc := training.NewService(training.Options{
		DB: db.Pool, Storage: st, Logger: log, Projects: projects, DataVersions: dataVersions, Models: models,
	})
	svc := NewService(Options{
		DB: db.Pool, Logger: log,
		Projects: projects, Datasets: datasets, Models: models, Reviews: reviews,
		Prelabel: prelabelSvc, Pipelines: pipelineSvc, DataVersions: dataVersions,
		Training: trainingSvc, Evaluations: evaluations,
	})
	return &cicdTestEnv{
		db: db, st: st, projects: projects, datasets: datasets, models: models,
		reviews: reviews, prelabel: prelabelSvc, pipelines: pipelineSvc,
		dataVersions: dataVersions, training: trainingSvc, evaluations: evaluations, svc: svc,
	}
}

func (e *cicdTestEnv) seedProjectWithModelAndDataset(t *testing.T, projName string, imgCount int) (projID, dsID, modelID, tmplID int64, imgIDs []int64) {
	t.Helper()
	ctx := context.Background()

	p, err := e.projects.CreateProject(ctx, project.CreateProjectInput{Name: projName})
	if err != nil {
		t.Fatalf("CreateProject: %v", err)
	}
	projID = p.ID
	if _, err := e.projects.SetClasses(ctx, projID, []project.Class{
		{Name: "KeShang", Color: "#ef4444"},
		{Name: "Zang", Color: "#f59e0b"},
		{Name: "OK", Color: "#10b981"},
	}, nil); err != nil {
		t.Fatalf("SetClasses: %v", err)
	}

	dirName := fmt.Sprintf("ds_%d", time.Now().UnixNano())
	dsDir := filepath.Join(e.st.Root(), "datasets", dirName)
	if err := os.MkdirAll(dsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var jpgBuf bytes.Buffer
	im := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for y := 0; y < 128; y++ {
		for x := 0; x < 128; x++ {
			im.Set(x, y, color.RGBA{R: 150, G: 150, B: 150, A: 255})
		}
	}
	if err := jpeg.Encode(&jpgBuf, im, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatal(err)
	}
	jpgBytes := jpgBuf.Bytes()

	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin, image_count, total_bytes)
		VALUES ($1, $2, 'upload', $3, $4) RETURNING id`,
		"dataset_"+dirName, dirName, imgCount, int64(imgCount*len(jpgBytes))).Scan(&dsID); err != nil {
		t.Fatalf("insert dataset: %v", err)
	}
	imgIDs = make([]int64, 0, imgCount)
	now := time.Now().UTC().Truncate(time.Microsecond)
	for i := 0; i < imgCount; i++ {
		rel := fmt.Sprintf("img_%04d.jpg", i)
		full := filepath.Join(dsDir, rel)
		if err := os.WriteFile(full, jpgBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var iid int64
		if err := e.db.Pool.QueryRow(ctx, `INSERT INTO dataset_images (
				dataset_id, rel_path, size_bytes, mod_time, width, height, annotation_state
			) VALUES ($1, $2, $3, $4, 128, 128, 'none') RETURNING id`,
			dsID, rel, int64(len(jpgBytes)), now).Scan(&iid); err != nil {
			t.Fatalf("insert dataset_image %d: %v", i, err)
		}
		imgIDs = append(imgIDs, iid)
	}
	if _, err := e.projects.AddDatasets(ctx, projID, []int64{dsID}); err != nil {
		t.Fatalf("AddDatasets: %v", err)
	}

	// Create a real model file on disk so model.GetModel reports FileMissing=false.
	mDirRel := fmt.Sprintf("project-%d/v1", projID)
	mDirFull := filepath.Join(e.st.Root(), "models", mDirRel)
	if err := os.MkdirAll(mDirFull, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mDirFull, "model.pt"), []byte("fake-pt-weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO models (
			project_id, version, description, source, yolo_version, task, file_name, dir_name, size_bytes, sha256, info
		) VALUES ($1, 1, 'M0', 'upload', 'yolo11', 'detect', 'best.pt', $2, 15, 'abc123', '{"scale":"n"}'::jsonb)
		RETURNING id`, projID, mDirRel).Scan(&modelID); err != nil {
		t.Fatalf("insert model: %v", err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE projects SET model_version_seq = 1 WHERE id = $1`, projID); err != nil {
		t.Fatal(err)
	}

	// Pick builtin_yolo_leak_triage template.
	if err := e.db.Pool.QueryRow(ctx, `SELECT id FROM ai_pipeline_templates WHERE builtin_key = 'builtin_yolo_leak_triage'`).Scan(&tmplID); err != nil {
		t.Fatalf("select builtin_yolo_leak_triage: %v", err)
	}
	return projID, dsID, modelID, tmplID, imgIDs
}

func TestIntegrationLifecycleSearchPauseExtendRetryAndPromote(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, dsID, modelID, tmplID, _ := e.seedProjectWithModelAndDataset(t, "北京鸿浩_镀锌_平面", 4)

	// Invalid compute node ID must fail fast with ErrInvalid (422), not DB FK 500.
	badNode := int64(999999)
	if _, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "bad_node",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		ComputeConfig:      ComputeConfig{TargetNodeID: &badNode},
	}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for unknown target_node_id, got %v", err)
	}

	// Negative test split must fail fast with ErrInvalid.
	if _, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "bad_split",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		DataConfig: DataConfig{
			Split: dataversion.SplitConfig{Train: 80, Val: 30, Test: -10, GroupBy: dataversion.GroupByStem},
		},
	}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for negative test split, got %v", err)
	}

	// Create draft pipeline with MaxRounds=5.
	created, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "鸿浩_镀锌_自动迭代",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		LoopConfig:         LoopConfig{AutomationMode: AutomationHumanGate, MaxRounds: 5},
		StartImmediately:   false,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if created.TargetMaxRounds != 5 {
		t.Fatalf("TargetMaxRounds = %d, want 5", created.TargetMaxRounds)
	}

	// Literal underscore search must match ONLY underscore names (not arbitrary single chars).
	found, err := e.svc.List(ctx, ListFilter{Search: "镀锌_自动"})
	if err != nil || len(found) != 1 || found[0].ID != created.ID {
		t.Fatalf("List literal underscore search = %+v, err=%v", found, err)
	}
	notFound, err := e.svc.List(ctx, ListFilter{Search: "镀锌X自动"})
	if err != nil || len(notFound) != 0 {
		t.Fatalf("List non-matching search expected 0, got %d", len(notFound))
	}

	// Decreasing MaxRounds in draft must also decrease TargetMaxRounds.
	updated, err := e.svc.Update(ctx, created.ID, UpdateInput{
		LoopConfig: &LoopConfig{AutomationMode: AutomationHumanGate, MaxRounds: 3},
	})
	if err != nil || updated.TargetMaxRounds != 3 {
		t.Fatalf("Update draft max_rounds=3 -> TargetMaxRounds=%d, err=%v", updated.TargetMaxRounds, err)
	}

	// Simulate paused at Round 1 of 5 -> StartRun with AdditionalRounds=2 must extend to 7 (NOT shrink to 3!).
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'paused', current_round = 1, target_max_rounds = 5 WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	extended, err := e.svc.StartRun(ctx, created.ID, StartInput{AdditionalRounds: 2})
	if err != nil {
		t.Fatalf("StartRun paused extend: %v", err)
	}
	if extended.TargetMaxRounds != 7 {
		t.Fatalf("StartRun paused +2 -> TargetMaxRounds=%d, want 7", extended.TargetMaxRounds)
	}

	// Simulate waiting_review -> StopRun -> RetryRound must restore waiting_review (NOT deadlocked running!).
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id)
		VALUES ($1, 1, 'waiting_review', 'waiting_review', $2)`, created.ID, modelID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'waiting_review', current_round = 1 WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	stopped, err := e.svc.StopRun(ctx, created.ID)
	if err != nil || stopped.Status != StatusStopped || stopped.Rounds[0].Status != RoundCanceled {
		t.Fatalf("StopRun waiting_review = status=%s round=%+v err=%v", stopped.Status, stopped.Rounds, err)
	}
	retried, err := e.svc.RetryRound(ctx, created.ID, 1)
	if err != nil {
		t.Fatalf("RetryRound waiting_review: %v", err)
	}
	if retried.Status != StatusWaitingReview || retried.Rounds[0].Status != RoundWaitingReview || retried.Rounds[0].Stage != StageWaitingReview {
		t.Fatalf("RetryRound waiting_review expected waiting_review, got pipeline=%s round=%s/%s",
			retried.Status, retried.Rounds[0].Status, retried.Rounds[0].Stage)
	}

	// PromoteRound must be rejected while pipeline is waiting_review.
	if _, err := e.svc.PromoteRound(ctx, created.ID, 1); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict promoting during waiting_review, got %v", err)
	}

	// RetryRound on a non-latest historical round must be rejected with ErrConflict.
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'failed', current_round = 2 WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_rounds SET status = 'canceled' WHERE cicd_id = $1 AND round_no = 1`, created.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id, output_model_id)
		VALUES ($1, 2, 'failed', 'training', $2, $2)`, created.ID, modelID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.svc.RetryRound(ctx, created.ID, 1); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict retrying historical round 1 when round 2 exists, got %v", err)
	}

	// PromoteRound on stopped/failed pipeline succeeds and resets no_improve_streak.
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET no_improve_streak = 3 WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	promoted, err := e.svc.PromoteRound(ctx, created.ID, 2)
	if err != nil || promoted.NoImproveStreak != 0 || promoted.BestModelID == nil || *promoted.BestModelID != modelID {
		t.Fatalf("PromoteRound got streak=%d best=%v err=%v", promoted.NoImproveStreak, promoted.BestModelID, err)
	}

	// StopRun during pending baseline evaluation must cancel the evaluation job and clear baseline_evaluation_id
	// so restarting won't inherit a canceled baseline evaluation.
	var evalDV int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
			project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
		) VALUES ($1, 1, 'data-versions/eval/v1', 'eval dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
			'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
			'[]'::jsonb, 10, 8, 2, 0) RETURNING id`, projID).Scan(&evalDV); err != nil {
		t.Fatalf("insert eval data_version: %v", err)
	}
	var baseEvalID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO evaluations (
			project_id, model_id, model_ref, name, description,
			source_type, source_fingerprint, data_version_id, source_ref,
			options, classes, status, stage, progress_done, progress_total
		) VALUES ($1, $2, '{}'::jsonb, 'cicd-base-eval', '', 'data_version', 'fp-1', $3, '{}'::jsonb,
			'{}'::jsonb, '[]'::jsonb, 'queued', '', 0, 1) RETURNING id`,
		projID, modelID, evalDV).Scan(&baseEvalID); err != nil {
		t.Fatalf("insert evaluation: %v", err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'running', baseline_evaluation_id = $1, baseline_eval_summary = '{}'::jsonb
		WHERE id = $2`, baseEvalID, created.ID); err != nil {
		t.Fatal(err)
	}
	stoppedBase, err := e.svc.StopRun(ctx, created.ID)
	if err != nil {
		t.Fatalf("StopRun baseline: %v", err)
	}
	if stoppedBase.BaselineEvaluationID != nil {
		t.Fatalf("expected baseline_evaluation_id cleared on StopRun, got %d", *stoppedBase.BaselineEvaluationID)
	}
	var evalStatus string
	if err := e.db.Pool.QueryRow(ctx, `SELECT status FROM evaluations WHERE id = $1`, baseEvalID).Scan(&evalStatus); err != nil {
		t.Fatal(err)
	}
	if evalStatus != "canceled" {
		t.Fatalf("expected baseline evaluation canceled, got %s", evalStatus)
	}
}

func TestIntegrationExecMergingDatasetOver100ItemsAndP3OKSafety(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	const totalP0 = 120
	projID, dsID, modelID, tmplID, imgIDs := e.seedProjectWithModelAndDataset(t, "merge_scale_proj", totalP0+2)

	// Create a prior review version on image #120 (img_0120.jpg) with an existing defect box,
	// so we can prove Round 2 P3_OK negative NEVER erases that prior defect box.
	priorVer, err := e.datasets.CreateReadyReviewVersion(ctx, dataset.ReadyReviewVersionInput{
		DatasetID: dsID,
		Note:      "prior defect",
		Source:    dataset.VersionSource{ReviewName: "prior", Statuses: []string{"needs_sample"}},
		Images: []dataset.VersionImage{
			{
				Path:         "img_0120.jpg",
				ReviewStatus: "needs_sample",
				Objects:      []dataset.AnnotationObject{{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 50, Ymax: 50}},
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateReadyReviewVersion prior: %v", err)
	}

	// Create a second review version touching the same image to verify ListClassProfiles deduplicates counts.
	if _, err := e.datasets.CreateReadyReviewVersion(ctx, dataset.ReadyReviewVersionInput{
		DatasetID: dsID,
		Note:      "prior defect v2",
		Source:    dataset.VersionSource{ReviewName: "prior2", Statuses: []string{"needs_sample"}},
		Images: []dataset.VersionImage{
			{
				Path:         "img_0120.jpg",
				ReviewStatus: "needs_sample",
				Objects:      []dataset.AnnotationObject{{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 50, Ymax: 50}},
			},
		},
	}); err != nil {
		t.Fatalf("CreateReadyReviewVersion prior2: %v", err)
	}

	profiles, err := e.projects.ListClassProfiles(ctx, projID)
	if err != nil {
		t.Fatalf("ListClassProfiles: %v", err)
	}
	for _, pr := range profiles {
		if pr.ClassName == "KeShang" {
			if pr.LabeledObjectCount != 1 || pr.LabeledImageCount != 1 {
				t.Fatalf("expected deduplicated review version count 1/1 for KeShang, got %d/%d",
					pr.LabeledObjectCount, pr.LabeledImageCount)
			}
		}
	}
	if _, err := e.projects.UpsertClassProfiles(ctx, projID, []project.UpsertClassProfileInput{
		{ClassName: "NotInProject", DisplayName: "非法"},
	}); !errors.Is(err, project.ErrInvalid) {
		t.Fatalf("expected project.ErrInvalid upserting unknown class, got %v", err)
	}

	// Create a CI/CD pipeline with IncludeP3OKNegatives enabled and Round 1 holding priorVer.
	detail, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "merge_120_test",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		DataConfig: DataConfig{
			IncludeP3OKNegatives: true,
			P3OKMaxPerRound:      10,
		},
		StartImmediately: true,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// Insert Round 1 with priorVer, and Round 2 in merging_dataset with a prelabel job that has
	// img_0120.jpg (already defective!) and img_0121.jpg (truly clean!) in P3_OK.
	r1VerJSON, _ := json.Marshal(map[string]int64{fmt.Sprintf("%d", dsID): priorVer.ID})
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id, dataset_version_ids)
		VALUES ($1, 1, 'succeeded', 'completed', $2, $3::jsonb)`, detail.ID, modelID, r1VerJSON); err != nil {
		t.Fatal(err)
	}
	var pjID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, project_id, status, pipeline)
		VALUES ('p2', $1, 'succeeded', '[]'::jsonb) RETURNING id`, projID).Scan(&pjID); err != nil {
		t.Fatal(err)
	}
	for pos, idx := range []int{120, 121} {
		rel := fmt.Sprintf("img_%04d.jpg", idx)
		if _, err := e.db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
				job_id, dataset_id, image_id, rel_path, file_name, role, position, status, triage_bucket, boxes
			) VALUES ($1, $2, $3, $4, $4, 'target', $5, 'done', 'p3_ok', '[]'::jsonb)`,
			pjID, dsID, imgIDs[idx], rel, pos); err != nil {
			t.Fatal(err)
		}
	}
	var r2ID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id, prelabel_job_id)
		VALUES ($1, 2, 'running', 'merging_dataset', $2, $3) RETURNING id`, detail.ID, modelID, pjID).Scan(&r2ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET current_round = 2 WHERE id = $1`, detail.ID); err != nil {
		t.Fatal(err)
	}

	// Insert 120 accepted VLM items (> 100 HTTP page cap!).
	boxJSON, _ := json.Marshal([]prelabel.Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.9}})
	for i := 0; i < totalP0; i++ {
		rel := fmt.Sprintf("img_%04d.jpg", i)
		if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_round_vlm_items (
				round_id, dataset_id, image_id, rel_path, file_name, source_bucket,
				input_boxes, classified_boxes, vlm_records, accepted_count, rejected_count, status
			) VALUES ($1, $2, $3, $4, $4, 'p0_leak', $5::jsonb, $5::jsonb, '[]'::jsonb, 1, 0, 'done')`,
			r2ID, dsID, imgIDs[i], rel, boxJSON); err != nil {
			t.Fatalf("insert vlm item %d: %v", i, err)
		}
	}

	// Execute StageMergingDataset directly.
	curDetail, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execMergingDataset(ctx, curDetail.Pipeline, curDetail.Rounds, curDetail.Rounds[1])

	after, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	r2 := after.Rounds[1]
	if r2.Stage != StageBuildingDataVersion {
		t.Fatalf("expected stage building_dataversion, got %s (err=%s)", r2.Stage, r2.Error)
	}
	// 120 P0 images + 1 safe P3_OK image (img_0121.jpg); img_0120.jpg MUST be skipped because it had a prior defect!
	if r2.DatasetSummary.MergedImages != totalP0+1 || r2.DatasetSummary.P0MergedImages != totalP0 || r2.DatasetSummary.P3OKMergedImages != 1 {
		t.Fatalf("unexpected dataset summary: %+v (want merged=%d p0=%d p3ok=1)", r2.DatasetSummary, totalP0+1, totalP0)
	}
	newVID := r2.DatasetVersionIDs[dsID]
	var has120 bool
	if err := e.db.Pool.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM dataset_version_images WHERE version_id = $1 AND rel_path = 'img_0120.jpg')`, newVID).Scan(&has120); err != nil {
		t.Fatal(err)
	}
	if has120 {
		t.Fatalf("P3_OK negative overwrote img_0120.jpg which already had a defect in Round 1!")
	}
}

func TestIntegrationExecVLMLabelingFailsOnTotalVLMOutageAndPreservesReviewMeta(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, dsID, modelID, tmplID, imgIDs := e.seedProjectWithModelAndDataset(t, "vlm_outage_proj", 2)

	// 1. Verify review.ApplyPrelabelImageUpdates merges ai_metadata instead of wiping heatmap_url.
	var metaPJID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, project_id, status, pipeline)
		VALUES ('pj-meta', $1, 'succeeded', '[]'::jsonb) RETURNING id`, projID).Scan(&metaPJID); err != nil {
		t.Fatal(err)
	}
	initMeta := json.RawMessage(fmt.Sprintf(`{"prelabel_job_id":%d,"triage_bucket":"p0_leak","heatmap_url":"/api/v1/prelabel/jobs/%d/artifacts/heatmaps/h1.png","max_score":0.93}`, metaPJID, metaPJID))
	rev, err := e.reviews.CreateFromPrelabel(ctx, review.CreatePrelabelReviewInput{
		PrelabelJobID: metaPJID,
		Name:          "cicd_meta_test",
		ProjectID:     &projID,
		DatasetIDs:    []int64{dsID},
		Images: []review.PrelabelImageInput{
			{
				DatasetID:  dsID,
				ImageID:    imgIDs[0],
				Boxes:      []review.ResultBox{{Name: "Other", Xmin: 10, Ymin: 10, Xmax: 50, Ymax: 50, Confidence: 0.5}},
				AIMetadata: initMeta,
				AIBucket:   "p0_leak",
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateFromPrelabel: %v", err)
	}
	if err := e.reviews.ApplyPrelabelImageUpdates(ctx, rev.ID, []review.PrelabelImageUpdate{
		{
			ImageID:    imgIDs[0],
			Boxes:      []review.ResultBox{{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 50, Ymax: 50, Confidence: 0.91}},
			AIMetadata: json.RawMessage(`{"cicd_id":1,"cicd_round":1,"boxes":[{"label":"KeShang"}]}`),
		},
	}); err != nil {
		t.Fatalf("ApplyPrelabelImageUpdates: %v", err)
	}
	var mergedMetaRaw []byte
	if err := e.db.Pool.QueryRow(ctx, `SELECT ai_metadata FROM review_images WHERE review_id = $1 AND image_id = $2`, rev.ID, imgIDs[0]).Scan(&mergedMetaRaw); err != nil {
		t.Fatal(err)
	}
	mergedStr := string(mergedMetaRaw)
	if !strings.Contains(mergedStr, "heatmap_url") || !strings.Contains(mergedStr, "triage_bucket") || !strings.Contains(mergedStr, "cicd_round") {
		t.Fatalf("ApplyPrelabelImageUpdates lost existing ai_metadata keys: %s", mergedStr)
	}

	// 2. Verify execVLMLabeling FAILS (does NOT mark skipped_converged!) when VLM returns HTTP 500 on every box.
	downVLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "vllm backend unavailable", http.StatusServiceUnavailable)
	}))
	defer downVLM.Close()

	var presetID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO prelabel_vlm_presets (name, protocol, api_base, api_key, model, default_votes, timeout_seconds, is_default)
		VALUES ('down-vlm', 'openai', $1, 'sk-test', 'test-model', 1, 5, true) RETURNING id`, downVLM.URL).Scan(&presetID); err != nil {
		t.Fatal(err)
	}
	detail, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "vlm_outage_cicd",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		VLMRelabelConfig:   VLMRelabelConfig{VLMPresetID: &presetID, EnabledClasses: []string{"KeShang"}, Votes: 1, Workers: 1},
		StartImmediately:   true,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	var pjID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, project_id, status, pipeline)
		VALUES ('pj-outage', $1, 'succeeded', '[]'::jsonb) RETURNING id`, projID).Scan(&pjID); err != nil {
		t.Fatal(err)
	}
	bJSON, _ := json.Marshal([]prelabel.Box{{X1: 20, Y1: 20, X2: 70, Y2: 70, Label: "Other", Score: 0.7}})
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
			job_id, dataset_id, image_id, rel_path, file_name, role, position, status, triage_bucket, boxes
		) VALUES ($1, $2, $3, 'img_0000.jpg', 'img_0000.jpg', 'target', 0, 'done', 'p0_leak', $4::jsonb)`,
		pjID, dsID, imgIDs[0], bJSON); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id, prelabel_job_id)
		VALUES ($1, 1, 'running', 'vlm_labeling', $2, $3)`, detail.ID, modelID, pjID); err != nil {
		t.Fatal(err)
	}
	cur, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execVLMLabeling(ctx, cur.Pipeline, cur.Rounds[0])

	after, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	if after.Status != StatusFailed || after.Rounds[0].Status != RoundFailed {
		t.Fatalf("expected pipeline & round to FAIL on 100%% VLM outage, got pipeline=%s round=%s stop_reason=%q error=%q",
			after.Status, after.Rounds[0].Status, after.StopReason, after.Error)
	}
}

func TestIntegrationExecTrainingPinsDeviceOverTemplateNil(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, dsID, modelID, tmplID, _ := e.seedProjectWithModelAndDataset(t, "train_device_proj", 2)

	// Create a training param template (which normalizes "device": nil in DB).
	tpl, err := e.training.CreateTemplate(ctx, training.CreateTemplateInput{
		Name:   "tpl-nil-device",
		Params: map[string]any{"epochs": 5, "imgsz": 640},
	})
	if err != nil {
		t.Fatalf("CreateTemplate: %v", err)
	}
	// Insert a fake ready data_version row so training.Create succeeds.
	var dvID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
			project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
		) VALUES ($1, 1, 'data-versions/test/v1', 'dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
			'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
			'[]'::jsonb, 10, 8, 2, 0) RETURNING id`, projID).Scan(&dvID); err != nil {
		t.Fatalf("insert data_version: %v", err)
	}

	detail, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "train_pin_gpu2",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		TrainingConfig:     TrainingConfig{InitStrategy: InitStrategyBaseFinetune, TemplateID: &tpl.ID},
		ComputeConfig:      ComputeConfig{TargetDevice: "cuda:2"},
		StartImmediately:   true,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (cicd_id, round_no, status, stage, input_model_id, data_version_id)
		VALUES ($1, 1, 'running', 'training', $2, $3)`, detail.ID, modelID, dvID); err != nil {
		t.Fatal(err)
	}
	cur, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execTraining(ctx, cur.Pipeline, cur.Rounds[0])

	after, err := e.svc.Get(ctx, detail.ID)
	if err != nil {
		t.Fatal(err)
	}
	if after.Rounds[0].TrainingJobID == nil {
		t.Fatalf("expected training_job_id to be created, round=%+v", after.Rounds[0])
	}
	job, err := e.training.Get(ctx, *after.Rounds[0].TrainingJobID)
	if err != nil {
		t.Fatal(err)
	}
	if dev, _ := job.Params["device"].(string); dev != "2" {
		t.Fatalf("expected training job params.device = \"2\" (overriding template nil), got %#v", job.Params["device"])
	}
}

func TestIntegrationStageBAutoEvalProtectionQuotaCooldownAndMultiDatasetP3OK(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()

	// Seed project with Dataset 1 (8 images):
	//   img_0000: human-annotated base VOC defect (protected!)
	//   img_0001: human-verified pure-OK empty VOC (annotation_state='empty', MUST ALSO be protected!)
	//   img_0002..img_0004: 3 P0 candidates (MaxP0PerRound=2 will keep top 2 and truncate 1!)
	//   img_0005..img_0007: 3 P3_OK candidates with higher risk_score (0.15..0.17)
	projID, ds1ID, modelID, _, ds1ImgIDs := e.seedProjectWithModelAndDataset(t, "stageb_cicd_proj", 8)

	// Mark img_0000 annotated and img_0001 empty in base VOC.
	if _, err := e.db.Pool.Exec(ctx, `UPDATE dataset_images SET annotation_state = 'annotated', object_count = 1, label_counts = '{"KeShang":1}'::jsonb WHERE id = $1`, ds1ImgIDs[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE dataset_images SET annotation_state = 'empty', object_count = 0, label_counts = '{}'::jsonb WHERE id = $1`, ds1ImgIDs[1]); err != nil {
		t.Fatal(err)
	}

	// Create a second mining dataset (ds2) with 3 ultra-clean P3_OK images (risk_score 0.01..0.03).
	dirName2 := fmt.Sprintf("ds2_%d", time.Now().UnixNano())
	ds2Dir := filepath.Join(e.st.Root(), "datasets", dirName2)
	if err := os.MkdirAll(ds2Dir, 0o755); err != nil {
		t.Fatal(err)
	}
	var jpgBuf bytes.Buffer
	im := image.NewRGBA(image.Rect(0, 0, 128, 128))
	_ = jpeg.Encode(&jpgBuf, im, &jpeg.Options{Quality: 85})
	jpgBytes := jpgBuf.Bytes()
	var ds2ID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin, image_count, total_bytes)
		VALUES ($1, $2, 'upload', 3, $3) RETURNING id`, "ds2_"+dirName2, dirName2, int64(3*len(jpgBytes))).Scan(&ds2ID); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Microsecond)
	ds2ImgIDs := make([]int64, 3)
	for i := 0; i < 3; i++ {
		rel := fmt.Sprintf("clean_%02d.jpg", i)
		if err := os.WriteFile(filepath.Join(ds2Dir, rel), jpgBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := e.db.Pool.QueryRow(ctx, `INSERT INTO dataset_images (
				dataset_id, rel_path, size_bytes, mod_time, width, height, annotation_state
			) VALUES ($1, $2, $3, $4, 128, 128, 'none') RETURNING id`,
			ds2ID, rel, int64(len(jpgBytes)), now).Scan(&ds2ImgIDs[i]); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := e.projects.AddDatasets(ctx, projID, []int64{ds2ID}); err != nil {
		t.Fatal(err)
	}

	// Insert a ready baseline DataVersion with val_count=20 referencing ds1 IncludeBase=true.
	var baseDVID int64
	baseSourcesJSON, _ := json.Marshal([]dataversion.Source{{
		DatasetID: ds1ID, DatasetName: "ds1", DirName: "ds1", IncludeBase: true, Scope: dataversion.ScopeAnnotated,
	}})
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
			project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
		) VALUES ($1, 1, 'data-versions/stageb/v1', 'baseline', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
			'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
			$2::jsonb, 100, 80, 20, 0) RETURNING id`, projID, baseSourcesJSON).Scan(&baseDVID); err != nil {
		t.Fatal(err)
	}

	// Pick builtin_yolo_leak_triage_plane (which defines PlaneMultiModalVLMContext on VLM nodes).
	var planeTmplID int64
	if err := e.db.Pool.QueryRow(ctx, `SELECT id FROM ai_pipeline_templates WHERE builtin_key = 'builtin_yolo_leak_triage_plane'`).Scan(&planeTmplID); err != nil {
		t.Fatalf("select builtin_yolo_leak_triage_plane: %v", err)
	}

	// 1. Create CI/CD pipeline with BaselineDataVersionID, empty ObjectContext, and disabled EvaluationConfig ->
	//    must auto-inherit ObjectContext AND auto-enable baseline val regression gate + patience=2!
	created, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "stageb_auto_guards",
		PipelineTemplateID: planeTmplID,
		MiningDatasetIDs:   []int64{ds1ID, ds2ID},
		InitialModelID:     modelID,
		DataConfig: DataConfig{
			BaselineDataVersionID: &baseDVID,
			MaxP0PerRound:         2,
			IncludeP3OKNegatives:  true,
			P3OKMaxPerRound:       10,
			P3OKPosRatio:          1.0, // 2 merged P0 -> dynamic cap = 2 cleanest P3_OK globally!
		},
		LoopConfig: LoopConfig{AutomationMode: AutomationAuto, MaxRounds: 3},
	})
	if err != nil {
		t.Fatalf("Create Stage-B pipeline: %v", err)
	}
	if strings.TrimSpace(created.VLMRelabelConfig.ObjectContext) != strings.TrimSpace(prelabel.PlaneMultiModalVLMContext) {
		t.Fatalf("expected VLM ObjectContext auto-inherited from plane template, got %q", created.VLMRelabelConfig.ObjectContext)
	}
	if !created.EvaluationConfig.Enabled || !created.EvaluationConfig.AutoBaselineFallback || !created.EvaluationConfig.Gate.Enabled ||
		created.EvaluationConfig.Source.Type != evaluation.SourceDataVersion ||
		created.EvaluationConfig.Source.DataVersionID != baseDVID ||
		created.LoopConfig.PatienceRounds != 2 {
		t.Fatalf("expected AutoBaselineFallback activated on Create, got eval=%+v loop=%+v",
			created.EvaluationConfig, created.LoopConfig)
	}

	// Verify Update removing BaselineDataVersionID clears stale AutoBaselineFallback cleanly, and restoring re-enables it.
	noBaseData := created.DataConfig
	noBaseData.BaselineDataVersionID = nil
	updatedNoBase, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &noBaseData})
	if err != nil {
		t.Fatalf("Update clear baseline DV: %v", err)
	}
	if updatedNoBase.EvaluationConfig.Enabled || updatedNoBase.EvaluationConfig.AutoBaselineFallback {
		t.Fatalf("expected removing baseline DV to clear AutoBaselineFallback, got %+v", updatedNoBase.EvaluationConfig)
	}
	restoredData := created.DataConfig
	restoredData.BaselineDataVersionID = &baseDVID
	updatedRestored, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &restoredData})
	if err != nil {
		t.Fatalf("Update restore baseline DV: %v", err)
	}
	if !updatedRestored.EvaluationConfig.Enabled || !updatedRestored.EvaluationConfig.AutoBaselineFallback {
		t.Fatalf("expected restoring baseline DV to re-activate AutoBaselineFallback, got %+v", updatedRestored.EvaluationConfig)
	}

	// 2. Verify loadProtectedBaselineImages protects BOTH 'annotated' (img_0000) AND 'empty' (img_0001).
	protIDs, protRel := e.svc.loadProtectedBaselineImages(ctx, updatedRestored.DataConfig)
	if !protIDs[ds1ImgIDs[0]] || !protIDs[ds1ImgIDs[1]] || !protRel[ds1ID]["img_0000.jpg"] || !protRel[ds1ID]["img_0001.jpg"] {
		t.Fatalf("expected both annotated and empty baseline images protected, got ids=%v rel=%v", protIDs, protRel)
	}

	// 3. Seed Round 1 in StageMergingDataset with:
	//    - Prelabel job containing P3_OK candidates across ds1 (noisy 0.15..0.17) and ds2 (clean 0.01..0.03)
	//    - 5 VLM items: img_0000 (protected annotated), img_0001 (protected empty),
	//      img_0002 (conf 0.95 -> kept), img_0003 (conf 0.85 -> kept), img_0004 (conf 0.65 -> truncated by MaxP0PerRound=2!)
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'running' WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	var pjID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, project_id, status, pipeline)
		VALUES ('stageb-pj', $1, 'succeeded', '[]'::jsonb) RETURNING id`, projID).Scan(&pjID); err != nil {
		t.Fatal(err)
	}
	// Seed noisy P3_OK on ds1 (img_0005..0007) and cleaner P3_OK on ds2 (clean_00..02).
	for idx, i := range []int{5, 6, 7} {
		if _, err := e.db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
				job_id, dataset_id, image_id, rel_path, file_name, role, position, status, triage_bucket, risk_score, boxes
			) VALUES ($1, $2, $3, $4, $4, 'target', $5, 'done', 'p3_ok', $6, '[]'::jsonb)`,
			pjID, ds1ID, ds1ImgIDs[i], fmt.Sprintf("img_%04d.jpg", i), idx, 0.15+0.01*float64(idx)); err != nil {
			t.Fatal(err)
		}
	}
	for idx := 0; idx < 3; idx++ {
		if _, err := e.db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
				job_id, dataset_id, image_id, rel_path, file_name, role, position, status, triage_bucket, risk_score, boxes
			) VALUES ($1, $2, $3, $4, $4, 'target', $5, 'done', 'p3_ok', $6, '[]'::jsonb)`,
			pjID, ds2ID, ds2ImgIDs[idx], fmt.Sprintf("clean_%02d.jpg", idx), 10+idx, 0.01+0.01*float64(idx)); err != nil {
			t.Fatal(err)
		}
	}

	var round1ID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO cicd_rounds (
			cicd_id, round_no, status, stage, input_model_id, prelabel_job_id
		) VALUES ($1, 1, 'running', 'merging_dataset', $2, $3) RETURNING id`,
		created.ID, modelID, pjID).Scan(&round1ID); err != nil {
		t.Fatal(err)
	}
	type vlmSeed struct {
		imgIdx int
		conf   float64
		risk   float64
	}
	for _, vs := range []vlmSeed{
		{0, 0.99, 0.99}, // protected annotated -> skipped!
		{1, 0.98, 0.98}, // protected empty OK -> skipped!
		{2, 0.95, 0.95}, // kept #1
		{3, 0.85, 0.88}, // kept #2
		{4, 0.65, 0.82}, // truncated by MaxP0PerRound=2!
	} {
		boxesJSON, _ := json.Marshal([]prelabel.Box{
			{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: vs.conf, VLM: &prelabel.VLMBoxVerdict{IsDefect: true, Confidence: vs.conf}},
			// Overlapping duplicate box to exercise ingest-time intra-image dedup!
			{X1: 11, Y1: 11, X2: 49, Y2: 49, Label: "Zang", Score: 0.40},
		})
		if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_round_vlm_items (
				round_id, dataset_id, image_id, rel_path, file_name, source_bucket, risk_score,
				classified_boxes, accepted_count, status
			) VALUES ($1, $2, $3, $4, $4, 'p0_leak', $5, $6::jsonb, 2, 'done')`,
			round1ID, ds1ID, ds1ImgIDs[vs.imgIdx], fmt.Sprintf("img_%04d.jpg", vs.imgIdx), vs.risk, boxesJSON); err != nil {
			t.Fatal(err)
		}
	}

	cur, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execMergingDataset(ctx, cur.Pipeline, cur.Rounds, cur.Rounds[0])

	after, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	r1 := after.Rounds[0]
	if r1.Stage != StageBuildingDataVersion {
		t.Fatalf("expected round 1 advanced to building_dataversion, got stage=%s err=%q", r1.Stage, r1.Error)
	}
	if r1.DatasetSummary.SkippedProtectedImages != 2 ||
		r1.DatasetSummary.P0MergedImages != 2 ||
		r1.DatasetSummary.P0TruncatedImages != 1 ||
		r1.DatasetSummary.P3OKMergedImages != 2 ||
		r1.DatasetSummary.DedupDroppedBoxes != 3 {
		t.Fatalf("unexpected Stage-B dataset summary: %+v", r1.DatasetSummary)
	}

	// Verify global multi-dataset P3_OK selection picked the 2 cleanest images from ds2 (clean_00, clean_01), NOT noisy ds1!
	ds2VerID := r1.DatasetVersionIDs[ds2ID]
	if ds2VerID <= 0 {
		t.Fatalf("expected ds2 review version to receive the 2 globally cleanest P3_OK images, got versions=%v", r1.DatasetVersionIDs)
	}
	var ds2Paths []string
	rows2, err := e.db.Pool.Query(ctx, `SELECT rel_path FROM dataset_version_images WHERE version_id = $1 ORDER BY rel_path`, ds2VerID)
	if err != nil {
		t.Fatal(err)
	}
	for rows2.Next() {
		var rp string
		_ = rows2.Scan(&rp)
		ds2Paths = append(ds2Paths, rp)
	}
	rows2.Close()
	if len(ds2Paths) != 2 || ds2Paths[0] != "clean_00.jpg" || ds2Paths[1] != "clean_01.jpg" {
		t.Fatalf("expected globally cleanest [clean_00.jpg clean_01.jpg] in ds2 version, got %v", ds2Paths)
	}

	// 4. Mark Round 1 succeeded and insert a failed Round 2 with a stale version to test loadPriorMinedImageIDs for Round 3:
	//    - img_0002 & img_0003 (ingested into Round 1's ready review version) MUST be in priorMined!
	//    - img_0004 (truncated by MaxP0PerRound=2, NEVER ingested!) MUST NOT be in priorMined!
	//    - clean_00 & clean_01 (empty P3_OK, object_count=0) MUST NOT be in priorMined!
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_rounds SET status = 'succeeded', stage = 'completed' WHERE id = $1`, round1ID); err != nil {
		t.Fatal(err)
	}
	// Also test a failed Round 2 carrying img_0004 in dataset_version_ids -> failed round must NOT block img_0004!
	failVer, err := e.datasets.CreateReadyReviewVersion(ctx, dataset.ReadyReviewVersionInput{
		DatasetID: ds1ID,
		Note:      "failed-r2",
		Source:    dataset.VersionSource{ReviewName: "r2", Statuses: []string{"needs_sample"}},
		Images: []dataset.VersionImage{{
			Path: "img_0004.jpg", ReviewStatus: "needs_sample",
			Objects: []dataset.AnnotationObject{{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 40, Ymax: 40}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	failVerJSON, _ := json.Marshal(map[string]int64{fmt.Sprintf("%d", ds1ID): failVer.ID})
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (
			cicd_id, round_no, status, stage, input_model_id, dataset_version_ids
		) VALUES ($1, 2, 'failed', 'training', $2, $3::jsonb)`, created.ID, modelID, failVerJSON); err != nil {
		t.Fatal(err)
	}

	priorMined := e.svc.loadPriorMinedImageIDs(ctx, created.ID, 3)
	if !priorMined[ds1ImgIDs[2]] || !priorMined[ds1ImgIDs[3]] {
		t.Fatalf("expected Round 1 ingested images (img_0002, img_0003) in priorMined, got %v", priorMined)
	}
	if priorMined[ds1ImgIDs[4]] {
		t.Fatalf("MaxP0PerRound-truncated / failed-round image (img_0004) must NOT be locked out by priorMined: %v", priorMined)
	}
	if priorMined[ds2ImgIDs[0]] || priorMined[ds2ImgIDs[1]] {
		t.Fatalf("empty P3_OK images must NOT be locked out by priorMined: %v", priorMined)
	}
}

func TestIntegrationUpdateAutoBaselineFallbackTransitions(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, dsID, modelID, tmplID, _ := e.seedProjectWithModelAndDataset(t, "auto_baseline_update_proj", 4)

	insertReadyDV := func(version, trainCount, valCount int) int64 {
		t.Helper()
		var dvID int64
		srcJSON, _ := json.Marshal([]dataversion.Source{{
			DatasetID: dsID, DatasetName: "ds", DirName: "ds", IncludeBase: true, Scope: dataversion.ScopeAnnotated,
		}})
		if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
				project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
			) VALUES ($1, $2, $3, 'dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
				'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
				$4::jsonb, $5, $6, $7, 0) RETURNING id`,
			projID, version, fmt.Sprintf("data-versions/auto-base/v%d", version), srcJSON, trainCount+valCount, trainCount, valCount).Scan(&dvID); err != nil {
			t.Fatalf("insert data_version v%d: %v", version, err)
		}
		return dvID
	}

	dvA := insertReadyDV(1, 80, 20) // ready, val_count > 0
	dvB := insertReadyDV(2, 85, 15) // ready, val_count > 0
	dvC := insertReadyDV(3, 100, 0) // ready, val_count == 0

	// Create pipeline with baseline DV A -> AutoBaselineFallback activates on A.
	created, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "auto_baseline_transitions",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		DataConfig:         DataConfig{BaselineDataVersionID: &dvA},
		LoopConfig:         LoopConfig{AutomationMode: AutomationAuto, MaxRounds: 3},
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if !created.EvaluationConfig.Enabled || !created.EvaluationConfig.AutoBaselineFallback ||
		created.EvaluationConfig.Source.Type != evaluation.SourceDataVersion ||
		created.EvaluationConfig.Source.DataVersionID != dvA ||
		!slices.Equal(created.EvaluationConfig.Source.Splits, []string{dataversion.SplitVal}) ||
		created.LoopConfig.PatienceRounds != 2 {
		t.Fatalf("unexpected initial auto baseline eval: eval=%+v loop=%+v", created.EvaluationConfig, created.LoopConfig)
	}

	// 1. Update switching BaselineDataVersionID A -> B (val_count > 0) with EvaluationConfig == nil
	//    must rebind AutoBaselineFallback Source.DataVersionID from A to B.
	dataB := created.DataConfig
	dataB.BaselineDataVersionID = &dvB
	updatedB, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dataB})
	if err != nil {
		t.Fatalf("Update A -> B: %v", err)
	}
	if !updatedB.EvaluationConfig.Enabled || !updatedB.EvaluationConfig.AutoBaselineFallback ||
		updatedB.EvaluationConfig.Source.Type != evaluation.SourceDataVersion ||
		updatedB.EvaluationConfig.Source.DataVersionID != dvB ||
		!slices.Equal(updatedB.EvaluationConfig.Source.Splits, []string{dataversion.SplitVal}) {
		t.Fatalf("expected Update A->B to rebind AutoBaselineFallback to B=%d, got %+v", dvB, updatedB.EvaluationConfig)
	}

	// 2. Deliberately disable PatienceRounds (0), then switch B -> A (val_count > 0):
	//    Source must rebind to A while preserving user's PatienceRounds == 0.
	zeroPatience := updatedB.LoopConfig
	zeroPatience.PatienceRounds = 0
	if _, err := e.svc.Update(ctx, created.ID, UpdateInput{LoopConfig: &zeroPatience}); err != nil {
		t.Fatalf("Update PatienceRounds=0: %v", err)
	}
	dataA := updatedB.DataConfig
	dataA.BaselineDataVersionID = &dvA
	updatedBackA, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dataA})
	if err != nil {
		t.Fatalf("Update B -> A: %v", err)
	}
	if !updatedBackA.EvaluationConfig.Enabled || !updatedBackA.EvaluationConfig.AutoBaselineFallback ||
		updatedBackA.EvaluationConfig.Source.DataVersionID != dvA ||
		updatedBackA.LoopConfig.PatienceRounds != 0 {
		t.Fatalf("expected B->A rebound to A=%d with PatienceRounds=0 preserved, got eval=%+v loop=%+v",
			dvA, updatedBackA.EvaluationConfig, updatedBackA.LoopConfig)
	}

	// 3. Update switching BaselineDataVersionID A -> C (val_count == 0) with EvaluationConfig == nil
	//    must clear Enabled, AutoBaselineFallback, and Source (not stay stuck on stale A).
	dataC := updatedBackA.DataConfig
	dataC.BaselineDataVersionID = &dvC
	updatedC, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dataC})
	if err != nil {
		t.Fatalf("Update A -> C (val_count=0): %v", err)
	}
	if updatedC.EvaluationConfig.Enabled || updatedC.EvaluationConfig.AutoBaselineFallback ||
		updatedC.EvaluationConfig.Source.Type != "" ||
		updatedC.EvaluationConfig.Source.DataVersionID != 0 ||
		len(updatedC.EvaluationConfig.Source.Splits) != 0 {
		t.Fatalf("expected Update A->C(val=0) to clear AutoBaselineFallback, got %+v", updatedC.EvaluationConfig)
	}

	// 4. Switching from C (val_count == 0) -> B (val_count > 0) must re-activate AutoBaselineFallback on B.
	updatedCB, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dataB})
	if err != nil {
		t.Fatalf("Update C -> B: %v", err)
	}
	if !updatedCB.EvaluationConfig.Enabled || !updatedCB.EvaluationConfig.AutoBaselineFallback ||
		updatedCB.EvaluationConfig.Source.DataVersionID != dvB ||
		!slices.Equal(updatedCB.EvaluationConfig.Source.Splits, []string{dataversion.SplitVal}) {
		t.Fatalf("expected Update C->B to re-activate AutoBaselineFallback on B=%d, got %+v", dvB, updatedCB.EvaluationConfig)
	}

	// 5. Round-tripping both DataConfig (B -> A, then A -> C) and existing AutoBaselineFallback EvaluationConfig
	//    must also rebind to A and clear on C cleanly.
	echoEvalB := updatedCB.EvaluationConfig
	updatedRoundTripA, err := e.svc.Update(ctx, created.ID, UpdateInput{
		DataConfig:       &dataA,
		EvaluationConfig: &echoEvalB,
	})
	if err != nil {
		t.Fatalf("Update round-trip B -> A: %v", err)
	}
	if !updatedRoundTripA.EvaluationConfig.Enabled || !updatedRoundTripA.EvaluationConfig.AutoBaselineFallback ||
		updatedRoundTripA.EvaluationConfig.Source.DataVersionID != dvA {
		t.Fatalf("expected round-trip B->A to rebind Source to A=%d, got %+v", dvA, updatedRoundTripA.EvaluationConfig)
	}
	echoEvalA := updatedRoundTripA.EvaluationConfig
	updatedRoundTripC, err := e.svc.Update(ctx, created.ID, UpdateInput{
		DataConfig:       &dataC,
		EvaluationConfig: &echoEvalA,
	})
	if err != nil {
		t.Fatalf("Update round-trip A -> C: %v", err)
	}
	if updatedRoundTripC.EvaluationConfig.Enabled || updatedRoundTripC.EvaluationConfig.AutoBaselineFallback ||
		updatedRoundTripC.EvaluationConfig.Source.DataVersionID != 0 {
		t.Fatalf("expected round-trip A->C(val=0) to clear AutoBaselineFallback, got %+v", updatedRoundTripC.EvaluationConfig)
	}

	// 6. Explicit custom evaluation must NOT be touched when switching BaselineDataVersionID to B, C, or nil.
	explicitEval := EvaluationConfig{
		Enabled: true,
		Source: evaluation.SourceInput{
			Type:          evaluation.SourceDataVersion,
			DataVersionID: dvA,
			Splits:        []string{dataversion.SplitVal},
		},
		Gate: RegressionGateConfig{Enabled: true, PrimaryMetric: "map50", MaxDrop: 0.02},
	}
	withExplicit, err := e.svc.Update(ctx, created.ID, UpdateInput{
		DataConfig:       &dataA,
		EvaluationConfig: &explicitEval,
	})
	if err != nil {
		t.Fatalf("Update explicit eval: %v", err)
	}
	if !withExplicit.EvaluationConfig.Enabled || withExplicit.EvaluationConfig.AutoBaselineFallback ||
		withExplicit.EvaluationConfig.Source.DataVersionID != dvA {
		t.Fatalf("unexpected explicit eval config: %+v", withExplicit.EvaluationConfig)
	}
	for _, nextDC := range []DataConfig{dataB, dataC, {BaselineDataVersionID: nil}} {
		dc := nextDC
		afterExplicit, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dc})
		if err != nil {
			t.Fatalf("Update DataConfig with explicit eval: %v", err)
		}
		if !afterExplicit.EvaluationConfig.Enabled || afterExplicit.EvaluationConfig.AutoBaselineFallback ||
			afterExplicit.EvaluationConfig.Source.DataVersionID != dvA {
			t.Fatalf("explicit eval was unexpectedly mutated when updating DataConfig: %+v", afterExplicit.EvaluationConfig)
		}
	}

	// 7. Explicit opt-out (DisableAutoBaselineEval=true) must prevent re-activation when switching to B.
	optOutEval := EvaluationConfig{Enabled: false, DisableAutoBaselineEval: true}
	afterOptOut, err := e.svc.Update(ctx, created.ID, UpdateInput{EvaluationConfig: &optOutEval})
	if err != nil {
		t.Fatalf("Update opt-out: %v", err)
	}
	if afterOptOut.EvaluationConfig.Enabled || afterOptOut.EvaluationConfig.AutoBaselineFallback || !afterOptOut.EvaluationConfig.DisableAutoBaselineEval {
		t.Fatalf("unexpected opt-out eval config: %+v", afterOptOut.EvaluationConfig)
	}
	afterOptOutSwitch, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &dataB})
	if err != nil {
		t.Fatalf("Update B after opt-out: %v", err)
	}
	if afterOptOutSwitch.EvaluationConfig.Enabled || afterOptOutSwitch.EvaluationConfig.AutoBaselineFallback {
		t.Fatalf("DisableAutoBaselineEval=true should block auto fallback on B, got %+v", afterOptOutSwitch.EvaluationConfig)
	}

	// 8. Re-entering AutoBaselineFallback via EvaluationConfig={Enabled: false} while already in
	//    AutoBaselineFallback with PatienceRounds == 0 must preserve PatienceRounds == 0.
	reEnableBase := dataA
	reEnableEval := EvaluationConfig{Enabled: false, DisableAutoBaselineEval: false}
	reActivated, err := e.svc.Update(ctx, created.ID, UpdateInput{
		DataConfig:       &reEnableBase,
		EvaluationConfig: &reEnableEval,
	})
	if err != nil {
		t.Fatalf("Update re-activate auto fallback on A: %v", err)
	}
	if !reActivated.EvaluationConfig.Enabled || !reActivated.EvaluationConfig.AutoBaselineFallback ||
		reActivated.EvaluationConfig.Source.DataVersionID != dvA {
		t.Fatalf("expected re-activated AutoBaselineFallback on A=%d, got %+v", dvA, reActivated.EvaluationConfig)
	}
	zeroLoop := reActivated.LoopConfig
	zeroLoop.PatienceRounds = 0
	if _, err := e.svc.Update(ctx, created.ID, UpdateInput{LoopConfig: &zeroLoop}); err != nil {
		t.Fatalf("Update PatienceRounds=0 before re-entry: %v", err)
	}
	resetToAuto := EvaluationConfig{Enabled: false, DisableAutoBaselineEval: false}
	afterReEntry, err := e.svc.Update(ctx, created.ID, UpdateInput{EvaluationConfig: &resetToAuto})
	if err != nil {
		t.Fatalf("Update re-enter auto fallback: %v", err)
	}
	if !afterReEntry.EvaluationConfig.Enabled || !afterReEntry.EvaluationConfig.AutoBaselineFallback ||
		afterReEntry.LoopConfig.PatienceRounds != 0 {
		t.Fatalf("expected PatienceRounds=0 preserved when already in AutoBaselineFallback, got eval=%+v loop=%+v",
			afterReEntry.EvaluationConfig, afterReEntry.LoopConfig)
	}
}

func TestIntegrationUpdateBaselineSwitchRefreshesSourcesInvalidatesEvalAndExecEvaluatingGuard(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, ds1ID, modelID, tmplID, _ := e.seedProjectWithModelAndDataset(t, "baseline_invalidation_proj", 3)

	// Create a second dataset ds2 so dvA (ds1) and dvB (ds2) have distinct BaselineSources.
	var ds2ID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin, image_count, total_bytes)
		VALUES ('ds2_inv', 'ds2_inv', 'upload', 0, 0) RETURNING id`).Scan(&ds2ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.projects.AddDatasets(ctx, projID, []int64{ds2ID}); err != nil {
		t.Fatal(err)
	}

	insertDV := func(version int, srcDatasetID int64, trainCount, valCount int) int64 {
		t.Helper()
		var dvID int64
		srcJSON, _ := json.Marshal([]dataversion.Source{{
			DatasetID: srcDatasetID, DatasetName: fmt.Sprintf("ds-%d", srcDatasetID), DirName: fmt.Sprintf("ds-%d", srcDatasetID),
			IncludeBase: true, Scope: dataversion.ScopeAnnotated,
		}})
		if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
				project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
			) VALUES ($1, $2, $3, 'dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
				'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
				$4::jsonb, $5, $6, $7, 0) RETURNING id`,
			projID, version, fmt.Sprintf("data-versions/inv/v%d", version), srcJSON, trainCount+valCount, trainCount, valCount).Scan(&dvID); err != nil {
			t.Fatalf("insert data_version v%d: %v", version, err)
		}
		return dvID
	}

	dvA := insertDV(1, ds1ID, 80, 20)
	dvB := insertDV(2, ds2ID, 85, 15)
	dvC := insertDV(3, ds2ID, 100, 0)

	created, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "paused_invalidation",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{ds1ID},
		InitialModelID:     modelID,
		DataConfig:         DataConfig{BaselineDataVersionID: &dvA},
		LoopConfig:         LoopConfig{AutomationMode: AutomationAuto, MaxRounds: 3},
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if len(created.DataConfig.BaselineSources) != 1 || created.DataConfig.BaselineSources[0].DatasetID != ds1ID {
		t.Fatalf("expected initial BaselineSources from dvA(ds1=%d), got %+v", ds1ID, created.DataConfig.BaselineSources)
	}

	// Seed a completed M0 baseline evaluation on A while pipeline is paused.
	var evalAID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO evaluations (
			project_id, model_id, model_ref, name, description,
			source_type, source_fingerprint, data_version_id, source_ref,
			options, classes, status, stage, progress_done, progress_total
		) VALUES ($1, $2, '{}'::jsonb, 'base-eval-A', '', 'data_version', 'fp-a', $3, '{}'::jsonb,
			'{}'::jsonb, '[]'::jsonb, 'succeeded', '', 1, 1) RETURNING id`,
		projID, modelID, dvA).Scan(&evalAID); err != nil {
		t.Fatalf("insert evaluation A: %v", err)
	}
	summaryA, _ := json.Marshal(EvalSummary{HasData: true, MAP50: 0.91, MAP50_95: 0.72, F1: 0.88})
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'paused', baseline_evaluation_id = $2, baseline_eval_summary = $3::jsonb
		WHERE id = $1`, created.ID, evalAID, summaryA); err != nil {
		t.Fatal(err)
	}

	// 1. Tweaking ONLY Gate.MaxDrop (same source & metric options) must PRESERVE baseline_evaluation_id & baseline_eval_summary.
	curPaused, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	gateOnly := curPaused.EvaluationConfig
	gateOnly.Gate.MaxDrop = 0.03
	afterGateOnly, err := e.svc.Update(ctx, created.ID, UpdateInput{EvaluationConfig: &gateOnly})
	if err != nil {
		t.Fatalf("Update gate-only: %v", err)
	}
	if afterGateOnly.BaselineEvaluationID == nil || *afterGateOnly.BaselineEvaluationID != evalAID ||
		!afterGateOnly.BaselineEvalSummary.HasData || afterGateOnly.BaselineEvalSummary.MAP50 != 0.91 {
		t.Fatalf("expected gate-only update to preserve baseline eval, got id=%v summary=%+v",
			afterGateOnly.BaselineEvaluationID, afterGateOnly.BaselineEvalSummary)
	}

	// 2. Switching BaselineDataVersionID A -> B using copied DataConfig on paused pipeline MUST:
	//    (a) rebind AutoBaselineFallback Source to dvB,
	//    (b) refresh echoed BaselineSources from dvA(ds1) to dvB(ds2),
	//    (c) invalidate stale baseline_evaluation_id & baseline_eval_summary from A!
	switchB := afterGateOnly.DataConfig
	switchB.BaselineDataVersionID = &dvB
	afterSwitchB, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &switchB})
	if err != nil {
		t.Fatalf("Update paused A -> B: %v", err)
	}
	if !afterSwitchB.EvaluationConfig.Enabled || !afterSwitchB.EvaluationConfig.AutoBaselineFallback ||
		afterSwitchB.EvaluationConfig.Source.DataVersionID != dvB {
		t.Fatalf("expected AutoBaselineFallback rebound to B=%d, got %+v", dvB, afterSwitchB.EvaluationConfig)
	}
	if len(afterSwitchB.DataConfig.BaselineSources) != 1 || afterSwitchB.DataConfig.BaselineSources[0].DatasetID != ds2ID {
		t.Fatalf("expected BaselineSources refreshed to dvB(ds2=%d), got %+v", ds2ID, afterSwitchB.DataConfig.BaselineSources)
	}
	if afterSwitchB.BaselineEvaluationID != nil || afterSwitchB.BaselineEvalSummary.HasData || len(afterSwitchB.Trend) != 0 {
		t.Fatalf("expected stale M0 baseline eval from A invalidated on A->B, got id=%v summary=%+v trend=%+v",
			afterSwitchB.BaselineEvaluationID, afterSwitchB.BaselineEvalSummary, afterSwitchB.Trend)
	}

	// 3. Explicit custom BaselineSources supplied alongside A -> B switch must be preserved.
	customSwitchA := afterSwitchB.DataConfig
	customSwitchA.BaselineDataVersionID = &dvA
	customSwitchA.BaselineSources = []dataversion.SourceInput{
		{DatasetID: ds1ID, IncludeBase: true, Scope: dataversion.ScopeAnnotated},
		{DatasetID: ds2ID, IncludeBase: true, Scope: dataversion.ScopeAnnotated},
	}
	afterCustomSources, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &customSwitchA})
	if err != nil {
		t.Fatalf("Update custom BaselineSources with dvA: %v", err)
	}
	if len(afterCustomSources.DataConfig.BaselineSources) != 2 {
		t.Fatalf("expected custom BaselineSources preserved, got %+v", afterCustomSources.DataConfig.BaselineSources)
	}

	// 4. Seed a pending (queued) baseline_evaluation_id without summary on paused pipeline, then switch A -> C (val_count == 0):
	//    must clear EvaluationConfig, clear baseline_evaluation_id, and cancel the queued evaluation job!
	var pendingEvalID int64
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO evaluations (
			project_id, model_id, model_ref, name, description,
			source_type, source_fingerprint, data_version_id, source_ref,
			options, classes, status, stage, progress_done, progress_total
		) VALUES ($1, $2, '{}'::jsonb, 'base-eval-pending', '', 'data_version', 'fp-pend', $3, '{}'::jsonb,
			'{}'::jsonb, '[]'::jsonb, 'queued', '', 0, 1) RETURNING id`,
		projID, modelID, dvA).Scan(&pendingEvalID); err != nil {
		t.Fatalf("insert pending evaluation: %v", err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'paused', baseline_evaluation_id = $2, baseline_eval_summary = '{}'::jsonb
		WHERE id = $1`, created.ID, pendingEvalID); err != nil {
		t.Fatal(err)
	}
	switchC := afterCustomSources.DataConfig
	switchC.BaselineDataVersionID = &dvC
	afterSwitchC, err := e.svc.Update(ctx, created.ID, UpdateInput{DataConfig: &switchC})
	if err != nil {
		t.Fatalf("Update paused A -> C: %v", err)
	}
	if afterSwitchC.EvaluationConfig.Enabled || afterSwitchC.EvaluationConfig.AutoBaselineFallback ||
		afterSwitchC.BaselineEvaluationID != nil || afterSwitchC.BaselineEvalSummary.HasData {
		t.Fatalf("expected A->C to clear eval config and pending baseline_evaluation_id, got eval=%+v baseID=%v summary=%+v",
			afterSwitchC.EvaluationConfig, afterSwitchC.BaselineEvaluationID, afterSwitchC.BaselineEvalSummary)
	}
	var pendingStatus string
	if err := e.db.Pool.QueryRow(ctx, `SELECT status FROM evaluations WHERE id = $1`, pendingEvalID).Scan(&pendingStatus); err != nil {
		t.Fatal(err)
	}
	if pendingStatus != evaluation.StatusCanceled {
		t.Fatalf("expected superseded pending baseline evaluation to be canceled, got status=%q", pendingStatus)
	}

	// 5. If a round was sitting in StageEvaluating (evaluation_id=NULL) when A -> C disabled evaluation,
	//    resuming execEvaluating must auto-promote the output model instead of failing on an empty Source.
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'running' WHERE id = $1`, created.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (
			cicd_id, round_no, status, stage, input_model_id, output_model_id
		) VALUES ($1, 1, 'running', 'evaluating', $2, $2)`, created.ID, modelID); err != nil {
		t.Fatal(err)
	}
	runningDetail, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execEvaluating(ctx, runningDetail.Pipeline, runningDetail.Rounds, runningDetail.Rounds[0])
	afterEvalSkip, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	if afterEvalSkip.Rounds[0].Stage != StageCompleted || afterEvalSkip.Rounds[0].PromotionStatus != PromotionPromoted {
		t.Fatalf("expected execEvaluating with disabled eval to auto-promote to completed, got stage=%s promo=%s err=%q",
			afterEvalSkip.Rounds[0].Stage, afterEvalSkip.Rounds[0].PromotionStatus, afterEvalSkip.Rounds[0].Error)
	}
}

func TestIntegrationRejectsAllFailedEvaluationInBaselineAndCandidateEval(t *testing.T) {
	e := newCICDTestEnv(t)
	ctx := context.Background()
	projID, dsID, modelID, tmplID, _ := e.seedProjectWithModelAndDataset(t, "eval_zero_ok_guard", 2)

	var dvID int64
	srcJSON, _ := json.Marshal([]dataversion.Source{{
		DatasetID: dsID, DatasetName: "ds", DirName: "ds",
		IncludeBase: true, Scope: dataversion.ScopeAnnotated,
	}})
	if err := e.db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
			project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
		) VALUES ($1, 1, 'data-versions/zero-guard/v1', 'dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
			'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
			$2::jsonb, 10, 8, 2, 0) RETURNING id`,
		projID, srcJSON).Scan(&dvID); err != nil {
		t.Fatalf("insert data_version: %v", err)
	}

	created, err := e.svc.Create(ctx, CreateInput{
		ProjectID:          projID,
		Name:               "zero_eval_guard_pipeline",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		DataConfig:         DataConfig{BaselineDataVersionID: &dvID},
		LoopConfig:         LoopConfig{AutomationMode: AutomationAuto, MaxRounds: 2},
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	allFailedSummary, _ := json.Marshal(evaluation.SummaryMetrics{
		TotalImages:     235,
		EvaluatedImages: 0,
		FailedImages:    235,
	})
	insertAllFailedEval := func(name string) int64 {
		t.Helper()
		var evalID int64
		if err := e.db.Pool.QueryRow(ctx, `INSERT INTO evaluations (
				project_id, model_id, model_ref, name, description,
				source_type, source_fingerprint, data_version_id, source_ref,
				options, classes, status, stage, progress_done, progress_total, summary
			) VALUES ($1, $2, '{}'::jsonb, $3, '', 'data_version', 'fp-zero', $4, '{}'::jsonb,
				'{}'::jsonb, '[]'::jsonb, 'succeeded', '', 235, 235, $5::jsonb) RETURNING id`,
			projID, modelID, name, dvID, allFailedSummary).Scan(&evalID); err != nil {
			t.Fatalf("insert evaluation %s: %v", name, err)
		}
		return evalID
	}

	// 1. Baseline eval with 0/235 evaluated images must fail the round instead of saving an all-zero baseline.
	baseEvalID := insertAllFailedEval("all-failed-baseline")
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'running', baseline_evaluation_id = $2 WHERE id = $1`,
		created.ID, baseEvalID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `INSERT INTO cicd_rounds (
			cicd_id, round_no, status, stage, input_model_id
		) VALUES ($1, 1, 'running', 'baseline_eval', $2)`, created.ID, modelID); err != nil {
		t.Fatal(err)
	}
	d1, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execBaselineEval(ctx, d1.Pipeline, d1.Rounds[0])
	afterBase, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	if afterBase.Status != StatusFailed || afterBase.Rounds[0].Status != RoundFailed || afterBase.BaselineEvalSummary.HasData {
		t.Fatalf("expected all-failed baseline eval to fail pipeline without saving baseline_eval_summary, got status=%s round=%s has_data=%v err=%q",
			afterBase.Status, afterBase.Rounds[0].Status, afterBase.BaselineEvalSummary.HasData, afterBase.Rounds[0].Error)
	}

	// 2. Candidate eval with 0/235 evaluated images must also fail the round instead of running gate on 0.
	candEvalID := insertAllFailedEval("all-failed-candidate")
	goodBaseSummary, _ := json.Marshal(EvalSummary{HasData: true, MAP50: 0.72})
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_pipelines SET status = 'running', baseline_eval_summary = $2::jsonb, error = '' WHERE id = $1`,
		created.ID, goodBaseSummary); err != nil {
		t.Fatal(err)
	}
	if _, err := e.db.Pool.Exec(ctx, `UPDATE cicd_rounds
		SET status = 'running', stage = 'evaluating', output_model_id = $2, evaluation_id = $3, error = ''
		WHERE cicd_id = $1 AND round_no = 1`, created.ID, modelID, candEvalID); err != nil {
		t.Fatal(err)
	}
	d2, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	e.svc.execEvaluating(ctx, d2.Pipeline, d2.Rounds, d2.Rounds[0])
	afterCand, err := e.svc.Get(ctx, created.ID)
	if err != nil {
		t.Fatal(err)
	}
	if afterCand.Status != StatusFailed || afterCand.Rounds[0].Status != RoundFailed || afterCand.Rounds[0].EvalSummary.HasData {
		t.Fatalf("expected all-failed candidate eval to fail round, got status=%s round=%s eval_has_data=%v err=%q",
			afterCand.Status, afterCand.Rounds[0].Status, afterCand.Rounds[0].EvalSummary.HasData, afterCand.Rounds[0].Error)
	}
}
