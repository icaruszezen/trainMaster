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
