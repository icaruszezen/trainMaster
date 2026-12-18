package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/cicd"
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

func TestCICDAndClassProfileHTTPChunkedAndErrorMapping(t *testing.T) {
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
	if err := pipelineSvc.Start(ctx); err != nil {
		t.Fatal(err)
	}
	trainingSvc := training.NewService(training.Options{
		DB: db.Pool, Storage: st, Logger: log, Projects: projects, DataVersions: dataVersions, Models: models,
	})
	cicdSvc := cicd.NewService(cicd.Options{
		DB: db.Pool, Logger: log,
		Projects: projects, Datasets: datasets, Models: models, Reviews: reviews,
		Prelabel: prelabelSvc, Pipelines: pipelineSvc, DataVersions: dataVersions,
		Training: trainingSvc, Evaluations: evaluations,
	})

	h := NewHandler(Options{
		Logger: log, DB: db, Storage: st,
		Projects: projects, Datasets: datasets, Models: models, Reviews: reviews,
		Prelabel: prelabelSvc, Pipelines: pipelineSvc, CICD: cicdSvc,
		DataVersions: dataVersions, Training: trainingSvc, Evaluations: evaluations,
	})

	// 1. Unknown project on POST /class-profiles/auto-generate must return 404 (not 500!).
	req404 := httptest.NewRequest(http.MethodPost, "/api/v1/projects/999999/class-profiles/auto-generate", bytes.NewReader([]byte(`{}`)))
	req404.ContentLength = -1 // simulate chunked transfer encoding
	rec404 := httptest.NewRecorder()
	h.ServeHTTP(rec404, req404)
	if rec404.Code != http.StatusNotFound {
		t.Fatalf("POST auto-generate unknown project status=%d body=%s, want 404", rec404.Code, rec404.Body.String())
	}

	// 2. Chunked request (ContentLength = -1) on POST /api/v1/cicd/{id}/start must still decode additional_rounds.
	proj, err := projects.CreateProject(ctx, project.CreateProjectInput{Name: "http_cicd_proj"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := projects.SetClasses(ctx, proj.ID, []project.Class{{Name: "KeShang"}}, nil); err != nil {
		t.Fatal(err)
	}
	var dsID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin, image_count, total_bytes)
		VALUES ('ds_http', 'ds_http', 'upload', 1, 10) RETURNING id`).Scan(&dsID); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Pool.Exec(ctx, `INSERT INTO dataset_images (dataset_id, rel_path, size_bytes, mod_time, width, height, annotation_state)
		VALUES ($1, 'a.jpg', 10, $2, 100, 100, 'none')`, dsID, time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	mDirRel := "project-" + strconv.FormatInt(proj.ID, 10) + "/v1"
	mDirFull := filepath.Join(st.Root(), "models", mDirRel)
	if err := os.MkdirAll(mDirFull, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mDirFull, "model.pt"), []byte("pt"), 0o644); err != nil {
		t.Fatal(err)
	}
	var modelID, tmplID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO models (
			project_id, version, description, source, yolo_version, task, file_name, dir_name, size_bytes, sha256, info
		) VALUES ($1, 1, 'M0', 'upload', 'yolo11', 'detect', 'best.pt', $2, 2, 'abc', '{"scale":"n"}'::jsonb) RETURNING id`,
		proj.ID, mDirRel).Scan(&modelID); err != nil {
		t.Fatal(err)
	}
	if err := db.Pool.QueryRow(ctx, `SELECT id FROM ai_pipeline_templates WHERE builtin_key = 'builtin_yolo_leak_triage'`).Scan(&tmplID); err != nil {
		t.Fatal(err)
	}

	created, err := cicdSvc.Create(ctx, cicd.CreateInput{
		ProjectID:          proj.ID,
		Name:               "chunked_start",
		PipelineTemplateID: tmplID,
		MiningDatasetIDs:   []int64{dsID},
		InitialModelID:     modelID,
		LoopConfig:         cicd.LoopConfig{MaxRounds: 3},
	})
	if err != nil {
		t.Fatal(err)
	}

	startBody, _ := json.Marshal(cicd.StartInput{AdditionalRounds: 7})
	reqStart := httptest.NewRequest(http.MethodPost, "/api/v1/cicd/"+strconv.FormatInt(created.ID, 10)+"/start", bytes.NewReader(startBody))
	reqStart.ContentLength = -1 // chunked encoding!
	reqStart.Header.Set("Content-Type", "application/json")
	recStart := httptest.NewRecorder()
	h.ServeHTTP(recStart, reqStart)
	if recStart.Code != http.StatusOK {
		t.Fatalf("POST /start chunked status=%d body=%s", recStart.Code, recStart.Body.String())
	}
	var started cicd.PipelineDetail
	if err := json.Unmarshal(recStart.Body.Bytes(), &started); err != nil {
		t.Fatal(err)
	}
	if started.TargetMaxRounds != 7 {
		t.Fatalf("chunked POST /start ignored additional_rounds=7: got TargetMaxRounds=%d", started.TargetMaxRounds)
	}

	// 3. Chunked auto-generate with explicit invalid class_names must decode body and return 422.
	badBody := []byte(`{"class_names":["NonExistent"]}`)
	reqBadCls := httptest.NewRequest(http.MethodPost, "/api/v1/projects/"+strconv.FormatInt(proj.ID, 10)+"/class-profiles/auto-generate", bytes.NewReader(badBody))
	reqBadCls.ContentLength = -1
	reqBadCls.Header.Set("Content-Type", "application/json")
	recBadCls := httptest.NewRecorder()
	h.ServeHTTP(recBadCls, reqBadCls)
	if recBadCls.Code != http.StatusUnprocessableEntity {
		t.Fatalf("chunked auto-generate invalid class_names status=%d body=%s, want 422", recBadCls.Code, recBadCls.Body.String())
	}

	// 4. Empty chunked body on POST /start works cleanly after stop.
	if _, err := cicdSvc.StopRun(ctx, created.ID); err != nil {
		t.Fatal(err)
	}
	reqEmptyStart := httptest.NewRequest(http.MethodPost, "/api/v1/cicd/"+strconv.FormatInt(created.ID, 10)+"/start", bytes.NewReader(nil))
	reqEmptyStart.ContentLength = -1
	recEmptyStart := httptest.NewRecorder()
	h.ServeHTTP(recEmptyStart, reqEmptyStart)
	if recEmptyStart.Code != http.StatusOK {
		t.Fatalf("POST /start empty chunked status=%d body=%s, want 200", recEmptyStart.Code, recEmptyStart.Body.String())
	}

	// 5. NUL byte in vlm-items search must be rejected with 400, not 500 from Postgres.
	reqNul := httptest.NewRequest(http.MethodGet, "/api/v1/cicd/"+strconv.FormatInt(created.ID, 10)+"/rounds/1/vlm-items?search=a%00b", nil)
	recNul := httptest.NewRecorder()
	h.ServeHTTP(recNul, reqNul)
	if recNul.Code != http.StatusBadRequest {
		t.Fatalf("GET vlm-items with NUL search status=%d body=%s, want 400", recNul.Code, recNul.Body.String())
	}

	// 6. PATCH /api/v1/cicd/{id} JSON round-trip for AutoBaselineFallback baseline DV switching
	//    (A -> B val>0, B -> C val=0, C -> B, and baseline_data_version_id=0 clearing fallback).
	insertDV := func(version, trainCount, valCount int) int64 {
		t.Helper()
		var dvID int64
		srcJSON, _ := json.Marshal([]dataversion.Source{{
			DatasetID: dsID, DatasetName: "ds_http", DirName: "ds_http", IncludeBase: true, Scope: dataversion.ScopeAnnotated,
		}})
		if err := db.Pool.QueryRow(ctx, `INSERT INTO data_versions (
				project_id, version, dir_name, note, status, classes, config, sources, image_count, train_count, val_count, test_count
			) VALUES ($1, $2, $3, 'dv', 'ready', '[{"name":"KeShang","color":"#ef4444"}]'::jsonb,
				'{"split":{"train":80,"val":20,"test":0,"seed":42,"group_by":"stem"},"scope":"annotated"}'::jsonb,
				$4::jsonb, $5, $6, $7, 0) RETURNING id`,
			proj.ID, version, fmt.Sprintf("data-versions/http-auto/v%d", version), srcJSON, trainCount+valCount, trainCount, valCount).Scan(&dvID); err != nil {
			t.Fatalf("insert data_version v%d: %v", version, err)
		}
		return dvID
	}
	dvA := insertDV(1, 80, 20)
	dvB := insertDV(2, 85, 15)
	dvC := insertDV(3, 100, 0)

	createJSON := fmt.Sprintf(`{
		"project_id": %d,
		"name": "http_auto_baseline",
		"pipeline_template_id": %d,
		"mining_dataset_ids": [%d],
		"initial_model_id": %d,
		"data_config": {"baseline_data_version_id": %d}
	}`, proj.ID, tmplID, dsID, modelID, dvA)
	reqCreate := httptest.NewRequest(http.MethodPost, "/api/v1/cicd/", bytes.NewBufferString(createJSON))
	reqCreate.Header.Set("Content-Type", "application/json")
	recCreate := httptest.NewRecorder()
	h.ServeHTTP(recCreate, reqCreate)
	if recCreate.Code != http.StatusCreated {
		t.Fatalf("POST /api/v1/cicd/ status=%d body=%s", recCreate.Code, recCreate.Body.String())
	}
	var autoPipe cicd.PipelineDetail
	if err := json.Unmarshal(recCreate.Body.Bytes(), &autoPipe); err != nil {
		t.Fatal(err)
	}
	if !autoPipe.EvaluationConfig.Enabled || !autoPipe.EvaluationConfig.AutoBaselineFallback ||
		autoPipe.EvaluationConfig.Source.DataVersionID != dvA {
		t.Fatalf("POST create expected AutoBaselineFallback on A=%d, got %+v", dvA, autoPipe.EvaluationConfig)
	}

	patchCICD := func(body string) cicd.PipelineDetail {
		t.Helper()
		req := httptest.NewRequest(http.MethodPatch, "/api/v1/cicd/"+strconv.FormatInt(autoPipe.ID, 10), bytes.NewBufferString(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("PATCH /api/v1/cicd/%d body=%s status=%d resp=%s", autoPipe.ID, body, rec.Code, rec.Body.String())
		}
		var out cicd.PipelineDetail
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		return out
	}

	// Switch A -> B (val_count > 0) with DataConfig-only JSON payload.
	afterB := patchCICD(fmt.Sprintf(`{"data_config":{"baseline_data_version_id":%d}}`, dvB))
	if !afterB.EvaluationConfig.Enabled || !afterB.EvaluationConfig.AutoBaselineFallback ||
		afterB.EvaluationConfig.Source.DataVersionID != dvB {
		t.Fatalf("PATCH A->B expected rebound to B=%d, got %+v", dvB, afterB.EvaluationConfig)
	}

	// Switch B -> C (val_count == 0) must clear Enabled, AutoBaselineFallback, and Source.
	afterC := patchCICD(fmt.Sprintf(`{"data_config":{"baseline_data_version_id":%d}}`, dvC))
	if afterC.EvaluationConfig.Enabled || afterC.EvaluationConfig.AutoBaselineFallback ||
		afterC.EvaluationConfig.Source.DataVersionID != 0 || afterC.EvaluationConfig.Source.Type != "" {
		t.Fatalf("PATCH B->C(val=0) expected cleared fallback, got %+v", afterC.EvaluationConfig)
	}

	// Switch C -> B re-activates AutoBaselineFallback on B.
	afterReB := patchCICD(fmt.Sprintf(`{"data_config":{"baseline_data_version_id":%d}}`, dvB))
	if !afterReB.EvaluationConfig.Enabled || !afterReB.EvaluationConfig.AutoBaselineFallback ||
		afterReB.EvaluationConfig.Source.DataVersionID != dvB {
		t.Fatalf("PATCH C->B expected re-activated fallback on B=%d, got %+v", dvB, afterReB.EvaluationConfig)
	}

	// Passing baseline_data_version_id: 0 must normalize to nil and clear AutoBaselineFallback.
	afterZero := patchCICD(`{"data_config":{"baseline_data_version_id":0}}`)
	if afterZero.DataConfig.BaselineDataVersionID != nil ||
		afterZero.EvaluationConfig.Enabled || afterZero.EvaluationConfig.AutoBaselineFallback ||
		afterZero.EvaluationConfig.Source.DataVersionID != 0 {
		t.Fatalf("PATCH baseline_data_version_id=0 expected nil baseline and cleared fallback, got data=%+v eval=%+v",
			afterZero.DataConfig, afterZero.EvaluationConfig)
	}
}
