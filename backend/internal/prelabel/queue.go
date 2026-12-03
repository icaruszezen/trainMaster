package prelabel

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
)

func decodeOptional(data []byte) (image.Image, error) {
	if len(data) == 0 {
		return nil, nil
	}
	return decodeImageBytes(data)
}

// ---- TaskSource.Claim implementations ----

func (s *Service) claimInvoke(ctx context.Context, nodeID int64) (any, error) {
	var task *InvokeTask
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, `SELECT id, model, request, target_node_id, target_device
			FROM prelabel_invocations
			WHERE status = 'queued' AND (target_node_id IS NULL OR target_node_id = $1)
			ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 20`, nodeID)
		if err != nil {
			return err
		}
		type cand struct {
			id           int64
			model        string
			request      []byte
			targetNodeID *int64
			targetDevice string
		}
		var list []cand
		for rows.Next() {
			var c cand
			if scanErr := rows.Scan(&c.id, &c.model, &c.request, &c.targetNodeID, &c.targetDevice); scanErr == nil {
				list = append(list, c)
			}
		}
		rows.Close()
		for _, c := range list {
			if !IsLocalModel(c.model) {
				continue
			}
			if !s.nodeCanRunModel(ctx, nodeID, c.model) {
				continue
			}
			if _, err := tx.Exec(ctx, `UPDATE prelabel_invocations
				SET status = 'running', node_id = $2, attempts = attempts + 1,
					lease_expires_at = now() + $3::interval, started_at = coalesce(started_at, now())
				WHERE id = $1`, c.id, nodeID, fmt.Sprintf("%d seconds", leaseSec())); err != nil {
				return err
			}
			var req InvokeInput
			_ = json.Unmarshal(c.request, &req)
			dev := strings.TrimSpace(c.targetDevice)
			if dev == "" {
				dev = strings.TrimSpace(req.Device)
			}
			t := &InvokeTask{
				Kind:         TaskKindInvoke,
				ID:           c.id,
				Model:        c.model,
				Device:       dev,
				Params:       req.Params,
				ImageB64:     req.ImageB64,
				Boxes:        req.Boxes,
				Points:       req.Points,
				WeightsURL:   fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", c.model),
				LeaseSeconds: leaseSec(),
				CompleteURL:  fmt.Sprintf("/api/v1/compute/agent/prelabel/invocations/%d/complete", c.id),
				FailURL:      fmt.Sprintf("/api/v1/compute/agent/prelabel/invocations/%d/fail", c.id),
			}
			if req.DatasetID > 0 && req.ImageID > 0 {
				t.ImageURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", req.DatasetID, req.ImageID)
			}
			if len(req.OKImageIDs) > 0 {
				t.OKImages = s.buildInvokeOKImages(ctx, tx, req.OKImageIDs)
			} else if req.OKDatasetID > 0 {
				t.OKImages = s.buildInvokeOKDatasetImages(ctx, tx, req.OKDatasetID)
			}
			task = t
			return nil
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if task == nil {
		return nil, nil
	}
	return task, nil
}

func (s *Service) buildInvokeOKImages(ctx context.Context, tx pgx.Tx, imageIDs []int64) []StepTaskImage {
	rows, err := tx.Query(ctx, `SELECT id, dataset_id, rel_path, width, height FROM dataset_images WHERE id = ANY($1) ORDER BY id`, imageIDs)
	if err != nil {
		return nil
	}
	defer rows.Close()
	out := []StepTaskImage{}
	for rows.Next() {
		var iid, did int64
		var rel string
		var w, h *int
		if rows.Scan(&iid, &did, &rel, &w, &h) == nil {
			out = append(out, StepTaskImage{
				ID: iid, DatasetID: did, ImageID: iid, RelPath: rel, FileName: filepath.Base(rel),
				Role: RoleOKSample, Width: w, Height: h,
				URL: fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", did, iid),
			})
		}
	}
	return out
}

func (s *Service) buildInvokeOKDatasetImages(ctx context.Context, tx pgx.Tx, datasetID int64) []StepTaskImage {
	rows, err := tx.Query(ctx, `SELECT id, dataset_id, rel_path, width, height FROM dataset_images WHERE dataset_id = $1 ORDER BY id LIMIT 200`, datasetID)
	if err != nil {
		return nil
	}
	defer rows.Close()
	out := []StepTaskImage{}
	for rows.Next() {
		var iid, did int64
		var rel string
		var w, h *int
		if rows.Scan(&iid, &did, &rel, &w, &h) == nil {
			out = append(out, StepTaskImage{
				ID: iid, DatasetID: did, ImageID: iid, RelPath: rel, FileName: filepath.Base(rel),
				Role: RoleOKSample, Width: w, Height: h,
				URL: fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", did, iid),
			})
		}
	}
	return out
}

func (s *Service) claimStep(ctx context.Context, nodeID int64) (any, error) {
	var task *StepTask
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, `SELECT id, current_step_index, pipeline, target_node_id, target_device, service_bindings
			FROM prelabel_jobs
			WHERE status = 'queued'
			ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 20`)
		if err != nil {
			return err
		}
		type cand struct {
			id              int64
			idx             int
			steps           []PipelineStep
			targetNodeID    *int64
			targetDevice    string
			serviceBindings map[string]int64
		}
		var list []cand
		for rows.Next() {
			var c cand
			if scanErr := rows.Scan(&c.id, &c.idx, &c.steps, &c.targetNodeID, &c.targetDevice, &c.serviceBindings); scanErr == nil {
				list = append(list, c)
			}
		}
		rows.Close()

		for _, c := range list {
			if c.idx < 0 || c.idx >= len(c.steps) {
				continue
			}
			st := c.steps[c.idx]
			if !IsLocalModel(st.Model) {
				continue
			}
			// If this step is bound to a resident service, it is driven by the Go server runner, not the trainer task queue.
			if st.ServiceID != nil && *st.ServiceID > 0 {
				continue
			}
			if c.serviceBindings != nil && c.serviceBindings[strconv.Itoa(c.idx)] > 0 {
				continue
			}
			// Check node pinning (step-level overrides job-level).
			pinnedNode := st.NodeID
			if pinnedNode == nil {
				pinnedNode = c.targetNodeID
			}
			if pinnedNode != nil && *pinnedNode > 0 && *pinnedNode != nodeID {
				continue
			}
			if !s.nodeCanRunModel(ctx, nodeID, st.Model) {
				continue
			}

			var targetTotal, remaining int
			if err := tx.QueryRow(ctx, `SELECT count(*), count(*) FILTER (WHERE last_step_index < $2)
				FROM prelabel_job_images WHERE job_id = $1 AND role = 'target'`, c.id, c.idx).Scan(&targetTotal, &remaining); err != nil {
				return err
			}

			// Load OK sample images for anomaly models.
			okImgs := []StepTaskImage{}
			if spec, ok := FindModelSpec(st.Model); ok && spec.NeedsOKSamples {
				okRows, err := tx.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, file_name, role, width, height
					FROM prelabel_job_images WHERE job_id = $1 AND role <> 'target' ORDER BY position`, c.id)
				if err != nil {
					return err
				}
				for okRows.Next() {
					var ti StepTaskImage
					if okRows.Scan(&ti.ID, &ti.DatasetID, &ti.ImageID, &ti.RelPath, &ti.FileName, &ti.Role, &ti.Width, &ti.Height) == nil {
						ti.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", ti.DatasetID, ti.ImageID)
						okImgs = append(okImgs, ti)
					}
				}
				okRows.Close()
			}

			if _, err := tx.Exec(ctx, `UPDATE prelabel_jobs
				SET status = 'running', stage = 'preparing', node_id = $2, attempts = attempts + 1,
					lease_expires_at = now() + $3::interval, started_at = coalesce(started_at, now()), updated_at = now()
				WHERE id = $1`, c.id, nodeID, fmt.Sprintf("%d seconds", leaseSec())); err != nil {
				return err
			}

			dev := strings.TrimSpace(st.Device)
			if dev == "" {
				dev = strings.TrimSpace(c.targetDevice)
			}

			task = &StepTask{
				Kind:         TaskKindStep,
				ID:           c.id,
				StepIndex:    c.idx,
				Model:        st.Model,
				Device:       dev,
				Params:       st.Params,
				LeaseSeconds: leaseSec(),
				OKImages:     okImgs,
				TargetCount:  targetTotal,
				Remaining:    remaining,
				ImagesURL:    fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/images", c.id, c.idx),
				WeightsURL:   fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", st.Model),
				ProgressURL:  fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/progress", c.id, c.idx),
				ResultsURL:   fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/results", c.id, c.idx),
				CompleteURL:  fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/complete", c.id, c.idx),
				FailURL:      fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/fail", c.id, c.idx),
			}
			return nil
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if task == nil {
		return nil, nil
	}
	return task, nil
}

func (s *Service) claimWeightDownload(ctx context.Context, nodeID int64) (any, error) {
	var task *WeightDownloadTask
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var id int64
		var modelKey, source string
		err := tx.QueryRow(ctx, `SELECT id, model, source FROM prelabel_weight_downloads
			WHERE status = 'queued' ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1`).Scan(&id, &modelKey, &source)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		spec, ok := FindModelSpec(modelKey)
		if !ok {
			return nil
		}
		if _, err := tx.Exec(ctx, `UPDATE prelabel_weight_downloads
			SET status = 'running', stage = 'downloading', node_id = $2, attempts = attempts + 1,
				lease_expires_at = now() + $3::interval, started_at = coalesce(started_at, now()), updated_at = now()
			WHERE id = $1`, id, nodeID, fmt.Sprintf("%d seconds", leaseSec())); err != nil {
			return err
		}
		task = &WeightDownloadTask{
			Kind:         TaskKindWeightDownload,
			ID:           id,
			Model:        modelKey,
			Source:       source,
			Files:        spec.Weights,
			LeaseSeconds: leaseSec(),
			ProgressURL:  fmt.Sprintf("/api/v1/compute/agent/prelabel/weight-downloads/%d/progress", id),
			CompleteURL:  fmt.Sprintf("/api/v1/compute/agent/prelabel/weight-downloads/%d/complete", id),
			FailURL:      fmt.Sprintf("/api/v1/compute/agent/prelabel/weight-downloads/%d/fail", id),
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if task == nil {
		return nil, nil
	}
	return task, nil
}

// ---- Agent callbacks for prelabel_step ----

func (s *Service) renewStepLease(ctx context.Context, jobID int64, stepIdx int, nodeID int64, stage string) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindStep)
	}
	var status string
	var curStep int
	var owner *int64
	err := s.db.QueryRow(ctx, `SELECT status, current_step_index, node_id FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&status, &curStep, &owner)
	if errors.Is(err, pgx.ErrNoRows) {
		return &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
	}
	if err != nil {
		return err
	}
	if status != StatusRunning || curStep != stepIdx || owner == nil || *owner != nodeID {
		return &Error{Kind: ErrConflict, Message: "预标注任务已不属于当前节点或状态已变化"}
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_jobs
		SET stage = CASE WHEN $2 <> '' THEN $2 ELSE stage END,
			lease_expires_at = now() + $3::interval, updated_at = now()
		WHERE id = $1`, jobID, stage, fmt.Sprintf("%d seconds", leaseSec()))
	return err
}

// ListStepImages returns the next page of target images not yet processed for stepIdx.
func (s *Service) ListStepImages(ctx context.Context, jobID int64, stepIdx int, nodeID int64, afterID int64, limit int) (StepTaskImagesPage, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, ""); err != nil {
		return StepTaskImagesPage{}, err
	}
	if limit <= 0 || limit > 500 {
		limit = 200
	}
	var remaining int
	if err := s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2`, jobID, stepIdx).Scan(&remaining); err != nil {
		return StepTaskImagesPage{}, err
	}
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, file_name, role, width, height, boxes, step_outputs
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2 AND id > $3
		ORDER BY id LIMIT $4`, jobID, stepIdx, afterID, limit)
	if err != nil {
		return StepTaskImagesPage{}, err
	}
	defer rows.Close()
	items := []StepTaskImage{}
	for rows.Next() {
		var it StepTaskImage
		var stepOuts map[string]json.RawMessage
		if err := rows.Scan(&it.ID, &it.DatasetID, &it.ImageID, &it.RelPath, &it.FileName, &it.Role, &it.Width, &it.Height, &it.Boxes, &stepOuts); err != nil {
			return StepTaskImagesPage{}, err
		}
		// Keep only non-rejected boxes as inputs to downstream GPU step (e.g., SAM 2.1 / SAM 3).
		active := make([]Box, 0, len(it.Boxes))
		for _, b := range it.Boxes {
			if !b.Rejected {
				active = append(active, b)
			}
		}
		it.Boxes = active
		if stepIdx > 0 && len(stepOuts) > 0 {
			if rawPrev, ok := stepOuts[strconv.Itoa(stepIdx-1)]; ok && len(rawPrev) > 0 {
				var prevSnap struct {
					Points [][2]float64 `json:"points"`
				}
				if json.Unmarshal(rawPrev, &prevSnap) == nil && len(prevSnap.Points) > 0 {
					it.Points = prevSnap.Points
				}
			}
		}
		it.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", it.DatasetID, it.ImageID)
		items = append(items, it)
	}
	return StepTaskImagesPage{Items: items, Remaining: remaining}, rows.Err()
}

// ReportStepProgress renews lease and records current execution stage.
func (s *Service) ReportStepProgress(ctx context.Context, jobID int64, stepIdx int, nodeID int64, stage string) (int, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, strings.TrimSpace(stage)); err != nil {
		return 0, err
	}
	return leaseSec(), nil
}

// SubmitStepResults persists a batch of per-image step results, saving mask PNGs & heatmaps to disk.
func (s *Service) SubmitStepResults(ctx context.Context, jobID int64, stepIdx int, nodeID int64, items []StepResultItem) (StepResultsReceipt, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, "inferring"); err != nil {
		return StepResultsReceipt{}, err
	}
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return StepResultsReceipt{}, err
	}
	modelKey := ""
	if stepIdx >= 0 && stepIdx < len(j.Pipeline) {
		modelKey = j.Pipeline[stepIdx].Model
	}
	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	heatmapsDir := filepath.Join(s.jobDir(jobID), "heatmaps")

	accepted := 0
	for _, it := range items {
		if !it.OK {
			msg := truncateString(strings.TrimSpace(it.Error), maxErrorRunes)
			if msg == "" {
				msg = "预标注推理失败"
			}
			tag, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
				SET status = 'failed', last_step_index = $2, error = $3, updated_at = now()
				WHERE id = $1 AND job_id = $4 AND last_step_index < $2`,
				it.ID, stepIdx, msg, jobID)
			if err == nil && tag.RowsAffected() > 0 {
				accepted++
			}
			continue
		}

		// Save optional heatmap PNG.
		heatmapRel := ""
		if it.HeatmapB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(it.HeatmapB64); derr == nil && len(raw) > 0 {
				if os.MkdirAll(heatmapsDir, 0o755) == nil {
					fname := fmt.Sprintf("img_%d_step_%d.png", it.ID, stepIdx)
					if os.WriteFile(filepath.Join(heatmapsDir, fname), raw, 0o644) == nil {
						heatmapRel = fname
					}
				}
			}
		}

		// Save optional raw float32 anomaly score map (.tmhm.gz) for instant threshold recompute.
		rawHeatmapRel := ""
		if it.RawHeatmapB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(it.RawHeatmapB64); derr == nil && len(raw) > 0 {
				rawHeatmapRel = s.saveRawHeatmap(jobID, it.ID, stepIdx, raw)
			}
		}

		// Save optional pixel masks aligned with Boxes (SAM 2.1, SAM 3, YOLOE-26, WeVisOne-VL, or heat-core mode).
		boxes := it.Boxes
		if boxes == nil {
			boxes = []Box{}
		}
		for bi := range boxes {
			if boxes[bi].SourceModel == "" {
				boxes[bi].SourceModel = modelKey
			}
			boxes[bi].Sources = mergeBoxSources(boxes[bi].Sources, modelKey)
			if bi < len(it.MasksB64) && it.MasksB64[bi] != "" {
				if raw, derr := base64.StdEncoding.DecodeString(it.MasksB64[bi]); derr == nil && len(raw) > 0 {
					if os.MkdirAll(masksDir, 0o755) == nil {
						fname := fmt.Sprintf("img_%d_box_%d.png", it.ID, bi)
						if os.WriteFile(filepath.Join(masksDir, fname), raw, 0o644) == nil {
							boxes[bi].MaskPath = fname
						}
					}
				}
			}
		}

		// If this step is a downstream segmenter (SAM 2.1 / SAM 3), preserve previously rejected VLM boxes alongside newly segmented boxes.
		finalBoxes := boxes
		if modelKey == ModelSAM3 || modelKey == ModelSAM2 {
			var prev []Box
			if s.db.QueryRow(ctx, "SELECT boxes FROM prelabel_job_images WHERE id = $1", it.ID).Scan(&prev) == nil {
				for _, pb := range prev {
					if pb.Rejected {
						finalBoxes = append(finalBoxes, pb)
					}
				}
			}
		}

		stepSnapMap := map[string]any{
			"model":     modelKey,
			"boxes":     boxes,
			"max_score": it.MaxScore,
		}
		if len(it.Points) > 0 {
			stepSnapMap["points"] = it.Points
		}
		if it.Aligned {
			stepSnapMap["aligned"] = true
		}
		stepSnap, _ := json.Marshal(stepSnapMap)
		tag, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
			SET status = 'done', last_step_index = $2, error = '', boxes = $3,
				step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
				heatmap_path = CASE WHEN $6 <> '' THEN $6 ELSE heatmap_path END,
				raw_heatmap_path = CASE WHEN $7 <> '' THEN $7 ELSE raw_heatmap_path END,
				nearest_ok_dataset_id = coalesce($8, nearest_ok_dataset_id),
				nearest_ok_image_id = coalesce($9, nearest_ok_image_id),
				nearest_ok_score = coalesce($10, nearest_ok_score),
				width = coalesce(width, nullif($11, 0)),
				height = coalesce(height, nullif($12, 0)),
				updated_at = now()
			WHERE id = $1 AND job_id = $13 AND last_step_index < $2`,
			it.ID, stepIdx, finalBoxes, strconv.Itoa(stepIdx), stepSnap, heatmapRel, rawHeatmapRel,
			it.NearestOKDatasetID, it.NearestOKImageID, it.NearestOKScore, it.Width, it.Height, jobID)
		if err != nil {
			return StepResultsReceipt{}, err
		}
		if tag.RowsAffected() > 0 {
			accepted++
		}
	}

	var done, remaining int
	_ = s.db.QueryRow(ctx, `SELECT count(*) FILTER (WHERE last_step_index >= $2), count(*) FILTER (WHERE last_step_index < $2)
		FROM prelabel_job_images WHERE job_id = $1 AND role = 'target'`, jobID, stepIdx).Scan(&done, &remaining)
	_, _ = s.db.Exec(ctx, "UPDATE prelabel_jobs SET progress_done = $2, updated_at = now() WHERE id = $1", jobID, done)

	return StepResultsReceipt{LeaseSeconds: leaseSec(), Accepted: accepted, Remaining: remaining}, nil
}

// CompleteStep finishes a trainer-executed GPU step and advances the pipeline.
func (s *Service) CompleteStep(ctx context.Context, jobID int64, stepIdx int, nodeID int64, summary StepSummary) error {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, "finalizing"); err != nil {
		return err
	}
	var remaining int
	if err := s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2`, jobID, stepIdx).Scan(&remaining); err != nil {
		return err
	}
	if remaining > 0 {
		// Requeue step to finish remaining images.
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'queued', stage = '', node_id = NULL, lease_expires_at = NULL, updated_at = now() WHERE id = $1`, jobID)
		if s.models != nil {
			s.models.NotifyTasks()
		}
		return newError(ErrConflict, "还有 %d 张图片未处理完成，任务已重新排队", remaining)
	}
	summary.StepIndex = stepIdx
	summary.Status = StatusSucceeded
	s.advanceStep(ctx, jobID, stepIdx, summary)
	return nil
}

// FailStep records a trainer failure for a prelabel_step (requeues if retryable and under maxTaskAttempts).
func (s *Service) FailStep(ctx context.Context, jobID int64, stepIdx int, nodeID int64, errMsg, errDetail string, retryable bool) error {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, ""); err != nil {
		return err
	}
	var attempts int
	_ = s.db.QueryRow(ctx, "SELECT attempts FROM prelabel_jobs WHERE id = $1", jobID).Scan(&attempts)
	if retryable && attempts < maxTaskAttempts {
		_, err := s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'queued', stage = '', node_id = NULL,
			lease_expires_at = NULL, updated_at = now() WHERE id = $1`, jobID)
		if err == nil && s.models != nil {
			s.models.NotifyTasks()
		}
		return err
	}
	s.failJob(jobID, errMsg, errDetail)
	return nil
}

// ---- Agent callbacks for prelabel_invoke ----

// CompleteInvocation records the result of a standalone GPU model invocation.
func (s *Service) CompleteInvocation(ctx context.Context, invID, nodeID int64, res InvokeResult) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindInvoke)
	}
	if res.Boxes == nil {
		res.Boxes = []Box{}
	}
	tag, err := s.db.Exec(ctx, `UPDATE prelabel_invocations
		SET status = 'succeeded', result = $3, lease_expires_at = NULL, finished_at = now()
		WHERE id = $1 AND node_id = $2 AND status = 'running'`, invID, nodeID, res)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return &Error{Kind: ErrConflict, Message: "单图调用任务已不属于当前节点或已结束"}
	}
	s.notifyInvocation(invID)
	return nil
}

// FailInvocation records a trainer error on a standalone GPU model invocation.
func (s *Service) FailInvocation(ctx context.Context, invID, nodeID int64, errMsg, errDetail string, retryable bool) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindInvoke)
	}
	var attempts int
	err := s.db.QueryRow(ctx, "SELECT attempts FROM prelabel_invocations WHERE id = $1 AND node_id = $2 AND status = 'running'", invID, nodeID).Scan(&attempts)
	if errors.Is(err, pgx.ErrNoRows) {
		return &Error{Kind: ErrConflict, Message: "单图调用任务已不属于当前节点或已结束"}
	}
	if err != nil {
		return err
	}
	if retryable && attempts < maxTaskAttempts {
		_, err := s.db.Exec(ctx, "UPDATE prelabel_invocations SET status = 'queued', node_id = NULL, lease_expires_at = NULL WHERE id = $1", invID)
		if err == nil && s.models != nil {
			s.models.NotifyTasks()
		}
		return err
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_invocations
		SET status = 'failed', error = $2, error_detail = $3, lease_expires_at = NULL, finished_at = now()
		WHERE id = $1`, invID, truncateString(errMsg, maxErrorRunes), truncateString(errDetail, maxErrorDetailRunes))
	if err == nil {
		s.notifyInvocation(invID)
	}
	return err
}

// ---- Agent callbacks for prelabel_weight_download ----

// ReportWeightDownloadProgress updates progress & renews lease on a weight download job.
func (s *Service) ReportWeightDownloadProgress(ctx context.Context, dlID, nodeID int64, stage, message string, progressBytes, totalBytes int64) (int, error) {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindWeightDownload)
	}
	tag, err := s.db.Exec(ctx, `UPDATE prelabel_weight_downloads
		SET stage = $3, message = $4, progress_bytes = $5, total_bytes = $6,
			lease_expires_at = now() + $7::interval, updated_at = now()
		WHERE id = $1 AND node_id = $2 AND status = 'running'`,
		dlID, nodeID, strings.TrimSpace(stage), truncateString(message, maxErrorRunes), progressBytes, totalBytes, fmt.Sprintf("%d seconds", leaseSec()))
	if err != nil {
		return 0, err
	}
	if tag.RowsAffected() == 0 {
		return 0, &Error{Kind: ErrConflict, Message: "权重下载任务已不属于当前节点"}
	}
	return leaseSec(), nil
}

// CompleteWeightDownload marks a weight download job succeeded.
func (s *Service) CompleteWeightDownload(ctx context.Context, dlID, nodeID int64, message string) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindWeightDownload)
	}
	tag, err := s.db.Exec(ctx, `UPDATE prelabel_weight_downloads
		SET status = 'succeeded', stage = 'completed', message = $3, lease_expires_at = NULL, finished_at = now(), updated_at = now()
		WHERE id = $1 AND node_id = $2 AND status = 'running'`, dlID, nodeID, truncateString(message, maxErrorRunes))
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return &Error{Kind: ErrConflict, Message: "权重下载任务已不属于当前节点"}
	}
	return nil
}

// FailWeightDownload marks a weight download job failed (or requeues if retryable).
func (s *Service) FailWeightDownload(ctx context.Context, dlID, nodeID int64, errMsg, errDetail string, retryable bool) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindWeightDownload)
	}
	var attempts int
	err := s.db.QueryRow(ctx, "SELECT attempts FROM prelabel_weight_downloads WHERE id = $1 AND node_id = $2 AND status = 'running'", dlID, nodeID).Scan(&attempts)
	if errors.Is(err, pgx.ErrNoRows) {
		return &Error{Kind: ErrConflict, Message: "权重下载任务已不属于当前节点"}
	}
	if err != nil {
		return err
	}
	if retryable && attempts < maxTaskAttempts {
		_, err := s.db.Exec(ctx, "UPDATE prelabel_weight_downloads SET status = 'queued', node_id = NULL, lease_expires_at = NULL, updated_at = now() WHERE id = $1", dlID)
		if err == nil && s.models != nil {
			s.models.NotifyTasks()
		}
		return err
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_weight_downloads
		SET status = 'failed', error = $2, error_detail = $3, lease_expires_at = NULL, finished_at = now(), updated_at = now()
		WHERE id = $1`, dlID, truncateString(errMsg, maxErrorRunes), truncateString(errDetail, maxErrorDetailRunes))
	return err
}
