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

	"github.com/icaruszezen/trainmaster/backend/internal/model"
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
			var req InvokeInput
			_ = json.Unmarshal(c.request, &req)
			var invWarehouseModel *StepWarehouseModel
			invModelURL := ""
			if c.model == ModelYOLO {
				mid := int64(intParam(req.Params, "model_id", 0))
				if mid <= 0 || s.models == nil {
					continue
				}
				m, merr := s.models.GetModel(ctx, mid)
				if merr != nil {
					continue
				}
				invWarehouseModel = &StepWarehouseModel{
					ID:          m.ID,
					FileName:    m.FileName,
					Task:        m.Task,
					YOLOVersion: m.YOLOVersion,
					SizeBytes:   m.SizeBytes,
					SHA256:      m.SHA256,
				}
				invModelURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/invocations/%d/model", c.id)
			}
			if _, err := tx.Exec(ctx, `UPDATE prelabel_invocations
				SET status = 'running', node_id = $2, attempts = attempts + 1,
					lease_expires_at = now() + $3::interval, started_at = coalesce(started_at, now())
				WHERE id = $1`, c.id, nodeID, fmt.Sprintf("%d seconds", leaseSec())); err != nil {
				return err
			}
			dev := strings.TrimSpace(c.targetDevice)
			if dev == "" {
				dev = strings.TrimSpace(req.Device)
			}
			t := &InvokeTask{
				Kind:           TaskKindInvoke,
				ID:             c.id,
				Model:          c.model,
				Device:         dev,
				Params:         req.Params,
				ImageB64:       req.ImageB64,
				ReferenceB64:   req.ReferenceB64,
				Boxes:          req.Boxes,
				Points:         req.Points,
				WarehouseModel: invWarehouseModel,
				ModelURL:       invModelURL,
				WeightsURL:     fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", c.model),
				LeaseSeconds:   leaseSec(),
				CompleteURL:    fmt.Sprintf("/api/v1/compute/agent/prelabel/invocations/%d/complete", c.id),
				FailURL:        fmt.Sprintf("/api/v1/compute/agent/prelabel/invocations/%d/fail", c.id),
			}
			if req.DatasetID > 0 && req.ImageID > 0 {
				t.ImageURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", req.DatasetID, req.ImageID)
				var rel string
				if tx.QueryRow(ctx, "SELECT rel_path FROM dataset_images WHERE id = $1 AND dataset_id = $2", req.ImageID, req.DatasetID).Scan(&rel) == nil && rel != "" {
					t.RelPath = rel
					t.FileName = filepath.Base(rel)
				}
			}
			if req.ReferenceB64 == "" && req.ReferenceImageID > 0 {
				var refDS int64
				if tx.QueryRow(ctx, "SELECT dataset_id FROM dataset_images WHERE id = $1", req.ReferenceImageID).Scan(&refDS) == nil && refDS > 0 {
					t.ReferenceURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", refDS, req.ReferenceImageID)
				}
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
		rows, err := tx.Query(ctx, `SELECT id, current_step_index, pipeline, target_node_id, target_device, service_bindings, calibration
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
			calibration     *CalibrationInfo
		}
		var list []cand
		for rows.Next() {
			var c cand
			if scanErr := rows.Scan(&c.id, &c.idx, &c.steps, &c.targetNodeID, &c.targetDevice, &c.serviceBindings, &c.calibration); scanErr == nil {
				list = append(list, c)
			}
		}
		rows.Close()

		for _, c := range list {
			if c.idx < 0 || c.idx >= len(c.steps) {
				continue
			}
			st := c.steps[c.idx]
			if st.Disabled {
				continue
			}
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

			// Resolve optional warehouse YOLO model metadata before claiming.
			var stepWarehouseModel *StepWarehouseModel
			stepModelURL := ""
			if st.Model == ModelYOLO {
				mid := int64(intParam(st.Params, "model_id", 0))
				if mid <= 0 || s.models == nil {
					continue
				}
				m, merr := s.models.GetModel(ctx, mid)
				if merr != nil {
					continue
				}
				stepWarehouseModel = &StepWarehouseModel{
					ID:          m.ID,
					FileName:    m.FileName,
					Task:        m.Task,
					YOLOVersion: m.YOLOVersion,
					SizeBytes:   m.SizeBytes,
					SHA256:      m.SHA256,
				}
				stepModelURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/model", c.id, c.idx)
			}

			var targetTotal, remaining int
			if err := tx.QueryRow(ctx, `SELECT count(*), count(*) FILTER (WHERE last_step_index < $2)
				FROM prelabel_job_images WHERE job_id = $1 AND role = 'target'`, c.id, c.idx).Scan(&targetTotal, &remaining); err != nil {
				return err
			}

			// Load OK sample images for anomaly models and OpenCV nodes (for reference/differencing or OK sync preprocessing).
			okImgs := []StepTaskImage{}
			spec, hasSpec := FindModelSpec(st.Model)
			if (hasSpec && spec.NeedsOKSamples) || st.Model == ModelOpenCV || st.ProcessOKSamples {
				okRows, err := tx.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, file_name, role, width, height, domain_group
					FROM prelabel_job_images WHERE job_id = $1 AND role <> 'target' ORDER BY position`, c.id)
				if err != nil {
					return err
				}
				for okRows.Next() {
					var ti StepTaskImage
					if okRows.Scan(&ti.ID, &ti.DatasetID, &ti.ImageID, &ti.RelPath, &ti.FileName, &ti.Role, &ti.Width, &ti.Height, &ti.DomainGroup) == nil {
						ti.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", ti.DatasetID, ti.ImageID)
						if st.OKSamplesSourceStep != nil && *st.OKSamplesSourceStep >= 0 {
							fname := stepOKImageFileName(*st.OKSamplesSourceStep, ti.ID)
							if _, statErr := os.Stat(filepath.Join(s.jobDir(c.id), "step_ok_images", fname)); statErr == nil {
								ti.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/step-ok-images/%s", c.id, fname)
							}
						}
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
				Kind:             TaskKindStep,
				ID:               c.id,
				StepIndex:        c.idx,
				Model:            st.Model,
				Device:           dev,
				Params:           st.Params,
				Calibration:      c.calibration,
				WarehouseModel:   stepWarehouseModel,
				ModelURL:         stepModelURL,
				LeaseSeconds:     leaseSec(),
				OKImages:         okImgs,
				ProcessOKSamples: st.Model == ModelOpenCV && st.ProcessOKSamples,
				TargetCount:      targetTotal,
				Remaining:        remaining,
				ImagesURL:        fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/images", c.id, c.idx),
				WeightsURL:       fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", st.Model),
				ProgressURL:      fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/progress", c.id, c.idx),
				ResultsURL:       fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/results", c.id, c.idx),
				CompleteURL:      fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/complete", c.id, c.idx),
				FailURL:          fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/fail", c.id, c.idx),
			}
			if task.ProcessOKSamples {
				task.OKResultsURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/steps/%d/ok-results", c.id, c.idx)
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

func stepOKImageFileName(stepIdx int, jobImgID int64) string {
	return fmt.Sprintf("step_%d_ok_%d.png", stepIdx, jobImgID)
}

func stepOutputImageFileName(stepIdx int, jobImgID int64) string {
	return fmt.Sprintf("img_%d_step_%d.png", jobImgID, stepIdx)
}

func extractStepOutputImage(stepOuts map[string]json.RawMessage, srcStep int) string {
	if srcStep < 0 || len(stepOuts) == 0 {
		return ""
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return ""
	}
	var snap struct {
		OutputImagePath string `json:"output_image_path"`
	}
	if json.Unmarshal(raw, &snap) == nil {
		return strings.TrimSpace(snap.OutputImagePath)
	}
	return ""
}

func extractStepDomainSubgroup(stepOuts map[string]json.RawMessage, srcStep int) string {
	if srcStep < 0 || len(stepOuts) == 0 {
		return ""
	}
	if v, ok := extractConditionValue(stepOuts, nil, srcStep, "domain_subgroup"); ok {
		if s := strings.TrimSpace(fmt.Sprint(v)); s != "" && s != "<nil>" {
			return s
		}
	}
	if v, ok := extractConditionValue(stepOuts, nil, srcStep, "is_multipart"); ok {
		if b, okB := toBoolValue(v); okB && b {
			return "multipart"
		}
	}
	return ""
}

func extractStepCumulativeTransform(stepOuts map[string]json.RawMessage, srcStep int) *CoordTransform {
	if srcStep < 0 || len(stepOuts) == 0 {
		return nil
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return nil
	}
	var snap struct {
		Cumulative *CoordTransform `json:"cumulative_coord_transform"`
		Direct     *CoordTransform `json:"coord_transform"`
	}
	if json.Unmarshal(raw, &snap) == nil {
		if snap.Cumulative != nil {
			return snap.Cumulative.Clone()
		}
		if snap.Direct != nil {
			return snap.Direct.Clone()
		}
	}
	return nil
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

// OpenInvokeModel opens the warehouse YOLO .pt file bound to a ModelYOLO single-image invocation.
func (s *Service) OpenInvokeModel(ctx context.Context, invID, nodeID int64) (*model.File, error) {
	if s.models == nil {
		return nil, &Error{Kind: ErrConflict, Message: "模型仓库服务不可用"}
	}
	var modelKey string
	var reqRaw json.RawMessage
	var assignedNode *int64
	var status string
	err := s.db.QueryRow(ctx, `SELECT model, request, node_id, status FROM prelabel_invocations WHERE id = $1`, invID).
		Scan(&modelKey, &reqRaw, &assignedNode, &status)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, &Error{Kind: ErrNotFound, Message: "单图调用记录不存在"}
	}
	if err != nil {
		return nil, err
	}
	if status != StatusRunning || assignedNode == nil || *assignedNode != nodeID {
		return nil, &Error{Kind: ErrConflict, Message: "当前节点未持有该单图调用任务的执行租约"}
	}
	if modelKey != ModelYOLO {
		return nil, &Error{Kind: ErrBadRequest, Message: "当前单图调用不是 YOLO 仓库模型任务"}
	}
	var req InvokeInput
	_ = json.Unmarshal(reqRaw, &req)
	mid := int64(intParam(req.Params, "model_id", 0))
	if mid <= 0 {
		return nil, &Error{Kind: ErrBadRequest, Message: "YOLO 单图调用未绑定仓库模型 ID"}
	}
	_, _ = s.db.Exec(ctx, `UPDATE prelabel_invocations SET lease_expires_at = now() + $2::interval WHERE id = $1`,
		invID, fmt.Sprintf("%d seconds", leaseSec()))
	return s.models.OpenModelFile(ctx, mid)
}

// OpenStepModel opens the warehouse YOLO .pt file bound to a ModelYOLO prelabel step.
func (s *Service) OpenStepModel(ctx context.Context, jobID int64, stepIdx int, nodeID int64) (*model.File, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, "downloading_model"); err != nil {
		return nil, err
	}
	if s.models == nil {
		return nil, &Error{Kind: ErrConflict, Message: "模型仓库服务不可用"}
	}
	var steps []PipelineStep
	if err := s.db.QueryRow(ctx, `SELECT pipeline FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&steps); err != nil {
		return nil, err
	}
	if stepIdx < 0 || stepIdx >= len(steps) || steps[stepIdx].Model != ModelYOLO {
		return nil, &Error{Kind: ErrBadRequest, Message: "当前步骤不是 YOLO 仓库模型步骤"}
	}
	mid := int64(intParam(steps[stepIdx].Params, "model_id", 0))
	if mid <= 0 {
		return nil, &Error{Kind: ErrBadRequest, Message: "YOLO 步骤未绑定仓库模型 ID"}
	}
	return s.models.OpenModelFile(ctx, mid)
}

// ListStepImages returns the next page of target images not yet processed for stepIdx.
func (s *Service) ListStepImages(ctx context.Context, jobID int64, stepIdx int, nodeID int64, afterID int64, limit int) (StepTaskImagesPage, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, ""); err != nil {
		return StepTaskImagesPage{}, err
	}
	if limit <= 0 || limit > 500 {
		limit = 200
	}
	var steps []PipelineStep
	_ = s.db.QueryRow(ctx, `SELECT pipeline FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&steps)
	var curStep PipelineStep
	if stepIdx >= 0 && stepIdx < len(steps) {
		curStep = steps[stepIdx]
	}
	if afterID <= 0 && len(curStep.RouteGuards) > 0 {
		if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, curStep); err != nil {
			return StepTaskImagesPage{}, err
		}
	}

	var remaining int
	if err := s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2`, jobID, stepIdx).Scan(&remaining); err != nil {
		return StepTaskImagesPage{}, err
	}
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, file_name, role, width, height, boxes, step_outputs, raw_heatmap_path, domain_group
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
		var rawHeatmapPath string
		if err := rows.Scan(&it.ID, &it.DatasetID, &it.ImageID, &it.RelPath, &it.FileName, &it.Role, &it.Width, &it.Height, &it.Boxes, &stepOuts, &rawHeatmapPath, &it.DomainGroup); err != nil {
			return StepTaskImagesPage{}, err
		}
		// Select boxes from explicit DAG BoxesSourceStep when configured, else fall back to canonical job_images.boxes.
		srcBoxes := it.Boxes
		if curStep.BoxesSourceStep != nil && *curStep.BoxesSourceStep >= 0 {
			if bs, ok := extractStepBoxes(stepOuts, *curStep.BoxesSourceStep); ok {
				srcBoxes = bs
			} else {
				srcBoxes = []Box{}
			}
		}
		// Keep only non-rejected boxes as inputs to downstream step.
		active := make([]Box, 0, len(srcBoxes))
		for _, b := range srcBoxes {
			if !b.Rejected {
				active = append(active, b)
			}
		}
		it.Boxes = active
		if curStep.PointsSourceStep != nil && *curStep.PointsSourceStep >= 0 {
			it.Points = extractStepPoints(stepOuts, *curStep.PointsSourceStep)
		} else if stepIdx > 0 && len(stepOuts) > 0 {
			it.Points = extractStepPoints(stepOuts, stepIdx-1)
		}
		it.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", it.DatasetID, it.ImageID)

		// Route intermediate OpenCV processed image & forward-map canonical original-space boxes/points into that step's coordinate frame.
		// Only apply activeTF when the upstream step image actually exists on disk; otherwise the node receives the original image.
		if curStep.ImageSourceStep != nil && *curStep.ImageSourceStep >= 0 {
			usedStepImg := false
			if outFile := extractStepOutputImage(stepOuts, *curStep.ImageSourceStep); outFile != "" {
				if fi, statErr := os.Stat(filepath.Join(s.jobDir(jobID), "step_images", outFile)); statErr == nil && fi.Mode().IsRegular() {
					it.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/step-images/%s", jobID, outFile)
					usedStepImg = true
				}
			}
			if usedStepImg {
				if activeTF := extractStepCumulativeTransform(stepOuts, *curStep.ImageSourceStep); !activeTF.IsIdentity() {
					mappedBoxes := make([]Box, 0, len(it.Boxes))
					for _, b := range it.Boxes {
						if mb, ok := ForwardMapBox(b, activeTF); ok {
							mappedBoxes = append(mappedBoxes, mb)
						}
					}
					it.Boxes = mappedBoxes
					it.Points = ForwardMapPoints(it.Points, activeTF)
					if curStep.Model == ModelOpenCV {
						it.InputCoordTransform = activeTF
					}
				}
			}
			// Isolate geometry/multi-part outliers flagged by upstream OpenCV preprocessing
			// (e.g. scalars.domain_subgroup="multipart" or scalars.is_multipart=true) so they
			// never contaminate single-part anomaly calibration or MuSc batches.
			if curStep.Model == ModelDINOv2 || curStep.Model == ModelDINOv3 || curStep.Model == ModelAnomalib || curStep.Model == ModelMuSc {
				if sub := extractStepDomainSubgroup(stepOuts, *curStep.ImageSourceStep); sub != "" {
					suffix := "__" + sub
					if it.DomainGroup == "" {
						it.DomainGroup = sub
					} else if !strings.HasSuffix(it.DomainGroup, suffix) {
						it.DomainGroup += suffix
					}
				}
			}
		}

		// Provide upstream masks & raw float32 heatmap to OpenCV nodes when available.
		if curStep.Model == ModelOpenCV {
			hmPath := rawHeatmapPath
			if curStep.HeatmapSourceStep != nil && *curStep.HeatmapSourceStep >= 0 {
				if stepHM := extractStepRawHeatmap(stepOuts, *curStep.HeatmapSourceStep); stepHM != "" {
					hmPath = stepHM
				}
			}
			if hmPath != "" {
				it.RawHeatmapURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/artifacts/raw_heatmaps/%s", jobID, hmPath)
			}
			maskBoxes := it.Boxes
			if curStep.MasksSourceStep != nil && *curStep.MasksSourceStep >= 0 {
				if mbs, ok := extractStepBoxes(stepOuts, *curStep.MasksSourceStep); ok {
					maskBoxes = mbs
				}
			}
			hasMasks := false
			for _, b := range maskBoxes {
				if b.MaskPath != "" {
					hasMasks = true
					break
				}
			}
			if hasMasks {
				murls := make([]string, len(maskBoxes))
				for bi, b := range maskBoxes {
					if b.MaskPath != "" {
						murls[bi] = fmt.Sprintf("/api/v1/compute/agent/prelabel/jobs/%d/artifacts/masks/%s", jobID, b.MaskPath)
					}
				}
				it.MaskURLs = murls
			}
		}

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

// SubmitStepOKResults persists preprocessed OK sample PNGs emitted by an OpenCV step
// so downstream anomaly models bound to opencv.ok_samples consume the exact same preprocessing.
func (s *Service) SubmitStepOKResults(ctx context.Context, jobID int64, stepIdx int, nodeID int64, items []StepOKResultItem) (StepResultsReceipt, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, "preprocessing_ok"); err != nil {
		return StepResultsReceipt{}, err
	}
	okDir := filepath.Join(s.jobDir(jobID), "step_ok_images")
	if err := os.MkdirAll(okDir, 0o755); err != nil {
		return StepResultsReceipt{}, err
	}
	accepted := 0
	for _, it := range items {
		if !it.OK || it.OutputImageB64 == "" || it.ID <= 0 {
			continue
		}
		raw, err := base64.StdEncoding.DecodeString(it.OutputImageB64)
		if err != nil || len(raw) == 0 {
			continue
		}
		fname := stepOKImageFileName(stepIdx, it.ID)
		if err := os.WriteFile(filepath.Join(okDir, fname), raw, 0o644); err == nil {
			accepted++
		}
	}
	return StepResultsReceipt{LeaseSeconds: leaseSec(), Accepted: accepted}, nil
}

// SubmitStepResults persists a batch of per-image step results, saving mask PNGs, heatmaps,
// optional OpenCV intermediate images, and automatically inverse-mapping transformed coordinates back to original image space.
func (s *Service) SubmitStepResults(ctx context.Context, jobID int64, stepIdx int, nodeID int64, items []StepResultItem) (StepResultsReceipt, error) {
	if err := s.renewStepLease(ctx, jobID, stepIdx, nodeID, "inferring"); err != nil {
		return StepResultsReceipt{}, err
	}
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return StepResultsReceipt{}, err
	}
	var curStep PipelineStep
	modelKey := ""
	if stepIdx >= 0 && stepIdx < len(j.Pipeline) {
		curStep = j.Pipeline[stepIdx]
		modelKey = curStep.Model
	}
	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	heatmapsDir := filepath.Join(s.jobDir(jobID), "heatmaps")
	stepImagesDir := filepath.Join(s.jobDir(jobID), "step_images")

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

		// Inspect existing step_outputs, boxes & original image dimensions for coordinate transform composition / inverse mapping.
		var existingStepOuts map[string]json.RawMessage
		var existingBoxes []Box
		var imgDSID, imgID int64
		var origWPtr, origHPtr *int
		_ = s.db.QueryRow(ctx, `SELECT dataset_id, image_id, width, height, boxes, step_outputs FROM prelabel_job_images WHERE id = $1 AND job_id = $2`,
			it.ID, jobID).Scan(&imgDSID, &imgID, &origWPtr, &origHPtr, &existingBoxes, &existingStepOuts)

		var inputTF *CoordTransform
		if curStep.ImageSourceStep != nil && *curStep.ImageSourceStep >= 0 {
			if outFile := extractStepOutputImage(existingStepOuts, *curStep.ImageSourceStep); outFile != "" {
				if fi, statErr := os.Stat(filepath.Join(stepImagesDir, outFile)); statErr == nil && fi.Mode().IsRegular() {
					inputTF = extractStepCumulativeTransform(existingStepOuts, *curStep.ImageSourceStep)
				}
			}
		}
		var outTF *CoordTransform
		if modelKey == ModelOpenCV && it.CoordTransform != nil {
			outTF = ComposeCoordTransforms(inputTF, it.CoordTransform)
		} else {
			outTF = inputTF
		}
		if outTF != nil && !outTF.IsIdentity() {
			if outTF.SrcSize[0] <= 0 {
				if origWPtr != nil && *origWPtr > 0 {
					outTF.SrcSize[0] = *origWPtr
				} else if inputTF == nil && it.OrigWidth > 0 {
					outTF.SrcSize[0] = it.OrigWidth
				}
			}
			if outTF.SrcSize[1] <= 0 {
				if origHPtr != nil && *origHPtr > 0 {
					outTF.SrcSize[1] = *origHPtr
				} else if inputTF == nil && it.OrigHeight > 0 {
					outTF.SrcSize[1] = it.OrigHeight
				}
			}
		}
		needsInverseWarp := outTF != nil && !outTF.IsIdentity()

		// Save optional OpenCV intermediate output image PNG.
		outputImgRel := ""
		if it.OutputImageB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(it.OutputImageB64); derr == nil && len(raw) > 0 {
				if os.MkdirAll(stepImagesDir, 0o755) == nil {
					fname := stepOutputImageFileName(stepIdx, it.ID)
					if os.WriteFile(filepath.Join(stepImagesDir, fname), raw, 0o644) == nil {
						outputImgRel = fname
					}
				}
			}
		}

		// Save optional heatmap PNG (inverse-warped back to original image space when needed).
		heatmapRel := ""
		if it.HeatmapB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(it.HeatmapB64); derr == nil && len(raw) > 0 {
				if needsInverseWarp {
					var origImg image.Image
					if origBytes, oerr := s.readDatasetImageBytes(ctx, imgDSID, imgID); oerr == nil {
						origImg, _ = decodeImageBytes(origBytes)
						if origImg != nil && (outTF.SrcSize[0] <= 0 || outTF.SrcSize[1] <= 0) {
							b := origImg.Bounds()
							outTF.SrcSize = [2]int{b.Dx(), b.Dy()}
						}
					}
					if warped, werr := InverseWarpHeatmapPNG(raw, origImg, outTF); werr == nil && len(warped) > 0 {
						raw = warped
					} else {
						raw = nil
					}
				}
				if len(raw) > 0 && os.MkdirAll(heatmapsDir, 0o755) == nil {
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
				if needsInverseWarp {
					if warped, werr := InverseWarpRawHeatmap(raw, outTF); werr == nil && len(warped) > 0 {
						raw = warped
					} else {
						raw = nil
					}
				}
				if len(raw) > 0 {
					rawHeatmapRel = s.saveRawHeatmap(jobID, it.ID, stepIdx, raw)
				}
			}
		}

		// Save optional pixel masks aligned with Boxes & inverse-map boxes/masks/points back to original image coordinates.
		var boxes []Box
		var finalBoxes []Box
		if modelKey == ModelOpenCV && it.BoxesPassthrough {
			// Pure preprocessing/passthrough OpenCV step did not modify boxes: preserve canonical original-space DB boxes
			// (including rejected boxes, mask paths, RLEs, and VLM verdicts) without double-inverting or losing metadata.
			finalBoxes = existingBoxes
			if finalBoxes == nil {
				finalBoxes = []Box{}
			}
			boxes = make([]Box, 0, len(finalBoxes))
			for _, eb := range finalBoxes {
				if !eb.Rejected {
					boxes = append(boxes, eb)
				}
			}
		} else {
			rawBoxes := it.Boxes
			if rawBoxes == nil {
				rawBoxes = []Box{}
			}
			boxes = make([]Box, 0, len(rawBoxes))
			for bi, b := range rawBoxes {
				if b.SourceModel == "" {
					b.SourceModel = modelKey
				}
				b.Sources = mergeBoxSources(b.Sources, modelKey)

				if needsInverseWarp {
					mappedBox, ok := InverseMapBox(b, outTF)
					if !ok {
						continue
					}
					b = mappedBox
				}

				maskSaved := false
				if bi < len(it.MasksB64) && it.MasksB64[bi] != "" {
					if raw, derr := base64.StdEncoding.DecodeString(it.MasksB64[bi]); derr == nil && len(raw) > 0 {
						writeMask := true
						if needsInverseWarp {
							if warpedPNG, newRLE, newArea, tightBB, wok := InverseWarpMaskPNG(raw, outTF); wok && len(warpedPNG) > 0 {
								raw = warpedPNG
								b.MaskRLE = newRLE
								b.MaskArea = newArea
								b.X1, b.Y1, b.X2, b.Y2 = tightBB[0], tightBB[1], tightBB[2], tightBB[3]
							} else {
								writeMask = false
							}
						}
						if writeMask && os.MkdirAll(masksDir, 0o755) == nil {
							fname := fmt.Sprintf("img_%d_step_%d_box_%d.png", it.ID, stepIdx, len(boxes))
							if os.WriteFile(filepath.Join(masksDir, fname), raw, 0o644) == nil {
								b.MaskPath = fname
								maskSaved = true
							}
						}
					}
				}
				if needsInverseWarp && !maskSaved {
					// Never keep transformed-space RLE/mask metadata when the mask could not be inverse-warped.
					b.MaskRLE = nil
					b.MaskArea = 0
					b.MaskPath = ""
				}
				boxes = append(boxes, b)
			}

			// If this step is a downstream segmenter (SAM 2.1 / SAM 3), preserve previously rejected VLM boxes alongside newly segmented boxes.
			finalBoxes = boxes
			if modelKey == ModelSAM3 || modelKey == ModelSAM2 {
				for _, pb := range existingBoxes {
					if pb.Rejected {
						finalBoxes = append(finalBoxes, pb)
					}
				}
			}
		}

		points := it.Points
		if needsInverseWarp && len(points) > 0 {
			points = InverseMapPoints(points, outTF)
		}

		maxConf := 0.0
		if it.MaxScore != nil {
			maxConf = *it.MaxScore
		}
		for _, b := range boxes {
			if !b.Rejected && b.Score > maxConf {
				maxConf = b.Score
			}
		}
		stepSnapMap := map[string]any{
			"model":     modelKey,
			"boxes":     boxes,
			"box_count": len(boxes),
			"max_score": it.MaxScore,
			"max_conf":  maxConf,
		}
		if dg := strings.TrimSpace(it.DomainGroup); dg != "" {
			stepSnapMap["domain_group"] = dg
		}
		if len(points) > 0 {
			stepSnapMap["points"] = points
		}
		if it.Aligned {
			stepSnapMap["aligned"] = true
		}
		if heatmapRel != "" {
			stepSnapMap["heatmap_path"] = heatmapRel
		}
		if rawHeatmapRel != "" {
			stepSnapMap["raw_heatmap_path"] = rawHeatmapRel
		}
		if outputImgRel != "" {
			stepSnapMap["output_image_path"] = outputImgRel
		}
		if it.CoordTransform != nil {
			stepSnapMap["coord_transform"] = it.CoordTransform
		}
		if outTF != nil && !outTF.IsIdentity() {
			stepSnapMap["cumulative_coord_transform"] = outTF
		}
		if len(it.Scalars) > 0 {
			stepSnapMap["scalars"] = it.Scalars
		}
		if strings.TrimSpace(it.Logs) != "" {
			stepSnapMap["logs"] = truncateString(it.Logs, 4096)
		}
		stepSnap, _ := json.Marshal(stepSnapMap)

		// Only populate DB width/height from original unwarped dimensions.
		storeW, storeH := it.Width, it.Height
		if inputTF == nil && it.OrigWidth > 0 && it.OrigHeight > 0 {
			storeW, storeH = it.OrigWidth, it.OrigHeight
		} else if needsInverseWarp {
			if outTF != nil && outTF.SrcSize[0] > 0 && outTF.SrcSize[1] > 0 {
				storeW, storeH = outTF.SrcSize[0], outTF.SrcSize[1]
			} else {
				storeW, storeH = 0, 0
			}
		} else if inputTF != nil || (modelKey == ModelOpenCV && outputImgRel != "") {
			storeW, storeH = 0, 0
		}
		// DomainGroup step preserves any existing boxes without overwriting them.
		if modelKey == ModelDomainGroup && len(boxes) == 0 && len(existingBoxes) > 0 {
			finalBoxes = existingBoxes
		}
		domainGroup := strings.TrimSpace(it.DomainGroup)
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
				domain_group = CASE WHEN $14 <> '' THEN $14 ELSE domain_group END,
				updated_at = now()
			WHERE id = $1 AND job_id = $13 AND last_step_index < $2`,
			it.ID, stepIdx, finalBoxes, strconv.Itoa(stepIdx), stepSnap, heatmapRel, rawHeatmapRel,
			it.NearestOKDatasetID, it.NearestOKImageID, it.NearestOKScore, storeW, storeH, jobID, domainGroup)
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
