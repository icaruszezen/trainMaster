package prelabel

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func (s *Service) jobDir(jobID int64) string {
	return filepath.Join(s.storage.Dir(storage.Prelabel), "jobs", fmt.Sprintf("job-%d", jobID))
}

func normalizePipeline(steps []PipelineStep) ([]PipelineStep, error) {
	if len(steps) == 0 {
		return nil, &Error{Kind: ErrInvalid, Message: "请至少配置一个模型步骤"}
	}
	if len(steps) > maxPipelineSteps {
		return nil, newError(ErrInvalid, "单个预标注流程最多包含 %d 个步骤", maxPipelineSteps)
	}
	out := make([]PipelineStep, len(steps))
	for i, st := range steps {
		if !ValidModelKey(st.Model) {
			return nil, newError(ErrInvalid, "步骤 %d 包含未知模型：%s", i+1, st.Model)
		}
		params := map[string]any{}
		if spec, ok := FindModelSpec(st.Model); ok {
			for k, v := range spec.DefaultParams {
				params[k] = v
			}
		}
		for k, v := range st.Params {
			params[k] = v
		}
		dev := strings.TrimSpace(st.Device)
		if dev != "" {
			norm, err := normalizeServeDevice(dev)
			if err != nil {
				return nil, err
			}
			dev = norm
		}
		var svcID *int64
		if st.ServiceID != nil && *st.ServiceID > 0 {
			v := *st.ServiceID
			svcID = &v
		}
		var nodeID *int64
		if st.NodeID != nil && *st.NodeID > 0 {
			v := *st.NodeID
			nodeID = &v
		}
		out[i] = PipelineStep{
			StepIndex: i,
			Model:     st.Model,
			Params:    params,
			ServiceID: svcID,
			NodeID:    nodeID,
			Device:    dev,
		}
	}
	return out, nil
}

func normalizeInputBoxSource(in InputBoxSource, firstModel string) (InputBoxSource, error) {
	return normalizeInputBoxSourceForStep(in, PipelineStep{Model: firstModel})
}

func normalizeInputBoxSourceForStep(in InputBoxSource, firstStep PipelineStep) (InputBoxSource, error) {
	kind := strings.TrimSpace(in.Kind)
	if kind == "" {
		kind = BoxSourceNone
	}
	switch kind {
	case BoxSourceNone, BoxSourceDatasetBase, BoxSourceDatasetVersion, BoxSourceReview:
	default:
		return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "已有框来源只能是 none、dataset_base、dataset_version 或 review"}
	}
	if StepRequiresInputBoxes(firstStep.Model, firstStep.Params) && kind == BoxSourceNone {
		switch firstStep.Model {
		case ModelSAM3:
			return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "SAM 3 在框提示模式下单独运行时，必须指定已有候选框来源（或将 prompt_mode 切换为 text 使用概念文本直接分割）"}
		case ModelYOLOE26:
			return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "YOLOE-26 在视觉范例（visual）模式下单独运行时，必须指定已有候选框来源（或提供 exemplar_boxes 参数）"}
		default:
			return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "单独运行 SAM 2.1 时，必须指定已有候选框来源（数据集基础标注、审图版本或已有审图任务）"}
		}
	}
	if kind == BoxSourceReview && in.ReviewID <= 0 {
		return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "请选择一个已有的审图任务作为候选框来源"}
	}
	if kind == BoxSourceDatasetVersion && len(in.VersionIDs) == 0 {
		return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "请至少选择一个数据集的审图版本作为候选框来源"}
	}
	out := InputBoxSource{Kind: kind, ReviewID: in.ReviewID}
	if len(in.VersionIDs) > 0 {
		out.VersionIDs = in.VersionIDs
	}
	return out, nil
}

// CreateJob validates datasets, OK positive samples, pipeline, and optional initial
// box sources, persists the job, and kicks off step 0 (Go VLM or GPU trainer queue).
func (s *Service) CreateJob(ctx context.Context, in CreateJobInput) (Job, error) {
	steps, err := normalizePipeline(in.Pipeline)
	if err != nil {
		return Job{}, err
	}
	boxSrc, err := normalizeInputBoxSourceForStep(in.InputBoxSource, steps[0])
	if err != nil {
		return Job{}, err
	}

	// Validate VLM config upfront if pipeline uses VLM so bad credentials fail fast.
	for _, st := range steps {
		if st.Model == ModelVLM {
			if _, err := s.resolveVLMConfig(ctx, st.Params); err != nil {
				return Job{}, err
			}
		}
	}

	// Deduplicate dataset IDs keeping order.
	datasetIDs := make([]int64, 0, len(in.DatasetIDs))
	for _, id := range in.DatasetIDs {
		if id <= 0 {
			return Job{}, &Error{Kind: ErrInvalid, Message: "数据集 ID 无效"}
		}
		if !slices.Contains(datasetIDs, id) {
			datasetIDs = append(datasetIDs, id)
		}
	}
	if len(datasetIDs) == 0 {
		return Job{}, &Error{Kind: ErrInvalid, Message: "请至少选择一个数据集"}
	}
	if len(datasetIDs) > maxDatasetsPerJob {
		return Job{}, newError(ErrInvalid, "单个预标注任务最多选择 %d 个数据集", maxDatasetsPerJob)
	}

	name := strings.TrimSpace(in.Name)
	if name == "" {
		names := make([]string, 0, len(steps))
		for _, st := range steps {
			names = append(names, st.Model)
		}
		name = fmt.Sprintf("预标注（%s）", strings.Join(names, "→"))
	}
	if utf8.RuneCountInString(name) > maxJobNameRunes {
		name = string([]rune(name)[:maxJobNameRunes])
	}
	desc := strings.TrimSpace(in.Description)
	if utf8.RuneCountInString(desc) > maxJobDescRunes {
		return Job{}, newError(ErrInvalid, "任务说明不能超过 %d 个字符", maxJobDescRunes)
	}

	// Optional project validation + inherit project classes into step params if not already specified.
	var projectID *int64
	if in.ProjectID != nil && *in.ProjectID > 0 {
		if s.projects != nil {
			cl, err := s.projects.ListClasses(ctx, *in.ProjectID)
			if err != nil {
				if errors.Is(err, project.ErrNotFound) {
					return Job{}, &Error{Kind: ErrInvalid, Message: "所选项目不存在或已被删除"}
				}
				return Job{}, err
			}
			pid := *in.ProjectID
			projectID = &pid
			if len(cl.Classes) > 0 {
				classNames := make([]string, len(cl.Classes))
				for i, c := range cl.Classes {
					classNames[i] = c.Name
				}
				for i := range steps {
					if steps[i].Model == ModelVLM && len(strSliceParam(steps[i].Params, "allowed_labels")) == 0 {
						steps[i].Params["allowed_labels"] = classNames
					}
				}
			}
		}
	}

	// Build OK selection lookup.
	okDatasetSet := map[int64]bool{}
	for _, did := range in.OKDatasetIDs {
		okDatasetSet[did] = true
	}
	okImageSet := map[int64]bool{}
	for _, iid := range in.OKImageIDs {
		okImageSet[iid] = true
	}
	var refImageID int64
	if in.ReferenceImageID != nil && *in.ReferenceImageID > 0 {
		refImageID = *in.ReferenceImageID
		okImageSet[refImageID] = true
	}
	prefixByDataset := map[int64][]string{}
	for _, p := range in.OKPrefixes {
		pref := strings.TrimPrefix(strings.TrimSpace(p.Prefix), "/")
		if p.DatasetID > 0 && pref != "" {
			prefixByDataset[p.DatasetID] = append(prefixByDataset[p.DatasetID], pref)
		}
	}

	var targetNodeID *int64
	if in.TargetNodeID != nil && *in.TargetNodeID > 0 {
		id := *in.TargetNodeID
		targetNodeID = &id
	}
	targetDevice := ""
	if strings.TrimSpace(in.TargetDevice) != "" {
		norm, derr := normalizeServeDevice(in.TargetDevice)
		if derr != nil {
			return Job{}, derr
		}
		targetDevice = norm
	}

	serviceBindings := map[string]int64{}
	for k, sid := range in.ServiceBindings {
		if sid > 0 {
			serviceBindings[k] = sid
		}
	}
	preferSvc := in.PreferService == nil || *in.PreferService
	for i := range steps {
		st := &steps[i]
		if !IsLocalModel(st.Model) {
			continue
		}
		key := strconv.Itoa(i)
		var sid int64
		if st.ServiceID != nil && *st.ServiceID > 0 {
			sid = *st.ServiceID
		} else if bsid := serviceBindings[key]; bsid > 0 {
			sid = bsid
		}
		if sid > 0 {
			svc, err := s.GetService(ctx, sid)
			if err != nil {
				return Job{}, err
			}
			if svc.Model != st.Model {
				return Job{}, newError(ErrInvalid, "步骤 %d 所选常驻服务运行的是 %s，与步骤模型 %s 不匹配", i+1, svc.Model, st.Model)
			}
			if svc.Status != ServiceStatusRunning {
				return Job{}, newError(ErrConflict, "步骤 %d 所选常驻模型服务（%s）当前未处于运行态", i+1, svc.Name)
			}
			v := svc.ID
			st.ServiceID = &v
			serviceBindings[key] = svc.ID
		} else if preferSvc && st.NodeID == nil && st.Device == "" && targetNodeID == nil && targetDevice == "" {
			spec, _ := FindModelSpec(st.Model)
			// Auto-reuse running services for stateless single-image local models to eliminate cold-start latency.
			// Skip cross-image batch models (MuSc / SubspaceAD batch_zero_shot) which require trainer batch execution.
			if !spec.NeedsOKSamples && !StepUsesBatchMode(st.Model, st.Params) {
				if svc, _, err := s.findMatchingRunningService(ctx, st.Model, 0); err == nil && svc != nil {
					v := svc.ID
					st.ServiceID = &v
					serviceBindings[key] = svc.ID
				}
			}
		}
	}

	needsOK := false
	for _, st := range steps {
		if StepRequiresOKSamples(st.Model, st.Params) {
			// If explicitly bound to a running anomaly service that already has a memory bank loaded, OK samples are optional.
			if st.ServiceID != nil && *st.ServiceID > 0 {
				if svc, err := s.GetService(ctx, *st.ServiceID); err == nil && svc.MemoryBankSize > 0 {
					continue
				}
			}
			needsOK = true
			break
		}
	}

	// Preload initial boxes if first step uses existing box source.
	initialBoxesByImageID, err := s.loadInitialBoxes(ctx, datasetIDs, boxSrc)
	if err != nil {
		return Job{}, err
	}

	presetKey := strings.TrimSpace(in.PresetKey)
	if presetKey == "" {
		if len(steps) == 1 {
			presetKey = "single_model"
		} else {
			presetKey = "custom"
		}
	}

	var jobID int64
	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		// Verify datasets exist.
		rows, err := tx.Query(ctx, "SELECT id, name FROM datasets WHERE id = ANY($1) AND deleted_at IS NULL FOR KEY SHARE", datasetIDs)
		if err != nil {
			return err
		}
		dsNames := map[int64]string{}
		for rows.Next() {
			var did int64
			var dname string
			if err := rows.Scan(&did, &dname); err != nil {
				rows.Close()
				return err
			}
			dsNames[did] = dname
		}
		rows.Close()
		for _, did := range datasetIDs {
			if _, ok := dsNames[did]; !ok {
				return newError(ErrInvalid, "所选数据集 #%d 不存在或已被删除", did)
			}
		}

		// Load dataset images in canonical image order.
		type dsImg struct {
			id, datasetID int64
			relPath       string
			width, height *int
		}
		allImages := []dsImg{}
		for _, did := range datasetIDs {
			irows, err := tx.Query(ctx, `SELECT id, dataset_id, rel_path, width, height
				FROM dataset_images WHERE dataset_id = $1 ORDER BY `+dataset.ImageOrder, did)
			if err != nil {
				return err
			}
			for irows.Next() {
				var img dsImg
				if err := irows.Scan(&img.id, &img.datasetID, &img.relPath, &img.width, &img.height); err != nil {
					irows.Close()
					return err
				}
				allImages = append(allImages, img)
			}
			irows.Close()
		}
		if len(allImages) == 0 {
			return &Error{Kind: ErrInvalid, Message: "所选数据集中没有图片"}
		}
		if len(allImages) > maxImagesPerJob {
			return newError(ErrInvalid, "所选数据集共有 %d 张图片，单个预标注任务最多 %d 张", len(allImages), maxImagesPerJob)
		}

		// Classify each image as target, ok_sample, or ok_reference.
		var okCount, targetCount int
		var resolvedRefDatasetID, resolvedRefImageID *int64
		roles := make([]string, len(allImages))
		for i, img := range allImages {
			isOK := okDatasetSet[img.datasetID] || okImageSet[img.id]
			if !isOK {
				for _, pref := range prefixByDataset[img.datasetID] {
					if strings.HasPrefix(img.relPath, pref+"/") || img.relPath == pref {
						isOK = true
						break
					}
				}
			}
			if isOK {
				if refImageID > 0 && img.id == refImageID {
					roles[i] = RoleOKReference
					did, iid := img.datasetID, img.id
					resolvedRefDatasetID, resolvedRefImageID = &did, &iid
				} else {
					roles[i] = RoleOKSample
				}
				okCount++
			} else {
				roles[i] = RoleTarget
				targetCount++
			}
		}
		// Auto-pick the first OK sample as VLM reference if none explicitly starred.
		if resolvedRefImageID == nil && okCount > 0 {
			for i, img := range allImages {
				if roles[i] == RoleOKSample {
					roles[i] = RoleOKReference
					did, iid := img.datasetID, img.id
					resolvedRefDatasetID, resolvedRefImageID = &did, &iid
					break
				}
			}
		}

		if needsOK && okCount == 0 {
			return &Error{Kind: ErrInvalid, Message: "当前流程包含需要正常参考样本的异常检测模型（DINOv2 / Anomalib），请至少选择 1 张图片或整个数据集作为 OK 正样本"}
		}
		if targetCount == 0 {
			return &Error{Kind: ErrInvalid, Message: "所有选中的图片都被标记为了 OK 正样本，没有剩余的待预标注图片"}
		}

		stepSummaries := make([]StepSummary, len(steps))
		for i, st := range steps {
			stepSummaries[i] = StepSummary{StepIndex: i, Model: st.Model, Status: StatusQueued}
		}
		initSummary := JobSummary{Steps: stepSummaries, LabelCounts: map[string]int{}}

		var pipelineTemplateID *int64
		pipelineTemplateName := strings.TrimSpace(in.PipelineTemplateName)
		if utf8.RuneCountInString(pipelineTemplateName) > maxJobNameRunes {
			pipelineTemplateName = string([]rune(pipelineTemplateName)[:maxJobNameRunes])
		}
		if in.PipelineTemplateID != nil && *in.PipelineTemplateID > 0 {
			var tid int64
			var tname string
			err := tx.QueryRow(ctx, `SELECT id, name FROM ai_pipeline_templates WHERE id = $1 FOR KEY SHARE`, *in.PipelineTemplateID).Scan(&tid, &tname)
			if err == nil {
				pipelineTemplateID = &tid
				pipelineTemplateName = tname
			} else if !errors.Is(err, pgx.ErrNoRows) {
				return err
			}
		}

		if err := tx.QueryRow(ctx, `INSERT INTO prelabel_jobs (
				name, description, project_id, preset_key, pipeline_template_id, pipeline_template_name,
				input_box_source, pipeline,
				reference_dataset_id, reference_image_id, target_node_id, target_device, service_bindings,
				status, current_step_index, stage, progress_done, progress_total, summary
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, 'queued', 0, '', 0, $14, $15) RETURNING id`,
			name, desc, projectID, presetKey, pipelineTemplateID, pipelineTemplateName,
			boxSrc, steps,
			resolvedRefDatasetID, resolvedRefImageID, targetNodeID, targetDevice, serviceBindings,
			targetCount, initSummary).Scan(&jobID); err != nil {
			return err
		}

		dsRows := make([][]any, len(datasetIDs))
		for pos, did := range datasetIDs {
			dsRows[pos] = []any{jobID, did, pos, dsNames[did], okDatasetSet[did]}
		}
		if _, err := tx.CopyFrom(ctx, pgx.Identifier{"prelabel_job_datasets"},
			[]string{"job_id", "dataset_id", "position", "dataset_name", "ok_all"}, pgx.CopyFromRows(dsRows)); err != nil {
			return err
		}

		imgRows := make([][]any, 0, len(allImages))
		for pos, img := range allImages {
			initBoxes := []Box{}
			if roles[pos] == RoleTarget && len(initialBoxesByImageID[img.id]) > 0 {
				initBoxes = initialBoxesByImageID[img.id]
			}
			imgStatus := ImagePending
			if roles[pos] != RoleTarget {
				imgStatus = ImageDone
			}
			imgRows = append(imgRows, []any{
				jobID, img.datasetID, img.id, pos, img.relPath, path.Base(img.relPath),
				img.width, img.height, roles[pos], imgStatus, -1, "", initBoxes, map[string]any{},
			})
		}
		if _, err := tx.CopyFrom(ctx, pgx.Identifier{"prelabel_job_images"},
			[]string{
				"job_id", "dataset_id", "image_id", "position", "rel_path", "file_name",
				"width", "height", "role", "status", "last_step_index", "error", "boxes", "step_outputs",
			}, pgx.CopyFromRows(imgRows)); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return Job{}, err
	}

	s.dispatchStep(jobID, 0, steps, serviceBindings)

	return s.GetJob(ctx, jobID)
}

func (s *Service) loadInitialBoxes(ctx context.Context, datasetIDs []int64, src InputBoxSource) (map[int64][]Box, error) {
	out := map[int64][]Box{}
	switch src.Kind {
	case BoxSourceNone, "":
		return out, nil
	case BoxSourceReview:
		if s.reviews == nil {
			return out, nil
		}
		rmap, err := s.reviews.ReadReviewBoxes(ctx, src.ReviewID)
		if err != nil {
			return nil, &Error{Kind: ErrInvalid, Message: "无法读取所选审图任务的标注框：" + err.Error()}
		}
		for iid, objs := range rmap {
			boxes := make([]Box, 0, len(objs))
			for _, o := range objs {
				boxes = append(boxes, Box{
					X1: float64(o.Xmin), Y1: float64(o.Ymin), X2: float64(o.Xmax), Y2: float64(o.Ymax),
					Label: o.Name, Score: 1.0, SourceModel: "review",
				})
			}
			out[iid] = boxes
		}
		return out, nil
	case BoxSourceDatasetVersion:
		for _, did := range datasetIDs {
			vid := src.VersionIDs[did]
			if vid <= 0 {
				continue
			}
			rows, err := s.db.Query(ctx, `SELECT di.id, vi.objects
				FROM dataset_version_images vi
				JOIN dataset_versions dv ON dv.id = vi.version_id AND dv.dataset_id = $1 AND dv.status = 'ready' AND dv.deleted_at IS NULL
				JOIN dataset_images di ON di.dataset_id = dv.dataset_id AND di.rel_path = vi.rel_path
				WHERE vi.version_id = $2`, did, vid)
			if err != nil {
				return nil, err
			}
			for rows.Next() {
				var iid int64
				var objs []dataset.AnnotationObject
				if scanErr := rows.Scan(&iid, &objs); scanErr == nil {
					boxes := make([]Box, 0, len(objs))
					for _, o := range objs {
						boxes = append(boxes, Box{
							X1: float64(o.Xmin), Y1: float64(o.Ymin), X2: float64(o.Xmax), Y2: float64(o.Ymax),
							Label: o.Name, Score: 1.0, SourceModel: "dataset_version",
						})
					}
					out[iid] = boxes
				}
			}
			rows.Close()
		}
		return out, nil
	case BoxSourceDatasetBase:
		if s.datasets == nil {
			return out, nil
		}
		for _, did := range datasetIDs {
			rows, err := s.db.Query(ctx, "SELECT id FROM dataset_images WHERE dataset_id = $1 AND annotation_state = 'annotated'", did)
			if err != nil {
				return nil, err
			}
			var ids []int64
			for rows.Next() {
				var iid int64
				if rows.Scan(&iid) == nil {
					ids = append(ids, iid)
				}
			}
			rows.Close()
			for _, iid := range ids {
				detail, err := s.datasets.GetImage(ctx, did, iid)
				if err != nil || len(detail.Objects) == 0 {
					continue
				}
				boxes := make([]Box, 0, len(detail.Objects))
				for _, o := range detail.Objects {
					boxes = append(boxes, Box{
						X1: float64(o.Xmin), Y1: float64(o.Ymin), X2: float64(o.Xmax), Y2: float64(o.Ymax),
						Label: o.Name, Score: 1.0, SourceModel: "dataset_base",
					})
				}
				out[iid] = boxes
			}
		}
		return out, nil
	}
	return out, nil
}

const jobSelectSQL = `SELECT j.id, j.name, j.description, j.project_id, p.name, j.preset_key,
		j.pipeline_template_id, j.pipeline_template_name,
		j.input_box_source, j.pipeline, j.reference_dataset_id, j.reference_image_id,
		j.target_node_id, j.target_device, j.service_bindings,
		j.status, j.current_step_index, j.stage, j.progress_done, j.progress_total,
		j.node_id, n.name, j.attempts, j.error, j.error_detail, j.summary,
		j.generated_review_id, r.name, j.created_at, j.updated_at, j.started_at, j.finished_at
	FROM prelabel_jobs j
	LEFT JOIN projects p ON p.id = j.project_id AND p.deleted_at IS NULL
	LEFT JOIN compute_nodes n ON n.id = j.node_id
	LEFT JOIN reviews r ON r.id = j.generated_review_id`

func scanJob(row pgx.Row) (Job, error) {
	var j Job
	var projID *int64
	var projName *string
	var nodeID *int64
	var nodeName *string
	var revID *int64
	var revName *string
	err := row.Scan(&j.ID, &j.Name, &j.Description, &projID, &projName, &j.PresetKey,
		&j.PipelineTemplateID, &j.PipelineTemplateName,
		&j.InputBoxSource, &j.Pipeline, &j.ReferenceDatasetID, &j.ReferenceImageID,
		&j.TargetNodeID, &j.TargetDevice, &j.ServiceBindings,
		&j.Status, &j.CurrentStepIndex, &j.Stage, &j.ProgressDone, &j.ProgressTotal,
		&nodeID, &nodeName, &j.Attempts, &j.Error, &j.ErrorDetail, &j.Summary,
		&revID, &revName, &j.CreatedAt, &j.UpdatedAt, &j.StartedAt, &j.FinishedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return Job{}, &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
	}
	if err != nil {
		return Job{}, err
	}
	if projID != nil && projName != nil {
		j.Project = &ProjectRef{ID: *projID, Name: *projName}
	}
	if nodeID != nil {
		j.Node = &NodeRef{ID: *nodeID}
		if nodeName != nil {
			j.Node.Name = *nodeName
		}
	}
	if revID != nil && revName != nil {
		j.GeneratedReview = &ReviewRef{ID: *revID, Name: *revName}
	}
	if j.Pipeline == nil {
		j.Pipeline = []PipelineStep{}
	}
	if j.Summary.Steps == nil {
		j.Summary.Steps = []StepSummary{}
	}
	j.Datasets = []JobDataset{}
	j.CreatedAt, j.UpdatedAt = j.CreatedAt.UTC(), j.UpdatedAt.UTC()
	j.StartedAt, j.FinishedAt = utcPtr(j.StartedAt), utcPtr(j.FinishedAt)
	return j, nil
}

func (s *Service) fillJobs(ctx context.Context, jobs []Job) error {
	if len(jobs) == 0 {
		return nil
	}
	ids := make([]int64, len(jobs))
	index := make(map[int64]*Job, len(jobs))
	workers := 0
	if s.models != nil {
		workers = s.models.WorkersOnline(TaskKindStep)
	}
	for i := range jobs {
		ids[i] = jobs[i].ID
		index[jobs[i].ID] = &jobs[i]
		jobs[i].WorkersOnline = workers
	}

	// Datasets per job.
	rows, err := s.db.Query(ctx, `SELECT jd.job_id, jd.dataset_id, coalesce(d.name, jd.dataset_name), jd.ok_all
		FROM prelabel_job_datasets jd
		LEFT JOIN datasets d ON d.id = jd.dataset_id
		WHERE jd.job_id = ANY($1) ORDER BY jd.job_id, jd.position`, ids)
	if err != nil {
		return err
	}
	for rows.Next() {
		var jid int64
		var ds JobDataset
		if err := rows.Scan(&jid, &ds.ID, &ds.Name, &ds.OKAll); err != nil {
			rows.Close()
			return err
		}
		index[jid].Datasets = append(index[jid].Datasets, ds)
	}
	rows.Close()

	// Per-dataset image counts + aggregate job counts.
	crows, err := s.db.Query(ctx, `SELECT job_id, dataset_id,
			count(*) FILTER (WHERE role = 'target'),
			count(*) FILTER (WHERE role = 'target' AND status = 'done'),
			count(*) FILTER (WHERE role = 'target' AND status = 'failed'),
			count(*) FILTER (WHERE role <> 'target'),
			count(*) FILTER (WHERE role = 'target' AND EXISTS (
				SELECT 1 FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false
			)),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false
			)) FILTER (WHERE role = 'target'), 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = true
			)) FILTER (WHERE role = 'target'), 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce(b->>'mask_path', '') <> ''
			)) FILTER (WHERE role = 'target'), 0),
			count(*) FILTER (WHERE role = 'target' AND heatmap_path <> '')
		FROM prelabel_job_images
		WHERE job_id = ANY($1)
		GROUP BY job_id, dataset_id`, ids)
	if err != nil {
		return err
	}
	defer crows.Close()
	for crows.Next() {
		var jid, did int64
		var tTotal, tDone, tFail, okCnt, imgBoxes, accBoxes, rejBoxes, masks, heatmaps int
		if err := crows.Scan(&jid, &did, &tTotal, &tDone, &tFail, &okCnt, &imgBoxes, &accBoxes, &rejBoxes, &masks, &heatmaps); err != nil {
			return err
		}
		j := index[jid]
		j.Counts.TargetTotal += tTotal
		j.Counts.TargetDone += tDone
		j.Counts.TargetFailed += tFail
		j.Counts.OKSamples += okCnt
		j.Counts.ImagesWithBoxes += imgBoxes
		j.Counts.AcceptedBoxes += accBoxes
		j.Counts.RejectedBoxes += rejBoxes
		j.Counts.MaskCount += masks
		j.Counts.HeatmapCount += heatmaps
		for i := range j.Datasets {
			if j.Datasets[i].ID == did {
				j.Datasets[i].TargetCount = tTotal
				j.Datasets[i].OKCount = okCnt
			}
		}
	}
	return crows.Err()
}

// ListJobs returns pre-annotation jobs matching q, newest first.
func (s *Service) ListJobs(ctx context.Context, q ListJobsQuery) ([]Job, error) {
	where := "WHERE true"
	args := []any{}
	add := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	if q.Search != "" {
		p := add(q.Search)
		where += " AND (strpos(lower(j.name), lower(" + p + ")) > 0 OR strpos(lower(j.description), lower(" + p + ")) > 0)"
	}
	if q.Status != "" {
		switch q.Status {
		case StatusQueued, StatusRunning, StatusSucceeded, StatusFailed, StatusCanceled:
			where += " AND j.status = " + add(q.Status)
		default:
			return nil, &Error{Kind: ErrBadRequest, Message: "status 参数无效"}
		}
	}
	if q.ProjectID > 0 {
		where += " AND j.project_id = " + add(q.ProjectID)
	}
	if q.DatasetID > 0 {
		where += " AND EXISTS (SELECT 1 FROM prelabel_job_datasets jd WHERE jd.job_id = j.id AND jd.dataset_id = " + add(q.DatasetID) + ")"
	}
	rows, err := s.db.Query(ctx, jobSelectSQL+" "+where+" ORDER BY j.id DESC", args...)
	if err != nil {
		return nil, err
	}
	jobs, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (Job, error) { return scanJob(row) })
	if err != nil {
		return nil, err
	}
	if jobs == nil {
		jobs = []Job{}
	}
	if err := s.fillJobs(ctx, jobs); err != nil {
		return nil, err
	}
	return jobs, nil
}

// GetJob returns one pre-annotation job by ID.
func (s *Service) GetJob(ctx context.Context, id int64) (Job, error) {
	j, err := scanJob(s.db.QueryRow(ctx, jobSelectSQL+" WHERE j.id = $1", id))
	if err != nil {
		return Job{}, err
	}
	jobs := []Job{j}
	if err := s.fillJobs(ctx, jobs); err != nil {
		return Job{}, err
	}
	return jobs[0], nil
}

// UpdateJob changes the name or description of a pre-annotation job.
func (s *Service) UpdateJob(ctx context.Context, id int64, in UpdateJobInput) (Job, error) {
	sets := []string{}
	args := []any{}
	add := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	if in.Name != nil {
		name := strings.TrimSpace(*in.Name)
		if name == "" || utf8.RuneCountInString(name) > maxJobNameRunes {
			return Job{}, newError(ErrInvalid, "任务名称不能为空且不能超过 %d 个字符", maxJobNameRunes)
		}
		sets = append(sets, "name = "+add(name))
	}
	if in.Description != nil {
		desc := strings.TrimSpace(*in.Description)
		if utf8.RuneCountInString(desc) > maxJobDescRunes {
			return Job{}, newError(ErrInvalid, "任务说明不能超过 %d 个字符", maxJobDescRunes)
		}
		sets = append(sets, "description = "+add(desc))
	}
	if len(sets) > 0 {
		tag, err := s.db.Exec(ctx, "UPDATE prelabel_jobs SET "+strings.Join(sets, ", ")+", updated_at = now() WHERE id = "+add(id), args...)
		if err != nil {
			return Job{}, err
		}
		if tag.RowsAffected() == 0 {
			return Job{}, &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
		}
	}
	return s.GetJob(ctx, id)
}

// CancelJob cancels a queued or running pre-annotation job.
func (s *Service) CancelJob(ctx context.Context, id int64) (Job, error) {
	tag, err := s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'canceled', stage = '', node_id = NULL,
			lease_expires_at = NULL, finished_at = now(), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, id)
	if err != nil {
		return Job{}, err
	}
	if tag.RowsAffected() == 0 {
		j, gerr := s.GetJob(ctx, id)
		if gerr != nil {
			return Job{}, gerr
		}
		return Job{}, newError(ErrConflict, "当前任务状态为 %s，无法取消", j.Status)
	}
	s.vlmMu.Lock()
	if cancel := s.vlmRun[id]; cancel != nil {
		cancel()
	}
	s.vlmMu.Unlock()
	return s.GetJob(ctx, id)
}

// RetryJob resumes a failed or canceled pre-annotation job from its current step (skipping already completed images).
func (s *Service) RetryJob(ctx context.Context, id int64) (Job, error) {
	j, err := s.GetJob(ctx, id)
	if err != nil {
		return Job{}, err
	}
	if j.Status != StatusFailed && j.Status != StatusCanceled {
		return Job{}, &Error{Kind: ErrConflict, Message: "只有失败或已取消的预标注任务可以重试"}
	}
	stepIdx := j.CurrentStepIndex
	if stepIdx < 0 || stepIdx >= len(j.Pipeline) {
		stepIdx = 0
	}
	// Reset images that failed in the current step back to pending so they retry.
	_, err = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'pending', error = '', updated_at = now()
		WHERE job_id = $1 AND role = 'target' AND (status = 'failed' OR last_step_index < $2)`, id, stepIdx)
	if err != nil {
		return Job{}, err
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'queued', current_step_index = $2, stage = '',
			node_id = NULL, attempts = 0, lease_expires_at = NULL, error = '', error_detail = '',
			finished_at = NULL, updated_at = now()
		WHERE id = $1`, id, stepIdx)
	if err != nil {
		return Job{}, err
	}
	s.dispatchStep(id, stepIdx, j.Pipeline, j.ServiceBindings)
	return s.GetJob(ctx, id)
}

// DeleteJob removes a pre-annotation job and its intermediate artifacts (masks/heatmaps).
// Any already-generated model review task remains intact and independent.
func (s *Service) DeleteJob(ctx context.Context, id int64) error {
	s.vlmMu.Lock()
	if cancel := s.vlmRun[id]; cancel != nil {
		cancel()
	}
	s.vlmMu.Unlock()
	tag, err := s.db.Exec(ctx, "DELETE FROM prelabel_jobs WHERE id = $1", id)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
	}
	_ = os.RemoveAll(s.jobDir(id))
	return nil
}

// extractStepAnomalyMeta returns the highest numeric max_score across step_outputs
// along with the model key that produced it.
func extractStepAnomalyMeta(stepOutputs map[string]json.RawMessage) (*float64, string) {
	if len(stepOutputs) == 0 {
		return nil, ""
	}
	var best float64
	var bestModel string
	found := false
	for _, raw := range stepOutputs {
		if len(raw) == 0 || string(raw) == "null" {
			continue
		}
		var snap struct {
			Model    string   `json:"model"`
			MaxScore *float64 `json:"max_score"`
		}
		if json.Unmarshal(raw, &snap) == nil && snap.MaxScore != nil {
			if !found || *snap.MaxScore > best {
				best = *snap.MaxScore
				bestModel = snap.Model
				found = true
			}
		}
	}
	if !found {
		return nil, ""
	}
	v := best
	return &v, bestModel
}

// ListJobImages returns paginated images of a pre-annotation job with filters and sorting.
func (s *Service) ListJobImages(ctx context.Context, jobID int64, q JobImagesQuery) ([]JobImage, int, error) {
	if _, err := s.GetJob(ctx, jobID); err != nil {
		return nil, 0, err
	}
	limit := q.Limit
	if limit <= 0 {
		limit = 60
	}
	if limit > 200 {
		limit = 200
	}
	if q.Offset < 0 {
		q.Offset = 0
	}

	args := []any{jobID}
	add := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	where := "ji.job_id = $1"
	switch q.Role {
	case "", RoleTarget:
		where += " AND ji.role = 'target'"
	case RoleOKSample:
		where += " AND ji.role IN ('ok_sample', 'ok_reference')"
	case "all":
	default:
		return nil, 0, &Error{Kind: ErrBadRequest, Message: "role 参数只能是 target、ok_sample 或 all"}
	}
	switch q.Filter {
	case "", "all":
	case "with_boxes":
		where += " AND EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false)"
	case "without_boxes":
		where += " AND NOT EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false)"
	case "rejected":
		where += " AND EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = true)"
	case "with_masks":
		where += " AND EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce(b->>'mask_path', '') <> '')"
	case "with_heatmaps":
		where += " AND ji.heatmap_path <> ''"
	case "failed":
		where += " AND ji.status = 'failed'"
	default:
		return nil, 0, &Error{Kind: ErrBadRequest, Message: "filter 参数无效"}
	}
	if q.Search != "" {
		where += " AND strpos(lower(ji.rel_path), lower(" + add(q.Search) + ")) > 0"
	}

	orderBy := "ji.position ASC"
	switch q.Sort {
	case "", "position":
	case "score_desc":
		orderBy = `(SELECT max((e.v->>'max_score')::double precision)
			FROM jsonb_each(coalesce(ji.step_outputs, '{}'::jsonb)) AS e(k, v)
			WHERE e.v ? 'max_score' AND jsonb_typeof(e.v->'max_score') = 'number') DESC NULLS LAST, ji.position ASC`
	default:
		return nil, 0, &Error{Kind: ErrBadRequest, Message: "sort 参数只能是 position 或 score_desc"}
	}

	var total int
	if err := s.db.QueryRow(ctx, "SELECT count(*) FROM prelabel_job_images ji WHERE "+where, args...).Scan(&total); err != nil {
		return nil, 0, err
	}
	rows, err := s.db.Query(ctx, `SELECT ji.id, ji.job_id, ji.dataset_id, coalesce(d.name, jd.dataset_name, ''),
			ji.image_id, ji.position, ji.rel_path, ji.file_name, ji.width, ji.height, ji.role, ji.status,
			ji.last_step_index, ji.error, ji.boxes, ji.step_outputs, ji.image_verdict, ji.heatmap_path, ji.updated_at
		FROM prelabel_job_images ji
		LEFT JOIN datasets d ON d.id = ji.dataset_id
		LEFT JOIN prelabel_job_datasets jd ON jd.job_id = ji.job_id AND jd.dataset_id = ji.dataset_id
		WHERE `+where+` ORDER BY `+orderBy+` LIMIT `+add(limit)+` OFFSET `+add(q.Offset), args...)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	items := []JobImage{}
	for rows.Next() {
		var it JobImage
		if err := rows.Scan(&it.ID, &it.JobID, &it.DatasetID, &it.DatasetName,
			&it.ImageID, &it.Position, &it.RelPath, &it.FileName, &it.Width, &it.Height, &it.Role,
			&it.Status, &it.LastStepIndex, &it.Error, &it.Boxes, &it.StepOutputs, &it.ImageVerdict,
			&it.HeatmapPath, &it.UpdatedAt); err != nil {
			return nil, 0, err
		}
		if it.Boxes == nil {
			it.Boxes = []Box{}
		}
		it.MaxScore, _ = extractStepAnomalyMeta(it.StepOutputs)
		it.UpdatedAt = it.UpdatedAt.UTC()
		items = append(items, it)
	}
	return items, total, rows.Err()
}

// OpenJobArtifact opens a mask PNG or heatmap PNG belonging to a job.
func (s *Service) OpenJobArtifact(jobID int64, kind, file string) (*os.File, os.FileInfo, error) {
	if kind != "masks" && kind != "heatmaps" {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "不支持的产物类型"}
	}
	clean := path.Base(strings.TrimSpace(file))
	if clean == "" || clean == "." || clean == ".." || strings.ContainsAny(clean, `/\`) {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "文件名无效"}
	}
	full := filepath.Join(s.jobDir(jobID), kind, clean)
	f, err := os.Open(full)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, &Error{Kind: ErrNotFound, Message: "产物文件不存在"}
		}
		return nil, nil, err
	}
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() {
		_ = f.Close()
		return nil, nil, &Error{Kind: ErrNotFound, Message: "产物文件不存在"}
	}
	return f, fi, nil
}

// ---- Go-side VLM & resident-service batch runners & step advancement ----

func stepBoundServiceID(steps []PipelineStep, bindings map[string]int64, stepIdx int) int64 {
	if stepIdx < 0 || stepIdx >= len(steps) {
		return 0
	}
	if steps[stepIdx].ServiceID != nil && *steps[stepIdx].ServiceID > 0 {
		return *steps[stepIdx].ServiceID
	}
	if bindings != nil {
		if sid := bindings[strconv.Itoa(stepIdx)]; sid > 0 {
			return sid
		}
	}
	return 0
}

func (s *Service) dispatchStep(jobID int64, stepIdx int, steps []PipelineStep, bindings map[string]int64) {
	if stepIdx < 0 || stepIdx >= len(steps) {
		return
	}
	st := steps[stepIdx]
	if st.Model == ModelVLM {
		s.launchVLMStep(jobID, stepIdx)
		return
	}
	if sid := stepBoundServiceID(steps, bindings, stepIdx); sid > 0 {
		s.launchServedStep(jobID, stepIdx, sid)
		return
	}
	if s.models != nil {
		s.models.NotifyTasks()
	}
}

func (s *Service) resumeServerVLMJobs(ctx context.Context) {
	rows, err := s.db.Query(ctx, `SELECT id, current_step_index, pipeline, service_bindings FROM prelabel_jobs WHERE status IN ('queued', 'running')`)
	if err != nil {
		return
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		var idx int
		var steps []PipelineStep
		var bindings map[string]int64
		if rows.Scan(&id, &idx, &steps, &bindings) == nil && idx >= 0 && idx < len(steps) {
			if steps[idx].Model == ModelVLM {
				s.launchVLMStep(id, idx)
			} else if sid := stepBoundServiceID(steps, bindings, idx); sid > 0 {
				s.launchServedStep(id, idx, sid)
			}
		}
	}
}

func (s *Service) launchJobRunner(jobID int64, run func(ctx context.Context, release func())) {
	s.vlmMu.Lock()
	if _, already := s.vlmRun[jobID]; already {
		s.vlmMu.Unlock()
		return
	}
	ctx, cancel := context.WithCancel(s.base)
	var released bool
	release := func() {
		s.vlmMu.Lock()
		if !released {
			released = true
			delete(s.vlmRun, jobID)
		}
		s.vlmMu.Unlock()
	}
	s.vlmRun[jobID] = cancel
	s.vlmMu.Unlock()

	s.jobs.Add(1)
	go func() {
		defer s.jobs.Done()
		defer func() {
			release()
			cancel()
		}()
		run(ctx, release)
	}()
}

func (s *Service) launchVLMStep(jobID int64, stepIdx int) {
	s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
		s.runVLMStep(ctx, jobID, stepIdx, release)
	})
}

func (s *Service) launchServedStep(jobID int64, stepIdx int, serviceID int64) {
	s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
		s.runServedStep(ctx, jobID, stepIdx, serviceID, release)
	})
}

func (s *Service) runServedStep(ctx context.Context, jobID int64, stepIdx int, serviceID int64, release func()) {
	started := time.Now()
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled || stepIdx >= len(j.Pipeline) {
		return
	}
	step := j.Pipeline[stepIdx]
	svc, apiKey, err := s.getServiceWithSecret(ctx, serviceID)
	if err != nil {
		s.failJob(jobID, "绑定的常驻模型服务不存在："+err.Error(), "")
		return
	}
	if svc.Status != ServiceStatusRunning {
		s.failJob(jobID, fmt.Sprintf("绑定的常驻模型服务（%s）当前状态为 %s，无法执行步骤", svc.Name, svc.Status), "")
		return
	}

	_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = 'inferring', node_id = $3, started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx, svc.NodeID)

	// If anomaly model and job provides OK images while the bound service has an empty bank, seed its memory bank.
	spec, _ := FindModelSpec(step.Model)
	var perReqOKBytes [][]byte
	if spec.NeedsOKSamples {
		okRows, okErr := s.db.Query(ctx, `SELECT dataset_id, image_id FROM prelabel_job_images
			WHERE job_id = $1 AND role <> 'target' ORDER BY position LIMIT 200`, jobID)
		if okErr == nil {
			type okRef struct{ did, iid int64 }
			var refs []okRef
			for okRows.Next() {
				var r okRef
				if okRows.Scan(&r.did, &r.iid) == nil {
					refs = append(refs, r)
				}
			}
			okRows.Close()
			if len(refs) > 0 && svc.MemoryBankSize == 0 {
				var okBytes [][]byte
				for _, r := range refs {
					if raw, rerr := s.readDatasetImageBytes(ctx, r.did, r.iid); rerr == nil {
						okBytes = append(okBytes, raw)
					}
				}
				if len(okBytes) > 0 {
					if mbErr := s.callServiceMemoryBank(ctx, svc, apiKey, okBytes); mbErr != nil {
						// Fallback: pass up to 40 OK images per request.
						if len(okBytes) > 40 {
							perReqOKBytes = okBytes[:40]
						} else {
							perReqOKBytes = okBytes
						}
					}
				}
			}
		}
	}

	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, boxes, step_outputs
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待预标注图片失败："+err.Error(), "")
		return
	}
	type workItem struct {
		id, datasetID, imageID int64
		boxes                  []Box
		points                 [][2]float64
	}
	items := []workItem{}
	for rows.Next() {
		var w workItem
		var stepOuts map[string]json.RawMessage
		if rows.Scan(&w.id, &w.datasetID, &w.imageID, &w.boxes, &stepOuts) == nil {
			if stepIdx > 0 && len(stepOuts) > 0 {
				if rawPrev, ok := stepOuts[strconv.Itoa(stepIdx-1)]; ok && len(rawPrev) > 0 {
					var prevSnap struct {
						Points [][2]float64 `json:"points"`
					}
					if json.Unmarshal(rawPrev, &prevSnap) == nil && len(prevSnap.Points) > 0 {
						w.points = prevSnap.Points
					}
				}
			}
			items = append(items, w)
		}
	}
	rows.Close()

	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	heatmapsDir := filepath.Join(s.jobDir(jobID), "heatmaps")
	doneCount := 0
	inputBoxesTotal := 0
	outputBoxesTotal := 0
	masksTotal := 0

	for _, it := range items {
		if ctx.Err() != nil {
			return
		}
		imgBytes, rerr := s.readDatasetImageBytes(ctx, it.datasetID, it.imageID)
		if rerr != nil {
			_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
				it.id, stepIdx, "读取图片失败："+rerr.Error())
			doneCount++
			s.updateJobProgress(jobID, doneCount)
			continue
		}

		activeIn := make([]Box, 0, len(it.boxes))
		for _, b := range it.boxes {
			if !b.Rejected {
				activeIn = append(activeIn, b)
			}
		}
		inputBoxesTotal += len(activeIn)

		resp, cerr := s.callServicePredictWithPoints(ctx, svc, apiKey, imgBytes, activeIn, it.points, step.Params, perReqOKBytes)
		if cerr != nil {
			_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
				it.id, stepIdx, truncateString(cerr.Error(), maxErrorRunes))
			doneCount++
			s.updateJobProgress(jobID, doneCount)
			continue
		}

		heatmapRel := ""
		if resp.HeatmapB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(resp.HeatmapB64); derr == nil && len(raw) > 0 {
				if os.MkdirAll(heatmapsDir, 0o755) == nil {
					fname := fmt.Sprintf("img_%d_step_%d.png", it.id, stepIdx)
					if os.WriteFile(filepath.Join(heatmapsDir, fname), raw, 0o644) == nil {
						heatmapRel = fname
					}
				}
			}
		}

		boxes := resp.Boxes
		if boxes == nil {
			boxes = []Box{}
		}
		for bi := range boxes {
			if boxes[bi].SourceModel == "" {
				boxes[bi].SourceModel = step.Model
			}
			if bi < len(resp.MasksB64) && resp.MasksB64[bi] != "" {
				if raw, derr := base64.StdEncoding.DecodeString(resp.MasksB64[bi]); derr == nil && len(raw) > 0 {
					if os.MkdirAll(masksDir, 0o755) == nil {
						fname := fmt.Sprintf("img_%d_box_%d.png", it.id, bi)
						if os.WriteFile(filepath.Join(masksDir, fname), raw, 0o644) == nil {
							boxes[bi].MaskPath = fname
							masksTotal++
						}
					}
				}
			}
		}
		outputBoxesTotal += len(boxes)

		finalBoxes := boxes
		if step.Model == ModelSAM3 || step.Model == ModelSAM2 {
			for _, pb := range it.boxes {
				if pb.Rejected {
					finalBoxes = append(finalBoxes, pb)
				}
			}
		}

		stepSnapMap := map[string]any{
			"model":      step.Model,
			"service_id": svc.ID,
			"boxes":      boxes,
			"max_score":  resp.MaxScore,
		}
		if len(resp.Points) > 0 {
			stepSnapMap["points"] = resp.Points
		}
		stepSnap, _ := json.Marshal(stepSnapMap)
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
			SET status = 'done', last_step_index = $2, error = '', boxes = $3,
				step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
				heatmap_path = CASE WHEN $6 <> '' THEN $6 ELSE heatmap_path END,
				width = coalesce(width, nullif($7, 0)),
				height = coalesce(height, nullif($8, 0)),
				updated_at = now()
			WHERE id = $1 AND job_id = $9`,
			it.id, stepIdx, finalBoxes, strconv.Itoa(stepIdx), stepSnap, heatmapRel, resp.Width, resp.Height, jobID)

		doneCount++
		s.updateJobProgress(jobID, doneCount)
	}

	if ctx.Err() != nil {
		return
	}

	dev := svc.ActualDevice
	if dev == "" {
		dev = svc.Device
	}
	sid := svc.ID
	summary := StepSummary{
		StepIndex:      stepIdx,
		Model:          step.Model,
		Status:         StatusSucceeded,
		InputBoxes:     inputBoxesTotal,
		OutputBoxes:    outputBoxesTotal,
		MasksGenerated: masksTotal,
		ElapsedSeconds: time.Since(started).Seconds(),
		ServiceID:      &sid,
		Device:         dev,
	}
	release()
	s.advanceStep(context.Background(), jobID, stepIdx, summary)
}

func (s *Service) runVLMStep(ctx context.Context, jobID int64, stepIdx int, release func()) {
	started := time.Now()
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled || stepIdx >= len(j.Pipeline) {
		return
	}
	step := j.Pipeline[stepIdx]
	cfg, err := s.resolveVLMConfig(ctx, step.Params)
	if err != nil {
		s.failJob(jobID, err.Error(), "")
		return
	}
	vlmMode := strings.ToLower(strings.TrimSpace(strParam(step.Params, "mode", "review")))
	detectPrompt := strParam(step.Params, "detect_prompt", "")
	coordFormat := strParam(step.Params, "coord_format", "auto")
	multiImage := boolParam(step.Params, "multi_image", false)
	maxBoxes := intParam(step.Params, "max_boxes", 20)
	hint := strParam(step.Params, "hint", "")
	allowedLabels := strSliceParam(step.Params, "allowed_labels")
	wholeImageMode := boolParam(step.Params, "whole_image_mode", false)
	dropRejected := boolParam(step.Params, "drop_rejected", true)
	workers := intParam(step.Params, "workers", 4)
	if workers < 1 {
		workers = 1
	}
	if workers > 16 {
		workers = 16
	}

	stageName := "vlm_reviewing"
	if vlmMode == "detect" || vlmMode == "ground" || vlmMode == "point" {
		stageName = "vlm_detecting"
	}
	_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = $3, started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx, stageName)

	// Load reference OK image once if present.
	var refImg image.Image
	if j.ReferenceDatasetID != nil && j.ReferenceImageID != nil {
		if data, err := s.readDatasetImageBytes(ctx, *j.ReferenceDatasetID, *j.ReferenceImageID); err == nil {
			refImg, _ = decodeImageBytes(data)
		}
	}

	// Load target images needing this step.
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, boxes
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待审核图片失败："+err.Error(), "")
		return
	}
	type workItem struct {
		id, datasetID, imageID int64
		boxes                  []Box
	}
	items := []workItem{}
	for rows.Next() {
		var w workItem
		if scanErr := rows.Scan(&w.id, &w.datasetID, &w.imageID, &w.boxes); scanErr == nil {
			items = append(items, w)
		}
	}
	rows.Close()

	var (
		wg            sync.WaitGroup
		mu            sync.Mutex
		doneCount     int
		inputBoxes    int
		acceptedBoxes int
		rejectedBoxes int
		fatalErr      error
	)
	workCh := make(chan workItem)

	workerFn := func() {
		defer wg.Done()
		for it := range workCh {
			if ctx.Err() != nil {
				return
			}
			imgBytes, err := s.readDatasetImageBytes(ctx, it.datasetID, it.imageID)
			if err != nil {
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
					it.id, stepIdx, "读取图片失败："+err.Error())
				mu.Lock()
				doneCount++
				cur := doneCount
				mu.Unlock()
				s.updateJobProgress(jobID, cur)
				continue
			}
			targetImg, err := decodeImageBytes(imgBytes)
			if err != nil {
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
					it.id, stepIdx, err.Error())
				mu.Lock()
				doneCount++
				cur := doneCount
				mu.Unlock()
				s.updateJobProgress(jobID, cur)
				continue
			}

			// Active non-rejected input boxes.
			activeIn := make([]Box, 0, len(it.boxes))
			for _, b := range it.boxes {
				if !b.Rejected {
					activeIn = append(activeIn, b)
				}
			}

			var outBoxes []Box
			var outPoints [][2]float64
			var imgVerdict *ImageVerdict
			var imgErr string
			localIn, localAcc, localRej := len(activeIn), 0, 0

			switch vlmMode {
			case "detect", "ground", "point":
				detectedBoxes, pts, derr := s.detectWithVLM(ctx, cfg, targetImg, refImg, vlmMode, detectPrompt, hint, coordFormat, allowedLabels, maxBoxes)
				if derr != nil {
					imgErr = derr.Error()
					outBoxes = []Box{}
				} else {
					outBoxes = detectedBoxes
					outPoints = pts
					localAcc = len(detectedBoxes)
				}
			case "whole_image":
				v, verr := s.reviewWholeImageWithVLMOpts(ctx, cfg, targetImg, refImg, hint, allowedLabels, multiImage)
				if verr != nil {
					imgErr = verr.Error()
				} else {
					imgVerdict = &v
				}
				outBoxes = []Box{}
			default:
				if len(activeIn) == 0 && wholeImageMode {
					v, verr := s.reviewWholeImageWithVLMOpts(ctx, cfg, targetImg, refImg, hint, allowedLabels, multiImage)
					if verr != nil {
						imgErr = verr.Error()
					} else {
						imgVerdict = &v
					}
					outBoxes = []Box{}
				} else if len(activeIn) > 0 {
					outBoxes = make([]Box, 0, len(activeIn))
					for _, b := range activeIn {
						if ctx.Err() != nil {
							return
						}
						v, verr := s.reviewBoxWithVLMOpts(ctx, cfg, targetImg, refImg, b, hint, allowedLabels, multiImage)
						if verr != nil {
							imgErr = verr.Error()
							break
						}
						nb := b
						vcp := v
						nb.VLM = &vcp
						if v.IsDefect {
							nb.Label = v.Type
							nb.Score = v.Confidence
							nb.Rejected = false
							localAcc++
							outBoxes = append(outBoxes, nb)
						} else {
							nb.Rejected = true
							localRej++
							if !dropRejected {
								outBoxes = append(outBoxes, nb)
							} else {
								// Keep marked rejected so job detail can display VLM rejected boxes, while review export filters rejected=true.
								outBoxes = append(outBoxes, nb)
							}
						}
					}
				} else {
					outBoxes = []Box{}
				}
			}

			stepKey := strconv.Itoa(stepIdx)
			stepSnapMap := map[string]any{
				"model":         ModelVLM,
				"mode":          vlmMode,
				"boxes":         outBoxes,
				"image_verdict": imgVerdict,
			}
			if len(outPoints) > 0 {
				stepSnapMap["points"] = outPoints
			}
			stepSnap, _ := json.Marshal(stepSnapMap)
			if imgErr != "" {
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
					it.id, stepIdx, truncateString(imgErr, maxErrorRunes))
			} else {
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
					SET status = 'done', last_step_index = $2, error = '', boxes = $3,
						step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
						image_verdict = coalesce($6, image_verdict),
						updated_at = now()
					WHERE id = $1`, it.id, stepIdx, outBoxes, stepKey, stepSnap, imgVerdict)
			}

			mu.Lock()
			doneCount++
			inputBoxes += localIn
			acceptedBoxes += localAcc
			rejectedBoxes += localRej
			cur := doneCount
			mu.Unlock()
			s.updateJobProgress(jobID, cur)
		}
	}

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go workerFn()
	}
	for _, it := range items {
		select {
		case <-ctx.Done():
			break
		case workCh <- it:
		}
	}
	close(workCh)
	wg.Wait()

	if ctx.Err() != nil || fatalErr != nil {
		if fatalErr != nil {
			s.failJob(jobID, fatalErr.Error(), "")
		}
		return
	}

	summary := StepSummary{
		StepIndex:      stepIdx,
		Model:          ModelVLM,
		Status:         StatusSucceeded,
		InputBoxes:     inputBoxes,
		OutputBoxes:    acceptedBoxes,
		RejectedBoxes:  rejectedBoxes,
		ElapsedSeconds: time.Since(started).Seconds(),
	}
	release()
	s.advanceStep(context.Background(), jobID, stepIdx, summary)
}

func (s *Service) updateJobProgress(jobID int64, done int) {
	_, _ = s.db.Exec(context.Background(), "UPDATE prelabel_jobs SET progress_done = $2, updated_at = now() WHERE id = $1", jobID, done)
}

func (s *Service) failJob(jobID int64, message, detail string) {
	_, _ = s.db.Exec(context.Background(), `UPDATE prelabel_jobs
		SET status = 'failed', stage = '', node_id = NULL, lease_expires_at = NULL,
			error = $2, error_detail = $3, finished_at = now(), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`,
		jobID, truncateString(message, maxErrorRunes), truncateString(detail, maxErrorDetailRunes))
}

// advanceStep records the completion of stepIdx and either kicks off stepIdx+1
// or finalizes the job by automatically creating the model review task.
func (s *Service) advanceStep(ctx context.Context, jobID int64, stepIdx int, stepSummary StepSummary) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled {
		return
	}
	// Update step summary.
	updated := false
	for i := range j.Summary.Steps {
		if j.Summary.Steps[i].StepIndex == stepIdx {
			j.Summary.Steps[i] = stepSummary
			updated = true
			break
		}
	}
	if !updated {
		j.Summary.Steps = append(j.Summary.Steps, stepSummary)
	}

	nextIdx := stepIdx + 1
	if nextIdx < len(j.Pipeline) {
		_, err = s.db.Exec(ctx, `UPDATE prelabel_jobs
			SET status = 'queued', current_step_index = $2, stage = '', progress_done = 0,
				node_id = NULL, attempts = 0, lease_expires_at = NULL, summary = $3, updated_at = now()
			WHERE id = $1 AND status IN ('queued', 'running')`, jobID, nextIdx, j.Summary)
		if err != nil {
			s.failJob(jobID, "推进下一步骤失败："+err.Error(), "")
			return
		}
		s.dispatchStep(jobID, nextIdx, j.Pipeline, j.ServiceBindings)
		return
	}

	// All pipeline steps finished -> auto-generate ready model review task!
	s.finalizeJob(ctx, j)
}

// finalizeJob collects final boxes + AI metadata for every target image, writes
// summary.json, automatically creates the linked ready review task, and marks the job succeeded.
func (s *Service) finalizeJob(ctx context.Context, j Job) {
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, status, error, boxes, step_outputs, image_verdict, heatmap_path
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target'
		ORDER BY position`, j.ID)
	if err != nil {
		s.failJob(j.ID, "汇总预标注结果失败："+err.Error(), "")
		return
	}
	defer rows.Close()

	reviewImages := []review.PrelabelImageInput{}
	labelCounts := map[string]int{}
	for rows.Next() {
		var (
			id, did, iid int64
			relPath      string
			st, imgErr   string
			boxes        []Box
			stepOutputs  map[string]json.RawMessage
			verdict      *ImageVerdict
			heatmapPath  string
		)
		if scanErr := rows.Scan(&id, &did, &iid, &relPath, &st, &imgErr, &boxes, &stepOutputs, &verdict, &heatmapPath); scanErr != nil {
			s.failJob(j.ID, "读取预标注图片结果失败："+scanErr.Error(), "")
			return
		}
		rboxes := make([]review.ResultBox, 0, len(boxes))
		aiBoxes := make([]map[string]any, 0, len(boxes))
		for _, b := range boxes {
			entry := map[string]any{
				"x1":           b.X1,
				"y1":           b.Y1,
				"x2":           b.X2,
				"y2":           b.Y2,
				"label":        b.Label,
				"score":        b.Score,
				"source_model": b.SourceModel,
				"rejected":     b.Rejected,
			}
			if b.VLM != nil {
				entry["vlm"] = b.VLM
			}
			if b.MaskPath != "" {
				entry["mask_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/masks/%s", j.ID, path.Base(b.MaskPath))
				entry["mask_area"] = b.MaskArea
				entry["mask_score"] = b.MaskScore
			}
			aiBoxes = append(aiBoxes, entry)
			if b.Rejected {
				continue
			}
			label := strings.TrimSpace(b.Label)
			if label == "" {
				label = "defect"
			}
			labelCounts[label]++
			rboxes = append(rboxes, review.ResultBox{
				Name:       label,
				Confidence: b.Score,
				Xmin:       b.X1,
				Ymin:       b.Y1,
				Xmax:       b.X2,
				Ymax:       b.Y2,
			})
		}
		maxScore, heatmapModel := extractStepAnomalyMeta(stepOutputs)
		var aiMetaRaw json.RawMessage
		if len(aiBoxes) > 0 || verdict != nil || heatmapPath != "" || maxScore != nil {
			meta := map[string]any{
				"prelabel_job_id": j.ID,
				"boxes":           aiBoxes,
			}
			if verdict != nil {
				meta["image_verdict"] = verdict
			}
			if heatmapPath != "" {
				meta["heatmap_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/heatmaps/%s", j.ID, path.Base(heatmapPath))
			}
			if maxScore != nil {
				meta["max_score"] = *maxScore
			}
			if heatmapModel != "" {
				meta["heatmap_model"] = heatmapModel
			}
			if encoded, merr := json.Marshal(meta); merr == nil {
				aiMetaRaw = encoded
			}
		}
		errMsg := ""
		if st == ImageFailed {
			errMsg = imgErr
			if errMsg == "" {
				errMsg = "预标注失败"
			}
		}
		reviewImages = append(reviewImages, review.PrelabelImageInput{
			DatasetID:  did,
			ImageID:    iid,
			Boxes:      rboxes,
			Error:      errMsg,
			AIMetadata: aiMetaRaw,
		})
	}
	if err := rows.Err(); err != nil {
		s.failJob(j.ID, "读取预标注图片列表失败："+err.Error(), "")
		return
	}

	j.Summary.LabelCounts = labelCounts

	var genReviewID *int64
	if s.reviews != nil && len(reviewImages) > 0 {
		modelsUsed := make([]string, 0, len(j.Pipeline))
		for _, st := range j.Pipeline {
			modelsUsed = append(modelsUsed, st.Model)
		}
		var projID *int64
		projName := ""
		if j.Project != nil {
			pid := j.Project.ID
			projID = &pid
			projName = j.Project.Name
		}
		dsIDs := make([]int64, len(j.Datasets))
		for i, d := range j.Datasets {
			dsIDs[i] = d.ID
		}
		classNames := make([]string, 0, len(labelCounts))
		for k := range labelCounts {
			classNames = append(classNames, k)
		}
		slices.Sort(classNames)
		rev, rerr := s.reviews.CreateFromPrelabel(ctx, review.CreatePrelabelReviewInput{
			PrelabelJobID: j.ID,
			Name:          j.Name + " · 审图",
			Description:   j.Description,
			ProjectID:     projID,
			ProjectName:   projName,
			PrelabelRef: review.PrelabelRef{
				JobID:     j.ID,
				JobName:   j.Name,
				PresetKey: j.PresetKey,
				Models:    modelsUsed,
				StepCount: len(j.Pipeline),
			},
			ClassNames: classNames,
			DatasetIDs: dsIDs,
			Images:     reviewImages,
			StartedAt:  j.StartedAt,
		})
		if rerr != nil {
			s.failJob(j.ID, "自动生成审图任务失败："+rerr.Error(), "")
			return
		}
		rid := rev.ID
		genReviewID = &rid
		j.Summary.ReviewAutoNote = fmt.Sprintf("已自动生成审图任务 #%d（%s），可进入审图工作台复核后合并为数据集审图版本", rev.ID, rev.Name)
	}

	// Write summary.json to job artifact directory.
	if err := os.MkdirAll(s.jobDir(j.ID), 0o755); err == nil {
		if data, merr := json.MarshalIndent(j.Summary, "", "  "); merr == nil {
			_ = os.WriteFile(filepath.Join(s.jobDir(j.ID), "summary.json"), data, 0o644)
		}
	}

	_, err = s.db.Exec(ctx, `UPDATE prelabel_jobs
		SET status = 'succeeded', stage = 'completed', progress_done = progress_total,
			node_id = NULL, lease_expires_at = NULL, summary = $2,
			generated_review_id = $3, finished_at = now(), updated_at = now()
		WHERE id = $1`, j.ID, j.Summary, genReviewID)
	if err != nil {
		s.log.Error("mark prelabel job succeeded", "job_id", j.ID, "err", err)
	}
}

func (s *Service) readDatasetImageBytes(ctx context.Context, datasetID, imageID int64) ([]byte, error) {
	if s.datasets == nil {
		return nil, fmt.Errorf("datasets service unavailable")
	}
	f, err := s.datasets.OpenImage(ctx, datasetID, imageID)
	if err != nil {
		return nil, err
	}
	defer f.File.Close()
	return io.ReadAll(io.LimitReader(f.File, 64<<20))
}
