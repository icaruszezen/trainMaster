package prelabel

import (
	"context"
	"crypto/sha256"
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
		if !ValidStepKey(st.Model) {
			return nil, newError(ErrInvalid, "步骤 %d 包含未知模型或处理节点：%s", i+1, st.Model)
		}
		params := map[string]any{}
		if st.Model == ModelBoxFilter {
			for k, v := range BoxFilterDefaultParams() {
				params[k] = v
			}
		} else if st.Model == ModelResultMerge {
			for k, v := range ResultMergeDefaultParams() {
				params[k] = v
			}
		} else if spec, ok := FindModelSpec(st.Model); ok {
			for k, v := range spec.DefaultParams {
				params[k] = v
			}
		}
		for k, v := range st.Params {
			params[k] = v
		}
		if st.Model == ModelResultMerge {
			strat := strings.ToLower(strings.TrimSpace(strParam(params, "strategy", "mask_union")))
			switch strat {
			case "mask_union", "mask_intersection", "nms", "wbf", "concat", "prefer_consensus", "triage_merge":
				params["strategy"] = strat
			case "union":
				params["strategy"] = "mask_union"
			case "intersection":
				params["strategy"] = "mask_intersection"
			default:
				return nil, newError(ErrInvalid, "步骤 %d（多路结果合并）的融合策略无效：%s", i+1, strat)
			}
		}
		if st.Model == ModelOpenCV {
			if strings.TrimSpace(strParam(params, "code", "")) == "" {
				return nil, newError(ErrInvalid, "步骤 %d（OpenCV 节点）缺少 Python 代码（params.code 不能为空）", i+1)
			}
			ts := intParam(params, "timeout_seconds", 30)
			if ts < 1 {
				ts = 1
			}
			if ts > 120 {
				ts = 120
			}
			params["timeout_seconds"] = ts
		}
		if st.Model == ModelVLM && len(strSliceParam(st.Params, "types")) == 0 {
			if dt := strSliceParam(st.Params, "defect_types"); len(dt) > 0 {
				params["types"] = dt
			} else if al := strSliceParam(st.Params, "allowed_labels"); len(al) > 0 {
				params["types"] = al
			}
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
			if st.Model == ModelOpenCV || st.Model == ModelBoxFilter || st.Model == ModelResultMerge || st.Model == ModelYOLO || st.Model == ModelDomainGroup || st.Model == ModelIfElse {
				return nil, newError(ErrInvalid, "步骤 %d（%s）不支持绑定常驻模型服务，请使用自动调度或指定算力节点", i+1, st.Model)
			}
			v := *st.ServiceID
			svcID = &v
		}
		var nodeID *int64
		if st.NodeID != nil && *st.NodeID > 0 {
			v := *st.NodeID
			nodeID = &v
		}
		var imgSrcStep *int
		if st.ImageSourceStep != nil && *st.ImageSourceStep >= 0 {
			src := *st.ImageSourceStep
			if src >= i || out[src].Model != ModelOpenCV {
				return nil, newError(ErrInvalid, "步骤 %d 的 image_source_step (%d) 必须指向上游 OpenCV 步骤", i+1, src)
			}
			imgSrcStep = &src
		}
		var okSrcStep *int
		if st.OKSamplesSourceStep != nil && *st.OKSamplesSourceStep >= 0 {
			src := *st.OKSamplesSourceStep
			if src >= i || out[src].Model != ModelOpenCV {
				return nil, newError(ErrInvalid, "步骤 %d 的 ok_samples_source_step (%d) 必须指向上游 OpenCV 步骤", i+1, src)
			}
			okSrcStep = &src
			out[src].ProcessOKSamples = true
		}
		var boxesSrcStep *int
		if st.BoxesSourceStep != nil && *st.BoxesSourceStep >= 0 {
			src := *st.BoxesSourceStep
			if src >= i {
				return nil, newError(ErrInvalid, "步骤 %d 的 boxes_source_step (%d) 必须指向上游步骤", i+1, src)
			}
			boxesSrcStep = &src
		}
		var masksSrcStep *int
		if st.MasksSourceStep != nil && *st.MasksSourceStep >= 0 {
			src := *st.MasksSourceStep
			if src >= i {
				return nil, newError(ErrInvalid, "步骤 %d 的 masks_source_step (%d) 必须指向上游步骤", i+1, src)
			}
			masksSrcStep = &src
		}
		var hmSrcStep *int
		if st.HeatmapSourceStep != nil && *st.HeatmapSourceStep >= 0 {
			src := *st.HeatmapSourceStep
			if src >= i {
				return nil, newError(ErrInvalid, "步骤 %d 的 heatmap_source_step (%d) 必须指向上游步骤", i+1, src)
			}
			hmSrcStep = &src
		}
		var ptsSrcStep *int
		if st.PointsSourceStep != nil && *st.PointsSourceStep >= 0 {
			src := *st.PointsSourceStep
			if src >= i {
				return nil, newError(ErrInvalid, "步骤 %d 的 points_source_step (%d) 必须指向上游步骤", i+1, src)
			}
			ptsSrcStep = &src
		}
		var mergeSrcs []int
		if len(st.MergeSourceSteps) > 0 {
			mergeSrcs = make([]int, 0, len(st.MergeSourceSteps))
			for _, src := range st.MergeSourceSteps {
				if src < 0 || src >= i {
					return nil, newError(ErrInvalid, "步骤 %d 的 merge_source_steps 包含无效上游索引：%d", i+1, src)
				}
				mergeSrcs = append(mergeSrcs, src)
			}
		}
		if st.Model == ModelResultMerge && len(mergeSrcs) > 0 {
			enabled := ParseEnabledMergeBranches(params, len(mergeSrcs))
			anyEnabled := false
			for _, en := range enabled {
				if en {
					anyEnabled = true
					break
				}
			}
			if !anyEnabled {
				return nil, newError(ErrInvalid, "步骤 %d（多路结果合并）至少需要启用 1 条输入分支", i+1)
			}
		}
		var routeGuards []RouteGuard
		if len(st.RouteGuards) > 0 {
			routeGuards = make([]RouteGuard, 0, len(st.RouteGuards))
			for _, rg := range st.RouteGuards {
				if rg.IfStepIndex < 0 || rg.IfStepIndex >= i || out[rg.IfStepIndex].Model != ModelIfElse {
					return nil, newError(ErrInvalid, "步骤 %d 的分支路由守卫引用了无效的条件节点索引：%d", i+1, rg.IfStepIndex)
				}
				br := strings.ToLower(strings.TrimSpace(rg.Branch))
				if br != "true" && br != "false" {
					return nil, newError(ErrInvalid, "步骤 %d 的分支路由守卫分支无效：%s", i+1, rg.Branch)
				}
				routeGuards = append(routeGuards, RouteGuard{IfStepIndex: rg.IfStepIndex, Branch: br})
			}
		}
		var mergeLabels []string
		if len(st.MergeSourceLabels) > 0 {
			mergeLabels = append([]string(nil), st.MergeSourceLabels...)
		}
		out[i] = PipelineStep{
			StepIndex:           i,
			NodeKey:             strings.TrimSpace(st.NodeKey),
			Title:               strings.TrimSpace(st.Title),
			Model:               st.Model,
			Params:              params,
			ServiceID:           svcID,
			NodeID:              nodeID,
			Device:              dev,
			ImageSourceStep:     imgSrcStep,
			OKSamplesSourceStep: okSrcStep,
			ProcessOKSamples:    st.ProcessOKSamples,
			BoxesSourceStep:     boxesSrcStep,
			MasksSourceStep:     masksSrcStep,
			HeatmapSourceStep:   hmSrcStep,
			PointsSourceStep:    ptsSrcStep,
			MergeSourceSteps:    mergeSrcs,
			MergeSourceLabels:   mergeLabels,
			RouteGuards:         routeGuards,
			Disabled:            st.Disabled,
		}
	}
	ResolveDisabledDAGSteps(out)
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
		case ModelBoxFilter:
			return InputBoxSource{}, &Error{Kind: ErrInvalid, Message: "单独运行框后处理节点（box_filter）时，必须指定已有候选框来源（数据集基础标注、审图版本或已有审图任务）"}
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

	// Validate VLM config (including optional cloud escalation config) upfront so bad credentials fail fast.
	for _, st := range steps {
		if st.Model == ModelVLM {
			if _, err := s.resolveVLMConfig(ctx, st.Params); err != nil {
				return Job{}, err
			}
			cm := strings.ToLower(strings.TrimSpace(strParam(st.Params, "cloud_mode", "off")))
			if cm != "" && cm != "off" && cm != "low" && cm != "all" {
				return Job{}, &Error{Kind: ErrInvalid, Message: "VLM 步骤的 cloud_mode 只能是 off、low 或 all"}
			}
			cid := int64(intParam(st.Params, "cloud_preset_id", 0))
			if cid > 0 {
				if _, cerr := s.resolveVLMConfig(ctx, map[string]any{"preset_id": cid}); cerr != nil {
					return Job{}, &Error{Kind: ErrInvalid, Message: "云端兜底 VLM 预设无效：" + cerr.Error()}
				}
			} else if cm == "all" {
				return Job{}, &Error{Kind: ErrInvalid, Message: "VLM 步骤配置 cloud_mode=all 时必须指定云端 VLM 预设"}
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
					if steps[i].Model == ModelVLM {
						if len(strSliceParam(steps[i].Params, "allowed_labels")) == 0 {
							steps[i].Params["allowed_labels"] = classNames
						}
						// Prefer project classes for closed defect types unless the caller explicitly provided custom types.
						explicitTypes := false
						if i < len(in.Pipeline) && in.Pipeline[i].Params != nil {
							if len(strSliceParam(in.Pipeline[i].Params, "types")) > 0 ||
								len(strSliceParam(in.Pipeline[i].Params, "defect_types")) > 0 ||
								len(strSliceParam(in.Pipeline[i].Params, "allowed_labels")) > 0 {
								explicitTypes = true
							}
						}
						if !explicitTypes {
							steps[i].Params["types"] = classNames
						}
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
		key := strconv.Itoa(i)
		if st.Model == ModelYOLO && !st.Disabled {
			mid := int64(intParam(st.Params, "model_id", 0))
			if mid <= 0 {
				return Job{}, newError(ErrInvalid, "步骤 %d（YOLO 模型推理）必须绑定一个模型仓库权重（model_id）", i+1)
			}
			if s.models != nil {
				if _, merr := s.models.GetModel(ctx, mid); merr != nil {
					return Job{}, newError(ErrInvalid, "步骤 %d 绑定的 YOLO 模型 #%d 不存在或已被删除", i+1, mid)
				}
			}
		}
		if st.Model == ModelOpenCV || st.Model == ModelYOLO || st.Model == ModelDomainGroup || st.Model == ModelIfElse {
			if (st.ServiceID != nil && *st.ServiceID > 0) || serviceBindings[key] > 0 {
				return Job{}, newError(ErrInvalid, "步骤 %d（%s）不支持绑定常驻模型服务", i+1, st.Model)
			}
			continue
		}
		if !IsLocalModel(st.Model) {
			continue
		}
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

		// Stage 1 data check: SHA-256 deduplication count on OK images (up to 200 images) and non-blocking <20 warning.
		dataCheck := DataCheckSummary{
			OKTotal:  okCount,
			OKUnique: okCount,
			NGTotal:  targetCount,
			Warnings: []string{},
		}
		if okCount > 0 && s.datasets != nil {
			seenHashes := map[[32]byte]bool{}
			checked := 0
			dupRemoved := 0
			for i, img := range allImages {
				if roles[i] == RoleTarget {
					continue
				}
				if checked >= 200 {
					break
				}
				checked++
				if raw, rerr := s.readDatasetImageBytes(ctx, img.datasetID, img.id); rerr == nil && len(raw) > 0 {
					sum := sha256.Sum256(raw)
					if seenHashes[sum] {
						dupRemoved++
					} else {
						seenHashes[sum] = true
					}
				}
			}
			dataCheck.OKDuplicatesRemoved = dupRemoved
			dataCheck.OKUnique = max(0, okCount-dupRemoved)
		}
		if needsOK && dataCheck.OKUnique < 20 {
			dataCheck.Warnings = append(dataCheck.Warnings,
				fmt.Sprintf("当前仅选入 %d 张去重 OK 正样本，规范建议至少 20 张（推荐 50–100 张）以覆盖正常波动", dataCheck.OKUnique))
		}
		if dataCheck.OKDuplicatesRemoved > 0 {
			dataCheck.Warnings = append(dataCheck.Warnings,
				fmt.Sprintf("检测到 %d 张同字节重复 OK 图，建模建库时将自动去重", dataCheck.OKDuplicatesRemoved))
		}

		stepSummaries := make([]StepSummary, len(steps))
		firstActiveIdx := 0
		foundActive := false
		for i, st := range steps {
			status := StatusQueued
			if st.Disabled {
				status = StatusSkipped
			} else if !foundActive {
				firstActiveIdx = i
				foundActive = true
			}
			stepSummaries[i] = StepSummary{StepIndex: i, Model: st.Model, Status: status}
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
				status, current_step_index, stage, progress_done, progress_total, summary, data_check
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, 'queued', $14, '', 0, $15, $16, $17) RETURNING id`,
			name, desc, projectID, presetKey, pipelineTemplateID, pipelineTemplateName,
			boxSrc, steps,
			resolvedRefDatasetID, resolvedRefImageID, targetNodeID, targetDevice, serviceBindings,
			firstActiveIdx, targetCount, initSummary, dataCheck).Scan(&jobID); err != nil {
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

	firstIdx := 0
	for i, st := range steps {
		if !st.Disabled {
			firstIdx = i
			break
		}
	}
	s.dispatchStep(jobID, firstIdx, steps, serviceBindings)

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
		j.data_check, j.calibration, j.active_annotation_id,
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
	var dataCheckRaw []byte
	var calibRaw []byte
	err := row.Scan(&j.ID, &j.Name, &j.Description, &projID, &projName, &j.PresetKey,
		&j.PipelineTemplateID, &j.PipelineTemplateName,
		&j.InputBoxSource, &j.Pipeline, &j.ReferenceDatasetID, &j.ReferenceImageID,
		&j.TargetNodeID, &j.TargetDevice, &j.ServiceBindings,
		&j.Status, &j.CurrentStepIndex, &j.Stage, &j.ProgressDone, &j.ProgressTotal,
		&nodeID, &nodeName, &j.Attempts, &j.Error, &j.ErrorDetail, &j.Summary,
		&dataCheckRaw, &calibRaw, &j.ActiveAnnotationID,
		&revID, &revName, &j.CreatedAt, &j.UpdatedAt, &j.StartedAt, &j.FinishedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return Job{}, &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
	}
	if err != nil {
		return Job{}, err
	}
	if len(dataCheckRaw) > 2 {
		var dc DataCheckSummary
		if json.Unmarshal(dataCheckRaw, &dc) == nil && (dc.NGTotal > 0 || dc.OKTotal > 0 || len(dc.Warnings) > 0) {
			j.DataCheck = &dc
		}
	}
	if len(calibRaw) > 2 {
		var cal CalibrationInfo
		if json.Unmarshal(calibRaw, &cal) == nil && (cal.Threshold > 0 || cal.OKCount > 0 || cal.Model != "") {
			j.Calibration = &cal
		}
	}
	if j.Summary.Funnel != nil {
		fcp := *j.Summary.Funnel
		j.Funnel = &fcp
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

	// Annotation version counts per job.
	if arows, aerr := s.db.Query(ctx, `SELECT job_id, count(*) FROM prelabel_job_annotations WHERE job_id = ANY($1) GROUP BY job_id`, ids); aerr == nil {
		for arows.Next() {
			var jid int64
			var cnt int
			if arows.Scan(&jid, &cnt) == nil {
				index[jid].AnnotationsCount = cnt
			}
		}
		arows.Close()
	}

	// Per-dataset image counts + aggregate job counts.
	crows, err := s.db.Query(ctx, `SELECT job_id, dataset_id,
			count(*) FILTER (WHERE role = 'target'),
			count(*) FILTER (WHERE role = 'target' AND status = 'done'),
			count(*) FILTER (WHERE role = 'target' AND status = 'failed'),
			count(*) FILTER (WHERE role <> 'target'),
			count(*) FILTER (WHERE role = 'target' AND EXISTS (
				SELECT 1 FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false
			)),
			count(*) FILTER (WHERE role = 'target' AND jsonb_array_length(boxes) > 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = false
			)) FILTER (WHERE role = 'target'), 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce((b->>'rejected')::boolean, false) = true
			)) FILTER (WHERE role = 'target'), 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce(b->>'review_status', '') = 'needs_review'
			)) FILTER (WHERE role = 'target'), 0),
			coalesce(sum((
				SELECT count(*) FROM jsonb_array_elements(boxes) b WHERE coalesce(b->>'mask_path', '') <> ''
			)) FILTER (WHERE role = 'target'), 0),
			count(*) FILTER (WHERE role = 'target' AND heatmap_path <> ''),
			count(*) FILTER (WHERE role = 'target' AND raw_heatmap_path <> ''),
			count(*) FILTER (WHERE role = 'target' AND jsonb_array_length(image_flags) > 0),
			count(*) FILTER (WHERE role = 'target' AND EXISTS (
				SELECT 1 FROM jsonb_array_elements(image_flags) fl WHERE fl->>'kind' = 'tilt'
			)),
			count(*) FILTER (WHERE role = 'target' AND EXISTS (
				SELECT 1 FROM jsonb_array_elements(image_flags) fl WHERE fl->>'kind' = 'incomplete'
			))
		FROM prelabel_job_images
		WHERE job_id = ANY($1)
		GROUP BY job_id, dataset_id`, ids)
	if err != nil {
		return err
	}
	defer crows.Close()
	detectedImgsByJob := map[int64]int{}
	tiltByJob := map[int64]int{}
	incompByJob := map[int64]int{}
	for crows.Next() {
		var jid, did int64
		var tTotal, tDone, tFail, okCnt, imgBoxes, anyBoxImgs, accBoxes, rejBoxes, needRev, masks, heatmaps, rawHeatmaps, flagged, tiltCnt, incompCnt int
		if err := crows.Scan(&jid, &did, &tTotal, &tDone, &tFail, &okCnt, &imgBoxes, &anyBoxImgs, &accBoxes, &rejBoxes, &needRev, &masks, &heatmaps, &rawHeatmaps, &flagged, &tiltCnt, &incompCnt); err != nil {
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
		j.Counts.NeedsReviewBoxes += needRev
		j.Counts.MaskCount += masks
		j.Counts.HeatmapCount += heatmaps
		j.Counts.RawHeatmapCount += rawHeatmaps
		j.Counts.FlaggedImages += flagged
		detectedImgsByJob[jid] += anyBoxImgs
		tiltByJob[jid] += tiltCnt
		incompByJob[jid] += incompCnt
		for i := range j.Datasets {
			if j.Datasets[i].ID == did {
				j.Datasets[i].TargetCount = tTotal
				j.Datasets[i].OKCount = okCnt
			}
		}
	}
	if err := crows.Err(); err != nil {
		return err
	}

	// Ensure every job exposes an up-to-date FunnelMetrics summary.
	for i := range jobs {
		j := &jobs[i]
		if j.Funnel == nil && j.Counts.TargetTotal > 0 {
			candBoxes := j.Counts.AcceptedBoxes + j.Counts.RejectedBoxes
			detImgs := detectedImgsByJob[j.ID]
			detRate := 0.0
			avgPerImg := 0.0
			passRate := 0.0
			if j.Counts.TargetTotal > 0 {
				detRate = float64(int(float64(detImgs)/float64(j.Counts.TargetTotal)*10000+0.5)) / 10000
				avgPerImg = float64(int(float64(candBoxes)/float64(j.Counts.TargetTotal)*100+0.5)) / 100
			}
			if candBoxes > 0 {
				passRate = float64(int(float64(j.Counts.AcceptedBoxes)/float64(candBoxes)*10000+0.5)) / 10000
			}
			fm := &FunnelMetrics{
				NGTotal:          j.Counts.TargetTotal,
				DetectedImages:   detImgs,
				DetectionRate:    detRate,
				CandidateBoxes:   candBoxes,
				AvgBoxesPerImage: avgPerImg,
				VLMKeptBoxes:     j.Counts.AcceptedBoxes,
				VLMPassRate:      passRate,
				VLMDroppedBoxes:  j.Counts.RejectedBoxes,
				NeedsReviewBoxes: j.Counts.NeedsReviewBoxes,
				ImagesWithLabels: j.Counts.ImagesWithBoxes,
				MasksGenerated:   j.Counts.MaskCount,
				FlaggedImages:    j.Counts.FlaggedImages,
				TiltImages:       tiltByJob[j.ID],
				IncompleteImages: incompByJob[j.ID],
				OKTotal:          j.Counts.OKSamples,
				OKUnique:         j.Counts.OKSamples,
			}
			if j.DataCheck != nil {
				fm.OKTotal = j.DataCheck.OKTotal
				fm.OKUnique = j.DataCheck.OKUnique
				fm.OKDuplicatesRemoved = j.DataCheck.OKDuplicatesRemoved
			}
			if j.Calibration != nil {
				fm.OKRecheckFPImages = j.Calibration.OKRecheckFPImages
				fm.OKRecheckFPBoxes = j.Calibration.OKRecheckFPBoxes
			}
			j.Funnel = fm
		}
	}
	return nil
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
	case "needs_review":
		where += " AND EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce(b->>'review_status', '') = 'needs_review')"
	case "vlm_conflict":
		where += " AND EXISTS (SELECT 1 FROM jsonb_array_elements(ji.boxes) b WHERE coalesce(b->>'review_status', '') = 'vlm_conflict')"
	case TriageBucketP0Leak, TriageBucketP1Suspect, TriageBucketP2YoloFP, TriageBucketP2YoloOK, TriageBucketP3OK:
		where += " AND ji.triage_bucket = " + add(q.Filter)
	case "flagged":
		where += " AND jsonb_array_length(ji.image_flags) > 0"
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
	case "risk_desc":
		orderBy = "ji.risk_score DESC, ji.position ASC"
	case "score_desc":
		orderBy = `(SELECT max((e.v->>'max_score')::double precision)
			FROM jsonb_each(coalesce(ji.step_outputs, '{}'::jsonb)) AS e(k, v)
			WHERE e.v ? 'max_score' AND jsonb_typeof(e.v->'max_score') = 'number') DESC NULLS LAST, ji.position ASC`
	default:
		return nil, 0, &Error{Kind: ErrBadRequest, Message: "sort 参数只能是 position、score_desc 或 risk_desc"}
	}

	var total int
	if err := s.db.QueryRow(ctx, "SELECT count(*) FROM prelabel_job_images ji WHERE "+where, args...).Scan(&total); err != nil {
		return nil, 0, err
	}
	rows, err := s.db.Query(ctx, `SELECT ji.id, ji.job_id, ji.dataset_id, coalesce(d.name, jd.dataset_name, ''),
			ji.image_id, ji.position, ji.rel_path, ji.file_name, ji.width, ji.height, ji.role, ji.status,
			ji.last_step_index, ji.error, ji.boxes, ji.step_outputs, ji.image_verdict,
			ji.heatmap_path, ji.raw_heatmap_path,
			ji.nearest_ok_dataset_id, ji.nearest_ok_image_id, ji.nearest_ok_score,
			ji.image_flags, ji.pose_summary, ji.complete_summary, ji.vlm_records,
			ji.domain_group, ji.route_flags, ji.triage_bucket, ji.risk_score, ji.updated_at
		FROM prelabel_job_images ji
		LEFT JOIN datasets d ON d.id = ji.dataset_id
		LEFT JOIN prelabel_job_datasets jd ON jd.job_id = ji.job_id AND jd.dataset_id = ji.dataset_id
		WHERE `+where+` ORDER BY `+orderBy+` LIMIT `+add(limit)+` OFFSET `+add(q.Offset), args...)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	items := []JobImage{}
	imgIDs := []int64{}
	for rows.Next() {
		var it JobImage
		if err := rows.Scan(&it.ID, &it.JobID, &it.DatasetID, &it.DatasetName,
			&it.ImageID, &it.Position, &it.RelPath, &it.FileName, &it.Width, &it.Height, &it.Role,
			&it.Status, &it.LastStepIndex, &it.Error, &it.Boxes, &it.StepOutputs, &it.ImageVerdict,
			&it.HeatmapPath, &it.RawHeatmapPath,
			&it.NearestOKDatasetID, &it.NearestOKImageID, &it.NearestOKScore,
			&it.ImageFlags, &it.PoseSummary, &it.CompleteSummary, &it.VLMRecords,
			&it.DomainGroup, &it.RouteFlags, &it.TriageBucket, &it.RiskScore, &it.UpdatedAt); err != nil {
			return nil, 0, err
		}
		if it.Boxes == nil {
			it.Boxes = []Box{}
		}
		if it.ImageFlags == nil {
			it.ImageFlags = []ImageFlag{}
		}
		if it.VLMRecords == nil {
			it.VLMRecords = []VLMBoxRecord{}
		}
		it.MaxScore, _ = extractStepAnomalyMeta(it.StepOutputs)
		it.UpdatedAt = it.UpdatedAt.UTC()
		items = append(items, it)
		imgIDs = append(imgIDs, it.ID)
	}
	if err := rows.Err(); err != nil {
		return nil, 0, err
	}

	// Hydrate source_boxes from the active annotation's source_ann_id (for 5-panel candidate vs labeled view).
	if len(imgIDs) > 0 {
		var srcAnnID *int64
		_ = s.db.QueryRow(ctx, `SELECT a.source_ann_id FROM prelabel_jobs j
			JOIN prelabel_job_annotations a ON a.id = j.active_annotation_id
			WHERE j.id = $1`, jobID).Scan(&srcAnnID)
		if srcAnnID != nil && *srcAnnID > 0 {
			srows, serr := s.db.Query(ctx, `SELECT job_image_id, boxes
				FROM prelabel_job_annotation_images
				WHERE annotation_id = $1 AND job_image_id = ANY($2)`, *srcAnnID, imgIDs)
			if serr == nil {
				srcMap := map[int64][]Box{}
				for srows.Next() {
					var jid int64
					var bs []Box
					if srows.Scan(&jid, &bs) == nil {
						srcMap[jid] = bs
					}
				}
				srows.Close()
				for i := range items {
					if sb, ok := srcMap[items[i].ID]; ok {
						items[i].SourceBoxes = sb
					}
				}
			}
		}
	}
	return items, total, nil
}

// OpenJobArtifact opens a mask PNG, heatmap PNG, or 3-image VLM review panel JPEG belonging to a job.
func (s *Service) OpenJobArtifact(jobID int64, kind, file string) (*os.File, os.FileInfo, error) {
	if kind != "masks" && kind != "heatmaps" && kind != "review_panels" && kind != "step_images" {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "不支持的产物类型"}
	}
	return s.openJobSubdirFile(jobID, kind, file)
}

// OpenAgentJobArtifact opens a job artifact needed by a downstream compute node step
// (including step_images, step_ok_images, masks, and raw_heatmaps).
func (s *Service) OpenAgentJobArtifact(jobID int64, kind, file string) (*os.File, os.FileInfo, error) {
	if kind != "masks" && kind != "heatmaps" && kind != "raw_heatmaps" && kind != "step_images" && kind != "step_ok_images" {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "不支持的产物类型"}
	}
	return s.openJobSubdirFile(jobID, kind, file)
}

func (s *Service) openJobSubdirFile(jobID int64, kind, file string) (*os.File, os.FileInfo, error) {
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

// ---- Go-side VLM, box_filter & resident-service batch runners & step advancement ----

func stepBoundServiceID(steps []PipelineStep, bindings map[string]int64, stepIdx int) int64 {
	if stepIdx < 0 || stepIdx >= len(steps) ||
		steps[stepIdx].Model == ModelOpenCV ||
		steps[stepIdx].Model == ModelBoxFilter ||
		steps[stepIdx].Model == ModelResultMerge ||
		steps[stepIdx].Model == ModelYOLO ||
		steps[stepIdx].Model == ModelDomainGroup ||
		steps[stepIdx].Model == ModelIfElse {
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
	if st.Disabled {
		s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
			summary := StepSummary{StepIndex: stepIdx, Model: st.Model, Status: StatusSkipped}
			release()
			s.advanceStep(context.Background(), jobID, stepIdx, summary)
		})
		return
	}
	if len(st.RouteGuards) > 0 {
		if routed, _, rerr := s.skipUnroutedImagesForStep(context.Background(), jobID, stepIdx, st); rerr == nil && routed == 0 {
			s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
				summary := StepSummary{StepIndex: stepIdx, Model: st.Model, Status: StatusSkipped}
				release()
				s.advanceStep(context.Background(), jobID, stepIdx, summary)
			})
			return
		}
	}
	if st.Model == ModelIfElse {
		s.launchIfElseStep(jobID, stepIdx)
		return
	}
	if st.Model == ModelVLM {
		s.launchVLMStep(jobID, stepIdx)
		return
	}
	if st.Model == ModelBoxFilter {
		s.launchBoxFilterStep(jobID, stepIdx)
		return
	}
	if st.Model == ModelResultMerge {
		s.launchResultMergeStep(jobID, stepIdx)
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
	rows, err := s.db.Query(ctx, `SELECT id, current_step_index, stage, pipeline, service_bindings FROM prelabel_jobs WHERE status IN ('queued', 'running')`)
	if err != nil {
		return
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		var idx int
		var stage string
		var steps []PipelineStep
		var bindings map[string]int64
		if rows.Scan(&id, &idx, &stage, &steps, &bindings) != nil {
			continue
		}
		if stage == "vlm_relabeling" {
			// Standalone VLM relabeling parameters are not persisted in pipeline steps; fail cleanly so user can re-trigger.
			s.failJob(id, "服务重启导致 VLM 独立打标中断，请重新发起 VLM 审核打标签", "")
			continue
		}
		if idx >= 0 && idx < len(steps) {
			if steps[idx].Disabled || steps[idx].Model == ModelIfElse {
				s.dispatchStep(id, idx, steps, bindings)
			} else if steps[idx].Model == ModelVLM {
				s.launchVLMStep(id, idx)
			} else if steps[idx].Model == ModelBoxFilter {
				s.launchBoxFilterStep(id, idx)
			} else if steps[idx].Model == ModelResultMerge {
				s.launchResultMergeStep(id, idx)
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

func (s *Service) launchBoxFilterStep(jobID int64, stepIdx int) {
	s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
		s.runBoxFilterStep(ctx, jobID, stepIdx, release)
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

	// If anomaly model and job provides OK images:
	// - When bound service has an empty bank, seed its memory bank (falling back to per-request OK bytes).
	// - When step explicitly consumes OpenCV-preprocessed OK samples while service already has a bank,
	//   pass the preprocessed OK samples per-request so the service doesn't compare cropped targets against raw OK bank.
	spec, _ := FindModelSpec(step.Model)
	type okRef struct{ id, did, iid int64 }
	var seededRefs []okRef
	var perReqOKBytes [][]byte
	var stepCalib *CalibrationInfo
	hasPreprocessedOK := step.OKSamplesSourceStep != nil && *step.OKSamplesSourceStep >= 0
	if spec.NeedsOKSamples && (svc.MemoryBankSize == 0 || hasPreprocessedOK) {
		okRows, okErr := s.db.Query(ctx, `SELECT id, dataset_id, image_id FROM prelabel_job_images
			WHERE job_id = $1 AND role <> 'target' ORDER BY position LIMIT 200`, jobID)
		if okErr == nil {
			var refs []okRef
			for okRows.Next() {
				var r okRef
				if okRows.Scan(&r.id, &r.did, &r.iid) == nil {
					refs = append(refs, r)
				}
			}
			okRows.Close()
			if len(refs) > 0 {
				var okBytes [][]byte
				var loadedRefs []okRef
				for _, r := range refs {
					raw, rerr := s.readOKSampleBytes(ctx, jobID, r.id, r.did, r.iid, step.OKSamplesSourceStep)
					if rerr == nil && len(raw) > 0 {
						okBytes = append(okBytes, raw)
						loadedRefs = append(loadedRefs, r)
					}
				}
				if len(okBytes) > 0 {
					if svc.MemoryBankSize == 0 {
						if cal, mbErr := s.callServiceMemoryBank(ctx, svc, apiKey, okBytes); mbErr == nil {
							seededRefs = loadedRefs
							stepCalib = cal
						} else if len(okBytes) > 40 {
							perReqOKBytes = okBytes[:40]
							seededRefs = loadedRefs[:40]
						} else {
							perReqOKBytes = okBytes
							seededRefs = loadedRefs
						}
					} else if hasPreprocessedOK {
						if len(okBytes) > 40 {
							perReqOKBytes = okBytes[:40]
							seededRefs = loadedRefs[:40]
						} else {
							perReqOKBytes = okBytes
							seededRefs = loadedRefs
						}
					}
				}
			}
		}
	}

	if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, step); err != nil {
		s.failJob(jobID, "处理常驻服务步骤分支路由失败："+err.Error(), "")
		return
	}

	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, width, height, boxes, step_outputs
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待预标注图片失败："+err.Error(), "")
		return
	}
	type workItem struct {
		id, datasetID, imageID int64
		width, height          *int
		boxes                  []Box
		points                 [][2]float64
		stepImageFile          string
		activeTF               *CoordTransform
	}
	items := []workItem{}
	for rows.Next() {
		var w workItem
		var stepOuts map[string]json.RawMessage
		if rows.Scan(&w.id, &w.datasetID, &w.imageID, &w.width, &w.height, &w.boxes, &stepOuts) == nil {
			if step.BoxesSourceStep != nil && *step.BoxesSourceStep >= 0 {
				if bs, ok := extractStepBoxes(stepOuts, *step.BoxesSourceStep); ok {
					w.boxes = bs
				} else {
					w.boxes = []Box{}
				}
			}
			if step.PointsSourceStep != nil && *step.PointsSourceStep >= 0 {
				w.points = extractStepPoints(stepOuts, *step.PointsSourceStep)
			} else if stepIdx > 0 && len(stepOuts) > 0 {
				w.points = extractStepPoints(stepOuts, stepIdx-1)
			}
			if step.ImageSourceStep != nil && *step.ImageSourceStep >= 0 {
				w.stepImageFile = extractStepOutputImage(stepOuts, *step.ImageSourceStep)
				w.activeTF = extractStepCumulativeTransform(stepOuts, *step.ImageSourceStep)
				if w.activeTF != nil && !w.activeTF.IsIdentity() {
					if w.activeTF.SrcSize[0] <= 0 && w.width != nil && *w.width > 0 {
						w.activeTF.SrcSize[0] = *w.width
					}
					if w.activeTF.SrcSize[1] <= 0 && w.height != nil && *w.height > 0 {
						w.activeTF.SrcSize[1] = *w.height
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
		var imgBytes []byte
		var rerr error
		usedStepImage := false
		if it.stepImageFile != "" {
			imgBytes, rerr = os.ReadFile(filepath.Join(s.jobDir(jobID), "step_images", it.stepImageFile))
			if rerr == nil && len(imgBytes) > 0 {
				usedStepImage = true
			}
		}
		if !usedStepImage {
			imgBytes, rerr = s.readDatasetImageBytes(ctx, it.datasetID, it.imageID)
		}
		if rerr != nil {
			_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET status = 'failed', last_step_index = $2, error = $3, updated_at = now() WHERE id = $1`,
				it.id, stepIdx, "读取图片失败："+rerr.Error())
			doneCount++
			s.updateJobProgress(jobID, doneCount)
			continue
		}

		needsWarp := usedStepImage && it.activeTF != nil && !it.activeTF.IsIdentity()
		activeIn := make([]Box, 0, len(it.boxes))
		for _, b := range it.boxes {
			if !b.Rejected {
				if needsWarp {
					if mb, ok := ForwardMapBox(b, it.activeTF); ok {
						activeIn = append(activeIn, mb)
					}
				} else {
					activeIn = append(activeIn, b)
				}
			}
		}
		inputPoints := it.points
		if needsWarp && len(inputPoints) > 0 {
			inputPoints = ForwardMapPoints(inputPoints, it.activeTF)
		}
		inputBoxesTotal += len(activeIn)

		resp, cerr := s.callServicePredictWithPoints(ctx, svc, apiKey, imgBytes, activeIn, inputPoints, step.Params, perReqOKBytes)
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
				if needsWarp {
					var origImg image.Image
					if origBytes, oerr := s.readDatasetImageBytes(ctx, it.datasetID, it.imageID); oerr == nil {
						origImg, _ = decodeImageBytes(origBytes)
						if origImg != nil && (it.activeTF.SrcSize[0] <= 0 || it.activeTF.SrcSize[1] <= 0) {
							b := origImg.Bounds()
							it.activeTF.SrcSize = [2]int{b.Dx(), b.Dy()}
						}
					}
					if warped, werr := InverseWarpHeatmapPNG(raw, origImg, it.activeTF); werr == nil && len(warped) > 0 {
						raw = warped
					} else {
						raw = nil
					}
				}
				if len(raw) > 0 && os.MkdirAll(heatmapsDir, 0o755) == nil {
					fname := fmt.Sprintf("img_%d_step_%d.png", it.id, stepIdx)
					if os.WriteFile(filepath.Join(heatmapsDir, fname), raw, 0o644) == nil {
						heatmapRel = fname
					}
				}
			}
		}
		rawHeatmapRel := ""
		if resp.RawHeatmapB64 != "" {
			if raw, derr := base64.StdEncoding.DecodeString(resp.RawHeatmapB64); derr == nil && len(raw) > 0 {
				if needsWarp {
					if warped, werr := InverseWarpRawHeatmap(raw, it.activeTF); werr == nil && len(warped) > 0 {
						raw = warped
					} else {
						raw = nil
					}
				}
				if len(raw) > 0 {
					rawHeatmapRel = s.saveRawHeatmap(jobID, it.id, stepIdx, raw)
				}
			}
		}
		var nearestOKDID, nearestOKIID *int64
		if len(seededRefs) > 0 && resp.NearestOKIndex != nil && *resp.NearestOKIndex >= 0 && *resp.NearestOKIndex < len(seededRefs) {
			r := seededRefs[*resp.NearestOKIndex]
			nearestOKDID = &r.did
			nearestOKIID = &r.iid
		}

		rawBoxes := resp.Boxes
		if rawBoxes == nil {
			rawBoxes = []Box{}
		}
		boxes := make([]Box, 0, len(rawBoxes))
		for bi, b := range rawBoxes {
			if b.SourceModel == "" {
				b.SourceModel = step.Model
			}
			b.Sources = mergeBoxSources(b.Sources, b.SourceModel)
			if needsWarp {
				mb, ok := InverseMapBox(b, it.activeTF)
				if !ok {
					continue
				}
				b = mb
			}
			maskSaved := false
			if bi < len(resp.MasksB64) && resp.MasksB64[bi] != "" {
				if raw, derr := base64.StdEncoding.DecodeString(resp.MasksB64[bi]); derr == nil && len(raw) > 0 {
					writeMask := true
					if needsWarp {
						if warpedPNG, newRLE, newArea, tightBB, wok := InverseWarpMaskPNG(raw, it.activeTF); wok && len(warpedPNG) > 0 {
							raw = warpedPNG
							b.MaskRLE = newRLE
							b.MaskArea = newArea
							b.X1, b.Y1, b.X2, b.Y2 = tightBB[0], tightBB[1], tightBB[2], tightBB[3]
						} else {
							writeMask = false
						}
					}
					if writeMask && os.MkdirAll(masksDir, 0o755) == nil {
						fname := fmt.Sprintf("img_%d_step_%d_box_%d.png", it.id, stepIdx, len(boxes))
						if os.WriteFile(filepath.Join(masksDir, fname), raw, 0o644) == nil {
							b.MaskPath = fname
							masksTotal++
							maskSaved = true
						}
					}
				}
			}
			if needsWarp && !maskSaved {
				b.MaskRLE = nil
				b.MaskArea = 0
				b.MaskPath = ""
			}
			boxes = append(boxes, b)
		}
		outputBoxesTotal += len(boxes)

		outPoints := resp.Points
		if needsWarp && len(outPoints) > 0 {
			outPoints = InverseMapPoints(outPoints, it.activeTF)
		}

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
		if len(outPoints) > 0 {
			stepSnapMap["points"] = outPoints
		}
		if heatmapRel != "" {
			stepSnapMap["heatmap_path"] = heatmapRel
		}
		if rawHeatmapRel != "" {
			stepSnapMap["raw_heatmap_path"] = rawHeatmapRel
		}
		if len(resp.Scalars) > 0 {
			stepSnapMap["scalars"] = resp.Scalars
		}
		stepSnap, _ := json.Marshal(stepSnapMap)
		storeW, storeH := resp.Width, resp.Height
		if needsWarp || usedStepImage {
			if it.activeTF != nil && it.activeTF.SrcSize[0] > 0 && it.activeTF.SrcSize[1] > 0 {
				storeW, storeH = it.activeTF.SrcSize[0], it.activeTF.SrcSize[1]
			} else {
				storeW, storeH = 0, 0
			}
		}
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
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
			WHERE id = $1 AND job_id = $13`,
			it.id, stepIdx, finalBoxes, strconv.Itoa(stepIdx), stepSnap, heatmapRel, rawHeatmapRel,
			nearestOKDID, nearestOKIID, resp.NearestOKScore, storeW, storeH, jobID)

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
		Calibration:    stepCalib,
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
	reviewProtocol := strings.ToLower(strings.TrimSpace(strParam(step.Params, "review_protocol", "strict_3img")))
	if reviewProtocol == "" {
		reviewProtocol = "strict_3img"
	}
	detectPrompt := strParam(step.Params, "detect_prompt", "")
	coordFormat := strParam(step.Params, "coord_format", "auto")
	multiImage := boolParam(step.Params, "multi_image", false)
	maxBoxes := intParam(step.Params, "max_boxes", 20)
	hint := strParam(step.Params, "hint", "")
	objectContext := strings.TrimSpace(strParam(step.Params, "object_context", ""))
	if objectContext == "" {
		objectContext = strings.TrimSpace(hint)
	}
	allowedLabels := strSliceParam(step.Params, "allowed_labels")
	closedTypes := strSliceParam(step.Params, "types")
	if len(closedTypes) == 0 {
		closedTypes = strSliceParam(step.Params, "defect_types")
	}
	if len(closedTypes) == 0 {
		closedTypes = allowedLabels
	}
	closedTypes = ResolveDefectTypes(closedTypes)

	useOKRef := boolParam(step.Params, "use_ok_reference", true)
	disableThinking := boolParam(step.Params, "disable_thinking", true)
	cloudMode := strings.ToLower(strings.TrimSpace(strParam(step.Params, "cloud_mode", "off")))
	if cloudMode == "" {
		cloudMode = "off"
	}
	if cloudMode != "off" && cloudMode != "low" && cloudMode != "all" {
		s.failJob(jobID, "VLM 步骤的 cloud_mode 只能是 off、low 或 all", "")
		return
	}
	cloudConfThr := floatParamVal(step.Params, "cloud_conf_threshold", 0.70)
	var cloudCfg *VLMRuntimeConfig
	if cid := int64(intParam(step.Params, "cloud_preset_id", 0)); cid > 0 {
		cc, cerr := s.resolveVLMConfig(ctx, map[string]any{"preset_id": cid})
		if cerr != nil {
			s.failJob(jobID, "云端兜底 VLM 预设无效："+cerr.Error(), "")
			return
		}
		cloudCfg = &cc
	} else if cloudMode == "all" {
		s.failJob(jobID, "VLM 步骤配置 cloud_mode=all 时必须指定云端 VLM 预设", "")
		return
	}

	wholeImageMode := boolParam(step.Params, "whole_image_mode", false)
	dropRejected := boolParam(step.Params, "drop_rejected", true)
	preserveLabels := boolParam(step.Params, "preserve_labels", false)
	fixedLabel := strings.TrimSpace(strParam(step.Params, "fixed_label", ""))
	cropExpand := floatParamVal(step.Params, "crop_expand", defaultCropExpand)
	minCropPx := intParam(step.Params, "min_crop_px", defaultMinCropPx)
	usePseudoOKRef := boolParam(step.Params, "use_pseudo_ok_ref", false)
	workers := intParam(step.Params, "workers", 4)
	if workers < 1 {
		workers = 1
	}
	if workers > 16 {
		workers = 16
	}
	votes := intParam(step.Params, "votes", cfg.Votes)
	if votes < 1 {
		votes = 1
	}

	strictOpts := StrictVLMOptions{
		Primary:            cfg,
		Cloud:              cloudCfg,
		CloudMode:          cloudMode,
		CloudConfThreshold: cloudConfThr,
		ReviewProtocol:     reviewProtocol,
		CropExpand:         cropExpand,
		MinCropPx:          minCropPx,
		KeepRejected:       !dropRejected,
		PreserveLabel:      preserveLabels,
		FixedLabel:         fixedLabel,
		Types:              closedTypes,
		ObjectContext:      objectContext,
		Votes:              votes,
		DisableThinking:    disableThinking,
		MaxTokens:          600,
	}

	stageName := "vlm_reviewing"
	if vlmMode == "detect" || vlmMode == "ground" || vlmMode == "point" {
		stageName = "vlm_detecting"
	}
	_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = $3, started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx, stageName)

	// Load OK reference pool (supports per-NG nearest-OK matching in strict_3img mode)
	// plus explicit job-level reference image for legacy / detect / whole_image modes.
	// When VLM consumes an OpenCV-preprocessed image, prefer matching preprocessed step_ok_images if present.
	var okSrcStep *int
	if step.OKSamplesSourceStep != nil && *step.OKSamplesSourceStep >= 0 {
		okSrcStep = step.OKSamplesSourceStep
	} else if step.ImageSourceStep != nil && *step.ImageSourceStep >= 0 && *step.ImageSourceStep < len(j.Pipeline) {
		if j.Pipeline[*step.ImageSourceStep].ProcessOKSamples || usePseudoOKRef {
			okSrcStep = step.ImageSourceStep
		}
	}
	var okPool []okRefCandidate
	var refImg image.Image
	hasRealOKPool := false
	if useOKRef {
		okPool = s.loadOKRefPool(ctx, jobID, okSrcStep)
		hasRealOKPool = len(okPool) > 0
		if len(okPool) == 0 && usePseudoOKRef {
			okPool = s.loadPseudoOKRefPool(ctx, jobID, okSrcStep)
		}
		if j.ReferenceDatasetID != nil && j.ReferenceImageID != nil {
			hasRealOKPool = true
			for i := range okPool {
				if okPool[i].imageID == *j.ReferenceImageID {
					refImg = okPool[i].img
					break
				}
			}
			if refImg == nil {
				var refJobImgID int64
				_ = s.db.QueryRow(ctx, `SELECT id FROM prelabel_job_images
					WHERE job_id = $1 AND dataset_id = $2 AND image_id = $3 LIMIT 1`,
					jobID, *j.ReferenceDatasetID, *j.ReferenceImageID).Scan(&refJobImgID)
				if data, rerr := s.readOKSampleBytes(ctx, jobID, refJobImgID, *j.ReferenceDatasetID, *j.ReferenceImageID, okSrcStep); rerr == nil {
					if img, derr := decodeImageBytes(data); derr == nil {
						scaled := resizeProportionalRGBA(img, vlmFullMaxSide)
						refImg = scaled
						okPool = append([]okRefCandidate{{
							jobImgID:  refJobImgID,
							datasetID: *j.ReferenceDatasetID,
							imageID:   *j.ReferenceImageID,
							fileName:  fmt.Sprintf("ok_%d", *j.ReferenceImageID),
							img:       scaled,
							desc:      ComputeCompactVisualDescriptor(scaled),
						}}, okPool...)
					}
				}
			}
		} else if len(okPool) > 0 {
			refImg = okPool[0].img
		}
	}

	panelsDir := filepath.Join(s.jobDir(jobID), "review_panels")
	_ = os.MkdirAll(panelsDir, 0o755)

	if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, step); err != nil {
		s.failJob(jobID, "处理 VLM 分支路由失败："+err.Error(), "")
		return
	}

	var preDone int
	_ = s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index >= $2`, jobID, stepIdx).Scan(&preDone)
	if preDone > 0 {
		s.updateJobProgress(jobID, preDone)
	}

	// Load target images needing this step.
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, width, height, boxes, step_outputs, nearest_ok_dataset_id, nearest_ok_image_id, domain_group
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待审核图片失败："+err.Error(), "")
		return
	}
	type workItem struct {
		id, datasetID, imageID int64
		width, height          *int
		boxes                  []Box
		nearestOKDatasetID     *int64
		nearestOKImageID       *int64
		domainGroup            string
		stepImageFile          string
		activeTF               *CoordTransform
	}
	items := []workItem{}
	for rows.Next() {
		var w workItem
		var stepOuts map[string]json.RawMessage
		if scanErr := rows.Scan(&w.id, &w.datasetID, &w.imageID, &w.width, &w.height, &w.boxes, &stepOuts, &w.nearestOKDatasetID, &w.nearestOKImageID, &w.domainGroup); scanErr == nil {
			if step.BoxesSourceStep != nil && *step.BoxesSourceStep >= 0 {
				if bs, ok := extractStepBoxes(stepOuts, *step.BoxesSourceStep); ok {
					w.boxes = bs
				} else {
					w.boxes = []Box{}
				}
			}
			if step.ImageSourceStep != nil && *step.ImageSourceStep >= 0 {
				w.stepImageFile = extractStepOutputImage(stepOuts, *step.ImageSourceStep)
				w.activeTF = extractStepCumulativeTransform(stepOuts, *step.ImageSourceStep)
				if w.activeTF != nil && !w.activeTF.IsIdentity() {
					if w.activeTF.SrcSize[0] <= 0 && w.width != nil && *w.width > 0 {
						w.activeTF.SrcSize[0] = *w.width
					}
					if w.activeTF.SrcSize[1] <= 0 && w.height != nil && *w.height > 0 {
						w.activeTF.SrcSize[1] = *w.height
					}
				}
			}
			items = append(items, w)
		}
	}
	rows.Close()

	var (
		wg               sync.WaitGroup
		mu               sync.Mutex
		doneCount        = preDone
		inputBoxes       int
		acceptedBoxes    int
		rejectedBoxes    int
		needsReviewBoxes int
		flaggedImages    int
		fatalErr         error
	)
	workCh := make(chan workItem)

	workerFn := func() {
		defer wg.Done()
		for it := range workCh {
			if ctx.Err() != nil {
				return
			}
			// Fast-path: in review mode without whole_image_mode, images with 0 active boxes
			// need no VLM API call — skip redundant NAS image downloads & JPEG decoding.
			if vlmMode != "detect" && vlmMode != "ground" && vlmMode != "point" && vlmMode != "whole_image" && !wholeImageMode {
				hasActive := false
				for _, b := range it.boxes {
					if !b.Rejected {
						hasActive = true
						break
					}
				}
				if !hasActive {
					stepKey := strconv.Itoa(stepIdx)
					stepSnap, _ := json.Marshal(map[string]any{
						"model":           ModelVLM,
						"mode":            vlmMode,
						"review_protocol": reviewProtocol,
						"boxes":           []Box{},
						"image_flags":     []ImageFlag{},
					})
					_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
						SET status = 'done', last_step_index = $2, error = '', boxes = $3,
							step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
							image_flags = $6,
							pose_summary = NULL,
							complete_summary = NULL,
							vlm_records = $7,
							updated_at = now()
						WHERE id = $1`,
						it.id, stepIdx, []Box{}, stepKey, stepSnap, []ImageFlag{}, []VLMBoxRecord{})
					mu.Lock()
					doneCount++
					cur := doneCount
					mu.Unlock()
					s.updateJobProgress(jobID, cur)
					continue
				}
			}
			var imgBytes []byte
			var err error
			usedStepImage := false
			if it.stepImageFile != "" {
				imgBytes, err = os.ReadFile(filepath.Join(s.jobDir(jobID), "step_images", it.stepImageFile))
				if err == nil && len(imgBytes) > 0 {
					usedStepImage = true
				}
			}
			if !usedStepImage {
				imgBytes, err = s.readDatasetImageBytes(ctx, it.datasetID, it.imageID)
			}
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

			needsWarp := usedStepImage && it.activeTF != nil && !it.activeTF.IsIdentity()

			// Active non-rejected input boxes.
			activeIn := make([]Box, 0, len(it.boxes))
			for _, b := range it.boxes {
				if !b.Rejected {
					if needsWarp {
						if mb, ok := ForwardMapBox(b, it.activeTF); ok {
							activeIn = append(activeIn, mb)
						}
					} else {
						activeIn = append(activeIn, b)
					}
				}
			}

			var (
				outBoxes   []Box
				outPoints  [][2]float64
				imgVerdict *ImageVerdict
				imgErr     string
				imgFlags   = []ImageFlag{}
				poseSum    *VLMPose
				compSum    *VLMComplete
				vlmRecs    = []VLMBoxRecord{}
				matchedDID *int64
				matchedIID *int64
				matchedSc  *float64
			)
			localIn, localAcc, localRej, localNeedsRev := len(activeIn), 0, 0, 0

			wholeHint := strings.TrimSpace(hint)
			if wholeHint == "" {
				wholeHint = objectContext
			}
			wholeMulti := multiImage || reviewProtocol == "context_3img" || reviewProtocol == "strict_3img"
			resolveWholeRef := func() image.Image {
				if !useOKRef || !hasRealOKPool {
					return nil
				}
				if len(okPool) > 0 || it.nearestOKImageID != nil {
					if r, _, _, _, _ := s.resolveNearestOKForTargetInDomain(ctx, jobID, okSrcStep, okPool, targetImg, it.nearestOKDatasetID, it.nearestOKImageID, it.domainGroup, it.datasetID, it.imageID); r != nil {
						return r
					}
				}
				return refImg
			}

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
				v, verr := s.reviewWholeImageWithVLMFull(ctx, cfg, targetImg, resolveWholeRef(), wholeHint, allowedLabels, wholeMulti, disableThinking)
				if verr != nil {
					imgErr = verr.Error()
				} else {
					imgVerdict = &v
				}
				outBoxes = []Box{}
			default:
				if len(activeIn) == 0 && wholeImageMode {
					v, verr := s.reviewWholeImageWithVLMFull(ctx, cfg, targetImg, resolveWholeRef(), wholeHint, allowedLabels, wholeMulti, disableThinking)
					if verr != nil {
						imgErr = verr.Error()
					} else {
						imgVerdict = &v
					}
					outBoxes = []Box{}
				} else if len(activeIn) > 0 && reviewProtocol == "legacy_collage" {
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
							if !preserveLabels {
								if fixedLabel != "" {
									nb.Label = fixedLabel
								} else {
									nb.Label = v.Type
								}
								nb.Score = v.Confidence
							}
							nb.Rejected = false
							nb.ReviewStatus = ReviewStatusVLMLabeled
							localAcc++
							outBoxes = append(outBoxes, nb)
						} else if !dropRejected {
							nb.Rejected = false
							nb.ReviewStatus = ReviewStatusVLMConflict
							vcp.ReviewStatus = ReviewStatusVLMConflict
							nb.VLM = &vcp
							localAcc++
							localRej++
							localNeedsRev++
							outBoxes = append(outBoxes, nb)
						} else {
							nb.Rejected = true
							nb.ReviewStatus = ReviewStatusVLMDropped
							localRej++
							// Keep marked rejected so job detail can display VLM rejected boxes, while review export filters rejected=true.
							outBoxes = append(outBoxes, nb)
						}
					}
				} else if len(activeIn) > 0 {
					// Default industrial protocols: strict_3img or context_3img (3 independent images + fixed system prompt + pose/complete flags).
					var chosenRef image.Image
					var chosenRefFile string
					if useOKRef && (len(okPool) > 0 || it.nearestOKImageID != nil) {
						chosenRef, chosenRefFile, matchedDID, matchedIID, matchedSc = s.resolveNearestOKForTargetInDomain(ctx, jobID, okSrcStep, okPool, targetImg, it.nearestOKDatasetID, it.nearestOKImageID, it.domainGroup, it.datasetID, it.imageID)
					}
					outBoxes = make([]Box, 0, len(activeIn))
					vlmRecs = make([]VLMBoxRecord, 0, len(activeIn))
					for bi, b := range activeIn {
						if ctx.Err() != nil {
							return
						}
						boxNo := bi + 1
						verdict, rec, panelJPG := s.reviewBoxStrict3Image(ctx, strictOpts, targetImg, chosenRef, chosenRefFile, b, boxNo)
						if len(panelJPG) > 0 {
							fname := fmt.Sprintf("img_%d_step_%d_b%d.jpg", it.id, stepIdx, boxNo)
							if os.WriteFile(filepath.Join(panelsDir, fname), panelJPG, 0o644) == nil {
								rec.Panel = fname
								verdict.Panel = fname
							}
						}
						vlmRecs = append(vlmRecs, rec)

						nb, acc, rej, needRev := applyStrictVLMVerdict(b, verdict, strictOpts)
						if acc {
							localAcc++
						}
						if rej {
							localRej++
						}
						if needRev {
							localNeedsRev++
						}
						outBoxes = append(outBoxes, nb)
					}
					imgFlags, poseSum, compSum = AggregateImageFlags(vlmRecs)
				} else {
					outBoxes = []Box{}
				}
			}

			if needsWarp {
				mappedOut := make([]Box, 0, len(outBoxes))
				for _, b := range outBoxes {
					if mb, ok := InverseMapBox(b, it.activeTF); ok {
						mappedOut = append(mappedOut, mb)
					}
				}
				outBoxes = mappedOut
				if len(outPoints) > 0 {
					outPoints = InverseMapPoints(outPoints, it.activeTF)
				}
			}

			stepKey := strconv.Itoa(stepIdx)
			stepSnapMap := map[string]any{
				"model":           ModelVLM,
				"mode":            vlmMode,
				"review_protocol": reviewProtocol,
				"boxes":           outBoxes,
				"image_verdict":   imgVerdict,
				"image_flags":     imgFlags,
			}
			if len(outPoints) > 0 {
				stepSnapMap["points"] = outPoints
			}
			stepSnap, _ := json.Marshal(stepSnapMap)
			if imgErr != "" {
				truncErr := truncateString(imgErr, maxErrorRunes)
				stepSnapMap["error"] = truncErr
				errSnap, _ := json.Marshal(stepSnapMap)
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
					SET status = 'failed', last_step_index = $2, error = $3,
						step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
						updated_at = now()
					WHERE id = $1`,
					it.id, stepIdx, truncErr, stepKey, errSnap)
			} else {
				_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images
					SET status = 'done', last_step_index = $2, error = '', boxes = $3,
						step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
						image_verdict = coalesce($6, image_verdict),
						image_flags = $7,
						pose_summary = $8,
						complete_summary = $9,
						vlm_records = $10,
						nearest_ok_dataset_id = coalesce(nearest_ok_dataset_id, $11),
						nearest_ok_image_id = coalesce(nearest_ok_image_id, $12),
						nearest_ok_score = coalesce(nearest_ok_score, $13),
						updated_at = now()
					WHERE id = $1`,
					it.id, stepIdx, outBoxes, stepKey, stepSnap, imgVerdict,
					imgFlags, poseSum, compSum, vlmRecs, matchedDID, matchedIID, matchedSc)
			}

			mu.Lock()
			doneCount++
			inputBoxes += localIn
			acceptedBoxes += localAcc
			rejectedBoxes += localRej
			needsReviewBoxes += localNeedsRev
			if len(imgFlags) > 0 {
				flaggedImages++
			}
			cur := doneCount
			mu.Unlock()
			s.updateJobProgress(jobID, cur)
		}
	}

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go workerFn()
	}
sendLoop:
	for _, it := range items {
		select {
		case <-ctx.Done():
			break sendLoop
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
		StepIndex:        stepIdx,
		Model:            ModelVLM,
		Status:           StatusSucceeded,
		InputBoxes:       inputBoxes,
		OutputBoxes:      acceptedBoxes,
		RejectedBoxes:    rejectedBoxes,
		NeedsReviewBoxes: needsReviewBoxes,
		FlaggedImages:    flaggedImages,
		ElapsedSeconds:   time.Since(started).Seconds(),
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
	// Persist OK calibration metadata emitted by anomaly step (Anomalib / DINOv2).
	if stepSummary.Calibration != nil {
		calCopy := *stepSummary.Calibration
		j.Calibration = &calCopy
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET calibration = $2, updated_at = now() WHERE id = $1`, jobID, calCopy)
	}

	nextIdx := stepIdx + 1
	for nextIdx < len(j.Pipeline) && j.Pipeline[nextIdx].Disabled {
		skipSummary := StepSummary{
			StepIndex: nextIdx,
			Model:     j.Pipeline[nextIdx].Model,
			Status:    StatusSkipped,
		}
		skipUpdated := false
		for i := range j.Summary.Steps {
			if j.Summary.Steps[i].StepIndex == nextIdx {
				j.Summary.Steps[i] = skipSummary
				skipUpdated = true
				break
			}
		}
		if !skipUpdated {
			j.Summary.Steps = append(j.Summary.Steps, skipSummary)
		}
		nextIdx++
	}
	if nextIdx < len(j.Pipeline) {
		// Before entering a VLM review step, save a non-destructive pre-VLM snapshot (v1 · 初检定位结果)
		// so users can compare candidate vs VLM-labeled boxes (5-panel view) and re-run VLM later.
		if j.Pipeline[nextIdx].Model == ModelVLM {
			var existingCount int
			_ = s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_annotations WHERE job_id = $1`, jobID).Scan(&existingCount)
			if existingCount == 0 {
				_, _ = s.snapshotCurrentJobImages(ctx, jobID, AnnotationKindInitial, "v1 · 初检定位结果", nil, false, map[string]any{
					"before_step": nextIdx,
				}, nil, nil)
			}
		}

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

	// All pipeline steps finished -> save final annotation snapshot & auto-generate ready model review task!
	s.finalizeJob(ctx, j)
}

// finalizeJob collects final boxes + AI metadata for every target image, saves the active
// annotation version snapshot, writes summary.json, automatically creates the linked ready
// review task, and marks the job succeeded.
func (s *Service) finalizeJob(ctx context.Context, j Job) {
	if err := s.computeTriageForJob(ctx, j.ID, j.Pipeline); err != nil {
		s.failJob(j.ID, "计算 AI 分桶与风险分失败："+err.Error(), "")
		return
	}
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, status, error,
			boxes, step_outputs, image_verdict, heatmap_path,
			image_flags, pose_summary, complete_summary, vlm_records,
			domain_group, triage_bucket, risk_score
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target'
		ORDER BY position`, j.ID)
	if err != nil {
		s.failJob(j.ID, "汇总预标注结果失败："+err.Error(), "")
		return
	}
	defer rows.Close()

	reviewImages, labelCounts, err := s.collectReviewImages(j.ID, rows)
	if err != nil {
		s.failJob(j.ID, "读取预标注图片结果失败："+err.Error(), "")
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

	// Determine whether a VLM step ran and link pre-VLM v1 snapshot as source_ann_id if present.
	hasVLM := false
	var vlmTypes []string
	var vlmPrompt string
	for _, st := range j.Pipeline {
		if st.Model == ModelVLM {
			hasVLM = true
			if ts := strSliceParam(st.Params, "types"); len(ts) > 0 {
				vlmTypes = ts
			} else if ts := strSliceParam(st.Params, "defect_types"); len(ts) > 0 {
				vlmTypes = ts
			} else if ts := strSliceParam(st.Params, "allowed_labels"); len(ts) > 0 {
				vlmTypes = ts
			}
			vlmPrompt = strings.TrimSpace(strParam(st.Params, "object_context", ""))
			if vlmPrompt == "" {
				vlmPrompt = strings.TrimSpace(strParam(st.Params, "hint", ""))
			}
		}
	}
	var srcAnnID *int64
	if hasVLM {
		var firstID int64
		if s.db.QueryRow(ctx, `SELECT id FROM prelabel_job_annotations WHERE job_id = $1 ORDER BY version_no ASC LIMIT 1`, j.ID).Scan(&firstID) == nil && firstID > 0 {
			srcAnnID = &firstID
		}
	}
	finalKind := AnnotationKindInitial
	finalName := "v1 · 流水线预标注结果"
	var extraSummary map[string]any
	if hasVLM {
		finalKind = AnnotationKindVLMRelabel
		if srcAnnID != nil {
			finalName = "v2 · VLM 审核打标签"
		} else {
			finalName = "v1 · VLM 审核打标签"
		}
		j.Summary.VLMLabeled = true
		j.Summary.VLMTypes = vlmTypes
		j.Summary.VLMPrompt = vlmPrompt
		extraSummary = map[string]any{
			"vlm_types":  vlmTypes,
			"vlm_prompt": vlmPrompt,
		}
	}
	if ann, aerr := s.snapshotCurrentJobImages(ctx, j.ID, finalKind, finalName, srcAnnID, hasVLM, map[string]any{
		"preset_key": j.PresetKey,
		"steps":      len(j.Pipeline),
	}, extraSummary, genReviewID); aerr == nil && ann.Funnel != nil {
		fcp := *ann.Funnel
		j.Summary.Funnel = &fcp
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
