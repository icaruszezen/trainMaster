package cicd

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/training"
)

func (s *Service) orchestratorLoop(ctx context.Context) {
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	for {
		s.pollRunningPipelines(ctx)
		select {
		case <-ctx.Done():
			return
		case <-s.wakeCh:
		case <-ticker.C:
		}
	}
}

func (s *Service) pollRunningPipelines(ctx context.Context) {
	rows, err := s.db.Query(ctx, `SELECT c.id
		FROM cicd_pipelines c
		JOIN projects p ON p.id = c.project_id AND p.deleted_at IS NULL
		WHERE c.status = 'running'
		ORDER BY c.id`)
	if err != nil {
		if ctx.Err() == nil {
			s.log.Warn("cicd poll running pipelines", "err", err)
		}
		return
	}
	ids := []int64{}
	for rows.Next() {
		var id int64
		if rows.Scan(&id) == nil {
			ids = append(ids, id)
		}
	}
	rows.Close()

	for _, id := range ids {
		s.mu.Lock()
		if s.inFlight[id] {
			s.mu.Unlock()
			continue
		}
		s.inFlight[id] = true
		s.mu.Unlock()

		s.wg.Add(1)
		go func(cicdID int64) {
			defer s.wg.Done()
			defer func() {
				s.mu.Lock()
				delete(s.inFlight, cicdID)
				s.mu.Unlock()
			}()
			s.stepPipeline(ctx, cicdID)
		}(id)
	}
}

func (s *Service) stepPipeline(ctx context.Context, cicdID int64) {
	detail, err := s.Get(ctx, cicdID)
	if err != nil || detail.Status != StatusRunning {
		return
	}
	p := detail.Pipeline

	// Find active round or open the next round.
	var active *Round
	for i := range detail.Rounds {
		r := &detail.Rounds[i]
		if r.Status == RoundQueued || r.Status == RoundRunning {
			active = r
			break
		}
	}
	if active == nil {
		if p.CurrentRound >= p.TargetMaxRounds {
			s.completePipeline(ctx, p.ID, "已完成设定的全部迭代轮次")
			return
		}
		nr, err := s.openNextRound(ctx, p)
		if err != nil {
			s.failPipelineOnly(ctx, p.ID, "创建新一轮迭代记录失败："+err.Error(), "")
			return
		}
		active = &nr
	}

	switch active.Stage {
	case "", StageClassProfiling:
		s.execClassProfiling(ctx, p, *active)
	case StageBaselineEval:
		s.execBaselineEval(ctx, p, *active)
	case StagePrelabeling:
		s.execPrelabeling(ctx, p, *active)
	case StageVLMLabeling:
		s.execVLMLabeling(ctx, p, *active)
	case StageWaitingReview:
		// Waiting for user ApproveRound.
	case StageMergingDataset:
		s.execMergingDataset(ctx, p, detail.Rounds, *active)
	case StageBuildingDataVersion:
		s.execBuildingDataVersion(ctx, p, detail.Rounds, *active)
	case StageTraining:
		s.execTraining(ctx, p, *active)
	case StageEvaluating:
		s.execEvaluating(ctx, p, detail.Rounds, *active)
	case StageExporting:
		s.execExporting(ctx, p, *active)
	case StageCompleted:
		s.finishRoundAndCheckLoop(ctx, p, *active)
	}
}

func (s *Service) openNextRound(ctx context.Context, p Pipeline) (Round, error) {
	nextNo := p.CurrentRound + 1
	inputModel := p.CurrentModelID
	if inputModel == nil {
		inputModel = p.InitialModelID
	}
	var roundID int64
	err := s.db.QueryRow(ctx, `INSERT INTO cicd_rounds (
			cicd_id, round_no, status, stage, input_model_id, started_at
		) VALUES ($1, $2, 'running', $3, $4, now()) RETURNING id`,
		p.ID, nextNo, StageClassProfiling, inputModel).Scan(&roundID)
	if err != nil {
		return Round{}, err
	}
	_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET current_round = $2, updated_at = now() WHERE id = $1`, p.ID, nextNo)
	row := s.db.QueryRow(ctx, `SELECT `+roundSelectCols+` FROM cicd_rounds r WHERE r.id = $1`, roundID)
	return scanRound(row)
}

func (s *Service) execClassProfiling(ctx context.Context, p Pipeline, r Round) {
	if p.VLMRelabelConfig.AutoSummarizeProfiles && s.projects != nil && s.prelabel != nil {
		profiles, err := s.projects.ListClassProfiles(ctx, p.ProjectID)
		if err == nil {
			missingWithData := []string{}
			for _, prof := range profiles {
				if !slices.Contains(p.VLMRelabelConfig.EnabledClasses, prof.ClassName) {
					continue
				}
				if prof.HasProfile {
					continue
				}
				if ov, ok := p.VLMRelabelConfig.ClassOverrides[prof.ClassName]; ok &&
					(strings.TrimSpace(ov.VisualDescription) != "" || strings.TrimSpace(ov.DisplayName) != "") {
					continue
				}
				if prof.LabeledObjectCount > 0 {
					missingWithData = append(missingWithData, prof.ClassName)
				}
			}
			if len(missingWithData) > 0 {
				disableThinking := p.VLMRelabelConfig.DisableThinking
				_, serr := s.prelabel.SummarizeProjectClassProfiles(ctx, prelabel.SummarizeClassProfilesInput{
					ProjectID:       p.ProjectID,
					ClassNames:      missingWithData,
					VLMPresetID:     p.VLMRelabelConfig.VLMPresetID,
					SamplesPerClass: p.VLMRelabelConfig.SamplesPerClass,
					ObjectContext:   p.VLMRelabelConfig.ObjectContext,
					OnlyMissing:     true,
					DisableThinking: &disableThinking,
				})
				if serr != nil {
					// Non-fatal: log and continue with manual / class-name fallback.
					s.log.Warn("cicd auto summarize class profiles failed, falling back to manual/names",
						"cicd_id", p.ID, "round", r.RoundNo, "err", serr)
				}
			}
		}
	}

	nextStage := StagePrelabeling
	if p.EvaluationConfig.Enabled && p.BaselineEvaluationID == nil && p.InitialModelID != nil {
		nextStage = StageBaselineEval
	}
	s.setRoundStage(ctx, r.ID, nextStage)
	s.wake()
}

func (s *Service) execBaselineEval(ctx context.Context, p Pipeline, r Round) {
	if !p.EvaluationConfig.Enabled || p.InitialModelID == nil {
		s.setRoundStage(ctx, r.ID, StagePrelabeling)
		s.wake()
		return
	}
	if p.BaselineEvaluationID == nil {
		opts := p.EvaluationConfig.Options
		if (opts.Device == nil || strings.TrimSpace(*opts.Device) == "") && p.ComputeConfig.TargetDevice != "" {
			dev := NormalizeDeviceForTrainer(p.ComputeConfig.TargetDevice)
			if dev != "" {
				opts.Device = &dev
			}
		}
		evals, err := s.evaluations.Create(ctx, evaluation.CreateInput{
			ModelIDs:     []int64{*p.InitialModelID},
			Name:         fmt.Sprintf("[CI/CD #%d · 基线 M0] %s", p.ID, p.Name),
			Description:  fmt.Sprintf("模型 CI/CD 任务 #%d 初始基线锚点评估", p.ID),
			Source:       p.EvaluationConfig.Source,
			Options:      opts,
			TargetNodeID: p.ComputeConfig.TargetNodeID,
		})
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "创建基线模型评估任务失败："+err.Error(), "")
			return
		}
		if len(evals) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "创建基线模型评估任务未返回评估记录", "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET baseline_evaluation_id = $2, updated_at = now() WHERE id = $1`, p.ID, evals[0].ID)
		return
	}

	ev, err := s.evaluations.Get(ctx, *p.BaselineEvaluationID)
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "查询基线模型评估状态失败："+err.Error(), "")
		return
	}
	switch ev.Status {
	case evaluation.StatusQueued, evaluation.StatusRunning:
		return
	case evaluation.StatusFailed, evaluation.StatusCanceled:
		s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "基线模型评估失败："+ev.Error, ev.ErrorDetail)
		return
	case evaluation.StatusSucceeded:
		sum := evalSummaryFromEvaluation(ev)
		sumJSON, _ := json.Marshal(sum)
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET baseline_eval_summary = $2::jsonb, updated_at = now() WHERE id = $1`, p.ID, sumJSON)
		s.setRoundStage(ctx, r.ID, StagePrelabeling)
		s.wake()
	}
}

func (s *Service) execPrelabeling(ctx context.Context, p Pipeline, r Round) {
	if r.PrelabelJobID == nil {
		modelID := int64(0)
		if r.InputModelID != nil {
			modelID = *r.InputModelID
		} else if p.CurrentModelID != nil {
			modelID = *p.CurrentModelID
		} else if p.InitialModelID != nil {
			modelID = *p.InitialModelID
		}
		if modelID <= 0 {
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "缺少本轮输入 YOLO 模型", "")
			return
		}
		modelLabel := ""
		if m, merr := s.models.GetModel(ctx, modelID); merr == nil {
			modelLabel = fmt.Sprintf("v%d · %s", m.Version, m.FileName)
		}
		swappedGraph, _, err := SwapYOLOModelInGraph(p.PipelineGraph, p.YOLONodeIDs, modelID, modelLabel)
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "替换流水线 YOLO 模型失败："+err.Error(), "")
			return
		}
		val := pipeline.ValidateGraph(swappedGraph)
		if !val.Valid || !val.PrelabelCompatible || len(val.Prelabel.Steps) == 0 {
			msg := "AI 流水线编译为预标注步骤失败"
			if len(val.Prelabel.Reasons) > 0 {
				msg = val.Prelabel.Reasons[0]
			}
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, msg, "")
			return
		}
		projID := p.ProjectID
		preferSvc := false
		job, err := s.prelabel.CreateJob(ctx, prelabel.CreateJobInput{
			Name:                 fmt.Sprintf("[CI/CD #%d · 第%d轮] %s", p.ID, r.RoundNo, p.Name),
			Description:          fmt.Sprintf("模型 CI/CD #%d 第 %d 轮 AI 流水线挖掘（输入模型 #%d）", p.ID, r.RoundNo, modelID),
			ProjectID:            &projID,
			PresetKey:            "cicd_pipeline",
			PipelineTemplateID:   p.PipelineTemplateID,
			PipelineTemplateName: p.PipelineTemplateName,
			Pipeline:             val.Prelabel.Steps,
			DatasetIDs:           p.MiningDatasetIDs,
			OKDatasetIDs:         p.OKSelection.OKDatasetIDs,
			OKImageIDs:           p.OKSelection.OKImageIDs,
			OKPrefixes:           p.OKSelection.OKPrefixes,
			ReferenceImageID:     p.OKSelection.ReferenceImageID,
			TargetNodeID:         p.ComputeConfig.TargetNodeID,
			TargetDevice:         NormalizeDeviceForPrelabel(p.ComputeConfig.TargetDevice),
			PreferService:        &preferSvc,
		})
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "启动本轮 AI 流水线预标注失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET prelabel_job_id = $2, updated_at = now() WHERE id = $1`, r.ID, job.ID)
		return
	}

	job, err := s.prelabel.GetJob(ctx, *r.PrelabelJobID)
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "查询预标注任务状态失败："+err.Error(), "")
		return
	}
	switch job.Status {
	case prelabel.StatusQueued, prelabel.StatusRunning:
		return
	case prelabel.StatusFailed, prelabel.StatusCanceled:
		s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "AI 流水线预标注失败："+job.Error, job.ErrorDetail)
		return
	case prelabel.StatusSucceeded:
		snaps, serr := s.prelabel.ListJobTargetSnapshots(ctx, job.ID)
		if serr != nil {
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "读取预标注分桶结果失败："+serr.Error(), "")
			return
		}
		triage := computeTriageSummary(snaps)
		triageJSON, _ := json.Marshal(triage)
		revID := job.GeneratedReviewIDPtr()
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
			SET triage_summary = $2::jsonb, review_id = coalesce($3, review_id), updated_at = now()
			WHERE id = $1`, r.ID, triageJSON, revID)

		// Check if any candidate images match target buckets with active boxes.
		targetCount := countTargetCandidates(snaps, p.VLMRelabelConfig.TargetBuckets)
		if targetCount == 0 {
			s.markRoundConverged(ctx, p.ID, r.ID, fmt.Sprintf("第 %d 轮 AI 流水线未挖掘出新的目标漏检框（P0=0），迭代自动收敛", r.RoundNo))
			return
		}
		s.setRoundStage(ctx, r.ID, StageVLMLabeling)
		s.wake()
	}
}

func (s *Service) execVLMLabeling(ctx context.Context, p Pipeline, r Round) {
	if r.PrelabelJobID == nil {
		s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "缺少本轮预标注任务 ID", "")
		return
	}

	// Build enriched class semantic definitions from project_class_profiles + pipeline overrides.
	profiles, _ := s.projects.ListClassProfiles(ctx, p.ProjectID)
	profByName := map[string]struct {
		display, desc, tips string
	}{}
	for _, prof := range profiles {
		profByName[prof.ClassName] = struct{ display, desc, tips string }{
			display: prof.DisplayName,
			desc:    prof.VisualDescription,
			tips:    prof.DistinguishingTips,
		}
	}
	classDefs := make([]prelabel.ClassSemanticDef, 0, len(p.VLMRelabelConfig.EnabledClasses))
	for _, cn := range p.VLMRelabelConfig.EnabledClasses {
		def := prelabel.ClassSemanticDef{ClassName: cn}
		if base, ok := profByName[cn]; ok {
			def.DisplayName = base.display
			def.VisualDescription = base.desc
			def.DistinguishingTips = base.tips
		}
		if ov, ok := p.VLMRelabelConfig.ClassOverrides[cn]; ok {
			if strings.TrimSpace(ov.DisplayName) != "" {
				def.DisplayName = strings.TrimSpace(ov.DisplayName)
			}
			if strings.TrimSpace(ov.VisualDescription) != "" {
				def.VisualDescription = strings.TrimSpace(ov.VisualDescription)
			}
			if strings.TrimSpace(ov.DistinguishingTips) != "" {
				def.DistinguishingTips = strings.TrimSpace(ov.DistinguishingTips)
			}
		}
		classDefs = append(classDefs, def)
	}

	clsRes, err := s.prelabel.ClassifyJobTargets(ctx, prelabel.ClassifyJobTargetsInput{
		JobID:              *r.PrelabelJobID,
		TargetBuckets:      p.VLMRelabelConfig.TargetBuckets,
		Classes:            classDefs,
		VLMPresetID:        p.VLMRelabelConfig.VLMPresetID,
		CloudPresetID:      p.VLMRelabelConfig.CloudPresetID,
		CloudMode:          p.VLMRelabelConfig.CloudMode,
		CloudConfThreshold: p.VLMRelabelConfig.CloudConfThreshold,
		MinConfidence:      p.VLMRelabelConfig.MinConfidence,
		Votes:              p.VLMRelabelConfig.Votes,
		Workers:            p.VLMRelabelConfig.Workers,
		CropExpand:         p.VLMRelabelConfig.CropExpand,
		MinCropPx:          p.VLMRelabelConfig.MinCropPx,
		ObjectContext:      p.VLMRelabelConfig.ObjectContext,
		DisableThinking:    p.VLMRelabelConfig.DisableThinking,
		PanelPrefix:        fmt.Sprintf("cicd_%d_r%d", p.ID, r.RoundNo),
	})
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "VLM 真实标签二次识别失败："+err.Error(), "")
		return
	}

	// Count genuinely new images vs prior rounds' accepted items.
	prevAcceptedImgs := map[int64]bool{}
	prows, perr := s.db.Query(ctx, `SELECT DISTINCT vi.image_id
		FROM cicd_round_vlm_items vi
		JOIN cicd_rounds cr ON cr.id = vi.round_id
		WHERE cr.cicd_id = $1 AND cr.round_no < $2 AND vi.accepted_count > 0`, p.ID, r.RoundNo)
	if perr == nil {
		for prows.Next() {
			var iid int64
			if prows.Scan(&iid) == nil {
				prevAcceptedImgs[iid] = true
			}
		}
		prows.Close()
	}

	newImagesCount := 0
	reviewUpdates := make([]review.PrelabelImageUpdate, 0, len(clsRes.Items))
	for _, it := range clsRes.Items {
		status := "done"
		if it.Error != "" {
			status = "failed"
		}
		inJSON, _ := json.Marshal(it.InputBoxes)
		clsJSON, _ := json.Marshal(it.ClassifiedBoxes)
		recJSON, _ := json.Marshal(it.VLMRecords)
		if _, err := s.db.Exec(ctx, `INSERT INTO cicd_round_vlm_items (
				round_id, dataset_id, image_id, prelabel_image_id, rel_path, file_name,
				source_bucket, risk_score, input_boxes, classified_boxes, vlm_records,
				accepted_count, rejected_count, status, error, updated_at
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10::jsonb, $11::jsonb, $12, $13, $14, $15, now())
			ON CONFLICT (round_id, image_id) DO UPDATE SET
				input_boxes = EXCLUDED.input_boxes,
				classified_boxes = EXCLUDED.classified_boxes,
				vlm_records = EXCLUDED.vlm_records,
				accepted_count = EXCLUDED.accepted_count,
				rejected_count = EXCLUDED.rejected_count,
				status = EXCLUDED.status,
				error = EXCLUDED.error,
				updated_at = now()`,
			r.ID, it.DatasetID, it.ImageID, it.PrelabelImageID, it.RelPath, it.FileName,
			it.SourceBucket, it.RiskScore, inJSON, clsJSON, recJSON,
			it.AcceptedCount, it.RejectedCount, status, it.Error); err != nil {
			s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "保存 VLM 二次识别结果失败："+err.Error(), "")
			return
		}
		if it.AcceptedCount > 0 && !prevAcceptedImgs[it.ImageID] {
			newImagesCount++
		}
		if r.ReviewID != nil {
			rBoxes := make([]review.ResultBox, 0, it.AcceptedCount)
			for _, b := range it.ClassifiedBoxes {
				if b.Rejected {
					continue
				}
				rBoxes = append(rBoxes, review.ResultBox{
					Name: b.Label,
					Xmin: b.X1, Ymin: b.Y1, Xmax: b.X2, Ymax: b.Y2,
					Confidence: b.Score,
				})
			}
			aiMeta, _ := json.Marshal(map[string]any{
				"cicd_id":     p.ID,
				"cicd_round":  r.RoundNo,
				"vlm_records": it.VLMRecords,
			})
			reviewUpdates = append(reviewUpdates, review.PrelabelImageUpdate{
				ImageID:    it.ImageID,
				Boxes:      rBoxes,
				AIMetadata: aiMeta,
			})
		}
	}

	if r.ReviewID != nil && len(reviewUpdates) > 0 && s.reviews != nil {
		if uerr := s.reviews.ApplyPrelabelImageUpdates(ctx, *r.ReviewID, reviewUpdates); uerr != nil {
			s.log.Warn("cicd sync vlm labels to review failed", "cicd_id", p.ID, "review_id", *r.ReviewID, "err", uerr)
		}
	}

	vlmSummary := VLMLabelSummary{
		TargetImages:   clsRes.TargetImages,
		InputBoxes:     clsRes.InputBoxes,
		AcceptedBoxes:  clsRes.AcceptedBoxes,
		RejectedBoxes:  clsRes.RejectedBoxes,
		AcceptedImages: clsRes.AcceptedImages,
		NewImages:      newImagesCount,
		FailedImages:   clsRes.FailedImages,
		ClassCounts:    clsRes.ClassCounts,
	}
	vlmSumJSON, _ := json.Marshal(vlmSummary)
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET vlm_label_summary = $2::jsonb, updated_at = now() WHERE id = $1`, r.ID, vlmSumJSON)

	if p.LoopConfig.AutomationMode == AutomationHumanGate {
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET status = 'waiting_review', stage = 'waiting_review', updated_at = now() WHERE id = $1`, r.ID)
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET status = 'waiting_review', updated_at = now() WHERE id = $1`, p.ID)
		return
	}

	minP0 := p.LoopConfig.MinNewP0Images
	if vlmSummary.AcceptedImages == 0 || (minP0 > 0 && vlmSummary.AcceptedImages < minP0) {
		reason := fmt.Sprintf("第 %d 轮通过 VLM 真标签过滤的有效 P0 图共 %d 张（低于收敛阈值 %d 张），自动收敛停止",
			r.RoundNo, vlmSummary.AcceptedImages, minP0)
		s.markRoundConverged(ctx, p.ID, r.ID, reason)
		return
	}

	s.setRoundStage(ctx, r.ID, StageMergingDataset)
	s.wake()
}

func (s *Service) execMergingDataset(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	// Load classified items from this round.
	vlmList, err := s.ListRoundVLMItems(ctx, p.ID, r.RoundNo, VLMItemFilter{Limit: 100000})
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageMergingDataset, "读取本轮 VLM 识别明细失败："+err.Error(), "")
		return
	}

	// When human review gate ran, honor the latest human-edited VOC boxes from the review task.
	var reviewBoxMap map[int64][]dataset.AnnotationObject
	if p.LoopConfig.AutomationMode == AutomationHumanGate && r.ReviewID != nil && s.reviews != nil {
		if rm, rerr := s.reviews.ReadReviewBoxes(ctx, *r.ReviewID); rerr == nil {
			reviewBoxMap = rm
		}
	}

	// Collect per-dataset images to merge.
	type mergeEntry struct {
		relPath string
		width   *int
		height  *int
		objects []dataset.AnnotationObject
		kind    string // "p0", "p2a", "p3ok"
	}
	byDataset := map[int64]map[string]mergeEntry{}
	addEntry := func(did int64, relPath string, w, h *int, objs []dataset.AnnotationObject, kind string) {
		if byDataset[did] == nil {
			byDataset[did] = map[string]mergeEntry{}
		}
		byDataset[did][relPath] = mergeEntry{relPath: relPath, width: w, height: h, objects: objs, kind: kind}
	}

	p0Count, p2aCount, p3okCount := 0, 0, 0
	for _, it := range vlmList.Items {
		var objs []dataset.AnnotationObject
		if reviewBoxMap != nil {
			objs = reviewBoxMap[it.ImageID]
		} else {
			for _, b := range it.ClassifiedBoxes {
				if b.Rejected {
					continue
				}
				objs = append(objs, prelabelBoxToVOC(b))
			}
		}
		if len(objs) == 0 {
			continue
		}
		addEntry(it.DatasetID, it.RelPath, nil, nil, objs, "p0")
		p0Count++
	}

	// Optionally include P2a high-conf YOLO boxes and/or sampled P3_OK clean negatives.
	if (p.DataConfig.IncludeP2YoloOK || p.DataConfig.IncludeP3OKNegatives) && r.PrelabelJobID != nil {
		if snaps, serr := s.prelabel.ListJobTargetSnapshots(ctx, *r.PrelabelJobID); serr == nil {
			p3Cap := p.DataConfig.P3OKMaxPerRound
			if p3Cap <= 0 {
				p3Cap = 200
			}
			for _, sn := range snaps {
				if byDataset[sn.DatasetID] != nil {
					if _, exists := byDataset[sn.DatasetID][sn.RelPath]; exists {
						continue
					}
				}
				if p.DataConfig.IncludeP2YoloOK && sn.TriageBucket == prelabel.TriageBucketP2YoloOK {
					objs := make([]dataset.AnnotationObject, 0, len(sn.Boxes))
					for _, b := range sn.Boxes {
						if !b.Rejected && strings.TrimSpace(b.Label) != "" {
							objs = append(objs, prelabelBoxToVOC(b))
						}
					}
					if len(objs) > 0 {
						addEntry(sn.DatasetID, sn.RelPath, sn.Width, sn.Height, objs, "p2a")
						p2aCount++
					}
				} else if p.DataConfig.IncludeP3OKNegatives && sn.TriageBucket == prelabel.TriageBucketP3OK && p3okCount < p3Cap {
					addEntry(sn.DatasetID, sn.RelPath, sn.Width, sn.Height, []dataset.AnnotationObject{}, "p3ok")
					p3okCount++
				}
			}
		}
	}

	if p0Count+p2aCount+p3okCount == 0 {
		s.markRoundConverged(ctx, p.ID, r.ID, fmt.Sprintf("第 %d 轮审核后没有可合并入训的新增有效样本，迭代收敛结束", r.RoundNo))
		return
	}

	// Gather prior CI/CD review versions per dataset for cross-round IoU dedup merging.
	prevVersionsByDataset := collectPriorRoundVersions(allRounds, r.RoundNo)
	baselineByDataset := map[int64]dataversion.SourceInput{}
	for _, bs := range p.DataConfig.BaselineSources {
		baselineByDataset[bs.DatasetID] = bs
	}

	createdVersionIDs := map[string]int64{}
	mergedTotal := 0
	for did, entries := range byDataset {
		if len(entries) == 0 {
			continue
		}
		targetPaths := make([]string, 0, len(entries))
		for rel := range entries {
			targetPaths = append(targetPaths, rel)
		}
		// Load previous effective boxes for these paths to prevent overwriting prior defects.
		prevBoxesByPath := s.loadPriorAnnotationsForDataset(ctx, did, targetPaths, prevVersionsByDataset[did], baselineByDataset[did])

		vImages := make([]dataset.VersionImage, 0, len(entries))
		for _, e := range entries {
			finalObjs := e.objects
			if prev, ok := prevBoxesByPath[e.relPath]; ok && len(prev) > 0 && len(e.objects) > 0 {
				finalObjs = MergeBoxesIoU(prev, e.objects, p.DataConfig.MergeIoUThreshold)
			}
			vImages = append(vImages, dataset.VersionImage{
				Path:         e.relPath,
				ReviewStatus: "needs_sample", // Required so DataVersion takes these images when IncludeBase=false.
				Width:        e.width,
				Height:       e.height,
				Objects:      finalObjs,
			})
		}

		note := fmt.Sprintf("[CI/CD #%d · 第%d轮] 自动沉淀 %d 张样本（P0:%d / P2a:%d / P3_OK:%d）",
			p.ID, r.RoundNo, len(vImages), p0Count, p2aCount, p3okCount)
		src := dataset.VersionSource{
			ReviewName: fmt.Sprintf("CI/CD #%d · 第%d轮", p.ID, r.RoundNo),
			Statuses:   []string{"needs_sample"},
		}
		if r.ReviewID != nil {
			src.ReviewID = *r.ReviewID
		}
		ref, cerr := s.datasets.CreateReadyReviewVersion(ctx, dataset.ReadyReviewVersionInput{
			DatasetID: did,
			ReviewID:  r.ReviewID,
			Note:      note,
			Source:    src,
			Images:    vImages,
		})
		if cerr != nil {
			s.failRound(ctx, p.ID, r.ID, StageMergingDataset, "沉淀数据集审图版本失败："+cerr.Error(), "")
			return
		}
		createdVersionIDs[strconv.FormatInt(did, 10)] = ref.ID
		mergedTotal += ref.ImageCount
	}

	dvIDsJSON, _ := json.Marshal(createdVersionIDs)
	dsSum := DatasetSummary{
		MergedImages:     mergedTotal,
		P0MergedImages:   p0Count,
		P2aMergedImages:  p2aCount,
		P3OKMergedImages: p3okCount,
	}
	dsSumJSON, _ := json.Marshal(dsSum)
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
		SET dataset_version_ids = $2::jsonb, dataset_summary = $3::jsonb, stage = $4, updated_at = now()
		WHERE id = $1`, r.ID, dvIDsJSON, dsSumJSON, StageBuildingDataVersion)
	s.wake()
}

func (s *Service) execBuildingDataVersion(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	if r.DataVersionID == nil {
		if err := s.ensureProjectDatasets(ctx, p.ProjectID, p.MiningDatasetIDs); err != nil {
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "关联项目数据集失败："+err.Error(), "")
			return
		}
		cl, err := s.projects.ListClasses(ctx, p.ProjectID)
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "读取项目类别失败："+err.Error(), "")
			return
		}

		// Collect cumulative CI/CD review versions for rounds 1..r.RoundNo (newest first).
		cumVersions := collectCumulativeRoundVersions(allRounds, r.RoundNo)
		sources := BuildCumulativeSources(p.DataConfig.BaselineSources, p.MiningDatasetIDs, cumVersions, p.DataConfig.Scope)
		if len(sources) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "没有可用于构建训练数据版本的数据源", "")
			return
		}
		dv, err := s.dataVersions.Create(ctx, dataversion.CreateInput{
			ProjectID:    p.ProjectID,
			Note:         fmt.Sprintf("[CI/CD #%d · 第%d轮] %s 自动累积数据版本", p.ID, r.RoundNo, p.Name),
			ClassVersion: cl.Version,
			Sources:      sources,
			Split:        p.DataConfig.Split,
			Scope:        p.DataConfig.Scope,
			IncludeEmpty: p.DataConfig.IncludeEmpty || p.DataConfig.IncludeP3OKNegatives,
			IgnoreLabels: p.DataConfig.IgnoreLabels,
			Augmentation: p.DataConfig.Augmentation,
		})
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "创建冻结数据版本失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET data_version_id = $2, updated_at = now() WHERE id = $1`, r.ID, dv.ID)
		return
	}

	dv, err := s.dataVersions.Get(ctx, *r.DataVersionID)
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "查询数据版本构建状态失败："+err.Error(), "")
		return
	}
	switch dv.Status {
	case dataversion.StatusQueued, dataversion.StatusBuilding:
		return
	case dataversion.StatusFailed:
		s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "数据版本构建失败："+dv.Error, "")
		return
	case dataversion.StatusReady:
		dsSum := r.DatasetSummary
		dsSum.TotalImages = dv.ImageCount
		dsSum.TrainCount = dv.TrainCount
		dsSum.ValCount = dv.ValCount
		dsSum.TestCount = dv.TestCount
		dsSum.DataVersionNumber = dv.Version
		dsSumJSON, _ := json.Marshal(dsSum)
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET dataset_summary = $2::jsonb, stage = $3, updated_at = now() WHERE id = $1`,
			r.ID, dsSumJSON, StageTraining)
		s.wake()
	}
}

func (s *Service) execTraining(ctx context.Context, p Pipeline, r Round) {
	if r.TrainingJobID == nil {
		if r.DataVersionID == nil {
			s.failRound(ctx, p.ID, r.ID, StageTraining, "缺少已就绪的训练数据版本", "")
			return
		}

		// Merge base template params + pipeline overrides + unified GPU device pinning.
		params := map[string]any{}
		if p.TrainingConfig.TemplateID != nil && *p.TrainingConfig.TemplateID > 0 {
			if tpl, err := s.training.GetTemplate(ctx, *p.TrainingConfig.TemplateID); err == nil {
				for k, v := range tpl.Params {
					params[k] = v
				}
			}
		}
		for k, v := range p.TrainingConfig.ParamsOverride {
			params[k] = v
		}
		if _, hasDev := params["device"]; !hasDev && p.ComputeConfig.TargetDevice != "" {
			if dev := NormalizeDeviceForTrainer(p.ComputeConfig.TargetDevice); dev != "" {
				params["device"] = dev
			}
		}

		initMode := training.InitFinetune
		var baseModelID *int64
		yoloVer := p.TrainingConfig.YOLOVersion
		modelScale := p.TrainingConfig.ModelScale
		switch p.TrainingConfig.InitStrategy {
		case InitStrategyScratch:
			initMode = training.InitScratch
		case InitStrategyChainFinetune:
			baseModelID = p.CurrentModelID
			if baseModelID == nil {
				baseModelID = p.InitialModelID
			}
		default: // base_finetune
			baseModelID = p.InitialModelID
		}
		autoReg := true
		job, err := s.training.Create(ctx, training.CreateInput{
			ProjectID:     p.ProjectID,
			DataVersionID: *r.DataVersionID,
			Name:          fmt.Sprintf("[CI/CD #%d · 第%d轮] %s", p.ID, r.RoundNo, p.Name),
			Description:   fmt.Sprintf("模型 CI/CD #%d 第 %d 轮自动迭代训练（策略：%s）", p.ID, r.RoundNo, p.TrainingConfig.InitStrategy),
			InitMode:      initMode,
			YOLOVersion:   yoloVer,
			ModelScale:    modelScale,
			BaseModelID:   baseModelID,
			TemplateID:    p.TrainingConfig.TemplateID,
			Params:        params,
			AutoRegister:  &autoReg,
			TargetNodeID:  p.ComputeConfig.TargetNodeID,
		})
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StageTraining, "创建 YOLO 自动训练任务失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET training_job_id = $2, updated_at = now() WHERE id = $1`, r.ID, job.ID)
		return
	}

	job, err := s.training.Get(ctx, *r.TrainingJobID)
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageTraining, "查询训练任务状态失败："+err.Error(), "")
		return
	}
	switch job.Status {
	case training.StatusQueued, training.StatusRunning:
		return
	case training.StatusFailed, training.StatusCanceled:
		s.failRound(ctx, p.ID, r.ID, StageTraining, "YOLO 自动训练失败："+job.Error, job.ErrorDetail)
		return
	case training.StatusSucceeded:
		tSum := TrainingSummary{
			BestEpoch:   job.Metrics.BestEpoch,
			MAP50:       firstFloatPtr(job.Metrics.BestMAP50, job.Metrics.MAP50),
			MAP50_95:    firstFloatPtr(job.Metrics.BestMAP50_95, job.Metrics.MAP50_95),
			Precision:   job.Metrics.Precision,
			Recall:      job.Metrics.Recall,
			BestFitness: firstFloatPtr(job.Metrics.BestFitness, job.Metrics.Fitness),
		}
		tSumJSON, _ := json.Marshal(tSum)

		var outModelID *int64
		if job.BestModel != nil {
			id := job.BestModel.ID
			outModelID = &id
		} else {
			// Fallback register best.pt if auto_register didn't populate it.
			reg, rerr := s.training.RegisterModel(ctx, job.ID, training.RegisterModelInput{
				Variant:     training.VariantBest,
				Description: fmt.Sprintf("模型 CI/CD #%d 第 %d 轮自动训练产出", p.ID, r.RoundNo),
			})
			if rerr != nil {
				s.failRound(ctx, p.ID, r.ID, StageTraining, "自动注册最佳权重入模型仓库失败："+rerr.Error(), "")
				return
			}
			if reg.ID > 0 {
				id := reg.ID
				outModelID = &id
			}
		}
		if outModelID == nil {
			s.failRound(ctx, p.ID, r.ID, StageTraining, "训练完成但未能获取到自动注册的模型记录", "")
			return
		}

		if p.EvaluationConfig.Enabled {
			_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
				SET training_summary = $2::jsonb, output_model_id = $3, stage = $4, updated_at = now()
				WHERE id = $1`, r.ID, tSumJSON, *outModelID, StageEvaluating)
		} else {
			nextStage := StageCompleted
			if p.DeliveryConfig.AutoExportONNX {
				nextStage = StageExporting
			}
			_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
				SET training_summary = $2::jsonb, output_model_id = $3,
					promotion_status = 'promoted', promotion_reason = '训练完成自动晋级（未绑定固定评估集）',
					stage = $4, updated_at = now()
				WHERE id = $1`, r.ID, tSumJSON, *outModelID, nextStage)
			s.promotePipelineModel(ctx, p, *outModelID, true)
		}
		s.wake()
	}
}

func (s *Service) execEvaluating(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	if r.OutputModelID == nil {
		s.failRound(ctx, p.ID, r.ID, StageEvaluating, "缺少本轮产出模型 ID，无法运行评估", "")
		return
	}
	if r.EvaluationID == nil {
		opts := p.EvaluationConfig.Options
		if (opts.Device == nil || strings.TrimSpace(*opts.Device) == "") && p.ComputeConfig.TargetDevice != "" {
			dev := NormalizeDeviceForTrainer(p.ComputeConfig.TargetDevice)
			if dev != "" {
				opts.Device = &dev
			}
		}
		evals, err := s.evaluations.Create(ctx, evaluation.CreateInput{
			ModelIDs:     []int64{*r.OutputModelID},
			Name:         fmt.Sprintf("[CI/CD #%d · 第%d轮] %s", p.ID, r.RoundNo, p.Name),
			Description:  fmt.Sprintf("模型 CI/CD #%d 第 %d 轮固定集定量评估", p.ID, r.RoundNo),
			Source:       p.EvaluationConfig.Source,
			Options:      opts,
			TargetNodeID: p.ComputeConfig.TargetNodeID,
		})
		if err != nil {
			s.failRound(ctx, p.ID, r.ID, StageEvaluating, "创建固定集模型评估失败："+err.Error(), "")
			return
		}
		if len(evals) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageEvaluating, "创建模型评估未返回评估记录", "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET evaluation_id = $2, updated_at = now() WHERE id = $1`, r.ID, evals[0].ID)
		return
	}

	ev, err := s.evaluations.Get(ctx, *r.EvaluationID)
	if err != nil {
		s.failRound(ctx, p.ID, r.ID, StageEvaluating, "查询模型评估状态失败："+err.Error(), "")
		return
	}
	switch ev.Status {
	case evaluation.StatusQueued, evaluation.StatusRunning:
		return
	case evaluation.StatusFailed, evaluation.StatusCanceled:
		s.failRound(ctx, p.ID, r.ID, StageEvaluating, "固定集模型评估失败："+ev.Error, ev.ErrorDetail)
		return
	case evaluation.StatusSucceeded:
		cand := evalSummaryFromEvaluation(ev)
		best := bestEvalSummarySoFar(p, allRounds, r.RoundNo)
		promoted, reason := EvaluateRegressionGate(best, cand, p.EvaluationConfig.Gate)
		evalJSON, _ := json.Marshal(cand)

		if !promoted {
			_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
				SET eval_summary = $2::jsonb, promotion_status = 'rejected_regression', promotion_reason = $3,
					status = 'succeeded', stage = 'completed', finished_at = now(), updated_at = now()
				WHERE id = $1`, r.ID, evalJSON, reason)
			_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
				SET status = 'stopped', completed_rounds = completed_rounds + 1,
					stop_reason = $2, finished_at = now(), updated_at = now()
				WHERE id = $1`, p.ID, "防退化门控拦截："+reason)
			return
		}

		_, candVal := PrimaryEvalMetric(cand, p.EvaluationConfig.Gate.PrimaryMetric)
		_, bestVal := PrimaryEvalMetric(best, p.EvaluationConfig.Gate.PrimaryMetric)
		improved := !best.HasData || candVal-bestVal > p.EvaluationConfig.Gate.MinImproveDelta

		nextStage := StageCompleted
		if p.DeliveryConfig.AutoExportONNX {
			nextStage = StageExporting
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
			SET eval_summary = $2::jsonb, promotion_status = 'promoted', promotion_reason = $3,
				stage = $4, updated_at = now()
			WHERE id = $1`, r.ID, evalJSON, reason, nextStage)
		s.promotePipelineModel(ctx, p, *r.OutputModelID, improved)
		s.wake()
	}
}

func (s *Service) execExporting(ctx context.Context, p Pipeline, r Round) {
	if !p.DeliveryConfig.AutoExportONNX || r.OutputModelID == nil {
		s.setRoundStage(ctx, r.ID, StageCompleted)
		s.wake()
		return
	}
	if r.ExportID == nil {
		exp, _, err := s.models.RequestExport(ctx, *r.OutputModelID, p.DeliveryConfig.ONNXRequest())
		if err != nil {
			s.log.Warn("cicd auto onnx export request failed (non-fatal)", "cicd_id", p.ID, "round", r.RoundNo, "err", err)
			s.setRoundStage(ctx, r.ID, StageCompleted)
			s.wake()
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET export_id = $2, updated_at = now() WHERE id = $1`, r.ID, exp.ID)
		return
	}
	exp, err := s.models.GetExport(ctx, *r.OutputModelID, *r.ExportID)
	if err != nil {
		s.setRoundStage(ctx, r.ID, StageCompleted)
		s.wake()
		return
	}
	if exp.Status == model.ExportQueued || exp.Status == model.ExportRunning {
		return
	}
	s.setRoundStage(ctx, r.ID, StageCompleted)
	s.wake()
}

func (s *Service) finishRoundAndCheckLoop(ctx context.Context, p Pipeline, r Round) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
		SET status = 'succeeded', stage = 'completed', finished_at = coalesce(finished_at, now()), updated_at = now()
		WHERE id = $1`, r.ID)
	var completed, streak int
	_ = s.db.QueryRow(ctx, `UPDATE cicd_pipelines
		SET completed_rounds = completed_rounds + 1, updated_at = now()
		WHERE id = $1
		RETURNING completed_rounds, no_improve_streak`, p.ID).Scan(&completed, &streak)

	if p.LoopConfig.PatienceRounds > 0 && streak >= p.LoopConfig.PatienceRounds {
		s.completePipeline(ctx, p.ID, fmt.Sprintf("连续 %d 轮核心指标无提升，触发早停", streak))
		return
	}
	if r.RoundNo >= p.TargetMaxRounds {
		s.completePipeline(ctx, p.ID, fmt.Sprintf("已完成设定的 %d 轮迭代（共完成 %d 轮）", p.TargetMaxRounds, completed))
		return
	}
	s.wake()
}

func (s *Service) promotePipelineModel(ctx context.Context, p Pipeline, newModelID int64, improved bool) {
	if improved {
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
			SET current_model_id = $2, best_model_id = $2, no_improve_streak = 0, updated_at = now()
			WHERE id = $1`, p.ID, newModelID)
	} else {
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
			SET current_model_id = $2, no_improve_streak = no_improve_streak + 1, updated_at = now()
			WHERE id = $1`, p.ID, newModelID)
	}
}

func (s *Service) setRoundStage(ctx context.Context, roundID int64, stage string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET stage = $2, updated_at = now() WHERE id = $1`, roundID, stage)
}

func (s *Service) markRoundConverged(ctx context.Context, cicdID, roundID int64, reason string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
		SET status = 'skipped_converged', stage = 'completed', promotion_status = 'skipped',
			promotion_reason = $2, finished_at = now(), updated_at = now()
		WHERE id = $1`, roundID, reason)
	s.completePipeline(ctx, cicdID, reason)
}

func (s *Service) completePipeline(ctx context.Context, cicdID int64, reason string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'completed', stop_reason = $2, finished_at = now(), updated_at = now()
		WHERE id = $1`, cicdID, reason)
}

func (s *Service) failRound(ctx context.Context, cicdID, roundID int64, stage, msg, detail string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
		SET status = 'failed', stage = $2, error = $3, error_detail = $4, finished_at = now(), updated_at = now()
		WHERE id = $1`, roundID, stage, msg, detail)
	s.failPipelineOnly(ctx, cicdID, msg, detail)
}

func (s *Service) failPipelineOnly(ctx context.Context, cicdID int64, msg, detail string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'failed', error = $2, error_detail = $3, finished_at = now(), updated_at = now()
		WHERE id = $1`, cicdID, msg, detail)
}

// ---- Orchestrator data & metric helpers ----

func computeTriageSummary(snaps []prelabel.JobBucketImageSnapshot) TriageSummary {
	sum := TriageSummary{TotalImages: len(snaps)}
	for _, sn := range snaps {
		switch sn.TriageBucket {
		case prelabel.TriageBucketP0Leak:
			sum.P0Leak++
		case prelabel.TriageBucketP1Suspect:
			sum.P1Suspect++
		case prelabel.TriageBucketP2YoloFP:
			sum.P2YoloFP++
		case prelabel.TriageBucketP2YoloOK:
			sum.P2YoloOK++
		case prelabel.TriageBucketP3OK:
			sum.P3OK++
		default:
			sum.Untriaged++
		}
	}
	return sum
}

func countTargetCandidates(snaps []prelabel.JobBucketImageSnapshot, targetBuckets []string) int {
	hasTriage := false
	for _, sn := range snaps {
		if sn.TriageBucket != "" {
			hasTriage = true
			break
		}
	}
	cnt := 0
	for _, sn := range snaps {
		if hasTriage && len(targetBuckets) > 0 && !slices.Contains(targetBuckets, sn.TriageBucket) {
			continue
		}
		for _, b := range sn.Boxes {
			if !b.Rejected {
				cnt++
				break
			}
		}
	}
	return cnt
}

func prelabelBoxToVOC(b prelabel.Box) dataset.AnnotationObject {
	return dataset.AnnotationObject{
		Name: strings.TrimSpace(b.Label),
		Xmin: int(math.Round(b.X1)),
		Ymin: int(math.Round(b.Y1)),
		Xmax: int(math.Round(b.X2)),
		Ymax: int(math.Round(b.Y2)),
	}
}

func collectPriorRoundVersions(rounds []Round, beforeRoundNo int) map[int64][]int64 {
	return collectRoundVersionsRange(rounds, beforeRoundNo-1)
}

func collectCumulativeRoundVersions(rounds []Round, upToRoundNo int) map[int64][]int64 {
	return collectRoundVersionsRange(rounds, upToRoundNo)
}

func collectRoundVersionsRange(rounds []Round, maxRoundNo int) map[int64][]int64 {
	out := map[int64][]int64{}
	// Iterate newest round first so version stacks have newest precedence first.
	for i := len(rounds) - 1; i >= 0; i-- {
		r := rounds[i]
		if r.RoundNo > maxRoundNo {
			continue
		}
		for did, vid := range r.DatasetVersionIDs {
			if vid > 0 && !slices.Contains(out[did], vid) {
				out[did] = append(out[did], vid)
			}
		}
	}
	return out
}

func (s *Service) loadPriorAnnotationsForDataset(
	ctx context.Context,
	datasetID int64,
	targetPaths []string,
	priorRoundVersionIDs []int64,
	baselineSrc dataversion.SourceInput,
) map[string][]dataset.AnnotationObject {
	out := map[string][]dataset.AnnotationObject{}
	vers := make([]int64, 0, len(priorRoundVersionIDs)+len(baselineSrc.VersionIDs))
	for _, v := range priorRoundVersionIDs {
		if v > 0 && !slices.Contains(vers, v) {
			vers = append(vers, v)
		}
	}
	for _, v := range baselineSrc.VersionIDs {
		if v > 0 && !slices.Contains(vers, v) {
			vers = append(vers, v)
		}
	}
	includeBase := baselineSrc.DatasetID == datasetID && baselineSrc.IncludeBase
	if len(vers) == 0 && !includeBase {
		return out
	}

	// Read prior review version boxes (newest version wins per rel_path).
	if len(vers) > 0 {
		rows, err := s.db.Query(ctx, `SELECT DISTINCT ON (vi.rel_path) vi.rel_path, vi.objects
			FROM dataset_version_images vi
			WHERE vi.version_id = ANY($1::bigint[])
			ORDER BY vi.rel_path, array_position($1::bigint[], vi.version_id)`, vers)
		if err == nil {
			for rows.Next() {
				var rel string
				var objs []dataset.AnnotationObject
				if rows.Scan(&rel, &objs) == nil {
					out[rel] = objs
				}
			}
			rows.Close()
		}
	}

	// If the dataset also contributes base VOC annotations, preserve existing
	// base boxes for any target path not yet covered by a prior review version.
	if includeBase && s.datasets != nil && len(targetPaths) > 0 {
		missing := make([]string, 0, len(targetPaths))
		for _, p := range targetPaths {
			if _, ok := out[p]; !ok {
				missing = append(missing, p)
			}
		}
		if len(missing) > 0 {
			rows, err := s.db.Query(ctx, `SELECT id, rel_path FROM dataset_images
				WHERE dataset_id = $1 AND rel_path = ANY($2) AND annotation_state = 'annotated'`,
				datasetID, missing)
			if err == nil {
				type pair struct {
					id  int64
					rel string
				}
				var pairs []pair
				for rows.Next() {
					var pr pair
					if rows.Scan(&pr.id, &pr.rel) == nil {
						pairs = append(pairs, pr)
					}
				}
				rows.Close()
				for _, pr := range pairs {
					if detail, derr := s.datasets.GetImage(ctx, datasetID, pr.id); derr == nil && len(detail.Objects) > 0 {
						out[pr.rel] = detail.Objects
					}
				}
			}
		}
	}
	return out
}

func evalSummaryFromEvaluation(ev evaluation.Evaluation) EvalSummary {
	return EvalSummary{
		HasData:      true,
		MAP50:        ev.Summary.MAP50,
		MAP50_95:     ev.Summary.MAP50_95,
		Precision:    ev.Summary.Precision,
		Recall:       ev.Summary.Recall,
		F1:           ev.Summary.F1,
		OverkillRate: ev.Summary.OKNG.OverkillRate,
		EscapeRate:   ev.Summary.OKNG.EscapeRate,
	}
}

func bestEvalSummarySoFar(p Pipeline, rounds []Round, beforeRoundNo int) EvalSummary {
	best := p.BaselineEvalSummary
	_, bestVal := PrimaryEvalMetric(best, p.EvaluationConfig.Gate.PrimaryMetric)
	for _, r := range rounds {
		if r.RoundNo >= beforeRoundNo || r.PromotionStatus != PromotionPromoted || !r.EvalSummary.HasData {
			continue
		}
		_, curVal := PrimaryEvalMetric(r.EvalSummary, p.EvaluationConfig.Gate.PrimaryMetric)
		if !best.HasData || curVal >= bestVal {
			best = r.EvalSummary
			bestVal = curVal
		}
	}
	return best
}

func firstFloatPtr(a, b *float64) *float64 {
	if a != nil {
		v := *a
		return &v
	}
	if b != nil {
		v := *b
		return &v
	}
	return nil
}
