package cicd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"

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
		stepCtx, stepCancel := context.WithCancel(ctx)
		s.inFlight[id] = true
		s.runCancel[id] = stepCancel
		s.mu.Unlock()

		s.wg.Add(1)
		go func(cicdID int64, runCtx context.Context, cancel context.CancelFunc) {
			defer s.wg.Done()
			defer func() {
				cancel()
				s.mu.Lock()
				delete(s.runCancel, cicdID)
				delete(s.inFlight, cicdID)
				s.mu.Unlock()
			}()
			s.stepPipeline(runCtx, cicdID)
		}(id, stepCtx, stepCancel)
	}
}

func (s *Service) isStillRunning(ctx context.Context, cicdID, roundID int64) bool {
	if ctx.Err() != nil {
		return false
	}
	var ok bool
	err := s.db.QueryRow(ctx, `SELECT EXISTS (
		SELECT 1
		FROM cicd_pipelines c
		JOIN cicd_rounds r ON r.cicd_id = c.id
		WHERE c.id = $1 AND c.status = 'running' AND r.id = $2 AND r.status = 'running'
	)`, cicdID, roundID).Scan(&ok)
	return err == nil && ok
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
			if errors.Is(err, ErrConflict) || ctx.Err() != nil {
				return
			}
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
	var roundID int64
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var (
			status       string
			currentRound int
			curModelID   *int64
			initModelID  *int64
		)
		if err := tx.QueryRow(ctx, `SELECT status, current_round, current_model_id, initial_model_id
			FROM cicd_pipelines WHERE id = $1 FOR UPDATE`, p.ID).Scan(&status, &currentRound, &curModelID, &initModelID); err != nil {
			return err
		}
		if status != StatusRunning {
			return newError(ErrConflict, "CI/CD 任务已不在运行态")
		}
		var maxRound int
		if err := tx.QueryRow(ctx, `SELECT coalesce(max(round_no), 0) FROM cicd_rounds WHERE cicd_id = $1`, p.ID).Scan(&maxRound); err != nil {
			return err
		}
		nextNo := max(currentRound, maxRound) + 1
		inputModel := curModelID
		if inputModel == nil {
			inputModel = initModelID
		}
		if err := tx.QueryRow(ctx, `INSERT INTO cicd_rounds (
				cicd_id, round_no, status, stage, input_model_id, started_at
			) VALUES ($1, $2, 'running', $3, $4, now()) RETURNING id`,
			p.ID, nextNo, StageClassProfiling, inputModel).Scan(&roundID); err != nil {
			return err
		}
		_, err := tx.Exec(ctx, `UPDATE cicd_pipelines SET current_round = $2, updated_at = now() WHERE id = $1`, p.ID, nextNo)
		return err
	})
	if err != nil {
		return Round{}, err
	}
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
				objCtx := strings.TrimSpace(p.VLMRelabelConfig.ObjectContext)
				if objCtx == "" {
					objCtx = ExtractVLMObjectContextFromGraph(p.PipelineGraph)
				}
				_, serr := s.prelabel.SummarizeProjectClassProfiles(ctx, prelabel.SummarizeClassProfilesInput{
					ProjectID:       p.ProjectID,
					ClassNames:      missingWithData,
					SourceScopes:    BuildClassProfileSourceScopes(p.DataConfig.BaselineSources),
					VLMPresetID:     p.VLMRelabelConfig.VLMPresetID,
					SamplesPerClass: p.VLMRelabelConfig.SamplesPerClass,
					ObjectContext:   objCtx,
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

	if !s.isStillRunning(ctx, p.ID, r.ID) {
		return
	}

	nextStage := StagePrelabeling
	if p.EvaluationConfig.Enabled && !p.BaselineEvalSummary.HasData && p.InitialModelID != nil {
		nextStage = StageBaselineEval
	}
	if s.setRoundStage(ctx, p.ID, r.ID, nextStage) {
		s.wake()
	}
}

func (s *Service) execBaselineEval(ctx context.Context, p Pipeline, r Round) {
	if !p.EvaluationConfig.Enabled || p.InitialModelID == nil || p.BaselineEvalSummary.HasData {
		if s.setRoundStage(ctx, p.ID, r.ID, StagePrelabeling) {
			s.wake()
		}
		return
	}
	if p.BaselineEvaluationID == nil {
		opts := p.EvaluationConfig.Options
		if (opts.Device == nil || strings.TrimSpace(*opts.Device) == "") && p.ComputeConfig.TargetDevice != "" {
			dev := NormalizeDeviceForEvaluation(p.ComputeConfig.TargetDevice)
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "创建基线模型评估任务失败："+err.Error(), "")
			return
		}
		if len(evals) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageBaselineEval, "创建基线模型评估任务未返回评估记录", "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET baseline_evaluation_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, p.ID, evals[0].ID)
		return
	}

	ev, err := s.evaluations.Get(ctx, *p.BaselineEvaluationID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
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
		if !s.isStillRunning(ctx, p.ID, r.ID) {
			return
		}
		if ev.Summary.FailedImages > 0 && ev.Summary.EvaluatedImages == 0 {
			s.failRound(ctx, p.ID, r.ID, StageBaselineEval,
				fmt.Sprintf("基线模型评估样本全部推理失败（0/%d 张成功），无法建立回归门控基准", ev.Summary.TotalImages), "")
			return
		}
		sum := evalSummaryFromEvaluation(ev)
		sumJSON, _ := json.Marshal(sum)
		_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines SET baseline_eval_summary = $2::jsonb, updated_at = now() WHERE id = $1 AND status = 'running'`, p.ID, sumJSON)
		if s.setRoundStage(ctx, p.ID, r.ID, StagePrelabeling) {
			s.wake()
		}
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
		trainImgsz, trainRect := s.resolveEffectiveTrainingImgszAndRect(ctx, p.TrainingConfig)
		guardedSteps := ApplyCICDPipelineGuards(val.Prelabel.Steps, CICDPipelineGuardOptions{
			AutomationMode:     p.LoopConfig.AutomationMode,
			AllowSoloGrayBand:  p.VLMRelabelConfig.AllowSoloGrayBand,
			TriageDedupIoU:     p.DataConfig.MergeIoUThreshold,
			PreROIDomainPolicy: p.TrainingConfig.EffectivePreROIDomainPolicy(),
			SyncPrelabelImgsz:  p.TrainingConfig.SyncPrelabelImgszEnabled(),
			TrainImgsz:         trainImgsz,
			TrainRect:          trainRect,
		})
		job, err := s.prelabel.CreateJob(ctx, prelabel.CreateJobInput{
			Name:                 fmt.Sprintf("[CI/CD #%d · 第%d轮] %s", p.ID, r.RoundNo, p.Name),
			Description:          fmt.Sprintf("模型 CI/CD #%d 第 %d 轮 AI 流水线挖掘（输入模型 #%d）", p.ID, r.RoundNo, modelID),
			ProjectID:            &projID,
			PresetKey:            "cicd_pipeline",
			PipelineTemplateID:   p.PipelineTemplateID,
			PipelineTemplateName: p.PipelineTemplateName,
			Pipeline:             guardedSteps,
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "启动本轮 AI 流水线预标注失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET prelabel_job_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, job.ID)
		return
	}

	job, err := s.prelabel.GetJob(ctx, *r.PrelabelJobID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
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
		if !s.isStillRunning(ctx, p.ID, r.ID) {
			return
		}
		snaps, serr := s.prelabel.ListJobTargetSnapshots(ctx, job.ID)
		if serr != nil {
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StagePrelabeling, "读取预标注分桶结果失败："+serr.Error(), "")
			return
		}
		triage := computeTriageSummary(snaps)
		triageJSON, _ := json.Marshal(triage)
		revID := job.GeneratedReviewIDPtr()
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds
			SET triage_summary = $2::jsonb, review_id = coalesce($3, review_id), updated_at = now()
			WHERE id = $1 AND status = 'running'`, r.ID, triageJSON, revID)

		// Check if any candidate images match target buckets with eligible active boxes.
		excludeImgIDs := map[int64]bool{}
		if p.DataConfig.ProtectBaselineAnnotationsEnabled() {
			protIDs, _ := s.loadProtectedBaselineImages(ctx, p.DataConfig)
			for iid := range protIDs {
				excludeImgIDs[iid] = true
			}
		}
		if p.VLMRelabelConfig.SkipPreviouslyMinedEnabled() && r.RoundNo > 1 {
			for iid := range s.loadPriorMinedImageIDs(ctx, p.ID, r.RoundNo) {
				excludeImgIDs[iid] = true
			}
		}
		skipSoloGray := p.LoopConfig.AutomationMode == AutomationAuto && !p.VLMRelabelConfig.AllowSoloGrayBand
		targetCount := countTargetCandidates(
			snaps,
			p.VLMRelabelConfig.TargetBuckets,
			p.VLMRelabelConfig.SkipFirstPassRejectedEnabled(),
			excludeImgIDs,
			skipSoloGray,
		)
		if targetCount == 0 {
			s.markRoundConverged(ctx, p.ID, r.ID, fmt.Sprintf("第 %d 轮 AI 流水线未挖掘出新的有效目标漏检框（P0=0），迭代自动收敛", r.RoundNo))
			return
		}
		if s.setRoundStage(ctx, p.ID, r.ID, StageVLMLabeling) {
			s.wake()
		}
	}
}

func (s *Service) execVLMLabeling(ctx context.Context, p Pipeline, r Round) {
	if r.PrelabelJobID == nil {
		s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "缺少本轮预标注任务 ID", "")
		return
	}

	// Build enriched class semantic definitions from project_class_profiles + pipeline overrides
	// + baseline human annotation scale guidance.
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
	var scaleStats map[string]prelabel.ClassScaleStats
	if s.prelabel != nil && len(p.DataConfig.BaselineSources) > 0 {
		scaleStats, _ = s.prelabel.ComputeClassScaleStats(
			ctx,
			p.ProjectID,
			p.VLMRelabelConfig.EnabledClasses,
			BuildClassProfileSourceScopes(p.DataConfig.BaselineSources),
		)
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
		if st, ok := scaleStats[cn]; ok && st.ScaleSummary != "" {
			def.ScaleGuidance = st.ScaleSummary
		}
		classDefs = append(classDefs, def)
	}

	objCtx := strings.TrimSpace(p.VLMRelabelConfig.ObjectContext)
	if objCtx == "" {
		objCtx = ExtractVLMObjectContextFromGraph(p.PipelineGraph)
	}

	// Build excluded image IDs for baseline human GT protection and prior-round mined cooldown.
	protectedIDs := map[int64]bool{}
	if p.DataConfig.ProtectBaselineAnnotationsEnabled() {
		protectedIDs, _ = s.loadProtectedBaselineImages(ctx, p.DataConfig)
	}
	priorMinedIDs := map[int64]bool{}
	if r.RoundNo > 1 {
		priorMinedIDs = s.loadPriorMinedImageIDs(ctx, p.ID, r.RoundNo)
	}
	excludeIDs := make([]int64, 0, len(protectedIDs)+len(priorMinedIDs))
	excludeSeen := map[int64]bool{}
	for iid := range protectedIDs {
		if iid > 0 && !excludeSeen[iid] {
			excludeSeen[iid] = true
			excludeIDs = append(excludeIDs, iid)
		}
	}
	if p.VLMRelabelConfig.SkipPreviouslyMinedEnabled() {
		for iid := range priorMinedIDs {
			if iid > 0 && !excludeSeen[iid] {
				excludeSeen[iid] = true
				excludeIDs = append(excludeIDs, iid)
			}
		}
	}

	skipFirstPass := p.VLMRelabelConfig.SkipFirstPassRejectedEnabled()
	skipSoloGray := p.LoopConfig.AutomationMode == AutomationAuto && !p.VLMRelabelConfig.AllowSoloGrayBand
	clsRes, err := s.prelabel.ClassifyJobTargets(ctx, prelabel.ClassifyJobTargetsInput{
		JobID:                 *r.PrelabelJobID,
		TargetBuckets:         p.VLMRelabelConfig.TargetBuckets,
		Classes:               classDefs,
		VLMPresetID:           p.VLMRelabelConfig.VLMPresetID,
		CloudPresetID:         p.VLMRelabelConfig.CloudPresetID,
		CloudMode:             p.VLMRelabelConfig.CloudMode,
		CloudConfThreshold:    p.VLMRelabelConfig.CloudConfThreshold,
		MinConfidence:         p.VLMRelabelConfig.MinConfidence,
		Votes:                 p.VLMRelabelConfig.Votes,
		Workers:               p.VLMRelabelConfig.Workers,
		CropExpand:            p.VLMRelabelConfig.CropExpand,
		MinCropPx:             p.VLMRelabelConfig.MinCropPx,
		ObjectContext:         objCtx,
		DisableThinking:       p.VLMRelabelConfig.DisableThinking,
		PanelPrefix:           fmt.Sprintf("cicd_%d_r%d", p.ID, r.RoundNo),
		SkipFirstPassRejected: &skipFirstPass,
		ExcludeImageIDs:       excludeIDs,
		SkipSoloGrayBand:      skipSoloGray,
	})
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "VLM 真实标签二次识别失败："+err.Error(), "")
		return
	}
	if !s.isStillRunning(ctx, p.ID, r.ID) {
		return
	}

	// Detect total VLM service outage (100% call/read failures) so it fails the
	// round instead of masquerading as "converged with 0 accepted P0 images".
	if clsRes.TargetImages > 0 && clsRes.AcceptedBoxes == 0 &&
		(clsRes.FailedImages == clsRes.TargetImages || (clsRes.InputBoxes > 0 && clsRes.ErrorBoxes == clsRes.InputBoxes)) {
		errMsg := "VLM 服务调用全部失败"
		if strings.TrimSpace(clsRes.FirstError) != "" {
			errMsg = "VLM 服务调用全部失败：" + strings.TrimSpace(clsRes.FirstError)
		}
		s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, errMsg, "")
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageVLMLabeling, "保存 VLM 二次识别结果失败："+err.Error(), "")
			return
		}
		if it.AcceptedCount > 0 && !prevAcceptedImgs[it.ImageID] {
			newImagesCount++
		}
		if r.ReviewID != nil {
			rBoxes := make([]review.ResultBox, 0, it.AcceptedCount)
			aiBoxes := make([]map[string]any, 0, len(it.ClassifiedBoxes))
			for _, b := range it.ClassifiedBoxes {
				aiBox := map[string]any{
					"x1":            b.X1,
					"y1":            b.Y1,
					"x2":            b.X2,
					"y2":            b.Y2,
					"label":         b.Label,
					"score":         b.Score,
					"source_model":  b.SourceModel,
					"review_status": b.ReviewStatus,
					"rejected":      b.Rejected,
				}
				if b.VLM != nil {
					aiBox["vlm"] = b.VLM
					if b.VLM.Panel != "" && r.PrelabelJobID != nil {
						aiBox["review_panel_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/review_panels/%s", *r.PrelabelJobID, path.Base(b.VLM.Panel))
					}
				}
				if b.MaskPath != "" && r.PrelabelJobID != nil {
					aiBox["mask_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/masks/%s", *r.PrelabelJobID, path.Base(b.MaskPath))
					aiBox["mask_area"] = b.MaskArea
					aiBox["mask_score"] = b.MaskScore
				}
				if b.HeatStats != nil {
					aiBox["heat_stats"] = b.HeatStats
				}
				aiBoxes = append(aiBoxes, aiBox)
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
				"boxes":       aiBoxes,
				"vlm_records": it.VLMRecords,
			})
			reviewUpdates = append(reviewUpdates, review.PrelabelImageUpdate{
				ImageID:    it.ImageID,
				Boxes:      rBoxes,
				AIMetadata: aiMeta,
			})
		}
	}

	if !s.isStillRunning(ctx, p.ID, r.ID) {
		return
	}

	if r.ReviewID != nil && len(reviewUpdates) > 0 && s.reviews != nil {
		if uerr := s.reviews.ApplyPrelabelImageUpdates(ctx, *r.ReviewID, reviewUpdates); uerr != nil {
			s.log.Warn("cicd sync vlm labels to review failed", "cicd_id", p.ID, "review_id", *r.ReviewID, "err", uerr)
		}
	}

	vlmSummary := VLMLabelSummary{
		TargetImages:          clsRes.TargetImages,
		InputBoxes:            clsRes.InputBoxes,
		AcceptedBoxes:         clsRes.AcceptedBoxes,
		RejectedBoxes:         clsRes.RejectedBoxes,
		AcceptedImages:        clsRes.AcceptedImages,
		NewImages:             newImagesCount,
		FailedImages:          clsRes.FailedImages,
		SkippedFirstPassBoxes: clsRes.SkippedFirstPassBoxes,
		SkippedSoloGrayImages: clsRes.SkippedSoloGrayImages,
		ClassCounts:           clsRes.ClassCounts,
	}
	for _, eid := range clsRes.SkippedExcludedImageIDs {
		if protectedIDs[eid] {
			vlmSummary.SkippedProtectedImages++
		} else {
			vlmSummary.SkippedMinedImages++
		}
	}
	vlmSumJSON, _ := json.Marshal(vlmSummary)
	_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET vlm_label_summary = $2::jsonb, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, vlmSumJSON)

	if p.LoopConfig.AutomationMode == AutomationHumanGate {
		_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
			ptag, err := tx.Exec(ctx, `UPDATE cicd_pipelines SET status = 'waiting_review', updated_at = now() WHERE id = $1 AND status = 'running'`, p.ID)
			if err != nil || ptag.RowsAffected() == 0 {
				return err
			}
			_, err = tx.Exec(ctx, `UPDATE cicd_rounds SET status = 'waiting_review', stage = 'waiting_review', updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID)
			return err
		})
		return
	}

	minP0 := p.LoopConfig.MinNewP0Images
	if vlmSummary.AcceptedImages == 0 {
		reason := fmt.Sprintf("第 %d 轮 VLM 复核后无有效新增 P0 缺陷样本，自动收敛停止", r.RoundNo)
		s.markRoundConverged(ctx, p.ID, r.ID, reason)
		return
	}
	if minP0 > 0 && vlmSummary.AcceptedImages < minP0 {
		reason := fmt.Sprintf("第 %d 轮通过 VLM 真标签过滤的有效 P0 图共 %d 张（低于收敛阈值 %d 张），自动收敛停止",
			r.RoundNo, vlmSummary.AcceptedImages, minP0)
		s.markRoundConverged(ctx, p.ID, r.ID, reason)
		return
	}

	if s.setRoundStage(ctx, p.ID, r.ID, StageMergingDataset) {
		s.wake()
	}
}

func (s *Service) execMergingDataset(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	// Load ALL classified items from this round (unbounded, unlike paginated HTTP API).
	vlmItems, err := s.listAllRoundVLMItems(ctx, r.ID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		s.failRound(ctx, p.ID, r.ID, StageMergingDataset, "读取本轮 VLM 识别明细失败："+err.Error(), "")
		return
	}

	// When human review gate ran, honor the latest human-edited VOC boxes from the review task.
	var reviewBoxMap map[int64][]dataset.AnnotationObject
	if p.LoopConfig.AutomationMode == AutomationHumanGate && r.ReviewID != nil && s.reviews != nil {
		rm, rerr := s.reviews.ReadReviewBoxes(ctx, *r.ReviewID)
		if rerr != nil {
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageMergingDataset, "读取人工审图确认后的标注框失败："+rerr.Error(), "")
			return
		}
		reviewBoxMap = rm
	}

	// Load protected baseline human-annotated images so mining never overwrites ground truth.
	var protectedByDatasetRel map[int64]map[string]bool
	if p.DataConfig.ProtectBaselineAnnotationsEnabled() {
		_, protectedByDatasetRel = s.loadProtectedBaselineImages(ctx, p.DataConfig)
	}
	isProtectedImage := func(did int64, rel string) bool {
		return protectedByDatasetRel[did] != nil && protectedByDatasetRel[did][rel]
	}

	// Build ingest-time VOC sanitization & granularity alignment options.
	var classScaleBounds map[string]prelabel.ClassScaleStats
	if p.DataConfig.GranularityFilterEnabled() && s.prelabel != nil && len(p.DataConfig.BaselineSources) > 0 {
		classScaleBounds, _ = s.prelabel.ComputeClassScaleStats(
			ctx,
			p.ProjectID,
			p.VLMRelabelConfig.EnabledClasses,
			BuildClassProfileSourceScopes(p.DataConfig.BaselineSources),
		)
	}
	clusterGap := 0
	if p.DataConfig.GranularityFilterEnabled() {
		if p.DataConfig.FragmentMergeGapPx > 0 {
			clusterGap = p.DataConfig.FragmentMergeGapPx
		} else if p.DataConfig.FragmentMergeGapPx == 0 {
			clusterGap = 12
		}
	}
	sanitizeOpts := VOCSanitizeOptions{
		IoUThreshold:     p.DataConfig.MergeIoUThreshold,
		ContainThreshold: 0.80,
		MinBoxSidePx:     p.DataConfig.MinBoxSidePx,
		MinBoxAreaPx:     p.DataConfig.MinBoxAreaPx,
		ClusterGapPx:     clusterGap,
		ClassScaleBounds: classScaleBounds,
	}

	// Collect per-dataset images to merge.
	type mergeEntry struct {
		relPath   string
		width     *int
		height    *int
		objects   []dataset.AnnotationObject
		kind      string // "p0", "p2a", "p3ok"
		riskScore float64
	}
	byDataset := map[int64]map[string]mergeEntry{}
	addEntry := func(did int64, relPath string, w, h *int, objs []dataset.AnnotationObject, kind string, riskScore float64) {
		if byDataset[did] == nil {
			byDataset[did] = map[string]mergeEntry{}
		}
		byDataset[did][relPath] = mergeEntry{relPath: relPath, width: w, height: h, objects: objs, kind: kind, riskScore: riskScore}
	}

	skippedProtected := 0
	droppedTinyBoxes, dedupDroppedBoxes, mergedFragmentBoxes := 0, 0, 0

	type p0Candidate struct {
		datasetID int64
		imageID   int64
		relPath   string
		objects   []dataset.AnnotationObject
		maxConf   float64
		riskScore float64
	}
	p0Candidates := make([]p0Candidate, 0, len(vlmItems))
	for _, it := range vlmItems {
		if isProtectedImage(it.DatasetID, it.RelPath) {
			skippedProtected++
			continue
		}
		var scored []ScoredVOCBox
		maxConf := 0.0
		if reviewBoxMap != nil {
			for _, voc := range filterValidVOCBoxes(reviewBoxMap[it.ImageID]) {
				scored = append(scored, ScoredVOCBox{Obj: voc, Score: 1.0})
			}
			if len(scored) > 0 {
				maxConf = 1.0
			}
		} else {
			for _, b := range it.ClassifiedBoxes {
				if b.Rejected {
					continue
				}
				if voc, ok := prelabelBoxToVOC(b); ok {
					sc := b.Score
					if b.VLM != nil && b.VLM.Confidence > sc {
						sc = b.VLM.Confidence
					}
					if sc > maxConf {
						maxConf = sc
					}
					scored = append(scored, ScoredVOCBox{Obj: voc, Score: sc})
				}
			}
		}
		objs, dt, dd, mf := SanitizeAndDeduplicateVOCBoxes(scored, sanitizeOpts)
		droppedTinyBoxes += dt
		dedupDroppedBoxes += dd
		mergedFragmentBoxes += mf
		if len(objs) == 0 {
			continue
		}
		p0Candidates = append(p0Candidates, p0Candidate{
			datasetID: it.DatasetID,
			imageID:   it.ImageID,
			relPath:   it.RelPath,
			objects:   objs,
			maxConf:   maxConf,
			riskScore: it.RiskScore,
		})
	}

	p0Truncated := 0
	if p.DataConfig.MaxP0PerRound > 0 && len(p0Candidates) > p.DataConfig.MaxP0PerRound {
		slices.SortStableFunc(p0Candidates, func(a, b p0Candidate) int {
			if a.maxConf != b.maxConf {
				if a.maxConf > b.maxConf {
					return -1
				}
				return 1
			}
			if a.riskScore != b.riskScore {
				if a.riskScore > b.riskScore {
					return -1
				}
				return 1
			}
			if len(a.objects) != len(b.objects) {
				if len(a.objects) > len(b.objects) {
					return -1
				}
				return 1
			}
			if a.imageID < b.imageID {
				return -1
			}
			if a.imageID > b.imageID {
				return 1
			}
			return 0
		})
		p0Truncated = len(p0Candidates) - p.DataConfig.MaxP0PerRound
		p0Candidates = p0Candidates[:p.DataConfig.MaxP0PerRound]
	}

	p0Count, p2aCount, p3okCount := 0, 0, 0
	for _, cand := range p0Candidates {
		addEntry(cand.datasetID, cand.relPath, nil, nil, cand.objects, "p0", cand.riskScore)
		p0Count++
	}

	// Optionally include P2a high-conf YOLO boxes and/or dynamically rationed P3_OK clean negatives.
	var p3Candidates []prelabel.JobBucketImageSnapshot
	if (p.DataConfig.IncludeP2YoloOK || p.DataConfig.IncludeP3OKNegatives) && r.PrelabelJobID != nil {
		if snaps, serr := s.prelabel.ListJobTargetSnapshots(ctx, *r.PrelabelJobID); serr == nil {
			for _, sn := range snaps {
				if byDataset[sn.DatasetID] != nil {
					if _, exists := byDataset[sn.DatasetID][sn.RelPath]; exists {
						continue
					}
				}
				if isProtectedImage(sn.DatasetID, sn.RelPath) {
					if (p.DataConfig.IncludeP2YoloOK && sn.TriageBucket == prelabel.TriageBucketP2YoloOK) ||
						(p.DataConfig.IncludeP3OKNegatives && sn.TriageBucket == prelabel.TriageBucketP3OK) {
						skippedProtected++
					}
					continue
				}
				if p.DataConfig.IncludeP2YoloOK && sn.TriageBucket == prelabel.TriageBucketP2YoloOK {
					var scored []ScoredVOCBox
					if reviewBoxMap != nil {
						if reviewed, ok := reviewBoxMap[sn.ImageID]; ok {
							for _, voc := range filterValidVOCBoxes(reviewed) {
								scored = append(scored, ScoredVOCBox{Obj: voc, Score: 1.0})
							}
						}
					} else {
						for _, b := range sn.Boxes {
							if !b.Rejected {
								if voc, ok := prelabelBoxToVOC(b); ok {
									scored = append(scored, ScoredVOCBox{Obj: voc, Score: b.Score})
								}
							}
						}
					}
					objs, dt, dd, mf := SanitizeAndDeduplicateVOCBoxes(scored, sanitizeOpts)
					droppedTinyBoxes += dt
					dedupDroppedBoxes += dd
					mergedFragmentBoxes += mf
					if len(objs) > 0 {
						addEntry(sn.DatasetID, sn.RelPath, sn.Width, sn.Height, objs, "p2a", sn.RiskScore)
						p2aCount++
					}
				} else if p.DataConfig.IncludeP3OKNegatives && sn.TriageBucket == prelabel.TriageBucketP3OK {
					p3Candidates = append(p3Candidates, sn)
				}
			}
		}
	}

	// Gather prior CI/CD review versions per dataset for cross-round IoU dedup merging
	// and P3_OK prior-annotation safety checks.
	prevVersionsByDataset := collectPriorRoundVersions(allRounds, r.RoundNo)
	baselineByDataset := map[int64]dataversion.SourceInput{}
	for _, bs := range p.DataConfig.BaselineSources {
		baselineByDataset[bs.DatasetID] = bs
	}

	p3Cap := 0
	if p.DataConfig.IncludeP3OKNegatives && len(p3Candidates) > 0 {
		p3Cap = ComputeDynamicP3OKCap(p0Count+p2aCount, p.DataConfig.P3OKMaxPerRound, p.DataConfig.P3OKPosRatio)
		if p3Cap > 0 {
			// Load prior annotations for P3_OK candidate paths so we can filter out
			// already-defective images BEFORE enforcing the global cleanest p3Cap quota
			// across all mining datasets.
			p3PathsByDataset := map[int64][]string{}
			for _, sn := range p3Candidates {
				p3PathsByDataset[sn.DatasetID] = append(p3PathsByDataset[sn.DatasetID], sn.RelPath)
			}
			p3PrevByDataset := make(map[int64]map[string][]dataset.AnnotationObject, len(p3PathsByDataset))
			for did, paths := range p3PathsByDataset {
				p3PrevByDataset[did] = s.loadPriorAnnotationsForDataset(ctx, did, paths, prevVersionsByDataset[did], baselineByDataset[did])
			}
			// Prefer the cleanest P3_OK images (lowest risk_score) globally across all datasets.
			slices.SortStableFunc(p3Candidates, func(a, b prelabel.JobBucketImageSnapshot) int {
				if a.RiskScore != b.RiskScore {
					if a.RiskScore < b.RiskScore {
						return -1
					}
					return 1
				}
				if a.DatasetID != b.DatasetID {
					if a.DatasetID < b.DatasetID {
						return -1
					}
					return 1
				}
				return strings.Compare(a.RelPath, b.RelPath)
			})
			for _, sn := range p3Candidates {
				if p3okCount >= p3Cap {
					break
				}
				if len(p3PrevByDataset[sn.DatasetID][sn.RelPath]) > 0 {
					continue
				}
				addEntry(sn.DatasetID, sn.RelPath, sn.Width, sn.Height, []dataset.AnnotationObject{}, "p3ok", sn.RiskScore)
				p3okCount++
			}
		}
	}

	if p0Count+p2aCount+p3okCount == 0 {
		s.markRoundConverged(ctx, p.ID, r.ID, fmt.Sprintf("第 %d 轮审核后没有可合并入训的新增有效样本，迭代收敛结束", r.RoundNo))
		return
	}

	// Build optional VersionModel metadata for dataset review versions.
	var srcModel dataset.VersionModel
	if r.InputModelID != nil && *r.InputModelID > 0 && s.models != nil {
		if m, merr := s.models.GetModel(ctx, *r.InputModelID); merr == nil {
			srcModel = dataset.VersionModel{
				ID:          m.ID,
				ProjectID:   m.Project.ID,
				ProjectName: m.Project.Name,
				Version:     m.Version,
				YOLOVersion: m.YOLOVersion,
				Task:        m.Task,
				FileName:    m.FileName,
			}
		}
	}

	// Preserve any already-created ready review versions from a partial prior attempt.
	createdVersionIDs := map[string]int64{}
	for did, vid := range r.DatasetVersionIDs {
		if vid > 0 {
			var ready bool
			if err := s.db.QueryRow(ctx, `SELECT EXISTS (
				SELECT 1 FROM dataset_versions WHERE id = $1 AND dataset_id = $2 AND status = 'ready' AND deleted_at IS NULL
			)`, vid, did).Scan(&ready); err == nil && ready {
				createdVersionIDs[strconv.FormatInt(did, 10)] = vid
			}
		}
	}

	datasetIDs := make([]int64, 0, len(byDataset))
	for did := range byDataset {
		datasetIDs = append(datasetIDs, did)
	}
	slices.Sort(datasetIDs)

	postMergeDedupOpts := VOCSanitizeOptions{
		IoUThreshold:     p.DataConfig.MergeIoUThreshold,
		ContainThreshold: 0.80,
		MinBoxSidePx:     p.DataConfig.MinBoxSidePx,
		MinBoxAreaPx:     p.DataConfig.MinBoxAreaPx,
	}

	mergedTotal := 0
	actualP0, actualP2a, actualP3ok := 0, 0, 0
	for _, did := range datasetIDs {
		if !s.isStillRunning(ctx, p.ID, r.ID) {
			return
		}
		entries := byDataset[did]
		if len(entries) == 0 {
			continue
		}
		dsKey := strconv.FormatInt(did, 10)
		if existingVID, ok := createdVersionIDs[dsKey]; ok && existingVID > 0 {
			var imgCnt int
			if err := s.db.QueryRow(ctx, `SELECT image_count FROM dataset_versions WHERE id = $1`, existingVID).Scan(&imgCnt); err == nil && imgCnt > 0 {
				mergedTotal += imgCnt
				for _, e := range entries {
					switch e.kind {
					case "p0":
						actualP0++
					case "p2a":
						actualP2a++
					case "p3ok":
						actualP3ok++
					}
				}
				continue
			}
			delete(createdVersionIDs, dsKey)
		}

		// Sort entries deterministically (p0/p2a first, then p3ok by lowest risk_score).
		orderedEntries := make([]mergeEntry, 0, len(entries))
		for _, e := range entries {
			orderedEntries = append(orderedEntries, e)
		}
		slices.SortStableFunc(orderedEntries, func(a, b mergeEntry) int {
			kindRank := func(k string) int {
				switch k {
				case "p0":
					return 0
				case "p2a":
					return 1
				default:
					return 2
				}
			}
			ra, rb := kindRank(a.kind), kindRank(b.kind)
			if ra != rb {
				if ra < rb {
					return -1
				}
				return 1
			}
			if a.kind == "p3ok" && a.riskScore != b.riskScore {
				if a.riskScore < b.riskScore {
					return -1
				}
				return 1
			}
			return strings.Compare(a.relPath, b.relPath)
		})

		targetPaths := make([]string, 0, len(orderedEntries))
		for _, e := range orderedEntries {
			targetPaths = append(targetPaths, e.relPath)
		}
		// Load previous effective boxes for these paths to prevent overwriting prior defects.
		prevBoxesByPath := s.loadPriorAnnotationsForDataset(ctx, did, targetPaths, prevVersionsByDataset[did], baselineByDataset[did])

		vImages := make([]dataset.VersionImage, 0, len(orderedEntries))
		dsP0, dsP2a, dsP3ok := 0, 0, 0
		for _, e := range orderedEntries {
			prev := prevBoxesByPath[e.relPath]
			// Never overwrite an image that already has defect boxes with an empty P3_OK negative!
			if e.kind == "p3ok" {
				if len(prev) > 0 {
					continue
				}
				if p3Cap > 0 && actualP3ok+dsP3ok >= p3Cap {
					continue
				}
			}
			finalObjs := e.objects
			if len(prev) > 0 && len(e.objects) > 0 {
				merged := MergeBoxesIoU(prev, e.objects, p.DataConfig.MergeIoUThreshold)
				scoredMerged := make([]ScoredVOCBox, 0, len(merged))
				// Preserve incoming boxes at higher priority than stale prior pseudo boxes during intra-image dedup.
				splitIdx := len(merged) - len(e.objects)
				for idx, o := range merged {
					sc := 0.8
					if idx >= splitIdx {
						sc = 1.0
					}
					scoredMerged = append(scoredMerged, ScoredVOCBox{Obj: o, Score: sc})
				}
				cleanFinal, dt, dd, _ := SanitizeAndDeduplicateVOCBoxes(scoredMerged, postMergeDedupOpts)
				droppedTinyBoxes += dt
				dedupDroppedBoxes += dd
				finalObjs = cleanFinal
			}
			vImages = append(vImages, dataset.VersionImage{
				Path:         e.relPath,
				ReviewStatus: "needs_sample", // Required so DataVersion takes these images when IncludeBase=false.
				Width:        e.width,
				Height:       e.height,
				Objects:      finalObjs,
			})
			switch e.kind {
			case "p0":
				dsP0++
			case "p2a":
				dsP2a++
			case "p3ok":
				dsP3ok++
			}
		}
		if len(vImages) == 0 {
			continue
		}

		note := fmt.Sprintf("[CI/CD #%d · 第%d轮] 自动沉淀 %d 张样本（P0:%d / P2a:%d / P3_OK:%d）",
			p.ID, r.RoundNo, len(vImages), dsP0, dsP2a, dsP3ok)
		src := dataset.VersionSource{
			ReviewName: fmt.Sprintf("CI/CD #%d · 第%d轮", p.ID, r.RoundNo),
			Statuses:   []string{"needs_sample"},
			Model:      srcModel,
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageMergingDataset, "沉淀数据集审图版本失败："+cerr.Error(), "")
			return
		}
		createdVersionIDs[dsKey] = ref.ID
		mergedTotal += ref.ImageCount
		actualP0 += dsP0
		actualP2a += dsP2a
		actualP3ok += dsP3ok
		// Persist created version IDs incrementally so partial failures don't orphan versions on retry.
		if partJSON, merr := json.Marshal(createdVersionIDs); merr == nil {
			_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET dataset_version_ids = $2::jsonb, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, partJSON)
		}
	}

	if mergedTotal == 0 {
		s.markRoundConverged(ctx, p.ID, r.ID, fmt.Sprintf("第 %d 轮去重后没有可沉淀入训的新增有效样本，迭代收敛结束", r.RoundNo))
		return
	}

	dvIDsJSON, _ := json.Marshal(createdVersionIDs)
	dsSum := DatasetSummary{
		MergedImages:           mergedTotal,
		P0MergedImages:         actualP0,
		P0TruncatedImages:      p0Truncated,
		P2aMergedImages:        actualP2a,
		P3OKMergedImages:       actualP3ok,
		SkippedProtectedImages: skippedProtected,
		DroppedTinyBoxes:       droppedTinyBoxes,
		DedupDroppedBoxes:      dedupDroppedBoxes,
		MergedFragmentBoxes:    mergedFragmentBoxes,
	}
	dsSumJSON, _ := json.Marshal(dsSum)
	tag, _ := s.db.Exec(ctx, `UPDATE cicd_rounds
		SET dataset_version_ids = $2::jsonb, dataset_summary = $3::jsonb, stage = $4, updated_at = now()
		WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $5 AND status = 'running')`,
		r.ID, dvIDsJSON, dsSumJSON, StageBuildingDataVersion, p.ID)
	if tag.RowsAffected() > 0 {
		s.wake()
	}
}

func (s *Service) execBuildingDataVersion(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	if r.DataVersionID == nil {
		if err := s.ensureProjectDatasets(ctx, p.ProjectID, p.MiningDatasetIDs); err != nil {
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "关联项目数据集失败："+err.Error(), "")
			return
		}
		cl, err := s.projects.ListClasses(ctx, p.ProjectID)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "读取项目类别失败："+err.Error(), "")
			return
		}

		// Filter IgnoreLabels against the current project class list so newly added
		// classes don't conflict with inherited baseline IgnoreLabels.
		classSet := make(map[string]bool, len(cl.Classes))
		for _, c := range cl.Classes {
			classSet[c.Name] = true
		}
		ignoreLabels := make([]string, 0, len(p.DataConfig.IgnoreLabels))
		for _, lb := range p.DataConfig.IgnoreLabels {
			if !classSet[lb] {
				ignoreLabels = append(ignoreLabels, lb)
			}
		}

		// Collect cumulative CI/CD review versions for rounds 1..r.RoundNo (newest first).
		cumVersions := collectCumulativeRoundVersions(allRounds, r.RoundNo)
		sources := BuildCumulativeSources(p.DataConfig.BaselineSources, p.MiningDatasetIDs, cumVersions, p.DataConfig.Scope)
		if len(sources) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "没有可用于构建训练数据版本的数据源", "")
			return
		}
		cicdVersionIDs := flattenRoundVersionIDs(cumVersions)
		splitCfg := p.DataConfig.Split
		if p.DataConfig.FreezeBaselineValEnabled() {
			baseID := *p.DataConfig.BaselineDataVersionID
			splitCfg.PinValFromVersionID = &baseID
		}
		var augCfg *dataversion.Augmentation
		if p.DataConfig.Augmentation != nil {
			cp := *p.DataConfig.Augmentation
			cp.Methods = slices.Clone(p.DataConfig.Augmentation.Methods)
			if p.DataConfig.SkipPseudoAugmentationEnabled() && len(cicdVersionIDs) > 0 {
				cp.SkipReviewVersionIDs = cicdVersionIDs
			}
			augCfg = &cp
		}
		repeatWeight := p.DataConfig.BaselineRepeatWeight
		var repeatExclude []int64
		if repeatWeight > 1 && len(cicdVersionIDs) > 0 {
			repeatExclude = cicdVersionIDs
		}
		dv, err := s.dataVersions.Create(ctx, dataversion.CreateInput{
			ProjectID:               p.ProjectID,
			Note:                    fmt.Sprintf("[CI/CD #%d · 第%d轮] %s 自动累积数据版本", p.ID, r.RoundNo, p.Name),
			ClassVersion:            cl.Version,
			Sources:                 sources,
			Split:                   splitCfg,
			Scope:                   p.DataConfig.Scope,
			IncludeEmpty:            p.DataConfig.IncludeEmpty || p.DataConfig.IncludeP3OKNegatives,
			IgnoreLabels:            ignoreLabels,
			Augmentation:            augCfg,
			BaselineRepeatWeight:    repeatWeight,
			RepeatExcludeVersionIDs: repeatExclude,
		})
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageBuildingDataVersion, "创建冻结数据版本失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET data_version_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, dv.ID)
		return
	}

	dv, err := s.dataVersions.Get(ctx, *r.DataVersionID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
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
		tag, _ := s.db.Exec(ctx, `UPDATE cicd_rounds SET dataset_summary = $2::jsonb, stage = $3, updated_at = now()
			WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $4 AND status = 'running')`,
			r.ID, dsSumJSON, StageTraining, p.ID)
		if tag.RowsAffected() > 0 {
			s.wake()
		}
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
		overrideHasDevice := false
		for k, v := range p.TrainingConfig.ParamsOverride {
			params[k] = v
			if k == "device" && !isEmptyDeviceParam(v) {
				overrideHasDevice = true
			}
		}
		// Template params contain "device": nil when unspecified; apply ComputeConfig.TargetDevice
		// whenever ParamsOverride did not explicitly specify a non-empty device and current device is empty.
		if !overrideHasDevice && isEmptyDeviceParam(params["device"]) && p.ComputeConfig.TargetDevice != "" {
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageTraining, "创建 YOLO 自动训练任务失败："+err.Error(), "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET training_job_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, job.ID)
		return
	}

	job, err := s.training.Get(ctx, *r.TrainingJobID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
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
		if !s.isStillRunning(ctx, p.ID, r.ID) {
			return
		}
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
				if ctx.Err() != nil {
					return
				}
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
			tag, _ := s.db.Exec(ctx, `UPDATE cicd_rounds
				SET training_summary = $2::jsonb, output_model_id = $3, stage = $4, updated_at = now()
				WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $5 AND status = 'running')`,
				r.ID, tSumJSON, *outModelID, StageEvaluating, p.ID)
			if tag.RowsAffected() > 0 {
				s.wake()
			}
		} else {
			nextStage := StageCompleted
			if p.DeliveryConfig.AutoExportONNX {
				nextStage = StageExporting
			}
			promoted := false
			_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
				rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
					SET training_summary = $2::jsonb, output_model_id = $3,
						promotion_status = 'promoted', promotion_reason = '训练完成自动晋级（未绑定固定评估集）',
						stage = $4, updated_at = now()
					WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $5 AND status = 'running')`,
					r.ID, tSumJSON, *outModelID, nextStage, p.ID)
				if err != nil || rtag.RowsAffected() == 0 {
					return err
				}
				if _, err := tx.Exec(ctx, `UPDATE cicd_pipelines
					SET current_model_id = $2, best_model_id = $2, no_improve_streak = 0, updated_at = now()
					WHERE id = $1 AND status = 'running'`, p.ID, *outModelID); err != nil {
					return err
				}
				promoted = true
				return nil
			})
			if promoted {
				s.wake()
			}
		}
	}
}

func (s *Service) execEvaluating(ctx context.Context, p Pipeline, allRounds []Round, r Round) {
	if r.OutputModelID == nil {
		s.failRound(ctx, p.ID, r.ID, StageEvaluating, "缺少本轮产出模型 ID，无法运行评估", "")
		return
	}
	if !p.EvaluationConfig.Enabled && r.EvaluationID == nil {
		nextStage := StageCompleted
		if p.DeliveryConfig.AutoExportONNX {
			nextStage = StageExporting
		}
		promoted := false
		_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
			rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
				SET promotion_status = 'promoted', promotion_reason = '训练完成自动晋级（固定评估已关闭）',
					stage = $2, updated_at = now()
				WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $3 AND status = 'running')`,
				r.ID, nextStage, p.ID)
			if err != nil || rtag.RowsAffected() == 0 {
				return err
			}
			if _, err := tx.Exec(ctx, `UPDATE cicd_pipelines
				SET current_model_id = $2, best_model_id = $2, no_improve_streak = 0, updated_at = now()
				WHERE id = $1 AND status = 'running'`, p.ID, *r.OutputModelID); err != nil {
				return err
			}
			promoted = true
			return nil
		})
		if promoted {
			s.wake()
		}
		return
	}
	if r.EvaluationID == nil {
		opts := p.EvaluationConfig.Options
		if (opts.Device == nil || strings.TrimSpace(*opts.Device) == "") && p.ComputeConfig.TargetDevice != "" {
			dev := NormalizeDeviceForEvaluation(p.ComputeConfig.TargetDevice)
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
			if ctx.Err() != nil {
				return
			}
			s.failRound(ctx, p.ID, r.ID, StageEvaluating, "创建固定集模型评估失败："+err.Error(), "")
			return
		}
		if len(evals) == 0 {
			s.failRound(ctx, p.ID, r.ID, StageEvaluating, "创建模型评估未返回评估记录", "")
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET evaluation_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, evals[0].ID)
		return
	}

	ev, err := s.evaluations.Get(ctx, *r.EvaluationID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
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
		if !s.isStillRunning(ctx, p.ID, r.ID) {
			return
		}
		if ev.Summary.FailedImages > 0 && ev.Summary.EvaluatedImages == 0 {
			s.failRound(ctx, p.ID, r.ID, StageEvaluating,
				fmt.Sprintf("候选模型评估样本全部推理失败（0/%d 张成功），无法用于回归门控", ev.Summary.TotalImages), "")
			return
		}
		cand := evalSummaryFromEvaluation(ev)
		best := bestEvalSummarySoFar(p, allRounds, r.RoundNo)
		promoted, reason := EvaluateRegressionGate(best, cand, p.EvaluationConfig.Gate)
		evalJSON, _ := json.Marshal(cand)

		if !promoted {
			_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
				rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
					SET eval_summary = $2::jsonb, promotion_status = 'rejected_regression', promotion_reason = $3,
						status = 'succeeded', stage = 'completed', finished_at = now(), updated_at = now()
					WHERE id = $1 AND status = 'running'`, r.ID, evalJSON, reason)
				if err != nil || rtag.RowsAffected() == 0 {
					return err
				}
				_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
					SET status = 'stopped', completed_rounds = completed_rounds + 1,
						stop_reason = $2, finished_at = now(), updated_at = now()
					WHERE id = $1 AND status = 'running'`, p.ID, "防退化门控拦截："+reason)
				return err
			})
			return
		}

		_, candVal := PrimaryEvalMetric(cand, p.EvaluationConfig.Gate.PrimaryMetric)
		_, bestVal := PrimaryEvalMetric(best, p.EvaluationConfig.Gate.PrimaryMetric)
		isNewBest := !best.HasData || candVal > bestVal+1e-9
		meaningfulImprove := !best.HasData || candVal-bestVal > p.EvaluationConfig.Gate.MinImproveDelta+1e-9

		nextStage := StageCompleted
		if p.DeliveryConfig.AutoExportONNX {
			nextStage = StageExporting
		}
		advanced := false
		_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
			rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
				SET eval_summary = $2::jsonb, promotion_status = 'promoted', promotion_reason = $3,
					stage = $4, updated_at = now()
				WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $5 AND status = 'running')`,
				r.ID, evalJSON, reason, nextStage, p.ID)
			if err != nil || rtag.RowsAffected() == 0 {
				return err
			}
			if isNewBest && meaningfulImprove {
				_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
					SET current_model_id = $2, best_model_id = $2, no_improve_streak = 0, updated_at = now()
					WHERE id = $1 AND status = 'running'`, p.ID, *r.OutputModelID)
			} else if isNewBest {
				_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
					SET current_model_id = $2, best_model_id = $2, no_improve_streak = no_improve_streak + 1, updated_at = now()
					WHERE id = $1 AND status = 'running'`, p.ID, *r.OutputModelID)
			} else {
				_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
					SET current_model_id = $2, no_improve_streak = no_improve_streak + 1, updated_at = now()
					WHERE id = $1 AND status = 'running'`, p.ID, *r.OutputModelID)
			}
			if err != nil {
				return err
			}
			advanced = true
			return nil
		})
		if advanced {
			s.wake()
		}
	}
}

func (s *Service) execExporting(ctx context.Context, p Pipeline, r Round) {
	if !p.DeliveryConfig.AutoExportONNX || r.OutputModelID == nil {
		if s.setRoundStage(ctx, p.ID, r.ID, StageCompleted) {
			s.wake()
		}
		return
	}
	if r.ExportID == nil {
		exp, _, err := s.models.RequestExport(ctx, *r.OutputModelID, p.DeliveryConfig.ONNXRequest())
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			s.log.Warn("cicd auto onnx export request failed (non-fatal)", "cicd_id", p.ID, "round", r.RoundNo, "err", err)
			if s.setRoundStage(ctx, p.ID, r.ID, StageCompleted) {
				s.wake()
			}
			return
		}
		_, _ = s.db.Exec(ctx, `UPDATE cicd_rounds SET export_id = $2, updated_at = now() WHERE id = $1 AND status = 'running'`, r.ID, exp.ID)
		return
	}
	exp, err := s.models.GetExport(ctx, *r.OutputModelID, *r.ExportID)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		s.log.Warn("cicd auto onnx export status check failed (non-fatal)", "cicd_id", p.ID, "round", r.RoundNo, "export_id", *r.ExportID, "err", err)
		if s.setRoundStage(ctx, p.ID, r.ID, StageCompleted) {
			s.wake()
		}
		return
	}
	if exp.Status == model.ExportQueued || exp.Status == model.ExportRunning {
		return
	}
	if exp.Status != model.ExportSucceeded {
		s.log.Warn("cicd auto onnx export did not succeed (non-fatal)", "cicd_id", p.ID, "round", r.RoundNo, "export_id", exp.ID, "status", exp.Status, "err", exp.Error)
	}
	if s.setRoundStage(ctx, p.ID, r.ID, StageCompleted) {
		s.wake()
	}
}

func (s *Service) finishRoundAndCheckLoop(ctx context.Context, p Pipeline, r Round) {
	var completed, streak int
	finished := false
	_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET status = 'succeeded', stage = 'completed', finished_at = coalesce(finished_at, now()), updated_at = now()
			WHERE id = $1 AND status = 'running'`, r.ID)
		if err != nil || rtag.RowsAffected() == 0 {
			return err
		}
		if err := tx.QueryRow(ctx, `UPDATE cicd_pipelines
			SET completed_rounds = completed_rounds + 1, updated_at = now()
			WHERE id = $1 AND status = 'running'
			RETURNING completed_rounds, no_improve_streak`, p.ID).Scan(&completed, &streak); err != nil {
			return err
		}
		finished = true
		return nil
	})
	if !finished {
		return
	}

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

func (s *Service) setRoundStage(ctx context.Context, cicdID, roundID int64, stage string) bool {
	tag, err := s.db.Exec(ctx, `UPDATE cicd_rounds SET stage = $2, updated_at = now()
		WHERE id = $1 AND status = 'running' AND EXISTS (SELECT 1 FROM cicd_pipelines WHERE id = $3 AND status = 'running')`,
		roundID, stage, cicdID)
	return err == nil && tag.RowsAffected() > 0
}

func (s *Service) markRoundConverged(ctx context.Context, cicdID, roundID int64, reason string) {
	_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET status = 'skipped_converged', stage = 'completed', promotion_status = 'skipped',
				promotion_reason = $2, finished_at = now(), updated_at = now()
			WHERE id = $1 AND status = 'running'`, roundID, reason)
		if err != nil || rtag.RowsAffected() == 0 {
			return err
		}
		_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
			SET status = 'completed', stop_reason = $2, finished_at = now(), updated_at = now()
			WHERE id = $1 AND status = 'running'`, cicdID, reason)
		return err
	})
}

func (s *Service) completePipeline(ctx context.Context, cicdID int64, reason string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'completed', stop_reason = $2, finished_at = now(), updated_at = now()
		WHERE id = $1 AND status = 'running'`, cicdID, reason)
}

func (s *Service) failRound(ctx context.Context, cicdID, roundID int64, stage, msg, detail string) {
	_ = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET status = 'failed', stage = $2, error = $3, error_detail = $4, finished_at = now(), updated_at = now()
			WHERE id = $1 AND status = 'running'`, roundID, stage, msg, detail)
		if err != nil || rtag.RowsAffected() == 0 {
			return err
		}
		_, err = tx.Exec(ctx, `UPDATE cicd_pipelines
			SET status = 'failed', error = $2, error_detail = $3, finished_at = now(), updated_at = now()
			WHERE id = $1 AND status = 'running'`, cicdID, msg, detail)
		return err
	})
}

func (s *Service) failPipelineOnly(ctx context.Context, cicdID int64, msg, detail string) {
	_, _ = s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'failed', error = $2, error_detail = $3, finished_at = now(), updated_at = now()
		WHERE id = $1 AND status = 'running'`, cicdID, msg, detail)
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

func countTargetCandidates(
	snaps []prelabel.JobBucketImageSnapshot,
	targetBuckets []string,
	skipFirstPassRejected bool,
	excludeImageIDs map[int64]bool,
	skipSoloGrayBand bool,
) int {
	hasTriage := false
	for _, sn := range snaps {
		if sn.TriageBucket != "" {
			hasTriage = true
			break
		}
	}
	cnt := 0
	for _, sn := range snaps {
		if excludeImageIDs[sn.ImageID] {
			continue
		}
		if hasTriage && len(targetBuckets) > 0 && !slices.Contains(targetBuckets, sn.TriageBucket) {
			continue
		}
		active, _ := prelabel.FilterSecondPassBoxes(sn.Boxes, skipFirstPassRejected)
		if len(active) == 0 {
			continue
		}
		if skipSoloGrayBand && prelabel.IsSoloYOLOGrayBandBoxes(active, 0.25) {
			continue
		}
		cnt++
	}
	return cnt
}

func flattenRoundVersionIDs(byDataset map[int64][]int64) []int64 {
	var out []int64
	for _, vids := range byDataset {
		for _, vid := range vids {
			if vid > 0 && !slices.Contains(out, vid) {
				out = append(out, vid)
			}
		}
	}
	slices.Sort(out)
	return out
}

func (s *Service) resolveEffectiveTrainingImgszAndRect(ctx context.Context, cfg TrainingConfig) (any, *bool) {
	params := map[string]any{}
	if cfg.TemplateID != nil && *cfg.TemplateID > 0 && s.training != nil {
		if tpl, err := s.training.GetTemplate(ctx, *cfg.TemplateID); err == nil {
			for k, v := range tpl.Params {
				params[k] = v
			}
		}
	}
	for k, v := range cfg.ParamsOverride {
		params[k] = v
	}
	var imgsz any
	if v, ok := params["imgsz"]; ok && v != nil {
		imgsz = v
	}
	var rectPtr *bool
	if v, ok := params["rect"].(bool); ok {
		cp := v
		rectPtr = &cp
	}
	return imgsz, rectPtr
}

// loadProtectedBaselineImages collects every image that already carries human
// ground-truth annotations in the pipeline's baseline DataVersion or baseline
// sources so CI/CD mining never overwrites human labels with pseudo boxes.
func (s *Service) loadProtectedBaselineImages(ctx context.Context, cfg DataConfig) (map[int64]bool, map[int64]map[string]bool) {
	byID := map[int64]bool{}
	byDatasetRel := map[int64]map[string]bool{}
	if s.db == nil {
		return byID, byDatasetRel
	}
	record := func(did, iid int64, rel string) {
		if iid > 0 {
			byID[iid] = true
		}
		if did > 0 && rel != "" {
			if byDatasetRel[did] == nil {
				byDatasetRel[did] = map[string]bool{}
			}
			byDatasetRel[did][rel] = true
		}
	}

	if cfg.BaselineDataVersionID != nil && *cfg.BaselineDataVersionID > 0 {
		rows, err := s.db.Query(ctx, `SELECT dvi.dataset_id, coalesce(di.id, 0), dvi.source_path
			FROM data_version_images dvi
			LEFT JOIN dataset_images di ON di.dataset_id = dvi.dataset_id AND di.rel_path = dvi.source_path
			WHERE dvi.version_id = $1 AND dvi.augmented_from IS NULL`, *cfg.BaselineDataVersionID)
		if err == nil {
			for rows.Next() {
				var did, iid int64
				var rel string
				if rows.Scan(&did, &iid, &rel) == nil {
					record(did, iid, rel)
				}
			}
			rows.Close()
		}
	}

	for _, bs := range cfg.BaselineSources {
		if bs.DatasetID <= 0 {
			continue
		}
		if bs.IncludeBase {
			rows, err := s.db.Query(ctx, `SELECT id, rel_path FROM dataset_images
				WHERE dataset_id = $1 AND annotation_state IN ('annotated', 'empty')`, bs.DatasetID)
			if err == nil {
				for rows.Next() {
					var iid int64
					var rel string
					if rows.Scan(&iid, &rel) == nil {
						record(bs.DatasetID, iid, rel)
					}
				}
				rows.Close()
			}
		}
		if len(bs.VersionIDs) > 0 {
			rows, err := s.db.Query(ctx, `SELECT coalesce(di.id, 0), vi.rel_path
				FROM dataset_version_images vi
				LEFT JOIN dataset_images di ON di.dataset_id = $1 AND di.rel_path = vi.rel_path
				WHERE vi.version_id = ANY($2::bigint[])`, bs.DatasetID, bs.VersionIDs)
			if err == nil {
				for rows.Next() {
					var iid int64
					var rel string
					if rows.Scan(&iid, &rel) == nil {
						record(bs.DatasetID, iid, rel)
					}
				}
				rows.Close()
			}
		}
	}
	return byID, byDatasetRel
}

// loadPriorMinedImageIDs returns image IDs actually persisted with defect boxes
// into prior non-failed rounds' ready dataset review versions so redundant VLM
// re-mining is skipped without locking out MaxP0PerRound-truncated or failed-round
// candidates.
func (s *Service) loadPriorMinedImageIDs(ctx context.Context, cicdID int64, beforeRoundNo int) map[int64]bool {
	out := map[int64]bool{}
	if s.db == nil || beforeRoundNo <= 1 {
		return out
	}
	vrows, verr := s.db.Query(ctx, `SELECT DISTINCT di.id
		FROM cicd_rounds cr,
			jsonb_each_text(coalesce(cr.dataset_version_ids, '{}'::jsonb)) AS kv(ds_id, ver_id)
		JOIN dataset_versions dv
			ON dv.id = (CASE WHEN kv.ver_id ~ '^[0-9]+$' THEN kv.ver_id::bigint END)
			AND dv.status = 'ready'
			AND dv.deleted_at IS NULL
		JOIN dataset_version_images dvi
			ON dvi.version_id = dv.id
			AND dvi.object_count > 0
		JOIN dataset_images di
			ON di.dataset_id = (CASE WHEN kv.ds_id ~ '^[0-9]+$' THEN kv.ds_id::bigint END)
			AND di.rel_path = dvi.rel_path
		WHERE cr.cicd_id = $1
			AND cr.round_no < $2
			AND cr.status NOT IN ('failed', 'canceled')`, cicdID, beforeRoundNo)
	if verr == nil {
		for vrows.Next() {
			var iid int64
			if vrows.Scan(&iid) == nil && iid > 0 {
				out[iid] = true
			}
		}
		vrows.Close()
	}
	return out
}

func prelabelBoxToVOC(b prelabel.Box) (dataset.AnnotationObject, bool) {
	name := strings.TrimSpace(b.Label)
	xmin := int(math.Round(b.X1))
	ymin := int(math.Round(b.Y1))
	xmax := int(math.Round(b.X2))
	ymax := int(math.Round(b.Y2))
	if name == "" || xmax <= xmin || ymax <= ymin {
		return dataset.AnnotationObject{}, false
	}
	return dataset.AnnotationObject{
		Name: name,
		Xmin: xmin,
		Ymin: ymin,
		Xmax: xmax,
		Ymax: ymax,
	}, true
}

func filterValidVOCBoxes(raw []dataset.AnnotationObject) []dataset.AnnotationObject {
	if len(raw) == 0 {
		return nil
	}
	out := make([]dataset.AnnotationObject, 0, len(raw))
	for _, b := range raw {
		b.Name = strings.TrimSpace(b.Name)
		if b.Name == "" || b.Xmax <= b.Xmin || b.Ymax <= b.Ymin {
			continue
		}
		out = append(out, b)
	}
	return out
}

func isEmptyDeviceParam(v any) bool {
	if v == nil {
		return true
	}
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s) == ""
	}
	return false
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

	// Read prior review version boxes (newest version wins per rel_path, filtered to targetPaths).
	if len(vers) > 0 && len(targetPaths) > 0 {
		rows, err := s.db.Query(ctx, `SELECT DISTINCT ON (vi.rel_path) vi.rel_path, vi.objects
			FROM dataset_version_images vi
			WHERE vi.version_id = ANY($1::bigint[]) AND vi.rel_path = ANY($2::text[])
			ORDER BY vi.rel_path, array_position($1::bigint[], vi.version_id)`, vers, targetPaths)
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
	// If best_model_id explicitly matches a prior round's output model (e.g. after
	// manual rollback via PromoteRound) or the initial baseline model, anchor the
	// regression gate directly to that active best model's evaluation summary.
	if p.BestModelID != nil && *p.BestModelID > 0 {
		for i := len(rounds) - 1; i >= 0; i-- {
			r := rounds[i]
			if r.RoundNo >= beforeRoundNo || r.OutputModelID == nil || *r.OutputModelID != *p.BestModelID {
				continue
			}
			if r.EvalSummary.HasData {
				return r.EvalSummary
			}
		}
		if p.InitialModelID != nil && *p.BestModelID == *p.InitialModelID && p.BaselineEvalSummary.HasData {
			return p.BaselineEvalSummary
		}
	}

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
