package cicd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/training"
)

const (
	maxNameRunes = 120
	maxDescRunes = 2000
	pollInterval = 3 * time.Second
)

// Options wires the dependencies of the Model CI/CD orchestrator service.
type Options struct {
	DB           *pgxpool.Pool
	Logger       *slog.Logger
	Projects     *project.Service
	Datasets     *dataset.Service
	Models       *model.Service
	Reviews      *review.Service
	Prelabel     *prelabel.Service
	Pipelines    *pipeline.Service
	DataVersions *dataversion.Service
	Training     *training.Service
	Evaluations  *evaluation.Service
}

// Service manages Model CI/CD pipelines and drives the resilient background
// multi-round state machine.
type Service struct {
	db           *pgxpool.Pool
	log          *slog.Logger
	projects     *project.Service
	datasets     *dataset.Service
	models       *model.Service
	reviews      *review.Service
	prelabel     *prelabel.Service
	pipelines    *pipeline.Service
	dataVersions *dataversion.Service
	training     *training.Service
	evaluations  *evaluation.Service

	mu        sync.Mutex
	inFlight  map[int64]bool
	runCancel map[int64]context.CancelFunc
	wakeCh    chan struct{}
	cancel    context.CancelFunc
	wg        sync.WaitGroup
}

// NewService creates a Model CI/CD service. Call Start before serving traffic.
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.Default()
	}
	return &Service{
		db:           o.DB,
		log:          log,
		projects:     o.Projects,
		datasets:     o.Datasets,
		models:       o.Models,
		reviews:      o.Reviews,
		prelabel:     o.Prelabel,
		pipelines:    o.Pipelines,
		dataVersions: o.DataVersions,
		training:     o.Training,
		evaluations:  o.Evaluations,
		inFlight:     map[int64]bool{},
		runCancel:    map[int64]context.CancelFunc{},
		wakeCh:       make(chan struct{}, 1),
	}
}

// Start launches the background orchestrator loop, automatically resuming any
// running CI/CD pipelines persisted across server restarts.
func (s *Service) Start(ctx context.Context) error {
	if s.db == nil {
		return nil
	}
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	s.cancel = cancel
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		s.orchestratorLoop(runCtx)
	}()
	s.wake()
	return nil
}

// Stop halts the orchestrator loop and waits for in-flight stage steps to exit.
func (s *Service) Stop() {
	if s.cancel != nil {
		s.cancel()
	}
	s.wg.Wait()
}

func (s *Service) wake() {
	select {
	case s.wakeCh <- struct{}{}:
	default:
	}
}

func (s *Service) cancelInFlight(id int64) {
	s.mu.Lock()
	cancel := s.runCancel[id]
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (s *Service) isInFlight(id int64) bool {
	s.mu.Lock()
	busy := s.inFlight[id]
	s.mu.Unlock()
	return busy
}

// Create validates and creates a new Model CI/CD pipeline (optionally starting
// Round 1 immediately).
func (s *Service) Create(ctx context.Context, in CreateInput) (PipelineDetail, error) {
	if in.ProjectID <= 0 {
		return PipelineDetail{}, newError(ErrInvalid, "请选择所属项目")
	}
	if _, err := s.projects.GetProject(ctx, in.ProjectID); err != nil {
		if errors.Is(err, project.ErrNotFound) {
			return PipelineDetail{}, newError(ErrInvalid, "所选项目不存在或已被删除")
		}
		return PipelineDetail{}, err
	}
	cl, err := s.projects.ListClasses(ctx, in.ProjectID)
	if err != nil {
		return PipelineDetail{}, err
	}
	if len(cl.Classes) == 0 {
		return PipelineDetail{}, newError(ErrInvalid, "所选项目尚未配置类别列表，请先在项目页面添加缺陷类别")
	}

	if in.PipelineTemplateID <= 0 {
		return PipelineDetail{}, newError(ErrInvalid, "请选择一个包含 YOLO 节点的 AI 流水线模板")
	}
	tmpl, err := s.pipelines.GetTemplate(ctx, in.PipelineTemplateID)
	if err != nil {
		if errors.Is(err, pipeline.ErrNotFound) {
			return PipelineDetail{}, newError(ErrInvalid, "所选 AI 流水线模板不存在")
		}
		return PipelineDetail{}, err
	}
	if !tmpl.IsValid || !tmpl.PrelabelCompatible {
		return PipelineDetail{}, newError(ErrInvalid, "所选 AI 流水线模板校验未通过或暂不支持直接发起预标注")
	}

	if in.InitialModelID <= 0 {
		return PipelineDetail{}, newError(ErrInvalid, "请选择初始基线 YOLO 模型")
	}
	initModel, err := s.models.GetModel(ctx, in.InitialModelID)
	if err != nil {
		if errors.Is(err, model.ErrNotFound) {
			return PipelineDetail{}, newError(ErrInvalid, "所选初始模型不存在或已被删除")
		}
		return PipelineDetail{}, err
	}
	if initModel.FileMissing {
		return PipelineDetail{}, newError(ErrConflict, "所选初始模型的权重文件缺失，无法用于迭代训练")
	}
	if initModel.Task != "" && initModel.Task != "detect" {
		return PipelineDetail{}, newError(ErrInvalid, "当前模型 CI/CD 仅支持目标检测（detect）模型，所选模型任务类型为 %s", initModel.Task)
	}

	// Verify target YOLO node(s) exist in the template and compile cleanly with initial model.
	swappedGraph, swappedNodeIDs, err := SwapYOLOModelInGraph(tmpl.Graph, in.YOLONodeIDs, initModel.ID, fmt.Sprintf("v%d · %s", initModel.Version, initModel.FileName))
	if err != nil {
		return PipelineDetail{}, err
	}
	val := pipeline.ValidateGraph(swappedGraph)
	if !val.Valid || !val.PrelabelCompatible {
		msg := "所选 AI 流水线模板绑定模型后无法编译为预标注流程"
		if len(val.Prelabel.Reasons) > 0 {
			msg = val.Prelabel.Reasons[0]
		} else if len(val.Errors) > 0 {
			msg = val.Errors[0].Message
		}
		return PipelineDetail{}, newError(ErrInvalid, "%s", msg)
	}
	if val.Prelabel.NeedsOKSamples && !hasOKSelection(in.OKSelection) {
		return PipelineDetail{}, newError(ErrInvalid, "所选 AI 流水线模板需要提供正常 OK 正样本数据集或图片，请在 ok_selection 中指定 OK 样本")
	}

	miningIDs, err := s.normalizeDatasetIDs(ctx, in.MiningDatasetIDs)
	if err != nil {
		return PipelineDetail{}, err
	}
	if len(miningIDs) == 0 {
		return PipelineDetail{}, newError(ErrInvalid, "请至少选择一个待挖掘迭代的数据集")
	}

	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = fmt.Sprintf("%s · 自动迭代", tmpl.Name)
	}
	if utf8.RuneCountInString(name) > maxNameRunes {
		name = string([]rune(name)[:maxNameRunes])
	}
	desc := strings.TrimSpace(in.Description)
	if utf8.RuneCountInString(desc) > maxDescRunes {
		return PipelineDetail{}, newError(ErrInvalid, "说明文字不能超过 %d 个字符", maxDescRunes)
	}

	vlmCfg, err := s.normalizeVLMRelabelConfig(ctx, in.VLMRelabelConfig, cl.Classes, tmpl.Graph)
	if err != nil {
		return PipelineDetail{}, err
	}
	dataCfg, baselineValCount, err := s.normalizeDataConfig(ctx, in.ProjectID, in.DataConfig)
	if err != nil {
		return PipelineDetail{}, err
	}
	trainCfg, err := s.normalizeTrainingConfig(ctx, in.TrainingConfig, initModel)
	if err != nil {
		return PipelineDetail{}, err
	}
	loopCfg := normalizeLoopConfig(in.LoopConfig)
	evalIn := in.EvaluationConfig
	evalIn.AutoBaselineFallback = false
	evalIn, loopCfg = ApplyAutoBaselineEvaluation(evalIn, loopCfg, dataCfg.BaselineDataVersionID, baselineValCount)
	evalCfg, err := s.normalizeEvaluationConfig(ctx, evalIn)
	if err != nil {
		return PipelineDetail{}, err
	}
	computeCfg, err := s.normalizeComputeConfig(ctx, in.ComputeConfig)
	if err != nil {
		return PipelineDetail{}, err
	}

	// Ensure all mining datasets belong to the project so DataVersion creation succeeds.
	if err := s.ensureProjectDatasets(ctx, in.ProjectID, miningIDs); err != nil {
		return PipelineDetail{}, err
	}

	status := StatusDraft
	var startedAt *time.Time
	if in.StartImmediately {
		status = StatusRunning
		now := time.Now().UTC()
		startedAt = &now
	}

	graphJSON, _ := json.Marshal(tmpl.Graph)
	yoloNodesJSON, _ := json.Marshal(swappedNodeIDs)
	miningJSON, _ := json.Marshal(miningIDs)
	okSelJSON, _ := json.Marshal(in.OKSelection)
	vlmJSON, _ := json.Marshal(vlmCfg)
	dataJSON, _ := json.Marshal(dataCfg)
	trainJSON, _ := json.Marshal(trainCfg)
	evalJSON, _ := json.Marshal(evalCfg)
	delivJSON, _ := json.Marshal(in.DeliveryConfig)
	loopJSON, _ := json.Marshal(loopCfg)
	computeJSON, _ := json.Marshal(computeCfg)

	var id int64
	err = s.db.QueryRow(ctx, `INSERT INTO cicd_pipelines (
			project_id, name, description, status,
			pipeline_template_id, pipeline_template_name, pipeline_graph, yolo_node_ids,
			mining_dataset_ids, ok_selection,
			initial_model_id, current_model_id, best_model_id,
			vlm_relabel_config, data_config, training_config, evaluation_config,
			delivery_config, loop_config, compute_config,
			target_max_rounds, started_at
		) VALUES (
			$1, $2, $3, $4,
			$5, $6, $7::jsonb, $8::jsonb,
			$9::jsonb, $10::jsonb,
			$11, $11, $11,
			$12::jsonb, $13::jsonb, $14::jsonb, $15::jsonb,
			$16::jsonb, $17::jsonb, $18::jsonb,
			$19, $20
		) RETURNING id`,
		in.ProjectID, name, desc, status,
		tmpl.ID, tmpl.Name, graphJSON, yoloNodesJSON,
		miningJSON, okSelJSON,
		initModel.ID,
		vlmJSON, dataJSON, trainJSON, evalJSON,
		delivJSON, loopJSON, computeJSON,
		loopCfg.MaxRounds, startedAt,
	).Scan(&id)
	if err != nil {
		return PipelineDetail{}, fmt.Errorf("insert cicd pipeline: %w", err)
	}

	if in.StartImmediately {
		s.wake()
	}
	return s.Get(ctx, id)
}

// List returns Model CI/CD pipelines matching filter, newest first, decorated
// with project name, models, mining datasets, and latest round summary.
func (s *Service) List(ctx context.Context, filter ListFilter) ([]Pipeline, error) {
	where := []string{"p.deleted_at IS NULL"}
	args := []any{}
	addArg := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	if filter.ProjectID > 0 {
		where = append(where, "c.project_id = "+addArg(filter.ProjectID))
	}
	if st := strings.TrimSpace(filter.Status); st != "" {
		where = append(where, "c.status = "+addArg(st))
	}
	if q := strings.TrimSpace(filter.Search); q != "" {
		ph := addArg(q)
		where = append(where, fmt.Sprintf("(strpos(lower(c.name), lower(%s)) > 0 OR strpos(lower(c.description), lower(%s)) > 0 OR strpos(lower(p.name), lower(%s)) > 0)", ph, ph, ph))
	}

	rows, err := s.db.Query(ctx, `SELECT `+pipelineSelectCols+`
		FROM cicd_pipelines c
		JOIN projects p ON p.id = c.project_id
		WHERE `+strings.Join(where, " AND ")+`
		ORDER BY c.id DESC`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	list := []Pipeline{}
	for rows.Next() {
		item, serr := scanPipeline(rows)
		if serr != nil {
			return nil, serr
		}
		list = append(list, item)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if err := s.decoratePipelines(ctx, list); err != nil {
		return nil, err
	}
	return list, nil
}

// Get returns full details of a Model CI/CD pipeline including all rounds and
// precomputed cross-round trend points.
func (s *Service) Get(ctx context.Context, id int64) (PipelineDetail, error) {
	row := s.db.QueryRow(ctx, `SELECT `+pipelineSelectCols+`
		FROM cicd_pipelines c
		JOIN projects p ON p.id = c.project_id
		WHERE c.id = $1 AND p.deleted_at IS NULL`, id)
	p, err := scanPipeline(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return PipelineDetail{}, newError(ErrNotFound, "模型 CI/CD 任务不存在")
	}
	if err != nil {
		return PipelineDetail{}, err
	}
	ps := []Pipeline{p}
	if err := s.decoratePipelines(ctx, ps); err != nil {
		return PipelineDetail{}, err
	}
	p = ps[0]

	rounds, err := s.listRounds(ctx, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	trend := buildTrendPoints(p, rounds)
	return PipelineDetail{
		Pipeline: p,
		Rounds:   rounds,
		Trend:    trend,
	}, nil
}

// Update modifies mutable configuration fields (including appending new mining
// datasets or tweaking VLM/data/training/eval/loop settings) while not actively
// running a round step.
func (s *Service) Update(ctx context.Context, id int64, in UpdateInput) (PipelineDetail, error) {
	detail, err := s.Get(ctx, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	p := detail.Pipeline
	if p.Status == StatusRunning {
		return PipelineDetail{}, newError(ErrConflict, "任务正在运行中，请先暂停后再修改配置")
	}

	if in.Name != nil {
		n := strings.TrimSpace(*in.Name)
		if n == "" {
			return PipelineDetail{}, newError(ErrInvalid, "任务名称不能为空")
		}
		if utf8.RuneCountInString(n) > maxNameRunes {
			n = string([]rune(n)[:maxNameRunes])
		}
		p.Name = n
	}
	if in.Description != nil {
		d := strings.TrimSpace(*in.Description)
		if utf8.RuneCountInString(d) > maxDescRunes {
			return PipelineDetail{}, newError(ErrInvalid, "说明文字不能超过 %d 个字符", maxDescRunes)
		}
		p.Description = d
	}
	if len(in.MiningDatasetIDs) > 0 {
		ids, err := s.normalizeDatasetIDs(ctx, in.MiningDatasetIDs)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.MiningDatasetIDs = ids
	}
	if len(in.AppendDatasetIDs) > 0 {
		added, err := s.normalizeDatasetIDs(ctx, in.AppendDatasetIDs)
		if err != nil {
			return PipelineDetail{}, err
		}
		for _, did := range added {
			if !slices.Contains(p.MiningDatasetIDs, did) {
				p.MiningDatasetIDs = append(p.MiningDatasetIDs, did)
			}
		}
	}
	if err := s.ensureProjectDatasets(ctx, p.ProjectID, p.MiningDatasetIDs); err != nil {
		return PipelineDetail{}, err
	}

	if in.OKSelection != nil {
		p.OKSelection = *in.OKSelection
	}
	if in.VLMRelabelConfig != nil {
		cl, err := s.projects.ListClasses(ctx, p.ProjectID)
		if err != nil {
			return PipelineDetail{}, err
		}
		vlmCfg, err := s.normalizeVLMRelabelConfig(ctx, *in.VLMRelabelConfig, cl.Classes, p.PipelineGraph)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.VLMRelabelConfig = vlmCfg
	}
	prevDataCfg := p.DataConfig
	prevEvalCfg := p.EvaluationConfig
	prevWasAutoFallback := prevEvalCfg.Enabled && prevEvalCfg.AutoBaselineFallback
	prevBaselineEvalID := p.BaselineEvaluationID
	prevBaselineEvalSummary := p.BaselineEvalSummary

	baselineValCount := 0
	haveBaselineValCount := false
	if in.DataConfig != nil {
		dcIn := *in.DataConfig
		if dcIn.BaselineDataVersionID != nil && *dcIn.BaselineDataVersionID <= 0 {
			dcIn.BaselineDataVersionID = nil
		}
		// When switching BaselineDataVersionID from A -> B while echoing A's
		// BaselineSources unchanged, clear BaselineSources so normalizeDataConfig
		// refreshes them from B instead of leaving A's sources paired with B's val split.
		if prevDataCfg.BaselineDataVersionID != nil && *prevDataCfg.BaselineDataVersionID > 0 &&
			dcIn.BaselineDataVersionID != nil && *dcIn.BaselineDataVersionID != *prevDataCfg.BaselineDataVersionID &&
			baselineSourcesEqual(dcIn.BaselineSources, prevDataCfg.BaselineSources) {
			dcIn.BaselineSources = nil
		}
		dc, bvc, err := s.normalizeDataConfig(ctx, p.ProjectID, dcIn)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.DataConfig = dc
		baselineValCount = bvc
		haveBaselineValCount = true
	}
	if in.TrainingConfig != nil {
		var refModel model.Model
		if p.InitialModelID != nil {
			refModel, _ = s.models.GetModel(ctx, *p.InitialModelID)
		}
		tc, err := s.normalizeTrainingConfig(ctx, *in.TrainingConfig, refModel)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.TrainingConfig = tc
	}
	if in.LoopConfig != nil {
		p.LoopConfig = normalizeLoopConfig(*in.LoopConfig)
		if p.Status == StatusDraft {
			p.TargetMaxRounds = p.LoopConfig.MaxRounds
		}
	}
	resolveBaselineValCount := func() (int, error) {
		if haveBaselineValCount {
			return baselineValCount, nil
		}
		if p.DataConfig.BaselineDataVersionID != nil && *p.DataConfig.BaselineDataVersionID > 0 && s.dataVersions != nil {
			dv, derr := s.dataVersions.Get(ctx, *p.DataConfig.BaselineDataVersionID)
			if derr != nil {
				if !errors.Is(derr, dataversion.ErrNotFound) {
					return 0, derr
				}
			} else if dv.Status == dataversion.StatusReady {
				baselineValCount = dv.ValCount
			}
		}
		haveBaselineValCount = true
		return baselineValCount, nil
	}
	if in.EvaluationConfig != nil {
		evalIn := *in.EvaluationConfig
		if evalIn.Enabled && evalIn.AutoBaselineFallback {
			// Keep AutoBaselineFallback only when round-tripping the server-managed
			// fallback source; if the caller customized Source, treat it as an explicit eval.
			if !p.EvaluationConfig.AutoBaselineFallback || !evalSourcesEqual(evalIn.Source, p.EvaluationConfig.Source) {
				evalIn.AutoBaselineFallback = false
			}
		} else if !evalIn.Enabled {
			evalIn.AutoBaselineFallback = false
		}
		if !evalIn.Enabled || evalIn.AutoBaselineFallback {
			bvc := 0
			if !evalIn.DisableAutoBaselineEval && p.DataConfig.BaselineDataVersionID != nil && *p.DataConfig.BaselineDataVersionID > 0 {
				var berr error
				bvc, berr = resolveBaselineValCount()
				if berr != nil {
					return PipelineDetail{}, berr
				}
			}
			prevPatience := p.LoopConfig.PatienceRounds
			evalIn, p.LoopConfig = ApplyAutoBaselineEvaluation(evalIn, p.LoopConfig, p.DataConfig.BaselineDataVersionID, bvc)
			if prevWasAutoFallback {
				p.LoopConfig.PatienceRounds = prevPatience
			}
		}
		ec, err := s.normalizeEvaluationConfig(ctx, evalIn)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.EvaluationConfig = ec
	} else if in.DataConfig != nil {
		if !p.EvaluationConfig.Enabled || p.EvaluationConfig.AutoBaselineFallback {
			evalIn, nextLoop := ApplyAutoBaselineEvaluation(p.EvaluationConfig, p.LoopConfig, p.DataConfig.BaselineDataVersionID, baselineValCount)
			ec, err := s.normalizeEvaluationConfig(ctx, evalIn)
			if err != nil {
				return PipelineDetail{}, err
			}
			p.EvaluationConfig = ec
			p.LoopConfig = nextLoop
		}
	}
	if in.DeliveryConfig != nil {
		p.DeliveryConfig = *in.DeliveryConfig
	}
	if in.ComputeConfig != nil {
		cc, err := s.normalizeComputeConfig(ctx, *in.ComputeConfig)
		if err != nil {
			return PipelineDetail{}, err
		}
		p.ComputeConfig = cc
	}

	evalTargetChanged := prevEvalCfg.Enabled != p.EvaluationConfig.Enabled ||
		(p.EvaluationConfig.Enabled && (!evalSourcesEqual(prevEvalCfg.Source, p.EvaluationConfig.Source) ||
			!evalMetricOptionsEqual(prevEvalCfg.Options, p.EvaluationConfig.Options)))
	clearBaselineEval := evalTargetChanged && (prevBaselineEvalID != nil || prevBaselineEvalSummary.HasData)

	miningJSON, _ := json.Marshal(p.MiningDatasetIDs)
	okSelJSON, _ := json.Marshal(p.OKSelection)
	vlmJSON, _ := json.Marshal(p.VLMRelabelConfig)
	dataJSON, _ := json.Marshal(p.DataConfig)
	trainJSON, _ := json.Marshal(p.TrainingConfig)
	evalJSON, _ := json.Marshal(p.EvaluationConfig)
	delivJSON, _ := json.Marshal(p.DeliveryConfig)
	loopJSON, _ := json.Marshal(p.LoopConfig)
	computeJSON, _ := json.Marshal(p.ComputeConfig)

	tag, err := s.db.Exec(ctx, `UPDATE cicd_pipelines SET
			name = $2, description = $3, mining_dataset_ids = $4::jsonb, ok_selection = $5::jsonb,
			vlm_relabel_config = $6::jsonb, data_config = $7::jsonb, training_config = $8::jsonb,
			evaluation_config = $9::jsonb, delivery_config = $10::jsonb, loop_config = $11::jsonb,
			compute_config = $12::jsonb, target_max_rounds = $13,
			baseline_evaluation_id = CASE WHEN $14 THEN NULL ELSE baseline_evaluation_id END,
			baseline_eval_summary = CASE WHEN $14 THEN '{}'::jsonb ELSE baseline_eval_summary END,
			updated_at = now()
		WHERE id = $1 AND status <> 'running'`,
		id, p.Name, p.Description, miningJSON, okSelJSON,
		vlmJSON, dataJSON, trainJSON, evalJSON, delivJSON, loopJSON, computeJSON, p.TargetMaxRounds, clearBaselineEval)
	if err != nil {
		return PipelineDetail{}, err
	}
	if tag.RowsAffected() == 0 {
		return PipelineDetail{}, newError(ErrConflict, "任务正在运行中，请先暂停后再修改配置")
	}
	if clearBaselineEval && prevBaselineEvalID != nil && !prevBaselineEvalSummary.HasData && s.evaluations != nil {
		_, _ = s.evaluations.Cancel(ctx, *prevBaselineEvalID)
	}
	return s.Get(ctx, id)
}

// Delete removes a non-running Model CI/CD pipeline (historical models, data
// versions, and training jobs remain intact).
func (s *Service) Delete(ctx context.Context, id int64) error {
	if s.isInFlight(id) {
		return newError(ErrConflict, "该任务当前仍有后台步骤正在收尾，请稍候片刻再删除")
	}
	var status string
	err := s.db.QueryRow(ctx, `SELECT status FROM cicd_pipelines WHERE id = $1`, id).Scan(&status)
	if errors.Is(err, pgx.ErrNoRows) {
		return newError(ErrNotFound, "模型 CI/CD 任务不存在")
	}
	if err != nil {
		return err
	}
	if status == StatusRunning {
		return newError(ErrConflict, "正在运行中的 CI/CD 任务无法删除，请先停止任务")
	}
	tag, err := s.db.Exec(ctx, `DELETE FROM cicd_pipelines WHERE id = $1 AND status <> 'running'`, id)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return newError(ErrConflict, "正在运行中的 CI/CD 任务无法删除，请先停止任务")
	}
	return nil
}

// StartRun starts a draft pipeline or extends a completed/stopped/paused
// pipeline by AdditionalRounds (optionally appending new mining datasets).
func (s *Service) StartRun(ctx context.Context, id int64, in StartInput) (PipelineDetail, error) {
	detail, err := s.Get(ctx, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	p := detail.Pipeline
	if p.Status == StatusRunning {
		return detail, nil
	}
	if p.Status == StatusWaitingReview {
		return PipelineDetail{}, newError(ErrConflict, "当前轮次正在等待人工审核确认，请先完成审核确认或停止任务")
	}

	if len(in.AppendDatasetIDs) > 0 {
		added, err := s.normalizeDatasetIDs(ctx, in.AppendDatasetIDs)
		if err != nil {
			return PipelineDetail{}, err
		}
		for _, did := range added {
			if !slices.Contains(p.MiningDatasetIDs, did) {
				p.MiningDatasetIDs = append(p.MiningDatasetIDs, did)
			}
		}
		if err := s.ensureProjectDatasets(ctx, p.ProjectID, p.MiningDatasetIDs); err != nil {
			return PipelineDetail{}, err
		}
	}

	targetMax := p.TargetMaxRounds
	if in.AdditionalRounds > 0 {
		add := min(50, in.AdditionalRounds)
		switch p.Status {
		case StatusPaused:
			targetMax = max(p.TargetMaxRounds, p.CurrentRound) + add
		case StatusDraft:
			targetMax = add
		default:
			targetMax = p.CurrentRound + add
		}
	} else if p.CurrentRound >= targetMax {
		add := max(1, p.LoopConfig.MaxRounds)
		targetMax = p.CurrentRound + add
	}

	miningJSON, _ := json.Marshal(p.MiningDatasetIDs)
	tag, err := s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'running', mining_dataset_ids = $2::jsonb, target_max_rounds = $3,
			no_improve_streak = 0, stop_reason = '', error = '', error_detail = '',
			started_at = coalesce(started_at, now()), finished_at = NULL, updated_at = now()
		WHERE id = $1 AND status NOT IN ('running', 'waiting_review')`, id, miningJSON, targetMax)
	if err != nil {
		return PipelineDetail{}, err
	}
	if tag.RowsAffected() == 0 {
		return PipelineDetail{}, newError(ErrConflict, "任务当前状态已变更，请刷新后重试")
	}
	s.wake()
	return s.Get(ctx, id)
}

// Pause pauses a running CI/CD pipeline. Already queued/running sub-jobs finish
// cleanly and the orchestrator will not advance until Resume is called.
func (s *Service) Pause(ctx context.Context, id int64) (PipelineDetail, error) {
	tag, err := s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'paused', updated_at = now()
		WHERE id = $1 AND status = 'running'`, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	if tag.RowsAffected() == 0 {
		return PipelineDetail{}, newError(ErrConflict, "仅运行中的 CI/CD 任务支持暂停")
	}
	return s.Get(ctx, id)
}

// Resume resumes a paused CI/CD pipeline.
func (s *Service) Resume(ctx context.Context, id int64) (PipelineDetail, error) {
	tag, err := s.db.Exec(ctx, `UPDATE cicd_pipelines
		SET status = 'running', updated_at = now()
		WHERE id = $1 AND status = 'paused'`, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	if tag.RowsAffected() == 0 {
		return PipelineDetail{}, newError(ErrConflict, "仅已暂停的 CI/CD 任务支持继续运行")
	}
	s.wake()
	return s.Get(ctx, id)
}

// StopRun stops an active CI/CD pipeline and cancels any active sub-job on its
// current round.
func (s *Service) StopRun(ctx context.Context, id int64) (PipelineDetail, error) {
	detail, err := s.Get(ctx, id)
	if err != nil {
		return PipelineDetail{}, err
	}
	p := detail.Pipeline
	if p.Status != StatusRunning && p.Status != StatusWaitingReview && p.Status != StatusPaused {
		return PipelineDetail{}, newError(ErrConflict, "当前状态（%s）不支持停止操作", p.Status)
	}
	// Cancel any in-flight orchestrator step immediately so background VLM/profile
	// calls stop promptly and cannot race against the stopped status.
	s.cancelInFlight(id)

	clearBaselineEval := false
	if p.BaselineEvaluationID != nil && !p.BaselineEvalSummary.HasData {
		if s.evaluations != nil {
			_, _ = s.evaluations.Cancel(ctx, *p.BaselineEvaluationID)
		}
		clearBaselineEval = true
	}

	activeRoundIDs := []int64{}
	for _, r := range detail.Rounds {
		if r.Status == RoundQueued || r.Status == RoundRunning || r.Status == RoundWaitingReview {
			if r.PrelabelJobID != nil && s.prelabel != nil {
				_, _ = s.prelabel.CancelJob(ctx, *r.PrelabelJobID)
			}
			if r.TrainingJobID != nil && s.training != nil {
				_, _ = s.training.Cancel(ctx, *r.TrainingJobID)
			}
			if r.EvaluationID != nil && s.evaluations != nil {
				_, _ = s.evaluations.Cancel(ctx, *r.EvaluationID)
			}
			activeRoundIDs = append(activeRoundIDs, r.ID)
		}
	}
	if err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		if len(activeRoundIDs) > 0 {
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds
				SET status = 'canceled', finished_at = now(), updated_at = now()
				WHERE id = ANY($1) AND status IN ('queued', 'running', 'waiting_review')`, activeRoundIDs); err != nil {
				return err
			}
		}
		tag, err := tx.Exec(ctx, `UPDATE cicd_pipelines
			SET status = 'stopped', stop_reason = '用户手动停止迭代',
				baseline_evaluation_id = CASE WHEN $2 THEN NULL ELSE baseline_evaluation_id END,
				finished_at = now(), updated_at = now()
			WHERE id = $1 AND status IN ('running', 'waiting_review', 'paused')`, id, clearBaselineEval)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return newError(ErrConflict, "任务当前状态已变更，无法执行停止操作")
		}
		return nil
	}); err != nil {
		return PipelineDetail{}, err
	}
	return s.Get(ctx, id)
}

// ApproveRound advances a human-gate paused round from waiting_review into
// merging_dataset and resumes automatic execution.
func (s *Service) ApproveRound(ctx context.Context, cicdID int64, roundNo int) (PipelineDetail, error) {
	var roundID int64
	var status string
	err := s.db.QueryRow(ctx, `SELECT id, status FROM cicd_rounds WHERE cicd_id = $1 AND round_no = $2`,
		cicdID, roundNo).Scan(&roundID, &status)
	if errors.Is(err, pgx.ErrNoRows) {
		return PipelineDetail{}, newError(ErrNotFound, "指定的迭代轮次不存在")
	}
	if err != nil {
		return PipelineDetail{}, err
	}
	if status != RoundWaitingReview {
		return PipelineDetail{}, newError(ErrConflict, "该轮次当前未处于等待人工审核状态")
	}
	if err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET status = 'running', stage = 'merging_dataset', error = '', error_detail = '', updated_at = now()
			WHERE id = $1 AND status = 'waiting_review'`, roundID)
		if err != nil {
			return err
		}
		if rtag.RowsAffected() == 0 {
			return newError(ErrConflict, "该轮次当前未处于等待人工审核状态")
		}
		ptag, err := tx.Exec(ctx, `UPDATE cicd_pipelines
			SET status = 'running', error = '', error_detail = '', updated_at = now()
			WHERE id = $1 AND status = 'waiting_review'`, cicdID)
		if err != nil {
			return err
		}
		if ptag.RowsAffected() == 0 {
			return newError(ErrConflict, "CI/CD 任务当前未处于等待人工审核状态")
		}
		return nil
	}); err != nil {
		return PipelineDetail{}, err
	}
	s.wake()
	return s.Get(ctx, cicdID)
}

// RetryRound resumes the latest failed or canceled round directly from its
// failed stage, preserving all completed upstream artifacts (prelabel, VLM
// labels, versions).
func (s *Service) RetryRound(ctx context.Context, cicdID int64, roundNo int) (PipelineDetail, error) {
	var (
		roundID        int64
		status, stage  string
		pipelineStatus string
		maxRoundNo     int
	)
	err := s.db.QueryRow(ctx, `SELECT r.id, r.status, r.stage, c.status,
			(SELECT coalesce(max(r2.round_no), 0) FROM cicd_rounds r2 WHERE r2.cicd_id = c.id)
		FROM cicd_rounds r
		JOIN cicd_pipelines c ON c.id = r.cicd_id
		WHERE r.cicd_id = $1 AND r.round_no = $2`,
		cicdID, roundNo).Scan(&roundID, &status, &stage, &pipelineStatus, &maxRoundNo)
	if errors.Is(err, pgx.ErrNoRows) {
		return PipelineDetail{}, newError(ErrNotFound, "指定的迭代轮次不存在")
	}
	if err != nil {
		return PipelineDetail{}, err
	}
	if pipelineStatus == StatusRunning || pipelineStatus == StatusWaitingReview {
		return PipelineDetail{}, newError(ErrConflict, "当前 CI/CD 任务处于活动状态，无法执行断点重试")
	}
	if roundNo != maxRoundNo {
		return PipelineDetail{}, newError(ErrConflict, "仅最新一轮（第 %d 轮）支持从断点重试", maxRoundNo)
	}
	if status != RoundFailed && status != RoundCanceled {
		return PipelineDetail{}, newError(ErrConflict, "仅失败或已取消的轮次支持从断点重试")
	}
	if stage == "" {
		stage = StageClassProfiling
	}

	nextRoundStatus := RoundRunning
	nextPipelineStatus := StatusRunning
	if stage == StageWaitingReview {
		nextRoundStatus = RoundWaitingReview
		nextPipelineStatus = StatusWaitingReview
	}

	if err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		switch stage {
		case StageBaselineEval:
			if _, err := tx.Exec(ctx, `UPDATE cicd_pipelines SET baseline_evaluation_id = NULL WHERE id = $1`, cicdID); err != nil {
				return err
			}
		case StagePrelabeling:
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds SET prelabel_job_id = NULL, review_id = NULL WHERE id = $1`, roundID); err != nil {
				return err
			}
		case StageVLMLabeling:
			if _, err := tx.Exec(ctx, `DELETE FROM cicd_round_vlm_items WHERE round_id = $1`, roundID); err != nil {
				return err
			}
		case StageBuildingDataVersion:
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds SET data_version_id = NULL WHERE id = $1`, roundID); err != nil {
				return err
			}
		case StageTraining:
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds SET training_job_id = NULL, output_model_id = NULL WHERE id = $1`, roundID); err != nil {
				return err
			}
		case StageEvaluating:
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds SET evaluation_id = NULL WHERE id = $1`, roundID); err != nil {
				return err
			}
		case StageExporting:
			if _, err := tx.Exec(ctx, `UPDATE cicd_rounds SET export_id = NULL WHERE id = $1`, roundID); err != nil {
				return err
			}
		}
		rtag, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET status = $2, stage = $3, error = '', error_detail = '', finished_at = NULL, updated_at = now()
			WHERE id = $1 AND status IN ('failed', 'canceled')`, roundID, nextRoundStatus, stage)
		if err != nil {
			return err
		}
		if rtag.RowsAffected() == 0 {
			return newError(ErrConflict, "该轮次状态已变更，无法执行断点重试")
		}
		ptag, err := tx.Exec(ctx, `UPDATE cicd_pipelines
			SET status = $2, stop_reason = '', error = '', error_detail = '', finished_at = NULL, updated_at = now()
			WHERE id = $1 AND status NOT IN ('running', 'waiting_review')`, cicdID, nextPipelineStatus)
		if err != nil {
			return err
		}
		if ptag.RowsAffected() == 0 {
			return newError(ErrConflict, "CI/CD 任务当前状态已变更，无法执行断点重试")
		}
		return nil
	}); err != nil {
		return PipelineDetail{}, err
	}
	if nextPipelineStatus == StatusRunning {
		s.wake()
	}
	return s.Get(ctx, cicdID)
}

// PromoteRound manually sets a round's output model as the pipeline's current
// and best active model (supporting manual override of regression rejections
// or rollback to an earlier round's model).
func (s *Service) PromoteRound(ctx context.Context, cicdID int64, roundNo int) (PipelineDetail, error) {
	var (
		roundID        int64
		outModelID     *int64
		pipelineStatus string
	)
	err := s.db.QueryRow(ctx, `SELECT r.id, r.output_model_id, c.status
		FROM cicd_rounds r
		JOIN cicd_pipelines c ON c.id = r.cicd_id
		WHERE r.cicd_id = $1 AND r.round_no = $2`,
		cicdID, roundNo).Scan(&roundID, &outModelID, &pipelineStatus)
	if errors.Is(err, pgx.ErrNoRows) {
		return PipelineDetail{}, newError(ErrNotFound, "指定的迭代轮次不存在")
	}
	if err != nil {
		return PipelineDetail{}, err
	}
	if pipelineStatus == StatusRunning || pipelineStatus == StatusWaitingReview {
		return PipelineDetail{}, newError(ErrConflict, "任务运行或等待审核期间无法切换活跃模型，请先暂停或停止任务")
	}
	if outModelID == nil || *outModelID <= 0 {
		return PipelineDetail{}, newError(ErrConflict, "该轮次尚未产出注册模型，无法设为活跃模型")
	}
	if s.models != nil {
		m, merr := s.models.GetModel(ctx, *outModelID)
		if merr != nil {
			if errors.Is(merr, model.ErrNotFound) {
				return PipelineDetail{}, newError(ErrConflict, "该轮次产出的模型已被删除，无法设为活跃模型")
			}
			return PipelineDetail{}, merr
		}
		if m.FileMissing {
			return PipelineDetail{}, newError(ErrConflict, "该轮次产出的模型权重文件缺失，无法设为活跃模型")
		}
	}
	if err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `UPDATE cicd_rounds
			SET promotion_status = 'promoted', promotion_reason = '用户手动确认晋级/设为当前活跃模型', updated_at = now()
			WHERE id = $1`, roundID); err != nil {
			return err
		}
		ptag, err := tx.Exec(ctx, `UPDATE cicd_pipelines
			SET current_model_id = $2, best_model_id = $2, no_improve_streak = 0, updated_at = now()
			WHERE id = $1 AND status NOT IN ('running', 'waiting_review')`, cicdID, *outModelID)
		if err != nil {
			return err
		}
		if ptag.RowsAffected() == 0 {
			return newError(ErrConflict, "任务运行或等待审核期间无法切换活跃模型")
		}
		return nil
	}); err != nil {
		return PipelineDetail{}, err
	}
	return s.Get(ctx, cicdID)
}

// ListRoundVLMItems returns paginated VLM true-label classification items for
// one round of a CI/CD pipeline.
func (s *Service) ListRoundVLMItems(ctx context.Context, cicdID int64, roundNo int, f VLMItemFilter) (RoundVLMItemList, error) {
	var roundID int64
	err := s.db.QueryRow(ctx, `SELECT id FROM cicd_rounds WHERE cicd_id = $1 AND round_no = $2`,
		cicdID, roundNo).Scan(&roundID)
	if errors.Is(err, pgx.ErrNoRows) {
		return RoundVLMItemList{}, newError(ErrNotFound, "指定的迭代轮次不存在")
	}
	if err != nil {
		return RoundVLMItemList{}, err
	}
	limit := f.Limit
	if limit <= 0 {
		limit = 24
	}
	if limit > 100 {
		limit = 100
	}
	offset := max(0, f.Offset)

	where := []string{"round_id = $1"}
	args := []any{roundID}
	addArg := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	if f.AcceptedOnly {
		where = append(where, "accepted_count > 0")
	}
	if q := strings.TrimSpace(f.Search); q != "" {
		ph := addArg(q)
		where = append(where, fmt.Sprintf("(strpos(lower(file_name), lower(%s)) > 0 OR strpos(lower(rel_path), lower(%s)) > 0)", ph, ph))
	}
	whereSQL := strings.Join(where, " AND ")

	var total int
	if err := s.db.QueryRow(ctx, `SELECT count(*) FROM cicd_round_vlm_items WHERE `+whereSQL, args...).Scan(&total); err != nil {
		return RoundVLMItemList{}, err
	}

	limitPH := addArg(limit)
	offsetPH := addArg(offset)
	rows, err := s.db.Query(ctx, `SELECT id, round_id, dataset_id, image_id, prelabel_image_id,
			rel_path, file_name, source_bucket, risk_score,
			input_boxes, classified_boxes, vlm_records,
			accepted_count, rejected_count, status, error
		FROM cicd_round_vlm_items
		WHERE `+whereSQL+`
		ORDER BY accepted_count DESC, risk_score DESC, id
		LIMIT `+limitPH+` OFFSET `+offsetPH, args...)
	if err != nil {
		return RoundVLMItemList{}, err
	}
	defer rows.Close()

	items := []RoundVLMItem{}
	for rows.Next() {
		var it RoundVLMItem
		if scanErr := rows.Scan(
			&it.ID, &it.RoundID, &it.DatasetID, &it.ImageID, &it.PrelabelImageID,
			&it.RelPath, &it.FileName, &it.SourceBucket, &it.RiskScore,
			&it.InputBoxes, &it.ClassifiedBoxes, &it.VLMRecords,
			&it.AcceptedCount, &it.RejectedCount, &it.Status, &it.Error,
		); scanErr != nil {
			return RoundVLMItemList{}, scanErr
		}
		if it.InputBoxes == nil {
			it.InputBoxes = []prelabel.Box{}
		}
		if it.ClassifiedBoxes == nil {
			it.ClassifiedBoxes = []prelabel.Box{}
		}
		if it.VLMRecords == nil {
			it.VLMRecords = []prelabel.VLMBoxRecord{}
		}
		it.ThumbnailURL = fmt.Sprintf("/api/v1/datasets/%d/images/%d/thumbnail", it.DatasetID, it.ImageID)
		it.FileURL = fmt.Sprintf("/api/v1/datasets/%d/images/%d/file", it.DatasetID, it.ImageID)
		items = append(items, it)
	}
	return RoundVLMItemList{Items: items, Total: total}, rows.Err()
}

// listAllRoundVLMItems returns every VLM classification item of roundID without
// the HTTP pagination cap (used internally by StageMergingDataset).
func (s *Service) listAllRoundVLMItems(ctx context.Context, roundID int64) ([]RoundVLMItem, error) {
	rows, err := s.db.Query(ctx, `SELECT id, round_id, dataset_id, image_id, prelabel_image_id,
			rel_path, file_name, source_bucket, risk_score,
			input_boxes, classified_boxes, vlm_records,
			accepted_count, rejected_count, status, error
		FROM cicd_round_vlm_items
		WHERE round_id = $1
		ORDER BY id`, roundID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	items := []RoundVLMItem{}
	for rows.Next() {
		var it RoundVLMItem
		if scanErr := rows.Scan(
			&it.ID, &it.RoundID, &it.DatasetID, &it.ImageID, &it.PrelabelImageID,
			&it.RelPath, &it.FileName, &it.SourceBucket, &it.RiskScore,
			&it.InputBoxes, &it.ClassifiedBoxes, &it.VLMRecords,
			&it.AcceptedCount, &it.RejectedCount, &it.Status, &it.Error,
		); scanErr != nil {
			return nil, scanErr
		}
		if it.InputBoxes == nil {
			it.InputBoxes = []prelabel.Box{}
		}
		if it.ClassifiedBoxes == nil {
			it.ClassifiedBoxes = []prelabel.Box{}
		}
		if it.VLMRecords == nil {
			it.VLMRecords = []prelabel.VLMBoxRecord{}
		}
		items = append(items, it)
	}
	return items, rows.Err()
}

func hasOKSelection(sel OKSelectionConfig) bool {
	if len(sel.OKDatasetIDs) > 0 || len(sel.OKImageIDs) > 0 || (sel.ReferenceImageID != nil && *sel.ReferenceImageID > 0) {
		return true
	}
	for _, p := range sel.OKPrefixes {
		if p.DatasetID > 0 && strings.TrimSpace(p.Prefix) != "" {
			return true
		}
	}
	return false
}

// ---- Normalization & query helpers ----

func (s *Service) normalizeDatasetIDs(ctx context.Context, raw []int64) ([]int64, error) {
	ids := make([]int64, 0, len(raw))
	for _, id := range raw {
		if id > 0 && !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	if len(ids) == 0 {
		return ids, nil
	}
	rows, err := s.db.Query(ctx, `SELECT id FROM datasets WHERE id = ANY($1) AND deleted_at IS NULL`, ids)
	if err != nil {
		return nil, err
	}
	found := map[int64]bool{}
	for rows.Next() {
		var did int64
		if rows.Scan(&did) == nil {
			found[did] = true
		}
	}
	rows.Close()
	for _, id := range ids {
		if !found[id] {
			return nil, newError(ErrInvalid, "所选数据集 #%d 不存在或已被删除", id)
		}
	}
	return ids, nil
}

func (s *Service) ensureProjectDatasets(ctx context.Context, projectID int64, datasetIDs []int64) error {
	if len(datasetIDs) == 0 || s.projects == nil {
		return nil
	}
	rows, err := s.db.Query(ctx, `SELECT dataset_id FROM project_datasets WHERE project_id = $1 AND dataset_id = ANY($2)`,
		projectID, datasetIDs)
	if err != nil {
		return err
	}
	present := map[int64]bool{}
	for rows.Next() {
		var did int64
		if rows.Scan(&did) == nil {
			present[did] = true
		}
	}
	rows.Close()
	missing := []int64{}
	for _, did := range datasetIDs {
		if !present[did] {
			missing = append(missing, did)
		}
	}
	if len(missing) > 0 {
		_, err := s.projects.AddDatasets(ctx, projectID, missing)
		return err
	}
	return nil
}

func (s *Service) normalizeVLMRelabelConfig(ctx context.Context, in VLMRelabelConfig, projClasses []project.Class, tmplGraph pipeline.Graph) (VLMRelabelConfig, error) {
	out := in
	validBuckets := []string{
		prelabel.TriageBucketP0Leak,
		prelabel.TriageBucketP1Suspect,
		prelabel.TriageBucketP2YoloFP,
		prelabel.TriageBucketP2YoloOK,
		prelabel.TriageBucketP3OK,
	}
	cleanBuckets := make([]string, 0, len(out.TargetBuckets))
	for _, b := range out.TargetBuckets {
		tb := strings.TrimSpace(b)
		if tb == "" {
			continue
		}
		if !slices.Contains(validBuckets, tb) {
			return VLMRelabelConfig{}, newError(ErrInvalid, "无效的目标分桶：%s", tb)
		}
		if !slices.Contains(cleanBuckets, tb) {
			cleanBuckets = append(cleanBuckets, tb)
		}
	}
	if len(cleanBuckets) == 0 {
		cleanBuckets = []string{prelabel.TriageBucketP0Leak}
	}
	out.TargetBuckets = cleanBuckets

	validClassSet := map[string]bool{}
	for _, c := range projClasses {
		validClassSet[c.Name] = true
	}
	if len(out.EnabledClasses) == 0 {
		for _, c := range projClasses {
			if strings.EqualFold(strings.TrimSpace(c.Name), "ok") {
				continue
			}
			out.EnabledClasses = append(out.EnabledClasses, c.Name)
		}
		if len(out.EnabledClasses) == 0 {
			for _, c := range projClasses {
				out.EnabledClasses = append(out.EnabledClasses, c.Name)
			}
		}
	} else {
		clean := make([]string, 0, len(out.EnabledClasses))
		for _, cn := range out.EnabledClasses {
			cn = strings.TrimSpace(cn)
			if cn != "" && validClassSet[cn] && !slices.Contains(clean, cn) {
				clean = append(clean, cn)
			}
		}
		if len(clean) == 0 {
			return VLMRelabelConfig{}, newError(ErrInvalid, "请至少勾选 1 个属于该项目的缺陷类别用于 VLM 真标签识别")
		}
		out.EnabledClasses = clean
	}
	if out.VLMPresetID != nil && *out.VLMPresetID <= 0 {
		out.VLMPresetID = nil
	}
	if out.CloudPresetID != nil && *out.CloudPresetID <= 0 {
		out.CloudPresetID = nil
	}
	if out.VLMPresetID != nil && s.db != nil {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM prelabel_vlm_presets WHERE id = $1)`, *out.VLMPresetID).Scan(&exists); err != nil {
			return VLMRelabelConfig{}, err
		}
		if !exists {
			return VLMRelabelConfig{}, newError(ErrInvalid, "所选 VLM 预设 #%d 不存在", *out.VLMPresetID)
		}
	}
	if out.CloudPresetID != nil && s.db != nil {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM prelabel_vlm_presets WHERE id = $1)`, *out.CloudPresetID).Scan(&exists); err != nil {
			return VLMRelabelConfig{}, err
		}
		if !exists {
			return VLMRelabelConfig{}, newError(ErrInvalid, "所选云端 VLM 预设 #%d 不存在", *out.CloudPresetID)
		}
	}
	if out.SamplesPerClass <= 0 {
		out.SamplesPerClass = 4
	}
	if out.SamplesPerClass > 6 {
		out.SamplesPerClass = 6
	}
	if out.MinConfidence <= 0 {
		out.MinConfidence = 0.60
	}
	if out.MinConfidence < 0.05 || out.MinConfidence > 0.99 {
		return VLMRelabelConfig{}, newError(ErrInvalid, "VLM 置信度阈值必须在 0.05 到 0.99 之间")
	}
	out.CloudMode = strings.ToLower(strings.TrimSpace(out.CloudMode))
	if out.CloudMode == "" {
		out.CloudMode = "off"
	}
	if out.CloudMode != "off" && out.CloudMode != "low" && out.CloudMode != "all" {
		return VLMRelabelConfig{}, newError(ErrInvalid, "VLM cloud_mode 只能是 off、low 或 all")
	}
	if out.CloudMode == "all" && out.CloudPresetID == nil {
		return VLMRelabelConfig{}, newError(ErrInvalid, "VLM cloud_mode=all 时必须指定云端 VLM 预设")
	}
	if out.CloudConfThreshold <= 0 {
		out.CloudConfThreshold = 0.70
	}
	if out.Votes <= 0 {
		out.Votes = 1
	}
	if out.Votes > 5 {
		out.Votes = 5
	}
	if out.Workers <= 0 {
		out.Workers = 4
	}
	if out.Workers > 16 {
		out.Workers = 16
	}
	if out.CropExpand <= 0 {
		out.CropExpand = 3.0
	}
	if out.MinCropPx <= 0 {
		out.MinCropPx = 140
	}
	if out.ClassOverrides == nil {
		out.ClassOverrides = map[string]VLMClassOverride{}
	}
	out.ObjectContext = strings.TrimSpace(out.ObjectContext)
	if out.ObjectContext == "" {
		out.ObjectContext = ExtractVLMObjectContextFromGraph(tmplGraph)
	}
	return out, nil
}

func (s *Service) normalizeDataConfig(ctx context.Context, projectID int64, in DataConfig) (DataConfig, int, error) {
	out := in
	baselineValCount := 0
	if out.BaselineDataVersionID != nil && *out.BaselineDataVersionID <= 0 {
		out.BaselineDataVersionID = nil
	}
	if out.BaselineDataVersionID != nil && *out.BaselineDataVersionID > 0 {
		dv, err := s.dataVersions.Get(ctx, *out.BaselineDataVersionID)
		if err != nil {
			if errors.Is(err, dataversion.ErrNotFound) {
				return DataConfig{}, 0, newError(ErrInvalid, "所选基线数据版本不存在或已被删除")
			}
			return DataConfig{}, 0, err
		}
		if dv.ProjectID != projectID {
			return DataConfig{}, 0, newError(ErrInvalid, "所选基线数据版本不属于当前项目")
		}
		if dv.Status != dataversion.StatusReady {
			return DataConfig{}, 0, newError(ErrInvalid, "所选基线数据版本尚未生成就绪")
		}
		baselineValCount = dv.ValCount
		if len(out.BaselineSources) == 0 {
			for _, src := range dv.Sources {
				vids := make([]int64, 0, len(src.Versions))
				for _, sv := range src.Versions {
					vids = append(vids, sv.ID)
				}
				out.BaselineSources = append(out.BaselineSources, dataversion.SourceInput{
					DatasetID:   src.DatasetID,
					IncludeBase: src.IncludeBase,
					VersionIDs:  vids,
					Scope:       src.Scope,
				})
			}
		}
		if out.Split.Train+out.Split.Val+out.Split.Test == 0 {
			out.Split = dv.Config.Split
		}
		if out.Scope == "" {
			out.Scope = dv.Config.Scope
		}
		if len(out.IgnoreLabels) == 0 && len(dv.Config.IgnoreLabels) > 0 {
			out.IgnoreLabels = slices.Clone(dv.Config.IgnoreLabels)
		}
		if out.Augmentation == nil && dv.Config.Augmentation != nil {
			aug := *dv.Config.Augmentation
			out.Augmentation = &aug
		}
	}
	if out.Split.Train == 0 && out.Split.Val == 0 && out.Split.Test == 0 {
		out.Split = dataversion.SplitConfig{
			Train:   80,
			Val:     20,
			Test:    0,
			Seed:    42,
			GroupBy: dataversion.GroupByStem,
		}
	}
	if out.Split.Train < 1 || out.Split.Val < 1 || out.Split.Test < 0 || out.Split.Train+out.Split.Val+out.Split.Test != 100 {
		return DataConfig{}, 0, newError(ErrInvalid, "数据划分比例无效（训练集与验证集均需 ≥ 1%%，测试集 ≥ 0%%，且三者之和必须等于 100%%）")
	}
	if out.Split.Seed < 0 {
		return DataConfig{}, 0, newError(ErrInvalid, "数据划分随机种子不能为负数")
	}
	if out.Split.GroupBy == "" {
		out.Split.GroupBy = dataversion.GroupByStem
	}
	if out.Split.GroupBy != dataversion.GroupByStem && out.Split.GroupBy != dataversion.GroupByFolder {
		return DataConfig{}, 0, newError(ErrInvalid, "数据划分分组方式必须是 stem 或 folder")
	}
	if out.Scope == "" {
		out.Scope = dataversion.ScopeAnnotated
	}
	if !slices.Contains(dataversion.Scopes, out.Scope) {
		return DataConfig{}, 0, newError(ErrInvalid, "数据范围 scope 无效，应为 annotated、background 或 all")
	}
	if out.MergeIoUThreshold <= 0 || out.MergeIoUThreshold > 1 {
		out.MergeIoUThreshold = 0.50
	}
	if out.P3OKMaxPerRound <= 0 {
		out.P3OKMaxPerRound = 200
	}
	if out.MaxP0PerRound < 0 {
		return DataConfig{}, 0, newError(ErrInvalid, "单轮 P0 合并配额上限不能为负数")
	}
	if out.P3OKPosRatio < 0 || out.P3OKPosRatio > 10 {
		return DataConfig{}, 0, newError(ErrInvalid, "P3_OK 动态正负样本比例必须在 0 到 10 之间")
	}
	if out.BaselineRepeatWeight < 0 || out.BaselineRepeatWeight > 5 {
		return DataConfig{}, 0, newError(ErrInvalid, "人工底库重采样权重必须在 1 到 5 之间")
	}
	if out.MinBoxSidePx < 0 || out.MinBoxAreaPx < 0 {
		return DataConfig{}, 0, newError(ErrInvalid, "最小目标框边长与面积阈值不能为负数")
	}
	if out.BaselineSources == nil {
		out.BaselineSources = []dataversion.SourceInput{}
	}
	if out.IgnoreLabels == nil {
		out.IgnoreLabels = []string{}
	}
	return out, baselineValCount, nil
}

func (s *Service) normalizeTrainingConfig(ctx context.Context, in TrainingConfig, initModel model.Model) (TrainingConfig, error) {
	out := in
	initMode := training.InitFinetune
	switch strings.TrimSpace(out.InitStrategy) {
	case "", InitStrategyBaseFinetune:
		out.InitStrategy = InitStrategyBaseFinetune
	case InitStrategyChainFinetune:
		out.InitStrategy = InitStrategyChainFinetune
	case InitStrategyScratch:
		out.InitStrategy = InitStrategyScratch
		initMode = training.InitScratch
		if strings.TrimSpace(out.YOLOVersion) == "" {
			out.YOLOVersion = initModel.YOLOVersion
		}
		if strings.TrimSpace(out.ModelScale) == "" {
			out.ModelScale = initModel.Info.Scale
		}
		if strings.TrimSpace(out.YOLOVersion) != "" {
			scale := strings.TrimSpace(out.ModelScale)
			if scale == "" {
				scale = training.DefaultScale(out.YOLOVersion)
				out.ModelScale = scale
			}
			if _, err := training.ArchYAML(out.YOLOVersion, scale); err != nil {
				return TrainingConfig{}, newError(ErrInvalid, "%s", err.Error())
			}
		}
	default:
		return TrainingConfig{}, newError(ErrInvalid, "训练权重策略必须是 base_finetune、chain_finetune 或 scratch")
	}
	if out.TemplateID != nil && *out.TemplateID <= 0 {
		out.TemplateID = nil
	}
	mergedParams := map[string]any{}
	if out.TemplateID != nil && *out.TemplateID > 0 && s.training != nil {
		tpl, err := s.training.GetTemplate(ctx, *out.TemplateID)
		if err != nil {
			return TrainingConfig{}, newError(ErrInvalid, "所选训练参数模板不存在")
		}
		for k, v := range tpl.Params {
			mergedParams[k] = v
		}
	}
	if out.ParamsOverride == nil {
		out.ParamsOverride = map[string]any{}
	}
	for k, v := range out.ParamsOverride {
		mergedParams[k] = v
	}
	if len(out.ParamsOverride) > 0 {
		if _, err := training.NormalizeParams(mergedParams, initMode); err != nil {
			return TrainingConfig{}, newError(ErrInvalid, "训练覆盖参数无效：%s", err.Error())
		}
	}
	out.PreROIDomainPolicy = strings.ToLower(strings.TrimSpace(out.PreROIDomainPolicy))
	if out.PreROIDomainPolicy == "" {
		out.PreROIDomainPolicy = PreROIDomainAlignYOLOOriginal
	}
	if out.PreROIDomainPolicy != PreROIDomainAlignYOLOOriginal &&
		out.PreROIDomainPolicy != PreROIDomainKeepTemplate &&
		out.PreROIDomainPolicy != PreROIDomainDisableCrop {
		return TrainingConfig{}, newError(ErrInvalid, "预标注 ROI 域对齐策略无效，可选值为 align_yolo_original、keep_template 或 disable_roi_crop")
	}
	return out, nil
}

func boolPtrVal(p *bool, def bool) bool {
	if p == nil {
		return def
	}
	return *p
}

func baselineSourcesEqual(a, b []dataversion.SourceInput) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].DatasetID != b[i].DatasetID ||
			a[i].IncludeBase != b[i].IncludeBase ||
			a[i].Scope != b[i].Scope ||
			!slices.Equal(a[i].VersionIDs, b[i].VersionIDs) {
			return false
		}
	}
	return true
}

func canonicalEvalSplits(splits []string) []string {
	if len(splits) == 0 {
		return []string{dataversion.SplitVal}
	}
	seen := make(map[string]bool, len(splits))
	out := make([]string, 0, len(splits))
	for _, s := range splits {
		v := strings.ToLower(strings.TrimSpace(s))
		if v == "" || seen[v] {
			continue
		}
		seen[v] = true
		out = append(out, v)
	}
	if len(out) == 0 {
		return []string{dataversion.SplitVal}
	}
	slices.Sort(out)
	return out
}

func evalDatasetSourcesEqual(a, b []evaluation.DatasetSourceInput) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		modeA := a[i].ImageMode
		if modeA == "" {
			modeA = evaluation.ImageModeAnnotated
		}
		modeB := b[i].ImageMode
		if modeB == "" {
			modeB = evaluation.ImageModeAnnotated
		}
		if a[i].DatasetID != b[i].DatasetID ||
			boolPtrVal(a[i].IncludeBase, true) != boolPtrVal(b[i].IncludeBase, true) ||
			modeA != modeB ||
			boolPtrVal(a[i].IncludeEmpty, true) != boolPtrVal(b[i].IncludeEmpty, true) ||
			!slices.Equal(a[i].VersionIDs, b[i].VersionIDs) {
			return false
		}
	}
	return true
}

func evalSourcesEqual(a, b evaluation.SourceInput) bool {
	if a.Type != b.Type {
		return false
	}
	switch a.Type {
	case evaluation.SourceDataVersion:
		return a.DataVersionID == b.DataVersionID &&
			slices.Equal(canonicalEvalSplits(a.Splits), canonicalEvalSplits(b.Splits)) &&
			len(a.Datasets) == 0 && len(b.Datasets) == 0
	case evaluation.SourceDatasets:
		return a.DataVersionID == b.DataVersionID &&
			slices.Equal(a.Splits, b.Splits) &&
			evalDatasetSourcesEqual(a.Datasets, b.Datasets)
	default:
		return a.DataVersionID == b.DataVersionID &&
			slices.Equal(a.Splits, b.Splits) &&
			evalDatasetSourcesEqual(a.Datasets, b.Datasets)
	}
}

func evalMetricOptionsEqual(a, b evaluation.OptionsInput) bool {
	oa, errA := evaluation.NormalizeOptions(a)
	ob, errB := evaluation.NormalizeOptions(b)
	if errA != nil || errB != nil {
		return false
	}
	imgEq := (oa.ImgSize == nil && ob.ImgSize == nil) ||
		(oa.ImgSize != nil && ob.ImgSize != nil && *oa.ImgSize == *ob.ImgSize)
	return oa.Conf == ob.Conf &&
		oa.IoU == ob.IoU &&
		oa.NMSIoU == ob.NMSIoU &&
		oa.MaxDet == ob.MaxDet &&
		oa.Half == ob.Half &&
		imgEq
}

func (s *Service) normalizeEvaluationConfig(ctx context.Context, in EvaluationConfig) (EvaluationConfig, error) {
	out := in
	if !out.Enabled {
		out.AutoBaselineFallback = false
		return out, nil
	}
	if out.Source.Type != evaluation.SourceDataVersion && out.Source.Type != evaluation.SourceDatasets {
		return EvaluationConfig{}, newError(ErrInvalid, "固定评估集数据源类型必须是 data_version 或 datasets")
	}
	if out.Source.Type == evaluation.SourceDataVersion {
		if out.Source.DataVersionID <= 0 {
			return EvaluationConfig{}, newError(ErrInvalid, "请选择用于固定评估的数据版本")
		}
		if s.dataVersions != nil {
			dv, err := s.dataVersions.Get(ctx, out.Source.DataVersionID)
			if err != nil {
				if errors.Is(err, dataversion.ErrNotFound) {
					return EvaluationConfig{}, newError(ErrInvalid, "所选固定评估数据版本不存在或已被删除")
				}
				return EvaluationConfig{}, err
			}
			if dv.Status != dataversion.StatusReady {
				return EvaluationConfig{}, newError(ErrInvalid, "所选固定评估数据版本尚未生成就绪")
			}
			if slices.Contains(out.Source.Splits, "test") && dv.TestCount == 0 {
				return EvaluationConfig{}, newError(ErrInvalid, "所选固定评估数据版本没有测试集（test），请改选验证集（val）")
			}
		}
	}
	if out.Source.Type == evaluation.SourceDatasets && len(out.Source.Datasets) == 0 {
		return EvaluationConfig{}, newError(ErrInvalid, "请至少选择一个用于固定评估的已标注数据集")
	}
	if _, err := evaluation.NormalizeOptions(out.Options); err != nil {
		return EvaluationConfig{}, newError(ErrInvalid, "固定评估参数无效：%s", err.Error())
	}
	out.Gate.PrimaryMetric = strings.ToLower(strings.TrimSpace(out.Gate.PrimaryMetric))
	if out.Gate.PrimaryMetric == "" {
		out.Gate.PrimaryMetric = "map50"
	}
	if out.Gate.PrimaryMetric != "map50" && out.Gate.PrimaryMetric != "map50_95" && out.Gate.PrimaryMetric != "f1" {
		return EvaluationConfig{}, newError(ErrInvalid, "防退化门控主监控指标必须是 map50、map50_95 或 f1")
	}
	if out.Gate.MaxDrop < 0 {
		out.Gate.MaxDrop = 0
	}
	if out.Gate.MaxOverkillDelta < 0 {
		out.Gate.MaxOverkillDelta = 0
	}
	if out.Gate.MaxEscapeDelta < 0 {
		out.Gate.MaxEscapeDelta = 0
	}
	if out.Gate.MinImproveDelta < 0 {
		out.Gate.MinImproveDelta = 0
	}
	return out, nil
}

func normalizeLoopConfig(in LoopConfig) LoopConfig {
	out := in
	if out.AutomationMode != AutomationHumanGate {
		out.AutomationMode = AutomationAuto
	}
	if out.MaxRounds <= 0 {
		out.MaxRounds = 3
	}
	if out.MaxRounds > 50 {
		out.MaxRounds = 50
	}
	if out.MinNewP0Images < 0 {
		out.MinNewP0Images = 0
	}
	if out.PatienceRounds < 0 {
		out.PatienceRounds = 0
	}
	return out
}

func (s *Service) normalizeComputeConfig(ctx context.Context, in ComputeConfig) (ComputeConfig, error) {
	out := in
	if out.TargetNodeID != nil && *out.TargetNodeID <= 0 {
		out.TargetNodeID = nil
	}
	if out.TargetNodeID != nil && s.db != nil {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM compute_nodes WHERE id = $1)`, *out.TargetNodeID).Scan(&exists); err != nil {
			return ComputeConfig{}, err
		}
		if !exists {
			return ComputeConfig{}, newError(ErrInvalid, "指定的计算节点 #%d 不存在", *out.TargetNodeID)
		}
	}
	out.TargetDevice = strings.TrimSpace(out.TargetDevice)
	if out.TargetDevice != "" {
		if NormalizeDeviceForTrainer(out.TargetDevice) == "" && NormalizeDeviceForPrelabel(out.TargetDevice) == "" {
			return ComputeConfig{}, newError(ErrInvalid, "显卡设备格式无效（示例：0、cuda:0、2、cpu）")
		}
	}
	return out, nil
}

// ---- DB Scanning & Hydration ----

const pipelineSelectCols = `
	c.id, c.project_id, p.name, c.name, c.description, c.status,
	c.pipeline_template_id, c.pipeline_template_name, c.pipeline_graph, c.yolo_node_ids,
	c.mining_dataset_ids, c.ok_selection,
	c.initial_model_id, c.current_model_id, c.best_model_id,
	c.baseline_evaluation_id, c.baseline_eval_summary,
	c.vlm_relabel_config, c.data_config, c.training_config, c.evaluation_config,
	c.delivery_config, c.loop_config, c.compute_config,
	c.target_max_rounds, c.current_round, c.completed_rounds, c.no_improve_streak,
	c.stop_reason, c.error, c.error_detail,
	c.created_at, c.updated_at, c.started_at, c.finished_at`

func scanPipeline(row pgx.Row) (Pipeline, error) {
	var (
		p                                                                 Pipeline
		graphRaw, yoloRaw, miningRaw, okRaw, baseEvalRaw                  []byte
		vlmRaw, dataRaw, trainRaw, evalRaw, delivRaw, loopRaw, computeRaw []byte
	)
	err := row.Scan(
		&p.ID, &p.ProjectID, &p.ProjectName, &p.Name, &p.Description, &p.Status,
		&p.PipelineTemplateID, &p.PipelineTemplateName, &graphRaw, &yoloRaw,
		&miningRaw, &okRaw,
		&p.InitialModelID, &p.CurrentModelID, &p.BestModelID,
		&p.BaselineEvaluationID, &baseEvalRaw,
		&vlmRaw, &dataRaw, &trainRaw, &evalRaw,
		&delivRaw, &loopRaw, &computeRaw,
		&p.TargetMaxRounds, &p.CurrentRound, &p.CompletedRounds, &p.NoImproveStreak,
		&p.StopReason, &p.Error, &p.ErrorDetail,
		&p.CreatedAt, &p.UpdatedAt, &p.StartedAt, &p.FinishedAt,
	)
	if err != nil {
		return Pipeline{}, err
	}
	_ = json.Unmarshal(graphRaw, &p.PipelineGraph)
	_ = json.Unmarshal(yoloRaw, &p.YOLONodeIDs)
	_ = json.Unmarshal(miningRaw, &p.MiningDatasetIDs)
	_ = json.Unmarshal(okRaw, &p.OKSelection)
	_ = json.Unmarshal(baseEvalRaw, &p.BaselineEvalSummary)
	_ = json.Unmarshal(vlmRaw, &p.VLMRelabelConfig)
	_ = json.Unmarshal(dataRaw, &p.DataConfig)
	_ = json.Unmarshal(trainRaw, &p.TrainingConfig)
	_ = json.Unmarshal(evalRaw, &p.EvaluationConfig)
	_ = json.Unmarshal(delivRaw, &p.DeliveryConfig)
	_ = json.Unmarshal(loopRaw, &p.LoopConfig)
	_ = json.Unmarshal(computeRaw, &p.ComputeConfig)
	if p.YOLONodeIDs == nil {
		p.YOLONodeIDs = []string{}
	}
	if p.MiningDatasetIDs == nil {
		p.MiningDatasetIDs = []int64{}
	}
	if p.MiningDatasets == nil {
		p.MiningDatasets = []DatasetRef{}
	}
	p.CreatedAt = p.CreatedAt.UTC()
	p.UpdatedAt = p.UpdatedAt.UTC()
	if p.StartedAt != nil {
		t := p.StartedAt.UTC()
		p.StartedAt = &t
	}
	if p.FinishedAt != nil {
		t := p.FinishedAt.UTC()
		p.FinishedAt = &t
	}
	return p, nil
}

const roundSelectCols = `
	r.id, r.cicd_id, r.round_no, r.status, r.stage,
	r.input_model_id, r.prelabel_job_id, r.review_id, r.dataset_version_ids,
	r.data_version_id, r.training_job_id, r.output_model_id, r.evaluation_id, r.export_id,
	r.triage_summary, r.vlm_label_summary, r.dataset_summary, r.training_summary, r.eval_summary,
	r.promotion_status, r.promotion_reason, r.error, r.error_detail,
	r.created_at, r.updated_at, r.started_at, r.finished_at`

func scanRound(row pgx.Row) (Round, error) {
	var (
		r                                                     Round
		dvIDsRaw, triageRaw, vlmRaw, dsRaw, trainRaw, evalRaw []byte
	)
	err := row.Scan(
		&r.ID, &r.CICDID, &r.RoundNo, &r.Status, &r.Stage,
		&r.InputModelID, &r.PrelabelJobID, &r.ReviewID, &dvIDsRaw,
		&r.DataVersionID, &r.TrainingJobID, &r.OutputModelID, &r.EvaluationID, &r.ExportID,
		&triageRaw, &vlmRaw, &dsRaw, &trainRaw, &evalRaw,
		&r.PromotionStatus, &r.PromotionReason, &r.Error, &r.ErrorDetail,
		&r.CreatedAt, &r.UpdatedAt, &r.StartedAt, &r.FinishedAt,
	)
	if err != nil {
		return Round{}, err
	}
	r.DatasetVersionIDs = map[int64]int64{}
	if len(dvIDsRaw) > 2 {
		var strMap map[string]int64
		if json.Unmarshal(dvIDsRaw, &strMap) == nil {
			for k, v := range strMap {
				if id, perr := strconv.ParseInt(k, 10, 64); perr == nil {
					r.DatasetVersionIDs[id] = v
				}
			}
		}
	}
	_ = json.Unmarshal(triageRaw, &r.TriageSummary)
	_ = json.Unmarshal(vlmRaw, &r.VLMLabelSummary)
	if r.VLMLabelSummary.ClassCounts == nil {
		r.VLMLabelSummary.ClassCounts = map[string]int{}
	}
	_ = json.Unmarshal(dsRaw, &r.DatasetSummary)
	_ = json.Unmarshal(trainRaw, &r.TrainingSummary)
	_ = json.Unmarshal(evalRaw, &r.EvalSummary)
	r.CreatedAt = r.CreatedAt.UTC()
	r.UpdatedAt = r.UpdatedAt.UTC()
	if r.StartedAt != nil {
		t := r.StartedAt.UTC()
		r.StartedAt = &t
	}
	if r.FinishedAt != nil {
		t := r.FinishedAt.UTC()
		r.FinishedAt = &t
	}
	return r, nil
}

func (s *Service) listRounds(ctx context.Context, cicdID int64) ([]Round, error) {
	rows, err := s.db.Query(ctx, `SELECT `+roundSelectCols+`
		FROM cicd_rounds r
		WHERE r.cicd_id = $1
		ORDER BY r.round_no ASC`, cicdID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	rounds := []Round{}
	modelIDs := []int64{}
	for rows.Next() {
		r, serr := scanRound(rows)
		if serr != nil {
			return nil, serr
		}
		if r.InputModelID != nil && !slices.Contains(modelIDs, *r.InputModelID) {
			modelIDs = append(modelIDs, *r.InputModelID)
		}
		if r.OutputModelID != nil && !slices.Contains(modelIDs, *r.OutputModelID) {
			modelIDs = append(modelIDs, *r.OutputModelID)
		}
		rounds = append(rounds, r)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	modelRefs := s.loadModelRefs(ctx, modelIDs)
	for i := range rounds {
		if rounds[i].InputModelID != nil {
			if ref, ok := modelRefs[*rounds[i].InputModelID]; ok {
				cp := ref
				rounds[i].InputModel = &cp
			}
		}
		if rounds[i].OutputModelID != nil {
			if ref, ok := modelRefs[*rounds[i].OutputModelID]; ok {
				cp := ref
				rounds[i].OutputModel = &cp
			}
		}
	}
	return rounds, nil
}

func (s *Service) decoratePipelines(ctx context.Context, list []Pipeline) error {
	if len(list) == 0 {
		return nil
	}
	modelIDs := []int64{}
	datasetIDs := []int64{}
	cicdIDs := make([]int64, len(list))
	addModel := func(p *int64) {
		if p != nil && *p > 0 && !slices.Contains(modelIDs, *p) {
			modelIDs = append(modelIDs, *p)
		}
	}
	for i := range list {
		cicdIDs[i] = list[i].ID
		addModel(list[i].InitialModelID)
		addModel(list[i].CurrentModelID)
		addModel(list[i].BestModelID)
		for _, did := range list[i].MiningDatasetIDs {
			if !slices.Contains(datasetIDs, did) {
				datasetIDs = append(datasetIDs, did)
			}
		}
	}

	modelRefs := s.loadModelRefs(ctx, modelIDs)
	dsRefs := s.loadDatasetRefs(ctx, datasetIDs)

	// Load latest round per pipeline.
	latestByCICD := map[int64]Round{}
	rows, err := s.db.Query(ctx, `SELECT DISTINCT ON (r.cicd_id) `+roundSelectCols+`
		FROM cicd_rounds r
		WHERE r.cicd_id = ANY($1)
		ORDER BY r.cicd_id, r.round_no DESC`, cicdIDs)
	if err == nil {
		for rows.Next() {
			if r, serr := scanRound(rows); serr == nil {
				latestByCICD[r.CICDID] = r
			}
		}
		rows.Close()
	}

	for i := range list {
		p := &list[i]
		if p.InitialModelID != nil {
			if ref, ok := modelRefs[*p.InitialModelID]; ok {
				cp := ref
				p.InitialModel = &cp
			}
		}
		if p.CurrentModelID != nil {
			if ref, ok := modelRefs[*p.CurrentModelID]; ok {
				cp := ref
				p.CurrentModel = &cp
			}
		}
		if p.BestModelID != nil {
			if ref, ok := modelRefs[*p.BestModelID]; ok {
				cp := ref
				p.BestModel = &cp
			}
		}
		p.MiningDatasets = make([]DatasetRef, 0, len(p.MiningDatasetIDs))
		for _, did := range p.MiningDatasetIDs {
			if ref, ok := dsRefs[did]; ok {
				p.MiningDatasets = append(p.MiningDatasets, ref)
			}
		}
		if lr, ok := latestByCICD[p.ID]; ok {
			cp := lr
			p.LatestRound = &cp
		}
	}
	return nil
}

func (s *Service) loadModelRefs(ctx context.Context, ids []int64) map[int64]ModelRef {
	out := map[int64]ModelRef{}
	if len(ids) == 0 {
		return out
	}
	rows, err := s.db.Query(ctx, `SELECT id, version, yolo_version, file_name FROM models WHERE id = ANY($1)`, ids)
	if err != nil {
		return out
	}
	defer rows.Close()
	for rows.Next() {
		var m ModelRef
		if rows.Scan(&m.ID, &m.Version, &m.YOLOVersion, &m.FileName) == nil {
			out[m.ID] = m
		}
	}
	return out
}

func (s *Service) loadDatasetRefs(ctx context.Context, ids []int64) map[int64]DatasetRef {
	out := map[int64]DatasetRef{}
	if len(ids) == 0 {
		return out
	}
	rows, err := s.db.Query(ctx, `SELECT id, name, image_count FROM datasets WHERE id = ANY($1)`, ids)
	if err != nil {
		return out
	}
	defer rows.Close()
	for rows.Next() {
		var d DatasetRef
		if rows.Scan(&d.ID, &d.Name, &d.ImageCount) == nil {
			out[d.ID] = d
		}
	}
	return out
}

func buildTrendPoints(p Pipeline, rounds []Round) []TrendPoint {
	pts := make([]TrendPoint, 0, len(rounds)+1)
	if p.BaselineEvalSummary.HasData {
		m50 := p.BaselineEvalSummary.MAP50
		m5095 := p.BaselineEvalSummary.MAP50_95
		f1 := p.BaselineEvalSummary.F1
		okRate := p.BaselineEvalSummary.OverkillRate
		escRate := p.BaselineEvalSummary.EscapeRate
		pts = append(pts, TrendPoint{
			RoundNo:      0,
			Label:        "基线 M0",
			EvalMAP50:    &m50,
			EvalMAP50_95: &m5095,
			EvalF1:       &f1,
			OverkillRate: &okRate,
			EscapeRate:   &escRate,
		})
	}
	for _, r := range rounds {
		tp := TrendPoint{
			RoundNo:         r.RoundNo,
			Label:           fmt.Sprintf("第 %d 轮", r.RoundNo),
			PromotionStatus: r.PromotionStatus,
		}
		if r.TriageSummary.TotalImages > 0 {
			p0 := r.TriageSummary.P0Leak
			p1 := r.TriageSummary.P1Suspect
			p2a := r.TriageSummary.P2YoloOK
			tp.P0Leak = &p0
			tp.P1Suspect = &p1
			tp.P2YoloOK = &p2a
		}
		if r.VLMLabelSummary.TargetImages > 0 {
			acc := r.VLMLabelSummary.AcceptedBoxes
			tp.VLMAcceptedBoxes = &acc
		}
		if r.TrainingSummary.MAP50 != nil {
			v := *r.TrainingSummary.MAP50
			tp.TrainMAP50 = &v
		}
		if r.TrainingSummary.MAP50_95 != nil {
			v := *r.TrainingSummary.MAP50_95
			tp.TrainMAP50_95 = &v
		}
		if r.EvalSummary.HasData {
			m50 := r.EvalSummary.MAP50
			m5095 := r.EvalSummary.MAP50_95
			f1 := r.EvalSummary.F1
			okRate := r.EvalSummary.OverkillRate
			escRate := r.EvalSummary.EscapeRate
			tp.EvalMAP50 = &m50
			tp.EvalMAP50_95 = &m5095
			tp.EvalF1 = &f1
			tp.OverkillRate = &okRate
			tp.EscapeRate = &escRate
		}
		pts = append(pts, tp)
	}
	return pts
}
