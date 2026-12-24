package prelabel

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
)

// CompiledCondition is the step-index-resolved form of an if_else condition rule
// emitted by pipeline compilation and evaluated server-side per image.
type CompiledCondition struct {
	SourceStepIndex int    `json:"source_step_index"`
	SourceOutput    string `json:"source_output"`
	Operator        string `json:"operator"`
	Value           string `json:"value"`
}

// MatchesRouteGuards reports whether an image's accumulated if_else route_flags
// satisfy every RouteGuard required by a downstream step.
func MatchesRouteGuards(routeFlags map[string]any, guards []RouteGuard) bool {
	if len(guards) == 0 {
		return true
	}
	for _, g := range guards {
		key := fmt.Sprintf("if_%d", g.IfStepIndex)
		raw, ok := routeFlags[key]
		if !ok {
			return false
		}
		matched, ok := raw.(bool)
		if !ok {
			return false
		}
		switch strings.ToLower(strings.TrimSpace(g.Branch)) {
		case "true":
			if !matched {
				return false
			}
		case "false":
			if matched {
				return false
			}
		default:
			return false
		}
	}
	return true
}

// ExtractCompiledConditions parses compiled_conditions from an if_else step's params.
func ExtractCompiledConditions(params map[string]any) []CompiledCondition {
	if params == nil {
		return nil
	}
	raw, ok := params["compiled_conditions"]
	if !ok || raw == nil {
		return nil
	}
	b, err := json.Marshal(raw)
	if err != nil {
		return nil
	}
	var out []CompiledCondition
	if err := json.Unmarshal(b, &out); err != nil {
		return nil
	}
	return out
}

// EvaluateIfElseConditions evaluates an if_else step's compiled conditions against
// one image's step_outputs snapshots and route_flags.
func EvaluateIfElseConditions(stepOutputs map[string]json.RawMessage, routeFlags map[string]any, params map[string]any) bool {
	conds := ExtractCompiledConditions(params)
	if len(conds) == 0 {
		return false
	}
	logic := strings.ToLower(strings.TrimSpace(strParam(params, "logical_operator", "and")))
	if logic != "or" {
		logic = "and"
	}

	for _, c := range conds {
		ok := evalSingleCondition(stepOutputs, routeFlags, c)
		if logic == "or" && ok {
			return true
		}
		if logic == "and" && !ok {
			return false
		}
	}
	return logic == "and"
}

func evalSingleCondition(stepOutputs map[string]json.RawMessage, routeFlags map[string]any, c CompiledCondition) bool {
	val, exists := extractConditionValue(stepOutputs, routeFlags, c.SourceStepIndex, c.SourceOutput)
	op := strings.ToLower(strings.TrimSpace(c.Operator))
	target := strings.TrimSpace(c.Value)

	switch op {
	case "gt", "gte", "lt", "lte":
		lhs, okL := toFloat64(val)
		rhs, errR := strconv.ParseFloat(target, 64)
		if !okL || errR != nil || math.IsNaN(rhs) || math.IsInf(rhs, 0) {
			return false
		}
		switch op {
		case "gt":
			return lhs > rhs
		case "gte":
			return lhs >= rhs
		case "lt":
			return lhs < rhs
		case "lte":
			return lhs <= rhs
		}
	case "eq":
		if lhs, okL := toFloat64(val); okL {
			if rhs, errR := strconv.ParseFloat(target, 64); errR == nil {
				return math.Abs(lhs-rhs) < 1e-9
			}
		}
		return strings.EqualFold(strings.TrimSpace(fmt.Sprint(val)), target)
	case "neq":
		if lhs, okL := toFloat64(val); okL {
			if rhs, errR := strconv.ParseFloat(target, 64); errR == nil {
				return math.Abs(lhs-rhs) >= 1e-9
			}
		}
		return !strings.EqualFold(strings.TrimSpace(fmt.Sprint(val)), target)
	case "contains":
		return exists && strings.Contains(strings.ToLower(fmt.Sprint(val)), strings.ToLower(target))
	case "not_contains":
		return !exists || !strings.Contains(strings.ToLower(fmt.Sprint(val)), strings.ToLower(target))
	case "is_empty":
		return isValueEmpty(val, exists)
	case "not_empty":
		return !isValueEmpty(val, exists)
	case "is_true":
		b, ok := toBoolValue(val)
		return ok && b
	case "is_false":
		b, ok := toBoolValue(val)
		return !ok || !b
	}
	return false
}

func extractConditionValue(stepOutputs map[string]json.RawMessage, routeFlags map[string]any, srcStep int, outputKey string) (any, bool) {
	key := strings.TrimSpace(outputKey)
	if srcStep < 0 {
		return nil, false
	}
	raw, hasSnap := stepOutputs[strconv.Itoa(srcStep)]
	if !hasSnap || len(raw) == 0 {
		if key == "matched" {
			if v, ok := routeFlags[fmt.Sprintf("if_%d", srcStep)]; ok {
				return v, true
			}
		}
		// Missing snapshot behaves like 0 boxes / 0 conf so numeric guards fail safely.
		switch key {
		case "box_count", "max_conf", "max_score":
			return 0.0, true
		default:
			return nil, false
		}
	}

	var snap struct {
		Skipped     bool           `json:"skipped"`
		Boxes       []Box          `json:"boxes"`
		MaxScore    float64        `json:"max_score"`
		MaxConf     *float64       `json:"max_conf"`
		BoxCount    *int           `json:"box_count"`
		Matched     *bool          `json:"matched"`
		DomainGroup string         `json:"domain_group"`
		Scalars     map[string]any `json:"scalars"`
	}
	if err := json.Unmarshal(raw, &snap); err != nil {
		return nil, false
	}
	if snap.Skipped {
		switch key {
		case "box_count", "max_conf", "max_score":
			return 0.0, true
		case "boxes":
			return []Box{}, true
		default:
			return nil, false
		}
	}

	activeBoxes := make([]Box, 0, len(snap.Boxes))
	maxBoxScore := 0.0
	for _, b := range snap.Boxes {
		if b.Rejected {
			continue
		}
		activeBoxes = append(activeBoxes, b)
		if b.Score > maxBoxScore {
			maxBoxScore = b.Score
		}
	}

	switch key {
	case "box_count":
		if snap.BoxCount != nil {
			return float64(*snap.BoxCount), true
		}
		if v, ok := snap.Scalars["box_count"]; ok {
			return v, true
		}
		return float64(len(activeBoxes)), true
	case "max_conf":
		if snap.MaxConf != nil {
			return *snap.MaxConf, true
		}
		if v, ok := snap.Scalars["max_conf"]; ok {
			return v, true
		}
		if maxBoxScore > 0 {
			return maxBoxScore, true
		}
		return snap.MaxScore, true
	case "max_score":
		if snap.MaxScore > 0 {
			return snap.MaxScore, true
		}
		return maxBoxScore, true
	case "boxes":
		return activeBoxes, true
	case "matched":
		if snap.Matched != nil {
			return *snap.Matched, true
		}
		if v, ok := routeFlags[fmt.Sprintf("if_%d", srcStep)]; ok {
			return v, true
		}
		return false, true
	case "domain_group":
		return snap.DomainGroup, snap.DomainGroup != ""
	default:
		if snap.Scalars != nil {
			if v, ok := snap.Scalars[key]; ok {
				return v, true
			}
		}
		var generic map[string]any
		if json.Unmarshal(raw, &generic) == nil {
			if v, ok := generic[key]; ok {
				return v, true
			}
		}
		return nil, false
	}
}

func toFloat64(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, !math.IsNaN(n) && !math.IsInf(n, 0)
	case float32:
		f := float64(n)
		return f, !math.IsNaN(f) && !math.IsInf(f, 0)
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(n), 64)
		return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
	default:
		return 0, false
	}
}

func toBoolValue(v any) (bool, bool) {
	switch b := v.(type) {
	case bool:
		return b, true
	case string:
		s := strings.ToLower(strings.TrimSpace(b))
		if s == "true" || s == "1" {
			return true, true
		}
		if s == "false" || s == "0" {
			return false, true
		}
		return false, false
	default:
		return false, false
	}
}

func isValueEmpty(v any, exists bool) bool {
	if !exists || v == nil {
		return true
	}
	switch x := v.(type) {
	case string:
		return strings.TrimSpace(x) == ""
	case []Box:
		return len(x) == 0
	case []any:
		return len(x) == 0
	case map[string]any:
		return len(x) == 0
	default:
		return false
	}
}

func isStepSnapshotSkipped(stepOuts map[string]json.RawMessage, srcStep int) bool {
	if srcStep < 0 || len(stepOuts) == 0 {
		return false
	}
	raw, ok := stepOuts[strconv.Itoa(srcStep)]
	if !ok || len(raw) == 0 {
		return false
	}
	var snap struct {
		Skipped bool `json:"skipped"`
	}
	return json.Unmarshal(raw, &snap) == nil && snap.Skipped
}

// skipUnroutedImagesForStep marks target images that fail step.RouteGuards as
// completed (skipped) for stepIdx without altering their existing boxes or metadata.
// Returns (routedRemaining, newlySkipped, error).
func (s *Service) skipUnroutedImagesForStep(ctx context.Context, jobID int64, stepIdx int, step PipelineStep) (int, int, error) {
	if len(step.RouteGuards) == 0 {
		var remaining int
		if err := s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
			WHERE job_id = $1 AND role = 'target' AND last_step_index < $2`, jobID, stepIdx).Scan(&remaining); err != nil {
			return 0, 0, err
		}
		return remaining, 0, nil
	}

	rows, err := s.db.Query(ctx, `SELECT id, route_flags FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2`, jobID, stepIdx)
	if err != nil {
		return 0, 0, err
	}
	var skipIDs []int64
	routed := 0
	for rows.Next() {
		var id int64
		var rf map[string]any
		if scanErr := rows.Scan(&id, &rf); scanErr != nil {
			rows.Close()
			return 0, 0, scanErr
		}
		if MatchesRouteGuards(rf, step.RouteGuards) {
			routed++
		} else {
			skipIDs = append(skipIDs, id)
		}
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return 0, 0, err
	}

	if len(skipIDs) > 0 {
		snap, _ := json.Marshal(map[string]any{
			"model":   step.Model,
			"skipped": true,
		})
		const chunk = 1000
		for start := 0; start < len(skipIDs); start += chunk {
			end := min(len(skipIDs), start+chunk)
			if _, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
				SET last_step_index = $2,
					step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$3], $4::jsonb, true),
					updated_at = now()
				WHERE job_id = $1 AND id = ANY($5) AND last_step_index < $2`,
				jobID, stepIdx, strconv.Itoa(stepIdx), snap, skipIDs[start:end]); err != nil {
				return 0, 0, err
			}
		}
	}
	return routed, len(skipIDs), nil
}

func (s *Service) launchIfElseStep(jobID int64, stepIdx int) {
	s.launchJobRunner(jobID, func(ctx context.Context, release func()) {
		s.runIfElseStep(ctx, jobID, stepIdx, release)
	})
}

// runIfElseStep evaluates per-image conditional routing on the server and records
// route_flags["if_<stepIdx>"] = true|false without modifying image boxes.
func (s *Service) runIfElseStep(ctx context.Context, jobID int64, stepIdx int, release func()) {
	started := time.Now()
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled || stepIdx >= len(j.Pipeline) {
		return
	}
	step := j.Pipeline[stepIdx]

	if _, err := s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = 'routing', started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx); err != nil {
		s.failJob(jobID, "更新条件分流步骤状态失败："+err.Error(), "")
		return
	}

	if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, step); err != nil {
		s.failJob(jobID, "预处理条件分流分支路由失败："+err.Error(), "")
		return
	}

	var preDone int
	_ = s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index >= $2`, jobID, stepIdx).Scan(&preDone)

	rows, err := s.db.Query(ctx, `SELECT id, step_outputs, route_flags
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取条件分流待处理图片失败："+err.Error(), "")
		return
	}
	type rowItem struct {
		id         int64
		stepOuts   map[string]json.RawMessage
		routeFlags map[string]any
	}
	var items []rowItem
	for rows.Next() {
		var it rowItem
		if rows.Scan(&it.id, &it.stepOuts, &it.routeFlags) == nil {
			items = append(items, it)
		}
	}
	rows.Close()

	flagKey := fmt.Sprintf("if_%d", stepIdx)
	trueIDs := make([]int64, 0, len(items))
	falseIDs := make([]int64, 0, len(items))
	for _, it := range items {
		if ctx.Err() != nil {
			return
		}
		if EvaluateIfElseConditions(it.stepOuts, it.routeFlags, step.Params) {
			trueIDs = append(trueIDs, it.id)
		} else {
			falseIDs = append(falseIDs, it.id)
		}
	}

	updateBatch := func(ids []int64, matched bool) error {
		if len(ids) == 0 {
			return nil
		}
		snap, _ := json.Marshal(map[string]any{
			"model":   ModelIfElse,
			"matched": matched,
		})
		valJSON := "false"
		if matched {
			valJSON = "true"
		}
		const chunk = 1000
		for start := 0; start < len(ids); start += chunk {
			end := min(len(ids), start+chunk)
			if _, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
				SET last_step_index = $2,
					route_flags = jsonb_set(coalesce(route_flags, '{}'::jsonb), ARRAY[$3], $4::jsonb, true),
					step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$5], $6::jsonb, true),
					updated_at = now()
				WHERE job_id = $1 AND id = ANY($7) AND last_step_index < $2`,
				jobID, stepIdx, flagKey, valJSON, strconv.Itoa(stepIdx), snap, ids[start:end]); err != nil {
				return err
			}
		}
		return nil
	}

	if err := updateBatch(trueIDs, true); err != nil {
		s.failJob(jobID, "写入条件分流 IF 分支标记失败："+err.Error(), "")
		return
	}
	if err := updateBatch(falseIDs, false); err != nil {
		s.failJob(jobID, "写入条件分流 ELSE 分支标记失败："+err.Error(), "")
		return
	}
	s.updateJobProgress(jobID, preDone+len(items))

	summary := StepSummary{
		StepIndex:      stepIdx,
		Model:          ModelIfElse,
		Status:         StatusSucceeded,
		ElapsedSeconds: time.Since(started).Seconds(),
	}
	release()
	s.advanceStep(context.Background(), jobID, stepIdx, summary)
}

// PipelineEnablesTriage reports whether a pipeline should compute 5-tier AI triage
// buckets (p0_leak .. p3_ok) and risk scores upon completion.
func PipelineEnablesTriage(steps []PipelineStep) bool {
	for _, st := range steps {
		if st.Disabled {
			continue
		}
		if st.Model == ModelYOLO {
			return true
		}
		if st.Model == ModelResultMerge && (boolParam(st.Params, "triage_merge", false) ||
			strings.EqualFold(strings.TrimSpace(strParam(st.Params, "strategy", "")), "triage_merge")) {
			return true
		}
	}
	return false
}

// resolveStepOutputKeys maps each element of steps to its step_outputs JSON key index.
// Normalized pipelines and sparse slices with distinct non-negative StepIndex values
// (including an explicit StepIndex == 0 at idx > 0) use st.StepIndex; zero-initialized
// struct literals (duplicate StepIndex == 0) fall back to slice position idx.
func resolveStepOutputKeys(steps []PipelineStep) []int {
	keys := make([]int, len(steps))
	if len(steps) == 0 {
		return keys
	}
	seen := make(map[int]struct{}, len(steps))
	allDistinctNonNeg := true
	for _, st := range steps {
		if st.StepIndex < 0 {
			allDistinctNonNeg = false
			break
		}
		if _, dup := seen[st.StepIndex]; dup {
			allDistinctNonNeg = false
			break
		}
		seen[st.StepIndex] = struct{}{}
	}
	for idx, st := range steps {
		switch {
		case allDistinctNonNeg:
			keys[idx] = st.StepIndex
		case st.StepIndex > 0:
			keys[idx] = st.StepIndex
		default:
			keys[idx] = idx
		}
	}
	return keys
}

// ComputeImageTriage computes the priority triage bucket (p0_leak, p1_suspect,
// p2_yolo_fp, p2_yolo_ok, p3_ok) and descending sort risk score in [0, 1] for
// one target image given its pipeline steps, per-step outputs, final boxes, and VLM records.
func ComputeImageTriage(
	steps []PipelineStep,
	stepOuts map[string]json.RawMessage,
	finalBoxes []Box,
	vlmRecords []VLMBoxRecord,
	imageStatus string,
) (bucket string, riskScore float64) {
	yoloHighThr := 0.25
	seenHighThr := false
	yoloLowThr := 0.05
	hasYOLO := false
	yoloMaxConf := 0.0
	anomalyMaxScore := 0.0
	anomalyMaxBoxScore := 0.0
	anomalyCalibThr := 0.0
	anomalyMaxRelRatio := 0.0
	anomalyHadRawBoxes := false
	anomalyCalibDegraded := false
	sawAnomalySnap := false
	sawIndependentCVSnap := false
	isBlackFrame := false
	isMultipartFrame := false
	soloGrayBandToP1 := false
	hasVLMWholeImageDefect := false
	hasVLMWholeImageOK := false
	hasVLMStepError := false
	maxVLMWholeImageConf := 0.0
	cvBoxCount := 0

	stepKeys := resolveStepOutputKeys(steps)
	// Map stepKey -> root anomaly stepKey so downstream deterministic post-filters
	// (e.g. white-background OpenCV filter or box_filter on dino_c) update the surviving
	// anomaly candidate count instead of fabricating false independent CV consensus.
	anomalyRootByStep := make(map[int]int)
	anomalyBoxesByRoot := make(map[int]int)
	anomalyMaxBoxScoreByRoot := make(map[int]float64)

	// Detect thresholds from pipeline steps (YOLO conf & if_else split thresholds).
	for idx, st := range steps {
		if st.Disabled {
			continue
		}
		stepKey := stepKeys[idx]
		raw := stepOuts[strconv.Itoa(stepKey)]
		switch st.Model {
		case ModelYOLO:
			hasYOLO = true
			if boolParam(st.Params, "solo_gray_band_to_p1", false) {
				soloGrayBandToP1 = true
			}
			if c := floatParamVal(st.Params, "conf", 0); c > 0 && c < yoloHighThr {
				yoloLowThr = c
			}
			if len(raw) > 0 && !isStepSnapshotSkipped(stepOuts, stepKey) {
				if v, ok := extractConditionValue(stepOuts, nil, stepKey, "max_conf"); ok {
					if f, okF := toFloat64(v); okF && f > yoloMaxConf {
						yoloMaxConf = f
					}
				}
			}
		case ModelResultMerge:
			if boolParam(st.Params, "solo_gray_band_to_p1", false) {
				soloGrayBandToP1 = true
			}
		case ModelIfElse:
			for _, cond := range ExtractCompiledConditions(st.Params) {
				if cond.SourceOutput == "max_conf" && (cond.Operator == "gte" || cond.Operator == "gt") {
					if f, err := strconv.ParseFloat(strings.TrimSpace(cond.Value), 64); err == nil && f > 0 {
						if f >= 0.15 {
							// Take the lowest threshold >= 0.15 as the Bucket A entry boundary
							// so inner Bucket A gates (e.g. >= 0.65 P2a bypass) never overwrite 0.25.
							if !seenHighThr || f < yoloHighThr {
								yoloHighThr = f
								seenHighThr = true
							}
						} else if f < yoloHighThr {
							yoloLowThr = f
						}
					}
				}
			}
		case ModelDINOv2, ModelDINOv3, ModelAnomalib, ModelMuSc:
			anomalyRootByStep[stepKey] = stepKey
			if len(raw) > 0 && !isStepSnapshotSkipped(stepOuts, stepKey) {
				sawAnomalySnap = true
				stepMaxScore := 0.0
				if v, ok := extractConditionValue(stepOuts, nil, stepKey, "max_score"); ok {
					if f, okF := toFloat64(v); okF {
						stepMaxScore = f
						if f > anomalyMaxScore {
							anomalyMaxScore = f
						}
					}
				}
				if tv, okT := extractConditionValue(stepOuts, nil, stepKey, "effective_threshold"); okT {
					if thr, okF := toFloat64(tv); okF && thr > 0 {
						ratio := stepMaxScore / thr
						if anomalyCalibThr <= 0 || ratio > anomalyMaxRelRatio {
							anomalyCalibThr = thr
							anomalyMaxRelRatio = ratio
						}
					}
				}
				if cd, okCD := extractConditionValue(stepOuts, nil, stepKey, "calibration_degraded"); okCD {
					if b, okB := toBoolValue(cd); okB && b {
						anomalyCalibDegraded = true
					}
				}
				cnt := 0
				rootMaxBoxScore := 0.0
				if bs, ok := extractStepBoxes(stepOuts, stepKey); ok {
					for _, b := range bs {
						if !b.Rejected {
							cnt++
							if b.Score > rootMaxBoxScore {
								rootMaxBoxScore = b.Score
							}
						}
					}
				}
				anomalyBoxesByRoot[stepKey] = cnt
				anomalyMaxBoxScoreByRoot[stepKey] = rootMaxBoxScore
				if cnt > 0 {
					anomalyHadRawBoxes = true
				}
			}
		case ModelOpenCV:
			if len(raw) > 0 && !isStepSnapshotSkipped(stepOuts, stepKey) {
				if bf, okBF := extractConditionValue(stepOuts, nil, stepKey, "is_black_frame"); okBF {
					if b, okB := toBoolValue(bf); okB && b {
						isBlackFrame = true
					}
				}
				if mp, okMP := extractConditionValue(stepOuts, nil, stepKey, "is_multipart"); okMP {
					if b, okB := toBoolValue(mp); okB && b {
						isMultipartFrame = true
					}
				}
				isAnomalyPostFilter := false
				if st.BoxesSourceStep != nil && *st.BoxesSourceStep >= 0 {
					srcKey := *st.BoxesSourceStep
					if srcKey < len(stepKeys) {
						srcKey = stepKeys[srcKey]
					}
					if rootKey, okRoot := anomalyRootByStep[srcKey]; okRoot {
						isAnomalyPostFilter = true
						anomalyRootByStep[stepKey] = rootKey
						keptCnt := 0
						keptMaxBoxScore := 0.0
						if bs, ok := extractStepBoxes(stepOuts, stepKey); ok {
							for _, b := range bs {
								if !b.Rejected {
									keptCnt++
									if b.Score > keptMaxBoxScore {
										keptMaxBoxScore = b.Score
									}
								}
							}
						}
						anomalyBoxesByRoot[rootKey] = keptCnt
						anomalyMaxBoxScoreByRoot[rootKey] = keptMaxBoxScore
					}
				}
				if !isAnomalyPostFilter {
					sawIndependentCVSnap = true
					if bs, ok := extractStepBoxes(stepOuts, stepKey); ok {
						for _, b := range bs {
							if !b.Rejected {
								cvBoxCount++
							}
						}
					}
				}
			}
		case ModelBoxFilter:
			if len(raw) > 0 && !isStepSnapshotSkipped(stepOuts, stepKey) && st.BoxesSourceStep != nil && *st.BoxesSourceStep >= 0 {
				srcKey := *st.BoxesSourceStep
				if srcKey < len(stepKeys) {
					srcKey = stepKeys[srcKey]
				}
				if rootKey, okRoot := anomalyRootByStep[srcKey]; okRoot {
					anomalyRootByStep[stepKey] = rootKey
					keptCnt := 0
					keptMaxBoxScore := 0.0
					if bs, ok := extractStepBoxes(stepOuts, stepKey); ok {
						for _, b := range bs {
							if !b.Rejected {
								keptCnt++
								if b.Score > keptMaxBoxScore {
									keptMaxBoxScore = b.Score
								}
							}
						}
					}
					anomalyBoxesByRoot[rootKey] = keptCnt
					anomalyMaxBoxScoreByRoot[rootKey] = keptMaxBoxScore
				}
			}
		case ModelVLM:
			if len(raw) > 0 && !isStepSnapshotSkipped(stepOuts, stepKey) {
				var vsnap struct {
					ImageVerdict *ImageVerdict `json:"image_verdict"`
					Error        string        `json:"error"`
				}
				if json.Unmarshal(raw, &vsnap) == nil {
					if strings.TrimSpace(vsnap.Error) != "" {
						hasVLMStepError = true
					}
					if vsnap.ImageVerdict != nil {
						if vsnap.ImageVerdict.IsDefect {
							hasVLMWholeImageDefect = true
							if vsnap.ImageVerdict.Confidence > maxVLMWholeImageConf {
								maxVLMWholeImageConf = vsnap.ImageVerdict.Confidence
							}
						} else {
							hasVLMWholeImageOK = true
						}
					}
				}
			}
		}
	}

	anomalyBoxCount := 0
	for _, cnt := range anomalyBoxesByRoot {
		anomalyBoxCount += cnt
	}
	for _, sc := range anomalyMaxBoxScoreByRoot {
		if sc > anomalyMaxBoxScore {
			anomalyMaxBoxScore = sc
		}
	}
	anomalyFilteredOut := anomalyHadRawBoxes && anomalyBoxCount == 0

	clamp01 := func(v float64) float64 {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return 0
		}
		if v > 1 {
			return 1
		}
		return v
	}
	round4 := func(v float64) float64 {
		return math.Round(clamp01(v)*10000) / 10000
	}

	keptCount := 0
	hasVLMTrue := false
	hasVLMConflict := false
	hasVLMRejected := false
	hasVLMNeedsReview := false
	hasVLMError := hasVLMStepError
	maxVLMTrueConf := 0.0
	hasAnyCandidate := anomalyBoxCount > 0 || cvBoxCount > 0
	dualConsensus := anomalyBoxCount > 0 && cvBoxCount > 0

	// Only infer cross-branch consensus from box.Sources when step snapshots did not already
	// provide explicit anomaly/CV counts, and only across non-rejected boxes' distinct model families.
	if !dualConsensus && !sawAnomalySnap && !sawIndependentCVSnap {
		for _, b := range finalBoxes {
			if b.Rejected {
				continue
			}
			var hasAnomalySrc, hasCVSrc bool
			for _, src := range b.Sources {
				ls := strings.ToLower(strings.TrimSpace(src))
				switch ls {
				case ModelDINOv2, ModelDINOv3, ModelAnomalib, ModelMuSc:
					hasAnomalySrc = true
				case ModelOpenCV:
					hasCVSrc = true
				}
			}
			if hasAnomalySrc && hasCVSrc {
				dualConsensus = true
				break
			}
		}
	}

	for _, b := range finalBoxes {
		if b.ReviewStatus == ReviewStatusVLMConflict {
			hasVLMConflict = true
		}
		if b.ReviewStatus == ReviewStatusVLMDropped {
			hasVLMRejected = true
		}
		if b.ReviewStatus == ReviewStatusNeedsReview {
			hasVLMNeedsReview = true
		}
		if b.VLM != nil {
			if b.VLM.ReviewStatus == ReviewStatusVLMConflict {
				hasVLMConflict = true
			}
			if b.VLM.ReviewStatus == ReviewStatusNeedsReview {
				hasVLMNeedsReview = true
			}
			if !b.Rejected && b.VLM.IsDefect {
				hasVLMTrue = true
				if b.VLM.Confidence > maxVLMTrueConf {
					maxVLMTrueConf = b.VLM.Confidence
				}
			}
			if !b.Rejected && !b.VLM.IsDefect {
				hasVLMConflict = true
			}
			if b.Rejected && !b.VLM.IsDefect {
				hasVLMRejected = true
			}
		}
		if !b.Rejected {
			keptCount++
		}
	}
	for _, rec := range vlmRecords {
		if rec.Error != "" {
			hasVLMError = true
		}
		if rec.Status == ReviewStatusVLMConflict {
			hasVLMConflict = true
		}
		if rec.Status == ReviewStatusVLMDropped || (!rec.IsDefect && rec.Error == "") {
			hasVLMRejected = true
		}
		if rec.Status == ReviewStatusNeedsReview {
			hasVLMNeedsReview = true
		}
	}

	if hasYOLO && yoloMaxConf >= yoloHighThr {
		// Bucket A: YOLO high-confidence detected images.
		if hasVLMConflict || hasVLMNeedsReview || hasVLMError || imageStatus == ImageFailed {
			// P2b: VLM doubted a YOLO detection or review failed — flag for fast verification (never auto-delete).
			return TriageBucketP2YoloFP, round4(0.40 + 0.14*(1.0-clamp01(yoloMaxConf)))
		}
		// P2a: YOLO + VLM consistent confirmation (or gated high-confidence bypass).
		return TriageBucketP2YoloOK, round4(0.20 + 0.19*(1.0-clamp01(yoloMaxConf)))
	}

	if hasYOLO && yoloMaxConf >= yoloLowThr {
		// Bucket B: YOLO low-confidence gray band (0.05..0.25).
		hasHeteroSupport := hasAnyCandidate || hasHeterogeneousBoxSource(finalBoxes)
		if hasVLMTrue || (keptCount > 0 && !hasVLMConflict && !hasVLMNeedsReview) {
			conf := maxVLMTrueConf
			if conf <= 0 {
				conf = clamp01(yoloMaxConf / math.Max(yoloHighThr, 0.01))
			}
			// Guard against gray-band self-exciting amplification in automated CI/CD:
			// when solo_gray_band_to_p1 is active and no heterogeneous anomaly/CV detector
			// corroborated the low-confidence YOLO hit, route to P1_SUSPECT instead of P0_LEAK.
			if soloGrayBandToP1 && !hasHeteroSupport {
				return TriageBucketP1Suspect, round4(0.66 + 0.13*clamp01(conf))
			}
			return TriageBucketP0Leak, round4(0.86 + 0.14*clamp01(conf))
		}
		// VLM rejected or uncertain on a gray-band hit: keep in P1 for rapid human scan.
		return TriageBucketP1Suspect, round4(0.58 + 0.18*clamp01(yoloMaxConf/math.Max(yoloHighThr, 0.01)))
	}

	// Bucket C: YOLO 0-box (< low_thr) or non-YOLO leak-mining triage.
	if hasVLMTrue || (keptCount > 0 && !hasVLMConflict && !hasVLMNeedsReview) {
		conf := maxVLMTrueConf
		if conf <= 0 {
			if anomalyCalibThr > 0 {
				conf = clamp01(anomalyMaxRelRatio / 2.0)
			} else {
				conf = clamp01(anomalyMaxScore)
			}
		}
		score := 0.80 + 0.12*clamp01(conf)
		if dualConsensus {
			score += 0.06
		}
		return TriageBucketP0Leak, round4(math.Min(1.0, score))
	}
	// Escalate to P1 for VLM conflicts/uncertainty/errors, image/capture failures (e.g. pure-black
	// trigger-failure frames), dual-branch consensus rejected by VLM, or calibrated anomaly hits
	// (avoiding hardcoded 0.60 cutoffs that silently bury DINOv2-S/14 micro-defects in P3_OK,
	// while still keeping clean 0-candidate images, post-filtered white-background FPs, and
	// single-branch VLM-dropped OpenCV FPs in P3_OK).
	var highAnomalyEscalate bool
	if anomalyBoxCount > 0 {
		if anomalyCalibThr > 0 {
			highAnomalyEscalate = anomalyMaxRelRatio >= 0.85
		} else {
			highAnomalyEscalate = hasVLMConflict || hasVLMRejected || anomalyMaxScore >= 0.20 || anomalyMaxBoxScore >= 0.425
		}
	} else if !hasAnyCandidate && !anomalyFilteredOut {
		if anomalyCalibThr > 0 {
			// Require >= 2.0x effective_threshold (matching norm_conf >= 1.0 saturation) when
			// 0 boxes survive so normal <p99 images with threshold_multiplier=0.72 whose tiny
			// noise peaks are intentionally suppressed by min_area/min_core_ratio stay in P3_OK,
			// while catastrophic unboxed anomalies (e.g. >70% full-part damage) still escalate.
			highAnomalyEscalate = anomalyMaxRelRatio >= 2.0
		} else {
			highAnomalyEscalate = anomalyMaxScore >= 0.75
		}
	}
	if hasVLMConflict || hasVLMNeedsReview || hasVLMError || hasVLMWholeImageDefect || imageStatus == ImageFailed || isBlackFrame || isMultipartFrame || dualConsensus || highAnomalyEscalate || (anomalyCalibDegraded && !hasVLMWholeImageOK) {
		sev := clamp01(anomalyMaxScore)
		if anomalyCalibThr > 0 {
			sev = clamp01(anomalyMaxRelRatio / 2.0)
		}
		if hasVLMWholeImageDefect && maxVLMWholeImageConf > sev {
			sev = clamp01(maxVLMWholeImageConf)
		}
		base := 0.55 + 0.24*sev
		if isBlackFrame && base < 0.56 {
			base = 0.56
		}
		if isMultipartFrame && base < 0.58 {
			base = 0.58
		}
		if hasVLMWholeImageDefect && base < 0.62 {
			base = 0.62
		}
		if dualConsensus && base < 0.70 {
			base = 0.70
		}
		return TriageBucketP1Suspect, round4(math.Min(0.79, base))
	}
	p3Factor := clamp01(anomalyMaxScore)
	if anomalyCalibThr > 0 {
		p3Factor = clamp01(anomalyMaxRelRatio / 2.0)
	}
	return TriageBucketP3OK, round4(math.Min(0.19, 0.19*p3Factor))
}

func isHeterogeneousModelTag(tag string) bool {
	switch strings.ToLower(strings.TrimSpace(tag)) {
	case ModelDINOv2, ModelDINOv3, ModelAnomalib, ModelMuSc, ModelOpenCV,
		ModelGroundingDINO, ModelLLMDet, ModelYOLOE26, ModelWeVisOne,
		ModelLocateAnything, ModelSAM2, ModelSAM3:
		return true
	default:
		return false
	}
}

func hasHeterogeneousBoxSource(boxes []Box) bool {
	for _, b := range boxes {
		if b.Rejected {
			continue
		}
		if isHeterogeneousModelTag(b.SourceModel) {
			return true
		}
		for _, s := range b.Sources {
			if isHeterogeneousModelTag(s) {
				return true
			}
		}
	}
	return false
}

// computeTriageForJob computes and persists triage_bucket & risk_score across
// all target images of jobID when the job's pipeline enables triage.
func (s *Service) computeTriageForJob(ctx context.Context, jobID int64, steps []PipelineStep) error {
	if !PipelineEnablesTriage(steps) {
		return nil
	}
	rows, err := s.db.Query(ctx, `SELECT id, status, boxes, step_outputs, vlm_records
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target'
		ORDER BY position`, jobID)
	if err != nil {
		return err
	}
	type item struct {
		id         int64
		status     string
		boxes      []Box
		stepOuts   map[string]json.RawMessage
		vlmRecords []VLMBoxRecord
	}
	var items []item
	for rows.Next() {
		var it item
		if scanErr := rows.Scan(&it.id, &it.status, &it.boxes, &it.stepOuts, &it.vlmRecords); scanErr != nil {
			rows.Close()
			return scanErr
		}
		items = append(items, it)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return err
	}

	if len(items) == 0 {
		return nil
	}

	ids := make([]int64, len(items))
	buckets := make([]string, len(items))
	scores := make([]float64, len(items))
	for i, it := range items {
		bucket, score := ComputeImageTriage(steps, it.stepOuts, it.boxes, it.vlmRecords, it.status)
		ids[i] = it.id
		buckets[i] = bucket
		scores[i] = score
	}

	const chunk = 1000
	for start := 0; start < len(items); start += chunk {
		end := min(len(items), start+chunk)
		if _, err := s.db.Exec(ctx, `UPDATE prelabel_job_images AS ji
			SET triage_bucket = u.bucket, risk_score = u.score, updated_at = now()
			FROM unnest($1::bigint[], $2::text[], $3::double precision[]) AS u(id, bucket, score)
			WHERE ji.id = u.id AND ji.job_id = $4`,
			ids[start:end], buckets[start:end], scores[start:end], jobID); err != nil {
			return err
		}
	}
	return nil
}
