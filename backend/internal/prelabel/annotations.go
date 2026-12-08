package prelabel

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	xdraw "golang.org/x/image/draw"

	"github.com/icaruszezen/trainmaster/backend/internal/review"
)

type annotationImageRow struct {
	jobImageID      int64
	boxes           []Box
	imageFlags      []ImageFlag
	poseSummary     *VLMPose
	completeSummary *VLMComplete
	vlmRecords      []VLMBoxRecord
}

// ComputeJobFunnel calculates the full industrial pre-annotation conversion funnel
// for a set of target image rows + optional data check & calibration stats.
func ComputeJobFunnel(
	rows []annotationImageRow,
	sourceBoxCount int,
	sourceDetectedImages int,
	dataCheck *DataCheckSummary,
	calib *CalibrationInfo,
) FunnelMetrics {
	f := FunnelMetrics{
		NGTotal: len(rows),
	}
	if dataCheck != nil {
		f.OKTotal = dataCheck.OKTotal
		f.OKUnique = dataCheck.OKUnique
		f.OKDuplicatesRemoved = dataCheck.OKDuplicatesRemoved
	}
	if calib != nil {
		f.OKRecheckFPImages = calib.OKRecheckFPImages
		f.OKRecheckFPBoxes = calib.OKRecheckFPBoxes
		if f.OKUnique == 0 && calib.OKCount > 0 {
			f.OKUnique = calib.OKCount
		}
		if f.OKDuplicatesRemoved == 0 && calib.OKDedupRemoved > 0 {
			f.OKDuplicatesRemoved = calib.OKDedupRemoved
		}
	}

	var curCandidateBoxes, curDetectedImages int
	for _, r := range rows {
		hasKept := false
		hasAny := false
		for _, b := range r.boxes {
			hasAny = true
			curCandidateBoxes++
			if b.Rejected || b.ReviewStatus == ReviewStatusVLMDropped {
				f.VLMDroppedBoxes++
				continue
			}
			hasKept = true
			if b.ReviewStatus == ReviewStatusNeedsReview || b.ReviewStatus == ReviewStatusVLMConflict {
				f.NeedsReviewBoxes++
			}
			f.VLMKeptBoxes++
			if b.MaskPath != "" || b.MaskRLE != nil {
				f.MasksGenerated++
			}
		}
		if hasAny {
			curDetectedImages++
		}
		if hasKept {
			f.ImagesWithLabels++
		}
		if len(r.imageFlags) > 0 {
			f.FlaggedImages++
			for _, fl := range r.imageFlags {
				if fl.Kind == "tilt" {
					f.TiltImages++
				} else if fl.Kind == "incomplete" {
					f.IncompleteImages++
				}
			}
		}
	}

	if sourceBoxCount > 0 {
		f.CandidateBoxes = sourceBoxCount
		f.DetectedImages = sourceDetectedImages
	} else {
		f.CandidateBoxes = curCandidateBoxes
		f.DetectedImages = curDetectedImages
	}
	if f.NGTotal > 0 {
		f.DetectionRate = math.Round(float64(f.DetectedImages)/float64(f.NGTotal)*10000) / 10000
		f.AvgBoxesPerImage = math.Round(float64(f.CandidateBoxes)/float64(f.NGTotal)*100) / 100
	}
	if f.CandidateBoxes > 0 {
		f.VLMPassRate = clampFloat(math.Round(float64(f.VLMKeptBoxes)/float64(f.CandidateBoxes)*10000)/10000, 0, 1)
	}
	return f
}

// snapshotCurrentJobImages creates a new non-destructive AnnotationVersion from the
// current prelabel_job_images rows of jobID and marks it active.
func (s *Service) snapshotCurrentJobImages(
	ctx context.Context,
	jobID int64,
	kind, name string,
	sourceAnnID *int64,
	vlmLabeled bool,
	params map[string]any,
	extraSummary map[string]any,
	generatedReviewID *int64,
) (AnnotationVersion, error) {
	rows, err := s.db.Query(ctx, `SELECT id, boxes, image_flags, pose_summary, complete_summary, vlm_records
		FROM prelabel_job_images WHERE job_id = $1 AND role = 'target' ORDER BY position`, jobID)
	if err != nil {
		return AnnotationVersion{}, err
	}
	var snaps []annotationImageRow
	for rows.Next() {
		var r annotationImageRow
		if scanErr := rows.Scan(&r.jobImageID, &r.boxes, &r.imageFlags, &r.poseSummary, &r.completeSummary, &r.vlmRecords); scanErr != nil {
			rows.Close()
			return AnnotationVersion{}, scanErr
		}
		if r.boxes == nil {
			r.boxes = []Box{}
		}
		if r.imageFlags == nil {
			r.imageFlags = []ImageFlag{}
		}
		if r.vlmRecords == nil {
			r.vlmRecords = []VLMBoxRecord{}
		}
		snaps = append(snaps, r)
	}
	rows.Close()

	return s.persistAnnotationSnapshot(ctx, jobID, kind, name, sourceAnnID, vlmLabeled, params, extraSummary, snaps, generatedReviewID, true)
}

func (s *Service) persistAnnotationSnapshot(
	ctx context.Context,
	jobID int64,
	kind, name string,
	sourceAnnID *int64,
	vlmLabeled bool,
	params map[string]any,
	extraSummary map[string]any,
	snaps []annotationImageRow,
	generatedReviewID *int64,
	activate bool,
) (AnnotationVersion, error) {
	var dataCheck *DataCheckSummary
	var calib *CalibrationInfo
	var dcRaw, calRaw []byte
	_ = s.db.QueryRow(ctx, `SELECT data_check, calibration FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&dcRaw, &calRaw)
	if len(dcRaw) > 2 {
		var dc DataCheckSummary
		if json.Unmarshal(dcRaw, &dc) == nil && (dc.NGTotal > 0 || dc.OKTotal > 0) {
			dataCheck = &dc
		}
	}
	if len(calRaw) > 2 {
		var cal CalibrationInfo
		if json.Unmarshal(calRaw, &cal) == nil && (cal.Threshold > 0 || cal.OKCount > 0) {
			calib = &cal
		}
	}

	// Only use sourceAnnID candidate counts as funnel baseline for VLM relabeling passes
	// (threshold recompute produces a brand-new candidate set, so comparing against sourceAnnID
	// would produce misleading >100% pass rates).
	srcBoxes, srcDetImgs := 0, 0
	if vlmLabeled && sourceAnnID != nil && *sourceAnnID > 0 {
		srows, serr := s.db.Query(ctx, `SELECT boxes FROM prelabel_job_annotation_images WHERE annotation_id = $1`, *sourceAnnID)
		if serr == nil {
			for srows.Next() {
				var bs []Box
				if srows.Scan(&bs) == nil {
					cnt := 0
					for _, b := range bs {
						if !b.Rejected {
							cnt++
						}
					}
					if cnt > 0 {
						srcDetImgs++
						srcBoxes += cnt
					}
				}
			}
			srows.Close()
		}
	}

	funnel := ComputeJobFunnel(snaps, srcBoxes, srcDetImgs, dataCheck, calib)
	labelCounts := map[string]int{}
	for _, r := range snaps {
		for _, b := range r.boxes {
			if b.Rejected {
				continue
			}
			lbl := strings.TrimSpace(b.Label)
			if lbl == "" {
				lbl = "defect"
			}
			labelCounts[lbl]++
		}
	}

	sumMap := map[string]any{
		"vlm_labeled":        vlmLabeled,
		"accepted_boxes":     funnel.VLMKeptBoxes,
		"vlm_dropped":        funnel.VLMDroppedBoxes,
		"needs_review_boxes": funnel.NeedsReviewBoxes,
		"images_with_labels": funnel.ImagesWithLabels,
		"masks_generated":    funnel.MasksGenerated,
		"flagged_images":     funnel.FlaggedImages,
		"label_counts":       labelCounts,
	}
	if sourceAnnID != nil && *sourceAnnID > 0 {
		sumMap["source_ann_id"] = *sourceAnnID
	}
	for k, v := range extraSummary {
		sumMap[k] = v
	}
	if params == nil {
		params = map[string]any{}
	}

	var out AnnotationVersion
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		// Serialize annotation version numbering & active switch on the parent job row.
		var lockedID int64
		if err := tx.QueryRow(ctx, `SELECT id FROM prelabel_jobs WHERE id = $1 FOR UPDATE`, jobID).Scan(&lockedID); err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
			}
			return err
		}
		var nextVer int
		if err := tx.QueryRow(ctx, `SELECT coalesce(max(version_no), 0) + 1 FROM prelabel_job_annotations WHERE job_id = $1`, jobID).Scan(&nextVer); err != nil {
			return err
		}
		cleanName := strings.TrimSpace(name)
		if cleanName == "" {
			switch kind {
			case AnnotationKindThresholdRecompute:
				cleanName = fmt.Sprintf("v%d · 阈值/后处理重算", nextVer)
			case AnnotationKindVLMRelabel:
				cleanName = fmt.Sprintf("v%d · VLM 审核打标签", nextVer)
			default:
				cleanName = fmt.Sprintf("v%d · 初检定位结果", nextVer)
			}
		}
		if activate {
			if _, err := tx.Exec(ctx, `UPDATE prelabel_job_annotations SET is_active = false WHERE job_id = $1 AND is_active`, jobID); err != nil {
				return err
			}
		}
		if err := tx.QueryRow(ctx, `INSERT INTO prelabel_job_annotations (
				job_id, version_no, name, kind, source_ann_id, is_active, vlm_labeled,
				params, summary, funnel, generated_review_id
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
			RETURNING id, created_at`,
			jobID, nextVer, cleanName, kind, sourceAnnID, activate, vlmLabeled,
			params, sumMap, funnel, generatedReviewID).Scan(&out.ID, &out.CreatedAt); err != nil {
			return err
		}

		if len(snaps) > 0 {
			copyRows := make([][]any, len(snaps))
			for i, r := range snaps {
				copyRows[i] = []any{out.ID, r.jobImageID, r.boxes, r.imageFlags, r.poseSummary, r.completeSummary, r.vlmRecords}
			}
			if _, err := tx.CopyFrom(ctx, pgx.Identifier{"prelabel_job_annotation_images"},
				[]string{"annotation_id", "job_image_id", "boxes", "image_flags", "pose_summary", "complete_summary", "vlm_records"},
				pgx.CopyFromRows(copyRows)); err != nil {
				return err
			}
		}

		if activate {
			for _, r := range snaps {
				if _, err := tx.Exec(ctx, `UPDATE prelabel_job_images
					SET boxes = $2, image_flags = $3, pose_summary = $4, complete_summary = $5, vlm_records = $6, updated_at = now()
					WHERE id = $1 AND job_id = $7`,
					r.jobImageID, r.boxes, r.imageFlags, r.poseSummary, r.completeSummary, r.vlmRecords, jobID); err != nil {
					return err
				}
			}
			// Update job active_annotation_id & summary label_counts / funnel.
			var curSummary JobSummary
			_ = tx.QueryRow(ctx, `SELECT summary FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&curSummary)
			curSummary.LabelCounts = labelCounts
			curSummary.VLMLabeled = vlmLabeled
			curSummary.Funnel = &funnel
			if vlmLabeled {
				if vtypes, ok := extraSummary["vlm_types"].([]string); ok && len(vtypes) > 0 {
					curSummary.VLMTypes = vtypes
				}
				if vprompt, ok := extraSummary["vlm_prompt"].(string); ok {
					curSummary.VLMPrompt = vprompt
				}
			} else {
				curSummary.VLMTypes = nil
				curSummary.VLMPrompt = ""
			}
			if _, err := tx.Exec(ctx, `UPDATE prelabel_jobs
				SET active_annotation_id = $2, summary = $3, updated_at = now()
				WHERE id = $1`, jobID, out.ID, curSummary); err != nil {
				return err
			}
		}

		out.JobID = jobID
		out.VersionNo = nextVer
		out.Name = cleanName
		out.Kind = kind
		out.SourceAnnID = sourceAnnID
		out.IsActive = activate
		out.VLMLabeled = vlmLabeled
		out.Params = params
		out.Summary = sumMap
		out.Funnel = &funnel
		out.CreatedAt = out.CreatedAt.UTC()
		return nil
	})
	return out, err
}

// ListJobAnnotations returns all non-destructive annotation versions for a job (newest first).
func (s *Service) ListJobAnnotations(ctx context.Context, jobID int64) ([]AnnotationVersion, error) {
	if _, err := s.GetJob(ctx, jobID); err != nil {
		return nil, err
	}
	rows, err := s.db.Query(ctx, `SELECT a.id, a.job_id, a.version_no, a.name, a.kind, a.source_ann_id,
			a.is_active, a.vlm_labeled, a.params, a.summary, a.funnel, a.generated_review_id, r.name, a.created_at
		FROM prelabel_job_annotations a
		LEFT JOIN reviews r ON r.id = a.generated_review_id
		WHERE a.job_id = $1
		ORDER BY a.version_no DESC`, jobID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []AnnotationVersion{}
	for rows.Next() {
		var a AnnotationVersion
		var revID *int64
		var revName *string
		var funnelRaw []byte
		if err := rows.Scan(&a.ID, &a.JobID, &a.VersionNo, &a.Name, &a.Kind, &a.SourceAnnID,
			&a.IsActive, &a.VLMLabeled, &a.Params, &a.Summary, &funnelRaw, &revID, &revName, &a.CreatedAt); err != nil {
			return nil, err
		}
		if a.Params == nil {
			a.Params = map[string]any{}
		}
		if a.Summary == nil {
			a.Summary = map[string]any{}
		}
		if len(funnelRaw) > 2 {
			var fm FunnelMetrics
			if json.Unmarshal(funnelRaw, &fm) == nil {
				a.Funnel = &fm
			}
		}
		if revID != nil && revName != nil {
			a.GeneratedReview = &ReviewRef{ID: *revID, Name: *revName}
		}
		a.CreatedAt = a.CreatedAt.UTC()
		out = append(out, a)
	}
	return out, rows.Err()
}

// ActivateJobAnnotation switches the job's active annotation version atomically.
func (s *Service) ActivateJobAnnotation(ctx context.Context, jobID, annID int64) (AnnotationVersion, error) {
	if _, err := s.GetJob(ctx, jobID); err != nil {
		return AnnotationVersion{}, err
	}
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var status string
		if err := tx.QueryRow(ctx, `SELECT status FROM prelabel_jobs WHERE id = $1 FOR UPDATE`, jobID).Scan(&status); err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return &Error{Kind: ErrNotFound, Message: "预标注任务不存在"}
			}
			return err
		}
		if status == StatusRunning || status == StatusQueued {
			return &Error{Kind: ErrConflict, Message: "任务正在执行中，请等待完成后再切换标注版本"}
		}

		var vlmLabeled bool
		var funnelRaw, sumRaw []byte
		err := tx.QueryRow(ctx, `SELECT vlm_labeled, funnel, summary FROM prelabel_job_annotations WHERE id = $1 AND job_id = $2`, annID, jobID).Scan(&vlmLabeled, &funnelRaw, &sumRaw)
		if errors.Is(err, pgx.ErrNoRows) {
			return &Error{Kind: ErrNotFound, Message: "标注版本不存在"}
		}
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE prelabel_job_annotations SET is_active = false WHERE job_id = $1 AND is_active`, jobID); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE prelabel_job_annotations SET is_active = true WHERE id = $1 AND job_id = $2`, annID, jobID); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE prelabel_job_images ji
			SET boxes = ai.boxes,
				image_flags = ai.image_flags,
				pose_summary = ai.pose_summary,
				complete_summary = ai.complete_summary,
				vlm_records = ai.vlm_records,
				updated_at = now()
			FROM prelabel_job_annotation_images ai
			WHERE ai.annotation_id = $1 AND ai.job_image_id = ji.id AND ji.job_id = $2`, annID, jobID); err != nil {
			return err
		}

		// Sync job summary.
		var curSummary JobSummary
		_ = tx.QueryRow(ctx, `SELECT summary FROM prelabel_jobs WHERE id = $1`, jobID).Scan(&curSummary)
		curSummary.VLMLabeled = vlmLabeled
		if !vlmLabeled {
			curSummary.VLMTypes = nil
			curSummary.VLMPrompt = ""
		}
		if len(funnelRaw) > 2 {
			var fm FunnelMetrics
			if json.Unmarshal(funnelRaw, &fm) == nil {
				curSummary.Funnel = &fm
			}
		}
		if len(sumRaw) > 2 {
			var sm struct {
				LabelCounts map[string]int `json:"label_counts"`
				VLMTypes    []string       `json:"vlm_types"`
				VLMPrompt   string         `json:"vlm_prompt"`
			}
			if json.Unmarshal(sumRaw, &sm) == nil {
				if sm.LabelCounts != nil {
					curSummary.LabelCounts = sm.LabelCounts
				}
				if vlmLabeled {
					curSummary.VLMTypes = sm.VLMTypes
					curSummary.VLMPrompt = sm.VLMPrompt
				}
			}
		}
		_, err = tx.Exec(ctx, `UPDATE prelabel_jobs SET active_annotation_id = $2, summary = $3, updated_at = now() WHERE id = $1`, jobID, annID, curSummary)
		return err
	})
	if err != nil {
		return AnnotationVersion{}, err
	}
	list, err := s.ListJobAnnotations(ctx, jobID)
	if err != nil {
		return AnnotationVersion{}, err
	}
	for _, a := range list {
		if a.ID == annID {
			return a, nil
		}
	}
	return AnnotationVersion{}, &Error{Kind: ErrNotFound, Message: "标注版本不存在"}
}

// RecomputeJobBoxes performs fast stage-level re-extraction (threshold slider 0..3x,
// heat-core ratio, NMS, containment, box fraction, max_boxes) directly from saved raw
// heatmaps (or filters existing boxes/masks) without re-running anomaly modeling.
func (s *Service) RecomputeJobBoxes(ctx context.Context, jobID int64, in RecomputeBoxesInput) (AnnotationVersion, error) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return AnnotationVersion{}, err
	}
	if j.Status == StatusRunning || j.Status == StatusQueued {
		return AnnotationVersion{}, &Error{Kind: ErrConflict, Message: "任务正在运行中，无法重算候选框"}
	}
	if in.ThresholdOverride == nil && in.Threshold != nil {
		in.ThresholdOverride = in.Threshold
	}

	// Normalize multi-source selection (mask / heat / vis), preserving single box_source compatibility.
	rawSources := in.BoxSources
	if len(rawSources) == 0 && strings.TrimSpace(in.BoxSource) != "" {
		rawSources = []string{in.BoxSource}
	}
	if len(rawSources) == 0 {
		if j.Counts.RawHeatmapCount > 0 {
			rawSources = []string{"heat"}
		} else {
			rawSources = []string{"mask"}
		}
	}
	seenSrc := map[string]bool{}
	boxSources := make([]string, 0, len(rawSources))
	needsRawHeatmap := false
	for _, rs := range rawSources {
		s := strings.ToLower(strings.TrimSpace(rs))
		if s == "" {
			continue
		}
		if s != "heat" && s != "mask" && s != "vis" {
			return AnnotationVersion{}, &Error{Kind: ErrInvalid, Message: "box_source / box_sources 仅支持 mask、heat 或 vis"}
		}
		if !seenSrc[s] {
			seenSrc[s] = true
			boxSources = append(boxSources, s)
			if s == "heat" || s == "vis" {
				needsRawHeatmap = true
			}
		}
	}
	if len(boxSources) == 0 {
		return AnnotationVersion{}, &Error{Kind: ErrInvalid, Message: "请至少选择一种出框来源（mask / heat / vis）"}
	}
	boxSource := boxSources[0]
	combineMode := strings.ToLower(strings.TrimSpace(in.CombineMode))
	if combineMode == "" {
		combineMode = "union"
	}
	if combineMode != "union" && combineMode != "intersection" {
		return AnnotationVersion{}, &Error{Kind: ErrInvalid, Message: "combine_mode 只能是 union 或 intersection"}
	}

	// Determine effective raw threshold.
	baseThr := 0.5
	if j.Calibration != nil && j.Calibration.Threshold > 0 {
		baseThr = j.Calibration.Threshold
	}
	mult := 1.0
	if in.ThresholdMultiplier != nil {
		mult = clampFloat(*in.ThresholdMultiplier, 0.05, 5.0)
	}
	effThr := baseThr * mult
	if in.ThresholdOverride != nil && *in.ThresholdOverride > 0 {
		effThr = *in.ThresholdOverride
		if baseThr > 0 {
			mult = effThr / baseThr
		}
	}

	heatRatio := 0.80
	if in.HeatRatio != nil {
		heatRatio = clampFloat(*in.HeatRatio, 0.01, 1.0)
	}
	minCoreRatio := 0.0
	if in.MinCoreRatio != nil {
		minCoreRatio = clampFloat(*in.MinCoreRatio, 0.0, 0.99)
	}
	visThr := 200
	if in.VisThr != nil {
		visThr = max(0, min(255, *in.VisThr))
	}
	peakWin := 3
	if in.PeakWindow == 5 {
		peakWin = 5
	}
	postOpts := BoxPostprocessOptions{
		MinArea:      120,
		MinBoxFrac:   0.0002,
		MaxBoxFrac:   0.7,
		NMSIoU:       0,
		ContainThr:   0.9,
		MaxBoxes:     8,
		DropRejected: true,
	}
	if in.MinArea != nil && *in.MinArea >= 0 {
		postOpts.MinArea = float64(*in.MinArea)
	}
	if in.MinBoxFrac != nil && *in.MinBoxFrac >= 0 {
		postOpts.MinBoxFrac = *in.MinBoxFrac
	}
	if in.MaxBoxFrac != nil && *in.MaxBoxFrac > 0 {
		postOpts.MaxBoxFrac = *in.MaxBoxFrac
	}
	if in.NMSIoU != nil && *in.NMSIoU >= 0 {
		postOpts.NMSIoU = *in.NMSIoU
	}
	if in.ContainThr != nil && *in.ContainThr >= 0 {
		postOpts.ContainThr = *in.ContainThr
	}
	if in.MaxBoxes != nil && *in.MaxBoxes > 0 {
		postOpts.MaxBoxes = *in.MaxBoxes
	}
	defLabel := strings.TrimSpace(in.DefaultLabel)
	if defLabel == "" {
		defLabel = "defect"
	}

	// Validate and load source boxes (from source_ann_id if specified, else current prelabel_job_images).
	sourceBoxesByID := map[int64][]Box{}
	if in.SourceAnnID != nil && *in.SourceAnnID > 0 {
		var exists bool
		_ = s.db.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM prelabel_job_annotations WHERE id = $1 AND job_id = $2)`, *in.SourceAnnID, jobID).Scan(&exists)
		if !exists {
			return AnnotationVersion{}, &Error{Kind: ErrNotFound, Message: "指定的源标注版本不存在"}
		}
		srows, serr := s.db.Query(ctx, `SELECT job_image_id, boxes FROM prelabel_job_annotation_images WHERE annotation_id = $1`, *in.SourceAnnID)
		if serr != nil {
			return AnnotationVersion{}, serr
		}
		for srows.Next() {
			var jid int64
			var bs []Box
			if srows.Scan(&jid, &bs) == nil {
				sourceBoxesByID[jid] = bs
			}
		}
		srows.Close()
	}

	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, width, height, boxes, raw_heatmap_path, step_outputs
		FROM prelabel_job_images WHERE job_id = $1 AND role = 'target' ORDER BY position`, jobID)
	if err != nil {
		return AnnotationVersion{}, err
	}
	type imgRow struct {
		id             int64
		datasetID      int64
		imageID        int64
		w, h           *int
		boxes          []Box
		rawHeatmapPath string
		stepOutputs    map[string]json.RawMessage
	}
	var imgs []imgRow
	for rows.Next() {
		var r imgRow
		if rows.Scan(&r.id, &r.datasetID, &r.imageID, &r.w, &r.h, &r.boxes, &r.rawHeatmapPath, &r.stepOutputs) == nil {
			imgs = append(imgs, r)
		}
	}
	rows.Close()

	samStepIdx := -1
	for idx := len(j.Pipeline) - 1; idx >= 0; idx-- {
		st := j.Pipeline[idx]
		if !st.Disabled && (st.Model == ModelSAM3 || st.Model == ModelSAM2) {
			samStepIdx = idx
			break
		}
	}

	if needsRawHeatmap && j.Counts.RawHeatmapCount == 0 {
		return AnnotationVersion{}, &Error{Kind: ErrConflict, Message: "当前任务没有保存原始异常热图（raw_heatmaps），请改用 mask 模式对已有候选框做后处理重算"}
	}

	rawDir := filepath.Join(s.jobDir(jobID), "raw_heatmaps")
	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	tsSuffix := time.Now().UnixNano() % 1_000_000
	srcModel := "anomalib"
	if j.Calibration != nil && j.Calibration.Model != "" {
		srcModel = j.Calibration.Model
	}

	snaps := make([]annotationImageRow, 0, len(imgs))
	decodedHeatmaps := 0
	for _, im := range imgs {
		iw, ih := 0, 0
		if im.w != nil {
			iw = *im.w
		}
		if im.h != nil {
			ih = *im.h
		}
		if iw <= 0 || ih <= 0 {
			if rawImg, rerr := s.readDatasetImageBytes(ctx, im.datasetID, im.imageID); rerr == nil {
				if cfg, _, cerr := image.DecodeConfig(bytes.NewReader(rawImg)); cerr == nil && cfg.Width > 0 && cfg.Height > 0 {
					iw, ih = cfg.Width, cfg.Height
				}
			}
		}
		srcBoxes := im.boxes
		if sb, ok := sourceBoxesByID[im.id]; ok {
			srcBoxes = sb
		}

		var rawHM *RawHeatmap
		if needsRawHeatmap && im.rawHeatmapPath != "" {
			if rawBytes, rerr := os.ReadFile(filepath.Join(rawDir, path.Base(im.rawHeatmapPath))); rerr == nil {
				if hm, derr := DecodeRawHeatmap(rawBytes); derr == nil {
					decodedHeatmaps++
					rawHM = &hm
				}
			}
		}

		var newBoxes []Box
		if len(boxSources) == 1 && boxSources[0] == "mask" {
			kept, _ := FilterAndPostprocessBoxes(srcBoxes, iw, ih, postOpts)
			newBoxes = kept
		} else if len(boxSources) == 1 && boxSources[0] == "heat" {
			if rawHM != nil {
				extracted, maskPNGs, eerr := ExtractBoxesFromRawHeatmap(*rawHM, iw, ih, HeatmapExtractOptions{
					Threshold:    effThr,
					PeakWindow:   peakWin,
					HeatRatio:    heatRatio,
					MinCoreRatio: minCoreRatio,
					DefaultLabel: defLabel,
					SourceModel:  srcModel,
					Post:         postOpts,
				})
				if eerr == nil {
					for bi := range extracted {
						if bi < len(maskPNGs) && len(maskPNGs[bi]) > 0 {
							if os.MkdirAll(masksDir, 0o755) == nil {
								fname := fmt.Sprintf("img_%d_rc%d_b%d.png", im.id, tsSuffix, bi)
								if os.WriteFile(filepath.Join(masksDir, fname), maskPNGs[bi], 0o644) == nil {
									extracted[bi].MaskPath = fname
								}
							}
						}
					}
					newBoxes = extracted
				}
			}
		} else {
			// Single "vis" OR multi-source (mask / heat / vis) combined via pixel-level union/intersection!
			if iw <= 0 || ih <= 0 {
				if rawHM != nil {
					iw, ih = rawHM.Width, rawHM.Height
				}
			}
			if iw > 0 && ih > 0 {
				sourceMasks := make([][]uint8, 0, len(boxSources))
				for _, mode := range boxSources {
					switch mode {
					case "mask":
						maskBoxes := srcBoxes
						if (in.SourceAnnID == nil || *in.SourceAnnID <= 0) && samStepIdx >= 0 {
							if sb, ok := extractStepBoxes(im.stepOutputs, samStepIdx); ok {
								maskBoxes = sb
							}
						}
						sourceMasks = append(sourceMasks, UnionBoxesToBinaryMask(maskBoxes, masksDir, iw, ih))
					case "heat":
						if rawHM == nil {
							sourceMasks = append(sourceMasks, make([]uint8, iw*ih))
							continue
						}
						heatBoxes, _, herr := ExtractBoxesFromRawHeatmap(*rawHM, iw, ih, HeatmapExtractOptions{
							Threshold:    effThr,
							PeakWindow:   peakWin,
							HeatRatio:    heatRatio,
							MinCoreRatio: minCoreRatio,
							DefaultLabel: defLabel,
							SourceModel:  "heat",
							Post: BoxPostprocessOptions{
								MinArea:      max(16, postOpts.MinArea/2),
								DropRejected: true,
							},
						})
						if herr == nil && len(heatBoxes) > 0 {
							sourceMasks = append(sourceMasks, UnionBoxesToBinaryMask(heatBoxes, "", iw, ih))
						} else {
							sourceMasks = append(sourceMasks, make([]uint8, iw*ih))
						}
					case "vis":
						if rawHM == nil {
							sourceMasks = append(sourceMasks, make([]uint8, iw*ih))
							continue
						}
						if vm, verr := ExtractVisMaskFromRawHeatmap(*rawHM, iw, ih, visThr); verr == nil {
							sourceMasks = append(sourceMasks, vm)
						} else {
							sourceMasks = append(sourceMasks, make([]uint8, iw*ih))
						}
					}
				}
				combined := CombineBinaryMasks(sourceMasks, iw, ih, combineMode)
				rawCands, candPNGs := ExtractBoxesFromBinaryMask(
					combined,
					iw,
					ih,
					rawHM,
					effThr,
					max(16, int(postOpts.MinArea)),
					defLabel,
					srcModel,
					boxSources,
					srcBoxes,
				)
				keptIdx, _ := filterAndPostprocessIndexed(rawCands, iw, ih, postOpts)
				extracted := make([]Box, 0, len(keptIdx))
				for bi, origI := range keptIdx {
					kb := rawCands[origI]
					if origI < len(candPNGs) && len(candPNGs[origI]) > 0 {
						if os.MkdirAll(masksDir, 0o755) == nil {
							fname := fmt.Sprintf("img_%d_rc%d_b%d.png", im.id, tsSuffix, bi)
							if os.WriteFile(filepath.Join(masksDir, fname), candPNGs[origI], 0o644) == nil {
								kb.MaskPath = fname
							}
						}
					}
					extracted = append(extracted, kb)
				}
				newBoxes = extracted
			}
		}
		if newBoxes == nil {
			newBoxes = []Box{}
		}
		snaps = append(snaps, annotationImageRow{
			jobImageID: im.id,
			boxes:      newBoxes,
			imageFlags: []ImageFlag{},
			vlmRecords: []VLMBoxRecord{},
		})
	}

	if needsRawHeatmap && len(imgs) > 0 && decodedHeatmaps == 0 {
		return AnnotationVersion{}, &Error{Kind: ErrConflict, Message: "无法读取或解码原始异常热图文件，请改用 mask 模式对已有候选框做后处理重算"}
	}

	params := map[string]any{
		"box_source":           boxSource,
		"box_sources":          boxSources,
		"combine_mode":         combineMode,
		"threshold":            math.Round(effThr*10000) / 10000,
		"threshold_multiplier": math.Round(mult*100) / 100,
		"heat_ratio":           heatRatio,
		"min_core_ratio":       minCoreRatio,
		"vis_thr":              visThr,
		"peak_window":          peakWin,
		"nms_iou":              postOpts.NMSIoU,
		"contain_thr":          postOpts.ContainThr,
		"min_box_frac":         postOpts.MinBoxFrac,
		"max_box_frac":         postOpts.MaxBoxFrac,
		"min_area":             postOpts.MinArea,
		"max_boxes":            postOpts.MaxBoxes,
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		if len(boxSources) > 1 {
			opLabel := "并集"
			if combineMode == "intersection" {
				opLabel = "交集"
			}
			name = fmt.Sprintf("多源融合（%s %s · %.2f×）", strings.Join(boxSources, "+"), opLabel, mult)
		} else if boxSource == "heat" {
			name = fmt.Sprintf("阈值 %.2f×（%s=%.3g）热核重算", mult, "T", effThr)
		} else if boxSource == "vis" {
			name = fmt.Sprintf("整图阈值重算（vis_thr=%d）", visThr)
		} else {
			name = fmt.Sprintf("后处理重算（NMS=%.2f / 包含=%.2f）", postOpts.NMSIoU, postOpts.ContainThr)
		}
	}
	return s.persistAnnotationSnapshot(ctx, jobID, AnnotationKindThresholdRecompute, name, in.SourceAnnID, false, params, map[string]any{
		"recomputed_threshold": effThr,
		"threshold_multiplier": mult,
		"box_sources":          boxSources,
		"combine_mode":         combineMode,
	}, snaps, nil, true)
}

// StartJobVLMRelabel asynchronously runs strict 3-image VLM review on a source annotation
// snapshot without re-running anomaly detection or SAM segmentation, saving a brand new
// non-destructive AnnotationVersion and activating it upon completion.
func (s *Service) StartJobVLMRelabel(ctx context.Context, jobID int64, in VLMRelabelInput) (Job, error) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return Job{}, err
	}
	if j.Status == StatusRunning || j.Status == StatusQueued {
		return Job{}, &Error{Kind: ErrConflict, Message: "当前任务正在执行中，请勿重复提交 VLM 审核"}
	}

	// Resolve primary & optional cloud VLM config upfront so bad credentials fail fast.
	primaryParams := map[string]any{}
	if in.PresetID != nil && *in.PresetID > 0 {
		primaryParams["preset_id"] = *in.PresetID
	}
	if in.Votes > 0 {
		primaryParams["votes"] = in.Votes
	}
	primaryCfg, err := s.resolveVLMConfig(ctx, primaryParams)
	if err != nil {
		return Job{}, err
	}
	var cloudCfg *VLMRuntimeConfig
	cloudMode := strings.ToLower(strings.TrimSpace(in.CloudMode))
	if cloudMode == "" {
		cloudMode = "off"
	}
	if cloudMode != "off" && cloudMode != "low" && cloudMode != "all" {
		return Job{}, &Error{Kind: ErrInvalid, Message: "cloud_mode 只能是 off、low 或 all"}
	}
	if in.CloudPresetID != nil && *in.CloudPresetID > 0 {
		cc, cerr := s.resolveVLMConfig(ctx, map[string]any{"preset_id": *in.CloudPresetID})
		if cerr != nil {
			return Job{}, &Error{Kind: ErrInvalid, Message: "云端兜底 VLM 预设无效：" + cerr.Error()}
		}
		cloudCfg = &cc
	} else if cloudMode == "all" {
		return Job{}, &Error{Kind: ErrInvalid, Message: "cloud_mode=all 时必须指定云端 VLM 预设"}
	}

	// Resolve source annotation snapshot: explicit -> latest non-VLM -> active -> snapshot v1.
	var sourceAnnID *int64
	if in.SourceAnnID != nil && *in.SourceAnnID > 0 {
		var exists bool
		_ = s.db.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM prelabel_job_annotations WHERE id = $1 AND job_id = $2)`, *in.SourceAnnID, jobID).Scan(&exists)
		if !exists {
			return Job{}, &Error{Kind: ErrNotFound, Message: "指定的源标注版本不存在"}
		}
		id := *in.SourceAnnID
		sourceAnnID = &id
	} else {
		var nonVLMID int64
		if s.db.QueryRow(ctx, `SELECT id FROM prelabel_job_annotations WHERE job_id = $1 AND NOT vlm_labeled ORDER BY version_no DESC LIMIT 1`, jobID).Scan(&nonVLMID) == nil && nonVLMID > 0 {
			sourceAnnID = &nonVLMID
		} else if j.ActiveAnnotationID != nil && *j.ActiveAnnotationID > 0 {
			id := *j.ActiveAnnotationID
			sourceAnnID = &id
		} else {
			// Ensure existing job boxes are snapshotted as v1 before non-destructive VLM relabeling.
			if baseAnn, serr := s.snapshotCurrentJobImages(ctx, jobID, AnnotationKindInitial, "v1 · 初检定位结果", nil, false, nil, nil, j.GeneratedReviewIDPtr()); serr == nil {
				id := baseAnn.ID
				sourceAnnID = &id
			}
		}
	}

	// Resolve closed defect type table: explicit input -> project classes -> default 8 types.
	types := in.Types
	if len(types) == 0 && j.Project != nil && s.projects != nil {
		if cl, cerr := s.projects.ListClasses(ctx, j.Project.ID); cerr == nil && len(cl.Classes) > 0 {
			for _, c := range cl.Classes {
				types = append(types, c.Name)
			}
		}
	}
	closedTypes := ResolveDefectTypes(types)

	objCtx := strings.TrimSpace(in.ObjectContext)
	if objCtx == "" {
		objCtx = strings.TrimSpace(in.Prompt)
	}
	votes := in.Votes
	if votes <= 0 {
		votes = 1
	}
	workers := in.Workers
	if workers <= 0 {
		workers = 4
	}
	if workers > 16 {
		workers = 16
	}
	disableThinking := true
	if in.DisableThinking != nil {
		disableThinking = *in.DisableThinking
	}
	cloudConfThr := 0.70
	if in.CloudConfThreshold != nil && *in.CloudConfThreshold > 0 {
		cloudConfThr = clampFloat(*in.CloudConfThreshold, 0.1, 0.99)
	}

	// Atomically mark job running for VLM relabel pass, guarding against concurrent starts.
	tag, err := s.db.Exec(ctx, `UPDATE prelabel_jobs
		SET status = 'running', stage = 'vlm_relabeling', progress_done = 0,
			progress_total = (SELECT count(*) FROM prelabel_job_images WHERE job_id = $1 AND role = 'target'),
			error = '', error_detail = '', updated_at = now()
		WHERE id = $1 AND status NOT IN ('queued', 'running')`, jobID)
	if err != nil {
		return Job{}, err
	}
	if tag.RowsAffected() == 0 {
		return Job{}, &Error{Kind: ErrConflict, Message: "当前任务正在执行中，请勿重复提交 VLM 审核"}
	}

	reviewProtocol := strings.ToLower(strings.TrimSpace(in.ReviewProtocol))
	if reviewProtocol == "" {
		reviewProtocol = ReviewProtocolStrict3Img
	}
	if reviewProtocol != ReviewProtocolStrict3Img && reviewProtocol != ReviewProtocolContext3Img {
		return Job{}, &Error{Kind: ErrInvalid, Message: "review_protocol 只能是 strict_3img 或 context_3img"}
	}
	cropExpand := defaultCropExpand
	if in.CropExpand != nil && *in.CropExpand > 0 {
		cropExpand = *in.CropExpand
	}
	minCropPx := defaultMinCropPx
	if in.MinCropPx != nil && *in.MinCropPx > 0 {
		minCropPx = *in.MinCropPx
	}
	keepRejected := in.DropRejected != nil && !*in.DropRejected
	preserveLabel := in.PreserveLabels != nil && *in.PreserveLabels

	opts := StrictVLMOptions{
		Primary:            primaryCfg,
		Cloud:              cloudCfg,
		CloudMode:          cloudMode,
		CloudConfThreshold: cloudConfThr,
		ReviewProtocol:     reviewProtocol,
		CropExpand:         cropExpand,
		MinCropPx:          minCropPx,
		KeepRejected:       keepRejected,
		PreserveLabel:      preserveLabel,
		FixedLabel:         strings.TrimSpace(in.FixedLabel),
		Types:              closedTypes,
		ObjectContext:      objCtx,
		Votes:              votes,
		DisableThinking:    disableThinking,
		MaxTokens:          600,
	}
	versionName := strings.TrimSpace(in.Name)

	s.launchJobRunner(jobID, func(runCtx context.Context, release func()) {
		s.runStandaloneVLMRelabel(runCtx, jobID, sourceAnnID, versionName, opts, workers, release)
	})

	return s.GetJob(ctx, jobID)
}

func (j Job) GeneratedReviewIDPtr() *int64 {
	if j.GeneratedReview == nil {
		return nil
	}
	id := j.GeneratedReview.ID
	return &id
}

type okRefCandidate struct {
	jobImgID    int64
	datasetID   int64
	imageID     int64
	fileName    string
	domainGroup string
	img         image.Image
	desc        []float64
}

func (s *Service) readOKSampleBytes(ctx context.Context, jobID, jobImgID, datasetID, imageID int64, okSrcStep *int) ([]byte, error) {
	if okSrcStep != nil && *okSrcStep >= 0 && jobImgID > 0 {
		p := filepath.Join(s.jobDir(jobID), "step_ok_images", stepOKImageFileName(*okSrcStep, jobImgID))
		if raw, err := os.ReadFile(p); err == nil && len(raw) > 0 {
			return raw, nil
		}
		// Pseudo-OK references are target images whose OpenCV ROI outputs live in step_images/.
		pTarget := filepath.Join(s.jobDir(jobID), "step_images", stepOutputImageFileName(*okSrcStep, jobImgID))
		if raw, err := os.ReadFile(pTarget); err == nil && len(raw) > 0 {
			return raw, nil
		}
	}
	return s.readDatasetImageBytes(ctx, datasetID, imageID)
}

func (s *Service) loadOKRefPool(ctx context.Context, jobID int64, okSrcStep *int) []okRefCandidate {
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, file_name, domain_group
		FROM prelabel_job_images
		WHERE job_id = $1 AND role <> 'target'
		ORDER BY CASE WHEN role = 'ok_reference' THEN 0 ELSE 1 END, position
		LIMIT 120`, jobID)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var pool []okRefCandidate
	for rows.Next() {
		var c okRefCandidate
		if rows.Scan(&c.jobImgID, &c.datasetID, &c.imageID, &c.fileName, &c.domainGroup) != nil {
			continue
		}
		raw, rerr := s.readOKSampleBytes(ctx, jobID, c.jobImgID, c.datasetID, c.imageID, okSrcStep)
		if rerr != nil {
			continue
		}
		img, derr := decodeImageBytes(raw)
		if derr != nil {
			continue
		}
		// Immediately downscale pooled OK images to vlmFullMaxSide to avoid gigabyte RAM spikes on 4K images.
		scaled := resizeProportionalRGBA(img, vlmFullMaxSide)
		c.img = scaled
		c.desc = ComputeCompactVisualDescriptor(scaled)
		pool = append(pool, c)
	}
	return pool
}

// selectPseudoOKRefCandidates returns up to 256 clean 0-box target image references
// (at most 10 per domain_group, ensuring >= 4 refs/domain even across 64-cluster datasets),
// excluding failed and pure-black rows and ranking by lowest non-skipped
// anomaly max_score (preferring truly 0-box images over rejected-only ones, then falling
// back to risk_score ASC, position ASC).
func (s *Service) selectPseudoOKRefCandidates(ctx context.Context, jobID int64) ([]okRefCandidate, error) {
	rows, err := s.db.Query(ctx, `WITH candidates AS (
			SELECT ji.id, ji.dataset_id, ji.image_id, ji.file_name, ji.domain_group,
				ji.risk_score, ji.position,
				CASE WHEN jsonb_typeof(ji.boxes) = 'array' AND jsonb_array_length(ji.boxes) > 0
					THEN true
					ELSE false
				END AS has_any_box,
				(
					SELECT max((e.value->>'max_score')::double precision)
					FROM jsonb_each(coalesce(ji.step_outputs, '{}'::jsonb)) AS e(key, value)
					WHERE jsonb_typeof(e.value) = 'object'
						AND e.value->>'model' IN ('dinov2', 'anomalib', 'musc')
						AND e.value->'skipped' IS DISTINCT FROM 'true'::jsonb
						AND jsonb_typeof(e.value->'max_score') = 'number'
				) AS anomaly_score
			FROM prelabel_job_images ji
			WHERE ji.job_id = $1
				AND ji.role = 'target'
				AND ji.status <> 'failed'
				AND NOT EXISTS (
					SELECT 1
					FROM jsonb_each(coalesce(ji.step_outputs, '{}'::jsonb)) AS se(key, val)
					WHERE jsonb_typeof(se.val) = 'object'
						AND se.val->'scalars'->'is_black_frame' = 'true'::jsonb
				)
				AND NOT EXISTS (
					SELECT 1
					FROM jsonb_array_elements(
						CASE WHEN jsonb_typeof(ji.boxes) = 'array' THEN ji.boxes ELSE '[]'::jsonb END
					) b
					WHERE b->'rejected' IS DISTINCT FROM 'true'::jsonb
				)
		),
		ranked AS (
			SELECT id, dataset_id, image_id, file_name, domain_group,
				row_number() OVER (
					PARTITION BY domain_group
					ORDER BY anomaly_score ASC NULLS LAST, has_any_box ASC, risk_score ASC, position ASC
				) AS rn
			FROM candidates
		)
		SELECT id, dataset_id, image_id, file_name, domain_group
		FROM ranked
		WHERE rn <= 10
		ORDER BY rn, domain_group
		LIMIT 256`, jobID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []okRefCandidate
	for rows.Next() {
		var c okRefCandidate
		if err := rows.Scan(&c.jobImgID, &c.datasetID, &c.imageID, &c.fileName, &c.domainGroup); err != nil {
			continue
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

// loadPseudoOKRefPool builds a compact same-domain pseudo-OK reference pool from clean 0-box
// target images (up to 10 per domain_group, max 256 total distributed fairly across domains)
// when no explicit OK dataset is provided. Failed and pure-black rows are excluded and candidates are ranked
// within each domain_group by lowest non-skipped anomaly max_score (falling back to risk_score,
// position when no anomaly step has run yet).
func (s *Service) loadPseudoOKRefPool(ctx context.Context, jobID int64, okSrcStep *int) []okRefCandidate {
	candidates, err := s.selectPseudoOKRefCandidates(ctx, jobID)
	if err != nil || len(candidates) == 0 {
		return nil
	}
	pool := make([]okRefCandidate, 0, len(candidates))
	for _, c := range candidates {
		var raw []byte
		var rerr error
		if okSrcStep != nil && *okSrcStep >= 0 && c.jobImgID > 0 {
			p := filepath.Join(s.jobDir(jobID), "step_images", stepOutputImageFileName(*okSrcStep, c.jobImgID))
			if b, err := os.ReadFile(p); err == nil && len(b) > 0 {
				raw = b
			}
		}
		if len(raw) == 0 {
			raw, rerr = s.readDatasetImageBytes(ctx, c.datasetID, c.imageID)
		}
		if rerr != nil || len(raw) == 0 {
			continue
		}
		img, derr := decodeImageBytes(raw)
		if derr != nil {
			continue
		}
		scaled := resizeProportionalRGBA(img, vlmFullMaxSide)
		c.img = scaled
		c.desc = ComputeCompactVisualDescriptor(scaled)
		pool = append(pool, c)
	}
	return pool
}

func (s *Service) resolveNearestOKForTarget(
	ctx context.Context,
	jobID int64,
	okSrcStep *int,
	pool []okRefCandidate,
	targetImg image.Image,
	preferredOKDatasetID, preferredOKImageID *int64,
) (image.Image, string, *int64, *int64, *float64) {
	return s.resolveNearestOKForTargetInDomain(ctx, jobID, okSrcStep, pool, targetImg, preferredOKDatasetID, preferredOKImageID, "", 0, 0)
}

func isSameDatasetImage(dsA, imgA, dsB, imgB int64) bool {
	if imgA <= 0 || imgB <= 0 || imgA != imgB {
		return false
	}
	if dsA > 0 && dsB > 0 {
		return dsA == dsB
	}
	return true
}

func (s *Service) resolveNearestOKForTargetInDomain(
	ctx context.Context,
	jobID int64,
	okSrcStep *int,
	pool []okRefCandidate,
	targetImg image.Image,
	preferredOKDatasetID, preferredOKImageID *int64,
	domainGroup string,
	targetDatasetID, targetImageID int64,
) (image.Image, string, *int64, *int64, *float64) {
	// Never allow a target image to serve as its own OK reference (self-comparison poisons VLM).
	if preferredOKImageID != nil && *preferredOKImageID > 0 {
		var prefDS int64
		if preferredOKDatasetID != nil {
			prefDS = *preferredOKDatasetID
		}
		if isSameDatasetImage(prefDS, *preferredOKImageID, targetDatasetID, targetImageID) {
			preferredOKImageID = nil
			preferredOKDatasetID = nil
		}
	}
	if preferredOKImageID != nil && *preferredOKImageID > 0 {
		for i := range pool {
			if pool[i].imageID == *preferredOKImageID &&
				(preferredOKDatasetID == nil || *preferredOKDatasetID <= 0 || pool[i].datasetID == *preferredOKDatasetID) &&
				!isSameDatasetImage(pool[i].datasetID, pool[i].imageID, targetDatasetID, targetImageID) {
				did, iid := pool[i].datasetID, pool[i].imageID
				return pool[i].img, pool[i].fileName, &did, &iid, nil
			}
		}
		// Preferred OK image exceeded the 120-image pool cap; load it on demand so DINOv2 match is honored.
		if preferredOKDatasetID != nil && *preferredOKDatasetID > 0 {
			var jobImgID int64
			var fname string
			_ = s.db.QueryRow(ctx, `SELECT id, file_name FROM prelabel_job_images
				WHERE job_id = $1 AND dataset_id = $2 AND image_id = $3 LIMIT 1`,
				jobID, *preferredOKDatasetID, *preferredOKImageID).Scan(&jobImgID, &fname)
			if raw, err := s.readOKSampleBytes(ctx, jobID, jobImgID, *preferredOKDatasetID, *preferredOKImageID, okSrcStep); err == nil {
				if img, derr := decodeImageBytes(raw); derr == nil {
					did, iid := *preferredOKDatasetID, *preferredOKImageID
					return resizeProportionalRGBA(img, vlmFullMaxSide), fname, &did, &iid, nil
				}
			}
		}
	}
	filteredPool := pool
	if targetImageID > 0 && len(pool) > 0 {
		filteredPool = make([]okRefCandidate, 0, len(pool))
		for _, c := range pool {
			if !isSameDatasetImage(c.datasetID, c.imageID, targetDatasetID, targetImageID) {
				filteredPool = append(filteredPool, c)
			}
		}
	}
	if dg := strings.TrimSpace(domainGroup); dg != "" && len(filteredPool) > 0 {
		sameDomain := make([]okRefCandidate, 0, len(filteredPool))
		for _, c := range filteredPool {
			if c.domainGroup == dg {
				sameDomain = append(sameDomain, c)
			}
		}
		if len(sameDomain) > 0 {
			return pickNearestOKFromPool(sameDomain, targetImg, preferredOKImageID)
		}
	}
	return pickNearestOKFromPool(filteredPool, targetImg, preferredOKImageID)
}

func pickNearestOKFromPool(pool []okRefCandidate, targetImg image.Image, preferredOKImageID *int64) (image.Image, string, *int64, *int64, *float64) {
	if len(pool) == 0 {
		return nil, "", nil, nil, nil
	}
	if preferredOKImageID != nil && *preferredOKImageID > 0 {
		for i := range pool {
			if pool[i].imageID == *preferredOKImageID {
				did, iid := pool[i].datasetID, pool[i].imageID
				return pool[i].img, pool[i].fileName, &did, &iid, nil
			}
		}
	}
	if len(pool) == 1 {
		did, iid := pool[0].datasetID, pool[0].imageID
		sc := 1.0
		return pool[0].img, pool[0].fileName, &did, &iid, &sc
	}
	targetDesc := ComputeCompactVisualDescriptor(targetImg)
	bestIdx := 0
	bestSim := -2.0
	for i := range pool {
		sim := cosineSimFloat64(targetDesc, pool[i].desc)
		if sim > bestSim {
			bestSim = sim
			bestIdx = i
		}
	}
	did, iid := pool[bestIdx].datasetID, pool[bestIdx].imageID
	sc := math.Round(bestSim*10000) / 10000
	return pool[bestIdx].img, pool[bestIdx].fileName, &did, &iid, &sc
}

func (s *Service) runStandaloneVLMRelabel(
	ctx context.Context,
	jobID int64,
	sourceAnnID *int64,
	versionName string,
	opts StrictVLMOptions,
	workers int,
	release func(),
) {
	defer release()

	// Load OK reference pool once for nearest-OK selection (falling back to same-domain pseudo-OKs for context_3img).
	okPool := s.loadOKRefPool(ctx, jobID, nil)
	if len(okPool) == 0 && opts.ReviewProtocol == ReviewProtocolContext3Img {
		okPool = s.loadPseudoOKRefPool(ctx, jobID, nil)
	}

	type targetRow struct {
		id                 int64
		datasetID          int64
		imageID            int64
		fileName           string
		domainGroup        string
		nearestOKImageID   *int64
		nearestOKDatasetID *int64
		boxes              []Box
	}
	var targets []targetRow
	var rows pgx.Rows
	var err error
	if sourceAnnID != nil && *sourceAnnID > 0 {
		rows, err = s.db.Query(ctx, `SELECT ji.id, ji.dataset_id, ji.image_id, ji.file_name, ji.domain_group,
				ji.nearest_ok_image_id, ji.nearest_ok_dataset_id, coalesce(ai.boxes, ji.boxes)
			FROM prelabel_job_images ji
			LEFT JOIN prelabel_job_annotation_images ai ON ai.annotation_id = $2 AND ai.job_image_id = ji.id
			WHERE ji.job_id = $1 AND ji.role = 'target'
			ORDER BY ji.position`, jobID, *sourceAnnID)
	} else {
		rows, err = s.db.Query(ctx, `SELECT id, dataset_id, image_id, file_name, domain_group,
				nearest_ok_image_id, nearest_ok_dataset_id, boxes
			FROM prelabel_job_images
			WHERE job_id = $1 AND role = 'target'
			ORDER BY position`, jobID)
	}
	if err != nil {
		s.failJob(jobID, "读取待 VLM 审核图片失败："+err.Error(), "")
		return
	}
	for rows.Next() {
		var r targetRow
		if rows.Scan(&r.id, &r.datasetID, &r.imageID, &r.fileName, &r.domainGroup, &r.nearestOKImageID, &r.nearestOKDatasetID, &r.boxes) == nil {
			targets = append(targets, r)
		}
	}
	rows.Close()

	panelsDir := filepath.Join(s.jobDir(jobID), "review_panels")
	_ = os.MkdirAll(panelsDir, 0o755)
	runTag := time.Now().UnixNano() % 1_000_000

	snaps := make([]annotationImageRow, len(targets))
	type indexedTarget struct {
		idx int
		row targetRow
	}
	workCh := make(chan indexedTarget)
	var (
		wg        sync.WaitGroup
		mu        sync.Mutex
		doneCount int
	)

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for item := range workCh {
				if ctx.Err() != nil {
					return
				}
				tr := item.row
				// Filter only active candidate boxes from source snapshot (do not re-audit already dropped boxes if source was labeled).
				srcBoxes := make([]Box, 0, len(tr.boxes))
				for _, b := range tr.boxes {
					if !b.Rejected {
						srcBoxes = append(srcBoxes, b)
					}
				}
				if len(srcBoxes) == 0 {
					snaps[item.idx] = annotationImageRow{
						jobImageID: tr.id,
						boxes:      []Box{},
						imageFlags: []ImageFlag{},
						vlmRecords: []VLMBoxRecord{},
					}
					mu.Lock()
					doneCount++
					cur := doneCount
					mu.Unlock()
					s.updateJobProgress(jobID, cur)
					continue
				}

				imgBytes, rerr := s.readDatasetImageBytes(ctx, tr.datasetID, tr.imageID)
				var targetImg image.Image
				if rerr == nil {
					targetImg, rerr = decodeImageBytes(imgBytes)
				}
				if rerr != nil {
					// Preserve boxes as needs_review if image read failed.
					kept := make([]Box, len(srcBoxes))
					copy(kept, srcBoxes)
					for bi := range kept {
						kept[bi].ReviewStatus = ReviewStatusNeedsReview
					}
					snaps[item.idx] = annotationImageRow{
						jobImageID: tr.id,
						boxes:      kept,
						imageFlags: []ImageFlag{},
						vlmRecords: []VLMBoxRecord{},
					}
					mu.Lock()
					doneCount++
					cur := doneCount
					mu.Unlock()
					s.updateJobProgress(jobID, cur)
					continue
				}

				refImg, refFile, matchedDID, matchedIID, matchedScore := s.resolveNearestOKForTargetInDomain(ctx, jobID, nil, okPool, targetImg, tr.nearestOKDatasetID, tr.nearestOKImageID, tr.domainGroup, tr.datasetID, tr.imageID)
				if tr.nearestOKImageID == nil && matchedIID != nil {
					_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_images SET nearest_ok_dataset_id = $2, nearest_ok_image_id = $3, nearest_ok_score = $4 WHERE id = $1`,
						tr.id, matchedDID, matchedIID, matchedScore)
				}

				outBoxes := make([]Box, 0, len(srcBoxes))
				records := make([]VLMBoxRecord, 0, len(srcBoxes))

				for bi, b := range srcBoxes {
					if ctx.Err() != nil {
						return
					}
					boxNo := bi + 1
					verdict, rec, panelJPG := s.reviewBoxStrict3Image(ctx, opts, targetImg, refImg, refFile, b, boxNo)
					if len(panelJPG) > 0 {
						fname := fmt.Sprintf("img_%d_v%d_b%d.jpg", tr.id, runTag, boxNo)
						if os.WriteFile(filepath.Join(panelsDir, fname), panelJPG, 0o644) == nil {
							rec.Panel = fname
							verdict.Panel = fname
						}
					}
					records = append(records, rec)

					nb, _, _, _ := applyStrictVLMVerdict(b, verdict, opts)
					outBoxes = append(outBoxes, nb)
				}

				flags, poseSum, compSum := AggregateImageFlags(records)
				snaps[item.idx] = annotationImageRow{
					jobImageID:      tr.id,
					boxes:           outBoxes,
					imageFlags:      flags,
					poseSummary:     poseSum,
					completeSummary: compSum,
					vlmRecords:      records,
				}
				mu.Lock()
				doneCount++
				cur := doneCount
				mu.Unlock()
				s.updateJobProgress(jobID, cur)
			}
		}()
	}

sendLoop:
	for idx, tr := range targets {
		select {
		case <-ctx.Done():
			break sendLoop
		case workCh <- indexedTarget{idx: idx, row: tr}:
		}
	}
	close(workCh)
	wg.Wait()

	if ctx.Err() != nil {
		return
	}

	proto := opts.ReviewProtocol
	if proto == "" {
		proto = ReviewProtocolStrict3Img
	}
	params := map[string]any{
		"review_protocol":      proto,
		"crop_expand":          opts.CropExpand,
		"min_crop_px":          opts.MinCropPx,
		"drop_rejected":        !opts.KeepRejected,
		"preserve_labels":      opts.PreserveLabel,
		"fixed_label":          opts.FixedLabel,
		"types":                opts.Types,
		"object_context":       opts.ObjectContext,
		"votes":                opts.Votes,
		"cloud_mode":           opts.CloudMode,
		"cloud_conf_threshold": opts.CloudConfThreshold,
		"disable_thinking":     opts.DisableThinking,
		"model":                opts.Primary.Model,
	}
	if opts.Primary.PresetID > 0 {
		params["preset_id"] = opts.Primary.PresetID
	}
	if opts.Cloud != nil && opts.Cloud.PresetID > 0 {
		params["cloud_preset_id"] = opts.Cloud.PresetID
	}

	_, serr := s.persistAnnotationSnapshot(context.Background(), jobID, AnnotationKindVLMRelabel, versionName, sourceAnnID, true, params, map[string]any{
		"vlm_types":  opts.Types,
		"vlm_prompt": opts.ObjectContext,
	}, snaps, nil, true)
	if serr != nil {
		s.failJob(jobID, "保存 VLM 标注新版本失败："+serr.Error(), "")
		return
	}
	if jobNow, gerr := s.GetJob(context.Background(), jobID); gerr == nil {
		_ = s.computeTriageForJob(context.Background(), jobID, jobNow.Pipeline)
	}

	_, _ = s.db.Exec(context.Background(), `UPDATE prelabel_jobs
		SET status = 'succeeded', stage = 'completed', progress_done = progress_total,
			finished_at = now(), updated_at = now()
		WHERE id = $1 AND status = 'running'`, jobID)
}

// SyncJobReviewFromAnnotation creates a ready human review task from a chosen (or active)
// annotation snapshot, carrying full AI metadata including red image flags and VLM review panels.
func (s *Service) SyncJobReviewFromAnnotation(ctx context.Context, jobID int64, in SyncReviewInput) (ReviewRef, error) {
	if s.reviews == nil {
		return ReviewRef{}, &Error{Kind: ErrConflict, Message: "审图服务不可用"}
	}
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return ReviewRef{}, err
	}
	if j.Status == StatusRunning || j.Status == StatusQueued {
		return ReviewRef{}, &Error{Kind: ErrConflict, Message: "任务正在执行中，请完成后再同步审图任务"}
	}

	annID := j.ActiveAnnotationID
	if in.AnnotationID != nil && *in.AnnotationID > 0 {
		var exists bool
		_ = s.db.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM prelabel_job_annotations WHERE id = $1 AND job_id = $2)`, *in.AnnotationID, jobID).Scan(&exists)
		if !exists {
			return ReviewRef{}, &Error{Kind: ErrNotFound, Message: "指定的标注版本不存在"}
		}
		annID = in.AnnotationID
	}

	var rows pgx.Rows
	if annID != nil && *annID > 0 {
		rows, err = s.db.Query(ctx, `SELECT ji.id, ji.dataset_id, ji.image_id, ji.rel_path, ji.status, ji.error,
				coalesce(ai.boxes, ji.boxes), ji.step_outputs, ji.image_verdict, ji.heatmap_path,
				coalesce(ai.image_flags, ji.image_flags), coalesce(ai.pose_summary, ji.pose_summary),
				coalesce(ai.complete_summary, ji.complete_summary), coalesce(ai.vlm_records, ji.vlm_records),
				ji.domain_group, ji.triage_bucket, ji.risk_score
			FROM prelabel_job_images ji
			LEFT JOIN prelabel_job_annotation_images ai ON ai.annotation_id = $2 AND ai.job_image_id = ji.id
			WHERE ji.job_id = $1 AND ji.role = 'target'
			ORDER BY ji.position`, jobID, *annID)
	} else {
		rows, err = s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, status, error,
				boxes, step_outputs, image_verdict, heatmap_path,
				image_flags, pose_summary, complete_summary, vlm_records,
				domain_group, triage_bucket, risk_score
			FROM prelabel_job_images
			WHERE job_id = $1 AND role = 'target'
			ORDER BY position`, jobID)
	}
	if err != nil {
		return ReviewRef{}, err
	}
	defer rows.Close()

	reviewImages, labelCounts, err := s.collectReviewImages(j.ID, rows)
	if err != nil {
		return ReviewRef{}, err
	}
	if len(reviewImages) == 0 {
		return ReviewRef{}, &Error{Kind: ErrConflict, Message: "当前任务没有待审图的目标图片"}
	}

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

	reviewName := strings.TrimSpace(in.Name)
	if reviewName == "" {
		if annID != nil && *annID > 0 {
			var verNo int
			var annName string
			if s.db.QueryRow(ctx, `SELECT version_no, name FROM prelabel_job_annotations WHERE id = $1 AND job_id = $2`, *annID, jobID).Scan(&verNo, &annName) == nil {
				reviewName = fmt.Sprintf("%s · v%d 审图", j.Name, verNo)
			}
		}
		if reviewName == "" {
			reviewName = j.Name + " · 审图"
		}
	}

	rev, err := s.reviews.CreateFromPrelabel(ctx, review.CreatePrelabelReviewInput{
		PrelabelJobID: j.ID,
		Name:          reviewName,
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
	if err != nil {
		return ReviewRef{}, err
	}

	_, _ = s.db.Exec(ctx, `UPDATE prelabel_jobs SET generated_review_id = $2, updated_at = now() WHERE id = $1`, jobID, rev.ID)
	if annID != nil && *annID > 0 {
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_job_annotations SET generated_review_id = $2 WHERE id = $1 AND job_id = $3`, *annID, rev.ID, jobID)
	}
	return ReviewRef{ID: rev.ID, Name: rev.Name}, nil
}

func (s *Service) collectReviewImages(jobID int64, rows pgx.Rows) ([]review.PrelabelImageInput, map[string]int, error) {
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
			imageFlags   []ImageFlag
			poseSummary  *VLMPose
			compSummary  *VLMComplete
			vlmRecords   []VLMBoxRecord
			domainGroup  string
			triageBucket string
			riskScore    float64
		)
		if scanErr := rows.Scan(&id, &did, &iid, &relPath, &st, &imgErr, &boxes, &stepOutputs, &verdict, &heatmapPath, &imageFlags, &poseSummary, &compSummary, &vlmRecords, &domainGroup, &triageBucket, &riskScore); scanErr != nil {
			return nil, nil, scanErr
		}
		rboxes := make([]review.ResultBox, 0, len(boxes))
		aiBoxes := make([]map[string]any, 0, len(boxes))
		for _, b := range boxes {
			entry := map[string]any{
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
				entry["vlm"] = b.VLM
				if b.VLM.Panel != "" {
					entry["review_panel_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/review_panels/%s", jobID, path.Base(b.VLM.Panel))
				}
			}
			if b.MaskPath != "" {
				entry["mask_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/masks/%s", jobID, path.Base(b.MaskPath))
				entry["mask_area"] = b.MaskArea
				entry["mask_score"] = b.MaskScore
			}
			if b.HeatStats != nil {
				entry["heat_stats"] = b.HeatStats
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
		if len(aiBoxes) > 0 || verdict != nil || heatmapPath != "" || maxScore != nil || len(imageFlags) > 0 || len(vlmRecords) > 0 || triageBucket != "" || domainGroup != "" {
			meta := map[string]any{
				"prelabel_job_id": jobID,
				"boxes":           aiBoxes,
			}
			if triageBucket != "" {
				meta["triage_bucket"] = triageBucket
				meta["risk_score"] = riskScore
			}
			if domainGroup != "" {
				meta["domain_group"] = domainGroup
			}
			if verdict != nil {
				meta["image_verdict"] = verdict
			}
			if heatmapPath != "" {
				meta["heatmap_url"] = fmt.Sprintf("/api/v1/prelabel/jobs/%d/artifacts/heatmaps/%s", jobID, path.Base(heatmapPath))
			}
			if maxScore != nil {
				meta["max_score"] = *maxScore
			}
			if heatmapModel != "" {
				meta["heatmap_model"] = heatmapModel
			}
			if len(imageFlags) > 0 {
				meta["image_flags"] = imageFlags
			}
			if poseSummary != nil {
				meta["pose_summary"] = poseSummary
			}
			if compSummary != nil {
				meta["complete_summary"] = compSummary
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
			DatasetID:   did,
			ImageID:     iid,
			Boxes:       rboxes,
			Error:       errMsg,
			AIMetadata:  aiMetaRaw,
			AIBucket:    triageBucket,
			AIRiskScore: riskScore,
		})
	}
	return reviewImages, labelCounts, rows.Err()
}

// RenderCompare5JPEG generates the 5-panel comparison image specified in
// AUTOLABEL_PIPELINE_SPEC.md Section 6:
//
//	Original | Anomaly Heatmap | Binary Mask Composite | Source Boxes (Unlabeled) | Labeled Boxes (#id + type)
func (s *Service) RenderCompare5JPEG(ctx context.Context, jobID, jobImageID int64, panelWidth int) ([]byte, error) {
	if panelWidth < 160 {
		panelWidth = 360
	}
	if panelWidth > 640 {
		panelWidth = 640
	}
	var (
		did, iid    int64
		boxes       []Box
		heatmapPath string
	)
	err := s.db.QueryRow(ctx, `SELECT dataset_id, image_id, boxes, heatmap_path
		FROM prelabel_job_images WHERE id = $1 AND job_id = $2`, jobImageID, jobID).Scan(&did, &iid, &boxes, &heatmapPath)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, &Error{Kind: ErrNotFound, Message: "预标注图片不存在"}
	}
	if err != nil {
		return nil, err
	}

	// Fetch source (pre-VLM) boxes ONLY when the active annotation is a VLM relabel pass.
	sourceBoxes := boxes
	var (
		annKind    string
		vlmLabeled bool
		srcAnnID   *int64
	)
	_ = s.db.QueryRow(ctx, `SELECT a.kind, a.vlm_labeled, a.source_ann_id FROM prelabel_jobs j
		JOIN prelabel_job_annotations a ON a.id = j.active_annotation_id
		WHERE j.id = $1`, jobID).Scan(&annKind, &vlmLabeled, &srcAnnID)
	if (annKind == AnnotationKindVLMRelabel || vlmLabeled) && srcAnnID != nil && *srcAnnID > 0 {
		var sb []Box
		if s.db.QueryRow(ctx, `SELECT boxes FROM prelabel_job_annotation_images WHERE annotation_id = $1 AND job_image_id = $2`, *srcAnnID, jobImageID).Scan(&sb) == nil && len(sb) > 0 {
			sourceBoxes = sb
		}
	}

	rawImg, err := s.readDatasetImageBytes(ctx, did, iid)
	if err != nil {
		return nil, err
	}
	origImg, err := decodeImageBytes(rawImg)
	if err != nil {
		return nil, err
	}
	ob := origImg.Bounds()
	ow, oh := ob.Dx(), ob.Dy()
	panelH := max(120, int(math.Round(float64(oh)*float64(panelWidth)/float64(max(1, ow)))))
	sx := float64(panelWidth) / float64(max(1, ow))
	sy := float64(panelH) / float64(max(1, oh))

	scalePanel := func(src image.Image) *image.RGBA {
		dst := image.NewRGBA(image.Rect(0, 0, panelWidth, panelH))
		xdraw.BiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), xdraw.Over, nil)
		return dst
	}

	// 1. Original
	p1 := scalePanel(origImg)
	drawImageBanner(p1, "1. ORIGINAL")

	// 2. Heatmap
	var p2 *image.RGBA
	if heatmapPath != "" {
		if hBytes, herr := os.ReadFile(filepath.Join(s.jobDir(jobID), "heatmaps", path.Base(heatmapPath))); herr == nil {
			if hImg, derr := decodeImageBytes(hBytes); derr == nil {
				p2 = scalePanel(hImg)
			}
		}
	}
	if p2 == nil {
		p2 = image.NewRGBA(image.Rect(0, 0, panelWidth, panelH))
		fillSolid(p2, color.RGBA{R: 20, G: 24, B: 34, A: 255})
	}
	drawImageBanner(p2, "2. HEATMAP")

	// 3. Binary mask composite (prefer active version masks; fallback to source masks)
	p3 := image.NewRGBA(image.Rect(0, 0, panelWidth, panelH))
	fillSolid(p3, color.RGBA{R: 10, G: 10, B: 14, A: 255})
	maskSource := boxes
	if !hasAnyMask(maskSource) {
		maskSource = sourceBoxes
	}
	masksDir := filepath.Join(s.jobDir(jobID), "masks")
	for _, b := range maskSource {
		if b.MaskPath == "" {
			continue
		}
		f, ferr := os.Open(filepath.Join(masksDir, path.Base(b.MaskPath)))
		if ferr != nil {
			continue
		}
		mImg, merr := png.Decode(f)
		_ = f.Close()
		if merr != nil {
			continue
		}
		scaledM := scalePanel(mImg)
		for y := 0; y < panelH; y++ {
			for x := 0; x < panelWidth; x++ {
				c := scaledM.RGBAAt(x, y)
				if c.R > 64 || c.G > 64 || c.B > 64 {
					p3.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
				}
			}
		}
	}
	drawImageBanner(p3, "3. BINARY MASK")

	// 4. Source annotation boxes (unlabeled candidates)
	p4 := scalePanel(origImg)
	for _, b := range sourceBoxes {
		r := image.Rect(int(b.X1*sx), int(b.Y1*sy), int(b.X2*sx), int(b.Y2*sy))
		drawRectOutline(p4, r, color.RGBA{R: 250, G: 204, B: 21, A: 255}, 2)
	}
	drawImageBanner(p4, "4. CANDIDATE BOXES")

	// 5. Final / VLM labeled boxes (#index matching VLMRecords.BoxID)
	p5 := scalePanel(origImg)
	for bi, b := range boxes {
		if b.Rejected {
			continue
		}
		r := image.Rect(int(b.X1*sx), int(b.Y1*sy), int(b.X2*sx), int(b.Y2*sy))
		boxCol := color.RGBA{R: 34, G: 197, B: 94, A: 255}
		if b.ReviewStatus == ReviewStatusNeedsReview {
			boxCol = color.RGBA{R: 245, G: 158, B: 11, A: 255}
		}
		drawRectOutline(p5, r, boxCol, 2)
		tag := fmt.Sprintf("#%d", bi+1)
		ty0, ty1 := r.Min.Y-18, r.Min.Y
		if ty0 < 0 {
			ty0 = max(0, r.Min.Y)
			ty1 = min(panelH, ty0+18)
		}
		tagSub := p5.SubImage(image.Rect(max(0, r.Min.X), ty0, min(panelWidth, r.Min.X+44), ty1)).(*image.RGBA)
		if tagSub.Bounds().Dx() > 8 && tagSub.Bounds().Dy() > 8 {
			drawImageBanner(tagSub, tag)
		}
	}
	p5Banner := "5. FINAL BOXES"
	if vlmLabeled {
		p5Banner = "5. VLM LABELED"
	}
	drawImageBanner(p5, p5Banner)

	return stitchHorizontalPanel([]*image.RGBA{p1, p2, p3, p4, p5}, panelH)
}

func hasAnyMask(boxes []Box) bool {
	for _, b := range boxes {
		if b.MaskPath != "" {
			return true
		}
	}
	return false
}

// RenderJobHTMLReport generates a clean, self-contained HTML inspection report with funnel metrics,
// calibration summary, label distribution, red image-level warnings, and per-box VLM audit trace.
func (s *Service) RenderJobHTMLReport(ctx context.Context, jobID int64) ([]byte, error) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return nil, err
	}
	const maxReportItems = 1000
	var items []JobImage
	totalTargets := 0
	for offset := 0; offset < maxReportItems; offset += 200 {
		page, total, lerr := s.ListJobImages(ctx, jobID, JobImagesQuery{Role: RoleTarget, Limit: 200, Offset: offset})
		if lerr != nil {
			return nil, lerr
		}
		totalTargets = total
		items = append(items, page...)
		if len(page) < 200 || len(items) >= total {
			break
		}
	}

	var b strings.Builder
	b.WriteString(`<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">`)
	b.WriteString(`<title>预标注质检报告 - ` + html.EscapeString(j.Name) + `</title>`)
	b.WriteString(`<style>
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px;}
.wrap{max-width:1280px;margin:0 auto;}
h1{font-size:22px;margin:0 0 8px;}
.meta{color:#94a3b8;font-size:13px;margin-bottom:20px;}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:24px;}
.kpi{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px 14px;}
.kpi .k{font-size:12px;color:#94a3b8;}.kpi .v{font-size:22px;font-weight:700;margin-top:4px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px;}
.chip{background:#1e293b;border:1px solid #334155;border-radius:999px;padding:4px 12px;font-size:12px;color:#e2e8f0;}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;margin-bottom:16px;}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px;}
.flag{color:#f87171;font-weight:700;background:rgba(239,68,68,.15);border:1px solid rgba(239,68,68,.4);padding:2px 8px;border-radius:999px;font-size:12px;}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#334155;color:#f8fafc;margin-right:6px;}
.badge.ok{background:rgba(16,185,129,.2);color:#34d399;border:1px solid rgba(16,185,129,.4);}
.badge.drop{background:rgba(244,63,94,.2);color:#fb7185;border:1px solid rgba(244,63,94,.4);}
.badge.warn{background:rgba(245,158,11,.2);color:#fbbf24;border:1px solid rgba(245,158,11,.4);}
.notice{background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);color:#fcd34d;border-radius:10px;padding:10px 14px;font-size:13px;margin-bottom:16px;}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;}
th,td{border-bottom:1px solid #334155;padding:8px;text-align:left;vertical-align:top;}
th{color:#94a3b8;font-weight:600;}
pre{background:#020617;color:#cbd5e1;padding:8px;border-radius:6px;white-space:pre-wrap;font-size:11px;margin:4px 0 0;}
</style></head><body><div class="wrap">`)

	b.WriteString(`<h1>` + html.EscapeString(j.Name) + ` · 工业缺陷预标注质检报告</h1>`)
	b.WriteString(fmt.Sprintf(`<div class="meta">任务 #%d · 状态：%s · 生成时间：%s</div>`, j.ID, html.EscapeString(j.Status), time.Now().Format("2006-01-02 15:04:05")))

	// Funnel KPIs
	b.WriteString(`<div class="grid">`)
	addKPI := func(k, v string) {
		b.WriteString(`<div class="kpi"><div class="k">` + html.EscapeString(k) + `</div><div class="v">` + html.EscapeString(v) + `</div></div>`)
	}
	if j.Funnel != nil {
		addKPI("待检 NG 图", strconv.Itoa(j.Funnel.NGTotal))
		addKPI("检出图片 / 检出率", fmt.Sprintf("%d (%.1f%%)", j.Funnel.DetectedImages, j.Funnel.DetectionRate*100))
		addKPI("候选框数 / 图均", fmt.Sprintf("%d (%.2f)", j.Funnel.CandidateBoxes, j.Funnel.AvgBoxesPerImage))
		addKPI("VLM 保留 / 通过率", fmt.Sprintf("%d (%.1f%%)", j.Funnel.VLMKeptBoxes, j.Funnel.VLMPassRate*100))
		addKPI("VLM 丢弃框", strconv.Itoa(j.Funnel.VLMDroppedBoxes))
		addKPI("待人工复核框", strconv.Itoa(j.Funnel.NeedsReviewBoxes))
		addKPI("Mask 成功数", strconv.Itoa(j.Funnel.MasksGenerated))
		addKPI("异常提醒图（倾斜/残缺）", fmt.Sprintf("%d（倾%d/残%d）", j.Funnel.FlaggedImages, j.Funnel.TiltImages, j.Funnel.IncompleteImages))
	} else {
		addKPI("待检 NG 图", strconv.Itoa(j.Counts.TargetTotal))
		addKPI("有框图片", strconv.Itoa(j.Counts.ImagesWithBoxes))
		addKPI("有效框", strconv.Itoa(j.Counts.AcceptedBoxes))
		addKPI("拒绝框", strconv.Itoa(j.Counts.RejectedBoxes))
		addKPI("Mask 数", strconv.Itoa(j.Counts.MaskCount))
	}
	if j.Calibration != nil && (j.Calibration.EffectiveThreshold > 0 || j.Calibration.Threshold > 0) {
		calTitle := "校准阈值 (OK P99)"
		switch strings.ToLower(strings.TrimSpace(j.Calibration.Method)) {
		case "mean_sigma":
			calTitle = "校准阈值 (均值+3σ)"
		case "manual", "fixed":
			calTitle = "校准阈值 (手动固定)"
		}
		effT := j.Calibration.EffectiveThreshold
		if effT <= 0 {
			effT = j.Calibration.Threshold
		}
		addKPI(calTitle, fmt.Sprintf("%.3f (OK误报 %d图)", effT, j.Calibration.OKRecheckFPImages))
	}
	b.WriteString(`</div>`)

	if len(j.Summary.LabelCounts) > 0 {
		keys := make([]string, 0, len(j.Summary.LabelCounts))
		for k := range j.Summary.LabelCounts {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		b.WriteString(`<div class="chips">`)
		for _, k := range keys {
			b.WriteString(fmt.Sprintf(`<span class="chip">%s：<strong>%d</strong></span>`, html.EscapeString(k), j.Summary.LabelCounts[k]))
		}
		b.WriteString(`</div>`)
	}

	if totalTargets > len(items) {
		b.WriteString(fmt.Sprintf(`<div class="notice">当前报告仅展示前 %d 张目标图片（共 %d 张），完整标注明细请使用导出包查看。</div>`, len(items), totalTargets))
	}

	for _, im := range items {
		kept := 0
		for _, bx := range im.Boxes {
			if !bx.Rejected {
				kept++
			}
		}
		b.WriteString(`<div class="card"><div class="head"><div><strong>` + html.EscapeString(im.FileName) + `</strong> <span class="meta">` + html.EscapeString(im.RelPath) + `</span></div><div>`)
		b.WriteString(fmt.Sprintf(`<span class="badge ok">保留 %d 框</span>`, kept))
		if im.MaxScore != nil {
			b.WriteString(fmt.Sprintf(`<span class="badge">峰值分 %.3f</span>`, *im.MaxScore))
		}
		for _, fl := range im.ImageFlags {
			b.WriteString(`<span class="flag">` + html.EscapeString(fl.Text) + `</span> `)
		}
		b.WriteString(`</div></div>`)

		if len(im.VLMRecords) > 0 {
			b.WriteString(`<table><thead><tr><th>框号</th><th>结论</th><th>缺陷类型</th><th>置信度</th><th>判定依据与姿态/完整性</th></tr></thead><tbody>`)
			for _, rec := range im.VLMRecords {
				cls := "drop"
				stLabel := "丢弃"
				if rec.Status == ReviewStatusVLMLabeled {
					cls = "ok"
					stLabel = "保留"
				} else if rec.Status == ReviewStatusVLMConflict {
					cls = "warn"
					stLabel = "VLM存疑（已保留原框）"
				} else if rec.Status == ReviewStatusNeedsReview {
					cls = "warn"
					stLabel = "待人工"
				}
				b.WriteString(fmt.Sprintf(`<tr><td>#%d</td><td><span class="badge %s">%s</span></td><td>%s</td><td>%.2f</td><td>%s`,
					rec.BoxID, cls, stLabel, html.EscapeString(rec.Type), rec.Confidence, html.EscapeString(rec.Reason)))
				if rec.RawReply != "" {
					b.WriteString(`<details><summary>展开提示词与模型原始输出</summary><pre>` + html.EscapeString(rec.RawReply) + `</pre></details>`)
				}
				b.WriteString(`</td></tr>`)
			}
			b.WriteString(`</tbody></table>`)
		} else if len(im.Boxes) > 0 {
			b.WriteString(`<table><thead><tr><th>框号</th><th>标签</th><th>分数</th><th>BBox (x1,y1,x2,y2)</th></tr></thead><tbody>`)
			for idx, bx := range im.Boxes {
				b.WriteString(fmt.Sprintf(`<tr><td>#%d</td><td>%s</td><td>%.3f</td><td>[%.1f, %.1f, %.1f, %.1f]</td></tr>`,
					idx+1, html.EscapeString(bx.Label), bx.Score, bx.X1, bx.Y1, bx.X2, bx.Y2))
			}
			b.WriteString(`</tbody></table>`)
		}
		b.WriteString(`</div>`)
	}

	b.WriteString(`</div></body></html>`)
	return []byte(b.String()), nil
}
