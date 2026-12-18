package prelabel

import (
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

// ClassSemanticDef carries one project defect class along with its optional
// Chinese display name, visual description, and distinguishing tips for VLM
// closed-set true-label classification.
type ClassSemanticDef struct {
	ClassName          string `json:"class_name"`
	DisplayName        string `json:"display_name,omitempty"`
	VisualDescription  string `json:"visual_description,omitempty"`
	DistinguishingTips string `json:"distinguishing_tips,omitempty"`
	ScaleGuidance      string `json:"scale_guidance,omitempty"`
}

// ClassifyJobTargetsInput configures a targeted second-pass VLM true-label
// classification over a subset of images (e.g. P0 leak bucket) from a
// completed prelabel job.
type ClassifyJobTargetsInput struct {
	JobID                 int64
	TargetBuckets         []string           // e.g. ["p0_leak"]; empty or non-triage falls back to all active-box targets
	Classes               []ClassSemanticDef // closed defect vocabulary (required, non-empty)
	VLMPresetID           *int64
	CloudPresetID         *int64
	CloudMode             string // off | low | all
	CloudConfThreshold    float64
	MinConfidence         float64 // default 0.60; boxes below threshold or is_defect=false are rejected
	Votes                 int     // default 1
	Workers               int     // default 4
	CropExpand            float64 // default 3.0
	MinCropPx             int     // default 140
	ObjectContext         string
	DisableThinking       bool
	PanelPrefix           string  // optional filename prefix for saved 3-image audit panels
	SkipFirstPassRejected *bool   // nil defaults to true: skip boxes already rejected by first-pass VLM even when drop_rejected=false
	ExcludeImageIDs       []int64 // optional image IDs to skip (e.g. protected baseline GT or previously mined images)
	SkipSoloGrayBand      bool    // defense-in-depth: skip images whose active boxes are solely YOLO < 0.25 without heterogeneous support
}

// ClassifiedImageResult holds the VLM true-label classification outcome for
// one target image.
type ClassifiedImageResult struct {
	PrelabelImageID int64          `json:"prelabel_image_id"`
	DatasetID       int64          `json:"dataset_id"`
	ImageID         int64          `json:"image_id"`
	RelPath         string         `json:"rel_path"`
	FileName        string         `json:"file_name"`
	Width           *int           `json:"width,omitempty"`
	Height          *int           `json:"height,omitempty"`
	SourceBucket    string         `json:"source_bucket"`
	RiskScore       float64        `json:"risk_score"`
	InputBoxes      []Box          `json:"input_boxes"`
	ClassifiedBoxes []Box          `json:"classified_boxes"`
	VLMRecords      []VLMBoxRecord `json:"vlm_records"`
	AcceptedCount   int            `json:"accepted_count"`
	RejectedCount   int            `json:"rejected_count"`
	Error           string         `json:"error,omitempty"`
}

// ClassifyJobTargetsResult summarizes a targeted VLM true-label pass.
type ClassifyJobTargetsResult struct {
	Items                   []ClassifiedImageResult `json:"items"`
	TargetImages            int                     `json:"target_images"`
	InputBoxes              int                     `json:"input_boxes"`
	AcceptedBoxes           int                     `json:"accepted_boxes"`
	RejectedBoxes           int                     `json:"rejected_boxes"`
	ErrorBoxes              int                     `json:"error_boxes"`
	AcceptedImages          int                     `json:"accepted_images"`
	FailedImages            int                     `json:"failed_images"`
	SkippedFirstPassBoxes   int                     `json:"skipped_first_pass_boxes,omitempty"`
	SkippedExcludedImages   int                     `json:"skipped_excluded_images,omitempty"`
	SkippedExcludedImageIDs []int64                 `json:"-"`
	SkippedSoloGrayImages   int                     `json:"skipped_solo_gray_images,omitempty"`
	FirstError              string                  `json:"first_error,omitempty"`
	ClassCounts             map[string]int          `json:"class_counts"`
}

// IsFirstPassVLMRejected reports whether a box was already explicitly rejected
// by a first-pass VLM step (including when drop_rejected=false left b.Rejected=false
// and marked it vlm_conflict / is_defect=false).
func IsFirstPassVLMRejected(b Box) bool {
	if b.Rejected {
		return true
	}
	if b.ReviewStatus == ReviewStatusVLMConflict || b.ReviewStatus == ReviewStatusVLMDropped {
		return true
	}
	if b.VLM != nil {
		if b.VLM.ReviewStatus == ReviewStatusVLMConflict || b.VLM.ReviewStatus == ReviewStatusVLMDropped {
			return true
		}
		if !b.VLM.IsDefect && b.ReviewStatus != ReviewStatusNeedsReview && b.VLM.ReviewStatus != ReviewStatusNeedsReview {
			return true
		}
	}
	return false
}

// FilterSecondPassBoxes returns candidate boxes eligible for second-pass VLM
// true-label classification along with the count of boxes skipped due to a
// prior first-pass VLM rejection.
func FilterSecondPassBoxes(boxes []Box, skipFirstPassRejected bool) ([]Box, int) {
	active := make([]Box, 0, len(boxes))
	skippedFirstPass := 0
	for _, b := range boxes {
		if b.Rejected {
			continue
		}
		if skipFirstPassRejected && IsFirstPassVLMRejected(b) {
			skippedFirstPass++
			continue
		}
		active = append(active, b)
	}
	return active, skippedFirstPass
}

// IsSoloYOLOGrayBandBoxes reports whether every active box originates solely
// from YOLO low-confidence gray band (with zero heterogeneous anomaly/CV
// source support), either via score < highThr (default 0.25) or an explicit
// Bucket B / gray-band provenance tag preserved across first-pass VLM review
// (which replaces box.Score with VLM confidence).
func IsSoloYOLOGrayBandBoxes(boxes []Box, highThr float64) bool {
	if len(boxes) == 0 {
		return false
	}
	if highThr <= 0 {
		highThr = 0.25
	}
	sawYOLO := false
	for _, b := range boxes {
		if b.Rejected {
			continue
		}
		if isHeterogeneousModelTag(b.SourceModel) {
			return false
		}
		isGrayBandTagged := false
		isYOLO := strings.EqualFold(strings.TrimSpace(b.SourceModel), ModelYOLO)
		for _, s := range b.Sources {
			if isHeterogeneousModelTag(s) {
				return false
			}
			ls := strings.ToLower(strings.TrimSpace(s))
			if strings.Contains(ls, "灰带") || strings.Contains(ls, "bucket_b") || strings.Contains(ls, "gray_band") {
				isGrayBandTagged = true
				isYOLO = true
			} else if ls == ModelYOLO {
				isYOLO = true
			}
		}
		if !isYOLO {
			return false
		}
		sawYOLO = true
		if !isGrayBandTagged && b.Score >= highThr {
			return false
		}
	}
	return sawYOLO
}

// JobBucketImageSnapshot summarizes one target image of a completed prelabel
// job for CI/CD triage statistics and optional P2a / P3_OK inclusion.
type JobBucketImageSnapshot struct {
	PrelabelImageID int64
	DatasetID       int64
	ImageID         int64
	RelPath         string
	FileName        string
	Width           *int
	Height          *int
	TriageBucket    string
	RiskScore       float64
	Boxes           []Box
}

// ListJobTargetSnapshots returns every target image of a completed prelabel job
// along with its triage bucket, risk score, and final boxes.
func (s *Service) ListJobTargetSnapshots(ctx context.Context, jobID int64) ([]JobBucketImageSnapshot, error) {
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, image_id, rel_path, file_name,
			width, height, triage_bucket, risk_score, boxes
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target'
		ORDER BY position`, jobID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := []JobBucketImageSnapshot{}
	for rows.Next() {
		var it JobBucketImageSnapshot
		if scanErr := rows.Scan(
			&it.PrelabelImageID, &it.DatasetID, &it.ImageID, &it.RelPath, &it.FileName,
			&it.Width, &it.Height, &it.TriageBucket, &it.RiskScore, &it.Boxes,
		); scanErr != nil {
			return nil, scanErr
		}
		if it.Boxes == nil {
			it.Boxes = []Box{}
		}
		out = append(out, it)
	}
	return out, rows.Err()
}

// BuildTrueLabelSystemPrompt builds the industrial closed-set classification
// system prompt with optional workpiece background context (3-image variant with OK ref).
func BuildTrueLabelSystemPrompt(objectContext string) string {
	return BuildTrueLabelSystemPromptForImages(objectContext, true)
}

// BuildTrueLabelSystemPromptForImages builds the 3-image (with OK ref) or
// 2-image (without OK ref) system prompt so VLM instructions strictly match
// the attached images.
func BuildTrueLabelSystemPromptForImages(objectContext string, hasOKRef bool) string {
	var base string
	if hasOKRef {
		base = `你是工业表面缺陷质检与精细分类专家。给你三张独立图片，每张左上角都有文字标签，请以标签为准：
IMAGE 1 = 正常 OK 参考图在同一相对位置的局部上下文裁剪（用于对照正常表面、倒角与反光）；
IMAGE 2 = 待检原图全图，绿框标出了候选目标的位置；
IMAGE 3 = 从 IMAGE 2 候选框中心按约 3 倍扩边裁出的局部上下文放大图，红框标出了待分类的缺陷目标，红框外保留了周围正常纹理/边缘参照。

核心任务：结合 IMAGE 3 红框内外上下文并对照 IMAGE 1 正常同位区域，完成两步判断：
1) 再次核验红框处是否为真实表面/边缘缺陷：若仅为正常纹理、高光反光、固定倒角阴影、台面背景或夹具，则必须判为 is_defect=false；
2) 若确认为真实缺陷（is_defect=true），必须结合下方「项目缺陷类别定义表」中的外观特征与区分要点，严格从给定的「类别代码」中选择最贴切的一项填入 type 字段（必须原样输出类别代码，不得自造类别）。

只依据画面可见证据，并用简明中文写出判断与分类理由。`
	} else {
		base = `你是工业表面缺陷质检与精细分类专家。给你两张独立图片，每张左上角都有文字标签，请以标签为准：
IMAGE 2 = 待检原图全图，绿框标出了候选目标的位置；
IMAGE 3 = 从 IMAGE 2 候选框中心按约 3 倍扩边裁出的局部上下文放大图，红框标出了待分类的缺陷目标，红框外保留了周围正常纹理/边缘参照。

核心任务：结合 IMAGE 3 红框内外上下文并参考 IMAGE 2 整图位置，完成两步判断：
1) 再次核验红框处是否为真实表面/边缘缺陷：若仅为正常纹理、高光反光、固定倒角阴影、台面背景或夹具，则必须判为 is_defect=false；
2) 若确认为真实缺陷（is_defect=true），必须结合下方「项目缺陷类别定义表」中的外观特征与区分要点，严格从给定的「类别代码」中选择最贴切的一项填入 type 字段（必须原样输出类别代码，不得自造类别）。

只依据画面可见证据，并用简明中文写出判断与分类理由。`
	}
	if ctx := strings.TrimSpace(objectContext); ctx != "" {
		return base + "\n工件场景说明：" + ctx
	}
	return base
}

// BuildTrueLabelUserPrompt constructs the per-box user prompt injecting every
// candidate project class's code, Chinese display name, visual description, and
// distinguishing tips.
func BuildTrueLabelUserPrompt(classes []ClassSemanticDef) string {
	var sb strings.Builder
	sb.WriteString("项目缺陷类别定义表（type 字段必须严格填写以下「类别代码」之一）：\n")
	codes := make([]string, 0, len(classes))
	for _, c := range classes {
		code := strings.TrimSpace(c.ClassName)
		if code == "" {
			continue
		}
		codes = append(codes, code)
		sb.WriteString("- 类别代码：`")
		sb.WriteString(code)
		sb.WriteString("`")
		if dn := strings.TrimSpace(c.DisplayName); dn != "" && !strings.EqualFold(dn, code) {
			sb.WriteString("（")
			sb.WriteString(dn)
			sb.WriteString("）")
		}
		if vd := strings.TrimSpace(c.VisualDescription); vd != "" {
			sb.WriteString(" — 外观特征：")
			sb.WriteString(vd)
		}
		if dt := strings.TrimSpace(c.DistinguishingTips); dt != "" {
			sb.WriteString("；区分要点：")
			sb.WriteString(dt)
		}
		if sg := strings.TrimSpace(c.ScaleGuidance); sg != "" {
			sb.WriteString("；")
			sb.WriteString(sg)
		}
		sb.WriteString("\n")
	}
	sb.WriteString("\n允许输出的类别代码集合：[")
	sb.WriteString(strings.Join(codes, ", "))
	sb.WriteString("]\n")
	sb.WriteString(`请严格输出 JSON（不得包含额外说明）：
{"is_defect": true 或 false, "type": "上述类别代码之一（非缺陷填空）", "reason": "一句话中文依据", "confidence": 0 到 1}`)
	return sb.String()
}

// ResolveProjectClassLabel maps a raw VLM `type` string back to an authoritative
// project ClassName using exact code match, exact display-name/synonym match,
// bounded longest code match, or unambiguous longest synonym substring match.
// Returns "" when no class matches unambiguously.
func ResolveProjectClassLabel(rawType string, classes []ClassSemanticDef) string {
	clean := strings.TrimSpace(strings.Trim(rawType, "`\"' "))
	if clean == "" {
		return ""
	}
	lowerClean := strings.ToLower(clean)

	splitSynonyms := func(dn string) []string {
		return strings.FieldsFunc(dn, func(r rune) bool {
			return r == '/' || r == '／' || r == '、' || r == ',' || r == '，' || r == '(' || r == ')' || r == '（' || r == '）'
		})
	}
	isASCIIWordChar := func(b byte) bool {
		return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_' || b == '-'
	}
	isPureASCII := func(s string) bool {
		for i := 0; i < len(s); i++ {
			if s[i] >= 128 {
				return false
			}
		}
		return true
	}
	containsBounded := func(haystack, needle string) bool {
		if !isPureASCII(needle) {
			return strings.Contains(haystack, needle)
		}
		offset := 0
		for {
			idx := strings.Index(haystack[offset:], needle)
			if idx < 0 {
				return false
			}
			pos := offset + idx
			end := pos + len(needle)
			leftOK := pos == 0 || !isASCIIWordChar(haystack[pos-1])
			rightOK := end == len(haystack) || !isASCIIWordChar(haystack[end])
			if leftOK && rightOK {
				return true
			}
			offset = pos + 1
		}
	}

	// 1. Exact class code match.
	for _, c := range classes {
		if strings.EqualFold(strings.TrimSpace(c.ClassName), clean) {
			return strings.TrimSpace(c.ClassName)
		}
	}
	// 2. Exact display name or exact synonym token match (unambiguous).
	exactMatches := map[string]bool{}
	for _, c := range classes {
		code := strings.TrimSpace(c.ClassName)
		dn := strings.TrimSpace(c.DisplayName)
		if dn == "" {
			continue
		}
		if strings.EqualFold(dn, clean) {
			exactMatches[code] = true
			continue
		}
		for _, p := range splitSynonyms(dn) {
			if strings.EqualFold(strings.TrimSpace(p), clean) {
				exactMatches[code] = true
				break
			}
		}
	}
	if len(exactMatches) == 1 {
		for code := range exactMatches {
			return code
		}
	}
	if len(exactMatches) > 1 {
		return ""
	}

	// 3. Raw output contains a class code (e.g. "KeShang（磕伤）"): pick longest unambiguous match.
	bestCode := ""
	bestCodeLen := 0
	codeAmbiguous := false
	for _, c := range classes {
		code := strings.TrimSpace(c.ClassName)
		lc := strings.ToLower(code)
		n := len([]rune(lc))
		if n < 2 || !containsBounded(lowerClean, lc) {
			continue
		}
		if n > bestCodeLen {
			bestCode = code
			bestCodeLen = n
			codeAmbiguous = false
		} else if n == bestCodeLen && code != bestCode {
			codeAmbiguous = true
		}
	}
	if bestCode != "" && !codeAmbiguous {
		return bestCode
	}

	// 4. Display name or slash-separated synonym match: pick longest unambiguous match.
	cleanLen := len([]rune(lowerClean))
	bestSynCode := ""
	bestSynLen := 0
	synAmbiguous := false
	recordSyn := func(code string, matchLen int) {
		if matchLen > bestSynLen {
			bestSynCode = code
			bestSynLen = matchLen
			synAmbiguous = false
		} else if matchLen == bestSynLen && code != bestSynCode {
			synAmbiguous = true
		}
	}
	for _, c := range classes {
		code := strings.TrimSpace(c.ClassName)
		dn := strings.TrimSpace(c.DisplayName)
		if dn == "" {
			continue
		}
		ldn := strings.ToLower(dn)
		dnLen := len([]rune(ldn))
		if dnLen >= 2 && strings.Contains(lowerClean, ldn) {
			recordSyn(code, dnLen)
		} else if cleanLen >= 2 && strings.Contains(ldn, lowerClean) {
			recordSyn(code, cleanLen)
		}
		for _, p := range splitSynonyms(dn) {
			lp := strings.ToLower(strings.TrimSpace(p))
			pLen := len([]rune(lp))
			if pLen < 2 {
				continue
			}
			if strings.Contains(lowerClean, lp) {
				recordSyn(code, pLen)
			} else if cleanLen >= 2 && strings.Contains(lp, lowerClean) {
				recordSyn(code, cleanLen)
			}
		}
	}
	if bestSynCode != "" && !synAmbiguous {
		return bestSynCode
	}
	return ""
}

// ClassifyJobTargets runs a targeted second-pass VLM closed-set true-label
// classification on the selected triage buckets of a completed prelabel job.
func (s *Service) ClassifyJobTargets(ctx context.Context, in ClassifyJobTargetsInput) (ClassifyJobTargetsResult, error) {
	if in.JobID <= 0 {
		return ClassifyJobTargetsResult{}, &Error{Kind: ErrInvalid, Message: "预标注任务 ID 无效"}
	}
	cleanClasses := make([]ClassSemanticDef, 0, len(in.Classes))
	seenClass := map[string]bool{}
	for _, c := range in.Classes {
		cn := strings.TrimSpace(c.ClassName)
		if cn == "" || seenClass[strings.ToLower(cn)] {
			continue
		}
		seenClass[strings.ToLower(cn)] = true
		c.ClassName = cn
		cleanClasses = append(cleanClasses, c)
	}
	if len(cleanClasses) == 0 {
		return ClassifyJobTargetsResult{}, &Error{Kind: ErrInvalid, Message: "请至少选择一个项目缺陷类别用于 VLM 真实标签识别"}
	}

	vlmParams := map[string]any{}
	if in.VLMPresetID != nil && *in.VLMPresetID > 0 {
		vlmParams["preset_id"] = *in.VLMPresetID
	}
	primaryCfg, err := s.resolveVLMConfig(ctx, vlmParams)
	if err != nil {
		return ClassifyJobTargetsResult{}, err
	}
	cloudMode := strings.ToLower(strings.TrimSpace(in.CloudMode))
	if cloudMode == "" {
		cloudMode = "off"
	}
	var cloudCfg *VLMRuntimeConfig
	if in.CloudPresetID != nil && *in.CloudPresetID > 0 {
		cc, cerr := s.resolveVLMConfig(ctx, map[string]any{"preset_id": *in.CloudPresetID})
		if cerr != nil {
			return ClassifyJobTargetsResult{}, cerr
		}
		cloudCfg = &cc
	} else if cloudMode == "all" {
		return ClassifyJobTargetsResult{}, &Error{Kind: ErrInvalid, Message: "cloud_mode=all 时必须指定云端 VLM 预设"}
	}
	cloudConfThr := in.CloudConfThreshold
	if cloudConfThr <= 0 {
		cloudConfThr = 0.70
	}
	minConf := in.MinConfidence
	if minConf <= 0 {
		minConf = 0.60
	}
	minConf = clampFloat(minConf, 0.05, 0.99)
	votes := in.Votes
	if votes <= 0 {
		votes = 1
	}
	if votes > 5 {
		votes = 5
	}
	workers := in.Workers
	if workers <= 0 {
		workers = 4
	}
	if workers > 16 {
		workers = 16
	}
	cropExpand := in.CropExpand
	if cropExpand <= 0 {
		cropExpand = defaultCropExpand
	}
	minCropPx := in.MinCropPx
	if minCropPx <= 0 {
		minCropPx = defaultMinCropPx
	}

	// Determine whether this job produced triage buckets.
	var hasTriageBuckets bool
	_ = s.db.QueryRow(ctx, `SELECT EXISTS (
		SELECT 1 FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND triage_bucket <> ''
	)`, in.JobID).Scan(&hasTriageBuckets)

	buckets := make([]string, 0, len(in.TargetBuckets))
	for _, b := range in.TargetBuckets {
		tb := strings.TrimSpace(b)
		if tb != "" && !slices.Contains(buckets, tb) {
			buckets = append(buckets, tb)
		}
	}
	if len(buckets) == 0 && hasTriageBuckets {
		buckets = []string{TriageBucketP0Leak}
	}

	type targetRow struct {
		id, datasetID, imageID int64
		relPath, fileName      string
		width, height          *int
		boxes                  []Box
		nearestOKDatasetID     *int64
		nearestOKImageID       *int64
		domainGroup            string
		triageBucket           string
		riskScore              float64
	}

	var rowsQuery string
	var queryArgs []any
	if hasTriageBuckets && len(buckets) > 0 {
		rowsQuery = `SELECT id, dataset_id, image_id, rel_path, file_name, width, height, boxes,
				nearest_ok_dataset_id, nearest_ok_image_id, domain_group, triage_bucket, risk_score
			FROM prelabel_job_images
			WHERE job_id = $1 AND role = 'target' AND triage_bucket = ANY($2)
			ORDER BY risk_score DESC, position`
		queryArgs = []any{in.JobID, buckets}
	} else {
		rowsQuery = `SELECT id, dataset_id, image_id, rel_path, file_name, width, height, boxes,
				nearest_ok_dataset_id, nearest_ok_image_id, domain_group, triage_bucket, risk_score
			FROM prelabel_job_images
			WHERE job_id = $1 AND role = 'target'
			ORDER BY position`
		queryArgs = []any{in.JobID}
	}

	rows, err := s.db.Query(ctx, rowsQuery, queryArgs...)
	if err != nil {
		return ClassifyJobTargetsResult{}, err
	}
	skipFirstPass := in.SkipFirstPassRejected == nil || *in.SkipFirstPassRejected
	excludeSet := make(map[int64]bool, len(in.ExcludeImageIDs))
	for _, eid := range in.ExcludeImageIDs {
		if eid > 0 {
			excludeSet[eid] = true
		}
	}
	skippedFirstPassBoxes := 0
	skippedExcludedImages := 0
	var skippedExcludedIDs []int64
	skippedSoloGrayImages := 0

	targets := []targetRow{}
	for rows.Next() {
		var t targetRow
		if scanErr := rows.Scan(
			&t.id, &t.datasetID, &t.imageID, &t.relPath, &t.fileName,
			&t.width, &t.height, &t.boxes,
			&t.nearestOKDatasetID, &t.nearestOKImageID, &t.domainGroup, &t.triageBucket, &t.riskScore,
		); scanErr != nil {
			rows.Close()
			return ClassifyJobTargetsResult{}, scanErr
		}
		if excludeSet[t.imageID] {
			skippedExcludedImages++
			skippedExcludedIDs = append(skippedExcludedIDs, t.imageID)
			continue
		}
		active, skippedFP := FilterSecondPassBoxes(t.boxes, skipFirstPass)
		skippedFirstPassBoxes += skippedFP
		if len(active) == 0 {
			continue
		}
		if in.SkipSoloGrayBand && IsSoloYOLOGrayBandBoxes(active, 0.25) {
			skippedSoloGrayImages++
			continue
		}
		t.boxes = active
		targets = append(targets, t)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return ClassifyJobTargetsResult{}, err
	}

	out := ClassifyJobTargetsResult{
		Items:                   make([]ClassifiedImageResult, len(targets)),
		SkippedFirstPassBoxes:   skippedFirstPassBoxes,
		SkippedExcludedImages:   skippedExcludedImages,
		SkippedExcludedImageIDs: skippedExcludedIDs,
		SkippedSoloGrayImages:   skippedSoloGrayImages,
		ClassCounts:             map[string]int{},
	}
	if len(targets) == 0 {
		return out, nil
	}

	// Load OK reference pool (explicit OK samples + pseudo-OK fallback from same-domain P3_OK / 0-box targets).
	okPool := s.loadOKRefPool(ctx, in.JobID, nil)
	if len(okPool) == 0 {
		okPool = s.loadPseudoOKRefPool(ctx, in.JobID, nil)
	}
	panelsDir := filepath.Join(s.jobDir(in.JobID), "review_panels")
	_ = os.MkdirAll(panelsDir, 0o755)
	panelPrefix := strings.TrimSpace(in.PanelPrefix)
	if panelPrefix == "" {
		panelPrefix = "cicd_cls"
	}

	sysPrompt3Img := BuildTrueLabelSystemPromptForImages(in.ObjectContext, true)
	sysPrompt2Img := BuildTrueLabelSystemPromptForImages(in.ObjectContext, false)
	userPrompt := BuildTrueLabelUserPrompt(cleanClasses)

	type indexedTarget struct {
		idx int
		row targetRow
	}
	workCh := make(chan indexedTarget)
	var wg sync.WaitGroup
	var mu sync.Mutex

	workerFn := func() {
		defer wg.Done()
		for item := range workCh {
			if ctx.Err() != nil {
				return
			}
			t := item.row
			resItem := ClassifiedImageResult{
				PrelabelImageID: t.id,
				DatasetID:       t.datasetID,
				ImageID:         t.imageID,
				RelPath:         t.relPath,
				FileName:        t.fileName,
				Width:           t.width,
				Height:          t.height,
				SourceBucket:    t.triageBucket,
				RiskScore:       t.riskScore,
				InputBoxes:      t.boxes,
				ClassifiedBoxes: make([]Box, 0, len(t.boxes)),
				VLMRecords:      make([]VLMBoxRecord, 0, len(t.boxes)),
			}

			rawBytes, rerr := s.readDatasetImageBytes(ctx, t.datasetID, t.imageID)
			if rerr != nil {
				resItem.Error = "读取目标图片失败：" + rerr.Error()
				mu.Lock()
				out.Items[item.idx] = resItem
				out.TargetImages++
				out.InputBoxes += len(t.boxes)
				out.ErrorBoxes += len(t.boxes)
				out.FailedImages++
				if out.FirstError == "" {
					out.FirstError = resItem.Error
				}
				mu.Unlock()
				continue
			}
			targetImg, derr := decodeImageBytes(rawBytes)
			if derr != nil {
				resItem.Error = "解码目标图片失败：" + derr.Error()
				mu.Lock()
				out.Items[item.idx] = resItem
				out.TargetImages++
				out.InputBoxes += len(t.boxes)
				out.ErrorBoxes += len(t.boxes)
				out.FailedImages++
				if out.FirstError == "" {
					out.FirstError = resItem.Error
				}
				mu.Unlock()
				continue
			}

			var chosenRef image.Image
			var chosenRefFile string
			if len(okPool) > 0 || t.nearestOKImageID != nil {
				chosenRef, chosenRefFile, _, _, _ = s.resolveNearestOKForTargetInDomain(
					ctx, in.JobID, nil, okPool, targetImg,
					t.nearestOKDatasetID, t.nearestOKImageID, t.domainGroup, t.datasetID, t.imageID,
				)
			}

			localClassCounts := map[string]int{}
			imgErrBoxes := 0
			firstImgErr := ""
			for bi, b := range t.boxes {
				if ctx.Err() != nil {
					return
				}
				boxNo := bi + 1
				verdict, rec, panelJPG := s.classifyOneBoxTrueLabel(
					ctx, primaryCfg, cloudCfg, cloudMode, cloudConfThr,
					sysPrompt3Img, sysPrompt2Img, userPrompt, cleanClasses,
					targetImg, chosenRef, chosenRefFile,
					b, boxNo, cropExpand, minCropPx, votes, in.DisableThinking,
				)
				if len(panelJPG) > 0 {
					fname := fmt.Sprintf("%s_img_%d_b%d.jpg", panelPrefix, t.id, boxNo)
					if os.WriteFile(filepath.Join(panelsDir, fname), panelJPG, 0o644) == nil {
						rec.Panel = fname
						verdict.Panel = fname
					}
				}
				nb := b
				vcp := verdict
				if rec.Error != "" {
					nb.Rejected = true
					nb.ReviewStatus = ReviewStatusNeedsReview
					vcp.ReviewStatus = ReviewStatusNeedsReview
					rec.Status = ReviewStatusNeedsReview
					resItem.RejectedCount++
					imgErrBoxes++
					if firstImgErr == "" {
						firstImgErr = rec.Error
					}
				} else if !verdict.IsDefect {
					nb.Rejected = true
					nb.ReviewStatus = ReviewStatusVLMDropped
					vcp.ReviewStatus = ReviewStatusVLMDropped
					rec.Status = ReviewStatusVLMDropped
					resItem.RejectedCount++
				} else if verdict.Type == "" {
					nb.Rejected = true
					nb.ReviewStatus = ReviewStatusVLMDropped
					vcp.ReviewStatus = ReviewStatusVLMDropped
					prefix := "未命中项目缺陷类别"
					if strings.TrimSpace(vcp.TypeRaw) != "" {
						prefix = fmt.Sprintf("未命中项目缺陷类别（VLM 输出：%s）", strings.TrimSpace(vcp.TypeRaw))
					}
					vcp.Reason = strings.TrimSpace(prefix + "：" + vcp.Reason)
					rec.Status = ReviewStatusVLMDropped
					rec.Reason = vcp.Reason
					resItem.RejectedCount++
				} else if verdict.Confidence < minConf {
					nb.Rejected = true
					nb.ReviewStatus = ReviewStatusVLMDropped
					vcp.ReviewStatus = ReviewStatusVLMDropped
					vcp.Reason = fmt.Sprintf("VLM 分类置信度 %.2f 低于阈值 %.2f：%s", verdict.Confidence, minConf, vcp.Reason)
					rec.Status = ReviewStatusVLMDropped
					rec.Reason = vcp.Reason
					resItem.RejectedCount++
				} else {
					nb.Rejected = false
					nb.Label = verdict.Type
					nb.Score = verdict.Confidence
					nb.ReviewStatus = ReviewStatusVLMLabeled
					vcp.ReviewStatus = ReviewStatusVLMLabeled
					rec.Status = ReviewStatusVLMLabeled
					resItem.AcceptedCount++
					localClassCounts[verdict.Type]++
				}
				nb.VLM = &vcp
				resItem.ClassifiedBoxes = append(resItem.ClassifiedBoxes, nb)
				resItem.VLMRecords = append(resItem.VLMRecords, rec)
			}
			if imgErrBoxes == len(t.boxes) && firstImgErr != "" {
				resItem.Error = firstImgErr
			}

			mu.Lock()
			out.Items[item.idx] = resItem
			out.TargetImages++
			out.InputBoxes += len(t.boxes)
			out.AcceptedBoxes += resItem.AcceptedCount
			out.RejectedBoxes += resItem.RejectedCount
			out.ErrorBoxes += imgErrBoxes
			if resItem.AcceptedCount > 0 {
				out.AcceptedImages++
			}
			if imgErrBoxes == len(t.boxes) {
				out.FailedImages++
			}
			if out.FirstError == "" && firstImgErr != "" {
				out.FirstError = firstImgErr
			}
			for k, v := range localClassCounts {
				out.ClassCounts[k] += v
			}
			mu.Unlock()
		}
	}

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go workerFn()
	}
sendLoop:
	for i, row := range targets {
		select {
		case <-ctx.Done():
			break sendLoop
		case workCh <- indexedTarget{idx: i, row: row}:
		}
	}
	close(workCh)
	wg.Wait()

	if ctx.Err() != nil {
		return out, ctx.Err()
	}
	return out, nil
}

func (s *Service) classifyOneBoxTrueLabel(
	ctx context.Context,
	primaryCfg VLMRuntimeConfig,
	cloudCfg *VLMRuntimeConfig,
	cloudMode string,
	cloudConfThr float64,
	sysPrompt3Img, sysPrompt2Img, userPrompt string,
	classes []ClassSemanticDef,
	targetImg, refImg image.Image,
	refFile string,
	box Box,
	boxNo int,
	cropExpand float64,
	minCropPx int,
	votes int,
	disableThinking bool,
) (VLMBoxVerdict, VLMBoxRecord, []byte) {
	rec := VLMBoxRecord{
		BoxID:     boxNo,
		BBox:      [4]float64{box.X1, box.Y1, max(0, box.X2-box.X1), max(0, box.Y2-box.Y1)},
		OKRefFile: refFile,
		Votes:     votes,
	}
	three, err := BuildContextThreeImages(targetImg, refImg, box, cropExpand, minCropPx)
	if err != nil {
		rec.Error = err.Error()
		rec.Status = ReviewStatusNeedsReview
		return VLMBoxVerdict{Reason: err.Error(), ReviewStatus: ReviewStatusNeedsReview}, rec, nil
	}

	imagesB64 := make([]string, 0, 3)
	sysPrompt := sysPrompt2Img
	if len(three.Image1OKRef) > 0 {
		sysPrompt = sysPrompt3Img
		imagesB64 = append(imagesB64, base64.StdEncoding.EncodeToString(three.Image1OKRef))
	}
	imagesB64 = append(imagesB64,
		base64.StdEncoding.EncodeToString(three.Image2TestBox),
		base64.StdEncoding.EncodeToString(three.Image3CropOnly),
	)

	runOnceWithRetry := func(cfg VLMRuntimeConfig) (strictVLMRawAnswer, error) {
		var lastAns strictVLMRawAnswer
		var lastErr error
		for attempt := 0; attempt < 2; attempt++ {
			if ctx.Err() != nil {
				return lastAns, ctx.Err()
			}
			reply, cerr := s.callVLMAPIWithSystem(ctx, cfg, sysPrompt, userPrompt, imagesB64, 500, disableThinking)
			if cerr != nil {
				lastErr = cerr
				continue
			}
			lastAns.RawText = reply
			parsed, perr := ParseStrictVLMJSON(reply)
			if perr != nil {
				lastErr = perr
				continue
			}
			return parsed, nil
		}
		return lastAns, lastErr
	}

	runVoting := func(cfg VLMRuntimeConfig) ([]strictVLMRawAnswer, string, error) {
		var answers []strictVLMRawAnswer
		var lastRaw string
		var lastErr error
		for v := 0; v < votes; v++ {
			if ctx.Err() != nil {
				break
			}
			ans, aerr := runOnceWithRetry(cfg)
			if ans.RawText != "" {
				lastRaw = ans.RawText
			}
			if aerr != nil {
				lastErr = aerr
				continue
			}
			answers = append(answers, ans)
		}
		if len(answers) == 0 {
			return nil, lastRaw, lastErr
		}
		return answers, lastRaw, nil
	}

	useCloudDirect := cloudMode == "all" && cloudCfg != nil
	var answers []strictVLMRawAnswer
	var lastReply string
	var lastErr error
	if useCloudDirect {
		rec.UsedCloud = true
		answers, lastReply, lastErr = runVoting(*cloudCfg)
	} else {
		answers, lastReply, lastErr = runVoting(primaryCfg)
	}

	aggregate := func(list []strictVLMRawAnswer) (isDefect bool, bestType, rawType, reason string, conf, consistency float64, unmapped bool) {
		defVotes := 0
		for _, a := range list {
			if a.IsDefect {
				defVotes++
			}
		}
		if len(list) == 2 {
			isDefect = defVotes == 2
		} else {
			isDefect = defVotes > len(list)/2
		}

		if !isDefect {
			agreed := 0
			confSum := 0.0
			bestConf := -1.0
			for _, a := range list {
				if !a.IsDefect {
					agreed++
					confSum += a.Confidence
					if a.Confidence > bestConf {
						bestConf = a.Confidence
						reason = a.Reason
						rawType = a.Type
					}
				}
			}
			if agreed > 0 {
				conf = confSum / float64(agreed)
			}
			consistency = float64(agreed) / float64(max(1, len(list)))
			return
		}

		type typeStat struct {
			count   int
			confSum float64
			maxConf float64
			bestAns strictVLMRawAnswer
		}
		stats := map[string]*typeStat{}
		var bestUnmapped *strictVLMRawAnswer
		for _, a := range list {
			if !a.IsDefect {
				continue
			}
			resolved := ResolveProjectClassLabel(a.Type, classes)
			if resolved == "" {
				if bestUnmapped == nil || a.Confidence > bestUnmapped.Confidence {
					cp := a
					bestUnmapped = &cp
				}
				continue
			}
			st := stats[resolved]
			if st == nil {
				st = &typeStat{maxConf: -1}
				stats[resolved] = st
			}
			st.count++
			st.confSum += a.Confidence
			if a.Confidence > st.maxConf {
				st.maxConf = a.Confidence
				st.bestAns = a
			}
		}

		if len(stats) == 0 {
			unmapped = true
			consistency = float64(defVotes) / float64(max(1, len(list)))
			if bestUnmapped != nil {
				rawType = bestUnmapped.Type
				reason = bestUnmapped.Reason
				conf = bestUnmapped.Confidence
			}
			return
		}

		var bestStat *typeStat
		for tName, st := range stats {
			avg := st.confSum / float64(st.count)
			if bestStat == nil {
				bestType = tName
				bestStat = st
				continue
			}
			bestAvg := bestStat.confSum / float64(bestStat.count)
			if st.count > bestStat.count ||
				(st.count == bestStat.count && avg > bestAvg) ||
				(st.count == bestStat.count && avg == bestAvg && tName < bestType) {
				bestType = tName
				bestStat = st
			}
		}
		conf = bestStat.confSum / float64(bestStat.count)
		consistency = float64(bestStat.count) / float64(max(1, len(list)))
		rawType = bestStat.bestAns.Type
		reason = bestStat.bestAns.Reason
		return
	}

	// Optional cloud fallback on primary failure, low confidence, vote disagreement, or unmapped defect type.
	if cloudMode == "low" && cloudCfg != nil && !rec.UsedCloud && ctx.Err() == nil {
		shouldEscalate := len(answers) == 0
		if !shouldEscalate {
			_, _, _, _, avgConf, cons, unmapped := aggregate(answers)
			if avgConf < cloudConfThr || cons < 1.0 || unmapped {
				shouldEscalate = true
			}
		}
		if shouldEscalate {
			if cloudAns, cloudRaw, cerr := runVoting(*cloudCfg); cerr == nil && len(cloudAns) > 0 {
				rec.UsedCloud = true
				answers = cloudAns
				if cloudRaw != "" {
					lastReply = cloudRaw
				}
				lastErr = nil
			}
		}
	}

	if len(answers) == 0 {
		msg := "VLM 分类调用失败"
		if lastErr != nil {
			msg = lastErr.Error()
		}
		rec.Error = msg
		rec.Status = ReviewStatusNeedsReview
		rec.RawReply = truncateString(lastReply, 600)
		return VLMBoxVerdict{Reason: msg, ReviewStatus: ReviewStatusNeedsReview, UsedCloud: rec.UsedCloud}, rec, three.ReviewPanelJPG
	}

	isDefect, bestType, lastRawType, lastReason, conf, consistency, _ := aggregate(answers)
	verdict := VLMBoxVerdict{
		IsDefect:    isDefect,
		Type:        bestType,
		TypeRaw:     lastRawType,
		Reason:      lastReason,
		Confidence:  clampFloat(conf, 0, 1),
		Consistency: clampFloat(consistency, 0, 1),
		Votes:       len(answers),
		UsedCloud:   rec.UsedCloud,
	}
	rec.IsDefect = verdict.IsDefect
	rec.Type = verdict.Type
	rec.Reason = verdict.Reason
	rec.Confidence = verdict.Confidence
	rec.Votes = len(answers)
	rec.RawReply = truncateString(lastReply, 600)
	return verdict, rec, three.ReviewPanelJPG
}
