package prelabel

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"path"
	"slices"
	"sort"
	"strings"

	xdraw "golang.org/x/image/draw"

	"github.com/icaruszezen/trainmaster/backend/internal/project"
)

// SummarizeClassProfilesInput triggers VLM-based automatic summarization of
// Chinese visual definitions & distinguishing tips from labeled project samples.
type SummarizeClassProfilesInput struct {
	ProjectID       int64    `json:"project_id"`
	ClassNames      []string `json:"class_names,omitempty"`
	VLMPresetID     *int64   `json:"vlm_preset_id,omitempty"`
	SamplesPerClass int      `json:"samples_per_class,omitempty"`
	ObjectContext   string   `json:"object_context,omitempty"`
	OnlyMissing     bool     `json:"only_missing,omitempty"`
	DisableThinking *bool    `json:"disable_thinking,omitempty"`
}

// SummarizeClassProfilesResult reports per-class summarization outcomes plus
// the refreshed project class visual profile list.
type SummarizeClassProfilesResult struct {
	Profiles         []project.ClassProfile `json:"profiles"`
	GeneratedClasses []string               `json:"generated_classes"`
	SkippedNoSamples []string               `json:"skipped_no_samples"`
	SkippedExisting  []string               `json:"skipped_existing"`
	FailedClasses    map[string]string      `json:"failed_classes"`
}

const classProfileSummarizeSystemPrompt = `你是工业视觉缺陷检测领域的资深标注专家。
我会发给你 1~6 张来自同一项目已标注数据集的真实缺陷局部上下文图，每张图中的红框精确圈出了属于同一个缺陷类别的目标，左上角有编号标签。
请综合观察这些真实样本，提炼该类别的中文外观特征定义，用于指导后续视觉大模型（VLM）准确区分与识别此类缺陷。

要求：
1. 只依据图片中真实可见的视觉证据，不要凭空编造未出现的特征；
2. display_name：简洁易懂的中文缺陷名称（若原类别名本身是中文可直接复用或补充俗称，如 "KeShang" -> "磕伤/边缘崩缺"）；
3. visual_description：用 40~120 字精炼描述典型形态、颜色/明暗对比、大小尺度与常见出现部位（边缘/倒角/平面等）；
4. distinguishing_tips：用 30~100 字说明如何将该类缺陷与正常反光/纹理、夹具背景或其他易混淆缺陷区分开。

严格输出如下 JSON（不得输出额外解释）：
{"display_name": "...", "visual_description": "...", "distinguishing_tips": "..."}`

type sampledClassBox struct {
	DatasetID   int64
	DatasetName string
	ImageID     int64
	RelPath     string
	FileName    string
	X1, Y1      float64
	X2, Y2      float64
	Area        float64
}

// SummarizeProjectClassProfiles samples representative labeled crops from the
// project's datasets for each requested class and asks the configured VLM to
// summarize Chinese visual definitions, persisting them into
// project_class_profiles. Classes with no local labeled samples are skipped
// cleanly (reported in SkippedNoSamples) so callers fall back to manual input.
func (s *Service) SummarizeProjectClassProfiles(ctx context.Context, in SummarizeClassProfilesInput) (SummarizeClassProfilesResult, error) {
	if s.projects == nil || s.datasets == nil {
		return SummarizeClassProfilesResult{}, &Error{Kind: ErrConflict, Message: "项目或数据集服务未初始化"}
	}
	if in.ProjectID <= 0 {
		return SummarizeClassProfilesResult{}, &Error{Kind: ErrInvalid, Message: "请指定有效的项目编号"}
	}

	profiles, err := s.projects.ListClassProfiles(ctx, in.ProjectID)
	if err != nil {
		return SummarizeClassProfilesResult{}, mapProjectError(err)
	}
	if len(profiles) == 0 {
		return SummarizeClassProfilesResult{
			Profiles:         []project.ClassProfile{},
			GeneratedClasses: []string{},
			SkippedNoSamples: []string{},
			SkippedExisting:  []string{},
			FailedClasses:    map[string]string{},
		}, nil
	}

	existingByName := make(map[string]project.ClassProfile, len(profiles))
	for _, p := range profiles {
		existingByName[p.ClassName] = p
	}

	targetClasses := make([]string, 0, len(profiles))
	if len(in.ClassNames) > 0 {
		seen := map[string]bool{}
		for _, raw := range in.ClassNames {
			cn := strings.TrimSpace(raw)
			if cn == "" || seen[cn] {
				continue
			}
			if _, exists := existingByName[cn]; !exists {
				continue
			}
			seen[cn] = true
			targetClasses = append(targetClasses, cn)
		}
		if len(targetClasses) == 0 {
			return SummarizeClassProfilesResult{}, &Error{Kind: ErrInvalid, Message: "指定的类别均不在当前项目的类别列表中"}
		}
	} else {
		for _, p := range profiles {
			// Skip non-defect OK sentinel classes by default when summarizing all classes.
			if strings.EqualFold(strings.TrimSpace(p.ClassName), "ok") {
				continue
			}
			targetClasses = append(targetClasses, p.ClassName)
		}
	}

	samplesPerClass := in.SamplesPerClass
	if samplesPerClass <= 0 {
		samplesPerClass = 4
	}
	if samplesPerClass > 6 {
		samplesPerClass = 6
	}
	disableThinking := true
	if in.DisableThinking != nil {
		disableThinking = *in.DisableThinking
	}

	// Resolve VLM preset only if at least one class needs summarization.
	pendingClasses := make([]string, 0, len(targetClasses))
	skippedExisting := []string{}
	for _, cn := range targetClasses {
		if in.OnlyMissing {
			if ep, ok := existingByName[cn]; ok && ep.HasProfile {
				skippedExisting = append(skippedExisting, cn)
				continue
			}
		}
		pendingClasses = append(pendingClasses, cn)
	}

	res := SummarizeClassProfilesResult{
		Profiles:         profiles,
		GeneratedClasses: []string{},
		SkippedNoSamples: []string{},
		SkippedExisting:  skippedExisting,
		FailedClasses:    map[string]string{},
	}
	if len(pendingClasses) == 0 {
		return res, nil
	}

	vlmParams := map[string]any{}
	if in.VLMPresetID != nil && *in.VLMPresetID > 0 {
		vlmParams["preset_id"] = *in.VLMPresetID
	}
	vlmCfg, err := s.resolveVLMConfig(ctx, vlmParams)
	if err != nil {
		return SummarizeClassProfilesResult{}, err
	}
	var usedPresetID *int64
	if vlmCfg.PresetID > 0 {
		v := vlmCfg.PresetID
		usedPresetID = &v
	} else if in.VLMPresetID != nil && *in.VLMPresetID > 0 {
		v := *in.VLMPresetID
		usedPresetID = &v
	}

	sysPrompt := classProfileSummarizeSystemPrompt
	if objCtx := strings.TrimSpace(in.ObjectContext); objCtx != "" {
		sysPrompt += "\n工件背景说明：" + objCtx
	}

	upserts := make([]project.UpsertClassProfileInput, 0, len(pendingClasses))
	for _, className := range pendingClasses {
		if ctx.Err() != nil {
			return res, ctx.Err()
		}
		samples, serr := s.sampleLabeledBoxesForProjectClass(ctx, in.ProjectID, className, samplesPerClass)
		if serr != nil {
			res.FailedClasses[className] = serr.Error()
			continue
		}
		if len(samples) == 0 {
			res.SkippedNoSamples = append(res.SkippedNoSamples, className)
			continue
		}

		imgsB64 := make([]string, 0, len(samples))
		sampleRefs := make([]project.ClassProfileSampleRef, 0, len(samples))
		for idx, smp := range samples {
			raw, rerr := s.readDatasetImageBytes(ctx, smp.DatasetID, smp.ImageID)
			if rerr != nil || len(raw) == 0 {
				continue
			}
			img, derr := decodeImageBytes(raw)
			if derr != nil {
				continue
			}
			cropBytes, cerr := buildClassSampleCropJPEG(img, Box{X1: smp.X1, Y1: smp.Y1, X2: smp.X2, Y2: smp.Y2},
				fmt.Sprintf("SAMPLE %d [%s]", idx+1, className))
			if cerr != nil || len(cropBytes) == 0 {
				continue
			}
			imgsB64 = append(imgsB64, base64.StdEncoding.EncodeToString(cropBytes))
			sampleRefs = append(sampleRefs, project.ClassProfileSampleRef{
				DatasetID:   smp.DatasetID,
				DatasetName: smp.DatasetName,
				ImageID:     smp.ImageID,
				FileName:    smp.FileName,
				X1:          smp.X1,
				Y1:          smp.Y1,
				X2:          smp.X2,
				Y2:          smp.Y2,
			})
		}
		if len(imgsB64) == 0 {
			res.FailedClasses[className] = "读取或解码已标注样本图片失败，无法生成视觉特征"
			continue
		}

		userPrompt := fmt.Sprintf("缺陷类别代码：%s（共提供 %d 张来自该项目已标注数据集的真实红框样本图）。请总结该类别的中文名称、外观视觉特征与区分要点，输出严格 JSON。",
			className, len(imgsB64))
		reply, cerr := s.callVLMAPIWithSystem(ctx, vlmCfg, sysPrompt, userPrompt, imgsB64, 500, disableThinking)
		if cerr != nil {
			res.FailedClasses[className] = cerr.Error()
			continue
		}
		displayName, visualDesc, tips, perr := parseClassProfileSummaryJSON(reply, className)
		if perr != nil {
			res.FailedClasses[className] = perr.Error()
			continue
		}

		cnt := len(sampleRefs)
		upserts = append(upserts, project.UpsertClassProfileInput{
			ClassName:          className,
			DisplayName:        displayName,
			VisualDescription:  visualDesc,
			DistinguishingTips: tips,
			Source:             project.ClassProfileSourceVLMAuto,
			SampleCount:        &cnt,
			SampleRefs:         sampleRefs,
			VLMPresetID:        usedPresetID,
		})
		res.GeneratedClasses = append(res.GeneratedClasses, className)
	}

	if len(upserts) > 0 {
		updated, uerr := s.projects.UpsertClassProfiles(ctx, in.ProjectID, upserts)
		if uerr != nil {
			return res, mapProjectError(uerr)
		}
		res.Profiles = updated
	}
	return res, nil
}

func mapProjectError(err error) error {
	if err == nil {
		return nil
	}
	var pe *project.Error
	if errors.As(err, &pe) {
		switch pe.Kind {
		case project.ErrNotFound:
			return &Error{Kind: ErrNotFound, Message: pe.Message}
		case project.ErrInvalid:
			return &Error{Kind: ErrInvalid, Message: pe.Message}
		case project.ErrConflict:
			return &Error{Kind: ErrConflict, Message: pe.Message}
		}
	}
	return err
}

// sampleLabeledBoxesForProjectClass collects up to limit diverse labeled boxes
// for className from the project's datasets (base VOC annotations first, then
// ready dataset review versions as fallback).
func (s *Service) sampleLabeledBoxesForProjectClass(ctx context.Context, projectID int64, className string, limit int) ([]sampledClassBox, error) {
	if limit <= 0 {
		return nil, nil
	}
	// Candidate pool size: fetch more than needed so we can diversify across datasets & directories.
	poolLimit := max(limit*6, 24)
	rows, err := s.db.Query(ctx, `SELECT di.dataset_id, d.name, di.id, di.rel_path
		FROM project_datasets pd
		JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL
		JOIN dataset_images di ON di.dataset_id = d.id
		WHERE pd.project_id = $1
			AND di.annotation_state = 'annotated'
			AND di.label_counts ? $2
			AND (di.label_counts->>$2)::int > 0
		ORDER BY (di.id % 97), di.dataset_id, di.id
		LIMIT $3`, projectID, className, poolLimit)
	if err != nil {
		return nil, err
	}
	type imgCand struct {
		datasetID   int64
		datasetName string
		imageID     int64
		relPath     string
	}
	cands := make([]imgCand, 0, poolLimit)
	for rows.Next() {
		var c imgCand
		if rows.Scan(&c.datasetID, &c.datasetName, &c.imageID, &c.relPath) == nil {
			cands = append(cands, c)
		}
	}
	rows.Close()

	collected := make([]sampledClassBox, 0, poolLimit)
	for _, c := range cands {
		detail, gerr := s.datasets.GetImage(ctx, c.datasetID, c.imageID)
		if gerr != nil {
			continue
		}
		var best *sampledClassBox
		for _, obj := range detail.Objects {
			if obj.Name != className {
				continue
			}
			bw := float64(obj.Xmax - obj.Xmin)
			bh := float64(obj.Ymax - obj.Ymin)
			if bw < 2 || bh < 2 {
				continue
			}
			area := bw * bh
			// Prefer a clear, medium-to-large defect box on each image.
			if best == nil || area > best.Area {
				best = &sampledClassBox{
					DatasetID:   c.datasetID,
					DatasetName: c.datasetName,
					ImageID:     c.imageID,
					RelPath:     c.relPath,
					FileName:    path.Base(c.relPath),
					X1:          float64(obj.Xmin),
					Y1:          float64(obj.Ymin),
					X2:          float64(obj.Xmax),
					Y2:          float64(obj.Ymax),
					Area:        area,
				}
			}
		}
		if best != nil {
			collected = append(collected, *best)
		}
	}

	// Fallback to ready dataset review versions if base VOC files have fewer than limit samples.
	if len(collected) < limit {
		seenImg := map[int64]bool{}
		seenIDs := make([]int64, 0, len(collected))
		for _, b := range collected {
			if !seenImg[b.ImageID] {
				seenImg[b.ImageID] = true
				seenIDs = append(seenIDs, b.ImageID)
			}
		}
		vrows, verr := s.db.Query(ctx, `WITH latest_ver AS (
				SELECT DISTINCT ON (di.id)
					di.dataset_id, d.name, di.id, di.rel_path, vi.objects
				FROM project_datasets pd
				JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL
				JOIN dataset_versions dv ON dv.dataset_id = d.id AND dv.status = 'ready' AND dv.deleted_at IS NULL
				JOIN dataset_version_images vi ON vi.version_id = dv.id AND vi.labels ? $2 AND (vi.labels->>$2)::int > 0
				JOIN dataset_images di ON di.dataset_id = d.id AND di.rel_path = vi.rel_path
				WHERE pd.project_id = $1 AND NOT (di.id = ANY($4::bigint[]))
				ORDER BY di.id, dv.major DESC, dv.minor DESC, dv.id DESC
			)
			SELECT dataset_id, name, id, rel_path, objects
			FROM latest_ver
			ORDER BY (id % 97), dataset_id, id
			LIMIT $3`, projectID, className, poolLimit, seenIDs)
		if verr == nil {
			for vrows.Next() {
				var (
					did, iid int64
					dname    string
					relPath  string
					objsRaw  []byte
				)
				if vrows.Scan(&did, &dname, &iid, &relPath, &objsRaw) != nil || seenImg[iid] {
					continue
				}
				var objs []struct {
					Name string `json:"name"`
					Xmin int    `json:"xmin"`
					Ymin int    `json:"ymin"`
					Xmax int    `json:"xmax"`
					Ymax int    `json:"ymax"`
				}
				if json.Unmarshal(objsRaw, &objs) != nil {
					continue
				}
				var best *sampledClassBox
				for _, obj := range objs {
					if obj.Name != className {
						continue
					}
					bw := float64(obj.Xmax - obj.Xmin)
					bh := float64(obj.Ymax - obj.Ymin)
					if bw < 2 || bh < 2 {
						continue
					}
					area := bw * bh
					if best == nil || area > best.Area {
						best = &sampledClassBox{
							DatasetID:   did,
							DatasetName: dname,
							ImageID:     iid,
							RelPath:     relPath,
							FileName:    path.Base(relPath),
							X1:          float64(obj.Xmin),
							Y1:          float64(obj.Ymin),
							X2:          float64(obj.Xmax),
							Y2:          float64(obj.Ymax),
							Area:        area,
						}
					}
				}
				if best != nil {
					seenImg[iid] = true
					collected = append(collected, *best)
				}
			}
			vrows.Close()
		}
	}

	if len(collected) <= limit {
		return collected, nil
	}

	// Diversify across (dataset_id, folder) and prefer boxes with clear visible area.
	sort.Slice(collected, func(i, j int) bool {
		return collected[i].Area > collected[j].Area
	})
	chosen := make([]sampledClassBox, 0, limit)
	usedBucket := map[string]bool{}
	usedIdx := map[int]bool{}
	for i, c := range collected {
		if len(chosen) >= limit {
			break
		}
		key := fmt.Sprintf("%d:%s", c.DatasetID, path.Dir(c.RelPath))
		if !usedBucket[key] {
			usedBucket[key] = true
			usedIdx[i] = true
			chosen = append(chosen, c)
		}
	}
	for i, c := range collected {
		if len(chosen) >= limit {
			break
		}
		if !usedIdx[i] {
			chosen = append(chosen, c)
		}
	}
	return chosen, nil
}

// buildClassSampleCropJPEG builds a 3x context crop around box with a crisp red
// outline and top-left sample banner for VLM visual feature summarization.
func buildClassSampleCropJPEG(src image.Image, box Box, banner string) ([]byte, error) {
	tb := src.Bounds()
	w, h := tb.Dx(), tb.Dy()
	if w <= 0 || h <= 0 {
		return nil, fmt.Errorf("图片尺寸无效")
	}
	x1 := clampInt(int(math.Round(box.X1)), 0, w-1)
	y1 := clampInt(int(math.Round(box.Y1)), 0, h-1)
	x2 := clampInt(int(math.Round(box.X2)), x1+1, w)
	y2 := clampInt(int(math.Round(box.Y2)), y1+1, h)

	bw, bh := x2-x1, y2-y1
	sideW := min(w, max(160, int(math.Round(float64(bw)*3.0))))
	sideH := min(h, max(160, int(math.Round(float64(bh)*3.0))))
	cx := (x1 + x2) / 2
	cy := (y1 + y2) / 2
	cropX1 := clampInt(cx-sideW/2, 0, max(0, w-sideW))
	cropY1 := clampInt(cy-sideH/2, 0, max(0, h-sideH))
	cropX2 := min(w, cropX1+sideW)
	cropY2 := min(h, cropY1+sideH)
	cropRect := image.Rect(tb.Min.X+cropX1, tb.Min.Y+cropY1, tb.Min.X+cropX2, tb.Min.Y+cropY2)
	cw, ch := max(1, cropRect.Dx()), max(1, cropRect.Dy())

	targetH := 512
	targetW := max(64, int(math.Round(float64(cw)*float64(targetH)/float64(ch))))
	if targetW > 1280 {
		targetW = 1280
		targetH = max(64, int(math.Round(float64(ch)*float64(targetW)/float64(cw))))
	}
	dst := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
	xdraw.BiLinear.Scale(dst, dst.Bounds(), src, cropRect, xdraw.Over, nil)

	rx1 := clampInt(int(math.Round(float64(x1-cropX1)/float64(cw)*float64(targetW))), 0, targetW-1)
	ry1 := clampInt(int(math.Round(float64(y1-cropY1)/float64(ch)*float64(targetH))), 0, targetH-1)
	rx2 := clampInt(int(math.Round(float64(x2-cropX1)/float64(cw)*float64(targetW))), rx1+1, targetW)
	ry2 := clampInt(int(math.Round(float64(y2-cropY1)/float64(ch)*float64(targetH))), ry1+1, targetH)
	drawRectOutline(dst, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)
	drawImageBanner(dst, banner)
	return encodeJPEGBytes(dst, 90)
}

func parseClassProfileSummaryJSON(reply, fallbackName string) (displayName, visualDesc, tips string, err error) {
	cleaned := cleanJSONText(reply)
	var obj map[string]any
	start := strings.IndexByte(cleaned, '{')
	end := strings.LastIndexByte(cleaned, '}')
	if start >= 0 && end > start {
		_ = json.Unmarshal([]byte(cleaned[start:end+1]), &obj)
	}
	if obj == nil {
		cands := extractJSONObjectCandidates(cleaned)
		slices.Reverse(cands)
		for _, c := range cands {
			var m map[string]any
			if json.Unmarshal([]byte(c), &m) == nil && m != nil {
				obj = m
				break
			}
		}
	}
	if obj == nil {
		return "", "", "", fmt.Errorf("VLM 类别特征总结返回非法 JSON：%s", truncateString(reply, 200))
	}
	if s, ok := obj["display_name"].(string); ok {
		displayName = strings.TrimSpace(s)
	}
	if s, ok := obj["visual_description"].(string); ok {
		visualDesc = strings.TrimSpace(s)
	}
	if s, ok := obj["distinguishing_tips"].(string); ok {
		tips = strings.TrimSpace(s)
	}
	if displayName == "" {
		displayName = fallbackName
	}
	if visualDesc == "" {
		return "", "", "", fmt.Errorf("VLM 未返回类别 %s 的视觉特征描述", fallbackName)
	}
	return displayName, visualDesc, tips, nil
}
