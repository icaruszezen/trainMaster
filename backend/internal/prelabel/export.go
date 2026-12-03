package prelabel

import (
	"archive/zip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
)

// CreateExport creates a temporary 1-hour download ticket for a job's full ZIP archive.
func (s *Service) CreateExport(ctx context.Context, jobID int64) (ExportTicket, error) {
	return s.CreateExportWithOptions(ctx, jobID, "all")
}

// CreateExportWithOptions creates a download ticket scoped by what: all | coco | yolo | masks | report.
func (s *Service) CreateExportWithOptions(ctx context.Context, jobID int64, what string) (ExportTicket, error) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return ExportTicket{}, err
	}
	if j.Status != StatusSucceeded && j.Counts.TargetDone == 0 {
		return ExportTicket{}, &Error{Kind: ErrConflict, Message: "预标注任务还没有可导出的结果"}
	}
	mode := strings.ToLower(strings.TrimSpace(what))
	switch mode {
	case "", "all":
		mode = "all"
	case "coco", "yolo", "masks", "report":
	default:
		return ExportTicket{}, &Error{Kind: ErrBadRequest, Message: "what 参数只能是 all、coco、yolo、masks 或 report"}
	}

	tok := randomToken()
	expires := s.clock().UTC().Add(exportTicketTTL)
	fileName := fmt.Sprintf("prelabel-job-%d-coco-masks.zip", jobID)
	switch mode {
	case "coco":
		fileName = fmt.Sprintf("prelabel-job-%d-coco.zip", jobID)
	case "yolo":
		fileName = fmt.Sprintf("prelabel-job-%d-yolo.zip", jobID)
	case "masks":
		fileName = fmt.Sprintf("prelabel-job-%d-masks.zip", jobID)
	case "report":
		fileName = fmt.Sprintf("prelabel-job-%d-report.zip", jobID)
	}

	now := s.clock().UTC()
	s.expMu.Lock()
	for k, e := range s.exports {
		if now.After(e.expiresAt) {
			delete(s.exports, k)
		}
	}
	s.exports[tok] = exportEntry{jobID: jobID, what: mode, fileName: fileName, expiresAt: expires}
	s.expMu.Unlock()

	return ExportTicket{
		URL:       fmt.Sprintf("/api/v1/prelabel/jobs/%d/exports/%s", jobID, tok),
		FileName:  fileName,
		What:      mode,
		ExpiresAt: expires,
	}, nil
}

// LookupExport validates an export ticket and returns its resolved ZIP filename
// before HTTP download headers are written.
func (s *Service) LookupExport(jobID int64, token string) (string, error) {
	s.expMu.Lock()
	entry, ok := s.exports[token]
	s.expMu.Unlock()
	if !ok || entry.jobID != jobID || s.clock().After(entry.expiresAt) {
		return "", &Error{Kind: ErrNotFound, Message: "导出链接已失效，请重新生成下载链接"}
	}
	return entry.fileName, nil
}

// StreamExport writes COCO (bbox + RLE + review_status + image_flags), YOLO (labels/*.txt + classes.txt),
// masks/*.png, heatmaps/*.png, review_panels/*.jpg, label_records.json, summary.json, and report.html
// according to the ticket's export scope (`what`).
func (s *Service) StreamExport(ctx context.Context, jobID int64, token string, w io.Writer) (string, error) {
	s.expMu.Lock()
	entry, ok := s.exports[token]
	s.expMu.Unlock()
	if !ok || entry.jobID != jobID || s.clock().After(entry.expiresAt) {
		return "", &Error{Kind: ErrNotFound, Message: "导出链接已失效，请重新生成下载链接"}
	}
	what := entry.what
	if what == "" {
		what = "all"
	}
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return "", err
	}
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, rel_path, file_name, width, height, boxes, image_verdict,
			heatmap_path, step_outputs, image_flags, pose_summary, complete_summary, vlm_records
		FROM prelabel_job_images WHERE job_id = $1 AND role = 'target' ORDER BY position`, jobID)
	if err != nil {
		return "", err
	}
	defer rows.Close()

	type cocoImage struct {
		ID              int           `json:"id"`
		FileName        string        `json:"file_name"`
		Width           int           `json:"width"`
		Height          int           `json:"height"`
		ImageVerdict    *ImageVerdict `json:"image_verdict,omitempty"`
		HeatmapFile     string        `json:"heatmap_file,omitempty"`
		MaxScore        *float64      `json:"max_score,omitempty"`
		ImageFlags      []ImageFlag   `json:"image_flags,omitempty"`
		PoseSummary     *VLMPose      `json:"pose_summary,omitempty"`
		CompleteSummary *VLMComplete  `json:"complete_summary,omitempty"`
	}
	type cocoAnn struct {
		ID           int        `json:"id"`
		ImageID      int        `json:"image_id"`
		CategoryID   int        `json:"category_id"`
		BBox         [4]float64 `json:"bbox"`
		Area         float64    `json:"area"`
		IsCrowd      int        `json:"iscrowd"`
		Score        float64    `json:"confidence"`
		Type         string     `json:"type,omitempty"`
		TypeRaw      string     `json:"type_raw,omitempty"`
		ReviewStatus string     `json:"review_status,omitempty"`
		ReviewReason string     `json:"review_reason,omitempty"`
		VLMIsDefect  *bool      `json:"vlm_is_defect,omitempty"`
		Reason       string     `json:"reason,omitempty"`
		Severity     string     `json:"severity,omitempty"`
		Sources      []string   `json:"sources,omitempty"`
		Votes        int        `json:"votes,omitempty"`
		HeatStats    *HeatStats `json:"heat_stats,omitempty"`
		Segmentation *MaskRLE   `json:"segmentation,omitempty"`
		MaskFile     string     `json:"mask_file,omitempty"`
	}
	type cocoCat struct {
		ID   int    `json:"id"`
		Name string `json:"name"`
	}

	catIDs := map[string]int{}
	catNames := []string{}
	getCat := func(name string) int {
		name = strings.TrimSpace(name)
		if name == "" {
			name = "defect"
		}
		if id, exists := catIDs[name]; exists {
			return id
		}
		catNames = append(catNames, name)
		id := len(catNames)
		catIDs[name] = id
		return id
	}

	images := []cocoImage{}
	anns := []cocoAnn{}
	maskFiles := []string{}
	heatmapFiles := []string{}
	panelFiles := []string{}
	labelRecords := map[string][]VLMBoxRecord{}
	imageFlagsSummary := map[string]any{}
	yoloLinesByFile := map[string][]string{}
	annSeq := 1
	imgSeq := 1

	for rows.Next() {
		var (
			id, did         int64
			rel             string
			fname           string
			wPtr            *int
			hPtr            *int
			boxes           []Box
			verdict         *ImageVerdict
			heatmapPath     string
			stepOutputs     map[string]json.RawMessage
			imageFlags      []ImageFlag
			poseSummary     *VLMPose
			completeSummary *VLMComplete
			vlmRecords      []VLMBoxRecord
		)
		if err := rows.Scan(&id, &did, &rel, &fname, &wPtr, &hPtr, &boxes, &verdict,
			&heatmapPath, &stepOutputs, &imageFlags, &poseSummary, &completeSummary, &vlmRecords); err != nil {
			return "", err
		}
		iw, ih := 0, 0
		if wPtr != nil {
			iw = *wPtr
		}
		if hPtr != nil {
			ih = *hPtr
		}
		maxScore, _ := extractStepAnomalyMeta(stepOutputs)
		heatmapFile := ""
		if heatmapPath != "" {
			base := path.Base(heatmapPath)
			heatmapFile = "heatmaps/" + base
			if !slices.Contains(heatmapFiles, base) {
				heatmapFiles = append(heatmapFiles, base)
			}
		}
		images = append(images, cocoImage{
			ID:              imgSeq,
			FileName:        rel,
			Width:           iw,
			Height:          ih,
			ImageVerdict:    verdict,
			HeatmapFile:     heatmapFile,
			MaxScore:        maxScore,
			ImageFlags:      imageFlags,
			PoseSummary:     poseSummary,
			CompleteSummary: completeSummary,
		})
		recKey := rel
		if _, dup := labelRecords[recKey]; dup {
			recKey = fmt.Sprintf("ds%d/%s", did, rel)
			if _, dup2 := labelRecords[recKey]; dup2 {
				recKey = fmt.Sprintf("%s#%d", recKey, imgSeq)
			}
		}
		if len(vlmRecords) > 0 {
			labelRecords[recKey] = vlmRecords
			for _, rec := range vlmRecords {
				if rec.Panel != "" {
					pb := path.Base(rec.Panel)
					if !slices.Contains(panelFiles, pb) {
						panelFiles = append(panelFiles, pb)
					}
				}
			}
		}
		flagKey := rel
		if _, dup := imageFlagsSummary[flagKey]; dup {
			flagKey = fmt.Sprintf("ds%d/%s", did, rel)
			if _, dup2 := imageFlagsSummary[flagKey]; dup2 {
				flagKey = fmt.Sprintf("%s#%d", flagKey, imgSeq)
			}
		}
		if len(imageFlags) > 0 || poseSummary != nil || completeSummary != nil {
			imageFlagsSummary[flagKey] = map[string]any{
				"pose":     poseSummary,
				"complete": completeSummary,
				"flags":    imageFlags,
			}
		}

		stem := strings.TrimSuffix(fname, path.Ext(fname))
		if stem == "" {
			stem = fmt.Sprintf("img_%d", imgSeq)
		}
		var yoloLines []string
		for _, b := range boxes {
			if b.Rejected {
				continue
			}
			bw := math.Max(0, b.X2-b.X1)
			bh := math.Max(0, b.Y2-b.Y1)
			area := b.MaskArea
			if area <= 0 {
				area = bw * bh
			}
			catID := getCat(b.Label)
			sources := b.Sources
			if len(sources) == 0 && b.SourceModel != "" {
				sources = []string{b.SourceModel}
			}
			ann := cocoAnn{
				ID:           annSeq,
				ImageID:      imgSeq,
				CategoryID:   catID,
				BBox:         [4]float64{math.Round(b.X1*100) / 100, math.Round(b.Y1*100) / 100, math.Round(bw*100) / 100, math.Round(bh*100) / 100},
				Area:         math.Round(area*100) / 100,
				IsCrowd:      0,
				Score:        b.Score,
				Type:         b.Label,
				ReviewStatus: b.ReviewStatus,
				Sources:      sources,
				HeatStats:    b.HeatStats,
				Segmentation: b.MaskRLE,
			}
			if b.VLM != nil {
				ann.TypeRaw = b.VLM.TypeRaw
				ann.Reason = b.VLM.Reason
				ann.ReviewReason = b.VLM.Reason
				ann.Severity = b.VLM.Severity
				ann.Votes = b.VLM.Votes
				v := b.VLM.IsDefect
				ann.VLMIsDefect = &v
				if ann.ReviewStatus == "" {
					ann.ReviewStatus = b.VLM.ReviewStatus
				}
			}
			if b.MaskPath != "" {
				ann.MaskFile = "masks/" + path.Base(b.MaskPath)
				if !slices.Contains(maskFiles, path.Base(b.MaskPath)) {
					maskFiles = append(maskFiles, path.Base(b.MaskPath))
				}
			}
			anns = append(anns, ann)
			annSeq++

			// Standard YOLO normalized format: <class_id 0-based> <cx> <cy> <w> <h>
			if iw > 0 && ih > 0 && bw > 0 && bh > 0 {
				cx := clampFloat((b.X1+bw/2.0)/float64(iw), 0, 1)
				cy := clampFloat((b.Y1+bh/2.0)/float64(ih), 0, 1)
				nw := clampFloat(bw/float64(iw), 0, 1)
				nh := clampFloat(bh/float64(ih), 0, 1)
				yoloLines = append(yoloLines, fmt.Sprintf("%d %.6f %.6f %.6f %.6f", catID-1, cx, cy, nw, nh))
			}
		}
		yoloKey := fmt.Sprintf("yolo/labels/%s.txt", stem)
		if _, dup := yoloLinesByFile[yoloKey]; dup {
			yoloKey = fmt.Sprintf("yolo/labels/%s_%d.txt", stem, imgSeq)
		}
		yoloLinesByFile[yoloKey] = yoloLines
		imgSeq++
	}
	if err := rows.Err(); err != nil {
		return "", err
	}

	cats := make([]cocoCat, len(catNames))
	for i, name := range catNames {
		cats[i] = cocoCat{ID: i + 1, Name: name}
	}

	zw := zip.NewWriter(w)

	// 1. coco.json (included in all, coco)
	if what == "all" || what == "coco" {
		cocoData, err := json.MarshalIndent(map[string]any{
			"images":      images,
			"annotations": anns,
			"categories":  cats,
		}, "", "  ")
		if err != nil {
			_ = zw.Close()
			return "", err
		}
		if fw, err := zw.Create("coco.json"); err == nil {
			_, _ = fw.Write(cocoData)
		}
	}

	// 2. yolo/classes.txt + yolo/labels/*.txt (included in all, yolo)
	if what == "all" || what == "yolo" {
		if fw, err := zw.Create("yolo/classes.txt"); err == nil && len(catNames) > 0 {
			_, _ = fw.Write([]byte(strings.Join(catNames, "\n") + "\n"))
		}
		keys := make([]string, 0, len(yoloLinesByFile))
		for k := range yoloLinesByFile {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			if fw, err := zw.Create(k); err == nil {
				lines := yoloLinesByFile[k]
				if len(lines) > 0 {
					_, _ = fw.Write([]byte(strings.Join(lines, "\n") + "\n"))
				}
			}
		}
	}

	// 3. summary.json & label_records.json (included in all, coco, report)
	if what == "all" || what == "coco" || what == "report" {
		sumData, err := json.MarshalIndent(map[string]any{
			"job_id":          j.ID,
			"job_name":        j.Name,
			"preset_key":      j.PresetKey,
			"counts":          j.Counts,
			"summary":         j.Summary,
			"data_check":      j.DataCheck,
			"calibration":     j.Calibration,
			"funnel":          j.Funnel,
			"vlm_image_flags": imageFlagsSummary,
		}, "", "  ")
		if err == nil {
			if fw, err := zw.Create("summary.json"); err == nil {
				_, _ = fw.Write(sumData)
			}
		}
		if len(labelRecords) > 0 {
			if recData, err := json.MarshalIndent(labelRecords, "", "  "); err == nil {
				if fw, err := zw.Create("label_records.json"); err == nil {
					_, _ = fw.Write(recData)
				}
			}
		}
	}

	// 4. masks/*.png (included in all, masks)
	if what == "all" || what == "masks" {
		masksDir := filepath.Join(s.jobDir(jobID), "masks")
		for _, mf := range maskFiles {
			full := filepath.Join(masksDir, mf)
			data, rerr := os.ReadFile(full)
			if rerr != nil {
				continue
			}
			if fw, err := zw.Create("masks/" + mf); err == nil {
				_, _ = fw.Write(data)
			}
		}
	}

	// 5. heatmaps/*.png (included in all)
	if what == "all" {
		heatmapsDir := filepath.Join(s.jobDir(jobID), "heatmaps")
		for _, hf := range heatmapFiles {
			full := filepath.Join(heatmapsDir, hf)
			data, rerr := os.ReadFile(full)
			if rerr != nil {
				continue
			}
			if fw, err := zw.Create("heatmaps/" + hf); err == nil {
				_, _ = fw.Write(data)
			}
		}
	}

	// 6. review_panels/*.jpg (included in all, report)
	if what == "all" || what == "report" {
		panelsDir := filepath.Join(s.jobDir(jobID), "review_panels")
		for _, pf := range panelFiles {
			full := filepath.Join(panelsDir, pf)
			data, rerr := os.ReadFile(full)
			if rerr != nil {
				continue
			}
			if fw, err := zw.Create("review_panels/" + pf); err == nil {
				_, _ = fw.Write(data)
			}
		}
	}

	// 7. report.html (included in all, report)
	if what == "all" || what == "report" {
		if htmlBytes, rerr := s.RenderJobHTMLReport(ctx, jobID); rerr == nil && len(htmlBytes) > 0 {
			if fw, err := zw.Create("report.html"); err == nil {
				_, _ = fw.Write(htmlBytes)
			}
		}
	}

	if err := zw.Close(); err != nil {
		return "", err
	}
	return entry.fileName, nil
}
