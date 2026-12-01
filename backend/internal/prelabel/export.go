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

// CreateExport creates a temporary 1-hour download ticket for a job's COCO + RLE + masks ZIP.
func (s *Service) CreateExport(ctx context.Context, jobID int64) (ExportTicket, error) {
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return ExportTicket{}, err
	}
	if j.Status != StatusSucceeded && j.Counts.TargetDone == 0 {
		return ExportTicket{}, &Error{Kind: ErrConflict, Message: "预标注任务还没有可导出的结果"}
	}
	tok := randomToken()
	expires := s.clock().UTC().Add(exportTicketTTL)
	fileName := fmt.Sprintf("prelabel-job-%d-coco-masks.zip", jobID)

	s.expMu.Lock()
	s.exports[tok] = exportEntry{jobID: jobID, fileName: fileName, expiresAt: expires}
	s.expMu.Unlock()

	return ExportTicket{
		URL:       fmt.Sprintf("/api/v1/prelabel/jobs/%d/exports/%s", jobID, tok),
		FileName:  fileName,
		ExpiresAt: expires,
	}, nil
}

// StreamExport writes coco.json (with bbox + RLE segmentation + VLM fields + heatmap metadata),
// masks/*.png, heatmaps/*.png, and summary.json as a streaming ZIP archive to w.
func (s *Service) StreamExport(ctx context.Context, jobID int64, token string, w io.Writer) (string, error) {
	s.expMu.Lock()
	entry, ok := s.exports[token]
	s.expMu.Unlock()
	if !ok || entry.jobID != jobID || s.clock().After(entry.expiresAt) {
		return "", &Error{Kind: ErrNotFound, Message: "导出链接已失效，请重新生成下载链接"}
	}
	j, err := s.GetJob(ctx, jobID)
	if err != nil {
		return "", err
	}
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, rel_path, file_name, width, height, boxes, image_verdict, heatmap_path, step_outputs
		FROM prelabel_job_images WHERE job_id = $1 AND role = 'target' ORDER BY position`, jobID)
	if err != nil {
		return "", err
	}
	defer rows.Close()

	type cocoImage struct {
		ID           int           `json:"id"`
		FileName     string        `json:"file_name"`
		Width        int           `json:"width"`
		Height       int           `json:"height"`
		ImageVerdict *ImageVerdict `json:"image_verdict,omitempty"`
		HeatmapFile  string        `json:"heatmap_file,omitempty"`
		MaxScore     *float64      `json:"max_score,omitempty"`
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
		Reason       string     `json:"reason,omitempty"`
		Severity     string     `json:"severity,omitempty"`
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
	annSeq := 1
	imgSeq := 1

	for rows.Next() {
		var (
			id, did     int64
			rel         string
			fname       string
			wPtr        *int
			hPtr        *int
			boxes       []Box
			verdict     *ImageVerdict
			heatmapPath string
			stepOutputs map[string]json.RawMessage
		)
		if err := rows.Scan(&id, &did, &rel, &fname, &wPtr, &hPtr, &boxes, &verdict, &heatmapPath, &stepOutputs); err != nil {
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
			ID:           imgSeq,
			FileName:     rel,
			Width:        iw,
			Height:       ih,
			ImageVerdict: verdict,
			HeatmapFile:  heatmapFile,
			MaxScore:     maxScore,
		})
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
			ann := cocoAnn{
				ID:           annSeq,
				ImageID:      imgSeq,
				CategoryID:   getCat(b.Label),
				BBox:         [4]float64{math.Round(b.X1*100) / 100, math.Round(b.Y1*100) / 100, math.Round(bw*100) / 100, math.Round(bh*100) / 100},
				Area:         math.Round(area*100) / 100,
				IsCrowd:      0,
				Score:        b.Score,
				Type:         b.Label,
				Segmentation: b.MaskRLE,
			}
			if b.VLM != nil {
				ann.TypeRaw = b.VLM.TypeRaw
				ann.Reason = b.VLM.Reason
				ann.Severity = b.VLM.Severity
			}
			if b.MaskPath != "" {
				ann.MaskFile = "masks/" + path.Base(b.MaskPath)
				if !slices.Contains(maskFiles, path.Base(b.MaskPath)) {
					maskFiles = append(maskFiles, path.Base(b.MaskPath))
				}
			}
			anns = append(anns, ann)
			annSeq++
		}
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
	defer zw.Close()

	// 1. coco.json
	cocoData, err := json.MarshalIndent(map[string]any{
		"images":      images,
		"annotations": anns,
		"categories":  cats,
	}, "", "  ")
	if err != nil {
		return "", err
	}
	if fw, err := zw.Create("coco.json"); err == nil {
		_, _ = fw.Write(cocoData)
	}

	// 2. summary.json
	sumData, err := json.MarshalIndent(map[string]any{
		"job_id":     j.ID,
		"job_name":   j.Name,
		"preset_key": j.PresetKey,
		"counts":     j.Counts,
		"summary":    j.Summary,
	}, "", "  ")
	if err == nil {
		if fw, err := zw.Create("summary.json"); err == nil {
			_, _ = fw.Write(sumData)
		}
	}

	// 3. masks/*.png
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

	// 4. heatmaps/*.png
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

	return entry.fileName, nil
}
