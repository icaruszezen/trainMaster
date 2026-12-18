package prelabel

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func makeTestMaskPNG(t *testing.T, w, h int, rects [][4]int) []byte {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, w, h))
	for _, r := range rects {
		for y := r[1]; y < r[3]; y++ {
			for x := r[0]; x < r[2]; x++ {
				if x >= 0 && x < w && y >= 0 && y < h {
					img.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func TestExtractVisMaskAndMinCoreRatio(t *testing.T) {
	const h, w = 40, 40
	vals := make([]float32, h*w)
	// Region A: tall crisp hotspot around (10,10) with value 10.0 (narrow strong core)
	for y := 6; y < 14; y++ {
		for x := 6; x < 14; x++ {
			vals[y*w+x] = 6.0
		}
	}
	for y := 8; y < 12; y++ {
		for x := 8; x < 12; x++ {
			vals[y*w+x] = 10.0 // core >= 8.0 covers 16/64 = 0.25 >= 0.20
		}
	}
	// Region B: broad warm plateau around (28,28) with a tiny single-pixel spike (core ratio < 0.20)
	for y := 22; y < 34; y++ {
		for x := 22; x < 34; x++ {
			vals[y*w+x] = 5.5
		}
	}
	vals[28*w+28] = 10.0 // only 1/144 = 0.007 < 0.20!

	hm := RawHeatmap{Height: h, Width: w, Values: vals}

	// 1. min_core_ratio=0.20 keeps Region A and rejects Region B's spike!
	boxes, masks, err := ExtractBoxesFromRawHeatmap(hm, 400, 400, HeatmapExtractOptions{
		Threshold:    5.0,
		PeakWindow:   3,
		HeatRatio:    0.80,
		MinCoreRatio: 0.20,
		DefaultLabel: "defect",
		Post:         BoxPostprocessOptions{MinArea: 10, MaxBoxes: 10},
	})
	if err != nil {
		t.Fatalf("ExtractBoxesFromRawHeatmap: %v", err)
	}
	if len(boxes) != 1 || len(masks) != 1 {
		t.Fatalf("expected 1 box passing min_core_ratio=0.20, got %d (%+v)", len(boxes), boxes)
	}
	if boxes[0].X1 > 150 || boxes[0].Y1 > 150 {
		t.Fatalf("expected Region A near top-left, got %+v", boxes[0])
	}

	// 2. vis extraction: min-max 0..255 with vis_thr=200 keeps pixels >= 10*(200/255)=7.84
	visMask, err := ExtractVisMaskFromRawHeatmap(hm, 40, 40, 200)
	if err != nil {
		t.Fatalf("ExtractVisMaskFromRawHeatmap: %v", err)
	}
	if len(visMask) != 40*40 {
		t.Fatalf("unexpected visMask len %d", len(visMask))
	}
	if visMask[10*40+10] != 1 {
		t.Fatalf("expected hotspot (10,10) to be foreground in vis mask")
	}
	if visMask[0] != 0 {
		t.Fatalf("expected background (0,0) to be 0 in vis mask")
	}
	if visMask[6*40+6] != 0 {
		t.Fatalf("expected 6.0 (mapped ~153 < 200) to be 0 in vis mask")
	}
}

func TestMergeMultiBranchResultsAllStrategies(t *testing.T) {
	maskDir := t.TempDir()
	const w, h = 100, 100
	// Branch 1 (mask): [10..30, 10..30]
	// Branch 2 (heat): [20..40, 10..30] (overlaps Branch 1 in [20..30, 10..30]) + [70..85, 70..85]
	// Branch 3 (vis):  [60..90, 10..30]
	m1Path := "b1.png"
	m2aPath := "b2a.png"
	m2bPath := "b2b.png"
	m3Path := "b3.png"
	if err := os.WriteFile(filepath.Join(maskDir, m1Path), makeTestMaskPNG(t, w, h, [][4]int{{10, 10, 30, 30}}), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(maskDir, m2aPath), makeTestMaskPNG(t, w, h, [][4]int{{20, 10, 40, 30}}), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(maskDir, m2bPath), makeTestMaskPNG(t, w, h, [][4]int{{70, 70, 85, 85}}), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(maskDir, m3Path), makeTestMaskPNG(t, w, h, [][4]int{{60, 10, 90, 30}}), 0o644); err != nil {
		t.Fatal(err)
	}

	branches := [][]Box{
		{{X1: 10, Y1: 10, X2: 30, Y2: 30, Label: "scratch", Score: 0.9, MaskPath: m1Path}},
		{
			{X1: 20, Y1: 10, X2: 40, Y2: 30, Label: "scratch", Score: 0.7, MaskPath: m2aPath},
			{X1: 70, Y1: 70, X2: 85, Y2: 85, Label: "dent", Score: 0.65, MaskPath: m2bPath},
		},
		{{X1: 60, Y1: 10, X2: 90, Y2: 30, Label: "stain", Score: 0.8, MaskPath: m3Path}},
	}
	branchNames := []string{"mask", "heat", "vis"}
	visOff := map[string]bool{"boxes_1": true, "boxes_2": true, "boxes_3": false}
	allOn := map[string]bool{"boxes_1": true, "boxes_2": true, "boxes_3": true}

	// 1. mask_union with vis disabled: [10..40, 10..30] merged into 1 connected component + [70..85, 70..85] => 2 boxes!
	boxesUnion, pngsUnion := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "mask_union",
		"min_area":       20,
		"enabled_inputs": visOff,
	})
	if len(boxesUnion) != 2 || len(pngsUnion) != 2 {
		t.Fatalf("expected 2 merged union boxes (vis excluded), got %d: %+v", len(boxesUnion), boxesUnion)
	}
	if math.Abs(boxesUnion[0].X1-10) > 1 || math.Abs(boxesUnion[0].X2-40) > 1 {
		t.Fatalf("expected merged union component [10..40], got %+v", boxesUnion[0])
	}
	if boxesUnion[0].MaskRLE == nil || boxesUnion[0].MaskArea != 600 {
		t.Fatalf("expected union mask area 30*20=600 and RLE, got area=%v rle=%v", boxesUnion[0].MaskArea, boxesUnion[0].MaskRLE != nil)
	}

	// 2. mask_intersection with mask + heat enabled: only overlap [20..30, 10..30] (area 200) survives!
	boxesInter, pngsInter := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "mask_intersection",
		"min_area":       20,
		"enabled_inputs": visOff,
	})
	if len(boxesInter) != 1 || len(pngsInter) != 1 {
		t.Fatalf("expected 1 intersection box, got %d: %+v", len(boxesInter), boxesInter)
	}
	if math.Abs(boxesInter[0].X1-20) > 1 || math.Abs(boxesInter[0].X2-30) > 1 || boxesInter[0].MaskArea != 200 {
		t.Fatalf("expected intersection [20..30, 10..30] area 200, got %+v", boxesInter[0])
	}

	// 3. Enabling vis branch adds third component in mask_union => 3 boxes!
	boxesAll3, _ := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "mask_union",
		"min_area":       20,
		"enabled_inputs": allOn,
	})
	if len(boxesAll3) != 3 {
		t.Fatalf("expected 3 union boxes when vis enabled, got %d", len(boxesAll3))
	}

	// 4. Box-level concat / nms / wbf
	boxesConcat, _ := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "concat",
		"enabled_inputs": allOn,
	})
	if len(boxesConcat) != 4 {
		t.Fatalf("concat expected 4 boxes, got %d", len(boxesConcat))
	}
	boxesNMS, _ := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "nms",
		"iou_threshold":  0.2,
		"enabled_inputs": allOn,
	})
	if len(boxesNMS) != 3 {
		t.Fatalf("nms expected 3 boxes (overlap IoU=0.33 suppressed at 0.2), got %d", len(boxesNMS))
	}
	boxesWBF, _ := MergeMultiBranchResults(branches, branchNames, maskDir, nil, 0, w, h, map[string]any{
		"strategy":       "wbf",
		"iou_threshold":  0.2,
		"enabled_inputs": allOn,
	})
	if len(boxesWBF) != 3 {
		t.Fatalf("wbf expected 3 fused boxes, got %d", len(boxesWBF))
	}
}

func TestTriageMergeDeduplicatesWhilePreservingProvenance(t *testing.T) {
	branches := [][]Box{
		{
			// VLM-confirmed box from bucket B
			{
				X1: 10, Y1: 10, X2: 70, Y2: 70, Label: "KeShang", Score: 0.72, SourceModel: ModelYOLO,
				VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.88},
			},
			// Tightly nested lower-score duplicate box (IoA = 1.0 >= 0.80)
			{X1: 25, Y1: 25, X2: 45, Y2: 45, Label: "Zang", Score: 0.20, SourceModel: ModelYOLO},
		},
		{
			// Overlapping anomaly box from bucket C (higher raw score, but unreviewed -> VLM-confirmed wins, provenance merged)
			{X1: 12, Y1: 11, X2: 68, Y2: 69, Label: "Other", Score: 0.81, SourceModel: ModelDINOv2},
			// Separate distinct defect
			{X1: 150, Y1: 150, X2: 190, Y2: 190, Label: "Other", Score: 0.66, SourceModel: ModelDINOv2},
		},
	}
	names := []string{"桶 B · 灰带漏检", "桶 C · 零框深挖"}
	allOn := map[string]any{"boxes_1": true, "boxes_2": true}

	// triage_merge deduplicates overlapping & nested duplicates while merging provenance tags.
	merged, _ := MergeMultiBranchResults(branches, names, "", nil, 0.5, 256, 256, map[string]any{
		"strategy":       "concat",
		"triage_merge":   true,
		"iou_threshold":  0.50,
		"contain_thr":    0.80,
		"enabled_inputs": allOn,
	})
	if len(merged) != 2 {
		t.Fatalf("expected 2 deduplicated boxes in triage_merge, got %d: %+v", len(merged), merged)
	}
	if merged[0].Label != "KeShang" {
		t.Fatalf("expected VLM-confirmed KeShang box to take priority, got %+v", merged[0])
	}
	hasB, hasC := false, false
	for _, src := range merged[0].Sources {
		if src == "桶 B · 灰带漏检" {
			hasB = true
		}
		if src == "桶 C · 零框深挖" {
			hasC = true
		}
	}
	if !hasB || !hasC {
		t.Fatalf("expected merged triage provenance from both branches, got sources=%v", merged[0].Sources)
	}

	// Explicit zero/negative iou_threshold disables triage dedup cleanly without requiring contain_thr=0.
	rawOut, _ := MergeMultiBranchResults(branches, names, "", nil, 0.5, 256, 256, map[string]any{
		"strategy":       "triage_merge",
		"iou_threshold":  0.0,
		"enabled_inputs": allOn,
	})
	if len(rawOut) != 4 {
		t.Fatalf("expected 4 raw boxes when triage iou_threshold=0, got %d", len(rawOut))
	}

	// Plain concat with iou_threshold=0 must NOT silently trigger containment dedup.
	concatZeroOut, _ := MergeMultiBranchResults(branches, names, "", nil, 0.5, 256, 256, map[string]any{
		"strategy":       "concat",
		"iou_threshold":  0.0,
		"enabled_inputs": allOn,
	})
	if len(concatZeroOut) != 4 {
		t.Fatalf("expected plain concat with iou_threshold=0 to keep all 4 boxes, got %d", len(concatZeroOut))
	}

	// Rejected or VLM-conflict heterogeneous boxes must NOT leak their SourceModel onto an active YOLO box.
	dedupNoLeak := DedupTriageBoxes([]Box{
		{
			X1: 10, Y1: 10, X2: 60, Y2: 60, Label: "Other", Score: 0.14, SourceModel: ModelYOLO,
			Sources: []string{"桶 B · 灰带漏检"},
			VLM:     &VLMBoxVerdict{IsDefect: true, Confidence: 0.85},
		},
		{
			X1: 12, Y1: 12, X2: 58, Y2: 58, Label: "Other", Score: 0.80, SourceModel: ModelDINOv2,
			ReviewStatus: ReviewStatusVLMConflict,
			VLM:          &VLMBoxVerdict{IsDefect: false, ReviewStatus: ReviewStatusVLMConflict},
		},
		{
			X1: 11, Y1: 11, X2: 59, Y2: 59, Label: "Other", Score: 0.90, SourceModel: ModelAnomalib,
			Rejected: true,
		},
	}, 0.50, 0.80)
	if len(dedupNoLeak) != 1 {
		t.Fatalf("expected 1 kept active box, got %d: %+v", len(dedupNoLeak), dedupNoLeak)
	}
	if hasHeterogeneousBoxSource(dedupNoLeak) {
		t.Fatalf("rejected/vlm_conflict heterogeneous boxes must not inject heterogeneous provenance onto active YOLO box: sources=%v", dedupNoLeak[0].Sources)
	}
}

func TestResolveDisabledDAGStepsAutoSkipsExclusiveBranches(t *testing.T) {
	intPtr := func(v int) *int { return &v }
	makeSteps := func(enabled map[string]any) []PipelineStep {
		return []PipelineStep{
			{StepIndex: 0, NodeKey: "py_prep", Model: ModelOpenCV, ProcessOKSamples: true},
			{StepIndex: 1, NodeKey: "anom", Model: ModelAnomalib, ImageSourceStep: intPtr(0), OKSamplesSourceStep: intPtr(0)},
			{StepIndex: 2, NodeKey: "py_sam_prompt", Model: ModelOpenCV, ImageSourceStep: intPtr(0), HeatmapSourceStep: intPtr(1)},
			{StepIndex: 3, NodeKey: "sam3", Model: ModelSAM3, ImageSourceStep: intPtr(0), BoxesSourceStep: intPtr(2), MasksSourceStep: intPtr(2)},
			{StepIndex: 4, NodeKey: "py_heat", Model: ModelOpenCV, ImageSourceStep: intPtr(0), HeatmapSourceStep: intPtr(1)},
			{StepIndex: 5, NodeKey: "py_vis", Model: ModelOpenCV, ImageSourceStep: intPtr(0), HeatmapSourceStep: intPtr(1)},
			{
				StepIndex: 6, NodeKey: "merge", Model: ModelResultMerge,
				MergeSourceSteps:  []int{3, 4, 5},
				MergeSourceLabels: []string{"mask", "heat", "vis"},
				Params:            map[string]any{"strategy": "mask_union", "enabled_inputs": enabled},
			},
			{StepIndex: 7, NodeKey: "filter", Model: ModelBoxFilter, BoxesSourceStep: intPtr(6)},
			{StepIndex: 8, NodeKey: "vlm", Model: ModelVLM, BoxesSourceStep: intPtr(7)},
		}
	}

	// Case 1: vis disabled -> only step 5 disabled.
	s1 := makeSteps(map[string]any{"boxes_1": true, "boxes_2": true, "boxes_3": false})
	ResolveDisabledDAGSteps(s1)
	for i, st := range s1 {
		wantDisabled := i == 5
		if st.Disabled != wantDisabled {
			t.Errorf("case 1 step %d (%s): disabled=%v want %v", i, st.NodeKey, st.Disabled, wantDisabled)
		}
	}

	// Case 2: mask disabled, heat & vis enabled -> BOTH py_sam_prompt (2) AND sam3 (3) skipped, shared prep (0) & anom (1) stay active!
	s2 := makeSteps(map[string]any{"boxes_1": false, "boxes_2": true, "boxes_3": true})
	ResolveDisabledDAGSteps(s2)
	for i, st := range s2 {
		wantDisabled := i == 2 || i == 3
		if st.Disabled != wantDisabled {
			t.Errorf("case 2 step %d (%s): disabled=%v want %v", i, st.NodeKey, st.Disabled, wantDisabled)
		}
	}
}

func TestRunResultMergeStepAndMultiSourceRecomputeEndToEnd(t *testing.T) {
	env := newIntegrationEnv(t, nil)
	svc := env.svc
	ctx := context.Background()

	// Create dataset + 1 target image via integration helper, normalized to 100x100.
	dsID, ids := env.addDatasetWithImages(t, "ds_merge_test", "ds_merge_test", []string{"ng_01.png"})
	imgID := ids["ng_01.png"]
	if _, err := env.db.Pool.Exec(ctx, `UPDATE dataset_images SET width = 100, height = 100 WHERE id = $1`, imgID); err != nil {
		t.Fatalf("update dataset_image size: %v", err)
	}

	intPtr := func(v int) *int { return &v }
	pipelineSteps := []PipelineStep{
		{StepIndex: 0, NodeKey: "anom", Model: ModelAnomalib},
		{StepIndex: 1, NodeKey: "sam3", Model: ModelSAM3, BoxesSourceStep: intPtr(0)},
		{StepIndex: 2, NodeKey: "py_heat", Model: ModelOpenCV, HeatmapSourceStep: intPtr(0)},
		{StepIndex: 3, NodeKey: "py_vis", Model: ModelOpenCV, HeatmapSourceStep: intPtr(0), Disabled: true},
		{
			StepIndex:         4,
			NodeKey:           "merge",
			Model:             ModelResultMerge,
			HeatmapSourceStep: intPtr(0),
			MergeSourceSteps:  []int{1, 2, 3},
			MergeSourceLabels: []string{"mask", "heat", "vis"},
			Params: map[string]any{
				"strategy":       "mask_union",
				"min_area":       20,
				"enabled_inputs": map[string]any{"boxes_1": true, "boxes_2": true, "boxes_3": false},
			},
		},
	}
	summary := JobSummary{
		Steps: []StepSummary{
			{StepIndex: 0, Model: ModelAnomalib, Status: StatusSucceeded},
			{StepIndex: 1, Model: ModelSAM3, Status: StatusSucceeded},
			{StepIndex: 2, Model: ModelOpenCV, Status: StatusSucceeded},
			{StepIndex: 3, Model: ModelOpenCV, Status: StatusSkipped},
			{StepIndex: 4, Model: ModelResultMerge, Status: StatusRunning},
		},
		LabelCounts: map[string]int{},
	}
	cal := CalibrationInfo{Threshold: 5.0, EffectiveThreshold: 5.0, Multiplier: 1.0}

	var jobID int64
	if err := env.db.Pool.QueryRow(ctx, `
		INSERT INTO prelabel_jobs (
			name, description, preset_key, input_box_source, pipeline,
			status, current_step_index, progress_total, summary, calibration
		) VALUES ('merge_e2e', '', 'industrial_autolabel_3branch_py', $1, $2, 'running', 4, 1, $3, $4) RETURNING id
	`, InputBoxSource{Kind: BoxSourceNone}, pipelineSteps, summary, cal).Scan(&jobID); err != nil {
		t.Fatalf("insert job: %v", err)
	}
	if _, err := env.db.Pool.Exec(ctx, `
		INSERT INTO prelabel_job_datasets (job_id, dataset_id, position, dataset_name, ok_all)
		VALUES ($1, $2, 0, 'ds_merge_test', false)
	`, jobID, dsID); err != nil {
		t.Fatalf("insert job dataset: %v", err)
	}

	// Write raw heatmap + branch masks into job artifact directory.
	maskDir := filepath.Join(svc.jobDir(jobID), "masks")
	rawDir := filepath.Join(svc.jobDir(jobID), "raw_heatmaps")
	if err := os.MkdirAll(maskDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(rawDir, 0o755); err != nil {
		t.Fatal(err)
	}
	mMaskFile := "img_1_step_1_box_0.png"
	mHeatFile := "img_1_step_2_box_0.png"
	if err := os.WriteFile(filepath.Join(maskDir, mMaskFile), makeTestMaskPNG(t, 100, 100, [][4]int{{10, 10, 30, 30}}), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(maskDir, mHeatFile), makeTestMaskPNG(t, 100, 100, [][4]int{{20, 10, 40, 30}}), 0o644); err != nil {
		t.Fatal(err)
	}

	// Raw heatmap with hotspot at [60..80, 60..80] (score=10) and [15..35, 10..30] (score=9)
	vals := make([]float32, 100*100)
	for y := 10; y < 30; y++ {
		for x := 15; x < 35; x++ {
			vals[y*100+x] = 9.0
		}
	}
	for y := 60; y < 80; y++ {
		for x := 60; x < 80; x++ {
			vals[y*100+x] = 10.0
		}
	}
	rawBytes, err := EncodeRawHeatmap(RawHeatmap{Height: 100, Width: 100, Values: vals})
	if err != nil {
		t.Fatal(err)
	}
	rawFile := "img_1.tmhm.gz"
	if err := os.WriteFile(filepath.Join(rawDir, rawFile), rawBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	stepOutputs := map[string]any{
		"0": map[string]any{"raw_heatmap_path": rawFile},
		"1": map[string]any{
			"boxes": []Box{{X1: 10, Y1: 10, X2: 30, Y2: 30, Label: "defect", Score: 0.9, MaskPath: mMaskFile}},
		},
		"2": map[string]any{
			"boxes": []Box{{X1: 20, Y1: 10, X2: 40, Y2: 30, Label: "defect", Score: 0.8, MaskPath: mHeatFile}},
		},
	}
	soJSON, _ := json.Marshal(stepOutputs)
	if _, err := env.db.Pool.Exec(ctx, `
		INSERT INTO prelabel_job_images (
			job_id, dataset_id, image_id, position, rel_path, file_name,
			width, height, role, status, last_step_index, raw_heatmap_path, boxes, step_outputs
		) VALUES ($1, $2, $3, 0, 'ng_01.png', 'ng_01.png', 100, 100, 'target', 'done', 3, $4, '[]'::jsonb, $5)
	`, jobID, dsID, imgID, rawFile, soJSON); err != nil {
		t.Fatalf("insert job image: %v", err)
	}

	// Execute runResultMergeStep synchronously.
	svc.runResultMergeStep(ctx, jobID, 4, func() {})

	// Verify job finished cleanly and produced the merged mask + box with heat_stats!
	job, err := svc.GetJob(ctx, jobID)
	if err != nil {
		t.Fatalf("GetJob: %v", err)
	}
	if job.Status != StatusSucceeded {
		t.Fatalf("expected job succeeded after result_merge, got %q (err=%q)", job.Status, job.Error)
	}
	imgs, total, err := svc.ListJobImages(ctx, jobID, JobImagesQuery{Role: RoleTarget, Limit: 10})
	if err != nil || total != 1 || len(imgs) != 1 {
		t.Fatalf("ListJobImages: err=%v total=%d len=%d", err, total, len(imgs))
	}
	if len(imgs[0].Boxes) != 1 {
		t.Fatalf("expected 1 unified box from mask+heat union, got %+v", imgs[0].Boxes)
	}
	b0 := imgs[0].Boxes[0]
	if math.Abs(b0.X1-10) > 1 || math.Abs(b0.X2-40) > 1 {
		t.Fatalf("expected merged box [10..40], got %+v", b0)
	}
	if b0.HeatStats == nil || b0.HeatStats.Max < 8.5 {
		t.Fatalf("expected merged box to carry raw heat_stats, got %+v", b0.HeatStats)
	}

	// Now test multi-source RecomputeJobBoxes: mask + vis with union vs intersection!
	visThr := 200
	heatRatio := 0.80
	minCore := 0.20
	maxBoxes := 5
	nmsZero := 0.0
	containThr := 0.90

	verUnion, err := svc.RecomputeJobBoxes(ctx, jobID, RecomputeBoxesInput{
		Name:         "mask+vis 并集",
		BoxSources:   []string{"mask", "vis"},
		CombineMode:  "union",
		VisThr:       &visThr,
		HeatRatio:    &heatRatio,
		MinCoreRatio: &minCore,
		NMSIoU:       &nmsZero,
		ContainThr:   &containThr,
		MaxBoxes:     &maxBoxes,
	})
	if err != nil {
		t.Fatalf("RecomputeJobBoxes union: %v", err)
	}
	if verUnion.Funnel == nil || verUnion.Funnel.CandidateBoxes != 2 {
		t.Fatalf("expected 2 boxes from mask+vis union ([10..40] & [60..80]), got %+v", verUnion.Funnel)
	}

	verInter, err := svc.RecomputeJobBoxes(ctx, jobID, RecomputeBoxesInput{
		Name:        "mask+vis 交集",
		BoxSources:  []string{"mask", "vis"},
		CombineMode: "intersection",
		VisThr:      &visThr,
		NMSIoU:      &nmsZero,
		ContainThr:  &containThr,
		MaxBoxes:    &maxBoxes,
	})
	if err != nil {
		t.Fatalf("RecomputeJobBoxes intersection: %v", err)
	}
	if verInter.Funnel == nil || verInter.Funnel.CandidateBoxes != 1 {
		t.Fatalf("expected 1 overlapping box from mask+vis intersection ([15..35]), got %+v", verInter.Funnel)
	}
}
