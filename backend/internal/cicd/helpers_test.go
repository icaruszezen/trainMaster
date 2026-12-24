package cicd

import (
	"slices"
	"strings"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

func TestDeviceNormalization(t *testing.T) {
	if got := NormalizeDeviceForPrelabel("0"); got != "cuda:0" {
		t.Fatalf("prelabel(0) = %q, want cuda:0", got)
	}
	if got := NormalizeDeviceForPrelabel("0,2"); got != "cuda:0" {
		t.Fatalf("prelabel(0,2) = %q, want cuda:0", got)
	}
	if got := NormalizeDeviceForPrelabel("cuda:2"); got != "cuda:2" {
		t.Fatalf("prelabel(cuda:2) = %q, want cuda:2", got)
	}
	if got := NormalizeDeviceForPrelabel("cpu"); got != "cpu" {
		t.Fatalf("prelabel(cpu) = %q, want cpu", got)
	}
	if got := NormalizeDeviceForTrainer("cuda:2"); got != "2" {
		t.Fatalf("trainer(cuda:2) = %q, want 2", got)
	}
	if got := NormalizeDeviceForTrainer("cuda:0, cuda:2"); got != "0,2" {
		t.Fatalf("trainer(cuda:0, cuda:2) = %q, want 0,2", got)
	}
	if got := NormalizeDeviceForTrainer("cpu"); got != "cpu" {
		t.Fatalf("trainer(cpu) = %q, want cpu", got)
	}
	if got := NormalizeDeviceForTrainer("-1"); got != "" {
		t.Fatalf("trainer(-1) = %q, want empty", got)
	}
	if got := NormalizeDeviceForEvaluation("0,2"); got != "cuda:0" {
		t.Fatalf("eval(0,2) = %q, want cuda:0", got)
	}
	if got := NormalizeDeviceForEvaluation("2"); got != "cuda:2" {
		t.Fatalf("eval(2) = %q, want cuda:2", got)
	}
	if got := NormalizeDeviceForEvaluation("cpu"); got != "cpu" {
		t.Fatalf("eval(cpu) = %q, want cpu", got)
	}
	if got := NormalizeDeviceForEvaluation("mps"); got != "mps" {
		t.Fatalf("eval(mps) = %q, want mps", got)
	}
}

func TestSwapYOLOModelInBuiltinTriageTemplates(t *testing.T) {
	specs := pipeline.BuiltinTemplateSpecs()
	checked := 0
	for _, spec := range specs {
		if spec.Key != "builtin_yolo_leak_triage" && spec.Key != "builtin_yolo_leak_triage_plane" && spec.Key != "builtin_yolo_leak_triage_blued_plane" {
			continue
		}
		checked++
		swapped, ids, err := SwapYOLOModelInGraph(spec.Graph, nil, 42, "v9 · best.pt")
		if err != nil {
			t.Fatalf("%s: SwapYOLOModelInGraph error: %v", spec.Key, err)
		}
		if len(ids) != 1 || ids[0] != "yolo_1" {
			t.Fatalf("%s: unexpected swapped node IDs: %v", spec.Key, ids)
		}
		val := pipeline.ValidateGraph(swapped)
		if !val.Valid || !val.PrelabelCompatible {
			t.Fatalf("%s: swapped graph invalid: errors=%+v reasons=%v", spec.Key, val.Errors, val.Prelabel.Reasons)
		}
		foundModel := false
		for _, st := range val.Prelabel.Steps {
			if st.Model == "yolo" {
				if mid, ok := st.Params["model_id"].(int64); ok && mid == 42 {
					foundModel = true
				} else if midF, ok := st.Params["model_id"].(float64); ok && int64(midF) == 42 {
					foundModel = true
				}
			}
		}
		if !foundModel {
			t.Fatalf("%s: compiled steps did not contain model_id=42", spec.Key)
		}
	}
	if checked != 3 {
		t.Fatalf("expected to check 3 builtin YOLO triage templates, checked %d", checked)
	}
}

func TestMergeBoxesIoU(t *testing.T) {
	prev := []dataset.AnnotationObject{
		{Name: "Other", Xmin: 10, Ymin: 10, Xmax: 110, Ymax: 110},    // overlaps incoming
		{Name: "LieWen", Xmin: 300, Ymin: 300, Xmax: 360, Ymax: 360}, // distinct prior defect
	}
	incoming := []dataset.AnnotationObject{
		{Name: "KeShang", Xmin: 12, Ymin: 12, Xmax: 108, Ymax: 108}, // supersedes overlapping "Other"
		{Name: "Zang", Xmin: 500, Ymin: 500, Xmax: 540, Ymax: 540},  // brand-new defect
	}
	merged := MergeBoxesIoU(prev, incoming, 0.50)
	if len(merged) != 3 {
		t.Fatalf("expected 3 merged boxes, got %d: %+v", len(merged), merged)
	}
	names := []string{merged[0].Name, merged[1].Name, merged[2].Name}
	for _, want := range []string{"LieWen", "KeShang", "Zang"} {
		if !slices.Contains(names, want) {
			t.Fatalf("merged boxes missing %q: %v", want, names)
		}
	}
}

func TestBuildCumulativeSources(t *testing.T) {
	baseline := []dataversion.SourceInput{
		{DatasetID: 10, IncludeBase: true, VersionIDs: []int64{101}, Scope: dataversion.ScopeAnnotated},
		{DatasetID: 20, IncludeBase: true, VersionIDs: []int64{201}, Scope: dataversion.ScopeAnnotated},
	}
	mining := []int64{20, 30}
	roundVers := map[int64][]int64{
		20: {203, 202}, // Round 2, Round 1
		30: {302, 301},
	}
	got := BuildCumulativeSources(baseline, mining, roundVers, dataversion.ScopeAnnotated)
	if len(got) != 3 {
		t.Fatalf("expected 3 merged sources, got %d: %+v", len(got), got)
	}
	// Dataset 20 should keep IncludeBase=true and prepend [203, 202] ahead of baseline [201].
	if got[1].DatasetID != 20 || !got[1].IncludeBase || !slices.Equal(got[1].VersionIDs, []int64{203, 202, 201}) {
		t.Fatalf("unexpected dataset 20 source: %+v", got[1])
	}
	// Dataset 30 (mining only) should have IncludeBase=false and [302, 301].
	if got[2].DatasetID != 30 || got[2].IncludeBase || !slices.Equal(got[2].VersionIDs, []int64{302, 301}) {
		t.Fatalf("unexpected dataset 30 source: %+v", got[2])
	}
}

func TestEvaluateRegressionGate(t *testing.T) {
	best := EvalSummary{HasData: true, MAP50: 0.85, OverkillRate: 0.03, EscapeRate: 0.02}
	gate := RegressionGateConfig{
		Enabled:          true,
		PrimaryMetric:    "map50",
		MaxDrop:          0.01,
		MaxOverkillDelta: 0.02,
	}

	if ok, _ := EvaluateRegressionGate(best, EvalSummary{HasData: true, MAP50: 0.87, OverkillRate: 0.035}, gate); !ok {
		t.Fatalf("expected improved model to pass gate")
	}
	if ok, reason := EvaluateRegressionGate(best, EvalSummary{HasData: true, MAP50: 0.82, OverkillRate: 0.03}, gate); ok {
		t.Fatalf("expected mAP drop to be rejected, got ok with %q", reason)
	}
	if ok, reason := EvaluateRegressionGate(best, EvalSummary{HasData: true, MAP50: 0.86, OverkillRate: 0.07}, gate); ok {
		t.Fatalf("expected overkill spike to be rejected, got ok with %q", reason)
	}
}

func TestBestEvalSummarySoFarHonorsManualRollback(t *testing.T) {
	m0 := int64(10)
	m1 := int64(11)
	m2 := int64(12)
	p := Pipeline{
		InitialModelID: &m0,
		BestModelID:    &m1, // user rolled back to Round 1's model
		BaselineEvalSummary: EvalSummary{
			HasData: true,
			MAP50:   0.80,
		},
		EvaluationConfig: EvaluationConfig{
			Gate: RegressionGateConfig{PrimaryMetric: "map50"},
		},
	}
	rounds := []Round{
		{RoundNo: 1, OutputModelID: &m1, PromotionStatus: PromotionPromoted, EvalSummary: EvalSummary{HasData: true, MAP50: 0.84}},
		{RoundNo: 2, OutputModelID: &m2, PromotionStatus: PromotionPromoted, EvalSummary: EvalSummary{HasData: true, MAP50: 0.90}},
	}
	got := bestEvalSummarySoFar(p, rounds, 3)
	if !got.HasData || got.MAP50 != 0.84 {
		t.Fatalf("expected rolled-back best model (Round 1 mAP50=0.84), got %+v", got)
	}
}

func TestIsEmptyDeviceParamAndValidVOCFilter(t *testing.T) {
	if !isEmptyDeviceParam(nil) || !isEmptyDeviceParam("") || !isEmptyDeviceParam("   ") {
		t.Fatalf("expected nil/empty device param to be empty")
	}
	if isEmptyDeviceParam("0") || isEmptyDeviceParam(0) {
		t.Fatalf("expected non-empty device param to be non-empty")
	}
	filtered := filterValidVOCBoxes([]dataset.AnnotationObject{
		{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 20, Ymax: 20},
		{Name: "", Xmin: 10, Ymin: 10, Xmax: 20, Ymax: 20},
		{Name: "Zang", Xmin: 20, Ymin: 10, Xmax: 20, Ymax: 20},
	})
	if len(filtered) != 1 || filtered[0].Name != "KeShang" {
		t.Fatalf("unexpected filtered VOC boxes: %+v", filtered)
	}
}

func TestExtractVLMObjectContextFromBuiltinPlaneGraph(t *testing.T) {
	var planeGraph pipeline.Graph
	for _, spec := range pipeline.BuiltinTemplateSpecs() {
		if spec.Key == "builtin_yolo_leak_triage_plane" {
			planeGraph = spec.Graph
			break
		}
	}
	if len(planeGraph.Nodes) == 0 {
		t.Fatalf("builtin_yolo_leak_triage_plane template not found")
	}
	ctx := ExtractVLMObjectContextFromGraph(planeGraph)
	if ctx == "" || ctx != strings.TrimSpace(prelabel.PlaneMultiModalVLMContext) {
		t.Fatalf("expected PlaneMultiModalVLMContext inherited from template graph, got %q", ctx)
	}
	if empty := ExtractVLMObjectContextFromGraph(pipeline.Graph{}); empty != "" {
		t.Fatalf("expected empty context for empty graph, got %q", empty)
	}
}

func TestSanitizeAndDeduplicateVOCBoxes(t *testing.T) {
	scaleBounds := map[string]prelabel.ClassScaleStats{
		"KeShang": {
			ClassName:  "KeShang",
			Count:      20,
			P10MinSide: 24,
			P10Area:    600,
			P90MaxSide: 90,
		},
	}
	boxes := []ScoredVOCBox{
		// Degenerate tiny 2x2 noise -> dropped
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 1, Ymin: 1, Xmax: 3, Ymax: 3}, Score: 0.9},
		// Extreme micro-fragment (5x5=25 < 600*0.15=90 and maxSide 5 < 24*0.35=8.4) -> dropped by scale bound
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 10, Ymin: 10, Xmax: 15, Ymax: 15}, Score: 0.85},
		// Two adjacent same-class fragments (gap = 6px <= 12px) -> clustered into one unified box [100,100,146,130]
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 100, Ymin: 100, Xmax: 120, Ymax: 130}, Score: 0.80},
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 126, Ymin: 102, Xmax: 146, Ymax: 128}, Score: 0.88},
		// Cross-class overlapping duplicate on top of the clustered KeShang box -> suppressed by IoU/IoA
		{Obj: dataset.AnnotationObject{Name: "Zang", Xmin: 105, Ymin: 102, Xmax: 142, Ymax: 128}, Score: 0.72},
		// Tightly nested box inside a larger defect (IoA = 1.0 >= 0.80) -> suppressed
		{Obj: dataset.AnnotationObject{Name: "MaDian", Xmin: 200, Ymin: 200, Xmax: 260, Ymax: 260}, Score: 0.91},
		{Obj: dataset.AnnotationObject{Name: "LieWen", Xmin: 220, Ymin: 220, Xmax: 240, Ymax: 240}, Score: 0.65},
	}
	kept, droppedTiny, dedupDropped, mergedFrags := SanitizeAndDeduplicateVOCBoxes(boxes, VOCSanitizeOptions{
		IoUThreshold:     0.50,
		ContainThreshold: 0.80,
		MinBoxSidePx:     4,
		MinBoxAreaPx:     16,
		ClusterGapPx:     12,
		ClassScaleBounds: scaleBounds,
	})
	if droppedTiny != 2 {
		t.Fatalf("expected droppedTiny=2, got %d", droppedTiny)
	}
	if mergedFrags != 1 {
		t.Fatalf("expected mergedFrags=1, got %d", mergedFrags)
	}
	if dedupDropped != 2 {
		t.Fatalf("expected dedupDropped=2 (cross-class overlap + nested box), got %d", dedupDropped)
	}
	if len(kept) != 2 {
		t.Fatalf("expected 2 clean kept boxes, got %d: %+v", len(kept), kept)
	}
	if kept[0].Name != "MaDian" || kept[1].Name != "KeShang" || kept[1].Xmin != 100 || kept[1].Xmax != 146 {
		t.Fatalf("unexpected cleaned boxes: %+v", kept)
	}

	// Same-class sloppy low-score duplicate enclosing a tight high-score box must be SUPPRESSED
	// (dedup before clustering), NOT union-merged into the sloppy larger envelope.
	sameClassNested := []ScoredVOCBox{
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 100, Ymin: 100, Xmax: 130, Ymax: 130}, Score: 0.95},
		{Obj: dataset.AnnotationObject{Name: "KeShang", Xmin: 90, Ymin: 90, Xmax: 150, Ymax: 150}, Score: 0.25},
	}
	keptTight, _, ddTight, mfTight := SanitizeAndDeduplicateVOCBoxes(sameClassNested, VOCSanitizeOptions{
		IoUThreshold:     0.50,
		ContainThreshold: 0.80,
		ClusterGapPx:     12,
	})
	if len(keptTight) != 1 || ddTight != 1 || mfTight != 0 ||
		keptTight[0].Xmin != 100 || keptTight[0].Xmax != 130 || keptTight[0].Ymin != 100 || keptTight[0].Ymax != 130 {
		t.Fatalf("expected tight high-score box [100,100,130,130] preserved with dd=1 mf=0, got kept=%+v dd=%d mf=%d",
			keptTight, ddTight, mfTight)
	}
}

func TestDynamicP3OKCapAndAutoBaselineEvaluation(t *testing.T) {
	if got := ComputeDynamicP3OKCap(50, 200, 0); got != 200 {
		t.Fatalf("ratio=0 expected fixed 200, got %d", got)
	}
	if got := ComputeDynamicP3OKCap(0, 200, 1.5); got != 0 {
		t.Fatalf("posCount=0 with ratio>0 must return 0, got %d", got)
	}
	if got := ComputeDynamicP3OKCap(30, 200, 1.5); got != 45 {
		t.Fatalf("30 * 1.5 expected 45, got %d", got)
	}
	if got := ComputeDynamicP3OKCap(500, 200, 1.0); got != 200 {
		t.Fatalf("expected cap bounded by fixedMax 200, got %d", got)
	}

	baseID := int64(42)
	evalCfg, loopCfg := ApplyAutoBaselineEvaluation(EvaluationConfig{}, LoopConfig{}, &baseID, 120)
	if !evalCfg.Enabled || !evalCfg.AutoBaselineFallback || !evalCfg.Gate.Enabled ||
		evalCfg.Source.Type != evaluation.SourceDataVersion || evalCfg.Source.DataVersionID != 42 ||
		!slices.Equal(evalCfg.Source.Splits, []string{dataversion.SplitVal}) ||
		loopCfg.PatienceRounds != 2 {
		t.Fatalf("unexpected auto baseline eval fallback: eval=%+v loop=%+v", evalCfg, loopCfg)
	}

	// Explicit opt-out disables fallback.
	evalOff, loopOff := ApplyAutoBaselineEvaluation(EvaluationConfig{DisableAutoBaselineEval: true}, LoopConfig{}, &baseID, 120)
	if evalOff.Enabled || evalOff.AutoBaselineFallback || loopOff.PatienceRounds != 0 {
		t.Fatalf("expected DisableAutoBaselineEval to prevent fallback: eval=%+v loop=%+v", evalOff, loopOff)
	}

	// Zero val count or nil baseline leaves evaluation disabled.
	evalZero, _ := ApplyAutoBaselineEvaluation(EvaluationConfig{}, LoopConfig{}, &baseID, 0)
	if evalZero.Enabled {
		t.Fatalf("expected valCount=0 not to activate auto baseline eval")
	}

	// Switching baseline DV A -> B (valCount > 0) while AutoBaselineFallback is true must
	// rebind Source.DataVersionID to B without clobbering user gate thresholds or PatienceRounds.
	evalCfg.Gate.MaxDrop = 0.025
	baseB := int64(99)
	rebound, reboundLoop := ApplyAutoBaselineEvaluation(evalCfg, LoopConfig{PatienceRounds: 0}, &baseB, 30)
	if !rebound.Enabled || !rebound.AutoBaselineFallback || !rebound.Gate.Enabled ||
		rebound.Source.Type != evaluation.SourceDataVersion || rebound.Source.DataVersionID != baseB ||
		!slices.Equal(rebound.Source.Splits, []string{dataversion.SplitVal}) ||
		rebound.Gate.MaxDrop != 0.025 || reboundLoop.PatienceRounds != 0 {
		t.Fatalf("expected AutoBaselineFallback rebound to B=99 preserving gate/patience, got eval=%+v loop=%+v", rebound, reboundLoop)
	}

	// Switching baseline DV B -> C (valCount == 0) while AutoBaselineFallback is true must clear fallback cleanly.
	baseC := int64(100)
	clearedZero, _ := ApplyAutoBaselineEvaluation(rebound, reboundLoop, &baseC, 0)
	if clearedZero.Enabled || clearedZero.AutoBaselineFallback ||
		clearedZero.Source.Type != "" || clearedZero.Source.DataVersionID != 0 || len(clearedZero.Source.Splits) != 0 {
		t.Fatalf("expected switching to valCount=0 to clear AutoBaselineFallback, got %+v", clearedZero)
	}

	// Removing baseline DV (nil) while AutoBaselineFallback is true must also clear fallback cleanly.
	clearedNil, _ := ApplyAutoBaselineEvaluation(rebound, reboundLoop, nil, 0)
	if clearedNil.Enabled || clearedNil.AutoBaselineFallback ||
		clearedNil.Source.Type != "" || clearedNil.Source.DataVersionID != 0 || len(clearedNil.Source.Splits) != 0 {
		t.Fatalf("expected nil baseline to clear AutoBaselineFallback, got %+v", clearedNil)
	}

	// Explicit custom evaluation (AutoBaselineFallback == false) must NEVER be modified or cleared.
	explicitEval := EvaluationConfig{
		Enabled: true,
		Source: evaluation.SourceInput{
			Type:          evaluation.SourceDataVersion,
			DataVersionID: baseID,
			Splits:        []string{dataversion.SplitVal},
		},
		Gate: RegressionGateConfig{Enabled: true, PrimaryMetric: "f1", MaxDrop: 0.02},
	}
	stillExplicitB, _ := ApplyAutoBaselineEvaluation(explicitEval, LoopConfig{}, &baseB, 30)
	if !stillExplicitB.Enabled || stillExplicitB.AutoBaselineFallback || stillExplicitB.Source.DataVersionID != baseID {
		t.Fatalf("explicit eval should not be rebound on baseline switch: %+v", stillExplicitB)
	}
	stillExplicitC, _ := ApplyAutoBaselineEvaluation(explicitEval, LoopConfig{}, &baseC, 0)
	if !stillExplicitC.Enabled || stillExplicitC.AutoBaselineFallback || stillExplicitC.Source.DataVersionID != baseID {
		t.Fatalf("explicit eval should not be cleared on valCount=0 baseline switch: %+v", stillExplicitC)
	}
}

func TestApplyCICDPipelineGuardsOnPlaneTemplate(t *testing.T) {
	var planeGraph pipeline.Graph
	for _, spec := range pipeline.BuiltinTemplateSpecs() {
		if spec.Key == "builtin_yolo_leak_triage_plane" {
			planeGraph = spec.Graph
			break
		}
	}
	swapped, _, err := SwapYOLOModelInGraph(planeGraph, nil, 9, "v9")
	if err != nil {
		t.Fatalf("SwapYOLOModelInGraph: %v", err)
	}
	val := pipeline.ValidateGraph(swapped)
	if !val.Valid || !val.PrelabelCompatible {
		t.Fatalf("plane template failed validation: %+v", val.Prelabel.Reasons)
	}

	rectTrue := true
	guarded := ApplyCICDPipelineGuards(val.Prelabel.Steps, CICDPipelineGuardOptions{
		AutomationMode:     AutomationAuto,
		AllowSoloGrayBand:  false,
		TriageDedupIoU:     0.50,
		PreROIDomainPolicy: PreROIDomainAlignYOLOOriginal,
		SyncPrelabelImgsz:  true,
		TrainImgsz:         []int{640, 1280},
		TrainRect:          &rectTrue,
	})

	var sawYOLO, sawDINO, sawMerge, sawVLMA, sawVLMB, sawVLMC bool
	for _, st := range guarded {
		switch st.Model {
		case prelabel.ModelYOLO:
			sawYOLO = true
			if st.ImageSourceStep != nil {
				t.Fatalf("align_yolo_original must clear yolo ImageSourceStep, got %d", *st.ImageSourceStep)
			}
			if st.Params["solo_gray_band_to_p1"] != true {
				t.Fatalf("expected solo_gray_band_to_p1=true on YOLO step in auto mode")
			}
			if sz, ok := st.Params["imgsz"].([]int); !ok || !slices.Equal(sz, []int{640, 1280}) {
				t.Fatalf("expected synced imgsz=[640,1280], got %#v", st.Params["imgsz"])
			}
			if st.Params["rect"] != true {
				t.Fatalf("expected synced rect=true on YOLO step, got %#v", st.Params["rect"])
			}
		case prelabel.ModelDINOv2:
			sawDINO = true
			// align_yolo_original MUST preserve pre_roi for DINOv2 anomaly detection!
			if st.ImageSourceStep == nil {
				t.Fatalf("align_yolo_original must preserve pre_roi ImageSourceStep on dino_c")
			}
		case prelabel.ModelVLM:
			switch st.NodeKey {
			case "vlm_a":
				sawVLMA = true
				if st.ImageSourceStep != nil {
					t.Fatalf("align_yolo_original must clear pre_roi ImageSourceStep on vlm_a (YOLO lineage), got %d", *st.ImageSourceStep)
				}
			case "vlm_b":
				sawVLMB = true
				if st.ImageSourceStep != nil {
					t.Fatalf("align_yolo_original must clear pre_roi ImageSourceStep on vlm_b (YOLO lineage), got %d", *st.ImageSourceStep)
				}
			case "vlm_c":
				sawVLMC = true
				if st.ImageSourceStep == nil {
					t.Fatalf("align_yolo_original must preserve pre_roi ImageSourceStep on vlm_c (DINOv2 lineage)")
				}
			}
		case prelabel.ModelResultMerge:
			sawMerge = true
			if st.Params["solo_gray_band_to_p1"] != true {
				t.Fatalf("expected solo_gray_band_to_p1=true on merge_final in auto mode")
			}
			if st.Params["iou_threshold"] != 0.50 {
				t.Fatalf("expected iou_threshold=0.50 on triage merge_final, got %#v", st.Params["iou_threshold"])
			}
		}
	}
	if !sawYOLO || !sawDINO || !sawMerge || !sawVLMA || !sawVLMB || !sawVLMC {
		t.Fatalf("missing expected plane steps: yolo=%v dino=%v merge=%v vlm_a=%v vlm_b=%v vlm_c=%v",
			sawYOLO, sawDINO, sawMerge, sawVLMA, sawVLMB, sawVLMC)
	}

	// keep_template preserves yolo ImageSourceStep; disable_roi_crop clears both yolo and dino_c.
	kept := ApplyCICDPipelineGuards(val.Prelabel.Steps, CICDPipelineGuardOptions{
		AutomationMode:     AutomationHumanGate,
		PreROIDomainPolicy: PreROIDomainKeepTemplate,
	})
	for _, st := range kept {
		if st.Model == prelabel.ModelYOLO {
			if st.ImageSourceStep == nil {
				t.Fatalf("keep_template should preserve pre_roi ImageSourceStep on yolo_1")
			}
			if st.Params["solo_gray_band_to_p1"] == true {
				t.Fatalf("human_gate should not force solo_gray_band_to_p1")
			}
		}
	}
	disabledCrop := ApplyCICDPipelineGuards(val.Prelabel.Steps, CICDPipelineGuardOptions{
		AutomationMode:     AutomationAuto,
		PreROIDomainPolicy: PreROIDomainDisableCrop,
	})
	for _, st := range disabledCrop {
		if (st.Model == prelabel.ModelYOLO || st.Model == prelabel.ModelDINOv2) && st.ImageSourceStep != nil {
			t.Fatalf("disable_roi_crop must clear pre_roi ImageSourceStep on %s", st.Model)
		}
	}
}

func TestCountTargetCandidatesHonorsStageBFilters(t *testing.T) {
	snaps := []prelabel.JobBucketImageSnapshot{
		// 1: First-pass VLM rejected (drop_rejected=false -> Rejected=false, ReviewStatus=vlm_conflict)
		{ImageID: 1, TriageBucket: prelabel.TriageBucketP0Leak, Boxes: []prelabel.Box{
			{X1: 10, Y1: 10, X2: 50, Y2: 50, Score: 0.7, ReviewStatus: prelabel.ReviewStatusVLMConflict, VLM: &prelabel.VLMBoxVerdict{IsDefect: false}},
		}},
		// 2: Excluded (protected baseline or previously mined)
		{ImageID: 2, TriageBucket: prelabel.TriageBucketP0Leak, Boxes: []prelabel.Box{
			{X1: 10, Y1: 10, X2: 50, Y2: 50, Score: 0.8, SourceModel: prelabel.ModelDINOv2},
		}},
		// 3: Solo YOLO gray-band < 0.25
		{ImageID: 3, TriageBucket: prelabel.TriageBucketP0Leak, Boxes: []prelabel.Box{
			{X1: 10, Y1: 10, X2: 50, Y2: 50, Score: 0.12, SourceModel: prelabel.ModelYOLO},
		}},
		// 4: Genuine heterogeneous P0 leak candidate
		{ImageID: 4, TriageBucket: prelabel.TriageBucketP0Leak, Boxes: []prelabel.Box{
			{X1: 10, Y1: 10, X2: 50, Y2: 50, Score: 0.75, SourceModel: prelabel.ModelDINOv2},
		}},
	}
	got := countTargetCandidates(snaps, []string{prelabel.TriageBucketP0Leak}, true, map[int64]bool{2: true}, true)
	if got != 1 {
		t.Fatalf("expected only image 4 to pass all Stage-B filters, got %d", got)
	}
}

func TestEvalEqualityAndBaselineSourcesHelpers(t *testing.T) {
	tTrue := true
	tFalse := false

	// DataVersion source equality normalizes empty splits -> ["val"] and split ordering.
	dvA := evaluation.SourceInput{Type: evaluation.SourceDataVersion, DataVersionID: 10, Splits: []string{"val"}}
	dvAEmptySplits := evaluation.SourceInput{Type: evaluation.SourceDataVersion, DataVersionID: 10}
	dvATestVal := evaluation.SourceInput{Type: evaluation.SourceDataVersion, DataVersionID: 10, Splits: []string{"test", "val"}}
	dvAValTest := evaluation.SourceInput{Type: evaluation.SourceDataVersion, DataVersionID: 10, Splits: []string{"val", "test"}}
	dvB := evaluation.SourceInput{Type: evaluation.SourceDataVersion, DataVersionID: 11, Splits: []string{"val"}}

	if !evalSourcesEqual(dvA, dvAEmptySplits) {
		t.Fatalf("expected nil splits to match canonical ['val']")
	}
	if !evalSourcesEqual(dvATestVal, dvAValTest) {
		t.Fatalf("expected split ordering to be canonicalized")
	}
	if evalSourcesEqual(dvA, dvB) || evalSourcesEqual(dvA, dvATestVal) {
		t.Fatalf("expected distinct DataVersionID or splits not to be equal")
	}

	// Dataset source equality handles default true bool pointers and empty -> "annotated" mode.
	dsA := evaluation.SourceInput{
		Type: evaluation.SourceDatasets,
		Datasets: []evaluation.DatasetSourceInput{{
			DatasetID: 5, IncludeBase: nil, ImageMode: "", IncludeEmpty: nil, VersionIDs: []int64{1, 2},
		}},
	}
	dsACanon := evaluation.SourceInput{
		Type: evaluation.SourceDatasets,
		Datasets: []evaluation.DatasetSourceInput{{
			DatasetID: 5, IncludeBase: &tTrue, ImageMode: evaluation.ImageModeAnnotated, IncludeEmpty: &tTrue, VersionIDs: []int64{1, 2},
		}},
	}
	dsADiff := evaluation.SourceInput{
		Type: evaluation.SourceDatasets,
		Datasets: []evaluation.DatasetSourceInput{{
			DatasetID: 5, IncludeBase: &tFalse, ImageMode: evaluation.ImageModeAnnotated, IncludeEmpty: &tTrue, VersionIDs: []int64{1, 2},
		}},
	}
	if !evalSourcesEqual(dsA, dsACanon) {
		t.Fatalf("expected identical dataset sources with explicit defaults to be equal")
	}
	if evalSourcesEqual(dsA, dsADiff) {
		t.Fatalf("expected differing include_base not to be equal")
	}

	// Metric options ignore device/batch scheduling knobs but detect conf/imgsz/iou changes.
	dev0, dev2 := "0", "2"
	batch8, batch16 := 8, 16
	conf25, conf40 := 0.25, 0.40
	if !evalMetricOptionsEqual(
		evaluation.OptionsInput{Conf: &conf25, Batch: &batch8, Device: &dev0},
		evaluation.OptionsInput{Conf: &conf25, Batch: &batch16, Device: &dev2},
	) {
		t.Fatalf("device/batch changes must not invalidate metric options equality")
	}
	if evalMetricOptionsEqual(
		evaluation.OptionsInput{Conf: &conf25},
		evaluation.OptionsInput{Conf: &conf40},
	) {
		t.Fatalf("conf change must be detected as metric option change")
	}
	if evalMetricOptionsEqual(
		evaluation.OptionsInput{ImgSize: []int{640}},
		evaluation.OptionsInput{ImgSize: []int{640, 1280}},
	) {
		t.Fatalf("imgsz change must be detected as metric option change")
	}

	// BaselineSources equality treats nil vs empty VersionIDs as equal.
	bs1 := []dataversion.SourceInput{{DatasetID: 1, IncludeBase: true, Scope: "annotated"}}
	bs2 := []dataversion.SourceInput{{DatasetID: 1, IncludeBase: true, VersionIDs: []int64{}, Scope: "annotated"}}
	bs3 := []dataversion.SourceInput{{DatasetID: 2, IncludeBase: true, Scope: "annotated"}}
	if !baselineSourcesEqual(bs1, bs2) {
		t.Fatalf("expected nil and empty VersionIDs in baselineSourcesEqual to match")
	}
	if baselineSourcesEqual(bs1, bs3) {
		t.Fatalf("expected distinct DatasetID in baselineSourcesEqual not to match")
	}
}
