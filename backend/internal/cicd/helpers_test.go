package cicd

import (
	"slices"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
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
		if spec.Key != "builtin_yolo_leak_triage" && spec.Key != "builtin_yolo_leak_triage_plane" {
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
	if checked != 2 {
		t.Fatalf("expected to check 2 builtin YOLO triage templates, checked %d", checked)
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
