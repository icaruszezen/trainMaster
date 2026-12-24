package prelabel

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func TestBuildContextThreeImagesExpandMinCropAndSameRelRegionOK(t *testing.T) {
	// 500x400 target image and 500x400 OK reference image.
	target := image.NewRGBA(image.Rect(0, 0, 500, 400))
	okRef := image.NewRGBA(image.Rect(0, 0, 500, 400))
	for y := 0; y < 400; y++ {
		for x := 0; x < 500; x++ {
			target.SetRGBA(x, y, color.RGBA{R: 180, G: 180, B: 180, A: 255})
			okRef.SetRGBA(x, y, color.RGBA{R: 40, G: 160, B: 220, A: 255})
		}
	}
	// Tiny 20x20 defect near center: 3x would be 60px, so minCropPx=140 must enforce >=140px context!
	tinyBox := Box{X1: 240, Y1: 190, X2: 260, Y2: 210, Label: "KeShang", Score: 0.12}
	set, err := BuildContextThreeImages(target, okRef, tinyBox, 3.0, 140)
	if err != nil {
		t.Fatalf("BuildContextThreeImages: %v", err)
	}
	if len(set.Image3CropOnly) == 0 || len(set.Image1OKRef) == 0 || len(set.Image2TestBox) == 0 || len(set.ReviewPanelJPG) == 0 {
		t.Fatalf("expected all 4 JPEG payloads to be non-empty")
	}
	dec1, err := jpeg.Decode(bytes.NewReader(set.Image3CropOnly))
	if err != nil {
		t.Fatalf("decode context crop: %v", err)
	}
	if dec1.Bounds().Dx() < 140 || dec1.Bounds().Dy() < 140 {
		t.Fatalf("expected context crop >= 140x140 (minCropPx), got %dx%d", dec1.Bounds().Dx(), dec1.Bounds().Dy())
	}
	dec2, err := jpeg.Decode(bytes.NewReader(set.Image1OKRef))
	if err != nil {
		t.Fatalf("decode OK ref crop: %v", err)
	}
	if dec2.Bounds().Dx() < 140 || dec2.Bounds().Dy() < 140 {
		t.Fatalf("expected same-relative-region OK crop >= 140x140, got %dx%d", dec2.Bounds().Dx(), dec2.Bounds().Dy())
	}

	// Edge-clamping test: tiny box at top-left corner (0,0)-(15,15) must not panic or go out of bounds.
	cornerBox := Box{X1: 0, Y1: 0, X2: 15, Y2: 15, Label: "KeShang", Score: 0.2}
	cornerSet, err := BuildContextThreeImages(target, nil, cornerBox, 3.0, 140)
	if err != nil {
		t.Fatalf("BuildContextThreeImages corner without okRef: %v", err)
	}
	if len(cornerSet.Image3CropOnly) == 0 || len(cornerSet.Image1OKRef) != 0 || len(cornerSet.Image2TestBox) == 0 {
		t.Fatalf("expected empty Image1OKRef when okRef is nil, got len=(%d,%d,%d)", len(cornerSet.Image3CropOnly), len(cornerSet.Image1OKRef), len(cornerSet.Image2TestBox))
	}
}

func TestReviewBoxContext3ImgKeepRejectedPreserveLabelAndFixedLabel(t *testing.T) {
	var seenReply string
	var seenImageParts int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenImageParts = 0
		for _, m := range body.Messages {
			if parts, ok := m.Content.([]any); ok {
				for _, p := range parts {
					if mp, ok := p.(map[string]any); ok && mp["type"] == "image_url" {
						seenImageParts++
					}
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": seenReply}},
			},
		})
	}))
	defer srv.Close()

	svc := &Service{httpClient: srv.Client()}
	img := image.NewRGBA(image.Rect(0, 0, 320, 240))
	okImg := image.NewRGBA(image.Rect(0, 0, 320, 240))
	cfg := VLMRuntimeConfig{
		Protocol:       ProtocolOpenAI,
		APIBase:        srv.URL,
		Model:          "qwen3.6-local",
		TimeoutSeconds: 10,
	}

	// Case 1: Bucket A (drop_rejected=false, preserve_labels=true) when VLM says is_defect=false ->
	// MUST preserve original YOLO box, original class "KeShang", NOT set Rejected=true, and mark ReviewStatusVLMConflict!
	seenReply = `{"is_defect": false, "type": "正常", "reason": "疑似圆角高光反光", "confidence": 0.82}`
	yoloBox := Box{X1: 40, Y1: 50, X2: 90, Y2: 100, Label: "KeShang", Score: 0.85, SourceModel: ModelYOLO}
	optsA := StrictVLMOptions{
		Primary:        cfg,
		ReviewProtocol: ReviewProtocolContext3Img,
		CropExpand:     3.0,
		MinCropPx:      140,
		KeepRejected:   true,
		PreserveLabel:  true,
		Votes:          1,
	}
	verdictA, recA, _ := svc.reviewBoxStrict3Image(context.Background(), optsA, img, okImg, "ok_01.jpg", yoloBox, 1)
	outA, accA, rejA, nrA := applyStrictVLMVerdict(yoloBox, verdictA, optsA)
	if seenImageParts != 3 {
		t.Fatalf("context_3img with okImg should send 3 image_url parts, sent %d", seenImageParts)
	}
	if outA.Rejected || rejA || !accA || !nrA {
		t.Fatalf("Bucket A KeepRejected=true must keep box & flag needsReview without rejecting: rejected=%v acc=%v rej=%v nr=%v", outA.Rejected, accA, rejA, nrA)
	}
	if outA.Label != "KeShang" || outA.Score != 0.85 {
		t.Fatalf("Bucket A PreserveLabel=true must keep original label/score, got %q/%.2f", outA.Label, outA.Score)
	}
	if outA.ReviewStatus != ReviewStatusVLMConflict || recA.Status != ReviewStatusVLMConflict {
		t.Fatalf("expected ReviewStatusVLMConflict, got box=%q rec=%q", outA.ReviewStatus, recA.Status)
	}
	if outA.VLM == nil || outA.VLM.Reason == "" {
		t.Fatalf("expected VLM Chinese rationale preserved on conflict box")
	}

	// Case 2: Bucket B/C leak mining (fixed_label="Other", drop_rejected=true) when VLM confirms is_defect=true ->
	// MUST assign label="Other" + preserve Chinese rationale.
	seenReply = `{"is_defect": true, "type": "边缘磕碰", "reason": "底边存在明显金属崩缺", "confidence": 0.91}`
	candBox := Box{X1: 100, Y1: 100, X2: 130, Y2: 130, Label: "defect", Score: 0.14, SourceModel: ModelDINOv2}
	optsC := StrictVLMOptions{
		Primary:        cfg,
		ReviewProtocol: ReviewProtocolContext3Img,
		CropExpand:     3.0,
		MinCropPx:      140,
		KeepRejected:   false,
		FixedLabel:     "Other",
		Votes:          1,
	}
	verdictC, recC, _ := svc.reviewBoxStrict3Image(context.Background(), optsC, img, okImg, "ok_01.jpg", candBox, 1)
	outC, accC, rejC, _ := applyStrictVLMVerdict(candBox, verdictC, optsC)
	if outC.Rejected || rejC || !accC {
		t.Fatalf("confirmed defect must be accepted and not rejected")
	}
	if outC.Label != "Other" {
		t.Fatalf("FixedLabel='Other' must set box label to 'Other', got %q", outC.Label)
	}
	if outC.ReviewStatus != ReviewStatusVLMLabeled || recC.Status != ReviewStatusVLMLabeled {
		t.Fatalf("expected ReviewStatusVLMLabeled, got box=%q rec=%q", outC.ReviewStatus, recC.Status)
	}
}

func TestEvaluateIfElseAndRouteGuards(t *testing.T) {
	yoloHigh, _ := json.Marshal(map[string]any{
		"model":     ModelYOLO,
		"box_count": 2,
		"max_conf":  0.78,
		"boxes":     []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10, Score: 0.78, Label: "KeShang"}},
	})
	yoloGray, _ := json.Marshal(map[string]any{
		"model":     ModelYOLO,
		"box_count": 1,
		"max_conf":  0.12,
		"boxes":     []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10, Score: 0.12, Label: "KeShang"}},
	})
	yoloZero, _ := json.Marshal(map[string]any{
		"model":     ModelYOLO,
		"box_count": 0,
		"max_conf":  0.0,
		"boxes":     []Box{},
	})

	highParams := map[string]any{
		"logical_operator": "and",
		"compiled_conditions": []CompiledCondition{
			{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"},
		},
	}
	grayParams := map[string]any{
		"logical_operator": "and",
		"compiled_conditions": []CompiledCondition{
			{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.05"},
		},
	}

	if !EvaluateIfElseConditions(map[string]json.RawMessage{"1": yoloHigh}, nil, highParams) {
		t.Fatalf("expected yoloHigh (0.78) to match >= 0.25")
	}
	if EvaluateIfElseConditions(map[string]json.RawMessage{"1": yoloGray}, nil, highParams) {
		t.Fatalf("expected yoloGray (0.12) NOT to match >= 0.25")
	}
	if !EvaluateIfElseConditions(map[string]json.RawMessage{"1": yoloGray}, nil, grayParams) {
		t.Fatalf("expected yoloGray (0.12) to match >= 0.05")
	}
	if EvaluateIfElseConditions(map[string]json.RawMessage{"1": yoloZero}, nil, grayParams) {
		t.Fatalf("expected yoloZero (0.0) NOT to match >= 0.05")
	}

	// RouteGuard matching for Bucket A, B, C.
	rfA := map[string]any{"if_2": true}
	rfB := map[string]any{"if_2": false, "if_4": true}
	rfC := map[string]any{"if_2": false, "if_4": false}
	guardA := []RouteGuard{{IfStepIndex: 2, Branch: "true"}}
	guardB := []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "true"}}
	guardC := []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "false"}}

	if !MatchesRouteGuards(rfA, guardA) || MatchesRouteGuards(rfA, guardB) || MatchesRouteGuards(rfA, guardC) {
		t.Fatalf("Bucket A route guards mismatch")
	}
	if MatchesRouteGuards(rfB, guardA) || !MatchesRouteGuards(rfB, guardB) || MatchesRouteGuards(rfB, guardC) {
		t.Fatalf("Bucket B route guards mismatch")
	}
	if MatchesRouteGuards(rfC, guardA) || MatchesRouteGuards(rfC, guardB) || !MatchesRouteGuards(rfC, guardC) {
		t.Fatalf("Bucket C route guards mismatch")
	}
}

func TestComputeImageTriageFiveBucketsAndRiskOrder(t *testing.T) {
	steps := []PipelineStep{
		{StepIndex: 0, Model: ModelDomainGroup},
		{StepIndex: 1, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{StepIndex: 2, Model: ModelIfElse, Params: map[string]any{
			"compiled_conditions": []CompiledCondition{{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"}},
		}},
		{StepIndex: 3, Model: ModelVLM},
		{StepIndex: 4, Model: ModelIfElse, Params: map[string]any{
			"compiled_conditions": []CompiledCondition{{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.05"}},
		}},
		{StepIndex: 5, Model: ModelVLM},
		{StepIndex: 6, Model: ModelDINOv2},
		{StepIndex: 7, Model: ModelOpenCV},
		{StepIndex: 8, Model: ModelResultMerge, Params: map[string]any{"strategy": "nms"}},
		{StepIndex: 9, Model: ModelVLM},
		{StepIndex: 10, Model: ModelResultMerge, Params: map[string]any{"strategy": "concat", "triage_merge": true}},
	}
	snap := func(m map[string]any) json.RawMessage {
		b, _ := json.Marshal(m)
		return b
	}

	// 1. P0 Leak (Bucket B gray-band VLM confirmed)
	bP0Gray, rP0Gray := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.14}),
	}, []Box{
		{X1: 10, Y1: 10, X2: 30, Y2: 30, Label: "Other", Score: 0.14, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.90}},
	}, nil, ImageDone)

	// 2. P0 Leak (Bucket C 0-box dual consensus + VLM confirmed)
	bP0Zero, rP0Zero := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"6": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.72, "boxes": []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10}}}),
		"7": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.65, "boxes": []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10}}}),
	}, []Box{
		{X1: 1, Y1: 1, X2: 10, Y2: 10, Label: "Other", Score: 0.72, Sources: []string{"dinov2", "opencv"}, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.85}},
	}, nil, ImageDone)

	// 3. P1 Suspect (Bucket B gray-band VLM rejected)
	bP1, rP1 := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.16}),
	}, []Box{
		{X1: 10, Y1: 10, X2: 30, Y2: 30, Label: "KeShang", Score: 0.16, Rejected: true, ReviewStatus: ReviewStatusVLMDropped},
	}, nil, ImageDone)

	// 4. P2b YOLO FP suspect (Bucket A VLM conflict, box preserved)
	bP2b, rP2b := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.62}),
	}, []Box{
		{X1: 10, Y1: 10, X2: 40, Y2: 40, Label: "KeShang", Score: 0.62, Rejected: false, ReviewStatus: ReviewStatusVLMConflict, VLM: &VLMBoxVerdict{IsDefect: false, Confidence: 0.80, ReviewStatus: ReviewStatusVLMConflict}},
	}, nil, ImageDone)

	// 5. P2a YOLO+VLM consistent (Bucket A confirmed)
	bP2a, rP2a := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.88}),
	}, []Box{
		{X1: 10, Y1: 10, X2: 40, Y2: 40, Label: "KeShang", Score: 0.88, Rejected: false, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.92}},
	}, nil, ImageDone)

	// 6. P3 High-confidence OK (Bucket C clean)
	bP3, rP3 := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"6": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.18, "boxes": []Box{}}),
		"7": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}}),
	}, []Box{}, nil, ImageDone)

	if bP0Gray != TriageBucketP0Leak || bP0Zero != TriageBucketP0Leak {
		t.Fatalf("expected P0 leaks, got gray=%q zero=%q", bP0Gray, bP0Zero)
	}
	if bP1 != TriageBucketP1Suspect {
		t.Fatalf("expected P1 suspect, got %q", bP1)
	}
	if bP2b != TriageBucketP2YoloFP {
		t.Fatalf("expected P2b yolo_fp, got %q", bP2b)
	}
	if bP2a != TriageBucketP2YoloOK {
		t.Fatalf("expected P2a yolo_ok, got %q", bP2a)
	}
	if bP3 != TriageBucketP3OK {
		t.Fatalf("expected P3 ok, got %q", bP3)
	}
	// Verify monotonic descending risk score ordering: P0 > P1 > P2b > P2a > P3!
	if !(rP0Gray > rP1 && rP0Zero > rP1 && rP1 > rP2b && rP2b > rP2a && rP2a > rP3) {
		t.Fatalf("risk scores not strictly ordered P0 > P1 > P2b > P2a > P3: P0g=%.4f P0z=%.4f P1=%.4f P2b=%.4f P2a=%.4f P3=%.4f",
			rP0Gray, rP0Zero, rP1, rP2b, rP2a, rP3)
	}
}

func TestStepRequiresOKAndBatchModeForBootstrapAndDomainGroup(t *testing.T) {
	if StepRequiresOKSamples(ModelDINOv2, map[string]any{"method": "memory_bank", "auto_bootstrap_ok": true}) {
		t.Fatalf("DINOv2 with auto_bootstrap_ok=true must NOT require external OK samples")
	}
	if StepRequiresOKSamples(ModelAnomalib, map[string]any{"algorithm": "patchcore", "auto_bootstrap_ok": true}) {
		t.Fatalf("Anomalib with auto_bootstrap_ok=true must NOT require external OK samples")
	}
	if !StepUsesBatchMode(ModelDomainGroup, nil) {
		t.Fatalf("DomainGroup must run in batch mode")
	}
	if !StepUsesBatchMode(ModelDINOv2, map[string]any{"method": "memory_bank", "group_by": "domain_group"}) {
		t.Fatalf("DINOv2 with group_by=domain_group must run in batch mode")
	}
	if StepUsesBatchMode(ModelDINOv2, map[string]any{"method": "memory_bank", "group_by": "none"}) {
		t.Fatalf("DINOv2 with group_by=none must NOT force batch mode")
	}
}

func TestTriageCleanBucketCAndSingleBranchVLMRejectedGoToP3(t *testing.T) {
	steps := []PipelineStep{
		{StepIndex: 0, Model: ModelDomainGroup},
		{StepIndex: 1, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{StepIndex: 2, Model: ModelDINOv2},
		{StepIndex: 3, Model: ModelOpenCV},
		{StepIndex: 4, Model: ModelResultMerge, Params: map[string]any{"strategy": "prefer_consensus"}},
		{StepIndex: 5, Model: ModelVLM},
		{StepIndex: 6, Model: ModelResultMerge, Params: map[string]any{"strategy": "triage_merge"}},
	}
	if !PipelineEnablesTriage([]PipelineStep{{StepIndex: 0, Model: ModelResultMerge, Params: map[string]any{"strategy": "triage_merge"}}}) {
		t.Fatalf("strategy=triage_merge must enable triage")
	}
	snap := func(m map[string]any) json.RawMessage {
		b, _ := json.Marshal(m)
		return b
	}

	// Case A: Clean Bucket C image with 0 boxes from DINOv2 & CV, typical normal DINOv2 score 0.52 -> MUST be P3 (not P1!).
	bClean, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"2": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.52, "boxes": []Box{}}),
		"3": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}}),
	}, []Box{}, nil, ImageDone)
	if bClean != TriageBucketP3OK {
		t.Fatalf("clean 0-candidate Bucket C image (max_score=0.52) got %q, want %q", bClean, TriageBucketP3OK)
	}

	// Case B: Single-branch OpenCV FP box tagged with branch label (Sources has len=2: ["opencv", "OpenCV 边缘黑帽"])
	// rejected by VLM -> MUST be P3, NOT falsely treated as dual-branch consensus!
	bSingleFP, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"2": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.30, "boxes": []Box{}}),
		"3": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.70, "boxes": []Box{{X1: 5, Y1: 5, X2: 20, Y2: 20}}}),
	}, []Box{
		{
			X1: 5, Y1: 5, X2: 20, Y2: 20, Label: "Other", Score: 0.70,
			Sources:      []string{"opencv", "OpenCV 边缘黑帽"},
			Rejected:     true,
			ReviewStatus: ReviewStatusVLMDropped,
		},
	}, nil, ImageDone)
	if bSingleFP != TriageBucketP3OK {
		t.Fatalf("single-branch VLM-rejected CV FP got %q, want %q", bSingleFP, TriageBucketP3OK)
	}

	// Case C: True dual-branch consensus (both DINOv2 and CV hit) rejected by VLM -> MUST stay P1 suspect.
	bDualRej, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"2": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.68, "boxes": []Box{{X1: 5, Y1: 5, X2: 20, Y2: 20}}}),
		"3": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.60, "boxes": []Box{{X1: 6, Y1: 6, X2: 21, Y2: 21}}}),
	}, []Box{
		{X1: 5, Y1: 5, X2: 20, Y2: 20, Label: "Other", Score: 0.68, Rejected: true, ReviewStatus: ReviewStatusVLMDropped},
	}, nil, ImageDone)
	if bDualRej != TriageBucketP1Suspect {
		t.Fatalf("dual-branch VLM-rejected candidate got %q, want %q", bDualRej, TriageBucketP1Suspect)
	}
}

func TestMergePreferConsensusTracksDistinctBranchesNotSourceLength(t *testing.T) {
	// Branch 1 (DINOv2) has box A (score 0.60, overlaps branch 2 box) and Branch 2 (OpenCV) has
	// higher-score single-branch box B (score 0.90) + consensus box A2 (score 0.55).
	// Both branches already carry source_model in Sources; branchNames differ from model keys.
	br1 := []Box{
		{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "Other", Score: 0.60, Sources: []string{"dinov2"}},
	}
	br2 := []Box{
		{X1: 200, Y1: 200, X2: 240, Y2: 240, Label: "Other", Score: 0.90, Sources: []string{"opencv"}},
		{X1: 12, Y1: 12, X2: 52, Y2: 52, Label: "Other", Score: 0.55, Sources: []string{"opencv"}},
	}
	names := []string{"DINOv2 记忆库", "OpenCV 边缘黑帽"}

	out, _ := MergeMultiBranchResults([][]Box{br1, br2}, names, "", nil, 0, 300, 300, map[string]any{
		"strategy":      "prefer_consensus",
		"iou_threshold": 0.45,
	})
	if len(out) != 2 {
		t.Fatalf("expected 2 merged boxes, got %d", len(out))
	}
	// Consensus box (around 10..50) MUST rank first even though single-branch box has higher score 0.90!
	if out[0].X1 > 50 {
		t.Fatalf("expected 2-branch consensus box first, got %+v", out)
	}
}

func TestResolveNearestOKExcludesSelfInPseudoOKPool(t *testing.T) {
	svc := &Service{}
	target := image.NewRGBA(image.Rect(0, 0, 64, 64))
	other := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			target.SetRGBA(x, y, color.RGBA{R: 200, G: 200, B: 200, A: 255})
			other.SetRGBA(x, y, color.RGBA{R: 120, G: 130, B: 140, A: 255})
		}
	}
	pool := []okRefCandidate{
		{
			jobImgID: 1, datasetID: 6, imageID: 42, fileName: "self.jpg", domainGroup: "cam4__c0",
			img: target, desc: ComputeCompactVisualDescriptor(target),
		},
		{
			jobImgID: 2, datasetID: 6, imageID: 43, fileName: "other.jpg", domainGroup: "cam4__c0",
			img: other, desc: ComputeCompactVisualDescriptor(other),
		},
	}
	prefDS := int64(6)
	prefImg := int64(42) // points to target itself!
	refImg, refFile, did, iid, _ := svc.resolveNearestOKForTargetInDomain(
		context.Background(), 1, nil, pool, target, &prefDS, &prefImg, "cam4__c0", 6, 42,
	)
	if refImg == nil || iid == nil || *iid != 43 || did == nil || *did != 6 || refFile != "other.jpg" {
		t.Fatalf("expected self-exclusion to pick image 43 (other.jpg), got did=%v iid=%v file=%q", did, iid, refFile)
	}
}

func TestYoloLeakTriagePresetNormalizesAndFiltersBucketA(t *testing.T) {
	var preset *WorkflowPreset
	for i := range RecommendedPresets {
		if RecommendedPresets[i].Key == "yolo_leak_triage" {
			preset = &RecommendedPresets[i]
			break
		}
	}
	if preset == nil {
		t.Fatal("missing yolo_leak_triage in RecommendedPresets")
	}
	if preset.NeedsOKSamples {
		t.Fatal("yolo_leak_triage must have NeedsOKSamples=false")
	}
	if !preset.UsesVLM || !preset.ProducesHeatmaps {
		t.Fatalf("yolo_leak_triage expected UsesVLM=true & ProducesHeatmaps=true, got %+v", preset)
	}

	rawSteps := make([]PipelineStep, len(preset.Steps))
	for i, ps := range preset.Steps {
		rawSteps[i] = PipelineStep{
			NodeKey:             ps.NodeKey,
			Title:               ps.Title,
			Model:               ps.Model,
			Params:              ps.Params,
			ImageSourceStep:     ps.ImageSourceStep,
			OKSamplesSourceStep: ps.OKSamplesSourceStep,
			ProcessOKSamples:    ps.ProcessOKSamples,
			BoxesSourceStep:     ps.BoxesSourceStep,
			MasksSourceStep:     ps.MasksSourceStep,
			HeatmapSourceStep:   ps.HeatmapSourceStep,
			PointsSourceStep:    ps.PointsSourceStep,
			MergeSourceSteps:    ps.MergeSourceSteps,
			MergeSourceLabels:   ps.MergeSourceLabels,
			RouteGuards:         ps.RouteGuards,
			Disabled:            ps.Disabled,
		}
	}
	steps, err := normalizePipeline(rawSteps)
	if err != nil {
		t.Fatalf("normalizePipeline(yolo_leak_triage): %v", err)
	}
	byKey := map[string]int{}
	for i, st := range steps {
		byKey[st.NodeKey] = i
		if st.Disabled {
			t.Errorf("step %q unexpectedly disabled", st.NodeKey)
		}
	}
	filterIdx, ok := byKey["filter_a"]
	if !ok {
		t.Fatal("missing filter_a step in yolo_leak_triage preset")
	}
	for _, pre := range []string{"dino_c", "cv_c", "merge_c"} {
		for _, vlm := range []string{"vlm_a", "vlm_b", "vlm_c"} {
			if byKey[pre] >= byKey[vlm] {
				t.Errorf("preset step %s (%d) must precede %s (%d)", pre, byKey[pre], vlm, byKey[vlm])
			}
		}
	}

	// Simulate Bucket A image with 0.88 small true defect (6x6), 0.42 large true defect,
	// and a 0.12 sub-threshold secondary noise box from YOLO conf=0.05.
	yoloBoxes := []Box{
		{X1: 20, Y1: 20, X2: 26, Y2: 26, Label: "MaDian", Score: 0.88, SourceModel: ModelYOLO},
		{X1: 50, Y1: 50, X2: 280, Y2: 220, Label: "KeShang", Score: 0.42, SourceModel: ModelYOLO},
		{X1: 120, Y1: 120, X2: 145, Y2: 145, Label: "Zang", Score: 0.12, SourceModel: ModelYOLO},
	}
	opts := BoxPostprocessOptionsFromParams(steps[filterIdx].Params)
	kept, dropped := FilterAndPostprocessBoxes(yoloBoxes, 300, 240, opts)
	if len(kept) != 2 || len(dropped) != 1 || dropped[0].Score != 0.12 {
		t.Fatalf("filter_a must drop only 0.12 noise box while keeping small 0.88 & large 0.42 boxes; kept=%+v dropped=%+v", kept, dropped)
	}

	// Toggling off DINOv2 (boxes_1) in merge_c must actually disable dino_c (not stay pinned by a spurious HeatmapSourceStep).
	disabledSteps := make([]PipelineStep, len(steps))
	copy(disabledSteps, steps)
	mergeCIdx := byKey["merge_c"]
	mergeCParams := map[string]any{}
	for k, v := range disabledSteps[mergeCIdx].Params {
		mergeCParams[k] = v
	}
	mergeCParams["enabled_inputs"] = map[string]bool{"boxes_1": false, "boxes_2": true}
	disabledSteps[mergeCIdx].Params = mergeCParams
	ResolveDisabledDAGSteps(disabledSteps)
	if !disabledSteps[byKey["dino_c"]].Disabled {
		t.Fatalf("disabling boxes_1 in merge_c must mark dino_c disabled")
	}
	if disabledSteps[byKey["cv_c"]].Disabled || disabledSteps[byKey["vlm_c"]].Disabled {
		t.Fatalf("cv_c and vlm_c must remain enabled when only boxes_1 is disabled")
	}

	// Failed Bucket A image (e.g. VLM read error) must flag as P2YoloFP rather than P2YoloOK.
	yoloSnap, _ := json.Marshal(map[string]any{"model": ModelYOLO, "max_conf": 0.90})
	bFailA, _ := ComputeImageTriage(steps, map[string]json.RawMessage{"1": yoloSnap}, []Box{
		{X1: 10, Y1: 10, X2: 40, Y2: 40, Label: "KeShang", Score: 0.90},
	}, nil, ImageFailed)
	if bFailA != TriageBucketP2YoloFP {
		t.Fatalf("failed Bucket A image got %q, want %q", bFailA, TriageBucketP2YoloFP)
	}
}

func TestComputeImageTriageStepIndexResolution(t *testing.T) {
	snap := func(m map[string]any) json.RawMessage {
		b, _ := json.Marshal(m)
		return b
	}

	// Case 1: Sparse PipelineStep slice with explicit StepIndex values (1 and 5) must read stepOuts["1"] and stepOuts["5"].
	sparseSteps := []PipelineStep{
		{StepIndex: 1, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{StepIndex: 5, Model: ModelDINOv2},
	}
	bYolo, _ := ComputeImageTriage(sparseSteps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.90}),
	}, []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10, Label: "KeShang", Score: 0.90}}, nil, ImageDone)
	if bYolo != TriageBucketP2YoloOK {
		t.Fatalf("sparse step YOLO high-conf got %q, want %q", bYolo, TriageBucketP2YoloOK)
	}
	bOK, sOK := ComputeImageTriage(sparseSteps, map[string]json.RawMessage{
		"1": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"5": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.12, "boxes": []Box{}}),
	}, nil, nil, ImageDone)
	if bOK != TriageBucketP3OK || sOK <= 0 {
		t.Fatalf("sparse step DINOv2 clean got (%q, %.4f), want (%q, >0)", bOK, sOK, TriageBucketP3OK)
	}

	// Case 2: Zero-initialized PipelineStep literals (StepIndex omitted == 0) must fall back to slice position idx ("0", "1").
	zeroInitSteps := []PipelineStep{
		{Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{Model: ModelDINOv2},
	}
	bZeroYolo, _ := ComputeImageTriage(zeroInitSteps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.85}),
	}, []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10, Label: "KeShang", Score: 0.85}}, nil, ImageDone)
	if bZeroYolo != TriageBucketP2YoloOK {
		t.Fatalf("zero-init step YOLO high-conf got %q, want %q", bZeroYolo, TriageBucketP2YoloOK)
	}
	bZeroOK, sZeroOK := ComputeImageTriage(zeroInitSteps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"1": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.25, "boxes": []Box{}}),
	}, nil, nil, ImageDone)
	if bZeroOK != TriageBucketP3OK || sZeroOK <= 0 {
		t.Fatalf("zero-init step DINOv2 clean got (%q, %.4f), want (%q, >0)", bZeroOK, sZeroOK, TriageBucketP3OK)
	}

	// Case 3: Out-of-order sparse slice with explicit StepIndex == 0 at idx > 0 must still honor StepIndex == 0.
	outOfOrderSteps := []PipelineStep{
		{StepIndex: 5, Model: ModelDINOv2},
		{StepIndex: 0, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
	}
	bOOC, _ := ComputeImageTriage(outOfOrderSteps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.88}),
		"5": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.10, "boxes": []Box{}}),
	}, []Box{{X1: 1, Y1: 1, X2: 10, Y2: 10, Label: "KeShang", Score: 0.88}}, nil, ImageDone)
	if bOOC != TriageBucketP2YoloOK {
		t.Fatalf("out-of-order sparse step YOLO at StepIndex=0 got %q, want %q", bOOC, TriageBucketP2YoloOK)
	}
}

func TestPlaneMultiModalTriageBucketAGateCalibratedEscalationAndPostFilter(t *testing.T) {
	var preset *WorkflowPreset
	for i := range RecommendedPresets {
		if RecommendedPresets[i].Key == "yolo_leak_triage_plane" {
			preset = &RecommendedPresets[i]
			break
		}
	}
	if preset == nil {
		t.Fatal("missing yolo_leak_triage_plane in RecommendedPresets")
	}
	rawSteps := make([]PipelineStep, len(preset.Steps))
	for i, ps := range preset.Steps {
		rawSteps[i] = PipelineStep{
			NodeKey:             ps.NodeKey,
			Title:               ps.Title,
			Model:               ps.Model,
			Params:              ps.Params,
			ImageSourceStep:     ps.ImageSourceStep,
			OKSamplesSourceStep: ps.OKSamplesSourceStep,
			ProcessOKSamples:    ps.ProcessOKSamples,
			BoxesSourceStep:     ps.BoxesSourceStep,
			MasksSourceStep:     ps.MasksSourceStep,
			HeatmapSourceStep:   ps.HeatmapSourceStep,
			PointsSourceStep:    ps.PointsSourceStep,
			MergeSourceSteps:    ps.MergeSourceSteps,
			MergeSourceLabels:   ps.MergeSourceLabels,
			RouteGuards:         ps.RouteGuards,
			Disabled:            ps.Disabled,
		}
	}
	steps, err := normalizePipeline(rawSteps)
	if err != nil {
		t.Fatalf("normalizePipeline(yolo_leak_triage_plane): %v", err)
	}
	if !PipelineEnablesTriage(steps) {
		t.Fatal("yolo_leak_triage_plane must enable 5-tier AI triage")
	}
	snap := func(m map[string]any) json.RawMessage {
		b, _ := json.Marshal(m)
		return b
	}

	// 1. Bucket A high-confidence (>= 0.65) bypasses VLM straight to P2a_YOLO_OK.
	bAHigh, rAHigh := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.88}),
		"12": snap(map[string]any{"model": ModelVLM, "skipped": true}),
	}, []Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.88, SourceModel: ModelYOLO}}, nil, ImageDone)
	if bAHigh != TriageBucketP2YoloOK {
		t.Fatalf("Bucket A >=0.65 bypass got %q, want %q", bAHigh, TriageBucketP2YoloOK)
	}

	// 2. Bucket A mid-confidence (0.25 <= conf < 0.65) MUST stay in Bucket A (NOT reclassified as Bucket B
	//    even though if_a_gate checks max_conf >= 0.65!): VLM confirm -> P2a, VLM conflict -> P2b.
	bAMidOK, rAMidOK := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.45}),
	}, []Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.45, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.86}}}, nil, ImageDone)
	if bAMidOK != TriageBucketP2YoloOK {
		t.Fatalf("Bucket A mid-conf (0.45) VLM confirmed got %q, want %q", bAMidOK, TriageBucketP2YoloOK)
	}
	bAMidFP, rAMidFP := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.45}),
	}, []Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.45, ReviewStatus: ReviewStatusVLMConflict, VLM: &VLMBoxVerdict{IsDefect: false, Confidence: 0.80, ReviewStatus: ReviewStatusVLMConflict}}}, nil, ImageDone)
	if bAMidFP != TriageBucketP2YoloFP {
		t.Fatalf("Bucket A mid-conf (0.45) VLM conflict got %q, want %q", bAMidFP, TriageBucketP2YoloFP)
	}

	// 3. Bucket C DINOv2-S/14 micro-defect (max_score=0.34 < 0.60, effective_threshold=0.25) survives cv_white_filter:
	//    - VLM confirms -> P0_LEAK (without fabricating +0.06 dual-consensus bonus from post-filter!)
	//    - VLM rejects with drop_rejected=false (vlm_conflict) -> P1_SUSPECT (NOT buried in P3_OK!)
	//    - VLM rejects with drop_rejected=true (vlm_dropped) -> ALSO P1_SUSPECT because 0.34 >= 0.25 * 0.85!
	dinoBox := Box{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.68, SourceModel: ModelDINOv2}
	bCConfirm, rCConfirm := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.68, "boxes": []Box{dinoBox}}),
	}, []Box{{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.90, SourceModel: ModelDINOv2, Sources: []string{"dinov2", "opencv"}, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.90}}}, nil, ImageDone)
	if bCConfirm != TriageBucketP0Leak {
		t.Fatalf("Bucket C VLM confirmed DINOv2 leak got %q, want %q", bCConfirm, TriageBucketP0Leak)
	}
	// Verify cv_white_filter did NOT fabricate dualConsensus (+0.06): 0.80 + 0.12*0.90 = 0.908 (not 0.968).
	if rCConfirm > 0.92 {
		t.Fatalf("cv_white_filter post-filter fabricated false dual-branch consensus bonus: score=%.4f", rCConfirm)
	}

	bCConflict, rCConflict := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.68, "boxes": []Box{dinoBox}}),
	}, []Box{{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.68, Rejected: false, ReviewStatus: ReviewStatusVLMConflict, VLM: &VLMBoxVerdict{IsDefect: false, Confidence: 0.78, ReviewStatus: ReviewStatusVLMConflict}}}, nil, ImageDone)
	if bCConflict != TriageBucketP1Suspect {
		t.Fatalf("Bucket C drop_rejected=false DINOv2 micro-defect got %q, want %q", bCConflict, TriageBucketP1Suspect)
	}

	bCDropped, rCDropped := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.68, "boxes": []Box{dinoBox}}),
	}, []Box{{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.68, Rejected: true, ReviewStatus: ReviewStatusVLMDropped}}, nil, ImageDone)
	if bCDropped != TriageBucketP1Suspect {
		t.Fatalf("Bucket C drop_rejected=true DINOv2 calibrated hit (0.34 >= 0.85*0.25) got %q, want %q", bCDropped, TriageBucketP1Suspect)
	}

	// 4. Bucket C white-background FP filtered out by cv_white_filter (dino_c had 1 box, cv_white_filter dropped to 0) -> MUST go to P3_OK!
	bWhiteFiltered, rWhiteFiltered := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}}),
	}, []Box{}, nil, ImageDone)
	if bWhiteFiltered != TriageBucketP3OK {
		t.Fatalf("white-bg filtered Bucket C image got %q, want %q", bWhiteFiltered, TriageBucketP3OK)
	}

	// 4b. Clean 0-box Bucket C image under threshold_multiplier=0.72 (p99=0.25 -> eff_thr=0.18,
	//     normal <p99 single-patch noise max_score=0.23 suppressed by min_area/min_core_ratio -> ratio=1.28)
	//     MUST stay in P3_OK rather than falsely flooding P1_SUSPECT!
	bCleanSubP99, rCleanSubP99 := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.23, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.18}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}, "scalars": map[string]any{"box_count": 0, "skipped_empty_boxes": true}}),
	}, []Box{}, nil, ImageDone)
	if bCleanSubP99 != TriageBucketP3OK || rCleanSubP99 <= 0 || rCleanSubP99 >= 0.19 {
		t.Fatalf("clean <p99 0-box Bucket C image (ratio=1.28) got (%q, %.4f), want (%q, (0, 0.19))", bCleanSubP99, rCleanSubP99, TriageBucketP3OK)
	}

	// 4c. Catastrophic unboxed Bucket C image (e.g. >70% full-part oxidation dropped by max_box_frac,
	//     max_score=0.40 >= 2.0*0.18) MUST still escalate to P1_SUSPECT.
	bExtremeUnboxed, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.40, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.18}}),
		"11": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}, "scalars": map[string]any{"box_count": 0, "skipped_empty_boxes": true}}),
	}, []Box{}, nil, ImageDone)
	if bExtremeUnboxed != TriageBucketP1Suspect {
		t.Fatalf("extreme unboxed Bucket C anomaly (ratio=2.22) got %q, want %q", bExtremeUnboxed, TriageBucketP1Suspect)
	}

	// 5. Pure-black trigger failure frame intercepted at pre_roi -> MUST be isolated in P1_SUSPECT, NEVER P3_OK!
	blackPreSnap := snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": true, "mean_luma": 1.2}})
	normalPreSnap := snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false, "mean_luma": 182.5}})
	if !EvaluateIfElseConditions(map[string]json.RawMessage{"0": blackPreSnap}, nil, steps[1].Params) {
		t.Fatal("if_black must match is_black_frame=true")
	}
	if EvaluateIfElseConditions(map[string]json.RawMessage{"0": normalPreSnap}, nil, steps[1].Params) {
		t.Fatal("if_black must NOT match is_black_frame=false")
	}
	if EvaluateIfElseConditions(map[string]json.RawMessage{}, nil, steps[1].Params) {
		t.Fatal("if_black must NOT match missing pre_roi snapshot")
	}

	bBlack, rBlack := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  blackPreSnap,
		"4":  snap(map[string]any{"model": ModelYOLO, "skipped": true}),
		"10": snap(map[string]any{"model": ModelDINOv2, "skipped": true}),
	}, []Box{}, nil, ImageDone)
	if bBlack != TriageBucketP1Suspect {
		t.Fatalf("pure-black trigger failure frame got %q, want %q", bBlack, TriageBucketP1Suspect)
	}

	// Verify monotonic descending score ordering across all 5 tiers!
	if !(rCConfirm > rCConflict && rCConflict > rBlack && rBlack > rAMidFP && rAMidFP > rAMidOK && rAMidOK > rAHigh && rAHigh > rWhiteFiltered) {
		t.Fatalf("risk scores not monotonically ordered: P0=%.4f P1_dino=%.4f P1_black=%.4f P2b=%.4f P2a_mid=%.4f P2a_high=%.4f P3=%.4f (P1_drop=%.4f)",
			rCConfirm, rCConflict, rBlack, rAMidFP, rAMidOK, rAHigh, rWhiteFiltered, rCDropped)
	}
}

func TestReadOKSampleBytesFallsBackToStepImagesForPseudoOK(t *testing.T) {
	st, err := storage.New(t.TempDir())
	if err != nil {
		t.Fatalf("storage.New: %v", err)
	}
	svc := &Service{storage: st}
	ctx := context.Background()
	const (
		jobID    int64 = 7
		jobImgID int64 = 101
	)
	stepZero := 0

	// 1. Pseudo-OK target image cropped by step 0 lives in step_images/ (no step_ok_images/ entry).
	stepImgDir := filepath.Join(svc.jobDir(jobID), "step_images")
	if err := os.MkdirAll(stepImgDir, 0o755); err != nil {
		t.Fatalf("mkdir step_images: %v", err)
	}
	wantCropped := []byte("cropped-cam8-roi-png")
	if err := os.WriteFile(filepath.Join(stepImgDir, stepOutputImageFileName(stepZero, jobImgID)), wantCropped, 0o644); err != nil {
		t.Fatalf("write step_images: %v", err)
	}
	got, err := svc.readOKSampleBytes(ctx, jobID, jobImgID, 1, 999, &stepZero)
	if err != nil {
		t.Fatalf("readOKSampleBytes pseudo-OK fallback: %v", err)
	}
	if !bytes.Equal(got, wantCropped) {
		t.Fatalf("readOKSampleBytes got %q, want %q", got, wantCropped)
	}

	// 2. When explicit step_ok_images/ exists, it takes precedence over step_images/.
	okImgDir := filepath.Join(svc.jobDir(jobID), "step_ok_images")
	if err := os.MkdirAll(okImgDir, 0o755); err != nil {
		t.Fatalf("mkdir step_ok_images: %v", err)
	}
	wantExplicitOK := []byte("explicit-ok-step0-png")
	if err := os.WriteFile(filepath.Join(okImgDir, stepOKImageFileName(stepZero, jobImgID)), wantExplicitOK, 0o644); err != nil {
		t.Fatalf("write step_ok_images: %v", err)
	}
	gotExplicit, err := svc.readOKSampleBytes(ctx, jobID, jobImgID, 1, 999, &stepZero)
	if err != nil {
		t.Fatalf("readOKSampleBytes explicit ok: %v", err)
	}
	if !bytes.Equal(gotExplicit, wantExplicitOK) {
		t.Fatalf("readOKSampleBytes explicit got %q, want %q", gotExplicit, wantExplicitOK)
	}
}

func TestPseudoOKRefPoolAndBatchTriageDB(t *testing.T) {
	db := dbtest.New(t)
	ctx := context.Background()

	var dsID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin)
		VALUES ('triage_ds', 'triage_ds', 'upload') RETURNING id`).Scan(&dsID); err != nil {
		t.Fatalf("insert dataset: %v", err)
	}
	const numImgs = 8
	imgIDs := make([]int64, numImgs)
	now := time.Now().UTC()
	for i := range imgIDs {
		rel := fmt.Sprintf("cam0/img_%02d.jpg", i)
		if err := db.Pool.QueryRow(ctx, `INSERT INTO dataset_images (dataset_id, rel_path, size_bytes, mod_time)
			VALUES ($1, $2, 100, $3) RETURNING id`,
			dsID, rel, now).Scan(&imgIDs[i]); err != nil {
			t.Fatalf("insert dataset_image %d: %v", i, err)
		}
	}
	var jobID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, status, pipeline)
		VALUES ('triage_job', 'running', '[]'::jsonb) RETURNING id`).Scan(&jobID); err != nil {
		t.Fatalf("insert prelabel_job: %v", err)
	}

	// cam0__c0:
	//   Row 0: failed with 0 boxes -> MUST be excluded from pseudo-OK pool
	//   Row 1: done with active box -> MUST be excluded
	//   Row 2: done, rejected-only Bucket B box, skipped dinov2 -> ranks LAST in cam0__c0
	//   Row 3: done, 0 boxes, dinov2 max_score=0.45, position=3 -> ranks 2nd in cam0__c0
	//   Row 4: done, 0 boxes, dinov2 max_score=0.12, position=4 -> ranks 1st in cam0__c0 (cleanest!)
	//   Row 5: done, 0 boxes, fallback=skip (max_score=null), position=5 -> ranks 3rd (ahead of rejected-only row 2, after evaluated 0.12 & 0.45!)
	//   Row 7: done, 0 boxes, pure-black frame (scalars.is_black_frame=true) -> MUST be excluded from pseudo-OK pool & triaged to P1!
	// cam1__c0:
	//   Row 6: done, 0 boxes, dinov2 max_score=0.20 -> ranks 1st in cam1__c0
	rowsSpec := []struct {
		pos         int
		status      string
		boxes       string
		stepOuts    string
		domainGroup string
	}{
		{0, ImageFailed, `[]`, `{}`, "cam0__c0"},
		{1, ImageDone, `[{"x1":1,"y1":1,"x2":10,"y2":10,"label":"KeShang","score":0.9}]`, `{"1":{"model":"yolo","max_conf":0.9}}`, "cam0__c0"},
		{2, ImageDone, `[{"x1":1,"y1":1,"x2":10,"y2":10,"label":"Other","score":0.12,"rejected":true}]`, `{"1":{"model":"yolo","max_conf":0.12},"5":{"model":"dinov2","skipped":true}}`, "cam0__c0"},
		{3, ImageDone, `[]`, `{"1":{"model":"yolo","max_conf":0.0},"5":{"model":"dinov2","max_score":0.45,"boxes":[]}}`, "cam0__c0"},
		{4, ImageDone, `[]`, `{"1":{"model":"yolo","max_conf":0.0},"5":{"model":"dinov2","max_score":0.12,"boxes":[]}}`, "cam0__c0"},
		{5, ImageDone, `[]`, `{"1":{"model":"yolo","max_conf":0.0},"5":{"model":"dinov2","max_score":null,"boxes":[]}}`, "cam0__c0"},
		{6, ImageDone, `[]`, `{"1":{"model":"yolo","max_conf":0.0},"5":{"model":"dinov2","max_score":0.20,"boxes":[]}}`, "cam1__c0"},
		{7, ImageDone, `[]`, `{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":true}},"1":{"model":"yolo","skipped":true},"5":{"model":"dinov2","skipped":true}}`, "cam0__c0"},
	}
	for i, r := range rowsSpec {
		rel := fmt.Sprintf("cam0/img_%02d.jpg", i)
		fname := fmt.Sprintf("img_%02d.jpg", i)
		if _, err := db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
				job_id, dataset_id, image_id, position, rel_path, file_name, role, status, boxes, step_outputs, domain_group
			) VALUES ($1, $2, $3, $4, $5, $6, 'target', $7, $8::jsonb, $9::jsonb, $10)`,
			jobID, dsID, imgIDs[i], r.pos, rel, fname, r.status, r.boxes, r.stepOuts, r.domainGroup); err != nil {
			t.Fatalf("insert prelabel_job_image %d: %v", i, err)
		}
	}

	svc := &Service{db: db.Pool}
	cands, err := svc.selectPseudoOKRefCandidates(ctx, jobID)
	if err != nil {
		t.Fatalf("selectPseudoOKRefCandidates: %v", err)
	}
	if len(cands) != 5 {
		t.Fatalf("expected 5 clean non-failed non-black candidates (excluding failed row 0, boxed row 1, black row 7), got %d: %+v", len(cands), cands)
	}
	// Interleaved by rn, domain_group: rn=1 -> [cam0:row4(0.12), cam1:row6(0.20)], rn=2 -> [cam0:row3(0.45)], rn=3 -> [cam0:row5(0-box null)], rn=4 -> [cam0:row2(rejected-only null)].
	wantOrder := []int64{imgIDs[4], imgIDs[6], imgIDs[3], imgIDs[5], imgIDs[2]}
	for i, want := range wantOrder {
		if cands[i].imageID != want {
			t.Fatalf("candidate[%d] imageID=%d want %d (all=%+v)", i, cands[i].imageID, want, cands)
		}
	}

	// Verify chunked batch unnest UPDATE in computeTriageForJob.
	steps := []PipelineStep{
		{StepIndex: 0, Model: ModelOpenCV},
		{StepIndex: 1, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{StepIndex: 5, Model: ModelDINOv2},
	}
	if err := svc.computeTriageForJob(ctx, jobID, steps); err != nil {
		t.Fatalf("computeTriageForJob: %v", err)
	}
	var b0, b1, b4, b7 string
	var s4 float64
	if err := db.Pool.QueryRow(ctx, `SELECT triage_bucket FROM prelabel_job_images WHERE job_id = $1 AND position = 0`, jobID).Scan(&b0); err != nil {
		t.Fatalf("scan row 0: %v", err)
	}
	if err := db.Pool.QueryRow(ctx, `SELECT triage_bucket FROM prelabel_job_images WHERE job_id = $1 AND position = 1`, jobID).Scan(&b1); err != nil {
		t.Fatalf("scan row 1: %v", err)
	}
	if err := db.Pool.QueryRow(ctx, `SELECT triage_bucket, risk_score FROM prelabel_job_images WHERE job_id = $1 AND position = 4`, jobID).Scan(&b4, &s4); err != nil {
		t.Fatalf("scan row 4: %v", err)
	}
	if err := db.Pool.QueryRow(ctx, `SELECT triage_bucket FROM prelabel_job_images WHERE job_id = $1 AND position = 7`, jobID).Scan(&b7); err != nil {
		t.Fatalf("scan row 7: %v", err)
	}
	if b0 != TriageBucketP1Suspect || b1 != TriageBucketP2YoloOK || b4 != TriageBucketP3OK || s4 <= 0 || b7 != TriageBucketP1Suspect {
		t.Fatalf("unexpected triage results: row0=%q row1=%q row4=%q (score=%.4f) row7=%q", b0, b1, b4, s4, b7)
	}
}

func TestPlaneMultiModalRoutingAndTriageEndToEndDB(t *testing.T) {
	db := dbtest.New(t)
	ctx := context.Background()

	var preset *WorkflowPreset
	for i := range RecommendedPresets {
		if RecommendedPresets[i].Key == "yolo_leak_triage_plane" {
			preset = &RecommendedPresets[i]
			break
		}
	}
	if preset == nil {
		t.Fatal("missing yolo_leak_triage_plane preset")
	}
	rawSteps := make([]PipelineStep, len(preset.Steps))
	for i, ps := range preset.Steps {
		rawSteps[i] = PipelineStep{
			NodeKey:             ps.NodeKey,
			Title:               ps.Title,
			Model:               ps.Model,
			Params:              ps.Params,
			ImageSourceStep:     ps.ImageSourceStep,
			OKSamplesSourceStep: ps.OKSamplesSourceStep,
			ProcessOKSamples:    ps.ProcessOKSamples,
			BoxesSourceStep:     ps.BoxesSourceStep,
			MasksSourceStep:     ps.MasksSourceStep,
			HeatmapSourceStep:   ps.HeatmapSourceStep,
			PointsSourceStep:    ps.PointsSourceStep,
			MergeSourceSteps:    ps.MergeSourceSteps,
			MergeSourceLabels:   ps.MergeSourceLabels,
			RouteGuards:         ps.RouteGuards,
			Disabled:            ps.Disabled,
		}
	}
	steps, err := normalizePipeline(rawSteps)
	if err != nil {
		t.Fatalf("normalizePipeline(yolo_leak_triage_plane): %v", err)
	}

	var dsID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO datasets (name, dir_name, origin)
		VALUES ('plane_ds', 'plane_ds', 'upload') RETURNING id`).Scan(&dsID); err != nil {
		t.Fatalf("insert dataset: %v", err)
	}
	const numImgs = 8
	imgIDs := make([]int64, numImgs)
	now := time.Now().UTC()
	for i := range imgIDs {
		rel := fmt.Sprintf("cam8/img_%02d.jpg", i)
		if err := db.Pool.QueryRow(ctx, `INSERT INTO dataset_images (dataset_id, rel_path, size_bytes, mod_time)
			VALUES ($1, $2, 100, $3) RETURNING id`,
			dsID, rel, now).Scan(&imgIDs[i]); err != nil {
			t.Fatalf("insert dataset_image %d: %v", i, err)
		}
	}
	stepsJSON, _ := json.Marshal(steps)
	var jobID int64
	if err := db.Pool.QueryRow(ctx, `INSERT INTO prelabel_jobs (name, status, pipeline)
		VALUES ('plane_triage_e2e', 'running', $1::jsonb) RETURNING id`, stepsJSON).Scan(&jobID); err != nil {
		t.Fatalf("insert prelabel_job: %v", err)
	}

	// 8 archetypes covering every branch of yolo_leak_triage_plane:
	//   0: pure-black frame -> P1_SUSPECT, excluded from pseudo-OK pool
	//   1: Bucket A1 (YOLO 0.88 >= 0.65, skips vlm_a) -> P2a_YOLO_OK
	//   2: Bucket A2 (YOLO 0.45, vlm_a confirms) -> P2a_YOLO_OK
	//   3: Bucket A2 (YOLO 0.45, vlm_a conflicts) -> P2b_YOLO_FP
	//   4: Bucket B (YOLO 0.14, vlm_b confirms) -> P0_LEAK
	//   5: Bucket C (DINOv2 0.30/eff=0.22, cv_white_filter keeps, vlm_c drop_rejected=false rejects) -> P1_SUSPECT
	//   6: Bucket C (DINOv2 0.34/eff=0.22, cv_white_filter drops to 0) -> P3_OK, eligible as pseudo-OK
	//   7: Bucket C (DINOv2 0.23/eff=0.18, 0 boxes <p99) -> P3_OK, cleanest pseudo-OK
	rows := []struct {
		pos        int
		boxes      string
		stepOuts   string
		wantBucket string
	}{
		{
			0, `[]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":true}},"4":{"model":"yolo","skipped":true},"10":{"model":"dinov2","skipped":true}}`,
			TriageBucketP1Suspect,
		},
		{
			1, `[{"x1":10,"y1":10,"x2":50,"y2":50,"label":"KeShang","score":0.88,"source_model":"yolo"}]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.88},"12":{"model":"vlm","skipped":true}}`,
			TriageBucketP2YoloOK,
		},
		{
			2, `[{"x1":10,"y1":10,"x2":50,"y2":50,"label":"KeShang","score":0.45,"review_status":"vlm_labeled","vlm":{"is_defect":true,"confidence":0.87}}]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.45}}`,
			TriageBucketP2YoloOK,
		},
		{
			3, `[{"x1":10,"y1":10,"x2":50,"y2":50,"label":"KeShang","score":0.45,"review_status":"vlm_conflict","vlm":{"is_defect":false,"confidence":0.79,"review_status":"vlm_conflict"}}]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.45}}`,
			TriageBucketP2YoloFP,
		},
		{
			4, `[{"x1":12,"y1":12,"x2":40,"y2":40,"label":"Other","score":0.85,"review_status":"vlm_labeled","vlm":{"is_defect":true,"confidence":0.85}}]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.14}}`,
			TriageBucketP0Leak,
		},
		{
			5, `[{"x1":20,"y1":20,"x2":45,"y2":45,"label":"Other","score":0.68,"source_model":"dinov2","sources":["dinov2","opencv"],"review_status":"vlm_conflict","vlm":{"is_defect":false,"confidence":0.75,"review_status":"vlm_conflict"}}]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.0},"10":{"model":"dinov2","max_score":0.30,"boxes":[{"x1":20,"y1":20,"x2":45,"y2":45,"score":0.68}],"scalars":{"effective_threshold":0.22}},"11":{"model":"opencv","max_score":0.68,"boxes":[{"x1":20,"y1":20,"x2":45,"y2":45,"score":0.68}]}}`,
			TriageBucketP1Suspect,
		},
		{
			6, `[]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.0},"10":{"model":"dinov2","max_score":0.34,"boxes":[{"x1":2,"y1":2,"x2":20,"y2":20,"score":0.77}],"scalars":{"effective_threshold":0.22}},"11":{"model":"opencv","max_score":0.0,"boxes":[]}}`,
			TriageBucketP3OK,
		},
		{
			7, `[]`,
			`{"0":{"model":"opencv","boxes":[],"scalars":{"is_black_frame":false}},"4":{"model":"yolo","max_conf":0.0},"10":{"model":"dinov2","max_score":0.23,"boxes":[],"scalars":{"effective_threshold":0.18}},"11":{"model":"opencv","max_score":0.0,"boxes":[],"scalars":{"box_count":0,"skipped_empty_boxes":true}}}`,
			TriageBucketP3OK,
		},
	}
	for i, r := range rows {
		if _, err := db.Pool.Exec(ctx, `INSERT INTO prelabel_job_images (
				job_id, dataset_id, image_id, position, rel_path, file_name, role, status, boxes, step_outputs, domain_group
			) VALUES ($1, $2, $3, $4, $5, $6, 'target', 'done', $7::jsonb, $8::jsonb, 'cam8__c0')`,
			jobID, dsID, imgIDs[i], r.pos, fmt.Sprintf("cam8/img_%02d.jpg", i), fmt.Sprintf("img_%02d.jpg", i), r.boxes, r.stepOuts); err != nil {
			t.Fatalf("insert job image %d: %v", i, err)
		}
	}

	svc := &Service{db: db.Pool}
	cands, err := svc.selectPseudoOKRefCandidates(ctx, jobID)
	if err != nil {
		t.Fatalf("selectPseudoOKRefCandidates: %v", err)
	}
	// Only rows 7 (0.23) and 6 (0.34) qualify; black row 0 and all boxed rows 1..5 are excluded.
	if len(cands) != 2 || cands[0].imageID != imgIDs[7] || cands[1].imageID != imgIDs[6] {
		t.Fatalf("unexpected pseudo-OK candidates: %+v (want [%d, %d])", cands, imgIDs[7], imgIDs[6])
	}

	if err := svc.computeTriageForJob(ctx, jobID, steps); err != nil {
		t.Fatalf("computeTriageForJob: %v", err)
	}
	for _, r := range rows {
		var gotBucket string
		if err := db.Pool.QueryRow(ctx, `SELECT triage_bucket FROM prelabel_job_images WHERE job_id = $1 AND position = $2`,
			jobID, r.pos).Scan(&gotBucket); err != nil {
			t.Fatalf("scan pos %d: %v", r.pos, err)
		}
		if gotBucket != r.wantBucket {
			t.Errorf("pos %d triage_bucket=%q want %q", r.pos, gotBucket, r.wantBucket)
		}
	}
}

func TestComputeImageTriageSoloGrayBandDemotionInAutoCICD(t *testing.T) {
	baseSteps := []PipelineStep{
		{StepIndex: 0, Model: ModelYOLO, Params: map[string]any{"conf": 0.05}},
		{StepIndex: 1, Model: ModelIfElse, Params: map[string]any{
			"compiled_conditions": []CompiledCondition{{SourceStepIndex: 0, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"}},
		}},
		{StepIndex: 2, Model: ModelDINOv2},
		{StepIndex: 3, Model: ModelResultMerge, Params: map[string]any{
			"strategy":             "concat",
			"triage_merge":         true,
			"solo_gray_band_to_p1": true,
		}},
	}

	// 1. Solo YOLO gray-band (0.14) confirmed by VLM WITHOUT heterogeneous anomaly consensus -> demoted to P1_SUSPECT!
	outsSolo := map[string]json.RawMessage{
		"0": json.RawMessage(`{"model":"yolo","max_conf":0.14,"boxes":[{"x1":10,"y1":10,"x2":40,"y2":40,"score":0.14}]}`),
		"2": json.RawMessage(`{"model":"dinov2","skipped":true}`),
	}
	soloBoxes := []Box{{
		X1: 10, Y1: 10, X2: 40, Y2: 40, Label: "Other", Score: 0.14, SourceModel: ModelYOLO,
		VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.86},
	}}
	b1, sc1 := ComputeImageTriage(baseSteps, outsSolo, soloBoxes, nil, ImageDone)
	if b1 != TriageBucketP1Suspect || sc1 < 0.66 || sc1 > 0.80 {
		t.Fatalf("expected solo gray-band with solo_gray_band_to_p1=true to demote to p1_suspect, got (%s, %.4f)", b1, sc1)
	}

	// 2. Gray-band WITH heterogeneous DINOv2 consensus -> still qualifies for P0_LEAK!
	outsHetero := map[string]json.RawMessage{
		"0": json.RawMessage(`{"model":"yolo","max_conf":0.14,"boxes":[{"x1":10,"y1":10,"x2":40,"y2":40,"score":0.14}]}`),
		"2": json.RawMessage(`{"model":"dinov2","max_score":0.82,"boxes":[{"x1":12,"y1":12,"x2":42,"y2":42,"score":0.82}]}`),
	}
	heteroBoxes := []Box{{
		X1: 10, Y1: 10, X2: 40, Y2: 40, Label: "Other", Score: 0.82, SourceModel: ModelYOLO,
		Sources: []string{ModelYOLO, ModelDINOv2},
		VLM:     &VLMBoxVerdict{IsDefect: true, Confidence: 0.86},
	}}
	b2, sc2 := ComputeImageTriage(baseSteps, outsHetero, heteroBoxes, nil, ImageDone)
	if b2 != TriageBucketP0Leak || sc2 < 0.86 {
		t.Fatalf("expected gray-band WITH heterogeneous DINOv2 consensus to stay p0_leak, got (%s, %.4f)", b2, sc2)
	}

	// 3. Without solo_gray_band_to_p1 (human-review triage default) -> Bucket B stays P0_LEAK.
	humanSteps := append([]PipelineStep(nil), baseSteps...)
	humanSteps[3] = PipelineStep{StepIndex: 3, Model: ModelResultMerge, Params: map[string]any{"strategy": "concat", "triage_merge": true}}
	b3, _ := ComputeImageTriage(humanSteps, outsSolo, soloBoxes, nil, ImageDone)
	if b3 != TriageBucketP0Leak {
		t.Fatalf("expected default human triage Bucket B to remain p0_leak, got %s", b3)
	}
}

func TestBluedPlaneTriageBucketAGateRectifyAndPostFilter(t *testing.T) {
	var preset *WorkflowPreset
	for i := range RecommendedPresets {
		if RecommendedPresets[i].Key == "yolo_leak_triage_blued_plane" {
			preset = &RecommendedPresets[i]
			break
		}
	}
	if preset == nil {
		t.Fatal("missing yolo_leak_triage_blued_plane in RecommendedPresets")
	}
	rawSteps := make([]PipelineStep, len(preset.Steps))
	for i, ps := range preset.Steps {
		rawSteps[i] = PipelineStep{
			NodeKey:             ps.NodeKey,
			Title:               ps.Title,
			Model:               ps.Model,
			Params:              ps.Params,
			ImageSourceStep:     ps.ImageSourceStep,
			OKSamplesSourceStep: ps.OKSamplesSourceStep,
			ProcessOKSamples:    ps.ProcessOKSamples,
			BoxesSourceStep:     ps.BoxesSourceStep,
			MasksSourceStep:     ps.MasksSourceStep,
			HeatmapSourceStep:   ps.HeatmapSourceStep,
			PointsSourceStep:    ps.PointsSourceStep,
			MergeSourceSteps:    ps.MergeSourceSteps,
			MergeSourceLabels:   ps.MergeSourceLabels,
			RouteGuards:         ps.RouteGuards,
			Disabled:            ps.Disabled,
		}
	}
	steps, err := normalizePipeline(rawSteps)
	if err != nil {
		t.Fatalf("normalizePipeline(yolo_leak_triage_blued_plane): %v", err)
	}
	if !PipelineEnablesTriage(steps) {
		t.Fatal("yolo_leak_triage_blued_plane must enable 5-tier AI triage")
	}
	snap := func(m map[string]any) json.RawMessage {
		b, _ := json.Marshal(m)
		return b
	}

	// 1. Bucket A high-confidence (>= 0.75) bypasses VLM straight to P2a_YOLO_OK.
	bAHigh, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.82}),
		"13": snap(map[string]any{"model": ModelVLM, "skipped": true}),
	}, []Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.82, SourceModel: ModelYOLO}}, nil, ImageDone)
	if bAHigh != TriageBucketP2YoloOK {
		t.Fatalf("Bucket A >=0.75 bypass got %q, want %q", bAHigh, TriageBucketP2YoloOK)
	}

	// 2. Bucket A mid-confidence (0.25 <= conf < 0.75, e.g. 0.68) stays in Bucket A for VLM review.
	bAMidFP, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4": snap(map[string]any{"model": ModelYOLO, "max_conf": 0.68}),
	}, []Box{{X1: 10, Y1: 10, X2: 50, Y2: 50, Label: "KeShang", Score: 0.68, ReviewStatus: ReviewStatusVLMConflict, VLM: &VLMBoxVerdict{IsDefect: false, Confidence: 0.80, ReviewStatus: ReviewStatusVLMConflict}}}, nil, ImageDone)
	if bAMidFP != TriageBucketP2YoloFP {
		t.Fatalf("Bucket A mid-conf (0.68) VLM conflict got %q, want %q", bAMidFP, TriageBucketP2YoloFP)
	}

	// 3. Bucket C: rectify_c (step 10) -> dino_c (step 11) -> cv_bg_filter (step 12) -> vlm_c (step 15)
	dinoBox := Box{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.68, SourceModel: ModelDINOv2}
	bCConfirm, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"rectified": true, "tilt_deg": 3.1}}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"12": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.68, "boxes": []Box{dinoBox}}),
	}, []Box{{X1: 20, Y1: 20, X2: 45, Y2: 45, Label: "Other", Score: 0.85, SourceModel: ModelDINOv2, ReviewStatus: ReviewStatusVLMLabeled, VLM: &VLMBoxVerdict{IsDefect: true, Confidence: 0.85}}}, nil, ImageDone)
	if bCConfirm != TriageBucketP0Leak {
		t.Fatalf("Bucket C VLM confirmed got %q, want %q", bCConfirm, TriageBucketP0Leak)
	}

	// 4. Bucket C empty-background box filtered out by cv_bg_filter -> cleanly drops to P3_OK.
	bCDropped, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"rectified": true}}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.34, "boxes": []Box{dinoBox}, "scalars": map[string]any{"effective_threshold": 0.25}}),
		"12": snap(map[string]any{"model": ModelOpenCV, "max_score": 0.0, "boxes": []Box{}, "scalars": map[string]any{"kept_count": 0, "dropped_bg": 1}}),
	}, []Box{}, nil, ImageDone)
	if bCDropped != TriageBucketP3OK {
		t.Fatalf("Bucket C filtered background box got %q, want %q", bCDropped, TriageBucketP3OK)
	}

	// 5. Pure-black frame -> P1_SUSPECT.
	bBlack, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": true}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "skipped": true}),
		"11": snap(map[string]any{"model": ModelDINOv2, "skipped": true}),
	}, []Box{}, nil, ImageDone)
	if bBlack != TriageBucketP1Suspect {
		t.Fatalf("pure-black frame got %q, want %q", bBlack, TriageBucketP1Suspect)
	}

	// 6. Bucket C 0-box image flagged by whole-image VLM -> MUST escalate to P1_SUSPECT (never P3_OK)!
	bWholeDefect, rWholeDefect := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"rectified": true}}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.17, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.22}}),
		"12": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"skipped_empty_boxes": true}}),
		"15": snap(map[string]any{"model": ModelVLM, "boxes": []Box{}, "image_verdict": map[string]any{"is_defect": true, "label": "麻点", "confidence": 0.95}}),
	}, []Box{}, nil, ImageDone)
	if bWholeDefect != TriageBucketP1Suspect || rWholeDefect < 0.70 {
		t.Fatalf("Bucket C whole-image VLM defect got (%q, %.4f), want (%q, >=0.70)", bWholeDefect, rWholeDefect, TriageBucketP1Suspect)
	}

	// 7. Bucket C degraded singleton (calibration_degraded=true) WITHOUT whole-image VLM OK clearance -> P1_SUSPECT;
	//    WITH explicit whole-image VLM is_defect=false clearance -> safely stays in P3_OK.
	bDegradedNoVLM, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.15, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.45, "calibration_degraded": true}}),
	}, []Box{}, nil, ImageDone)
	if bDegradedNoVLM != TriageBucketP1Suspect {
		t.Fatalf("degraded singleton without VLM clearance got %q, want %q", bDegradedNoVLM, TriageBucketP1Suspect)
	}

	bDegradedVLMClear, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.10, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.13, "calibration_degraded": true}}),
		"15": snap(map[string]any{"model": ModelVLM, "boxes": []Box{}, "image_verdict": map[string]any{"is_defect": false, "label": "OK", "confidence": 0.98}}),
	}, []Box{}, nil, ImageDone)
	if bDegradedVLMClear != TriageBucketP3OK {
		t.Fatalf("degraded singleton explicitly cleared by whole-image VLM got %q, want %q", bDegradedVLMClear, TriageBucketP3OK)
	}

	// 8. Upstream OpenCV multipart/domain_subgroup isolation helper.
	outsSub := map[string]json.RawMessage{
		"10": snap(map[string]any{"model": ModelOpenCV, "scalars": map[string]any{"is_multipart": true, "domain_subgroup": "multipart"}}),
	}
	if got := extractStepDomainSubgroup(outsSub, 10); got != "multipart" {
		t.Fatalf("extractStepDomainSubgroup explicit got %q, want multipart", got)
	}
	outsLegacyMP := map[string]json.RawMessage{
		"10": snap(map[string]any{"model": ModelOpenCV, "scalars": map[string]any{"is_multipart": true}}),
	}
	if got := extractStepDomainSubgroup(outsLegacyMP, 10); got != "multipart" {
		t.Fatalf("extractStepDomainSubgroup is_multipart fallback got %q, want multipart", got)
	}
	outsSingle := map[string]json.RawMessage{
		"10": snap(map[string]any{"model": ModelOpenCV, "scalars": map[string]any{"is_multipart": false, "rectified": true}}),
	}
	if got := extractStepDomainSubgroup(outsSingle, 10); got != "" {
		t.Fatalf("extractStepDomainSubgroup single-part got %q, want empty", got)
	}

	// 9. Bucket C multi-part stacked capture (is_multipart=true) MUST stay in P1_SUSPECT, NEVER P3_OK!
	bMultipart, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"10": snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"rectified": false, "is_multipart": true, "domain_subgroup": "multipart"}}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.13, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.15, "calibration_degraded": true}}),
		"15": snap(map[string]any{"model": ModelVLM, "boxes": []Box{}, "image_verdict": map[string]any{"is_defect": false, "label": "OK", "confidence": 0.95}}),
	}, []Box{}, nil, ImageDone)
	if bMultipart != TriageBucketP1Suspect {
		t.Fatalf("Bucket C multi-part frame got %q, want %q", bMultipart, TriageBucketP1Suspect)
	}

	// 10. Bucket C VLM whole-image error recorded in step_outputs MUST escalate to P1_SUSPECT even after merge_final resets status='done'!
	bVLMErr, _ := ComputeImageTriage(steps, map[string]json.RawMessage{
		"0":  snap(map[string]any{"model": ModelOpenCV, "boxes": []Box{}, "scalars": map[string]any{"is_black_frame": false}}),
		"4":  snap(map[string]any{"model": ModelYOLO, "max_conf": 0.0}),
		"11": snap(map[string]any{"model": ModelDINOv2, "max_score": 0.13, "boxes": []Box{}, "scalars": map[string]any{"effective_threshold": 0.15}}),
		"15": snap(map[string]any{"model": ModelVLM, "boxes": []Box{}, "error": "VLM JSON parse error"}),
	}, []Box{}, nil, ImageDone)
	if bVLMErr != TriageBucketP1Suspect {
		t.Fatalf("Bucket C VLM step error got %q, want %q", bVLMErr, TriageBucketP1Suspect)
	}
}
