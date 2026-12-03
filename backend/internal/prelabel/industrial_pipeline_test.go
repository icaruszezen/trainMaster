package prelabel

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRawHeatmapCodecRoundTrip(t *testing.T) {
	hm := RawHeatmap{
		Height: 16,
		Width:  24,
		Values: make([]float32, 16*24),
	}
	for y := 0; y < hm.Height; y++ {
		for x := 0; x < hm.Width; x++ {
			hm.Values[y*hm.Width+x] = float32(x)*0.125 + float32(y)*0.5
		}
	}
	encoded, err := EncodeRawHeatmap(hm)
	if err != nil {
		t.Fatalf("EncodeRawHeatmap: %v", err)
	}
	decoded, err := DecodeRawHeatmap(encoded)
	if err != nil {
		t.Fatalf("DecodeRawHeatmap: %v", err)
	}
	if decoded.Height != hm.Height || decoded.Width != hm.Width || len(decoded.Values) != len(hm.Values) {
		t.Fatalf("shape mismatch: got %dx%d (%d)", decoded.Height, decoded.Width, len(decoded.Values))
	}
	for i := range hm.Values {
		if math.Abs(float64(decoded.Values[i]-hm.Values[i])) > 1e-6 {
			t.Fatalf("value mismatch at %d: got %v want %v", i, decoded.Values[i], hm.Values[i])
		}
	}
}

func TestExtractBoxesFromRawHeatmapAndHeatCoreShrink(t *testing.T) {
	// 40x40 score grid with two well-separated Gaussian hotspots above calibrated threshold 5.0
	// (deliberately > 1.0 to verify raw un-normalized score preservation!).
	const h, w = 40, 40
	vals := make([]float32, h*w)
	addSpot := func(cy, cx float64, amp float64) {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				d2 := float64((y-int(cy))*(y-int(cy)) + (x-int(cx))*(x-int(cx)))
				vals[y*w+x] += float32(amp * math.Exp(-d2/8.0))
			}
		}
	}
	addSpot(10, 10, 12.0)
	addSpot(28, 28, 9.0)

	hm := RawHeatmap{Height: h, Width: w, Values: vals}
	boxes, masks, err := ExtractBoxesFromRawHeatmap(hm, 400, 400, HeatmapExtractOptions{
		Threshold:    5.0,
		PeakWindow:   3,
		HeatRatio:    0.55,
		DefaultLabel: "defect",
		SourceModel:  ModelAnomalib,
		Post: BoxPostprocessOptions{
			MinArea:    100,
			MinBoxFrac: 0.0002,
			MaxBoxFrac: 0.70,
			NMSIoU:     0.40,
			ContainThr: 0.85,
			MaxBoxes:   10,
		},
	})
	if err != nil {
		t.Fatalf("ExtractBoxesFromRawHeatmap: %v", err)
	}
	if len(boxes) != 2 {
		t.Fatalf("expected 2 boxes from 2 peaks, got %d: %+v", len(boxes), boxes)
	}
	if len(masks) != 2 || len(masks[0]) == 0 || len(masks[1]) == 0 {
		t.Fatalf("expected 2 non-empty PNG masks, got lens %d", len(masks))
	}
	// Highest-scoring hotspot (10,10 -> around 100,100) must come first and include heat_stats & COCO RLE.
	if boxes[0].HeatStats == nil || boxes[0].HeatStats.Max < 10.0 {
		t.Fatalf("expected raw max > 10.0 in heat_stats, got %+v", boxes[0].HeatStats)
	}
	if boxes[0].MaskRLE == nil || boxes[0].MaskArea <= 0 {
		t.Fatalf("expected COCO RLE and positive mask area on heat-core box, got %+v", boxes[0])
	}

	// Raising threshold to 10.5 should drop the 9.0 peak and leave only 1 box (threshold slider behavior).
	boxesHigh, _, err := ExtractBoxesFromRawHeatmap(hm, 400, 400, HeatmapExtractOptions{
		Threshold:  10.5,
		PeakWindow: 3,
		HeatRatio:  0.55,
		Post:       BoxPostprocessOptions{MinArea: 100, NMSIoU: 0.40, ContainThr: 0.85, MaxBoxes: 10},
	})
	if err != nil {
		t.Fatalf("ExtractBoxesFromRawHeatmap high thr: %v", err)
	}
	if len(boxesHigh) != 1 {
		t.Fatalf("expected 1 box at threshold 10.5, got %d", len(boxesHigh))
	}
}

func TestFilterAndPostprocessBoxesDeterministicRules(t *testing.T) {
	in := []Box{
		// Top defect box (area = 10,000 / 1,000,000 = 0.01)
		{X1: 100, Y1: 100, X2: 200, Y2: 200, Label: "defect", Score: 0.95},
		// Overlapping duplicate (IoU > 0.40) -> dropped by NMS
		{X1: 110, Y1: 105, X2: 205, Y2: 202, Label: "defect", Score: 0.80},
		// Small box fully contained inside top box (contain >= 0.85) -> dropped by containment
		{X1: 130, Y1: 130, X2: 160, Y2: 160, Label: "defect", Score: 0.70},
		// Too small (< min_box_frac 0.0002 of 1000x1000 => 200 px^2)
		{X1: 10, Y1: 10, X2: 22, Y2: 22, Label: "defect", Score: 0.99},
		// Too large (> max_box_frac 0.45 of 1000x1000 => 700x700 = 490,000 / 1e6 = 0.49 > 0.45)
		{X1: 0, Y1: 0, X2: 700, Y2: 700, Label: "defect", Score: 0.99},
		// Valid second distinct box (area = 3,600 / 1e6 = 0.0036 >= 0.0002)
		{X1: 400, Y1: 400, X2: 460, Y2: 460, Label: "defect", Score: 0.82},
	}
	kept, dropped := FilterAndPostprocessBoxes(in, 1000, 1000, BoxPostprocessOptions{
		MinArea:    100,
		MinBoxFrac: 0.0002,
		MaxBoxFrac: 0.45,
		NMSIoU:     0.40,
		ContainThr: 0.85,
		MaxBoxes:   10,
	})
	if len(kept) != 2 {
		t.Fatalf("expected 2 kept boxes, got %d (%+v); dropped=%d", len(kept), kept, len(dropped))
	}
	if kept[0].X1 != 100 || kept[1].X1 != 400 {
		t.Fatalf("unexpected kept boxes order: %+v", kept)
	}
}

func TestBuildStrictThreeImagesNoExpandNoBoxCrop(t *testing.T) {
	// Create a 200x160 target image where inside [50..100, 40..90] is pure blue (0,0,220)
	// and outside is pure red (220,0,0). Exact crop MUST contain ONLY blue (no red border expansion, no green box lines).
	target := image.NewRGBA(image.Rect(0, 0, 200, 160))
	for y := 0; y < 160; y++ {
		for x := 0; x < 200; x++ {
			if x >= 50 && x < 100 && y >= 40 && y < 90 {
				target.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 220, A: 255})
			} else {
				target.SetRGBA(x, y, color.RGBA{R: 220, G: 0, B: 0, A: 255})
			}
		}
	}
	okRef := image.NewRGBA(image.Rect(0, 0, 200, 160))
	for y := 0; y < 160; y++ {
		for x := 0; x < 200; x++ {
			okRef.SetRGBA(x, y, color.RGBA{R: 180, G: 180, B: 180, A: 255})
		}
	}

	set, err := BuildStrictThreeImages(target, okRef, Box{X1: 50, Y1: 40, X2: 100, Y2: 90})
	if err != nil {
		t.Fatalf("BuildStrictThreeImages: %v", err)
	}
	if len(set.Image1OKRef) == 0 || len(set.Image2TestBox) == 0 || len(set.Image3CropOnly) == 0 || len(set.ReviewPanelJPG) == 0 {
		t.Fatalf("expected all 3 independent images + review panel to be non-empty")
	}

	// Decode Image 3 (strict crop) and verify scaled height == 640 and bottom half pixels are blue (not red/green).
	cropImg, err := jpeg.Decode(bytes.NewReader(set.Image3CropOnly))
	if err != nil {
		t.Fatalf("decode image 3: %v", err)
	}
	if cropImg.Bounds().Dy() != 640 {
		t.Fatalf("expected Image 3 height == 640, got %d", cropImg.Bounds().Dy())
	}
	// Sample bottom-center & edge pixel well below the top banner (y=600) to confirm no green outline or red expansion leaked in.
	for _, pt := range [][2]int{{4, 600}, {cropImg.Bounds().Dx() - 4, 600}, {cropImg.Bounds().Dx() / 2, 320}} {
		r, g, b, _ := cropImg.At(pt[0], pt[1]).RGBA()
		r8, g8, b8 := r>>8, g>>8, b>>8
		if b8 < 180 || r8 > 50 || g8 > 50 {
			t.Fatalf("Image 3 pixel (%d,%d) should be pure blue crop without box/expansion, got rgb(%d,%d,%d)", pt[0], pt[1], r8, g8, b8)
		}
	}
}

func TestStrictVLMParsingClosedTypesAndImageFlags(t *testing.T) {
	// Flexible is_defect parsing
	for _, truthy := range []any{true, 1, float64(1), "1", "true", "TRUE", "yes", "是", "有"} {
		if !ParseFlexibleIsDefect(truthy) {
			t.Fatalf("expected %#v to parse as true", truthy)
		}
	}
	for _, falsy := range []any{false, 0, float64(0), "0", "false", "no", "否", "", nil} {
		if ParseFlexibleIsDefect(falsy) {
			t.Fatalf("expected %#v to parse as false", falsy)
		}
	}

	// Closed defect type validation (never invents classes)
	closed := DefaultIndustrialDefectTypes
	if got := ValidateClosedDefectType("划痕", closed); got != "划痕" {
		t.Fatalf("exact match failed: %q", got)
	}
	if got := ValidateClosedDefectType("边缘缺损", closed); got != "边缘不完整/缺损" {
		t.Fatalf("slash sub-term match failed: %q", got)
	}
	if got := ValidateClosedDefectType("完全不存在的自定义编造类", closed); got != "未分类" {
		t.Fatalf("unmatched class should become 未分类, got %q", got)
	}

	// Strict JSON parsing + image-level flag aggregation (tilt & incomplete never enter defect type!)
	raw := "```json\n" + `{
		"is_defect": "是",
		"type": "边缘缺损",
		"confidence": 0.91,
		"reason": "右下边缘存在明显缺口，对比 OK 图正常边角平滑完整",
		"pose": {"offset": "large", "rotation_deg": -14, "shift": "右"},
		"complete": {"complete": false, "missing_part": "右侧被截断"}
	}` + "\n```"
	ans, err := ParseStrictVLMJSON(raw)
	if err != nil {
		t.Fatalf("ParseStrictVLMJSON: %v", err)
	}
	if !ans.IsDefect || ans.Pose == nil || ans.Pose.RotationDeg != -14 || ans.Complete == nil || ans.Complete.Complete {
		t.Fatalf("unexpected parsed answer: %+v", ans)
	}
	flags, poseSum, compSum := AggregateImageFlags([]VLMBoxRecord{
		{BoxID: 1, Pose: ans.Pose, Complete: ans.Complete},
	})
	if len(flags) != 2 {
		t.Fatalf("expected 2 red flags (tilt + incomplete), got %+v", flags)
	}
	if !strings.Contains(flags[0].Text, "倾斜") || !strings.Contains(flags[0].Text, "14°") || !strings.Contains(flags[1].Text, "物品残缺") {
		t.Fatalf("unexpected flag texts: %+v", flags)
	}
	if poseSum == nil || compSum == nil || compSum.Complete {
		t.Fatalf("expected worst pose/complete summaries")
	}
}

func TestStrictVLMReviewParseFailureRetainsNeedsReviewAndCloudFallback(t *testing.T) {
	// Primary server returns garbage text (unparseable JSON), verifying:
	// 1. Without cloud fallback: box is RETAINED as ReviewStatusNeedsReview (never deleted) and enable_thinking=false was sent.
	// 2. With cloud_mode="low" + cloud preset: escalates to cloud server and yields clean labeled defect!
	var sawDisableThinking atomic.Bool
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if strings.Contains(string(body), `"enable_thinking":false`) {
			sawDisableThinking.Store(true)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"content": "抱歉我无法输出 JSON"}}},
		})
	}))
	defer primarySrv.Close()

	cloudSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": `{"is_defect": true, "type": "划痕", "confidence": 0.93, "reason": "云端复核确认表面存在细长划痕", "pose": {"offset": "none", "rotation_deg": 1, "shift": "无"}, "complete": {"complete": true, "missing_part": ""}}`}},
			},
		})
	}))
	defer cloudSrv.Close()

	svc := &Service{httpClient: primarySrv.Client()}
	img := image.NewRGBA(image.Rect(0, 0, 120, 120))
	box := Box{X1: 20, Y1: 20, X2: 80, Y2: 80}

	// Case 1: Primary fails parse, no cloud -> MUST retain as needs_review.
	verdict, rec, panel := svc.reviewBoxStrict3Image(context.Background(), StrictVLMOptions{
		Primary:         VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: primarySrv.URL + "/v1", Model: "local-vl", TimeoutSeconds: 10},
		Types:           DefaultIndustrialDefectTypes,
		ObjectContext:   "铝合金外壳表面",
		Votes:           1,
		DisableThinking: true,
	}, img, img, "ok_01.jpg", box, 1)

	if !sawDisableThinking.Load() {
		t.Fatalf("expected enable_thinking=false in VLM payload")
	}
	if verdict.ReviewStatus != ReviewStatusNeedsReview || !verdict.IsDefect {
		t.Fatalf("parse failure must retain box as needs_review, got %+v", verdict)
	}
	if rec.Status != ReviewStatusNeedsReview || !strings.Contains(rec.SystemPrompt, "物体情况：铝合金外壳表面") || len(panel) == 0 {
		t.Fatalf("expected audit record with object_context and review panel, got rec=%+v panelLen=%d", rec, len(panel))
	}

	// Case 2: cloud_mode="low" escalates when primary fails.
	verdict2, rec2, _ := svc.reviewBoxStrict3Image(context.Background(), StrictVLMOptions{
		Primary:            VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: primarySrv.URL + "/v1", Model: "local-vl", TimeoutSeconds: 10},
		Cloud:              &VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: cloudSrv.URL + "/v1", Model: "cloud-vl", TimeoutSeconds: 10},
		CloudMode:          "low",
		CloudConfThreshold: 0.70,
		Types:              DefaultIndustrialDefectTypes,
		Votes:              1,
		DisableThinking:    true,
	}, img, img, "ok_01.jpg", box, 1)

	if !verdict2.UsedCloud || verdict2.ReviewStatus != ReviewStatusVLMLabeled || verdict2.Type != "划痕" || !rec2.UsedCloud {
		t.Fatalf("expected cloud fallback to succeed with 划痕, got verdict=%+v rec=%+v", verdict2, rec2)
	}
}
