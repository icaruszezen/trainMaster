package prelabel

import (
	"context"
	"encoding/json"
	"image"
	"image/color"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestResolveProjectClassLabel(t *testing.T) {
	classes := []ClassSemanticDef{
		{ClassName: "OK"},
		{ClassName: "Lie", DisplayName: "裂痕"},
		{ClassName: "LieWen", DisplayName: "边缘裂纹/微裂"},
		{ClassName: "KeShang", DisplayName: "磕伤/边缘崩缺"},
		{ClassName: "MaDian", DisplayName: "麻点/凹坑"},
		{ClassName: "Zang", DisplayName: "脏污/黑斑"},
	}

	cases := []struct {
		raw  string
		want string
	}{
		{"KeShang", "KeShang"},
		{"keshang", "KeShang"},
		{"`MaDian`", "MaDian"},
		{"KeShang（磕伤/边缘崩缺）", "KeShang"},
		{"LieWen（微裂）", "LieWen"}, // longest code wins over shorter "Lie"
		{"边缘崩缺", "KeShang"},
		{"磕伤", "KeShang"},
		{"凹坑", "MaDian"},
		{"黑斑", "Zang"},
		{"边缘裂纹", "LieWen"},
		{"not_ok", ""}, // ASCII word boundary prevents matching "OK"
		{"smoke", ""},  // ASCII word boundary prevents matching "OK"
		{"边缘", ""},     // ambiguous between 边缘裂纹 and 边缘崩缺
		{"正常表面", ""},
		{"", ""},
	}
	for _, tc := range cases {
		if got := ResolveProjectClassLabel(tc.raw, classes); got != tc.want {
			t.Errorf("ResolveProjectClassLabel(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

func TestBuildTrueLabelSystemPromptForImages(t *testing.T) {
	p3 := BuildTrueLabelSystemPromptForImages("镀锌件", true)
	if !strings.Contains(p3, "三张独立图片") || !strings.Contains(p3, "IMAGE 1") || !strings.Contains(p3, "镀锌件") {
		t.Fatalf("3-image prompt missing expected sections:\n%s", p3)
	}
	p2 := BuildTrueLabelSystemPromptForImages("镀锌件", false)
	if !strings.Contains(p2, "两张独立图片") || strings.Contains(p2, "IMAGE 1") || !strings.Contains(p2, "IMAGE 2") || !strings.Contains(p2, "IMAGE 3") {
		t.Fatalf("2-image prompt should describe 2 images without IMAGE 1:\n%s", p2)
	}
}

func TestBuildTrueLabelUserPromptIncludesSemantics(t *testing.T) {
	prompt := BuildTrueLabelUserPrompt([]ClassSemanticDef{
		{
			ClassName:          "KeShang",
			DisplayName:        "磕伤/边缘崩缺",
			VisualDescription:  "边缘出现缺口凹陷",
			DistinguishingTips: "区别于正常倒角阴影",
		},
	})
	for _, want := range []string{"KeShang", "磕伤/边缘崩缺", "边缘出现缺口凹陷", "区别于正常倒角阴影", `"is_defect"`} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt missing %q:\n%s", want, prompt)
		}
	}
}

func TestParseClassProfileSummaryJSON(t *testing.T) {
	raw := "```json\n{\"display_name\": \"磕伤/边缘崩缺\", \"visual_description\": \"工件边缘不规则缺口\", \"distinguishing_tips\": \"与正常倒角高光区分\"}\n```"
	dn, vd, tips, err := parseClassProfileSummaryJSON(raw, "KeShang")
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if dn != "磕伤/边缘崩缺" || vd != "工件边缘不规则缺口" || tips != "与正常倒角高光区分" {
		t.Fatalf("unexpected parsed fields: dn=%q vd=%q tips=%q", dn, vd, tips)
	}
}

func TestClassifyOneBoxTrueLabelConfidenceAndCloudFallback(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 200, 200))
	for y := 0; y < 200; y++ {
		for x := 0; x < 200; x++ {
			img.Set(x, y, color.RGBA{R: 120, G: 120, B: 120, A: 255})
		}
	}
	classes := []ClassSemanticDef{
		{ClassName: "KeShang", DisplayName: "磕伤"},
		{ClassName: "Zang", DisplayName: "脏污"},
	}
	box := Box{X1: 40, Y1: 40, X2: 80, Y2: 80}
	svc := NewService(Options{})

	writeOpenAIReply := func(w http.ResponseWriter, content string) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": content}},
			},
		})
	}

	// 1. Primary returns non-defect with confidence 0.87 -> verdict must keep 0.87 (not 1.0).
	nonDefSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeOpenAIReply(w, `{"is_defect": false, "type": "", "reason": "正常反光", "confidence": 0.87}`)
	}))
	defer nonDefSrv.Close()

	primaryCfg := VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: nonDefSrv.URL, Model: "test-vlm", TimeoutSeconds: 10}
	v, rec, _ := svc.classifyOneBoxTrueLabel(
		context.Background(), primaryCfg, nil, "off", 0.7,
		BuildTrueLabelSystemPromptForImages("", true),
		BuildTrueLabelSystemPromptForImages("", false),
		BuildTrueLabelUserPrompt(classes),
		classes, img, nil, "", box, 1, 3.0, 140, 1, true,
	)
	if rec.Error != "" || v.IsDefect || v.Confidence < 0.86 || v.Confidence > 0.88 {
		t.Fatalf("unexpected non-defect verdict: v=%+v rec=%+v", v, rec)
	}

	// 2. Primary returns HTTP 500 -> cloud_mode=low must escalate to cloud fallback.
	var primaryHits atomic.Int32
	failingSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		http.Error(w, "upstream down", http.StatusInternalServerError)
	}))
	defer failingSrv.Close()

	cloudSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeOpenAIReply(w, `{"is_defect": true, "type": "KeShang", "reason": "明显边缘崩缺", "confidence": 0.92}`)
	}))
	defer cloudSrv.Close()

	failCfg := VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: failingSrv.URL, Model: "primary", TimeoutSeconds: 10}
	cloudCfg := VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: cloudSrv.URL, Model: "cloud", TimeoutSeconds: 10}
	v2, rec2, _ := svc.classifyOneBoxTrueLabel(
		context.Background(), failCfg, &cloudCfg, "low", 0.7,
		BuildTrueLabelSystemPromptForImages("", true),
		BuildTrueLabelSystemPromptForImages("", false),
		BuildTrueLabelUserPrompt(classes),
		classes, img, img, "ok.jpg", box, 1, 3.0, 140, 1, true,
	)
	if rec2.Error != "" || !rec2.UsedCloud || !v2.IsDefect || v2.Type != "KeShang" || v2.Confidence < 0.91 {
		t.Fatalf("expected cloud escalation recovery, got v=%+v rec=%+v", v2, rec2)
	}
	if primaryHits.Load() < 2 {
		t.Fatalf("expected retry on primary before escalating, hits=%d", primaryHits.Load())
	}

	// 3. Unmapped defect label keeps IsDefect=true and Type="" so caller records unmapped reason.
	unmappedSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeOpenAIReply(w, `{"is_defect": true, "type": "未知划痕", "reason": "表面异常", "confidence": 0.85}`)
	}))
	defer unmappedSrv.Close()
	unmappedCfg := VLMRuntimeConfig{Protocol: ProtocolOpenAI, APIBase: unmappedSrv.URL, Model: "test", TimeoutSeconds: 10}
	v3, rec3, _ := svc.classifyOneBoxTrueLabel(
		context.Background(), unmappedCfg, nil, "off", 0.7,
		BuildTrueLabelSystemPromptForImages("", true),
		BuildTrueLabelSystemPromptForImages("", false),
		BuildTrueLabelUserPrompt(classes),
		classes, img, nil, "", box, 1, 3.0, 140, 1, true,
	)
	if rec3.Error != "" || !v3.IsDefect || v3.Type != "" || v3.TypeRaw != "未知划痕" {
		t.Fatalf("expected unmapped defect verdict (IsDefect=true, Type=\"\"), got v=%+v rec=%+v", v3, rec3)
	}
}
