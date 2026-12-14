package prelabel

import (
	"strings"
	"testing"
)

func TestResolveProjectClassLabel(t *testing.T) {
	classes := []ClassSemanticDef{
		{ClassName: "KeShang", DisplayName: "磕伤/边缘崩缺"},
		{ClassName: "MaDian", DisplayName: "麻点/凹坑"},
		{ClassName: "Zang", DisplayName: "脏污/黑斑"},
		{ClassName: "LieWen", DisplayName: "裂纹"},
	}

	cases := []struct {
		raw  string
		want string
	}{
		{"KeShang", "KeShang"},
		{"keshang", "KeShang"},
		{"`MaDian`", "MaDian"},
		{"KeShang（磕伤/边缘崩缺）", "KeShang"},
		{"边缘崩缺", "KeShang"},
		{"磕伤", "KeShang"},
		{"凹坑", "MaDian"},
		{"黑斑", "Zang"},
		{"裂纹", "LieWen"},
		{"正常表面", ""},
		{"", ""},
	}
	for _, tc := range cases {
		if got := ResolveProjectClassLabel(tc.raw, classes); got != tc.want {
			t.Errorf("ResolveProjectClassLabel(%q) = %q, want %q", tc.raw, got, tc.want)
		}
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
