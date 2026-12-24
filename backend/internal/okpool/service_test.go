package okpool

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestExtractDomainKey(t *testing.T) {
	leafRule := DomainRule{Mode: DomainModeLeafFolder, DefaultDomain: "default"}
	cases := []struct {
		name     string
		relPath  string
		rule     DomainRule
		override string
		want     string
	}{
		{
			name:    "nested timestamp and NG folder extracts leaf camera",
			relPath: "2026-10-29-15/NG/camera_11_train/img_001.jpg",
			rule:    leafRule,
			want:    "camera_11_train",
		},
		{
			name:    "single camera folder",
			relPath: "camera_8_train/sample.png",
			rule:    leafRule,
			want:    "camera_8_train",
		},
		{
			name:    "windows backslash path",
			relPath: `2026-11-10-14\NG\camera_2_train\a.jpg`,
			rule:    leafRule,
			want:    "camera_2_train",
		},
		{
			name:    "root file falls back to default",
			relPath: "Image_10_13-44-59.jpg",
			rule:    leafRule,
			want:    "default",
		},
		{
			name:     "manual override always wins",
			relPath:  "2026-10-29-15/NG/camera_11_train/img_001.jpg",
			rule:     leafRule,
			override: "darkfield_cam11",
			want:     "darkfield_cam11",
		},
		{
			name:    "regex capture group extracts camera prefix from flat filename",
			relPath: "Image_10_13-44-59.562.jpg",
			rule:    DomainRule{Mode: DomainModeRegex, Regex: `^(Image_\d+)_`, DefaultDomain: "default"},
			want:    "Image_10",
		},
		{
			name:    "flat mode collapses everything into default domain",
			relPath: "camera_11_train/img.jpg",
			rule:    DomainRule{Mode: DomainModeFlat, DefaultDomain: "plane_all"},
			want:    "plane_all",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ExtractDomainKey(tc.relPath, tc.rule, tc.override)
			if got != tc.want {
				t.Fatalf("ExtractDomainKey(%q) = %q, want %q", tc.relPath, got, tc.want)
			}
		})
	}
}

func TestNormalizeDomainRule(t *testing.T) {
	r, err := NormalizeDomainRule(nil)
	if err != nil || r.Mode != DomainModeLeafFolder || r.DefaultDomain != "default" {
		t.Fatalf("NormalizeDomainRule(nil) = (%+v, %v)", r, err)
	}
	if _, err := NormalizeDomainRule(&DomainRule{Mode: DomainModeRegex, Regex: ""}); err == nil {
		t.Fatalf("expected error for empty regex")
	}
	if _, err := NormalizeDomainRule(&DomainRule{Mode: DomainModeRegex, Regex: "["}); err == nil {
		t.Fatalf("expected error for invalid regex")
	}
	if _, err := NormalizeDomainRule(&DomainRule{Mode: "bogus"}); err == nil {
		t.Fatalf("expected error for unknown mode")
	}
}

func TestComputeManifestHashIsOrderIndependent(t *testing.T) {
	a := []manifestEntry{
		{ImageID: 10, DomainKey: "camera_11_train"},
		{ImageID: 2, DomainKey: "camera_12_train"},
		{ImageID: 35, DomainKey: "camera_11_train"},
	}
	b := []manifestEntry{
		{ImageID: 35, DomainKey: "camera_11_train"},
		{ImageID: 10, DomainKey: "camera_11_train"},
		{ImageID: 2, DomainKey: "camera_12_train"},
	}
	h1 := ComputeManifestHash(a)
	h2 := ComputeManifestHash(b)
	if h1 == "" || h1 != h2 {
		t.Fatalf("manifest hash mismatch: %q vs %q", h1, h2)
	}
	c := []manifestEntry{
		{ImageID: 10, DomainKey: "camera_12_train"}, // changed domain
		{ImageID: 2, DomainKey: "camera_12_train"},
		{ImageID: 35, DomainKey: "camera_11_train"},
	}
	if ComputeManifestHash(c) == h1 {
		t.Fatalf("expected different hash when domain changes")
	}
}

func TestSanitizeDomainKeyUTF8AndControlChars(t *testing.T) {
	// 150 Chinese characters (>120 runes, >400 bytes): truncation must preserve valid UTF-8.
	longCN := strings.Repeat("相", 150)
	got := sanitizeDomainKey(longCN, "default")
	if !utf8.ValidString(got) {
		t.Fatalf("sanitizeDomainKey produced invalid UTF-8: %q", got)
	}
	if len([]rune(got)) != 120 {
		t.Fatalf("expected 120 runes, got %d", len([]rune(got)))
	}

	// Control characters including NUL, CR, LF, TAB must be stripped.
	withCtrl := "cam\x00_11\r\n\t/train"
	gotCtrl := sanitizeDomainKey(withCtrl, "default")
	if gotCtrl != "cam_11_train" {
		t.Fatalf("sanitizeDomainKey(%q) = %q, want %q", withCtrl, gotCtrl, "cam_11_train")
	}

	if gotDot := sanitizeDomainKey("..", "default"); gotDot != "default" {
		t.Fatalf("expected fallback for '..', got %q", gotDot)
	}
}

func TestEscapeLikePattern(t *testing.T) {
	got := escapeLikePattern(`camera_11%train\a`)
	want := `camera\_11\%train\\a`
	if got != want {
		t.Fatalf("escapeLikePattern = %q, want %q", got, want)
	}
}
