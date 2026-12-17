package labeltaxonomy

import (
	"errors"
	"strings"
	"testing"
)

func TestNormalizeHotkey(t *testing.T) {
	good := map[string]string{
		"":        "",
		"1":       "1",
		"0":       "0",
		"Shift+1": "Shift+1",
		"shift+9": "Shift+9",
		"SHIFT+0": "Shift+0",
	}
	for in, want := range good {
		got, err := NormalizeHotkey(in)
		if err != nil || got != want {
			t.Errorf("NormalizeHotkey(%q) = %q, %v; want %q, nil", in, got, err, want)
		}
	}
	bad := []string{"a", "Ctrl+1", "Alt+1", "Shift+A", "10", "F1"}
	for _, in := range bad {
		if _, err := NormalizeHotkey(in); !errors.Is(err, ErrInvalid) {
			t.Errorf("NormalizeHotkey(%q) expected ErrInvalid, got %v", in, err)
		}
	}
}

func TestValidateTreeRules(t *testing.T) {
	// Valid 4-level tree with group + selectable parent class + child class.
	valid := []ReplaceNodeInput{
		{Key: "g1", Kind: KindGroup, Name: "表面缺陷", SortOrder: 0},
		{Key: "c1", ParentKey: "g1", Kind: KindClass, Name: "Scratch", DisplayName: "划伤", Color: "#EF4444", Hotkey: "1", Aliases: []string{"划痕", "scratch"}},
		{Key: "c2", ParentKey: "c1", Kind: KindClass, Name: "DeepScratch", DisplayName: "深划伤", Hotkey: "shift+1", Aliases: []string{"深划痕"}},
		{Key: "c3", ParentKey: "c2", Kind: KindClass, Name: "MicroScratch", DisplayName: "微划伤"},
	}
	ordered, err := normalizeAndValidateTree(valid)
	if err != nil {
		t.Fatalf("expected valid 4-level tree, got %v", err)
	}
	if len(ordered) != 4 || ordered[1].color != "#ef4444" || ordered[2].hotkey != "Shift+1" {
		t.Fatalf("unexpected normalized nodes: %+v", ordered)
	}

	// Depth 5 should fail.
	tooDeep := append(append([]ReplaceNodeInput{}, valid...), ReplaceNodeInput{
		Key: "c4", ParentKey: "c3", Kind: KindClass, Name: "TooDeep",
	})
	if _, err := normalizeAndValidateTree(tooDeep); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "最大层级深度") {
		t.Errorf("expected max depth error, got %v", err)
	}

	// Cycle detection.
	cyclic := []ReplaceNodeInput{
		{Key: "a", ParentKey: "b", Kind: KindGroup, Name: "A"},
		{Key: "b", ParentKey: "a", Kind: KindGroup, Name: "B"},
	}
	if _, err := normalizeAndValidateTree(cyclic); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "循环") {
		t.Errorf("expected cycle error, got %v", err)
	}

	// Alias colliding with canonical class name.
	aliasClash := []ReplaceNodeInput{
		{Key: "a", Kind: KindClass, Name: "KeShang", Aliases: []string{"Zang"}},
		{Key: "b", Kind: KindClass, Name: "Zang"},
	}
	if _, err := normalizeAndValidateTree(aliasClash); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "别名") {
		t.Errorf("expected alias collision error, got %v", err)
	}

	// Alias colliding with another alias.
	dupAlias := []ReplaceNodeInput{
		{Key: "a", Kind: KindClass, Name: "KeShang", Aliases: []string{"磕伤"}},
		{Key: "b", Kind: KindClass, Name: "PengShang", Aliases: []string{"磕伤"}},
	}
	if _, err := normalizeAndValidateTree(dupAlias); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "别名") {
		t.Errorf("expected duplicate alias error, got %v", err)
	}

	// Duplicate hotkey.
	dupHotkey := []ReplaceNodeInput{
		{Key: "a", Kind: KindClass, Name: "KeShang", Hotkey: "1"},
		{Key: "b", Kind: KindClass, Name: "Zang", Hotkey: "1"},
	}
	if _, err := normalizeAndValidateTree(dupHotkey); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "快捷键") {
		t.Errorf("expected duplicate hotkey error, got %v", err)
	}

	// Group with hotkey or alias rejected.
	groupHotkey := []ReplaceNodeInput{
		{Key: "g", Kind: KindGroup, Name: "分组", Hotkey: "1"},
	}
	if _, err := normalizeAndValidateTree(groupHotkey); !errors.Is(err, ErrInvalid) {
		t.Errorf("expected group hotkey error, got %v", err)
	}
}

func TestBuildAliasMapPrecedence(t *testing.T) {
	meta := &ResolvedMeta{
		AliasToCanonical: map[string]string{
			"磕伤":      "KeShang",
			"keshang": "KeShang",
			"Zang":    "Dirty",
			"unused":  "NotInProject",
		},
	}
	got := BuildAliasMap(meta, []string{"KeShang", "Zang", "Dirty"})
	if got["磕伤"] != "KeShang" || got["keshang"] != "KeShang" {
		t.Errorf("expected KeShang aliases, got %+v", got)
	}
	if _, exists := got["Zang"]; exists {
		t.Errorf("exact target class Zang must not be remapped as alias: %+v", got)
	}
	if _, exists := got["unused"]; exists {
		t.Errorf("alias targeting class not in project must be excluded: %+v", got)
	}
}

func TestParseClassesTxt(t *testing.T) {
	got, err := ParseClassesTxt("\uFEFFKeShang\r\n\n  Zang \r\nKeShang\nLieWen\n")
	if err != nil {
		t.Fatalf("ParseClassesTxt: %v", err)
	}
	if len(got) != 3 || got[0] != "KeShang" || got[1] != "Zang" || got[2] != "LieWen" {
		t.Errorf("got %v", got)
	}
	if _, err := ParseClassesTxt("  \n\n "); !errors.Is(err, ErrInvalid) {
		t.Errorf("expected ErrInvalid on empty input, got %v", err)
	}
}
