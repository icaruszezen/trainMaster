package dataversion

import (
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

func TestLabelFilterAliasMappingAndPrecedence(t *testing.T) {
	classes := []Class{
		{Name: "KeShang"},
		{Name: "Zang"},
	}
	cfg := Config{
		IncludeEmpty: false,
		IgnoreLabels: []string{"ignored_alias"},
		ApplyAliases: true,
		AliasMap: map[string]string{
			"磕伤":            "KeShang",
			"keshang":       "KeShang",
			"Zang":          "KeShang", // exact class Zang MUST win over alias
			"ignored_alias": "KeShang", // explicit ignore MUST win over alias
			"other":         "Unknown", // target not in classes -> unlisted
		},
	}
	f := newLabelFilter(classes, cfg)

	// counts() resolves aliases into canonical classes while honoring exact > ignore > alias > unlisted.
	cr := f.counts(map[string]int{
		"KeShang":       1,
		"磕伤":            2,
		"Zang":          1,
		"ignored_alias": 3,
	})
	if cr.unlisted {
		t.Fatalf("unexpected unlisted on valid labels + aliases: %+v", cr)
	}
	if cr.kept["KeShang"] != 3 || cr.kept["Zang"] != 1 || cr.dropped != 3 || cr.objects != 4 {
		t.Fatalf("counts mismatch: %+v", cr)
	}
	if cr.aliasMapped["磕伤"] != 2 || len(cr.aliasMapped) != 1 {
		t.Fatalf("aliasMapped mismatch: %+v", cr.aliasMapped)
	}

	// Unlisted label (including alias targeting unknown class) triggers unlisted.
	if cr2 := f.counts(map[string]int{"other": 1}); !cr2.unlisted {
		t.Fatalf("expected unlisted for alias targeting unknown class")
	}

	// objects() canonicalizes object names in-memory without mutating input slice.
	inObjs := []dataset.AnnotationObject{
		{Name: "磕伤", Xmin: 10, Ymin: 10, Xmax: 50, Ymax: 50},
		{Name: "Zang", Xmin: 20, Ymin: 20, Xmax: 60, Ymax: 60},
		{Name: "ignored_alias", Xmin: 0, Ymin: 0, Xmax: 10, Ymax: 10},
	}
	or := f.objects(inObjs, 100, 100)
	if or.unlisted || or.dropped != 1 || len(or.kept) != 2 {
		t.Fatalf("objects mismatch: %+v", or)
	}
	if or.kept[0].Name != "KeShang" || or.kept[1].Name != "Zang" {
		t.Fatalf("canonicalized names = %+v", or.kept)
	}
	if inObjs[0].Name != "磕伤" {
		t.Fatalf("input slice mutated: %q", inObjs[0].Name)
	}
	if or.aliasMapped["磕伤"] != 1 {
		t.Fatalf("object aliasMapped = %+v", or.aliasMapped)
	}

	// When ApplyAliases is false, alias becomes unlisted.
	cfgOff := cfg
	cfgOff.ApplyAliases = false
	fOff := newLabelFilter(classes, cfgOff)
	if !fOff.hasUnlisted([]dataset.AnnotationObject{{Name: "磕伤", Xmin: 1, Ymin: 1, Xmax: 5, Ymax: 5}}) {
		t.Fatalf("expected unlisted when ApplyAliases is false")
	}
}
