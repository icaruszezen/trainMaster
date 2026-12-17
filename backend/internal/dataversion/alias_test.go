package dataversion

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

func TestIntegrationDataVersionAliasMapping(t *testing.T) {
	e := coreNewEnv(t)
	ctx := context.Background()

	// Build dataset containing canonical KeShang + legacy aliases "磕伤" and "keshang".
	files := map[string][]byte{}
	for i := 0; i < 6; i++ {
		rel := fmt.Sprintf("img%02d.png", i)
		switch {
		case i < 2:
			coreLabeled(t, files, rel, i, "KeShang")
		case i < 4:
			coreLabeled(t, files, rel, i, "磕伤")
		default:
			coreLabeled(t, files, rel, i, "keshang", "Zang")
		}
	}
	ds := e.coreDataset(t, "alias-ds", files)
	p := e.coreProject(t, "alias-proj", []string{"KeShang", "Zang"}, ds.ID)

	// Create label taxonomy with aliases and bind it to the project.
	taxSvc := labeltaxonomy.NewService(labeltaxonomy.Options{DB: e.db.Pool})
	tax, err := taxSvc.Create(ctx, labeltaxonomy.CreateInput{
		Name: "测试别名体系",
		Nodes: []labeltaxonomy.ReplaceNodeInput{
			{Key: "c1", Kind: labeltaxonomy.KindClass, Name: "KeShang", Aliases: []string{"磕伤", "keshang"}},
			{Key: "c2", Kind: labeltaxonomy.KindClass, Name: "Zang"},
		},
	})
	if err != nil {
		t.Fatalf("Create taxonomy: %v", err)
	}
	if _, err := e.projects.BindTaxonomy(ctx, p.ID, &tax.ID, false); err != nil {
		t.Fatalf("BindTaxonomy: %v", err)
	}

	cv := e.coreClassVersion(t, p.ID)
	in := coreInput(p.ID, cv, coreBase(ds.ID)...)

	// Preview with default ApplyAliases (nil -> true) maps all 4 alias boxes cleanly.
	pre, err := e.svc.Preview(ctx, in)
	if err != nil {
		t.Fatalf("Preview(default): %v", err)
	}
	if !pre.HasTaxonomyAliases || !pre.ApplyAliases || pre.ImageCount != 6 || pre.Skipped.Unlisted != 0 ||
		pre.AliasMappedObjects != 4 || len(pre.AliasMappings) != 2 {
		t.Fatalf("Preview(default) = %+v", pre)
	}

	// Preview with ApplyAliases = false leaves those 4 images skipped as unlisted.
	off := false
	inOff := in
	inOff.ApplyAliases = &off
	preOff, err := e.svc.Preview(ctx, inOff)
	if err != nil {
		t.Fatalf("Preview(off): %v", err)
	}
	if !preOff.HasTaxonomyAliases || preOff.ApplyAliases || preOff.Skipped.Unlisted != 4 || len(preOff.UnlistedLabels) != 2 {
		t.Fatalf("Preview(off) = %+v", preOff)
	}

	// Build with ApplyAliases = true and verify frozen alias_map, canonicalized stats, and untouched source VOC.
	v := e.coreCreateBuilt(t, in)
	if !v.Config.ApplyAliases || v.Config.AliasMap["磕伤"] != "KeShang" || v.Config.AliasMap["keshang"] != "KeShang" {
		t.Fatalf("frozen config = %+v", v.Config)
	}
	if v.ImageCount != 6 || v.ObjectCount != 8 || v.Stats.AliasMappedObjects != 4 || len(v.Stats.AliasMappings) != 2 {
		t.Fatalf("built stats = %+v (images=%d objects=%d)", v.Stats, v.ImageCount, v.ObjectCount)
	}
	// Source VOC file on disk must remain completely unmodified.
	srcVOC, err := os.ReadFile(filepath.Join(e.st.Dir(storage.Datasets), ds.DirName, "img02.xml"))
	if err != nil {
		t.Fatalf("read source VOC: %v", err)
	}
	if !strings.Contains(string(srcVOC), "<name>磕伤</name>") {
		t.Fatalf("source VOC was unexpectedly altered: %s", string(srcVOC))
	}
}
