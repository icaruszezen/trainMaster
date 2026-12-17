package labeltaxonomy

import (
	"context"
	"errors"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
)

func TestIntegrationTaxonomyLifecycle(t *testing.T) {
	db := dbtest.New(t)
	svc := NewService(Options{DB: db.Pool})
	ctx := context.Background()

	// Create taxonomy with hierarchy.
	created, err := svc.Create(ctx, CreateInput{
		Name:        "镀锌磁材通用体系",
		Description: "用于镀锌磁材平面与侧面缺陷检测",
		StrictMode:  true,
		Nodes: []ReplaceNodeInput{
			{Key: "g1", Kind: KindGroup, Name: "表面缺陷", SortOrder: 0},
			{Key: "c1", ParentKey: "g1", Kind: KindClass, Name: "KeShang", DisplayName: "磕伤", Color: "#ef4444", Hotkey: "1", Aliases: []string{"磕伤", "keshang"}, Description: "边缘或表面凹坑", DistinguishingTips: "注意与麻点区分"},
			{Key: "c2", ParentKey: "g1", Kind: KindClass, Name: "LieWen", DisplayName: "裂纹", Color: "#3b82f6", Hotkey: "Shift+1", Aliases: []string{"裂纹"}},
		},
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if created.GroupCount != 1 || created.ClassCount != 2 || created.AliasCount != 3 || created.HotkeyCount != 2 || !created.StrictMode {
		t.Fatalf("unexpected stats: %+v", created.Taxonomy)
	}
	if len(created.Nodes) != 3 || created.Nodes[1].Depth != 2 || len(created.Nodes[1].GroupPath) != 1 || created.Nodes[1].GroupPath[0] != "表面缺陷" {
		t.Fatalf("unexpected hierarchy annotations: %+v", created.Nodes)
	}

	// Duplicate name (case-insensitive) rejected.
	if _, err := svc.Create(ctx, CreateInput{Name: "镀锌磁材通用体系"}); !errors.Is(err, ErrNameTaken) {
		t.Fatalf("expected ErrNameTaken, got %v", err)
	}

	// Optimistic concurrency conflict on stale version.
	stale := "0000000000000000"
	changed := "changed"
	if _, err := svc.Update(ctx, created.ID, UpdateInput{Description: &changed, BaseVersion: &stale}); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict on stale version, got %v", err)
	}

	// Add a child class under selectable parent class KeShang (depth 3).
	keShangID := created.Nodes[1].ID
	afterAdd, err := svc.CreateNode(ctx, created.ID, CreateNodeInput{
		ParentID:    &keShangID,
		Kind:        KindClass,
		Name:        "KeShangDeep",
		DisplayName: "深磕伤",
		Hotkey:      "2",
		BaseVersion: &created.Version,
	})
	if err != nil {
		t.Fatalf("CreateNode: %v", err)
	}
	if len(afterAdd.Nodes) != 4 || afterAdd.Nodes[2].Depth != 3 || len(afterAdd.Nodes[2].GroupPath) != 2 {
		t.Fatalf("unexpected depth-3 node: %+v", afterAdd.Nodes)
	}

	// Export JSON and re-import under new name.
	exported, err := svc.ExportJSON(ctx, created.ID)
	if err != nil {
		t.Fatalf("ExportJSON: %v", err)
	}
	imported, err := svc.ImportJSON(ctx, exported, "导入体系")
	if err != nil {
		t.Fatalf("ImportJSON: %v", err)
	}
	if imported.ClassCount != 3 || imported.GroupCount != 1 {
		t.Fatalf("imported mismatch: %+v", imported.Taxonomy)
	}

	// Import classes.txt appends only new classes and skips existing + aliases.
	txtRes, err := svc.ImportClassesTxt(ctx, imported.ID, "KeShang\n磕伤\nMaDian\nZang\n", nil)
	if err != nil {
		t.Fatalf("ImportClassesTxt: %v", err)
	}
	if txtRes.Added != 2 || txtRes.Skipped != 2 {
		t.Fatalf("ImportClassesTxt = added %d skipped %d; want 2, 2", txtRes.Added, txtRes.Skipped)
	}

	// Export classes.txt omits archived classes by default.
	maDianID := txtRes.Taxonomy.Nodes[len(txtRes.Taxonomy.Nodes)-2].ID
	archivedTrue := true
	if _, err := svc.UpdateNode(ctx, imported.ID, maDianID, UpdateNodeInput{Archived: &archivedTrue}); err != nil {
		t.Fatalf("archive MaDian: %v", err)
	}
	_, txtActive, err := svc.ExportClassesTxt(ctx, imported.ID, false)
	if err != nil {
		t.Fatalf("ExportClassesTxt: %v", err)
	}
	if txtActive != "KeShang\nKeShangDeep\nLieWen\nZang\n" {
		t.Fatalf("ExportClassesTxt active = %q", txtActive)
	}

	// Duplicate taxonomy.
	dup, err := svc.Duplicate(ctx, created.ID, "")
	if err != nil {
		t.Fatalf("Duplicate: %v", err)
	}
	if dup.Name != "镀锌磁材通用体系 副本" || dup.ClassCount != 3 {
		t.Fatalf("unexpected duplicate: %+v", dup.Taxonomy)
	}

	// ResolveMeta returns alias lookup and class metadata.
	meta, err := svc.ResolveMeta(ctx, &created.ID)
	if err != nil || meta == nil {
		t.Fatalf("ResolveMeta: %v", err)
	}
	if meta.AliasToCanonical["磕伤"] != "KeShang" || meta.ByName["KeShang"].Hotkey != "1" {
		t.Fatalf("unexpected meta: %+v", meta)
	}

	// PushProfiles fills blank fields without overwriting when overwrite=false.
	pushRes, err := svc.PushProfiles(ctx, created.ID, []ProfilePushItem{
		{ClassName: "KeShang", DisplayName: "新磕伤", VisualDescription: "新描述"},
		{ClassName: "LieWen", VisualDescription: "细长暗线", DistinguishingTips: "有明显走向"},
	}, false)
	if err != nil {
		t.Fatalf("PushProfiles: %v", err)
	}
	if pushRes.Updated != 1 || pushRes.Skipped != 1 {
		t.Fatalf("PushProfiles(overwrite=false) = %+v; want 1 updated, 1 skipped", pushRes)
	}

	// Delete taxonomy succeeds cleanly.
	if err := svc.Delete(ctx, dup.ID); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, err := svc.Get(ctx, dup.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound after delete, got %v", err)
	}
}
