package httpapi

import (
	"fmt"
	"net/http"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
)

func TestLabelTaxonomyAndProjectIntegrationAPI(t *testing.T) {
	e := newAPIEnv(t, false)

	// 1. Create taxonomy with hierarchy, aliases, hotkeys, definitions.
	tax := want[labeltaxonomy.TaxonomyDetail](t, e.do("POST", "/api/v1/annotation/labels", map[string]any{
		"name":        "镀锌磁材缺陷体系",
		"description": "通用镀锌外观标准",
		"strict_mode": true,
		"nodes": []any{
			map[string]any{"key": "g1", "kind": "group", "name": "外观缺陷"},
			map[string]any{
				"key": "c1", "parent_key": "g1", "kind": "class",
				"name": "KeShang", "display_name": "磕伤", "color": "#ef4444",
				"hotkey": "1", "aliases": []string{"磕伤", "keshang"},
				"description": "边缘凹陷缺料", "distinguishing_tips": "与麻点区分",
			},
			map[string]any{
				"key": "c2", "parent_key": "g1", "kind": "class",
				"name": "LieWen", "display_name": "裂纹", "color": "#3b82f6",
				"hotkey": "Shift+1", "aliases": []string{"裂纹"},
			},
		},
	}), http.StatusCreated)
	if tax.ClassCount != 2 || tax.GroupCount != 1 || !tax.StrictMode || tax.Version == "" {
		t.Fatalf("unexpected taxonomy: %+v", tax)
	}

	// 2. Create project + dataset, bind taxonomy with sync_new_classes=true.
	ds := want[dataset.Dataset](t, e.do("POST", "/api/v1/datasets", map[string]any{"name": "tax-ds"}), http.StatusCreated)
	p := want[project.Project](t, e.do("POST", "/api/v1/projects", map[string]any{
		"name": "磁材平面", "dataset_ids": []int64{ds.ID},
	}), http.StatusCreated)
	p = want[project.Project](t, e.do("PUT", fmt.Sprintf("/api/v1/projects/%d/label-taxonomy", p.ID), map[string]any{
		"taxonomy_id":      tax.ID,
		"sync_new_classes": true,
	}), http.StatusOK)
	if p.LabelTaxonomyID == nil || *p.LabelTaxonomyID != tax.ID || p.LabelTaxonomyName != tax.Name {
		t.Fatalf("bound project = %+v", p)
	}

	// 3. Project classes endpoint returns raw color "" + inherited taxonomy metadata.
	cl := want[classListResponse](t, e.do("GET", fmt.Sprintf("/api/v1/projects/%d/classes", p.ID), nil), http.StatusOK)
	if cl.Total != 2 || cl.Taxonomy == nil || !cl.Taxonomy.StrictMode ||
		cl.Items[0].Name != "KeShang" || cl.Items[0].Color != "" || cl.Items[0].TaxonomyColor != "#ef4444" ||
		cl.Items[0].DisplayName != "磕伤" || cl.Items[0].Hotkey != "1" {
		t.Fatalf("enriched project classes = %+v", cl)
	}

	// 4. Dataset classes endpoint returns strict_mode + taxonomy metadata.
	dcl := want[datasetClassesResponse](t, e.do("GET", fmt.Sprintf("/api/v1/datasets/%d/classes", ds.ID), nil), http.StatusOK)
	if !dcl.StrictMode || dcl.Total != 2 || dcl.Items[1].Hotkey != "Shift+1" {
		t.Fatalf("enriched dataset classes = %+v", dcl)
	}

	// 5. Class profiles inherit taxonomy description automatically, while display_name-only
	// taxonomy nodes prefill DisplayName/Color without falsely setting HasProfile=true.
	profiles := want[List[project.ClassProfile]](t, e.do("GET", fmt.Sprintf("/api/v1/projects/%d/class-profiles", p.ID), nil), http.StatusOK)
	if profiles.Total != 2 ||
		!profiles.Items[0].HasProfile ||
		profiles.Items[0].Source != project.ClassProfileSourceTaxonomy ||
		profiles.Items[0].VisualDescription != "边缘凹陷缺料" {
		t.Fatalf("inherited KeShang profile = %+v", profiles.Items)
	}
	if profiles.Items[1].ClassName != "LieWen" ||
		profiles.Items[1].DisplayName != "裂纹" ||
		profiles.Items[1].Color != "#3b82f6" ||
		profiles.Items[1].HasProfile {
		t.Fatalf("display-name-only LieWen profile should keep HasProfile=false: %+v", profiles.Items[1])
	}
	want[List[project.ClassProfile]](t, e.do("PUT", fmt.Sprintf("/api/v1/projects/%d/class-profiles", p.ID), map[string]any{
		"items": []any{
			map[string]any{
				"class_name":          "LieWen",
				"display_name":        "表面裂纹",
				"visual_description":  "细长暗色裂痕",
				"distinguishing_tips": "注意区分刀痕",
			},
		},
	}), http.StatusOK)
	pushRes := want[labeltaxonomy.ProfilePushResult](t, e.do("POST",
		fmt.Sprintf("/api/v1/projects/%d/class-profiles/push-to-taxonomy", p.ID),
		map[string]any{"overwrite": true}), http.StatusOK)
	if pushRes.Updated != 1 {
		t.Fatalf("pushRes = %+v, want 1 updated", pushRes)
	}

	// 6. Add a new class to taxonomy -> project diff reports it -> incremental sync appends to end.
	updatedTax := want[labeltaxonomy.TaxonomyDetail](t, e.do("POST", fmt.Sprintf("/api/v1/annotation/labels/%d/nodes", tax.ID), map[string]any{
		"kind": "class", "name": "MaDian", "display_name": "麻点", "color": "#22c55e",
	}), http.StatusCreated)
	if updatedTax.ClassCount != 3 {
		t.Fatalf("expected 3 classes, got %+v", updatedTax)
	}
	diff := want[project.TaxonomyDiff](t, e.do("GET", fmt.Sprintf("/api/v1/projects/%d/label-taxonomy/diff", p.ID), nil), http.StatusOK)
	if !diff.HasChanges || len(diff.NewInTaxonomy) != 1 || diff.NewInTaxonomy[0].Name != "MaDian" {
		t.Fatalf("diff = %+v", diff)
	}
	synced := want[classListResponse](t, e.do("POST", fmt.Sprintf("/api/v1/projects/%d/label-taxonomy/sync", p.ID), map[string]any{
		"add_classes":  []string{"MaDian"},
		"base_version": diff.Version,
	}), http.StatusOK)
	if synced.Total != 3 || synced.Items[0].Name != "KeShang" || synced.Items[2].Name != "MaDian" {
		t.Fatalf("synced classes = %+v", synced)
	}

	// 7. Extract a new taxonomy from project (preserving inherited colors/profiles/hotkeys/aliases)
	// and delete the original safely (auto-unbinds).
	extracted := want[labeltaxonomy.TaxonomyDetail](t, e.do("POST", "/api/v1/annotation/labels/from-project", map[string]any{
		"project_id": p.ID, "name": "从项目提取", "bind_project": false,
	}), http.StatusCreated)
	if extracted.ClassCount != 3 {
		t.Fatalf("extracted = %+v", extracted)
	}
	extByName := map[string]labeltaxonomy.Node{}
	for _, n := range extracted.Nodes {
		extByName[n.Name] = n
	}
	if ks := extByName["KeShang"]; ks.Color != "#ef4444" || ks.DisplayName != "磕伤" ||
		ks.Description != "边缘凹陷缺料" || ks.Hotkey != "1" || len(ks.Aliases) != 2 {
		t.Fatalf("extracted KeShang lost inherited taxonomy metadata: %+v", ks)
	}
	if lw := extByName["LieWen"]; lw.Color != "#3b82f6" || lw.DisplayName != "表面裂纹" || lw.Hotkey != "Shift+1" {
		t.Fatalf("extracted LieWen mismatch: %+v", lw)
	}
	if rec := e.do("DELETE", fmt.Sprintf("/api/v1/annotation/labels/%d", tax.ID), nil); rec.Code != http.StatusNoContent {
		t.Fatalf("delete bound taxonomy status = %d: %s", rec.Code, rec.Body)
	}
	pAfter := want[project.Project](t, e.do("GET", fmt.Sprintf("/api/v1/projects/%d", p.ID), nil), http.StatusOK)
	if pAfter.LabelTaxonomyID != nil {
		t.Fatalf("expected unbound project after taxonomy delete, got %+v", pAfter)
	}
	clAfter := want[classListResponse](t, e.do("GET", fmt.Sprintf("/api/v1/projects/%d/classes", p.ID), nil), http.StatusOK)
	if clAfter.Total != 3 {
		t.Fatalf("expected project classes preserved after taxonomy delete, got %+v", clAfter)
	}
}
