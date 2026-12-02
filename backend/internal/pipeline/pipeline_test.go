package pipeline

import (
	"context"
	"errors"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
)

func TestBuiltinTemplatesAreValidAndExpectedCompatibility(t *testing.T) {
	specs := BuiltinTemplateSpecs()
	if len(specs) < 7 {
		t.Fatalf("expected at least 7 built-in templates, got %d", len(specs))
	}
	expectedCompatible := map[string]bool{
		"builtin_dinov2_local":          true,
		"builtin_anomalib_sam3":         true,
		"builtin_groundingdino_local":   true,
		"builtin_dinov2_vlm_sam3":       true,
		"builtin_open_vocab_vlm":        true,
		"builtin_parallel_ensemble_dag": false,
		"builtin_yolo_branch_dag":       false,
	}
	for _, spec := range specs {
		res := ValidateGraph(spec.Graph)
		if !res.Valid {
			t.Errorf("built-in template %q should be valid, errors: %+v", spec.Key, res.Errors)
		}
		if len(res.Warnings) > 0 {
			t.Errorf("built-in template %q should have no warnings, got: %+v", spec.Key, res.Warnings)
		}
		wantCompat, ok := expectedCompatible[spec.Key]
		if ok && res.PrelabelCompatible != wantCompat {
			t.Errorf("built-in template %q prelabel_compatible=%v, want %v (reasons: %v)",
				spec.Key, res.PrelabelCompatible, wantCompat, res.Prelabel.Reasons)
		}
		if wantCompat && len(res.Prelabel.Steps) == 0 {
			t.Errorf("compatible built-in template %q produced 0 prelabel steps", spec.Key)
		}
	}
}

func TestValidateGraphDetectsCyclesAndTypeMismatches(t *testing.T) {
	// Cycle: a -> b -> a
	cyclic := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{ID: "a", Type: NodeGroundingDINO, Title: "GDINO", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{ID: "b", Type: NodeVLM, Title: "VLM", Inputs: map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("a", "boxes")}},
			{ID: "e", Type: NodeEnd, Title: "End", Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}}, Inputs: map[string]InputBinding{"out": ref("b", "boxes")}},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "a"),
			edge("e2", "a", HandleOut, "b"),
			edge("e3", "b", HandleOut, "a"),
			edge("e4", "b", HandleOut, "e"),
		},
	}
	res := ValidateGraph(cyclic)
	if res.Valid {
		t.Fatalf("expected cycle to fail validation")
	}
	foundCycle := false
	for _, iss := range res.Errors {
		if iss.Code == "cycle_detected" {
			foundCycle = true
		}
	}
	if !foundCycle {
		t.Fatalf("expected cycle_detected error, got: %+v", res.Errors)
	}

	// Disabled source output + type mismatch.
	badBinding := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "d", Type: NodeDINOv2, Title: "DINOv2",
				Inputs: map[string]InputBinding{
					"image":      ref("s", "image"),
					"ok_samples": ref("s", "ok_samples"), // disabled on start!
				},
			},
			{
				ID: "sam", Type: NodeSAM3, Title: "SAM3",
				Inputs: map[string]InputBinding{
					"image": ref("s", "image"),
					"boxes": ref("d", "heatmap"), // type mismatch: heatmap -> boxes
				},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("sam", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "d"),
			edge("e2", "d", HandleOut, "sam"),
			edge("e3", "sam", HandleOut, "e"),
		},
	}
	res2 := ValidateGraph(badBinding)
	if res2.Valid {
		t.Fatalf("expected bad binding graph to fail validation")
	}
	codes := map[string]bool{}
	for _, iss := range res2.Errors {
		codes[iss.Code] = true
	}
	if !codes["disabled_source_output"] {
		t.Errorf("expected disabled_source_output error, got %+v", res2.Errors)
	}
	if !codes["type_mismatch"] {
		t.Errorf("expected type_mismatch error, got %+v", res2.Errors)
	}
}

func TestCompilePrelabelPreservesBindingsAndInputBoxSource(t *testing.T) {
	svcID := int64(42)
	presetID := int64(7)
	g := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, true, true, false)},
			{
				ID: "sam", Type: NodeSAM3, Title: "SAM 3",
				Inputs: map[string]InputBinding{
					"image": ref("s", "image"),
					"boxes": ref("s", "input_boxes"),
				},
				Binding: NodeBinding{Mode: "service", ServiceID: &svcID},
			},
			{
				ID: "vlm", Type: NodeVLM, Title: "VLM",
				Inputs: map[string]InputBinding{
					"image":        ref("s", "image"),
					"boxes":        ref("sam", "boxes"),
					"ok_reference": ref("s", "ok_reference"),
				},
				Binding: NodeBinding{Mode: "vlm_preset", VLMPresetID: &presetID},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("vlm", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "sam"),
			edge("e2", "sam", HandleOut, "vlm"),
			edge("e3", "vlm", HandleOut, "e"),
		},
	}
	res := ValidateGraph(g)
	if !res.Valid || !res.PrelabelCompatible {
		t.Fatalf("expected valid & prelabel compatible, got valid=%v errors=%+v reasons=%v",
			res.Valid, res.Errors, res.Prelabel.Reasons)
	}
	if !res.Prelabel.NeedsInputBoxes || res.Prelabel.SuggestedBoxSrc != "dataset_base" {
		t.Fatalf("expected NeedsInputBoxes=true dataset_base, got %+v", res.Prelabel)
	}
	if len(res.Prelabel.Steps) != 2 {
		t.Fatalf("expected 2 steps, got %d", len(res.Prelabel.Steps))
	}
	if res.Prelabel.Steps[0].ServiceID == nil || *res.Prelabel.Steps[0].ServiceID != svcID {
		t.Fatalf("expected step 0 service_id=%d, got %v", svcID, res.Prelabel.Steps[0].ServiceID)
	}
	if res.Prelabel.Steps[1].Params["preset_id"] != presetID {
		t.Fatalf("expected step 1 preset_id=%d, got %v", presetID, res.Prelabel.Steps[1].Params["preset_id"])
	}
}

func TestServiceCRUDCloneImportExport(t *testing.T) {
	db := dbtest.New(t)
	svc := NewService(Options{DB: db.Pool})
	ctx := context.Background()

	if err := svc.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	// Idempotent second call.
	if err := svc.Start(ctx); err != nil {
		t.Fatalf("Start second call: %v", err)
	}

	all, err := svc.ListTemplates(ctx, ListTemplatesQuery{})
	if err != nil {
		t.Fatalf("ListTemplates: %v", err)
	}
	if len(all) != len(BuiltinTemplateSpecs()) {
		t.Fatalf("expected %d built-in templates, got %d", len(BuiltinTemplateSpecs()), len(all))
	}

	// Built-in templates cannot be edited or deleted.
	builtin := all[0]
	newName := "try mutate"
	if _, err := svc.UpdateTemplate(ctx, builtin.ID, UpdateTemplateInput{Name: &newName}); !errors.Is(err, ErrForbidden) {
		t.Fatalf("expected ErrForbidden updating builtin, got %v", err)
	}
	if err := svc.DeleteTemplate(ctx, builtin.ID); !errors.Is(err, ErrForbidden) {
		t.Fatalf("expected ErrForbidden deleting builtin, got %v", err)
	}

	// Clone built-in template into editable custom template.
	cloned, err := svc.CloneTemplate(ctx, builtin.ID, CloneTemplateInput{})
	if err != nil {
		t.Fatalf("CloneTemplate: %v", err)
	}
	if cloned.IsBuiltin {
		t.Fatalf("cloned template should not be builtin")
	}

	// Update cloned template (including saving an incomplete draft).
	draftName := "我的草稿流水线"
	draftGraph := Graph{
		Version: 1,
		Nodes:   []Node{{ID: "start_1", Type: NodeStart, Title: "开始", Outputs: startOutputs(false, false, false, false)}},
		Edges:   []Edge{},
	}
	updated, err := svc.UpdateTemplate(ctx, cloned.ID, UpdateTemplateInput{
		Name:  &draftName,
		Graph: &draftGraph,
	})
	if err != nil {
		t.Fatalf("UpdateTemplate draft: %v", err)
	}
	if updated.IsValid {
		t.Fatalf("expected incomplete draft to have is_valid=false")
	}

	// Export built-in and import as a custom template with automatic unique naming.
	exported, err := svc.ExportTemplate(ctx, builtin.ID)
	if err != nil {
		t.Fatalf("ExportTemplate: %v", err)
	}
	imported, err := svc.ImportTemplate(ctx, ImportTemplateInput{
		Name:        exported.Name,
		Description: exported.Description,
		Category:    exported.Category,
		Tags:        exported.Tags,
		Graph:       exported.Graph,
	})
	if err != nil {
		t.Fatalf("ImportTemplate: %v", err)
	}
	if imported.Name == builtin.Name {
		t.Fatalf("expected auto-deduplicated name on import, got same name %q", imported.Name)
	}
	if !imported.IsValid {
		t.Fatalf("expected imported builtin graph to remain valid")
	}

	// Filter compatible_only excludes DAG built-ins and invalid drafts.
	compat, err := svc.ListTemplates(ctx, ListTemplatesQuery{CompatibleOnly: true, ValidOnly: true})
	if err != nil {
		t.Fatalf("ListTemplates compatible: %v", err)
	}
	for _, tpl := range compat {
		if !tpl.PrelabelCompatible || !tpl.IsValid {
			t.Errorf("filtered list returned incompatible template %q", tpl.Name)
		}
	}

	// Delete custom templates cleanly.
	if err := svc.DeleteTemplate(ctx, cloned.ID); err != nil {
		t.Fatalf("DeleteTemplate cloned: %v", err)
	}
	if err := svc.DeleteTemplate(ctx, imported.ID); err != nil {
		t.Fatalf("DeleteTemplate imported: %v", err)
	}
}
