package pipeline

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

func TestBuiltinTemplatesAreValidAndExpectedCompatibility(t *testing.T) {
	specs := BuiltinTemplateSpecs()
	if len(specs) < 15 {
		t.Fatalf("expected at least 15 built-in templates, got %d", len(specs))
	}
	if specs[0].Key != "builtin_industrial_autolabel_3branch_py" || specs[0].Order != 1 {
		t.Fatalf("expected Order 1 built-in to be builtin_industrial_autolabel_3branch_py, got %q (order=%d)", specs[0].Key, specs[0].Order)
	}
	if specs[1].Key != "builtin_industrial_autolabel_full" || specs[1].Order != 2 {
		t.Fatalf("expected Order 2 built-in to be builtin_industrial_autolabel_full, got %q (order=%d)", specs[1].Key, specs[1].Order)
	}
	if specs[2].Key != "builtin_dinov2_fast_autolabel" || specs[2].Order != 3 {
		t.Fatalf("expected Order 3 built-in to be builtin_dinov2_fast_autolabel, got %q (order=%d)", specs[2].Key, specs[2].Order)
	}
	expectedCompatible := map[string]bool{
		"builtin_industrial_autolabel_3branch_py": true,
		"builtin_industrial_autolabel_full":       true,
		"builtin_dinov2_fast_autolabel":           true,
		"builtin_dinov2_local":                    true,
		"builtin_anomalib_sam3":                   true,
		"builtin_groundingdino_local":             true,
		"builtin_dinov2_vlm_sam3":                 true,
		"builtin_open_vocab_vlm":                  true,
		"builtin_llmdet_sam2_apache":              true,
		"builtin_wevisone_allinone":               true,
		"builtin_yoloe26_realtime":                true,
		"builtin_musc_zero_ok":                    true,
		"builtin_vlm_direct_sam2":                 true,
		"builtin_parallel_ensemble_dag":           true,
		"builtin_yolo_branch_dag":                 false,
		"builtin_yolo_leak_triage":                true,
		"builtin_yolo_leak_triage_plane":          true,
		"builtin_yolo_leak_triage_blued_plane":    true,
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
		if spec.Key == "builtin_industrial_autolabel_3branch_py" {
			steps := res.Prelabel.Steps
			if len(steps) != 9 {
				t.Fatalf("3-branch python template expected 9 steps, got %d", len(steps))
			}
			if steps[0].Model != "opencv" || !steps[0].ProcessOKSamples {
				t.Errorf("step 0 should be opencv preprocess with process_ok_samples=true, got %+v", steps[0])
			}
			if steps[1].Model != "anomalib" || steps[1].ImageSourceStep == nil || *steps[1].ImageSourceStep != 0 || steps[1].OKSamplesSourceStep == nil || *steps[1].OKSamplesSourceStep != 0 {
				t.Errorf("step 1 should be anomalib reading step 0 image & ok_samples, got %+v", steps[1])
			}
			if steps[6].Model != "result_merge" || len(steps[6].MergeSourceSteps) != 3 {
				t.Errorf("step 6 should be result_merge with 3 merge sources, got %+v", steps[6])
			}
			if steps[6].HeatmapSourceStep == nil || *steps[6].HeatmapSourceStep != 1 {
				t.Errorf("step 6 (result_merge) HeatmapSourceStep should point to anomalib_1 (1), got %v", steps[6].HeatmapSourceStep)
			}
			// By default vis branch (node py_vis) is disabled & auto-skipped while mask + heat stay active.
			var foundDisabledVis bool
			for _, st := range steps {
				if st.NodeKey == "py_vis" {
					foundDisabledVis = st.Disabled
				} else if st.Disabled {
					t.Errorf("unexpected disabled step %q (%s) in default 3-branch template", st.NodeKey, st.Model)
				}
			}
			if !foundDisabledVis {
				t.Errorf("expected py_vis branch step to be marked Disabled=true by default")
			}
		}
		if spec.Key == "builtin_industrial_autolabel_full" {
			wantModels := []string{"anomalib", "sam3", "box_filter", "vlm"}
			if len(res.Prelabel.Steps) != len(wantModels) {
				t.Errorf("industrial full template steps=%d want %d", len(res.Prelabel.Steps), len(wantModels))
			} else {
				for i, m := range wantModels {
					if res.Prelabel.Steps[i].Model != m {
						t.Errorf("industrial full step %d model=%q want %q", i, res.Prelabel.Steps[i].Model, m)
					}
				}
			}
		}
		if spec.Key == "builtin_yolo_leak_triage" {
			if res.Prelabel.NeedsOKSamples {
				t.Errorf("yolo_leak_triage uses auto_bootstrap_ok=true and must NOT require external OK samples")
			}
			if !res.Prelabel.UsesVLM || !res.Prelabel.ProducesHeatmaps {
				t.Errorf("yolo_leak_triage should have UsesVLM=true and ProducesHeatmaps=true, got %+v", res.Prelabel)
			}
			steps := res.Prelabel.Steps
			if len(steps) != 12 {
				t.Fatalf("yolo_leak_triage expected 12 compiled steps, got %d", len(steps))
			}
			byKey := map[string]int{}
			for i, st := range steps {
				byKey[st.NodeKey] = i
				if st.Disabled {
					t.Errorf("yolo_leak_triage step %q (%s) unexpectedly disabled", st.NodeKey, st.Model)
				}
			}
			// DomainGroup image passthrough must not produce an invalid ImageSourceStep.
			if steps[byKey["yolo_1"]].ImageSourceStep != nil {
				t.Errorf("yolo_1 reading domain_1.image should have nil ImageSourceStep (passthrough), got %v", *steps[byKey["yolo_1"]].ImageSourceStep)
			}
			// Bucket A must filter YOLO boxes >= 0.25 via filter_a before vlm_a so sub-threshold 0.05-0.24 noise boxes never reach vlm_a.
			filterIdx, hasFilterA := byKey["filter_a"]
			if !hasFilterA {
				t.Fatalf("yolo_leak_triage missing required Bucket A filter_a step")
			}
			filterStep := steps[filterIdx]
			if filterStep.Model != NodeBoxFilter {
				t.Errorf("filter_a model=%q want %q", filterStep.Model, NodeBoxFilter)
			}
			if filterStep.BoxesSourceStep == nil || *filterStep.BoxesSourceStep != byKey["yolo_1"] {
				t.Errorf("filter_a BoxesSourceStep=%v want yolo_1 (%d)", filterStep.BoxesSourceStep, byKey["yolo_1"])
			}
			if minSc, ok := floatParam(filterStep.Params, "min_score"); !ok || minSc != 0.25 {
				t.Errorf("filter_a min_score=%v (ok=%v) want 0.25", minSc, ok)
			}
			if filterStep.Params["drop_rejected"] != true {
				t.Errorf("filter_a drop_rejected=%v want true", filterStep.Params["drop_rejected"])
			}
			if len(filterStep.RouteGuards) != 1 || filterStep.RouteGuards[0].IfStepIndex != byKey["if_high"] || filterStep.RouteGuards[0].Branch != HandleTrue {
				t.Errorf("filter_a expected 1 true route guard from if_high, got %+v", filterStep.RouteGuards)
			}
			vlmAStep := steps[byKey["vlm_a"]]
			if vlmAStep.BoxesSourceStep == nil || *vlmAStep.BoxesSourceStep != filterIdx {
				t.Errorf("vlm_a BoxesSourceStep=%v want filter_a (%d)", vlmAStep.BoxesSourceStep, filterIdx)
			}
			if vlmAStep.Params["drop_rejected"] != false || vlmAStep.Params["preserve_labels"] != true {
				t.Errorf("vlm_a must keep drop_rejected=false & preserve_labels=true, got %+v", vlmAStep.Params)
			}
			// Bucket C anomaly modeling (dino_c, cv_c, merge_c) must compile BEFORE vlm_a, vlm_b, and vlm_c
			// so all three VLM branches benefit from DINOv2-purified pseudo-OK reference ranking.
			for _, preKey := range []string{"dino_c", "cv_c", "merge_c"} {
				for _, vlmKey := range []string{"vlm_a", "vlm_b", "vlm_c"} {
					if byKey[preKey] >= byKey[vlmKey] {
						t.Errorf("expected %s (step %d) to precede %s (step %d) in compiled Prelabel.Steps",
							preKey, byKey[preKey], vlmKey, byKey[vlmKey])
					}
				}
			}
			// Verify RouteGuards on Bucket A, B, C and empty RouteGuards on merge_final!
			if len(vlmAStep.RouteGuards) != 1 || vlmAStep.RouteGuards[0].Branch != HandleTrue {
				t.Errorf("vlm_a expected 1 true route guard from if_high, got %+v", vlmAStep.RouteGuards)
			}
			if len(steps[byKey["vlm_b"]].RouteGuards) != 2 {
				t.Errorf("vlm_b expected 2 route guards (if_high=false, if_gray=true), got %+v", steps[byKey["vlm_b"]].RouteGuards)
			}
			if len(steps[byKey["dino_c"]].RouteGuards) != 2 || len(steps[byKey["cv_c"]].RouteGuards) != 2 {
				t.Errorf("dino_c & cv_c expected 2 false route guards, got dino=%+v cv=%+v", steps[byKey["dino_c"]].RouteGuards, steps[byKey["cv_c"]].RouteGuards)
			}
			if len(steps[byKey["merge_final"]].RouteGuards) != 0 {
				t.Errorf("merge_final converges all branches and must have 0 route guards, got %+v", steps[byKey["merge_final"]].RouteGuards)
			}
			// Box-only merges (merge_c nms, merge_final concat/triage_merge) must NOT attach HeatmapSourceStep
			// so disabling DINOv2 in merge_c actually disables dino_c and avoids wasted raw_heatmap disk decodes.
			if steps[byKey["merge_c"]].HeatmapSourceStep != nil || steps[byKey["merge_final"]].HeatmapSourceStep != nil {
				t.Errorf("box-only merges must have nil HeatmapSourceStep, got merge_c=%v merge_final=%v",
					steps[byKey["merge_c"]].HeatmapSourceStep, steps[byKey["merge_final"]].HeatmapSourceStep)
			}
			// Verify compiled_conditions on if_high and if_gray point to yolo_1 step index.
			condsHigh := prelabel.ExtractCompiledConditions(steps[byKey["if_high"]].Params)
			if len(condsHigh) != 1 || condsHigh[0].SourceStepIndex != byKey["yolo_1"] || condsHigh[0].SourceOutput != "max_conf" {
				t.Errorf("if_high compiled_conditions unexpected: %+v", condsHigh)
			}
			// Verify prelabel RecommendedPresets["yolo_leak_triage"] stays in exact lockstep with builtin_yolo_leak_triage.
			var matchedPreset *prelabel.WorkflowPreset
			for i := range prelabel.RecommendedPresets {
				if prelabel.RecommendedPresets[i].Key == "yolo_leak_triage" {
					matchedPreset = &prelabel.RecommendedPresets[i]
					break
				}
			}
			if matchedPreset == nil {
				t.Errorf("expected prelabel.RecommendedPresets to expose yolo_leak_triage")
			} else if len(matchedPreset.Steps) != len(steps) {
				t.Errorf("preset yolo_leak_triage steps=%d want %d", len(matchedPreset.Steps), len(steps))
			} else {
				intPtrEq := func(a, b *int) bool {
					if a == nil || b == nil {
						return a == b
					}
					return *a == *b
				}
				for i, st := range steps {
					ps := matchedPreset.Steps[i]
					if ps.NodeKey != st.NodeKey || ps.Model != st.Model {
						t.Errorf("preset yolo_leak_triage step %d=(%s,%s) want (%s,%s)", i, ps.NodeKey, ps.Model, st.NodeKey, st.Model)
					}
					if !intPtrEq(ps.BoxesSourceStep, st.BoxesSourceStep) {
						t.Errorf("preset yolo_leak_triage step %d (%s) BoxesSourceStep=%v want %v", i, ps.NodeKey, ps.BoxesSourceStep, st.BoxesSourceStep)
					}
					if !intPtrEq(ps.HeatmapSourceStep, st.HeatmapSourceStep) {
						t.Errorf("preset yolo_leak_triage step %d (%s) HeatmapSourceStep=%v want %v", i, ps.NodeKey, ps.HeatmapSourceStep, st.HeatmapSourceStep)
					}
					if !slices.Equal(ps.MergeSourceSteps, st.MergeSourceSteps) {
						t.Errorf("preset yolo_leak_triage step %d (%s) MergeSourceSteps=%v want %v", i, ps.NodeKey, ps.MergeSourceSteps, st.MergeSourceSteps)
					}
					if !slices.Equal(ps.RouteGuards, st.RouteGuards) {
						t.Errorf("preset yolo_leak_triage step %d (%s) RouteGuards=%+v want %+v", i, ps.NodeKey, ps.RouteGuards, st.RouteGuards)
					}
				}
			}
		}
		if spec.Key == "builtin_yolo_leak_triage_plane" {
			if res.Prelabel.NeedsOKSamples {
				t.Errorf("yolo_leak_triage_plane uses auto_bootstrap_ok=true and must NOT require external OK samples")
			}
			if !res.Prelabel.UsesVLM || !res.Prelabel.ProducesHeatmaps {
				t.Errorf("yolo_leak_triage_plane should have UsesVLM=true and ProducesHeatmaps=true, got %+v", res.Prelabel)
			}
			steps := res.Prelabel.Steps
			if len(steps) != 16 {
				t.Fatalf("yolo_leak_triage_plane expected 16 compiled steps, got %d", len(steps))
			}
			byKey := map[string]int{}
			for i, st := range steps {
				byKey[st.NodeKey] = i
				if st.Disabled {
					t.Errorf("yolo_leak_triage_plane step %q (%s) unexpectedly disabled", st.NodeKey, st.Model)
				}
			}
			// pre_roi (step 0) -> domain_1 -> yolo_1 & dino_c & VLMs must inherit ImageSourceStep = pre_roi (0).
			preIdx := byKey["pre_roi"]
			if preIdx != 0 || steps[preIdx].Model != NodeOpenCV {
				t.Fatalf("pre_roi expected at step 0 (opencv), got idx=%d model=%q", preIdx, steps[preIdx].Model)
			}
			for _, imgConsumer := range []string{"domain_1", "yolo_1", "dino_c", "vlm_a", "vlm_b", "vlm_c"} {
				st := steps[byKey[imgConsumer]]
				if st.ImageSourceStep == nil || *st.ImageSourceStep != preIdx {
					t.Errorf("%s ImageSourceStep=%v want pre_roi (%d)", imgConsumer, st.ImageSourceStep, preIdx)
				}
			}
			// cv_white_filter inspects original image space directly on inverse-mapped dino_c boxes.
			wfStep := steps[byKey["cv_white_filter"]]
			if wfStep.ImageSourceStep != nil {
				t.Errorf("cv_white_filter should read original image (nil ImageSourceStep), got %v", *wfStep.ImageSourceStep)
			}
			if wfStep.BoxesSourceStep == nil || *wfStep.BoxesSourceStep != byKey["dino_c"] {
				t.Errorf("cv_white_filter BoxesSourceStep=%v want dino_c (%d)", wfStep.BoxesSourceStep, byKey["dino_c"])
			}
			if wfStep.Params["skip_if_no_boxes"] != true {
				t.Errorf("cv_white_filter must set skip_if_no_boxes=true, got %+v", wfStep.Params)
			}
			preUserParams, _ := steps[preIdx].Params["user_params"].(map[string]any)
			if edf, ok := floatParam(preUserParams, "edge_dark_frac"); !ok || edf != 0.15 {
				t.Errorf("pre_roi user_params.edge_dark_frac=%v want 0.15", preUserParams["edge_dark_frac"])
			}
			wfUserParams, _ := wfStep.Params["user_params"].(map[string]any)
			if fgThr, ok := floatParam(wfUserParams, "fg_luma_thresh"); !ok || fgThr != 220.0 {
				t.Errorf("cv_white_filter user_params.fg_luma_thresh=%v want 220.0", wfUserParams["fg_luma_thresh"])
			}
			if maxOv, ok := floatParam(wfUserParams, "max_fg_overlap"); !ok || maxOv != 0.15 {
				t.Errorf("cv_white_filter user_params.max_fg_overlap=%v want 0.15", wfUserParams["max_fg_overlap"])
			}
			if ck, ok := floatParam(wfUserParams, "close_ksize"); !ok || ck != 9 {
				t.Errorf("cv_white_filter user_params.close_ksize=%v want 9", wfUserParams["close_ksize"])
			}
			// Verify domain_group scaling (max_clusters=64, clusters_per_folder=4) and single-model YOLO config.
			dgParams := steps[byKey["domain_1"]].Params
			if mc, ok := floatParam(dgParams, "max_clusters"); !ok || mc != 64 {
				t.Errorf("domain_1 max_clusters=%v want 64", dgParams["max_clusters"])
			}
			if cpf, ok := floatParam(dgParams, "clusters_per_folder"); !ok || cpf != 4 {
				t.Errorf("domain_1 clusters_per_folder=%v want 4", dgParams["clusters_per_folder"])
			}
			yoloParams := steps[byKey["yolo_1"]].Params
			if c, ok := floatParam(yoloParams, "conf"); !ok || c != 0.05 {
				t.Errorf("yolo_1 conf=%v want 0.05", yoloParams["conf"])
			}
			if sz, ok := floatParam(yoloParams, "imgsz"); !ok || sz != 640 {
				t.Errorf("yolo_1 imgsz=%v want 640", yoloParams["imgsz"])
			}
			// Verify Bucket A confidence gate (0.65), DINOv2 de_reflection=false + MuSc fallback, no side_edge_blackhat,
			// and Bucket C vlm_c drop_rejected=false with plane/mirror-reflection object_context.
			if _, hasSideCV := byKey["cv_c"]; hasSideCV {
				t.Errorf("yolo_leak_triage_plane must NOT include side_edge_blackhat cv_c")
			}
			gateConds := prelabel.ExtractCompiledConditions(steps[byKey["if_a_gate"]].Params)
			if len(gateConds) != 1 || gateConds[0].SourceStepIndex != byKey["yolo_1"] || gateConds[0].SourceOutput != "max_conf" || gateConds[0].Value != "0.65" {
				t.Errorf("if_a_gate compiled_conditions unexpected: %+v", gateConds)
			}
			blackConds := prelabel.ExtractCompiledConditions(steps[byKey["if_black"]].Params)
			if len(blackConds) != 1 || blackConds[0].SourceStepIndex != preIdx || blackConds[0].SourceOutput != "is_black_frame" || blackConds[0].Operator != "is_true" {
				t.Errorf("if_black compiled_conditions unexpected: %+v", blackConds)
			}
			dinoParams := steps[byKey["dino_c"]].Params
			if dinoParams["de_reflection"] != false || dinoParams["bootstrap_fallback"] != "musc" {
				t.Errorf("dino_c must have de_reflection=false & bootstrap_fallback=musc, got %+v", dinoParams)
			}
			vlmCParams := steps[byKey["vlm_c"]].Params
			if vlmCParams["drop_rejected"] != false {
				t.Errorf("vlm_c must have drop_rejected=false so micro-defects stay in P1 instead of P3_OK, got %+v", vlmCParams)
			}
			if ctxStr := strings.TrimSpace(stringParam(vlmCParams, "object_context", "")); !strings.Contains(ctxStr, "镜面") {
				t.Errorf("vlm_c object_context should explain plane/long-side & mirror reflection, got %q", ctxStr)
			}
			// DINOv2 + white-bg post-filter must strictly precede all three VLM branches.
			for _, preKey := range []string{"dino_c", "cv_white_filter"} {
				for _, vlmKey := range []string{"vlm_a", "vlm_b", "vlm_c"} {
					if byKey[preKey] >= byKey[vlmKey] {
						t.Errorf("expected %s (step %d) to precede %s (step %d)", preKey, byKey[preKey], vlmKey, byKey[vlmKey])
					}
				}
			}
			// merge_final converges all 5 mutually exclusive branches with 0 RouteGuards and nil HeatmapSourceStep.
			mf := steps[byKey["merge_final"]]
			if len(mf.RouteGuards) != 0 || len(mf.MergeSourceSteps) != 5 || mf.HeatmapSourceStep != nil {
				t.Errorf("merge_final unexpected: guards=%+v sources=%v hm=%v", mf.RouteGuards, mf.MergeSourceSteps, mf.HeatmapSourceStep)
			}
			// Exact lockstep check with prelabel.RecommendedPresets["yolo_leak_triage_plane"].
			var matchedPreset *prelabel.WorkflowPreset
			for i := range prelabel.RecommendedPresets {
				if prelabel.RecommendedPresets[i].Key == "yolo_leak_triage_plane" {
					matchedPreset = &prelabel.RecommendedPresets[i]
					break
				}
			}
			if matchedPreset == nil {
				t.Errorf("expected prelabel.RecommendedPresets to expose yolo_leak_triage_plane")
			} else if len(matchedPreset.Steps) != len(steps) {
				t.Errorf("preset yolo_leak_triage_plane steps=%d want %d", len(matchedPreset.Steps), len(steps))
			} else {
				intPtrEq := func(a, b *int) bool {
					if a == nil || b == nil {
						return a == b
					}
					return *a == *b
				}
				for i, st := range steps {
					ps := matchedPreset.Steps[i]
					if ps.NodeKey != st.NodeKey || ps.Model != st.Model {
						t.Errorf("preset yolo_leak_triage_plane step %d=(%s,%s) want (%s,%s)", i, ps.NodeKey, ps.Model, st.NodeKey, st.Model)
					}
					if !intPtrEq(ps.ImageSourceStep, st.ImageSourceStep) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) ImageSourceStep=%v want %v", i, ps.NodeKey, ps.ImageSourceStep, st.ImageSourceStep)
					}
					if !intPtrEq(ps.BoxesSourceStep, st.BoxesSourceStep) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) BoxesSourceStep=%v want %v", i, ps.NodeKey, ps.BoxesSourceStep, st.BoxesSourceStep)
					}
					if !intPtrEq(ps.HeatmapSourceStep, st.HeatmapSourceStep) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) HeatmapSourceStep=%v want %v", i, ps.NodeKey, ps.HeatmapSourceStep, st.HeatmapSourceStep)
					}
					if !slices.Equal(ps.MergeSourceSteps, st.MergeSourceSteps) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) MergeSourceSteps=%v want %v", i, ps.NodeKey, ps.MergeSourceSteps, st.MergeSourceSteps)
					}
					if !slices.Equal(ps.RouteGuards, st.RouteGuards) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) RouteGuards=%+v want %+v", i, ps.NodeKey, ps.RouteGuards, st.RouteGuards)
					}
					// Lockstep Params comparison against raw builtin Graph node Params (ignoring
					// preset's model_id=0 placeholder on YOLO and compiled_conditions on if_else).
					var rawNodeParams map[string]any
					for _, nd := range spec.Graph.Nodes {
						if nd.ID == st.NodeKey {
							rawNodeParams = nd.Params
							break
						}
					}
					normParams := func(m map[string]any, model string) map[string]any {
						raw, err := json.Marshal(m)
						if err != nil {
							t.Fatalf("marshal params step %d (%s): %v", i, st.NodeKey, err)
						}
						var out map[string]any
						if err := json.Unmarshal(raw, &out); err != nil {
							t.Fatalf("unmarshal params step %d (%s): %v", i, st.NodeKey, err)
						}
						if model == NodeYOLO {
							if v, ok := out["model_id"].(float64); ok && v == 0 {
								delete(out, "model_id")
							}
						}
						if model == NodeIfElse {
							delete(out, "compiled_conditions")
						}
						return out
					}
					gotP := normParams(ps.Params, ps.Model)
					wantP := normParams(rawNodeParams, st.Model)
					if !reflect.DeepEqual(gotP, wantP) {
						t.Errorf("preset yolo_leak_triage_plane step %d (%s) Params drifted from builtin:\ngot:  %#v\nwant: %#v", i, ps.NodeKey, gotP, wantP)
					}
				}
			}
		}
		if spec.Key == "builtin_yolo_leak_triage_blued_plane" {
			if res.Prelabel.NeedsOKSamples {
				t.Errorf("yolo_leak_triage_blued_plane uses auto_bootstrap_ok=true and must NOT require external OK samples")
			}
			if !res.Prelabel.UsesVLM || !res.Prelabel.ProducesHeatmaps {
				t.Errorf("yolo_leak_triage_blued_plane should have UsesVLM=true and ProducesHeatmaps=true, got %+v", res.Prelabel)
			}
			steps := res.Prelabel.Steps
			if len(steps) != 17 {
				t.Fatalf("yolo_leak_triage_blued_plane expected 17 compiled steps, got %d", len(steps))
			}
			byKey := map[string]int{}
			for i, st := range steps {
				byKey[st.NodeKey] = i
				if st.Disabled {
					t.Errorf("yolo_leak_triage_blued_plane step %q (%s) unexpectedly disabled", st.NodeKey, st.Model)
				}
			}
			preIdx := byKey["pre_crop"]
			rectIdx := byKey["rectify_c"]
			if preIdx != 0 || steps[preIdx].Model != NodeOpenCV {
				t.Fatalf("pre_crop expected at step 0 (opencv), got idx=%d model=%q", preIdx, steps[preIdx].Model)
			}
			if steps[rectIdx].Model != NodeOpenCV {
				t.Fatalf("rectify_c expected opencv model, got %q", steps[rectIdx].Model)
			}
			// pre_crop -> domain_1 / yolo_1 / rectify_c / vlm_a / vlm_b / vlm_c inherit ImageSourceStep = pre_crop (0).
			for _, imgConsumer := range []string{"domain_1", "yolo_1", "rectify_c", "vlm_a", "vlm_b", "vlm_c"} {
				st := steps[byKey[imgConsumer]]
				if st.ImageSourceStep == nil || *st.ImageSourceStep != preIdx {
					t.Errorf("%s ImageSourceStep=%v want pre_crop (%d)", imgConsumer, st.ImageSourceStep, preIdx)
				}
			}
			// dino_c MUST read rectify_c's affine-rectified image (automatic composed inverse transform back to original image).
			dinoStep := steps[byKey["dino_c"]]
			if dinoStep.ImageSourceStep == nil || *dinoStep.ImageSourceStep != rectIdx {
				t.Errorf("dino_c ImageSourceStep=%v want rectify_c (%d)", dinoStep.ImageSourceStep, rectIdx)
			}
			// cv_bg_filter inspects original image directly on inverse-mapped dino_c boxes.
			bgStep := steps[byKey["cv_bg_filter"]]
			if bgStep.ImageSourceStep != nil {
				t.Errorf("cv_bg_filter should read original image (nil ImageSourceStep), got %v", *bgStep.ImageSourceStep)
			}
			if bgStep.BoxesSourceStep == nil || *bgStep.BoxesSourceStep != byKey["dino_c"] {
				t.Errorf("cv_bg_filter BoxesSourceStep=%v want dino_c (%d)", bgStep.BoxesSourceStep, byKey["dino_c"])
			}
			if bgStep.Params["skip_if_no_boxes"] != true {
				t.Errorf("cv_bg_filter must set skip_if_no_boxes=true, got %+v", bgStep.Params)
			}
			// Bucket A conservative cross-material gate (0.75).
			gateConds := prelabel.ExtractCompiledConditions(steps[byKey["if_a_gate"]].Params)
			if len(gateConds) != 1 || gateConds[0].SourceStepIndex != byKey["yolo_1"] || gateConds[0].SourceOutput != "max_conf" || gateConds[0].Value != "0.75" {
				t.Errorf("if_a_gate compiled_conditions unexpected: %+v", gateConds)
			}
			vlmCParams := steps[byKey["vlm_c"]].Params
			if vlmCParams["drop_rejected"] != false {
				t.Errorf("vlm_c must have drop_rejected=false, got %+v", vlmCParams)
			}
			if vlmCParams["whole_image_mode"] != true {
				t.Errorf("vlm_c must have whole_image_mode=true, got %+v", vlmCParams)
			}
			if ctxStr := strings.TrimSpace(stringParam(vlmCParams, "object_context", "")); !strings.Contains(ctxStr, "发蓝") {
				t.Errorf("vlm_c object_context should describe blued-plane cameras, got %q", ctxStr)
			}
			dgParams := steps[byKey["domain_1"]].Params
			if dgParams["folder_key_mode"] != "leaf" {
				t.Errorf("domain_1 must have folder_key_mode=leaf, got %+v", dgParams)
			}
			dinoParams := dinoStep.Params
			if dinoParams["calibration_mode"] != "p95" || dinoParams["musc_threshold_mode"] != "patch" {
				t.Errorf("dino_c must have calibration_mode=p95 and musc_threshold_mode=patch, got %+v", dinoParams)
			}
			// rectify_c -> dino_c -> cv_bg_filter must strictly precede all VLM steps.
			for _, preKey := range []string{"rectify_c", "dino_c", "cv_bg_filter"} {
				for _, vlmKey := range []string{"vlm_a", "vlm_b", "vlm_c"} {
					if byKey[preKey] >= byKey[vlmKey] {
						t.Errorf("expected %s (step %d) to precede %s (step %d)", preKey, byKey[preKey], vlmKey, byKey[vlmKey])
					}
				}
			}
			mf := steps[byKey["merge_final"]]
			if len(mf.RouteGuards) != 0 || len(mf.MergeSourceSteps) != 5 || mf.HeatmapSourceStep != nil {
				t.Errorf("merge_final unexpected: guards=%+v sources=%v hm=%v", mf.RouteGuards, mf.MergeSourceSteps, mf.HeatmapSourceStep)
			}
			// Exact lockstep check with prelabel.RecommendedPresets["yolo_leak_triage_blued_plane"].
			var matchedPreset *prelabel.WorkflowPreset
			for i := range prelabel.RecommendedPresets {
				if prelabel.RecommendedPresets[i].Key == "yolo_leak_triage_blued_plane" {
					matchedPreset = &prelabel.RecommendedPresets[i]
					break
				}
			}
			if matchedPreset == nil {
				t.Errorf("expected prelabel.RecommendedPresets to expose yolo_leak_triage_blued_plane")
			} else if len(matchedPreset.Steps) != len(steps) {
				t.Errorf("preset yolo_leak_triage_blued_plane steps=%d want %d", len(matchedPreset.Steps), len(steps))
			} else {
				intPtrEq := func(a, b *int) bool {
					if a == nil || b == nil {
						return a == b
					}
					return *a == *b
				}
				for i, st := range steps {
					ps := matchedPreset.Steps[i]
					if ps.NodeKey != st.NodeKey || ps.Model != st.Model {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d=(%s,%s) want (%s,%s)", i, ps.NodeKey, ps.Model, st.NodeKey, st.Model)
					}
					if !intPtrEq(ps.ImageSourceStep, st.ImageSourceStep) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) ImageSourceStep=%v want %v", i, ps.NodeKey, ps.ImageSourceStep, st.ImageSourceStep)
					}
					if !intPtrEq(ps.BoxesSourceStep, st.BoxesSourceStep) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) BoxesSourceStep=%v want %v", i, ps.NodeKey, ps.BoxesSourceStep, st.BoxesSourceStep)
					}
					if !intPtrEq(ps.HeatmapSourceStep, st.HeatmapSourceStep) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) HeatmapSourceStep=%v want %v", i, ps.NodeKey, ps.HeatmapSourceStep, st.HeatmapSourceStep)
					}
					if !slices.Equal(ps.MergeSourceSteps, st.MergeSourceSteps) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) MergeSourceSteps=%v want %v", i, ps.NodeKey, ps.MergeSourceSteps, st.MergeSourceSteps)
					}
					if !slices.Equal(ps.RouteGuards, st.RouteGuards) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) RouteGuards=%+v want %+v", i, ps.NodeKey, ps.RouteGuards, st.RouteGuards)
					}
					var rawNodeParams map[string]any
					for _, nd := range spec.Graph.Nodes {
						if nd.ID == st.NodeKey {
							rawNodeParams = nd.Params
							break
						}
					}
					normParams := func(m map[string]any, model string) map[string]any {
						raw, err := json.Marshal(m)
						if err != nil {
							t.Fatalf("marshal params step %d (%s): %v", i, st.NodeKey, err)
						}
						var out map[string]any
						if err := json.Unmarshal(raw, &out); err != nil {
							t.Fatalf("unmarshal params step %d (%s): %v", i, st.NodeKey, err)
						}
						if model == NodeYOLO {
							if v, ok := out["model_id"].(float64); ok && v == 0 {
								delete(out, "model_id")
							}
						}
						if model == NodeIfElse {
							delete(out, "compiled_conditions")
						}
						return out
					}
					gotP := normParams(ps.Params, ps.Model)
					wantP := normParams(rawNodeParams, st.Model)
					if !reflect.DeepEqual(gotP, wantP) {
						t.Errorf("preset yolo_leak_triage_blued_plane step %d (%s) Params drifted from builtin:\ngot:  %#v\nwant: %#v", i, ps.NodeKey, gotP, wantP)
					}
				}
			}
		}
		if spec.Key == "builtin_dinov2_fast_autolabel" {
			wantModels := []string{"dinov2", "box_filter", "vlm"}
			if len(res.Prelabel.Steps) != len(wantModels) {
				t.Errorf("dinov2 fast template steps=%d want %d", len(res.Prelabel.Steps), len(wantModels))
			} else {
				for i, m := range wantModels {
					if res.Prelabel.Steps[i].Model != m {
						t.Errorf("dinov2 fast step %d model=%q want %q", i, res.Prelabel.Steps[i].Model, m)
					}
				}
			}
		}
	}
}

func TestModeAwareNodeValidation(t *testing.T) {
	// 1. SAM 3 PCS text mode valid without boxes input.
	sam3Text := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "sam3", Type: NodeSAM3, Title: "SAM 3 PCS",
				Params: map[string]any{"prompt_mode": "text", "text_prompt": "scratch"},
				Inputs: map[string]InputBinding{"image": ref("s", "image")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "masks", Label: "Masks", Type: PortMasks, Enabled: true}},
				Inputs:  map[string]InputBinding{"masks": ref("sam3", "masks")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "sam3"), edge("e2", "sam3", HandleOut, "e")},
	}
	res := ValidateGraph(sam3Text)
	if !res.Valid || !res.PrelabelCompatible || res.Prelabel.NeedsInputBoxes {
		t.Fatalf("SAM 3 PCS text graph should be valid & not need input boxes, got valid=%v errors=%+v prelabel=%+v", res.Valid, res.Errors, res.Prelabel)
	}

	// 2. DINOv2 SubspaceAD batch_zero_shot=true valid without ok_samples input.
	dinoZeroShot := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "d", Type: NodeDINOv2, Title: "SubspaceAD",
				Params: map[string]any{"method": "subspacead", "batch_zero_shot": true},
				Inputs: map[string]InputBinding{"image": ref("s", "image")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("d", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "d"), edge("e2", "d", HandleOut, "e")},
	}
	res2 := ValidateGraph(dinoZeroShot)
	if !res2.Valid || !res2.PrelabelCompatible || res2.Prelabel.NeedsOKSamples || !res2.Prelabel.ProducesHeatmaps {
		t.Fatalf("DINOv2 SubspaceAD zero-shot should be valid without OK samples, got valid=%v errors=%+v prelabel=%+v", res2.Valid, res2.Errors, res2.Prelabel)
	}

	// 3. DINOv2 memory_bank MUST still require ok_samples even when batch_zero_shot=true.
	dinoMemBank := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "d", Type: NodeDINOv2, Title: "DINOv2 MemoryBank",
				Params: map[string]any{"method": "memory_bank", "batch_zero_shot": true},
				Inputs: map[string]InputBinding{"image": ref("s", "image")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("d", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "d"), edge("e2", "d", HandleOut, "e")},
	}
	resMem := ValidateGraph(dinoMemBank)
	if resMem.Valid || !hasIssueCode(resMem.Errors, "missing_required_input") {
		t.Fatalf("DINOv2 memory_bank without ok_samples must fail validation, got valid=%v errors=%+v", resMem.Valid, resMem.Errors)
	}

	// 4. Anomalib WinCLIP works without ok_samples; PatchCore requires ok_samples.
	anomalibWinCLIP := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "a", Type: NodeAnomalib, Title: "Anomalib WinCLIP",
				Params: map[string]any{"algorithm": "winclip"},
				Inputs: map[string]InputBinding{"image": ref("s", "image")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("a", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "a"), edge("e2", "a", HandleOut, "e")},
	}
	resWinCLIP := ValidateGraph(anomalibWinCLIP)
	if !resWinCLIP.Valid || !resWinCLIP.PrelabelCompatible || resWinCLIP.Prelabel.NeedsOKSamples {
		t.Fatalf("Anomalib WinCLIP should be valid without OK samples, got valid=%v errors=%+v prelabel=%+v", resWinCLIP.Valid, resWinCLIP.Errors, resWinCLIP.Prelabel)
	}

	// 5. SAM 3 box mode with ONLY points bound still requires boxes; point mode accepts points without boxes.
	vlmPointNode := Node{
		ID: "v", Type: NodeVLM, Title: "VLM Point",
		Params: map[string]any{"task": "point", "detect_prompt": "pinhole"},
		Inputs: map[string]InputBinding{"image": ref("s", "image")},
		Outputs: []NodeOutputField{
			{Key: "boxes", Label: "检测框", Type: PortBoxes, Enabled: true, Builtin: true},
			{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: true, Builtin: true},
		},
	}
	sam3BoxOnlyPoints := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			vlmPointNode,
			{
				ID: "sam3", Type: NodeSAM3, Title: "SAM 3 Box",
				Params: map[string]any{"prompt_mode": "box"},
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "points": ref("v", "points")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("sam3", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "v"), edge("e2", "v", HandleOut, "sam3"), edge("e3", "sam3", HandleOut, "e")},
	}
	resSam3Box := ValidateGraph(sam3BoxOnlyPoints)
	if resSam3Box.Valid || !hasIssueCode(resSam3Box.Errors, "missing_required_input") {
		t.Fatalf("SAM 3 box mode with only points bound must require boxes, got valid=%v errors=%+v", resSam3Box.Valid, resSam3Box.Errors)
	}
	sam3BoxOnlyPoints.Nodes[2].Params = map[string]any{"prompt_mode": "point"}
	resSam3Point := ValidateGraph(sam3BoxOnlyPoints)
	if !resSam3Point.Valid || !resSam3Point.PrelabelCompatible {
		t.Fatalf("SAM 3 point mode fed by VLM points should be valid & prelabel compatible, got valid=%v errors=%+v reasons=%v", resSam3Point.Valid, resSam3Point.Errors, resSam3Point.Prelabel.Reasons)
	}

	// 6. VLM(point) -> SAM2(points) compiles cleanly and forces use_points=true; non-adjacent points fail linear compatibility.
	vlmToSam2Points := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			vlmPointNode,
			{
				ID: "sam2", Type: NodeSAM2, Title: "SAM 2.1",
				Params: map[string]any{"use_points": false},
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "points": ref("v", "points")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("sam2", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "v"), edge("e2", "v", HandleOut, "sam2"), edge("e3", "sam2", HandleOut, "e")},
	}
	resSam2Pts := ValidateGraph(vlmToSam2Points)
	if !resSam2Pts.Valid || !resSam2Pts.PrelabelCompatible {
		t.Fatalf("VLM(point) -> SAM2(points) should be valid & compatible, got valid=%v errors=%+v reasons=%v", resSam2Pts.Valid, resSam2Pts.Errors, resSam2Pts.Prelabel.Reasons)
	}
	if resSam2Pts.Prelabel.Steps[1].Params["use_points"] != true {
		t.Fatalf("SAM 2.1 receiving points should set use_points=true, got %+v", resSam2Pts.Prelabel.Steps[1].Params)
	}

	// Non-adjacent points: VLM -> LLMDet -> SAM2(points from VLM) compiles via explicit PointsSourceStep.
	nonAdjPoints := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			vlmPointNode,
			{ID: "ld", Type: NodeLLMDet, Title: "LLMDet", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{
				ID: "sam2", Type: NodeSAM2, Title: "SAM 2.1",
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "points": ref("v", "points")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("sam2", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "v"),
			edge("e2", "v", HandleOut, "ld"),
			edge("e3", "ld", HandleOut, "sam2"),
			edge("e4", "sam2", HandleOut, "e"),
		},
	}
	resNonAdj := ValidateGraph(nonAdjPoints)
	if !resNonAdj.Valid || !resNonAdj.PrelabelCompatible {
		t.Fatalf("non-adjacent points binding should compile via PointsSourceStep, got valid=%v compat=%v reasons=%v",
			resNonAdj.Valid, resNonAdj.PrelabelCompatible, resNonAdj.Prelabel.Reasons)
	}
	if len(resNonAdj.Prelabel.Steps) != 3 || resNonAdj.Prelabel.Steps[2].PointsSourceStep == nil || *resNonAdj.Prelabel.Steps[2].PointsSourceStep != 0 {
		t.Fatalf("expected step 2 PointsSourceStep=0, got %+v", resNonAdj.Prelabel.Steps)
	}

	// 7. YOLOE-26 visual mode requires boxes unless inline exemplar_boxes are set.
	yoloeVisual := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "y", Type: NodeYOLOE26, Title: "YOLOE-26 Visual",
				Params: map[string]any{"prompt_mode": "visual"},
				Inputs: map[string]InputBinding{"image": ref("s", "image")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("y", "boxes")},
			},
		},
		Edges: []Edge{edge("e1", "s", HandleOut, "y"), edge("e2", "y", HandleOut, "e")},
	}
	resYoloe := ValidateGraph(yoloeVisual)
	if resYoloe.Valid || !hasIssueCode(resYoloe.Errors, "missing_required_input") {
		t.Fatalf("YOLOE-26 visual mode without boxes must fail validation, got valid=%v errors=%+v", resYoloe.Valid, resYoloe.Errors)
	}
}

func TestThreeBranchParallelMergeValidationAndDisabledSkip(t *testing.T) {
	specs := BuiltinTemplateSpecs()
	baseGraph := specs[0].Graph // builtin_industrial_autolabel_3branch_py

	// 1. Disabling ALL branches on result_merge must fail validation with merge_all_disabled.
	gAllOff := cloneGraphForTest(baseGraph)
	for i := range gAllOff.Nodes {
		if gAllOff.Nodes[i].Type == NodeResultMerge {
			gAllOff.Nodes[i].Params["enabled_inputs"] = map[string]any{
				"boxes_1": false,
				"boxes_2": false,
				"boxes_3": false,
			}
		}
	}
	resAllOff := ValidateGraph(gAllOff)
	if resAllOff.Valid || !hasIssueCode(resAllOff.Errors, "merge_all_disabled") {
		t.Fatalf("disabling all merge branches must fail with merge_all_disabled, got valid=%v errors=%+v", resAllOff.Valid, resAllOff.Errors)
	}

	// 2. Disabling mask branch (boxes_1=false) and enabling heat+vis marks BOTH py_sam_prompt AND sam3 disabled,
	//    while keeping shared py_prep and anomalib enabled.
	gNoMask := cloneGraphForTest(baseGraph)
	for i := range gNoMask.Nodes {
		if gNoMask.Nodes[i].Type == NodeResultMerge {
			gNoMask.Nodes[i].Params["strategy"] = "mask_intersection"
			gNoMask.Nodes[i].Params["enabled_inputs"] = map[string]any{
				"boxes_1": false,
				"boxes_2": true,
				"boxes_3": true,
			}
		}
	}
	resNoMask := ValidateGraph(gNoMask)
	if !resNoMask.Valid || !resNoMask.PrelabelCompatible {
		t.Fatalf("expected valid & prelabel compatible when mask branch disabled, errors=%+v reasons=%v", resNoMask.Errors, resNoMask.Prelabel.Reasons)
	}
	disabledKeys := map[string]bool{}
	for _, st := range resNoMask.Prelabel.Steps {
		if st.Disabled {
			disabledKeys[st.NodeKey] = true
		}
	}
	if !disabledKeys["py_sam_prompt"] || !disabledKeys["sam3_1"] || len(disabledKeys) != 2 {
		t.Fatalf("expected only py_sam_prompt and sam3_1 to be disabled, got %+v", disabledKeys)
	}

	// 3. Invalid result_merge strategy fails validation with merge_invalid_strategy.
	gBadStrat := cloneGraphForTest(baseGraph)
	for i := range gBadStrat.Nodes {
		if gBadStrat.Nodes[i].Type == NodeResultMerge {
			gBadStrat.Nodes[i].Params["strategy"] = "bogus_strategy"
		}
	}
	resBadStrat := ValidateGraph(gBadStrat)
	if resBadStrat.Valid || !hasIssueCode(resBadStrat.Errors, "merge_invalid_strategy") {
		t.Fatalf("invalid result_merge strategy must fail with merge_invalid_strategy, got valid=%v errors=%+v", resBadStrat.Valid, resBadStrat.Errors)
	}
}

func cloneGraphForTest(g Graph) Graph {
	out := Graph{
		Version: g.Version,
		Nodes:   make([]Node, len(g.Nodes)),
		Edges:   append([]Edge(nil), g.Edges...),
	}
	for i, n := range g.Nodes {
		cp := n
		cp.Params = make(map[string]any, len(n.Params))
		for k, v := range n.Params {
			cp.Params[k] = v
		}
		cp.Inputs = make(map[string]InputBinding, len(n.Inputs))
		for k, v := range n.Inputs {
			cp.Inputs[k] = v
		}
		cp.Outputs = append([]NodeOutputField(nil), n.Outputs...)
		out.Nodes[i] = cp
	}
	return out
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

func hasIssueCode(issues []ValidationIssue, code string) bool {
	for _, iss := range issues {
		if iss.Code == code {
			return true
		}
	}
	return false
}

func TestCompilePrelabelRespectsBindingModeAndDataflow(t *testing.T) {
	staleSvc := int64(99)
	staleNode := int64(88)
	stalePreset := int64(77)
	validNode := int64(5)
	validPreset := int64(3)

	// 1. Mode "auto" strips stale service/node/device/vlm preset_id; mode "node" normalizes device and populates default target.
	g := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{
				ID: "gd", Type: NodeGroundingDINO, Title: "GDINO",
				Inputs:  map[string]InputBinding{"image": ref("s", "image")},
				Binding: NodeBinding{Mode: "auto", ServiceID: &staleSvc, NodeID: &staleNode, Device: "cuda:3"},
			},
			{
				ID: "sam", Type: NodeSAM3, Title: "SAM3",
				Inputs:  map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("gd", "boxes")},
				Binding: NodeBinding{Mode: "node", ServiceID: &staleSvc, NodeID: &validNode, Device: "0"},
			},
			{
				ID: "vlm", Type: NodeVLM, Title: "VLM",
				Inputs:  map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("sam", "boxes")},
				Params:  map[string]any{"preset_id": float64(999), "votes": 1},
				Binding: NodeBinding{Mode: "auto", ServiceID: &staleSvc, NodeID: &staleNode, Device: "cuda:0", VLMPresetID: &stalePreset},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("vlm", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "gd"),
			edge("e2", "gd", HandleOut, "sam"),
			edge("e3", "sam", HandleOut, "vlm"),
			edge("e4", "vlm", HandleOut, "e"),
		},
	}
	res := ValidateGraph(g)
	if !res.Valid || !res.PrelabelCompatible {
		t.Fatalf("expected valid & compatible, got valid=%v errors=%+v reasons=%v", res.Valid, res.Errors, res.Prelabel.Reasons)
	}
	if len(res.Prelabel.Steps) != 3 {
		t.Fatalf("expected 3 steps, got %d", len(res.Prelabel.Steps))
	}
	st0, st1, st2 := res.Prelabel.Steps[0], res.Prelabel.Steps[1], res.Prelabel.Steps[2]
	if st0.ServiceID != nil || st0.NodeID != nil || st0.Device != "" {
		t.Errorf("auto mode step 0 leaked stale bindings: %+v", st0)
	}
	if st1.ServiceID != nil {
		t.Errorf("node mode step 1 leaked stale service_id: %+v", st1)
	}
	if st1.NodeID == nil || *st1.NodeID != validNode || st1.Device != "cuda:0" {
		t.Errorf("node mode step 1 expected node=%d device=cuda:0, got %+v", validNode, st1)
	}
	if res.Prelabel.DefaultTargetNode == nil || *res.Prelabel.DefaultTargetNode != validNode || res.Prelabel.DefaultDevice != "cuda:0" {
		t.Errorf("expected default target node=%d device=cuda:0, got %+v", validNode, res.Prelabel)
	}
	if _, hasPreset := st2.Params["preset_id"]; hasPreset {
		t.Errorf("vlm auto mode should strip stale preset_id, got %+v", st2.Params)
	}
	if st2.ServiceID != nil || st2.NodeID != nil || st2.Device != "" {
		t.Errorf("vlm step should never carry local compute bindings: %+v", st2)
	}

	// Switch VLM to vlm_preset mode -> should set preset_id cleanly without local bindings.
	g.Nodes[3].Binding = NodeBinding{Mode: "vlm_preset", ServiceID: &staleSvc, VLMPresetID: &validPreset}
	resPreset := ValidateGraph(g)
	if !resPreset.PrelabelCompatible || resPreset.Prelabel.Steps[2].Params["preset_id"] != validPreset {
		t.Errorf("expected vlm preset_id=%d, got %+v", validPreset, resPreset.Prelabel)
	}

	// 2. Step i > 0 reading boxes from Start instead of previous step must NOT be prelabel compatible.
	gCrossBox := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, true, false)},
			{ID: "gd", Type: NodeGroundingDINO, Title: "GDINO", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{
				ID: "sam", Type: NodeSAM3, Title: "SAM3",
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("s", "input_boxes")},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("sam", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "gd"),
			edge("e2", "gd", HandleOut, "sam"),
			edge("e3", "sam", HandleOut, "e"),
		},
	}
	resCross := ValidateGraph(gCrossBox)
	if !resCross.Valid {
		t.Fatalf("cross-box graph should be a valid DAG, errors=%+v", resCross.Errors)
	}
	if resCross.PrelabelCompatible {
		t.Fatalf("expected step i>0 referencing start.input_boxes to be incompatible with linear prelabel")
	}

	// 3. Step reading image from non-Start node (sam3.mask_overlay) must NOT be prelabel compatible.
	gNonStartImg := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{ID: "gd", Type: NodeGroundingDINO, Title: "GDINO", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{
				ID: "sam", Type: NodeSAM3, Title: "SAM3",
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("gd", "boxes")},
				Outputs: []NodeOutputField{
					{Key: "boxes", Label: "紧贴检测框", Type: PortBoxes, Enabled: true, Builtin: true},
					{Key: "masks", Label: "像素掩码", Type: PortMasks, Enabled: true, Builtin: true},
					{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: true, Builtin: true},
				},
			},
			{ID: "vlm", Type: NodeVLM, Title: "VLM", Inputs: map[string]InputBinding{"image": ref("sam", "mask_overlay"), "boxes": ref("sam", "boxes")}},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("vlm", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "gd"),
			edge("e2", "gd", HandleOut, "sam"),
			edge("e3", "sam", HandleOut, "vlm"),
			edge("e4", "vlm", HandleOut, "e"),
		},
	}
	resNonStartImg := ValidateGraph(gNonStartImg)
	if !resNonStartImg.Valid {
		t.Fatalf("non-start image graph should be a valid DAG, errors=%+v", resNonStartImg.Errors)
	}
	if resNonStartImg.PrelabelCompatible {
		t.Fatalf("expected non-start image binding to be incompatible with linear prelabel")
	}

	// 4. First step binding a custom Start PortBoxes output should set NeedsInputBoxes=true.
	customStartOutputs := startOutputs(false, false, false, false)
	customStartOutputs = append(customStartOutputs, NodeOutputField{
		Key: "roi_boxes", Label: "ROI 框", Type: PortBoxes, Enabled: true,
	})
	gCustomBoxes := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: customStartOutputs},
			{ID: "sam", Type: NodeSAM3, Title: "SAM3", Inputs: map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("s", "roi_boxes")}},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "final", Label: "Final", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final": ref("sam", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "sam"),
			edge("e2", "sam", HandleOut, "e"),
		},
	}
	resCustomBoxes := ValidateGraph(gCustomBoxes)
	if !resCustomBoxes.Valid || !resCustomBoxes.PrelabelCompatible || !resCustomBoxes.Prelabel.NeedsInputBoxes {
		t.Fatalf("expected custom Start boxes output to set NeedsInputBoxes=true, got %+v", resCustomBoxes)
	}
}

func TestValidateGraphEdgeCases(t *testing.T) {
	// 1. Invalid start.image type, invalid handles, static on non-primitive & End, incomplete optional ref,
	//    invalid device, invalid box_filter range, disabled End outputs.
	g := Graph{
		Version: 1,
		Nodes: []Node{
			{
				ID: "s", Type: NodeStart, Title: "Start",
				Outputs: []NodeOutputField{
					{Key: "image", Label: "图", Type: PortText, Enabled: true},
				},
			},
			{
				ID: "gd", Type: NodeGroundingDINO, Title: "GDINO",
				Inputs: map[string]InputBinding{
					"image":  {Mode: BindStatic, StaticValue: "not-an-image"},
					"prompt": {Mode: BindRef, SourceNodeID: "s", SourceOutput: ""}, // half-filled optional ref
				},
				Binding: NodeBinding{Mode: "node", Device: "tpu:0"},
			},
			{
				ID: "bf", Type: NodeBoxFilter, Title: "过滤",
				Inputs: map[string]InputBinding{"boxes": ref("gd", "boxes")},
				Params: map[string]any{"min_score": 0.9, "max_score": 0.2},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{
					{Key: "o1", Label: "O1", Type: PortText, Enabled: false},
				},
				Inputs: map[string]InputBinding{
					"o1": {Mode: BindStatic, StaticValue: "x"},
				},
			},
		},
		Edges: []Edge{
			{ID: "e1", Source: "s", SourceHandle: "true", Target: "gd", TargetHandle: "bad_in"},
			edge("e2", "gd", HandleOut, "bf"),
			edge("e3", "bf", HandleOut, "e"),
		},
	}
	res := ValidateGraph(g)
	for _, want := range []string{
		"start_invalid_image_type",
		"invalid_source_handle",
		"invalid_target_handle",
		"static_not_supported",
		"incomplete_input_binding",
		"invalid_device",
		"invalid_param_range",
	} {
		if !hasIssueCode(res.Errors, want) {
			t.Errorf("expected error code %q, got errors=%+v", want, res.Errors)
		}
	}
	if !hasIssueCode(res.Warnings, "end_no_outputs") {
		t.Errorf("expected end_no_outputs warning when all End outputs are disabled, got warnings=%+v", res.Warnings)
	}

	// 2. result_merge: half-filled ref should NOT count toward >=2 inputs; numeric slot order boxes_1, boxes_2, boxes_10.
	gMerge := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{ID: "a", Type: NodeGroundingDINO, Title: "A", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{
				ID: "m", Type: NodeResultMerge, Title: "Merge",
				Inputs: map[string]InputBinding{
					"boxes_1":  ref("a", "boxes"),
					"boxes_10": {Mode: BindRef, SourceNodeID: "a", SourceOutput: ""}, // incomplete
				},
			},
			{
				ID: "e", Type: NodeEnd, Title: "End",
				Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"out": ref("m", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "a"),
			edge("e2", "a", HandleOut, "m"),
			edge("e3", "m", HandleOut, "e"),
		},
	}
	resMerge := ValidateGraph(gMerge)
	if !hasIssueCode(resMerge.Errors, "incomplete_input_binding") {
		t.Errorf("expected incomplete_input_binding on result_merge, got %+v", resMerge.Errors)
	}
	if !hasIssueCode(resMerge.Errors, "merge_too_few_inputs") {
		t.Errorf("expected merge_too_few_inputs when 2nd binding is incomplete, got %+v", resMerge.Errors)
	}

	// 3. if_else: numeric JSON condition value works; invalid logic / type mismatch / non-numeric / empty value caught.
	startWithMeta := startOutputs(true, false, false, false)
	startWithMeta = append(startWithMeta, NodeOutputField{Key: "batch_id", Label: "批次", Type: PortText, Enabled: true})
	gIfOK := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startWithMeta},
			{
				ID: "dn", Type: NodeDINOv2, Title: "DINOv2",
				Inputs: map[string]InputBinding{
					"image":      ref("s", "image"),
					"ok_samples": ref("s", "ok_samples"),
				},
			},
			{
				ID: "c", Type: NodeIfElse, Title: "条件",
				Params: map[string]any{
					"logical_operator": "and",
					"conditions": []map[string]any{
						{"id": "c1", "source_node_id": "dn", "source_output": "max_score", "operator": "gt", "value": 0.5},
					},
				},
			},
			{ID: "e1", Type: NodeEnd, Title: "End1", Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}}, Inputs: map[string]InputBinding{"out": ref("dn", "boxes")}},
			{ID: "e2", Type: NodeEnd, Title: "End2", Outputs: []NodeOutputField{{Key: "out", Label: "Out", Type: PortBoxes, Enabled: true}}, Inputs: map[string]InputBinding{"out": ref("dn", "boxes")}},
		},
		Edges: []Edge{
			edge("x1", "s", HandleOut, "dn"),
			edge("x2", "dn", HandleOut, "c"),
			edge("x3", "c", HandleTrue, "e1"),
			edge("x4", "c", HandleFalse, "e2"),
		},
	}
	resIfOK := ValidateGraph(gIfOK)
	if !resIfOK.Valid {
		t.Fatalf("numeric JSON condition value should pass validation, errors=%+v", resIfOK.Errors)
	}

	gIfBad := gIfOK
	gIfBad.Nodes = append([]Node(nil), gIfOK.Nodes...)
	gIfBad.Nodes[2].Params = map[string]any{
		"logical_operator": "xor",
		"conditions": []map[string]any{
			{"id": "c1", "source_node_id": "s", "source_output": "batch_id", "operator": "gt", "value": "10"},
			{"id": "c2", "source_node_id": "dn", "source_output": "max_score", "operator": "gte", "value": "not-a-num"},
			{"id": "c3", "source_node_id": "s", "source_output": "batch_id", "operator": "eq", "value": ""},
		},
	}
	resIfBad := ValidateGraph(gIfBad)
	for _, want := range []string{"ifelse_invalid_logic", "ifelse_type_mismatch", "ifelse_invalid_value", "ifelse_empty_value"} {
		if !hasIssueCode(resIfBad.Errors, want) {
			t.Errorf("expected if_else error %q, got %+v", want, resIfBad.Errors)
		}
	}

	// 4. Duplicate node IDs do not crash or emit redundant duplicate errors.
	gDup := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "Start", Outputs: startOutputs(false, false, false, false)},
			{ID: "gd", Type: NodeGroundingDINO, Title: "GD1", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{ID: "gd", Type: NodeGroundingDINO, Title: "GD2", Inputs: map[string]InputBinding{"image": ref("s", "image")}},
			{ID: "e", Type: NodeEnd, Title: "End", Outputs: []NodeOutputField{{Key: "o", Label: "O", Type: PortBoxes, Enabled: true}}, Inputs: map[string]InputBinding{"o": ref("gd", "boxes")}},
		},
		Edges: []Edge{edge("x1", "s", HandleOut, "gd"), edge("x2", "gd", HandleOut, "e")},
	}
	resDup := ValidateGraph(gDup)
	if !hasIssueCode(resDup.Errors, "duplicate_node_id") {
		t.Errorf("expected duplicate_node_id error, got %+v", resDup.Errors)
	}
}

func TestNodeCatalogReturnsDeepCopy(t *testing.T) {
	svc := NewService(Options{})
	cat1 := svc.NodeCatalog()
	cat1.Nodes[0].DefaultParams["mutated"] = true
	if len(cat1.Nodes[0].Outputs) > 0 {
		cat1.Nodes[0].Outputs[0].Label = "MUTATED"
	}

	cat2 := svc.NodeCatalog()
	if _, exists := cat2.Nodes[0].DefaultParams["mutated"]; exists {
		t.Fatalf("NodeCatalog leaked DefaultParams mutation across calls")
	}
	if len(cat2.Nodes[0].Outputs) > 0 && cat2.Nodes[0].Outputs[0].Label == "MUTATED" {
		t.Fatalf("NodeCatalog leaked Outputs mutation across calls")
	}
}

func TestServiceValidationAndLongCloneName(t *testing.T) {
	db := dbtest.New(t)
	svc := NewService(Options{DB: db.Pool})
	ctx := context.Background()
	if err := svc.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Invalid category must be rejected instead of silently overwritten.
	spec := BuiltinTemplateSpecs()[0]
	if _, err := svc.CreateTemplate(ctx, CreateTemplateInput{
		Name:     "非法分类模板",
		Category: "not_a_category",
		Graph:    spec.Graph,
	}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for invalid category on create, got %v", err)
	}

	// Invalid format / version on ImportTemplate must be rejected.
	if _, err := svc.ImportTemplate(ctx, ImportTemplateInput{
		Format:  "some.other.format",
		Version: 1,
		Name:    "错误格式",
		Graph:   spec.Graph,
	}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for invalid import format, got %v", err)
	}
	if _, err := svc.ImportTemplate(ctx, ImportTemplateInput{
		Format:  exportFormatID,
		Version: 99,
		Name:    "错误版本",
		Graph:   spec.Graph,
	}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for unsupported import version, got %v", err)
	}

	// Valid import with format & version succeeds.
	longName := strings.Repeat("长", maxTemplateNameRunes)
	created, err := svc.ImportTemplate(ctx, ImportTemplateInput{
		Format:   exportFormatID,
		Version:  exportFormatVersion,
		Name:     longName,
		Category: "local",
		Graph:    spec.Graph,
	})
	if err != nil {
		t.Fatalf("ImportTemplate valid: %v", err)
	}

	// Cloning a max-length template name keeps the "（副本）" suffix and stays <= maxTemplateNameRunes.
	cloned, err := svc.CloneTemplate(ctx, created.ID, CloneTemplateInput{})
	if err != nil {
		t.Fatalf("CloneTemplate long name: %v", err)
	}
	if !strings.HasSuffix(cloned.Name, "（副本）") {
		t.Errorf("expected cloned long name to retain copy suffix, got %q", cloned.Name)
	}
	if utf8.RuneCountInString(cloned.Name) > maxTemplateNameRunes {
		t.Errorf("cloned name exceeded maxTemplateNameRunes: %d", utf8.RuneCountInString(cloned.Name))
	}

	// Case-insensitive "ALL" category filter works.
	allList, err := svc.ListTemplates(ctx, ListTemplatesQuery{Category: "ALL"})
	if err != nil {
		t.Fatalf("ListTemplates ALL: %v", err)
	}
	if len(allList) < len(BuiltinTemplateSpecs())+2 {
		t.Errorf("expected ListTemplates(ALL) to include builtins + created + cloned, got %d", len(allList))
	}
}

func TestOpenCVNodeValidationAndPrelabelCompilation(t *testing.T) {
	cvSpec, ok := FindNodeSpec(NodeOpenCV)
	if !ok {
		t.Fatal("missing opencv node spec in NodeCatalog")
	}
	if !cvSpec.IsPrelabelModel || !cvSpec.IsLocalModel {
		t.Fatalf("expected opencv to be local prelabel model, got %+v", cvSpec)
	}

	// 1. OpenCV(image + ok_samples) -> Anomalib -> SAM 3 -> VLM(start.image) compiles cleanly!
	cvOutputs := []NodeOutputField{
		{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: true, Builtin: true},
		{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: true, Builtin: true},
		{Key: "boxes", Label: "输出检测框", Type: PortBoxes, Enabled: true, Builtin: true},
		{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
		{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
		{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
		{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
		{Key: "blur_var", Label: "清晰度", Type: PortNumber, Enabled: true, Builtin: false},
	}
	g := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "开始", Outputs: startOutputs(true, true, false, false)},
			{
				ID:      "cv",
				Type:    NodeOpenCV,
				Title:   "ROI预处理",
				Params:  map[string]any{"code": "def run(inputs, params, ctx):\n    return {'image': inputs['image']}\n", "timeout_seconds": 20},
				Inputs:  map[string]InputBinding{"image": ref("s", "image"), "ok_samples": ref("s", "ok_samples"), "prompt": {Mode: BindStatic, StaticValue: "roi"}},
				Outputs: cvOutputs,
			},
			{
				ID:     "anom",
				Type:   NodeAnomalib,
				Title:  "Anomalib",
				Params: map[string]any{"algorithm": "patchcore"},
				Inputs: map[string]InputBinding{"image": ref("cv", "image"), "ok_samples": ref("cv", "ok_samples")},
				Outputs: []NodeOutputField{
					{Key: "boxes", Label: "框", Type: PortBoxes, Enabled: true, Builtin: true},
					{Key: "heatmap", Label: "热图", Type: PortHeatmap, Enabled: true, Builtin: true},
				},
			},
			{
				ID:     "vlm",
				Type:   NodeVLM,
				Title:  "VLM审核",
				Params: map[string]any{"mode": "review"},
				Inputs: map[string]InputBinding{"image": ref("s", "image"), "boxes": ref("anom", "boxes"), "ok_reference": ref("s", "ok_reference")},
				Outputs: []NodeOutputField{
					{Key: "boxes", Label: "框", Type: PortBoxes, Enabled: true, Builtin: true},
					{Key: "verdicts", Label: "结论", Type: PortVerdict, Enabled: true, Builtin: true},
				},
			},
			{
				ID:      "e",
				Type:    NodeEnd,
				Title:   "结束",
				Outputs: []NodeOutputField{{Key: "final_boxes", Label: "最终框", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"final_boxes": ref("vlm", "boxes")},
			},
		},
		Edges: []Edge{
			edge("e1", "s", HandleOut, "cv"),
			edge("e2", "cv", HandleOut, "anom"),
			edge("e3", "anom", HandleOut, "vlm"),
			edge("e4", "vlm", HandleOut, "e"),
		},
	}
	res := ValidateGraph(g)
	if !res.Valid || !res.PrelabelCompatible {
		t.Fatalf("expected OpenCV+Anomalib+VLM graph valid & compatible, got valid=%v errors=%+v reasons=%v", res.Valid, res.Errors, res.Prelabel.Reasons)
	}
	if len(res.Prelabel.Steps) != 3 {
		t.Fatalf("expected 3 compiled steps, got %d", len(res.Prelabel.Steps))
	}
	if !res.Prelabel.Steps[0].ProcessOKSamples {
		t.Fatal("expected OpenCV step 0 to have ProcessOKSamples=true")
	}
	if res.Prelabel.Steps[0].Params["prompt"] != "roi" {
		t.Fatalf("expected static prompt folded into OpenCV params, got %+v", res.Prelabel.Steps[0].Params)
	}
	if res.Prelabel.Steps[1].ImageSourceStep == nil || *res.Prelabel.Steps[1].ImageSourceStep != 0 {
		t.Fatalf("expected Anomalib step 1 ImageSourceStep=0, got %v", res.Prelabel.Steps[1].ImageSourceStep)
	}
	if res.Prelabel.Steps[1].OKSamplesSourceStep == nil || *res.Prelabel.Steps[1].OKSamplesSourceStep != 0 {
		t.Fatalf("expected Anomalib step 1 OKSamplesSourceStep=0, got %v", res.Prelabel.Steps[1].OKSamplesSourceStep)
	}
	if res.Prelabel.Steps[2].ImageSourceStep != nil {
		t.Fatalf("expected VLM step 2 bound to start.image to have nil ImageSourceStep, got %v", *res.Prelabel.Steps[2].ImageSourceStep)
	}
	if !res.Prelabel.NeedsOKSamples || !res.Prelabel.ProducesHeatmaps || !res.Prelabel.UsesVLM {
		t.Fatalf("unexpected prelabel flags: %+v", res.Prelabel)
	}

	// 2. Empty code, invalid timeout, and service binding are caught by ValidateGraph.
	bad := g
	bad.Nodes = append([]Node(nil), g.Nodes...)
	bad.Nodes[1].Params = map[string]any{"code": "   ", "timeout_seconds": 300}
	bad.Nodes[1].Binding = NodeBinding{Mode: "service"}
	badRes := ValidateGraph(bad)
	if badRes.Valid {
		t.Fatal("expected invalid OpenCV params/binding to fail validation")
	}
	if !hasIssueCode(badRes.Errors, "opencv_empty_code") || !hasIssueCode(badRes.Errors, "invalid_param_range") || !hasIssueCode(badRes.Errors, "opencv_service_not_supported") {
		t.Fatalf("expected opencv_empty_code + invalid_param_range + opencv_service_not_supported, got %+v", badRes.Errors)
	}

	// 3. Custom OpenCV scalar output wired into if_else validates cleanly (DAG mode).
	dag := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "开始", Outputs: startOutputs(false, false, false, false)},
			{
				ID:      "cv",
				Type:    NodeOpenCV,
				Title:   "清晰度筛选",
				Params:  map[string]any{"code": "def run(i,p,c): return {'blur_var': 120.5}"},
				Inputs:  map[string]InputBinding{"image": ref("s", "image")},
				Outputs: cvOutputs,
			},
			{
				ID:    "cond",
				Type:  NodeIfElse,
				Title: "清晰度判定",
				Params: map[string]any{
					"logical_operator": "and",
					"conditions": []map[string]any{{
						"id":             "c1",
						"source_node_id": "cv",
						"source_output":  "blur_var",
						"operator":       "gte",
						"value":          "100",
					}},
				},
			},
			{
				ID:      "e1",
				Type:    NodeEnd,
				Title:   "放行",
				Outputs: []NodeOutputField{{Key: "boxes", Label: "框", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"boxes": ref("cv", "boxes")},
			},
			{
				ID:      "e2",
				Type:    NodeEnd,
				Title:   "复检",
				Outputs: []NodeOutputField{{Key: "score", Label: "清晰度", Type: PortNumber, Enabled: true}},
				Inputs:  map[string]InputBinding{"score": ref("cv", "blur_var")},
			},
		},
		Edges: []Edge{
			edge("ed1", "s", HandleOut, "cv"),
			edge("ed2", "cv", HandleOut, "cond"),
			edge("ed3", "cond", HandleTrue, "e1"),
			edge("ed4", "cond", HandleFalse, "e2"),
		},
	}
	dagRes := ValidateGraph(dag)
	if !dagRes.Valid || len(dagRes.Warnings) > 0 {
		t.Fatalf("expected OpenCV custom scalar -> if_else DAG to be valid without warnings, got errors=%+v warnings=%+v", dagRes.Errors, dagRes.Warnings)
	}

	// 4. OpenCV referencing Start.ok_reference marks Prelabel.NeedsOKSamples=true so job creation collects OK ref images.
	refOnly := Graph{
		Version: 1,
		Nodes: []Node{
			{ID: "s", Type: NodeStart, Title: "开始", Outputs: startOutputs(false, true, false, false)},
			{
				ID:      "cv",
				Type:    NodeOpenCV,
				Title:   "参考图差分",
				Params:  map[string]any{"code": "def run(i,p,c): return {'boxes': []}"},
				Inputs:  map[string]InputBinding{"image": ref("s", "image"), "ok_reference": ref("s", "ok_reference")},
				Outputs: cvOutputs,
			},
			{
				ID:      "e",
				Type:    NodeEnd,
				Title:   "结束",
				Outputs: []NodeOutputField{{Key: "boxes", Label: "框", Type: PortBoxes, Enabled: true}},
				Inputs:  map[string]InputBinding{"boxes": ref("cv", "boxes")},
			},
		},
		Edges: []Edge{
			edge("er1", "s", HandleOut, "cv"),
			edge("er2", "cv", HandleOut, "e"),
		},
	}
	refRes := ValidateGraph(refOnly)
	if !refRes.Valid || !refRes.PrelabelCompatible || !refRes.Prelabel.NeedsOKSamples {
		t.Fatalf("expected OpenCV ok_reference graph to compile with NeedsOKSamples=true, got valid=%v compat=%v needsOK=%v reasons=%v",
			refRes.Valid, refRes.PrelabelCompatible, refRes.Prelabel.NeedsOKSamples, refRes.Prelabel.Reasons)
	}
}

func estimateCanvasNodeHeightForTest(n Node) float64 {
	const (
		cardWidth      = 276.0
		innerContentW  = cardWidth - 24.0
		pillRowGap     = 4.0
		sectionGap     = 8.0
		baseCardChrome = 82.0 // 2px border + 52px header + 20px body padding + 8px buffer
	)

	enabledOutputs := make([]NodeOutputField, 0, len(n.Outputs))
	for _, o := range n.Outputs {
		if o.Enabled {
			enabledOutputs = append(enabledOutputs, o)
		}
	}

	inputChips := 0
	switch n.Type {
	case NodeEnd:
		inputChips = len(enabledOutputs)
	case NodeResultMerge:
		for k := range n.Inputs {
			if strings.HasPrefix(k, "boxes_") {
				inputChips++
			}
		}
	case NodeStart, NodeIfElse:
		inputChips = 0
	default:
		if spec, ok := FindNodeSpec(n.Type); ok {
			for _, inp := range spec.Inputs {
				b := n.Inputs[inp.Key]
				hasRef := b.Mode == BindRef && b.SourceNodeID != "" && b.SourceOutput != ""
				hasStatic := b.Mode == BindStatic && !isEmptyStatic(b.StaticValue)
				if inp.Required || hasRef || hasStatic {
					inputChips++
				}
			}
		}
	}

	sections := make([]float64, 0, 4)
	if n.Type == NodeIfElse {
		sections = append(sections, 48)
	}
	if n.Type == NodeResultMerge {
		sections = append(sections, 28)
	}
	if inputChips > 0 {
		sections = append(sections, 16+float64(inputChips)*30)
	}
	if n.Type != NodeEnd {
		rows := 1
		curW := 0.0
		for _, o := range enabledOutputs {
			label := o.Label
			if label == "" {
				label = o.Key
			}
			textW := 0.0
			for _, r := range label {
				if r > 127 {
					textW += 10.5
				} else {
					textW += 6.0
				}
			}
			pillW := textW + 24.0
			if pillW > innerContentW {
				pillW = innerContentW
			}
			if curW > 0 && curW+pillRowGap+pillW > innerContentW {
				rows++
				curW = pillW
			} else if curW == 0 {
				curW = pillW
			} else {
				curW += pillRowGap + pillW
			}
		}
		sections = append(sections, 16+float64(rows)*26)
	}

	body := 0.0
	for i, h := range sections {
		body += h
		if i > 0 {
			body += sectionGap
		}
	}
	return baseCardChrome + body
}

func TestBuiltinTemplatesHaveNonOverlappingCanvasLayout(t *testing.T) {
	const (
		cardWidth     = 276.0
		minHorizGap   = 100.0
		minVertGap    = 56.0
		minEdgeHorizX = 100.0
	)

	for _, spec := range BuiltinTemplateSpecs() {
		g := NormalizeGraph(spec.Graph)
		byID := make(map[string]Node, len(g.Nodes))
		heights := make(map[string]float64, len(g.Nodes))
		for _, n := range g.Nodes {
			byID[n.ID] = n
			heights[n.ID] = estimateCanvasNodeHeightForTest(n)
		}

		for i := 0; i < len(g.Nodes); i++ {
			a := g.Nodes[i]
			hA := heights[a.ID]
			for j := i + 1; j < len(g.Nodes); j++ {
				b := g.Nodes[j]
				hB := heights[b.ID]
				horizSeparated := a.Position.X+cardWidth+minHorizGap <= b.Position.X ||
					b.Position.X+cardWidth+minHorizGap <= a.Position.X
				vertSeparated := a.Position.Y+hA+minVertGap <= b.Position.Y ||
					b.Position.Y+hB+minVertGap <= a.Position.Y
				if !horizSeparated && !vertSeparated {
					t.Errorf(
						"built-in template %q has overlapping/crowded nodes %q (x=%.0f..%.0f, y=%.0f..%.0f) and %q (x=%.0f..%.0f, y=%.0f..%.0f)",
						spec.Key,
						a.ID, a.Position.X, a.Position.X+cardWidth, a.Position.Y, a.Position.Y+hA,
						b.ID, b.Position.X, b.Position.X+cardWidth, b.Position.Y, b.Position.Y+hB,
					)
				}
			}
		}

		for _, e := range g.Edges {
			src, okS := byID[e.Source]
			dst, okD := byID[e.Target]
			if !okS || !okD {
				continue
			}
			gapX := dst.Position.X - (src.Position.X + cardWidth)
			if gapX < minEdgeHorizX {
				t.Errorf(
					"built-in template %q edge %q (%s -> %s) has horizontal card gap %.0fpx < %.0fpx",
					spec.Key, e.ID, src.ID, dst.ID, gapX, minEdgeHorizX,
				)
			}
		}
	}
}
