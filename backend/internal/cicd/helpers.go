package cicd

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

// NormalizeDeviceForPrelabel converts user device specs ("0", "cuda:2", "0,1", "cpu")
// into prelabel's canonical single-device format ("cuda:0", "cuda:2", "cpu", or "").
func NormalizeDeviceForPrelabel(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return ""
	}
	if s == "cpu" {
		return "cpu"
	}
	// If multi-GPU like "0,2", use the first GPU for single-GPU prelabel steps.
	if idx := strings.IndexByte(s, ','); idx >= 0 {
		s = strings.TrimSpace(s[:idx])
	}
	if norm, ok := pipeline.NormalizeDeviceSpecifier(s); ok {
		return norm
	}
	return ""
}

// NormalizeDeviceForEvaluation converts user device specs ("cuda:0", "0", "0,2",
// "cpu", "mps") into a single-device spec suitable for Ultralytics predict/eval.
func NormalizeDeviceForEvaluation(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return ""
	}
	if s == "cpu" || s == "mps" {
		return s
	}
	return NormalizeDeviceForPrelabel(s)
}

// NormalizeDeviceForTrainer converts user device specs ("cuda:0", "0", "0,2", "cpu")
// into Ultralytics YOLO device format ("0", "0,2", "cpu", or "").
func NormalizeDeviceForTrainer(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return ""
	}
	if s == "cpu" || s == "mps" {
		return s
	}
	parts := strings.Split(s, ",")
	cleaned := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		p = strings.TrimPrefix(p, "cuda:")
		if p == "" {
			continue
		}
		if n, err := strconv.Atoi(p); err == nil && n >= 0 {
			cleaned = append(cleaned, strconv.Itoa(n))
		}
	}
	return strings.Join(cleaned, ",")
}

// ExtractYOLONodeIDs finds all YOLO model repository node IDs inside g.
func ExtractYOLONodeIDs(g pipeline.Graph) []string {
	out := make([]string, 0, 2)
	for _, n := range g.Nodes {
		if n.Type == pipeline.NodeYOLO && strings.TrimSpace(n.ID) != "" {
			out = append(out, strings.TrimSpace(n.ID))
		}
	}
	return out
}

// SwapYOLOModelInGraph clones g and binds modelID onto every YOLO node listed
// in yoloNodeIDs (or all YOLO nodes if yoloNodeIDs is empty), returning the
// updated graph and the swapped node IDs.
func SwapYOLOModelInGraph(g pipeline.Graph, yoloNodeIDs []string, modelID int64, modelName string) (pipeline.Graph, []string, error) {
	if modelID <= 0 {
		return pipeline.Graph{}, nil, newError(ErrInvalid, "请指定有效的初始/当前 YOLO 模型")
	}
	norm := pipeline.NormalizeGraph(g)
	targetSet := map[string]bool{}
	for _, id := range yoloNodeIDs {
		if clean := strings.TrimSpace(id); clean != "" {
			targetSet[clean] = true
		}
	}
	swapped := []string{}
	for i := range norm.Nodes {
		n := &norm.Nodes[i]
		if n.Type != pipeline.NodeYOLO {
			continue
		}
		if len(targetSet) > 0 && !targetSet[n.ID] {
			continue
		}
		if n.Params == nil {
			n.Params = map[string]any{}
		}
		n.Params["model_id"] = modelID
		mid := modelID
		n.Binding.Mode = "warehouse_model"
		n.Binding.WarehouseModelID = &mid
		if strings.TrimSpace(modelName) != "" {
			n.Binding.WarehouseModelName = strings.TrimSpace(modelName)
		}
		swapped = append(swapped, n.ID)
	}
	if len(swapped) == 0 {
		return pipeline.Graph{}, nil, newError(ErrInvalid, "所选 AI 流水线模板不包含可迭代替换权重的 YOLO 节点")
	}
	return norm, swapped, nil
}

// BoxIoU computes intersection-over-union between two VOC AnnotationObjects.
func BoxIoU(a, b dataset.AnnotationObject) float64 {
	ix1 := max(a.Xmin, b.Xmin)
	iy1 := max(a.Ymin, b.Ymin)
	ix2 := min(a.Xmax, b.Xmax)
	iy2 := min(a.Ymax, b.Ymax)
	iw := ix2 - ix1
	ih := iy2 - iy1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := float64(iw * ih)
	areaA := float64(max(0, a.Xmax-a.Xmin) * max(0, a.Ymax-a.Ymin))
	areaB := float64(max(0, b.Xmax-b.Xmin) * max(0, b.Ymax-b.Ymin))
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// MergeBoxesIoU merges freshly verified incoming boxes onto existing prev boxes
// for the same image:
//   - Existing boxes with IoU >= iouThr against any incoming box are superseded
//     by the newer incoming box (preventing duplicates when re-scanning);
//   - Existing boxes with IoU < iouThr are preserved (preventing loss of prior
//     ground-truth or earlier-round mined defects).
func MergeBoxesIoU(prev, incoming []dataset.AnnotationObject, iouThr float64) []dataset.AnnotationObject {
	if iouThr <= 0 || iouThr > 1 {
		iouThr = 0.50
	}
	if len(prev) == 0 {
		out := make([]dataset.AnnotationObject, len(incoming))
		copy(out, incoming)
		return out
	}
	if len(incoming) == 0 {
		out := make([]dataset.AnnotationObject, len(prev))
		copy(out, prev)
		return out
	}

	out := make([]dataset.AnnotationObject, 0, len(prev)+len(incoming))
	for _, oldBox := range prev {
		replaced := false
		for _, newBox := range incoming {
			if BoxIoU(oldBox, newBox) >= iouThr {
				replaced = true
				break
			}
		}
		if !replaced {
			out = append(out, oldBox)
		}
	}
	out = append(out, incoming...)
	return out
}

// HasNovelBoxes reports whether incoming adds at least one box that either does
// not overlap any box in prev (>= iouThr) or upgrades its label.
func HasNovelBoxes(prev, incoming []dataset.AnnotationObject, iouThr float64) bool {
	if len(incoming) == 0 {
		return false
	}
	if iouThr <= 0 || iouThr > 1 {
		iouThr = 0.50
	}
	for _, nb := range incoming {
		matchedSame := false
		for _, pb := range prev {
			if BoxIoU(pb, nb) >= iouThr && pb.Name == nb.Name {
				matchedSame = true
				break
			}
		}
		if !matchedSame {
			return true
		}
	}
	return false
}

// BuildCumulativeSources merges optional baseline pool sources with cumulative
// CI/CD review version stacks across miningDatasetIDs. Newer CI/CD versions are
// prepended before any baseline versions so newer mined annotations take
// precedence image-by-image while preserving every baseline dataset & version.
func BuildCumulativeSources(
	baseline []dataversion.SourceInput,
	miningDatasetIDs []int64,
	roundVersionsByDataset map[int64][]int64, // per dataset, newest version ID first
	defaultScope string,
) []dataversion.SourceInput {
	if defaultScope == "" {
		defaultScope = dataversion.ScopeAnnotated
	}
	idxByDataset := make(map[int64]int, len(baseline)+len(miningDatasetIDs))
	out := make([]dataversion.SourceInput, 0, len(baseline)+len(miningDatasetIDs))

	for _, src := range baseline {
		if src.DatasetID <= 0 {
			continue
		}
		cp := dataversion.SourceInput{
			DatasetID:   src.DatasetID,
			IncludeBase: src.IncludeBase,
			VersionIDs:  slices.Clone(src.VersionIDs),
			Scope:       src.Scope,
		}
		if cp.Scope == "" {
			cp.Scope = defaultScope
		}
		if pos, exists := idxByDataset[cp.DatasetID]; exists {
			existing := &out[pos]
			existing.IncludeBase = existing.IncludeBase || cp.IncludeBase
			for _, vid := range cp.VersionIDs {
				if !slices.Contains(existing.VersionIDs, vid) {
					existing.VersionIDs = append(existing.VersionIDs, vid)
				}
			}
		} else {
			idxByDataset[cp.DatasetID] = len(out)
			out = append(out, cp)
		}
	}

	for _, did := range miningDatasetIDs {
		newVers := roundVersionsByDataset[did]
		if len(newVers) == 0 {
			continue
		}
		if pos, exists := idxByDataset[did]; exists {
			existing := &out[pos]
			mergedVers := make([]int64, 0, len(newVers)+len(existing.VersionIDs))
			for _, vid := range newVers {
				if vid > 0 && !slices.Contains(mergedVers, vid) {
					mergedVers = append(mergedVers, vid)
				}
			}
			for _, vid := range existing.VersionIDs {
				if vid > 0 && !slices.Contains(mergedVers, vid) {
					mergedVers = append(mergedVers, vid)
				}
			}
			existing.VersionIDs = mergedVers
		} else {
			vers := make([]int64, 0, len(newVers))
			for _, vid := range newVers {
				if vid > 0 && !slices.Contains(vers, vid) {
					vers = append(vers, vid)
				}
			}
			if len(vers) > 0 {
				idxByDataset[did] = len(out)
				out = append(out, dataversion.SourceInput{
					DatasetID:   did,
					IncludeBase: false, // Mining-only dataset: take only CI/CD review versions (needs_sample).
					VersionIDs:  vers,
					Scope:       dataversion.ScopeAnnotated,
				})
			}
		}
	}
	return out
}

// ExtractVLMObjectContextFromGraph extracts the domain object_context configured
// on VLM nodes in an AI pipeline template graph so CI/CD second-pass VLM
// classification and class-profile summarization automatically inherit domain
// troubleshooting context when vlm_relabel_config.object_context is left empty.
func ExtractVLMObjectContextFromGraph(g pipeline.Graph) string {
	best := ""
	bestRank := -1
	for _, n := range g.Nodes {
		if n.Type != pipeline.NodeVLM || n.Params == nil {
			continue
		}
		raw, ok := n.Params["object_context"]
		if !ok || raw == nil {
			continue
		}
		ctxStr := strings.TrimSpace(fmt.Sprint(raw))
		if ctxStr == "" {
			continue
		}
		// Prefer leak-mining / bucket C VLM context when multiple VLM nodes exist,
		// then longer/richer context descriptions deterministically.
		rank := 1
		idLow := strings.ToLower(strings.TrimSpace(n.ID))
		if strings.Contains(idLow, "vlm_c") {
			rank = 3
		} else if strings.Contains(idLow, "vlm_b") {
			rank = 2
		}
		if rank > bestRank || (rank == bestRank && len(ctxStr) > len(best)) {
			best = ctxStr
			bestRank = rank
		}
	}
	return best
}

// BoxContainmentIoA computes intersection-over-smaller-area (IoA) between two
// VOC boxes so tightly nested duplicate boxes can be suppressed reliably.
func BoxContainmentIoA(a, b dataset.AnnotationObject) float64 {
	ix1 := max(a.Xmin, b.Xmin)
	iy1 := max(a.Ymin, b.Ymin)
	ix2 := min(a.Xmax, b.Xmax)
	iy2 := min(a.Ymax, b.Ymax)
	iw := ix2 - ix1
	ih := iy2 - iy1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	areaA := float64(max(0, a.Xmax-a.Xmin) * max(0, a.Ymax-a.Ymin))
	areaB := float64(max(0, b.Xmax-b.Xmin) * max(0, b.Ymax-b.Ymin))
	minArea := math.Min(areaA, areaB)
	if minArea <= 0 {
		return 0
	}
	return float64(iw*ih) / minArea
}

// ScoredVOCBox pairs a VOC annotation object with a priority score used during
// intra-image deduplication and fragment clustering.
type ScoredVOCBox struct {
	Obj   dataset.AnnotationObject
	Score float64
}

// VOCSanitizeOptions controls CI/CD ingest-time intra-image box cleaning.
type VOCSanitizeOptions struct {
	IoUThreshold     float64                             // default 0.50 (both same-class and cross-class)
	ContainThreshold float64                             // default 0.80 (nested box suppression)
	MinBoxSidePx     int                                 // default 4
	MinBoxAreaPx     int                                 // default 16
	ClusterGapPx     int                                 // >0 merges adjacent same-class fragments within edge gap
	ClassScaleBounds map[string]prelabel.ClassScaleStats // optional baseline scale stats
	MinScaleRatio    float64                             // default 0.15 of baseline P10 area when ClassScaleBounds set
}

// SanitizeAndDeduplicateVOCBoxes cleans single-image candidate boxes before
// committing a CI/CD dataset review version:
//  1. Drops degenerate/tiny noise boxes (< MinBoxSidePx or < MinBoxAreaPx) and
//     extreme micro-fragment outliers far below baseline human annotation scale;
//  2. Optionally clusters adjacent same-class fragmented sub-boxes within
//     ClusterGapPx into a single unified envelope;
//  3. Enforces intra-image same-class and cross-class NMS (IoU >= IoUThreshold)
//     and high-containment suppression (IoA >= ContainThreshold) keeping higher
//     priority boxes.
func SanitizeAndDeduplicateVOCBoxes(
	boxes []ScoredVOCBox,
	opts VOCSanitizeOptions,
) (kept []dataset.AnnotationObject, droppedTiny int, dedupDropped int, mergedFragments int) {
	if len(boxes) == 0 {
		return nil, 0, 0, 0
	}
	iouThr := opts.IoUThreshold
	if iouThr <= 0 || iouThr > 1 {
		iouThr = 0.50
	}
	containThr := opts.ContainThreshold
	if containThr <= 0 || containThr > 1 {
		containThr = 0.80
	}
	minSide := opts.MinBoxSidePx
	if minSide <= 0 {
		minSide = 4
	}
	minArea := opts.MinBoxAreaPx
	if minArea <= 0 {
		minArea = 16
	}
	minScaleRatio := opts.MinScaleRatio
	if minScaleRatio <= 0 {
		minScaleRatio = 0.15
	}

	// 1. Filter invalid, degenerate tiny, and extreme micro-fragment boxes.
	filtered := make([]ScoredVOCBox, 0, len(boxes))
	for _, sb := range boxes {
		o := sb.Obj
		o.Name = strings.TrimSpace(o.Name)
		if o.Name == "" || o.Xmax <= o.Xmin || o.Ymax <= o.Ymin {
			droppedTiny++
			continue
		}
		w := o.Xmax - o.Xmin
		h := o.Ymax - o.Ymin
		area := w * h
		if w < minSide || h < minSide || area < minArea {
			droppedTiny++
			continue
		}
		if st, ok := opts.ClassScaleBounds[o.Name]; ok && st.Count >= 5 && st.P10Area > 0 && st.P10MinSide > 0 {
			areaFloor := math.Max(float64(minArea), st.P10Area*minScaleRatio)
			sideFloor := math.Max(float64(minSide*2), st.P10MinSide*0.35)
			if float64(area) < areaFloor && float64(max(w, h)) < sideFloor {
				droppedTiny++
				continue
			}
		}
		sb.Obj = o
		filtered = append(filtered, sb)
	}
	if len(filtered) == 0 {
		return nil, droppedTiny, 0, 0
	}

	dedupPass := func(in []ScoredVOCBox) ([]ScoredVOCBox, int) {
		if len(in) <= 1 {
			return in, 0
		}
		ranked := slices.Clone(in)
		slices.SortStableFunc(ranked, func(a, b ScoredVOCBox) int {
			if a.Score != b.Score {
				if a.Score > b.Score {
					return -1
				}
				return 1
			}
			areaA := (a.Obj.Xmax - a.Obj.Xmin) * (a.Obj.Ymax - a.Obj.Ymin)
			areaB := (b.Obj.Xmax - b.Obj.Xmin) * (b.Obj.Ymax - b.Obj.Ymin)
			if areaA != areaB {
				if areaA > areaB {
					return -1
				}
				return 1
			}
			return strings.Compare(a.Obj.Name, b.Obj.Name)
		})
		out := make([]ScoredVOCBox, 0, len(ranked))
		dropped := 0
		for _, cand := range ranked {
			suppressed := false
			for _, prev := range out {
				if BoxIoU(cand.Obj, prev.Obj) >= iouThr || BoxContainmentIoA(cand.Obj, prev.Obj) >= containThr {
					suppressed = true
					dropped++
					break
				}
			}
			if !suppressed {
				out = append(out, cand)
			}
		}
		return out, dropped
	}

	// 2. Enforce intra-image same-class & cross-class IoU + IoA containment deduplication
	// BEFORE fragment clustering so sloppy low-score duplicates cannot expand tight high-score boxes.
	filtered, dd1 := dedupPass(filtered)
	dedupDropped += dd1

	// 3. Optional adjacent same-class fragment clustering (connected components) on surviving disjoint boxes.
	if opts.ClusterGapPx > 0 && len(filtered) > 1 {
		n := len(filtered)
		parent := make([]int, n)
		for i := range parent {
			parent[i] = i
		}
		var find func(int) int
		find = func(x int) int {
			for parent[x] != x {
				parent[x] = parent[parent[x]]
				x = parent[x]
			}
			return x
		}
		union := func(a, b int) {
			ra, rb := find(a), find(b)
			if ra != rb {
				parent[max(ra, rb)] = min(ra, rb)
			}
		}
		edgeGap := func(a, b dataset.AnnotationObject) (int, int) {
			dx := max(0, max(a.Xmin-b.Xmax, b.Xmin-a.Xmax))
			dy := max(0, max(a.Ymin-b.Ymax, b.Ymin-a.Ymax))
			return dx, dy
		}
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if filtered[i].Obj.Name != filtered[j].Obj.Name {
					continue
				}
				dx, dy := edgeGap(filtered[i].Obj, filtered[j].Obj)
				if dx <= opts.ClusterGapPx && dy <= opts.ClusterGapPx {
					union(i, j)
				}
			}
		}
		groups := map[int][]int{}
		groupOrder := make([]int, 0, n)
		for i := 0; i < n; i++ {
			r := find(i)
			if _, exists := groups[r]; !exists {
				groupOrder = append(groupOrder, r)
			}
			groups[r] = append(groups[r], i)
		}
		clustered := make([]ScoredVOCBox, 0, len(groupOrder))
		for _, r := range groupOrder {
			idxs := groups[r]
			if len(idxs) == 1 {
				clustered = append(clustered, filtered[idxs[0]])
				continue
			}
			u := filtered[idxs[0]].Obj
			maxScore := filtered[idxs[0]].Score
			maxMemberSide := max(u.Xmax-u.Xmin, u.Ymax-u.Ymin)
			for _, idx := range idxs[1:] {
				o := filtered[idx].Obj
				u.Xmin = min(u.Xmin, o.Xmin)
				u.Ymin = min(u.Ymin, o.Ymin)
				u.Xmax = max(u.Xmax, o.Xmax)
				u.Ymax = max(u.Ymax, o.Ymax)
				if filtered[idx].Score > maxScore {
					maxScore = filtered[idx].Score
				}
				if ms := max(o.Xmax-o.Xmin, o.Ymax-o.Ymin); ms > maxMemberSide {
					maxMemberSide = ms
				}
			}
			// Guard against over-merging distant chains into a giant full-frame box.
			uMaxSide := max(u.Xmax-u.Xmin, u.Ymax-u.Ymin)
			limitSide := float64(maxMemberSide) * 4.0
			if st, ok := opts.ClassScaleBounds[u.Name]; ok && st.Count >= 5 && st.P90MaxSide > 0 {
				limitSide = math.Max(limitSide, st.P90MaxSide*2.5)
			}
			if float64(uMaxSide) <= limitSide {
				clustered = append(clustered, ScoredVOCBox{Obj: u, Score: maxScore})
				mergedFragments += len(idxs) - 1
			} else {
				for _, idx := range idxs {
					clustered = append(clustered, filtered[idx])
				}
			}
		}
		filtered = clustered
		if mergedFragments > 0 {
			// Run a final dedup pass in case merged fragment envelopes now overlap/contain another class box.
			var dd2 int
			filtered, dd2 = dedupPass(filtered)
			dedupDropped += dd2
		}
	}

	kept = make([]dataset.AnnotationObject, 0, len(filtered))
	for _, sb := range filtered {
		kept = append(kept, sb.Obj)
	}
	return kept, droppedTiny, dedupDropped, mergedFragments
}

// ComputeDynamicP3OKCap computes the effective P3_OK negative cap for one round.
// When ratio > 0, negatives scale proportionally to actual merged positive images
// (and become 0 if posCount == 0), still bounded by fixedMax.
func ComputeDynamicP3OKCap(posCount int, fixedMax int, ratio float64) int {
	if fixedMax <= 0 {
		fixedMax = 200
	}
	if ratio <= 0 {
		return fixedMax
	}
	if posCount <= 0 {
		return 0
	}
	dyn := int(math.Ceil(float64(posCount) * ratio))
	if dyn < 0 {
		return 0
	}
	return min(fixedMax, dyn)
}

// BuildClassProfileSourceScopes converts CI/CD baseline sources into scoped
// sampling descriptors for class visual profile summarization & scale stats.
func BuildClassProfileSourceScopes(baselineSources []dataversion.SourceInput) []prelabel.ClassProfileSourceScope {
	if len(baselineSources) == 0 {
		return nil
	}
	out := make([]prelabel.ClassProfileSourceScope, 0, len(baselineSources))
	for _, bs := range baselineSources {
		if bs.DatasetID <= 0 {
			continue
		}
		out = append(out, prelabel.ClassProfileSourceScope{
			DatasetID:   bs.DatasetID,
			IncludeBase: bs.IncludeBase,
			VersionIDs:  slices.Clone(bs.VersionIDs),
		})
	}
	return out
}

// ApplyAutoBaselineEvaluation activates or reconciles default golden regression
// gating on the baseline DataVersion's frozen val split when no explicit
// evaluation set is configured and the user has not opted out.
// If evalCfg already carries AutoBaselineFallback, changing the baseline
// DataVersion rebinds Source to the new ready val split, or clears the fallback
// cleanly when the baseline is removed, opted out, or has val_count == 0.
func ApplyAutoBaselineEvaluation(
	evalCfg EvaluationConfig,
	loopCfg LoopConfig,
	baselineDVID *int64,
	baselineValCount int,
) (EvaluationConfig, LoopConfig) {
	if evalCfg.Enabled && !evalCfg.AutoBaselineFallback {
		return evalCfg, loopCfg
	}
	if evalCfg.DisableAutoBaselineEval || baselineDVID == nil || *baselineDVID <= 0 || baselineValCount <= 0 {
		if evalCfg.AutoBaselineFallback {
			evalCfg.Enabled = false
			evalCfg.AutoBaselineFallback = false
			evalCfg.Source = evaluation.SourceInput{}
		}
		return evalCfg, loopCfg
	}
	wasAutoFallback := evalCfg.Enabled && evalCfg.AutoBaselineFallback
	evalCfg.Enabled = true
	evalCfg.AutoBaselineFallback = true
	evalCfg.Source = evaluation.SourceInput{
		Type:          evaluation.SourceDataVersion,
		DataVersionID: *baselineDVID,
		Splits:        []string{dataversion.SplitVal},
	}
	evalCfg.Gate.Enabled = true
	if strings.TrimSpace(evalCfg.Gate.PrimaryMetric) == "" {
		evalCfg.Gate.PrimaryMetric = "map50"
	}
	if evalCfg.Gate.MaxDrop <= 0 {
		evalCfg.Gate.MaxDrop = 0.01
	}
	if evalCfg.Gate.MinImproveDelta <= 0 {
		evalCfg.Gate.MinImproveDelta = 0.002
	}
	if !wasAutoFallback && loopCfg.PatienceRounds == 0 {
		loopCfg.PatienceRounds = 2
	}
	return evalCfg, loopCfg
}

// CICDPipelineGuardOptions configures runtime step guards injected by CI/CD
// before launching each round's prelabel job.
type CICDPipelineGuardOptions struct {
	AutomationMode     string
	AllowSoloGrayBand  bool
	TriageDedupIoU     float64
	PreROIDomainPolicy string
	SyncPrelabelImgsz  bool
	TrainImgsz         any   // int or []int{h, w}
	TrainRect          *bool // optional rect flag synced to YOLO predict
}

// ApplyCICDPipelineGuards clones steps and injects Stage-B CI/CD architecture
// safeguards:
//  1. Enables triage_merge intra-image dedup (default iou_threshold=0.50);
//  2. Demotes solo YOLO gray-band hits without heterogeneous anomaly consensus
//     to P1_SUSPECT in full-auto mode (blocking gray-band self-amplification);
//  3. Aligns YOLO inference image domain with full-frame YOLO training when
//     upstream pre_roi cropping is present (align_yolo_original / disable_roi_crop);
//  4. Optionally syncs effective training imgsz & rect onto YOLO prelabel steps.
func ApplyCICDPipelineGuards(steps []prelabel.PipelineStep, opts CICDPipelineGuardOptions) []prelabel.PipelineStep {
	out := make([]prelabel.PipelineStep, len(steps))
	opencvStepSet := map[int]bool{}
	for i, st := range steps {
		cp := st
		if st.Params != nil {
			cp.Params = make(map[string]any, len(st.Params)+4)
			for k, v := range st.Params {
				cp.Params[k] = v
			}
		} else {
			cp.Params = map[string]any{}
		}
		if st.ImageSourceStep != nil {
			v := *st.ImageSourceStep
			cp.ImageSourceStep = &v
		}
		if st.OKSamplesSourceStep != nil {
			v := *st.OKSamplesSourceStep
			cp.OKSamplesSourceStep = &v
		}
		out[i] = cp
		if st.Model == prelabel.ModelOpenCV {
			opencvStepSet[i] = true
			if st.StepIndex >= 0 {
				opencvStepSet[st.StepIndex] = true
			}
		}
	}

	demoteSoloGray := opts.AutomationMode == AutomationAuto && !opts.AllowSoloGrayBand
	triageIoU := opts.TriageDedupIoU
	if triageIoU <= 0 || triageIoU > 1 {
		triageIoU = 0.50
	}
	roiPolicy := opts.PreROIDomainPolicy
	if roiPolicy == "" {
		roiPolicy = PreROIDomainAlignYOLOOriginal
	}

	// Track YOLO box-lineage steps whose upstream OpenCV pre_roi image source was
	// cleared under align_yolo_original so downstream VLM reviewers (e.g. vlm_a,
	// vlm_b) also read the full original image instead of clipping/dropping YOLO
	// detections outside pre_roi via ForwardMapBox, while keeping pre_roi intact
	// for heterogeneous anomaly branches (dino_c / vlm_c).
	yoloClearedOpenCVSrc := map[int]int{}
	recordYOLOLineage := func(idx int, st *prelabel.PipelineStep, opencvSrc int) {
		yoloClearedOpenCVSrc[idx] = opencvSrc
		if st.StepIndex >= 0 {
			yoloClearedOpenCVSrc[st.StepIndex] = opencvSrc
		}
	}

	for i := range out {
		st := &out[i]
		if st.Disabled {
			continue
		}
		switch st.Model {
		case prelabel.ModelYOLO:
			if demoteSoloGray {
				st.Params["solo_gray_band_to_p1"] = true
			}
			if roiPolicy == PreROIDomainAlignYOLOOriginal || roiPolicy == PreROIDomainDisableCrop {
				if st.ImageSourceStep != nil && opencvStepSet[*st.ImageSourceStep] {
					src := *st.ImageSourceStep
					st.ImageSourceStep = nil
					recordYOLOLineage(i, st, src)
				}
			}
			if opts.SyncPrelabelImgsz {
				if opts.TrainImgsz != nil {
					st.Params["imgsz"] = opts.TrainImgsz
				}
				if opts.TrainRect != nil {
					st.Params["rect"] = *opts.TrainRect
				}
			}
		case prelabel.ModelResultMerge:
			strat := strings.ToLower(strings.TrimSpace(fmt.Sprint(st.Params["strategy"])))
			isTriage := strat == "triage_merge"
			if tm, ok := st.Params["triage_merge"].(bool); ok && tm {
				isTriage = true
			}
			if isTriage {
				if demoteSoloGray {
					st.Params["solo_gray_band_to_p1"] = true
				}
				if _, has := st.Params["iou_threshold"]; !has {
					st.Params["iou_threshold"] = triageIoU
				}
			}
		default:
			if roiPolicy == PreROIDomainAlignYOLOOriginal && st.BoxesSourceStep != nil {
				if clearedOpenCV, fromYOLO := yoloClearedOpenCVSrc[*st.BoxesSourceStep]; fromYOLO {
					recordYOLOLineage(i, st, clearedOpenCV)
					if st.ImageSourceStep != nil && *st.ImageSourceStep == clearedOpenCV {
						st.ImageSourceStep = nil
					}
					if st.OKSamplesSourceStep != nil && *st.OKSamplesSourceStep == clearedOpenCV {
						st.OKSamplesSourceStep = nil
					}
				}
			}
			if roiPolicy == PreROIDomainDisableCrop {
				if st.ImageSourceStep != nil && opencvStepSet[*st.ImageSourceStep] {
					st.ImageSourceStep = nil
				}
				if st.OKSamplesSourceStep != nil && opencvStepSet[*st.OKSamplesSourceStep] {
					st.OKSamplesSourceStep = nil
				}
			}
		}
	}
	return out
}

// PrimaryEvalMetric extracts the configured primary score from EvalSummary.
func PrimaryEvalMetric(s EvalSummary, metric string) (string, float64) {
	switch strings.ToLower(strings.TrimSpace(metric)) {
	case "map50_95":
		return "mAP50-95", s.MAP50_95
	case "f1":
		return "F1", s.F1
	default:
		return "mAP50", s.MAP50
	}
}

// EvaluateRegressionGate decides whether candidate passes the anti-regression
// gate relative to best. Returns (promoted, reason).
func EvaluateRegressionGate(best, candidate EvalSummary, gate RegressionGateConfig) (bool, string) {
	metricLabel, candVal := PrimaryEvalMetric(candidate, gate.PrimaryMetric)
	_, bestVal := PrimaryEvalMetric(best, gate.PrimaryMetric)

	if !gate.Enabled || !best.HasData {
		return true, fmt.Sprintf("固定评估完成：%s %.2f%%（过杀 %.2f%% / 漏杀 %.2f%%）",
			metricLabel, candVal*100, candidate.OverkillRate*100, candidate.EscapeRate*100)
	}

	maxDrop := math.Max(0, gate.MaxDrop)
	if bestVal-candVal > maxDrop+1e-9 {
		return false, fmt.Sprintf("%s 从 %.2f%% 下降至 %.2f%%（降幅 %.2f%% 超过阈值 %.2f%%）",
			metricLabel, bestVal*100, candVal*100, (bestVal-candVal)*100, maxDrop*100)
	}
	if gate.MaxOverkillDelta > 0 && candidate.OverkillRate-best.OverkillRate > gate.MaxOverkillDelta+1e-9 {
		return false, fmt.Sprintf("过杀率从 %.2f%% 上升至 %.2f%%（增幅 %.2f%% 超过阈值 %.2f%%）",
			best.OverkillRate*100, candidate.OverkillRate*100, (candidate.OverkillRate-best.OverkillRate)*100, gate.MaxOverkillDelta*100)
	}
	if gate.MaxEscapeDelta > 0 && candidate.EscapeRate-best.EscapeRate > gate.MaxEscapeDelta+1e-9 {
		return false, fmt.Sprintf("漏杀率从 %.2f%% 上升至 %.2f%%（增幅 %.2f%% 超过阈值 %.2f%%）",
			best.EscapeRate*100, candidate.EscapeRate*100, (candidate.EscapeRate-best.EscapeRate)*100, gate.MaxEscapeDelta*100)
	}
	return true, fmt.Sprintf("通过防退化门控：%s %.2f%%（基准 %.2f%%，过杀 %.2f%% / 漏杀 %.2f%%）",
		metricLabel, candVal*100, bestVal*100, candidate.OverkillRate*100, candidate.EscapeRate*100)
}
