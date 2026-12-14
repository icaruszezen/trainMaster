package cicd

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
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
