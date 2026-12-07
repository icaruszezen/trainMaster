package prelabel

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

const rawHeatmapMagic = "TMHM"

// RawHeatmap stores a raw float32 anomaly score grid (H x W) preserved without
// premature [0,1] normalization so threshold sliders & post-processing can
// recompute candidate boxes instantaneously without re-running neural inference.
type RawHeatmap struct {
	Height int
	Width  int
	Values []float32
}

// EncodeRawHeatmap serializes hm into gzip-compressed TMHM binary bytes.
func EncodeRawHeatmap(hm RawHeatmap) ([]byte, error) {
	if hm.Height <= 0 || hm.Width <= 0 || len(hm.Values) != hm.Height*hm.Width {
		return nil, fmt.Errorf("invalid raw heatmap dimensions (%dx%d, len=%d)", hm.Height, hm.Width, len(hm.Values))
	}
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	if _, err := gw.Write([]byte(rawHeatmapMagic)); err != nil {
		_ = gw.Close()
		return nil, err
	}
	var hdr [8]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(hm.Height))
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(hm.Width))
	if _, err := gw.Write(hdr[:]); err != nil {
		_ = gw.Close()
		return nil, err
	}
	raw := make([]byte, len(hm.Values)*4)
	for i, v := range hm.Values {
		binary.LittleEndian.PutUint32(raw[i*4:(i+1)*4], math.Float32bits(v))
	}
	if _, err := gw.Write(raw); err != nil {
		_ = gw.Close()
		return nil, err
	}
	if err := gw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// DecodeRawHeatmap decodes gzip-compressed (or uncompressed) TMHM binary bytes.
func DecodeRawHeatmap(data []byte) (RawHeatmap, error) {
	if len(data) == 0 {
		return RawHeatmap{}, fmt.Errorf("empty raw heatmap data")
	}
	var payload []byte
	if len(data) >= 2 && data[0] == 0x1f && data[1] == 0x8b {
		gr, err := gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return RawHeatmap{}, fmt.Errorf("open gzip raw heatmap: %w", err)
		}
		defer gr.Close()
		payload, err = io.ReadAll(io.LimitReader(gr, 32<<20))
		if err != nil {
			return RawHeatmap{}, fmt.Errorf("read gzip raw heatmap: %w", err)
		}
	} else {
		payload = data
	}
	if len(payload) < 12 || string(payload[:4]) != rawHeatmapMagic {
		return RawHeatmap{}, fmt.Errorf("invalid raw heatmap header")
	}
	h := int(binary.LittleEndian.Uint32(payload[4:8]))
	w := int(binary.LittleEndian.Uint32(payload[8:12]))
	if h <= 0 || w <= 0 || h > 4096 || w > 4096 {
		return RawHeatmap{}, fmt.Errorf("invalid raw heatmap grid %dx%d", h, w)
	}
	expected := 12 + h*w*4
	if len(payload) < expected {
		return RawHeatmap{}, fmt.Errorf("truncated raw heatmap payload: got %d want %d", len(payload), expected)
	}
	vals := make([]float32, h*w)
	for i := range vals {
		v := math.Float32frombits(binary.LittleEndian.Uint32(payload[12+i*4 : 16+i*4]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			v = 0
		}
		vals[i] = v
	}
	return RawHeatmap{Height: h, Width: w, Values: vals}, nil
}

// BoxPostprocessOptions controls deterministic box filtering & deduplication
// matching Stage 4.3 of AUTOLABEL_PIPELINE_SPEC.md.
type BoxPostprocessOptions struct {
	MinScore      float64
	MaxScore      float64
	MinArea       float64
	MinBoxFrac    float64
	MaxBoxFrac    float64
	NMSIoU        float64
	ContainThr    float64
	MaxBoxes      int
	IncludeLabels []string
	ExcludeLabels []string
	DropRejected  bool
}

// BoxPostprocessOptionsFromParams extracts BoxPostprocessOptions from a step params map.
func BoxPostprocessOptionsFromParams(params map[string]any) BoxPostprocessOptions {
	opts := BoxPostprocessOptions{
		MinScore:      floatParamVal(params, "min_score", 0),
		MaxScore:      floatParamVal(params, "max_score", 0),
		MinArea:       floatParamVal(params, "min_area", 0),
		MinBoxFrac:    floatParamVal(params, "min_box_frac", 0),
		MaxBoxFrac:    floatParamVal(params, "max_box_frac", 0),
		NMSIoU:        floatParamVal(params, "nms_iou", 0),
		ContainThr:    floatParamVal(params, "contain_thr", 0),
		MaxBoxes:      intParam(params, "max_boxes", 0),
		IncludeLabels: strSliceParam(params, "include_labels"),
		ExcludeLabels: strSliceParam(params, "exclude_labels"),
		DropRejected:  boolParam(params, "drop_rejected", true),
	}
	return opts
}

func boxArea(b Box) float64 {
	w := b.X2 - b.X1
	h := b.Y2 - b.Y1
	if w <= 0 || h <= 0 {
		return 0
	}
	return w * h
}

func boxIntersection(a, b Box) float64 {
	x1 := math.Max(a.X1, b.X1)
	y1 := math.Max(a.Y1, b.Y1)
	x2 := math.Min(a.X2, b.X2)
	y2 := math.Min(a.Y2, b.Y2)
	if x2 <= x1 || y2 <= y1 {
		return 0
	}
	return (x2 - x1) * (y2 - y1)
}

func boxIoU(a, b Box) float64 {
	inter := boxIntersection(a, b)
	if inter <= 0 {
		return 0
	}
	union := boxArea(a) + boxArea(b) - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// filterAndPostprocessIndexed returns the original indices of kept and dropped boxes
// so callers can map per-box metadata (such as deferred mask specs) without fragile float matching.
func filterAndPostprocessIndexed(boxes []Box, imgW, imgH int, opts BoxPostprocessOptions) (keptIdx []int, droppedIdx []int) {
	if len(boxes) == 0 {
		return nil, nil
	}
	imgArea := float64(max(0, imgW) * max(0, imgH))

	incSet := make(map[string]bool, len(opts.IncludeLabels))
	for _, s := range opts.IncludeLabels {
		if t := strings.ToLower(strings.TrimSpace(s)); t != "" {
			incSet[t] = true
		}
	}
	excSet := make(map[string]bool, len(opts.ExcludeLabels))
	for _, s := range opts.ExcludeLabels {
		if t := strings.ToLower(strings.TrimSpace(s)); t != "" {
			excSet[t] = true
		}
	}

	candIdx := make([]int, 0, len(boxes))
	droppedIdx = make([]int, 0)

	for i, b := range boxes {
		if opts.DropRejected && b.Rejected {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		if opts.MinScore > 0 && b.Score < opts.MinScore {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		if opts.MaxScore > 0 && opts.MaxScore < 1.0 && b.Score > opts.MaxScore {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		lbl := strings.ToLower(strings.TrimSpace(b.Label))
		if len(incSet) > 0 && !incSet[lbl] {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		if len(excSet) > 0 && excSet[lbl] {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		area := boxArea(b)
		if area <= 0 {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		if opts.MinArea > 0 && area < opts.MinArea {
			droppedIdx = append(droppedIdx, i)
			continue
		}
		if imgArea > 0 {
			frac := area / imgArea
			if opts.MinBoxFrac > 0 && frac < opts.MinBoxFrac {
				droppedIdx = append(droppedIdx, i)
				continue
			}
			if opts.MaxBoxFrac > 0 && frac > opts.MaxBoxFrac {
				droppedIdx = append(droppedIdx, i)
				continue
			}
		}
		candIdx = append(candIdx, i)
	}

	// Sort by peak anomaly score (if HeatStats present) else box Score descending.
	scoreOf := func(b Box) float64 {
		if b.HeatStats != nil && b.HeatStats.Max > 0 {
			return b.HeatStats.Max
		}
		return b.Score
	}
	sort.SliceStable(candIdx, func(i, j int) bool {
		bi, bj := boxes[candIdx[i]], boxes[candIdx[j]]
		si, sj := scoreOf(bi), scoreOf(bj)
		if si != sj {
			return si > sj
		}
		return boxArea(bi) > boxArea(bj)
	})

	// Containment filtering: iterate largest area first so a suppressed box never suppresses smaller boxes.
	if opts.ContainThr > 0 && opts.ContainThr <= 1.0 && len(candIdx) > 1 {
		areaOrder := make([]int, len(candIdx))
		for pos := range areaOrder {
			areaOrder[pos] = pos
		}
		sort.SliceStable(areaOrder, func(a, b int) bool {
			pa, pb := areaOrder[a], areaOrder[b]
			aa, ab := boxArea(boxes[candIdx[pa]]), boxArea(boxes[candIdx[pb]])
			if aa != ab {
				return aa > ab
			}
			return pa < pb
		})
		suppress := make([]bool, len(candIdx))
		for aIdx, posI := range areaOrder {
			if suppress[posI] {
				continue
			}
			boxI := boxes[candIdx[posI]]
			for _, posJ := range areaOrder[aIdx+1:] {
				if suppress[posJ] {
					continue
				}
				boxJ := boxes[candIdx[posJ]]
				aj := boxArea(boxJ)
				if aj <= 0 {
					continue
				}
				inter := boxIntersection(boxI, boxJ)
				if inter/aj >= opts.ContainThr {
					suppress[posJ] = true
				}
			}
		}
		next := make([]int, 0, len(candIdx))
		for pos, orig := range candIdx {
			if suppress[pos] {
				droppedIdx = append(droppedIdx, orig)
			} else {
				next = append(next, orig)
			}
		}
		candIdx = next
	}

	// Greedy NMS when nms_iou > 0.
	if opts.NMSIoU > 0 && opts.NMSIoU < 1.0 && len(candIdx) > 1 {
		keptIdx = make([]int, 0, len(candIdx))
		for _, orig := range candIdx {
			cand := boxes[orig]
			overlapped := false
			for _, kOrig := range keptIdx {
				if boxIoU(cand, boxes[kOrig]) >= opts.NMSIoU {
					overlapped = true
					break
				}
			}
			if overlapped {
				droppedIdx = append(droppedIdx, orig)
			} else {
				keptIdx = append(keptIdx, orig)
			}
		}
	} else {
		keptIdx = candIdx
	}

	// Per-image cap.
	if opts.MaxBoxes > 0 && len(keptIdx) > opts.MaxBoxes {
		droppedIdx = append(droppedIdx, keptIdx[opts.MaxBoxes:]...)
		keptIdx = keptIdx[:opts.MaxBoxes]
	}
	return keptIdx, droppedIdx
}

// FilterAndPostprocessBoxes runs deterministic filtering: rejected drop, label filters,
// score range, pixel area & image-area fraction bounds, containment filtering, NMS, and max_boxes cap.
func FilterAndPostprocessBoxes(boxes []Box, imgW, imgH int, opts BoxPostprocessOptions) (kept []Box, dropped []Box) {
	if len(boxes) == 0 {
		return []Box{}, []Box{}
	}
	keptIdx, droppedIdx := filterAndPostprocessIndexed(boxes, imgW, imgH, opts)
	kept = make([]Box, len(keptIdx))
	for i, orig := range keptIdx {
		kept[i] = boxes[orig]
	}
	dropped = make([]Box, len(droppedIdx))
	for i, orig := range droppedIdx {
		dropped[i] = boxes[orig]
	}
	return kept, dropped
}

// HeatmapExtractOptions configures instant candidate box & heat-core mask extraction
// directly from a saved raw float anomaly score grid.
type HeatmapExtractOptions struct {
	Threshold    float64
	PeakWindow   int     // 3 or 5
	HeatRatio    float64 // 0..1; smaller => larger box (core_thr = max(thr, peak * heatRatio))
	MinCoreRatio float64 // 0..1; filter heat cores smaller than min_core_ratio * component area
	DefaultLabel string
	SourceModel  string
	Post         BoxPostprocessOptions
}

// ExtractBoxesFromRawHeatmap runs local peak detection + connected components +
// heat-core shrink + deterministic post-processing + deferred RLE/PNG mask generation in pure Go.
func ExtractBoxesFromRawHeatmap(
	hm RawHeatmap,
	imgW, imgH int,
	opts HeatmapExtractOptions,
) ([]Box, [][]byte, error) {
	if hm.Height <= 0 || hm.Width <= 0 || len(hm.Values) != hm.Height*hm.Width {
		return nil, nil, fmt.Errorf("invalid raw heatmap")
	}
	if imgW <= 0 || imgH <= 0 {
		imgW, imgH = hm.Width, hm.Height
	}
	if opts.PeakWindow != 5 {
		opts.PeakWindow = 3
	}
	heatRatio := opts.HeatRatio
	if heatRatio <= 0 {
		heatRatio = 0.55
	}
	if heatRatio > 1.0 {
		heatRatio = 1.0
	}
	defaultLabel := strings.TrimSpace(opts.DefaultLabel)
	if defaultLabel == "" {
		defaultLabel = "defect"
	}
	srcModel := strings.TrimSpace(opts.SourceModel)
	if srcModel == "" {
		srcModel = "heatmap"
	}

	// Work on an upsampled grid capped at 512px max side for fast, smooth extraction.
	workW, workH := imgW, imgH
	const maxWorkSide = 512
	if workW > maxWorkSide || workH > maxWorkSide {
		scale := math.Min(float64(maxWorkSide)/float64(workW), float64(maxWorkSide)/float64(workH))
		workW = max(16, int(math.Round(float64(workW)*scale)))
		workH = max(16, int(math.Round(float64(workH)*scale)))
	}
	grid := upsampleBilinearFloat32(hm, workW, workH)

	// 1. Threshold binary mask & local peak detection.
	thr := float32(opts.Threshold)
	above := make([]bool, workW*workH)
	for i, v := range grid {
		if v >= thr {
			above[i] = true
		}
	}
	halfWin := opts.PeakWindow / 2
	isPeak := make([]bool, workW*workH)
	for y := 0; y < workH; y++ {
		for x := 0; x < workW; x++ {
			idx := y*workW + x
			if !above[idx] {
				continue
			}
			v := grid[idx]
			peak := true
			y0, y1 := max(0, y-halfWin), min(workH-1, y+halfWin)
			x0, x1 := max(0, x-halfWin), min(workW-1, x+halfWin)
			for ny := y0; ny <= y1 && peak; ny++ {
				rowOff := ny * workW
				for nx := x0; nx <= x1; nx++ {
					if grid[rowOff+nx] > v {
						peak = false
						break
					}
				}
			}
			isPeak[idx] = peak
		}
	}

	// 2. 8-connected components on above-threshold pixels.
	compID := make([]int, workW*workH)
	type compData struct {
		pixels  []int
		hasPeak bool
		peakVal float32
		minVal  float32
		sumVal  float64
	}
	var comps []compData
	queue := make([]int, 0, 256)
	dirs := [8][2]int{{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}}

	for y := 0; y < workH; y++ {
		for x := 0; x < workW; x++ {
			start := y*workW + x
			if !above[start] || compID[start] != 0 {
				continue
			}
			cid := len(comps) + 1
			compID[start] = cid
			queue = append(queue[:0], start)
			cd := compData{
				peakVal: grid[start],
				minVal:  grid[start],
			}
			for len(queue) > 0 {
				cur := queue[0]
				queue = queue[1:]
				cd.pixels = append(cd.pixels, cur)
				v := grid[cur]
				if isPeak[cur] {
					cd.hasPeak = true
				}
				if v > cd.peakVal {
					cd.peakVal = v
				}
				if v < cd.minVal {
					cd.minVal = v
				}
				cd.sumVal += float64(v)
				cy, cx := cur/workW, cur%workW
				for _, d := range dirs {
					nx, ny := cx+d[0], cy+d[1]
					if nx < 0 || nx >= workW || ny < 0 || ny >= workH {
						continue
					}
					nIdx := ny*workW + nx
					if above[nIdx] && compID[nIdx] == 0 {
						compID[nIdx] = cid
						queue = append(queue, nIdx)
					}
				}
			}
			if cd.hasPeak && len(cd.pixels) > 0 {
				comps = append(comps, cd)
			}
		}
	}

	// Sort components by peak anomaly value descending.
	sort.Slice(comps, func(i, j int) bool {
		return comps[i].peakVal > comps[j].peakVal
	})

	scaleX := float64(imgW) / float64(workW)
	scaleY := float64(imgH) / float64(workH)
	pixelAreaScale := scaleX * scaleY
	scoreDenom := math.Max(opts.Threshold*2.0, 1e-6)

	type candidateSpec struct {
		box        Box
		corePixels []int
	}
	cands := make([]candidateSpec, 0, len(comps))

	for _, cd := range comps {
		// Match Python Stage 3 heat-core threshold: keep pixels >= max(thr, peak * heatRatio).
		coreThr := float32(math.Max(float64(thr), float64(cd.peakVal)*heatRatio))

		minX, minY := workW, workH
		maxX, maxY := -1, -1
		corePixels := make([]int, 0, len(cd.pixels))
		var coreSum float64
		coreMin := float32(math.MaxFloat32)
		coreMax := float32(-math.MaxFloat32)

		for _, p := range cd.pixels {
			v := grid[p]
			if v < coreThr {
				continue
			}
			corePixels = append(corePixels, p)
			y, x := p/workW, p%workW
			if x < minX {
				minX = x
			}
			if x > maxX {
				maxX = x
			}
			if y < minY {
				minY = y
			}
			if y > maxY {
				maxY = y
			}
			coreSum += float64(v)
			if v < coreMin {
				coreMin = v
			}
			if v > coreMax {
				coreMax = v
			}
		}
		if len(corePixels) == 0 || maxX < minX || maxY < minY {
			continue
		}
		if opts.MinCoreRatio > 0 && len(cd.pixels) > 0 {
			if float64(len(corePixels))/float64(len(cd.pixels)) < opts.MinCoreRatio {
				continue
			}
		}

		x1 := math.Round(float64(minX)*scaleX*100) / 100
		y1 := math.Round(float64(minY)*scaleY*100) / 100
		x2 := math.Round(math.Min(float64(imgW), float64(maxX+1)*scaleX)*100) / 100
		y2 := math.Round(math.Min(float64(imgH), float64(maxY+1)*scaleY)*100) / 100
		if x2-x1 < 1 || y2-y1 < 1 {
			continue
		}

		// Monotonic [0,1] display confidence derived from threshold multiple (matching Python).
		conf := clampFloat(float64(coreMax)/scoreDenom, 0, 1)
		approxMaskArea := float64(max(1, int(math.Round(float64(len(corePixels))*pixelAreaScale))))

		b := Box{
			X1:          x1,
			Y1:          y1,
			X2:          x2,
			Y2:          y2,
			Label:       defaultLabel,
			Score:       math.Round(conf*10000) / 10000,
			SourceModel: srcModel,
			Sources:     []string{srcModel},
			MaskArea:    approxMaskArea,
			MaskScore:   math.Round(conf*10000) / 10000,
			HeatStats: &HeatStats{
				Min:  math.Round(float64(coreMin)*10000) / 10000,
				Mean: math.Round((coreSum/float64(len(corePixels)))*10000) / 10000,
				Max:  math.Round(float64(coreMax)*10000) / 10000,
			},
		}
		cands = append(cands, candidateSpec{box: b, corePixels: corePixels})
	}

	rawBoxes := make([]Box, len(cands))
	for i, item := range cands {
		rawBoxes[i] = item.box
	}
	keptIdx, _ := filterAndPostprocessIndexed(rawBoxes, imgW, imgH, opts.Post)

	// Build full-resolution RLE & PNG masks ONLY for surviving boxes after post-processing.
	keptBoxes := make([]Box, len(keptIdx))
	keptMasks := make([][]byte, len(keptIdx))
	coreSet := make([]bool, workW*workH)
	for ki, origIdx := range keptIdx {
		spec := cands[origIdx]
		kb := spec.box
		for _, p := range spec.corePixels {
			coreSet[p] = true
		}

		maskBin := make([]uint8, imgW*imgH)
		maskArea := 0
		yStart := max(0, int(math.Floor(kb.Y1)))
		yEnd := min(imgH, int(math.Ceil(kb.Y2)))
		xStart := max(0, int(math.Floor(kb.X1)))
		xEnd := min(imgW, int(math.Ceil(kb.X2)))
		for iy := yStart; iy < yEnd; iy++ {
			wy := min(workH-1, int(float64(iy)/scaleY))
			rowOff := iy * imgW
			wRow := wy * workW
			for ix := xStart; ix < xEnd; ix++ {
				wx := min(workW-1, int(float64(ix)/scaleX))
				if coreSet[wRow+wx] {
					maskBin[rowOff+ix] = 1
					maskArea++
				}
			}
		}
		for _, p := range spec.corePixels {
			coreSet[p] = false
		}
		if maskArea > 0 {
			kb.MaskArea = float64(maskArea)
		}
		kb.MaskRLE = EncodeMaskRLE(maskBin, imgW, imgH)
		pngBytes, _ := EncodeBinaryMaskPNG(maskBin, imgW, imgH)
		keptBoxes[ki] = kb
		keptMasks[ki] = pngBytes
	}
	return keptBoxes, keptMasks, nil
}

func sanitizeFloat32(v float32) float32 {
	if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
		return 0
	}
	return v
}

func upsampleBilinearFloat32(hm RawHeatmap, dstW, dstH int) []float32 {
	out := make([]float32, dstW*dstH)
	if hm.Width == dstW && hm.Height == dstH {
		for i, v := range hm.Values {
			out[i] = sanitizeFloat32(v)
		}
		return out
	}
	scaleX := float64(hm.Width) / float64(dstW)
	scaleY := float64(hm.Height) / float64(dstH)
	for y := 0; y < dstH; y++ {
		sy := (float64(y)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(math.Floor(sy))
		y1 := min(hm.Height-1, y0+1)
		fy := float32(sy - float64(y0))
		if y0 >= hm.Height-1 {
			y0 = hm.Height - 1
			y1 = y0
			fy = 0
		}
		row0 := y0 * hm.Width
		row1 := y1 * hm.Width
		dstRow := y * dstW
		for x := 0; x < dstW; x++ {
			sx := (float64(x)+0.5)*scaleX - 0.5
			if sx < 0 {
				sx = 0
			}
			x0 := int(math.Floor(sx))
			x1 := min(hm.Width-1, x0+1)
			fx := float32(sx - float64(x0))
			if x0 >= hm.Width-1 {
				x0 = hm.Width - 1
				x1 = x0
				fx = 0
			}
			v00 := sanitizeFloat32(hm.Values[row0+x0])
			v10 := sanitizeFloat32(hm.Values[row0+x1])
			v01 := sanitizeFloat32(hm.Values[row1+x0])
			v11 := sanitizeFloat32(hm.Values[row1+x1])
			top := v00 + (v10-v00)*fx
			bot := v01 + (v11-v01)*fx
			out[dstRow+x] = top + (bot-top)*fy
		}
	}
	return out
}

// EncodeMaskRLE encodes a row-major binary mask (0/1) into standard COCO LEB128
// compressed RLE (column-major runs, compatible with pycocotools mask.decode).
func EncodeMaskRLE(mask []uint8, w, h int) *MaskRLE {
	if w <= 0 || h <= 0 || len(mask) < w*h {
		return nil
	}
	var runs []int
	prev := uint8(0)
	run := 0
	for x := 0; x < w; x++ {
		for y := 0; y < h; y++ {
			v := uint8(0)
			if mask[y*w+x] > 0 {
				v = 1
			}
			if v == prev {
				run++
			} else {
				runs = append(runs, run)
				run = 1
				prev = v
			}
		}
	}
	runs = append(runs, run)

	out := make([]byte, 0, len(runs)*2)
	for i, cnt := range runs {
		x := int64(cnt)
		if i > 2 {
			x -= int64(runs[i-2])
		}
		for {
			c := x & 0x1f
			x >>= 5
			var more bool
			if c&0x10 != 0 {
				more = x != -1
			} else {
				more = x != 0
			}
			if more {
				c |= 0x20
			}
			out = append(out, byte(c+48))
			if !more {
				break
			}
		}
	}
	return &MaskRLE{
		Size:   [2]int{h, w},
		Counts: string(out),
	}
}

// DecodeMaskRLE decodes a standard COCO LEB128 compressed RLE (or legacy comma-separated counts)
// back into a row-major 0/1 binary mask of length h*w.
func DecodeMaskRLE(rle *MaskRLE) ([]uint8, error) {
	if rle == nil || rle.Size[0] <= 0 || rle.Size[1] <= 0 {
		return nil, fmt.Errorf("invalid mask rle")
	}
	h, w := rle.Size[0], rle.Size[1]
	total := h * w
	var runs []int
	if strings.Contains(rle.Counts, ",") {
		for _, tok := range strings.Split(rle.Counts, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(tok))
			if err != nil || n < 0 {
				return nil, fmt.Errorf("invalid legacy rle count %q", tok)
			}
			runs = append(runs, n)
		}
	} else {
		s := rle.Counts
		p := 0
		for p < len(s) {
			var x int64
			k := uint(0)
			more := true
			for more {
				if p >= len(s) {
					return nil, fmt.Errorf("truncated coco rle string")
				}
				c := int64(s[p]) - 48
				if c < 0 {
					return nil, fmt.Errorf("invalid coco rle byte %d", s[p])
				}
				x |= (c & 0x1f) << (5 * k)
				more = (c & 0x20) != 0
				p++
				k++
				if !more && (c&0x10) != 0 {
					x |= -(int64(1) << (5 * k))
				}
			}
			if len(runs) > 2 {
				x += int64(runs[len(runs)-2])
			}
			if x < 0 {
				return nil, fmt.Errorf("negative decoded rle run %d", x)
			}
			runs = append(runs, int(x))
		}
	}
	mask := make([]uint8, total)
	pos := 0
	val := uint8(0)
	for _, r := range runs {
		if pos+r > total {
			return nil, fmt.Errorf("rle run overflow (%d > %d)", pos+r, total)
		}
		if val == 1 {
			for k := pos; k < pos+r; k++ {
				col := k / h
				row := k % h
				mask[row*w+col] = 1
			}
		}
		pos += r
		val ^= 1
	}
	if pos != total {
		return nil, fmt.Errorf("rle decoded length %d != %d", pos, total)
	}
	return mask, nil
}

// EncodeBinaryMaskPNG encodes a row-major 0/1 mask into a grayscale PNG (0/255).
func EncodeBinaryMaskPNG(mask []uint8, w, h int) ([]byte, error) {
	if w <= 0 || h <= 0 || len(mask) < w*h {
		return nil, fmt.Errorf("invalid mask dimensions")
	}
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			if mask[row+x] > 0 {
				img.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// runBoxFilterStep executes a deterministic server-side box_filter step in Go across all target images.
func (s *Service) runBoxFilterStep(ctx context.Context, jobID int64, stepIdx int, release func()) {
	started := time.Now()
	j, err := s.GetJob(ctx, jobID)
	if err != nil || j.Status == StatusCanceled || stepIdx >= len(j.Pipeline) {
		return
	}
	step := j.Pipeline[stepIdx]
	opts := BoxPostprocessOptionsFromParams(step.Params)

	if _, err := s.db.Exec(ctx, `UPDATE prelabel_jobs SET status = 'running', current_step_index = $2,
			stage = 'postprocessing', started_at = coalesce(started_at, now()), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, jobID, stepIdx); err != nil {
		s.failJob(jobID, "更新后处理任务状态失败："+err.Error(), "")
		return
	}

	if _, _, err := s.skipUnroutedImagesForStep(ctx, jobID, stepIdx, step); err != nil {
		s.failJob(jobID, "处理后处理步骤分支路由失败："+err.Error(), "")
		return
	}

	var preDone int
	_ = s.db.QueryRow(ctx, `SELECT count(*) FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index >= $2`, jobID, stepIdx).Scan(&preDone)

	rows, err := s.db.Query(ctx, `SELECT id, width, height, boxes, step_outputs
		FROM prelabel_job_images
		WHERE job_id = $1 AND role = 'target' AND last_step_index < $2
		ORDER BY position`, jobID, stepIdx)
	if err != nil {
		s.failJob(jobID, "读取待后处理图片失败："+err.Error(), "")
		return
	}
	type item struct {
		id          int64
		w, h        *int
		boxes       []Box
		stepOutputs map[string]json.RawMessage
	}
	var items []item
	for rows.Next() {
		var it item
		if rows.Scan(&it.id, &it.w, &it.h, &it.boxes, &it.stepOutputs) == nil {
			items = append(items, it)
		}
	}
	rows.Close()

	inputTotal := 0
	outputTotal := 0
	droppedTotal := 0
	for idx, it := range items {
		if ctx.Err() != nil {
			return
		}
		iw, ih := 0, 0
		if it.w != nil {
			iw = *it.w
		}
		if it.h != nil {
			ih = *it.h
		}
		inBoxes := it.boxes
		if step.BoxesSourceStep != nil && *step.BoxesSourceStep >= 0 {
			if srcBoxes, ok := extractStepBoxes(it.stepOutputs, *step.BoxesSourceStep); ok {
				inBoxes = srcBoxes
			}
		}
		inputTotal += len(inBoxes)
		kept, dropped := FilterAndPostprocessBoxes(inBoxes, iw, ih, opts)
		outputTotal += len(kept)
		droppedTotal += len(dropped)

		stepSnap, _ := json.Marshal(map[string]any{
			"model":         ModelBoxFilter,
			"boxes":         kept,
			"dropped_count": len(dropped),
		})
		if _, err := s.db.Exec(ctx, `UPDATE prelabel_job_images
			SET status = 'done', last_step_index = $2, error = '', boxes = $3,
				step_outputs = jsonb_set(coalesce(step_outputs, '{}'::jsonb), ARRAY[$4], $5::jsonb, true),
				updated_at = now()
			WHERE id = $1 AND job_id = $6`,
			it.id, stepIdx, kept, strconv.Itoa(stepIdx), stepSnap, jobID); err != nil {
			s.failJob(jobID, "写入后处理结果失败："+err.Error(), "")
			return
		}
		s.updateJobProgress(jobID, preDone+idx+1)
	}

	summary := StepSummary{
		StepIndex:      stepIdx,
		Model:          ModelBoxFilter,
		Status:         StatusSucceeded,
		InputBoxes:     inputTotal,
		OutputBoxes:    outputTotal,
		RejectedBoxes:  droppedTotal,
		ElapsedSeconds: time.Since(started).Seconds(),
	}
	release()
	s.advanceStep(context.Background(), jobID, stepIdx, summary)
}

func (s *Service) saveRawHeatmap(jobID, jobImageID int64, stepIdx int, rawBytes []byte) string {
	if len(rawBytes) == 0 {
		return ""
	}
	dir := filepath.Join(s.jobDir(jobID), "raw_heatmaps")
	if os.MkdirAll(dir, 0o755) != nil {
		return ""
	}
	fname := fmt.Sprintf("img_%d_step_%d.tmhm.gz", jobImageID, stepIdx)
	if os.WriteFile(filepath.Join(dir, fname), rawBytes, 0o644) != nil {
		return ""
	}
	return fname
}

func floatParamVal(params map[string]any, key string, def float64) float64 {
	if params == nil {
		return def
	}
	v, ok := params[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) {
			return def
		}
		return n
	case float32:
		f := float64(n)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return def
		}
		return f
	case int:
		return float64(n)
	case int64:
		return float64(n)
	case json.Number:
		if f, err := n.Float64(); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
			return f
		}
	case string:
		if f, err := strconv.ParseFloat(strings.TrimSpace(n), 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
			return f
		}
	}
	return def
}

// mergeBoxSources appends src into boxes' Sources slice without duplicates.
func mergeBoxSources(existing []string, src string) []string {
	if src == "" {
		return existing
	}
	if slices.Contains(existing, src) {
		return existing
	}
	return append(existing, src)
}
