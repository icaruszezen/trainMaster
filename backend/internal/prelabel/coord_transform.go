package prelabel

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
)

// CoordTransform represents a 2D forward projective/affine/ROI coordinate transformation
// mapping original image pixel coordinates (x, y, 1) -> transformed image coordinates (x', y', w').
type CoordTransform struct {
	Type    string        `json:"type"`               // identity | roi | resize | affine | homography
	Matrix  [3][3]float64 `json:"matrix"`             // forward 3x3 homogeneous matrix
	SrcSize [2]int        `json:"src_size,omitempty"` // [width, height] of source/original image
	DstSize [2]int        `json:"dst_size,omitempty"` // [width, height] of transformed output image
}

// IdentityCoordTransform returns an identity coordinate transform for (w, h).
func IdentityCoordTransform(w, h int) CoordTransform {
	return CoordTransform{
		Type: "identity",
		Matrix: [3][3]float64{
			{1, 0, 0},
			{0, 1, 0},
			{0, 0, 1},
		},
		SrcSize: [2]int{w, h},
		DstSize: [2]int{w, h},
	}
}

// IsIdentity reports whether ct is nil or represents an identity pixel transform.
func (ct *CoordTransform) IsIdentity() bool {
	if ct == nil {
		return true
	}
	const eps = 1e-9
	id := [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	scale := ct.Matrix[2][2]
	if math.Abs(scale) < 1e-12 {
		return false
	}
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			if math.Abs(ct.Matrix[r][c]/scale-id[r][c]) > eps {
				return false
			}
		}
	}
	if ct.SrcSize[0] > 0 && ct.DstSize[0] > 0 && ct.SrcSize != ct.DstSize {
		return false
	}
	return true
}

// Clone returns a deep copy of ct (or nil if ct is nil).
func (ct *CoordTransform) Clone() *CoordTransform {
	if ct == nil {
		return nil
	}
	cp := *ct
	return &cp
}

// ComposeCoordTransforms returns the composite forward transform (apply first, then second):
// M_total = M_second * M_first.
func ComposeCoordTransforms(first, second *CoordTransform) *CoordTransform {
	if first == nil && second == nil {
		return nil
	}
	if first == nil {
		return second.Clone()
	}
	if second == nil {
		return first.Clone()
	}
	var m [3][3]float64
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			m[r][c] = second.Matrix[r][0]*first.Matrix[0][c] +
				second.Matrix[r][1]*first.Matrix[1][c] +
				second.Matrix[r][2]*first.Matrix[2][c]
		}
	}
	if math.Abs(m[2][2]) > 1e-12 {
		s := m[2][2]
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				m[r][c] /= s
			}
		}
	}
	return &CoordTransform{
		Type:    "homography",
		Matrix:  m,
		SrcSize: first.SrcSize,
		DstSize: second.DstSize,
	}
}

// InvertMatrix3x3 computes the exact inverse of a 3x3 matrix.
func InvertMatrix3x3(m [3][3]float64) ([3][3]float64, bool) {
	a, b, c := m[0][0], m[0][1], m[0][2]
	d, e, f := m[1][0], m[1][1], m[1][2]
	g, h, i := m[2][0], m[2][1], m[2][2]

	c00 := e*i - f*h
	c01 := -(d*i - f*g)
	c02 := d*h - e*g

	c10 := -(b*i - c*h)
	c11 := a*i - c*g
	c12 := -(a*h - b*g)

	c20 := b*f - c*e
	c21 := -(a*f - c*d)
	c22 := a*e - b*d

	det := a*c00 + b*c01 + c*c02
	if math.IsNaN(det) || math.IsInf(det, 0) || math.Abs(det) < 1e-12 {
		return [3][3]float64{}, false
	}
	invDet := 1.0 / det
	return [3][3]float64{
		{c00 * invDet, c10 * invDet, c20 * invDet},
		{c01 * invDet, c11 * invDet, c21 * invDet},
		{c02 * invDet, c12 * invDet, c22 * invDet},
	}, true
}

// ApplyHomographyPoint transforms a 2D point (x, y) by a 3x3 homogeneous matrix.
func ApplyHomographyPoint(m [3][3]float64, x, y float64) (float64, float64, bool) {
	w := m[2][0]*x + m[2][1]*y + m[2][2]
	if math.Abs(w) < 1e-12 || math.IsNaN(w) || math.IsInf(w, 0) {
		return 0, 0, false
	}
	nx := (m[0][0]*x + m[0][1]*y + m[0][2]) / w
	ny := (m[1][0]*x + m[1][1]*y + m[1][2]) / w
	if math.IsNaN(nx) || math.IsInf(nx, 0) || math.IsNaN(ny) || math.IsInf(ny, 0) {
		return 0, 0, false
	}
	return nx, ny, true
}

func mapBoxWithMatrix(b Box, mat [3][3]float64, clampW, clampH int) (Box, bool) {
	corners := [4][2]float64{
		{b.X1, b.Y1},
		{b.X2, b.Y1},
		{b.X2, b.Y2},
		{b.X1, b.Y2},
	}
	minX, minY := math.Inf(1), math.Inf(1)
	maxX, maxY := math.Inf(-1), math.Inf(-1)
	for _, pt := range corners {
		nx, ny, ok := ApplyHomographyPoint(mat, pt[0], pt[1])
		if !ok {
			return b, false
		}
		if nx < minX {
			minX = nx
		}
		if nx > maxX {
			maxX = nx
		}
		if ny < minY {
			minY = ny
		}
		if ny > maxY {
			maxY = ny
		}
	}
	if clampW > 0 {
		minX = math.Max(0, math.Min(float64(clampW), minX))
		maxX = math.Max(0, math.Min(float64(clampW), maxX))
	}
	if clampH > 0 {
		minY = math.Max(0, math.Min(float64(clampH), minY))
		maxY = math.Max(0, math.Min(float64(clampH), maxY))
	}
	nb := b
	nb.X1 = math.Round(minX*100) / 100
	nb.Y1 = math.Round(minY*100) / 100
	nb.X2 = math.Round(maxX*100) / 100
	nb.Y2 = math.Round(maxY*100) / 100
	return nb, nb.X2 > nb.X1 && nb.Y2 > nb.Y1
}

// ForwardMapBox maps a box from original image coordinates into transformed image coordinates.
func ForwardMapBox(b Box, fwd *CoordTransform) (Box, bool) {
	if fwd.IsIdentity() {
		return b, true
	}
	return mapBoxWithMatrix(b, fwd.Matrix, fwd.DstSize[0], fwd.DstSize[1])
}

// InverseMapBox maps a box from transformed image coordinates back to original image coordinates.
func InverseMapBox(b Box, fwd *CoordTransform) (Box, bool) {
	if fwd.IsIdentity() {
		return b, true
	}
	inv, ok := InvertMatrix3x3(fwd.Matrix)
	if !ok {
		return b, false
	}
	return mapBoxWithMatrix(b, inv, fwd.SrcSize[0], fwd.SrcSize[1])
}

// ForwardMapPoints maps points from original image space to transformed image space.
func ForwardMapPoints(pts [][2]float64, fwd *CoordTransform) [][2]float64 {
	if len(pts) == 0 || fwd.IsIdentity() {
		return pts
	}
	out := make([][2]float64, 0, len(pts))
	for _, pt := range pts {
		nx, ny, ok := ApplyHomographyPoint(fwd.Matrix, pt[0], pt[1])
		if !ok {
			continue
		}
		if fwd.DstSize[0] > 0 && (nx < 0 || nx > float64(fwd.DstSize[0])) {
			continue
		}
		if fwd.DstSize[1] > 0 && (ny < 0 || ny > float64(fwd.DstSize[1])) {
			continue
		}
		out = append(out, [2]float64{math.Round(nx*100) / 100, math.Round(ny*100) / 100})
	}
	return out
}

// InverseMapPoints maps points from transformed image space back to original image space.
func InverseMapPoints(pts [][2]float64, fwd *CoordTransform) [][2]float64 {
	if len(pts) == 0 || fwd.IsIdentity() {
		return pts
	}
	inv, ok := InvertMatrix3x3(fwd.Matrix)
	if !ok {
		return pts
	}
	out := make([][2]float64, 0, len(pts))
	for _, pt := range pts {
		nx, ny, ok := ApplyHomographyPoint(inv, pt[0], pt[1])
		if !ok {
			continue
		}
		if fwd.SrcSize[0] > 0 {
			nx = math.Max(0, math.Min(float64(fwd.SrcSize[0]), nx))
		}
		if fwd.SrcSize[1] > 0 {
			ny = math.Max(0, math.Min(float64(fwd.SrcSize[1]), ny))
		}
		out = append(out, [2]float64{math.Round(nx*100) / 100, math.Round(ny*100) / 100})
	}
	return out
}

// InverseWarpMaskPNG warps a binary mask PNG from transformed image space back into original image space.
// Returns warped PNG bytes, recomputed COCO RLE, pixel area, tight bounding box [x1,y1,x2,y2], and ok flag.
func InverseWarpMaskPNG(pngBytes []byte, fwd *CoordTransform) ([]byte, *MaskRLE, float64, [4]float64, bool) {
	if len(pngBytes) == 0 || fwd.IsIdentity() || fwd.SrcSize[0] <= 0 || fwd.SrcSize[1] <= 0 {
		return pngBytes, nil, 0, [4]float64{}, false
	}
	srcImg, err := png.Decode(bytes.NewReader(pngBytes))
	if err != nil {
		return pngBytes, nil, 0, [4]float64{}, false
	}
	sb := srcImg.Bounds()
	dstW, dstH := sb.Dx(), sb.Dy()
	if dstW <= 0 || dstH <= 0 {
		return pngBytes, nil, 0, [4]float64{}, false
	}
	// Flatten transformed mask to fast boolean grid.
	dstMask := make([]uint8, dstW*dstH)
	if graySrc, ok := srcImg.(*image.Gray); ok {
		for y := 0; y < dstH; y++ {
			srcRow := graySrc.Pix[(y)*graySrc.Stride : (y)*graySrc.Stride+dstW]
			dstRow := dstMask[y*dstW : (y+1)*dstW]
			for x := 0; x < dstW; x++ {
				if srcRow[x] > 127 {
					dstRow[x] = 1
				}
			}
		}
	} else {
		for y := 0; y < dstH; y++ {
			for x := 0; x < dstW; x++ {
				r, g, b, _ := srcImg.At(sb.Min.X+x, sb.Min.Y+y).RGBA()
				if r > 0x7fff || g > 0x7fff || b > 0x7fff {
					dstMask[y*dstW+x] = 1
				}
			}
		}
	}

	origW, origH := fwd.SrcSize[0], fwd.SrcSize[1]
	scaleX, scaleY := 1.0, 1.0
	if fwd.DstSize[0] > 0 && fwd.DstSize[0] != dstW {
		scaleX = float64(dstW) / float64(fwd.DstSize[0])
	}
	if fwd.DstSize[1] > 0 && fwd.DstSize[1] != dstH {
		scaleY = float64(dstH) / float64(fwd.DstSize[1])
	}

	outGray := image.NewGray(image.Rect(0, 0, origW, origH))
	outBin := make([]uint8, origW*origH)
	area := 0
	minX, minY := origW, origH
	maxX, maxY := -1, -1

	m := fwd.Matrix
	for oy := 0; oy < origH; oy++ {
		fy := float64(oy) + 0.5
		rowOff := oy * origW
		pixOff := oy * outGray.Stride
		for ox := 0; ox < origW; ox++ {
			fx := float64(ox) + 0.5
			dx, dy, ok := ApplyHomographyPoint(m, fx, fy)
			if !ok {
				continue
			}
			ix := int(math.Floor(dx * scaleX))
			iy := int(math.Floor(dy * scaleY))
			if ix < 0 || ix >= dstW || iy < 0 || iy >= dstH {
				continue
			}
			if dstMask[iy*dstW+ix] == 1 {
				outBin[rowOff+ox] = 1
				outGray.Pix[pixOff+ox] = 255
				area++
				if ox < minX {
					minX = ox
				}
				if ox > maxX {
					maxX = ox
				}
				if oy < minY {
					minY = oy
				}
				if oy > maxY {
					maxY = oy
				}
			}
		}
	}
	if area == 0 {
		return nil, nil, 0, [4]float64{}, false
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, outGray); err != nil {
		return nil, nil, 0, [4]float64{}, false
	}
	rle := EncodeMaskRLE(outBin, origW, origH)
	bbox := [4]float64{float64(minX), float64(minY), float64(maxX + 1), float64(maxY + 1)}
	return buf.Bytes(), rle, float64(area), bbox, true
}

// InverseWarpRawHeatmap warps a TMHM raw float32 heatmap from transformed space back to original image geometry.
func InverseWarpRawHeatmap(rawBytes []byte, fwd *CoordTransform) ([]byte, error) {
	if len(rawBytes) == 0 || fwd.IsIdentity() || fwd.SrcSize[0] <= 0 || fwd.SrcSize[1] <= 0 {
		return rawBytes, nil
	}
	hm, err := DecodeRawHeatmap(rawBytes)
	if err != nil {
		return rawBytes, err
	}
	origW, origH := fwd.SrcSize[0], fwd.SrcSize[1]
	// Preserve compact TMHM grid <= 256 on longest side matching Python encoder.
	gridW, gridH := origW, origH
	maxSide := 256
	if gridW > maxSide || gridH > maxSide {
		sc := float64(maxSide) / float64(max(gridW, gridH))
		gridW = max(1, int(math.Round(float64(gridW)*sc)))
		gridH = max(1, int(math.Round(float64(gridH)*sc)))
	}
	dstRefW := fwd.DstSize[0]
	dstRefH := fwd.DstSize[1]
	if dstRefW <= 0 {
		dstRefW = hm.Width
	}
	if dstRefH <= 0 {
		dstRefH = hm.Height
	}

	outVals := make([]float32, gridW*gridH)
	m := fwd.Matrix
	for gy := 0; gy < gridH; gy++ {
		oy := (float64(gy) + 0.5) * float64(origH) / float64(gridH)
		for gx := 0; gx < gridW; gx++ {
			ox := (float64(gx) + 0.5) * float64(origW) / float64(gridW)
			dx, dy, ok := ApplyHomographyPoint(m, ox, oy)
			if !ok || dx < 0 || dy < 0 || dx >= float64(dstRefW) || dy >= float64(dstRefH) {
				continue
			}
			// Sample bilinearly in hm grid.
			sx := dx*float64(hm.Width)/float64(dstRefW) - 0.5
			sy := dy*float64(hm.Height)/float64(dstRefH) - 0.5
			x0 := int(math.Floor(sx))
			y0 := int(math.Floor(sy))
			tx := sx - float64(x0)
			ty := sy - float64(y0)
			x1 := min(hm.Width-1, max(0, x0+1))
			y1 := min(hm.Height-1, max(0, y0+1))
			x0 = min(hm.Width-1, max(0, x0))
			y0 = min(hm.Height-1, max(0, y0))

			v00 := float64(hm.Values[y0*hm.Width+x0])
			v10 := float64(hm.Values[y0*hm.Width+x1])
			v01 := float64(hm.Values[y1*hm.Width+x0])
			v11 := float64(hm.Values[y1*hm.Width+x1])
			val := (1-tx)*(1-ty)*v00 + tx*(1-ty)*v10 + (1-tx)*ty*v01 + tx*ty*v11
			outVals[gy*gridW+gx] = float32(val)
		}
	}
	return EncodeRawHeatmap(RawHeatmap{Height: gridH, Width: gridW, Values: outVals})
}

// InverseWarpHeatmapPNG warps a visualization heatmap PNG back into original image coordinates,
// compositing out-of-ROI areas cleanly with the original image if provided (or dark translucent background).
func InverseWarpHeatmapPNG(hmPNG []byte, origImg image.Image, fwd *CoordTransform) ([]byte, error) {
	if len(hmPNG) == 0 || fwd.IsIdentity() || fwd.SrcSize[0] <= 0 || fwd.SrcSize[1] <= 0 {
		return hmPNG, nil
	}
	srcHM, err := png.Decode(bytes.NewReader(hmPNG))
	if err != nil {
		return hmPNG, fmt.Errorf("decode heatmap png: %w", err)
	}
	sb := srcHM.Bounds()
	dstW, dstH := sb.Dx(), sb.Dy()
	if dstW <= 0 || dstH <= 0 {
		return hmPNG, nil
	}
	origW, origH := fwd.SrcSize[0], fwd.SrcSize[1]
	dstRefW, dstRefH := fwd.DstSize[0], fwd.DstSize[1]
	if dstRefW <= 0 {
		dstRefW = dstW
	}
	if dstRefH <= 0 {
		dstRefH = dstH
	}

	out := image.NewNRGBA(image.Rect(0, 0, origW, origH))
	m := fwd.Matrix
	var origBounds image.Rectangle
	if origImg != nil {
		origBounds = origImg.Bounds()
	}

	for oy := 0; oy < origH; oy++ {
		fy := float64(oy) + 0.5
		for ox := 0; ox < origW; ox++ {
			fx := float64(ox) + 0.5
			dx, dy, ok := ApplyHomographyPoint(m, fx, fy)
			if ok && dx >= 0 && dy >= 0 && dx < float64(dstRefW) && dy < float64(dstRefH) {
				ix := int(math.Floor(dx * float64(dstW) / float64(dstRefW)))
				iy := int(math.Floor(dy * float64(dstH) / float64(dstRefH)))
				if ix >= 0 && ix < dstW && iy >= 0 && iy < dstH {
					out.Set(ox, oy, srcHM.At(sb.Min.X+ix, sb.Min.Y+iy))
					continue
				}
			}
			if origImg != nil && origBounds.Dx() == origW && origBounds.Dy() == origH {
				out.Set(ox, oy, origImg.At(origBounds.Min.X+ox, origBounds.Min.Y+oy))
			} else {
				out.SetNRGBA(ox, oy, color.NRGBA{R: 18, G: 22, B: 30, A: 255})
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, out); err != nil {
		return hmPNG, err
	}
	return buf.Bytes(), nil
}
