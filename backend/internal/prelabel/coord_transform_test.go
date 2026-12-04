package prelabel

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"testing"
)

func almostEq(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestCoordTransformROIAndResizeComposition(t *testing.T) {
	// Original image: 200x100.
	// Step 1: ROI crop x=40, y=20, w=100, h=60 -> forward: x' = x - 40, y' = y - 20.
	roi := &CoordTransform{
		Type: "roi",
		Matrix: [3][3]float64{
			{1, 0, -40},
			{0, 1, -20},
			{0, 0, 1},
		},
		SrcSize: [2]int{200, 100},
		DstSize: [2]int{100, 60},
	}
	// Step 2: Resize 100x60 -> 200x120 (2x scale in x and y).
	resize := &CoordTransform{
		Type: "resize",
		Matrix: [3][3]float64{
			{2, 0, 0},
			{0, 2, 0},
			{0, 0, 1},
		},
		SrcSize: [2]int{100, 60},
		DstSize: [2]int{200, 120},
	}
	composed := ComposeCoordTransforms(roi, resize)
	if composed == nil || composed.SrcSize != [2]int{200, 100} || composed.DstSize != [2]int{200, 120} {
		t.Fatalf("unexpected composed transform: %+v", composed)
	}

	origBox := Box{X1: 50, Y1: 30, X2: 90, Y2: 50, Label: "scratch", Score: 0.9}
	fwdBox, ok := ForwardMapBox(origBox, composed)
	if !ok {
		t.Fatal("ForwardMapBox failed")
	}
	// (50-40)*2=20, (30-20)*2=20, (90-40)*2=100, (50-20)*2=60
	if !almostEq(fwdBox.X1, 20, 0.05) || !almostEq(fwdBox.Y1, 20, 0.05) || !almostEq(fwdBox.X2, 100, 0.05) || !almostEq(fwdBox.Y2, 60, 0.05) {
		t.Fatalf("ForwardMapBox got %+v, want [20,20,100,60]", fwdBox)
	}

	backBox, ok := InverseMapBox(fwdBox, composed)
	if !ok {
		t.Fatal("InverseMapBox failed")
	}
	if !almostEq(backBox.X1, origBox.X1, 0.05) || !almostEq(backBox.Y1, origBox.Y1, 0.05) || !almostEq(backBox.X2, origBox.X2, 0.05) || !almostEq(backBox.Y2, origBox.Y2, 0.05) {
		t.Fatalf("InverseMapBox roundtrip got %+v, want %+v", backBox, origBox)
	}

	pts := [][2]float64{{60, 35}, {10, 10}} // second point outside ROI
	fwdPts := ForwardMapPoints(pts, composed)
	if len(fwdPts) != 1 || !almostEq(fwdPts[0][0], 40, 0.05) || !almostEq(fwdPts[0][1], 30, 0.05) {
		t.Fatalf("ForwardMapPoints got %+v, want [[40,30]]", fwdPts)
	}
	backPts := InverseMapPoints(fwdPts, composed)
	if len(backPts) != 1 || !almostEq(backPts[0][0], 60, 0.05) || !almostEq(backPts[0][1], 35, 0.05) {
		t.Fatalf("InverseMapPoints got %+v, want [[60,35]]", backPts)
	}
}

func TestCoordTransformRotationAndHomography(t *testing.T) {
	// 90 degree CW rotation around origin plus translation so [0..100]x[0..60] maps to [0..60]x[0..100]:
	// x' = 60 - y, y' = x
	rot := &CoordTransform{
		Type: "affine",
		Matrix: [3][3]float64{
			{0, -1, 60},
			{1, 0, 0},
			{0, 0, 1},
		},
		SrcSize: [2]int{100, 60},
		DstSize: [2]int{60, 100},
	}
	b := Box{X1: 10, Y1: 20, X2: 30, Y2: 40}
	fb, ok := ForwardMapBox(b, rot)
	if !ok {
		t.Fatal("ForwardMapBox rot failed")
	}
	// x' in [60-40, 60-20] = [20, 40], y' in [10, 30]
	if !almostEq(fb.X1, 20, 0.05) || !almostEq(fb.Y1, 10, 0.05) || !almostEq(fb.X2, 40, 0.05) || !almostEq(fb.Y2, 30, 0.05) {
		t.Fatalf("rot ForwardMapBox got %+v, want [20,10,40,30]", fb)
	}
	ib, ok := InverseMapBox(fb, rot)
	if !ok {
		t.Fatal("InverseMapBox rot failed")
	}
	if !almostEq(ib.X1, 10, 0.05) || !almostEq(ib.Y1, 20, 0.05) || !almostEq(ib.X2, 30, 0.05) || !almostEq(ib.Y2, 40, 0.05) {
		t.Fatalf("rot InverseMapBox got %+v, want [10,20,30,40]", ib)
	}

	// Non-singular projective homography roundtrip on a point.
	h := [3][3]float64{
		{1.1, 0.08, 12},
		{-0.05, 0.95, 7},
		{0.0005, -0.0003, 1.0},
	}
	inv, ok := InvertMatrix3x3(h)
	if !ok {
		t.Fatal("InvertMatrix3x3 failed on valid homography")
	}
	x1, y1, ok := ApplyHomographyPoint(h, 45.5, 32.25)
	if !ok {
		t.Fatal("ApplyHomographyPoint forward failed")
	}
	x0, y0, ok := ApplyHomographyPoint(inv, x1, y1)
	if !ok || !almostEq(x0, 45.5, 1e-6) || !almostEq(y0, 32.25, 1e-6) {
		t.Fatalf("homography roundtrip got (%v,%v), want (45.5,32.25)", x0, y0)
	}
}

func TestInverseWarpMaskAndHeatmaps(t *testing.T) {
	// Original 100x80, ROI crop x=20, y=10, w=50, h=40.
	roi := &CoordTransform{
		Type: "roi",
		Matrix: [3][3]float64{
			{1, 0, -20},
			{0, 1, -10},
			{0, 0, 1},
		},
		SrcSize: [2]int{100, 80},
		DstSize: [2]int{50, 40},
	}

	// 1. Binary mask in ROI space: white square [10..20) x [5..15) -> original [30..40) x [15..25).
	maskImg := image.NewGray(image.Rect(0, 0, 50, 40))
	for y := 5; y < 15; y++ {
		for x := 10; x < 20; x++ {
			maskImg.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	var maskBuf bytes.Buffer
	if err := png.Encode(&maskBuf, maskImg); err != nil {
		t.Fatalf("encode mask: %v", err)
	}
	warpedPNG, rle, area, bbox, ok := InverseWarpMaskPNG(maskBuf.Bytes(), roi)
	if !ok || len(warpedPNG) == 0 || rle == nil {
		t.Fatalf("InverseWarpMaskPNG failed: ok=%v len=%d rle=%v", ok, len(warpedPNG), rle)
	}
	if area != 100 {
		t.Fatalf("warped mask area=%v, want 100", area)
	}
	if bbox != [4]float64{30, 15, 40, 25} {
		t.Fatalf("warped mask bbox=%v, want [30 15 40 25]", bbox)
	}
	decoded, err := png.Decode(bytes.NewReader(warpedPNG))
	if err != nil {
		t.Fatalf("decode warped mask: %v", err)
	}
	if decoded.Bounds().Dx() != 100 || decoded.Bounds().Dy() != 80 {
		t.Fatalf("warped mask size=%dx%d, want 100x80", decoded.Bounds().Dx(), decoded.Bounds().Dy())
	}

	// 1b. Non-Gray RGBA mask PNG fallback produces identical area & bbox; all-black mask returns ok=false.
	rgbaMask := image.NewRGBA(image.Rect(0, 0, 50, 40))
	for y := 5; y < 15; y++ {
		for x := 10; x < 20; x++ {
			rgbaMask.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		}
	}
	var rgbaBuf bytes.Buffer
	if err := png.Encode(&rgbaBuf, rgbaMask); err != nil {
		t.Fatalf("encode rgba mask: %v", err)
	}
	_, _, rgbaArea, rgbaBB, rgbaOK := InverseWarpMaskPNG(rgbaBuf.Bytes(), roi)
	if !rgbaOK || rgbaArea != 100 || rgbaBB != [4]float64{30, 15, 40, 25} {
		t.Fatalf("RGBA InverseWarpMaskPNG got ok=%v area=%v bb=%v", rgbaOK, rgbaArea, rgbaBB)
	}
	emptyPNG := makeTestPNG(t, 50, 40, color.RGBA{R: 0, G: 0, B: 0, A: 255})
	if _, _, _, _, eok := InverseWarpMaskPNG(emptyPNG, roi); eok {
		t.Fatal("expected all-black mask to return ok=false")
	}

	// 2. Raw TMHM heatmap in ROI space (50x40), peak 0.9 at ROI (25, 20) -> orig (45, 30).
	vals := make([]float32, 50*40)
	for y := 18; y <= 22; y++ {
		for x := 23; x <= 27; x++ {
			vals[y*50+x] = 0.9
		}
	}
	rawBytes, err := EncodeRawHeatmap(RawHeatmap{Height: 40, Width: 50, Values: vals})
	if err != nil {
		t.Fatalf("EncodeRawHeatmap: %v", err)
	}
	warpedRaw, err := InverseWarpRawHeatmap(rawBytes, roi)
	if err != nil {
		t.Fatalf("InverseWarpRawHeatmap: %v", err)
	}
	hmOut, err := DecodeRawHeatmap(warpedRaw)
	if err != nil {
		t.Fatalf("DecodeRawHeatmap: %v", err)
	}
	if hmOut.Width != 100 || hmOut.Height != 80 {
		t.Fatalf("warped raw heatmap size=%dx%d, want 100x80", hmOut.Width, hmOut.Height)
	}
	if hmOut.Values[30*100+45] < 0.85 {
		t.Fatalf("expected hot pixel at orig (45,30) >= 0.85, got %v", hmOut.Values[30*100+45])
	}
	if hmOut.Values[2*100+2] != 0 {
		t.Fatalf("expected outside-ROI pixel at (2,2) == 0, got %v", hmOut.Values[2*100+2])
	}

	// 3. Visualization heatmap PNG inverse warp onto original image.
	hmPNGBytes := makeTestPNG(t, 50, 40, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	origImg := image.NewRGBA(image.Rect(0, 0, 100, 80))
	warpedHM, err := InverseWarpHeatmapPNG(hmPNGBytes, origImg, roi)
	if err != nil {
		t.Fatalf("InverseWarpHeatmapPNG: %v", err)
	}
	hmImg, err := png.Decode(bytes.NewReader(warpedHM))
	if err != nil {
		t.Fatalf("decode warped heatmap png: %v", err)
	}
	if hmImg.Bounds().Dx() != 100 || hmImg.Bounds().Dy() != 80 {
		t.Fatalf("warped heatmap png size=%dx%d, want 100x80", hmImg.Bounds().Dx(), hmImg.Bounds().Dy())
	}
	r, g, b, _ := hmImg.At(35, 25).RGBA()
	if r < 0xf000 || g > 0x1000 || b > 0x1000 {
		t.Fatalf("expected red ROI pixel at (35,25), got (%d,%d,%d)", r, g, b)
	}
}
