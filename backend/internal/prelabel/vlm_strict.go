package prelabel

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	xdraw "golang.org/x/image/draw"
	"golang.org/x/image/font"
	"golang.org/x/image/font/basicfont"
	"golang.org/x/image/math/fixed"
)

// DefaultIndustrialDefectTypes is the default closed defect type table from AUTOLABEL_PIPELINE_SPEC.md.
var DefaultIndustrialDefectTypes = []string{
	"边缘不完整/缺损",
	"凹陷",
	"磕碰",
	"开裂",
	"划痕",
	"脏污",
	"刮伤",
	"异物",
}

// StrictVLMSystemPromptBase is the fixed, battle-tested industrial surface inspection
// system prompt from AUTOLABEL_PIPELINE_SPEC.md Section 5.3. Users cannot overwrite these
// judgment rules; optional object descriptions are appended as "物体情况：<desc>".
const StrictVLMSystemPromptBase = `你是工业产品表面质检员。给你三张独立图片，每张左上角都有文字标签，请以标签为准：
IMAGE 1 = 正常 OK 参考图（无框）；
IMAGE 2 = 待检原图，绿框标出了标注框的位置；
IMAGE 3 = 从 IMAGE 2 绿框范围内裁出的局部图（原框大小，不扩边，图中没有任何框线）。
不要混淆三张图：IMAGE 1 是正常件，IMAGE 2 是带绿框的待检件，IMAGE 3 是绿框内的细节裁剪。

核心任务：只根据 IMAGE 3 判断这个标注框裁出的缺陷位置是否准确。
1) 如果 IMAGE 3 中确实存在真实缺陷，且缺陷主体位于裁剪区域内 → is_defect=true，并必须从给定类型表中选择最贴切的一项（不得留空、不得自造类型）；
2) 如果 IMAGE 3 中没有缺陷（只有正常纹理、光照反光、背景、台面、夹具），或者缺陷主要落在裁剪区域之外、被裁切掉 → is_defect=false（裁切位置不准或不是缺陷），该框应丢弃。
不要用 IMAGE 1 / IMAGE 2 的整图外观代替 IMAGE 3 作答；IMAGE 1 / IMAGE 2 只用于确认绿框位置。

另外两项辅助信息（不参与缺陷类型标签）：
- 对比 IMAGE 1 与 IMAGE 2，估计物体整体姿态：offset=none|slight|medium|large，rotation_deg=旋转角度（顺时针为正），shift=上/下/左/右/无；
- 判断 IMAGE 2 中物体是否完整：是否被画面截断或缺失大块；局部凹陷、划伤、脏污不算不完整。

只依据画面可见证据。凹陷、磕碰、划伤、脏污、开裂、缺口等局部形态或颜色异常都是真实缺陷，不要因为缺陷不明显、颜色接近正常表面或面积小就判为无缺陷。
如果你的缺陷结论不是基于 IMAGE 3，视为无效判断。`

const (
	ReviewProtocolStrict3Img  = "strict_3img"
	ReviewProtocolContext3Img = "context_3img"

	vlmBannerImage1        = "IMAGE 1 = OK REF (no box)"
	vlmBannerImage2        = "IMAGE 2 = TEST IMAGE, GREEN BOX = TARGET"
	vlmBannerImage3        = "IMAGE 3 = CROP OF GREEN BOX (no box)"
	vlmBannerContextImage1 = "IMAGE 1 = OK REF SAME REGION"
	vlmBannerContextImage2 = "IMAGE 2 = TEST IMAGE, GREEN BOX = TARGET"
	vlmBannerContextImage3 = "IMAGE 3 = 3X CONTEXT CROP, RED BOX = TARGET"
	vlmCropHeight          = 640
	vlmFullMaxSide         = 1024
	defaultCropExpand      = 3.0
	defaultMinCropPx       = 140
)

// ContextVLMSystemPromptBase is the industrial context-aware 3-image VLM system prompt
// validated for small edge chips, micro-cracks, and stains where zero-margin crops lose
// surrounding straight-edge context.
const ContextVLMSystemPromptBase = `你是工业产品表面质检员。给你三张独立图片，每张左上角都有文字标签，请以标签为准：
IMAGE 1 = 正常 OK 参考图在同一相对位置的局部上下文裁剪（用于对照正常边缘、倒角与反光）；
IMAGE 2 = 待检原图全图，绿框标出了候选目标的位置；
IMAGE 3 = 从 IMAGE 2 候选框中心按约 3 倍扩边裁出的局部上下文放大图，红框标出了待审核的目标位置，红框外保留了周围正常边缘/表面纹理作为参照。

核心任务：结合 IMAGE 3 红框内外上下文，并对照 IMAGE 1 正常同位区域，判断 IMAGE 3 红框处是否为真实表面/边缘缺陷：
1) 如果红框处确实存在真实缺陷（如边缘崩缺/磕伤、凹坑、黑点脏污、划痕、裂纹、电镀异常或明显异物，哪怕面积很小但与周围正常直边/正常反光有清晰异常差异）→ is_defect=true；
2) 如果红框处仅是正常表面纹理、正常高光反光、固定倒角阴影、台面背景或夹具，与 IMAGE 1 正常件特征一致 → is_defect=false。

另外两项辅助信息（不参与缺陷类型标签）：
- 对比整体画面估计物体姿态：offset=none|slight|medium|large，rotation_deg=旋转角度（顺时针为正），shift=上/下/左/右/无；
- 判断 IMAGE 2 中物体是否完整：是否被画面截断或缺失大块；局部磕伤、划痕、脏污不算不完整。

只依据画面可见证据并用简明中文写清判断理由，不得因缺陷面积小而轻易漏判。`

// ResolveDefectTypes returns a non-empty closed defect type table (falling back to DefaultIndustrialDefectTypes).
func ResolveDefectTypes(types []string) []string {
	out := make([]string, 0, len(types))
	seen := make(map[string]bool, len(types))
	for _, t := range types {
		clean := strings.TrimSpace(t)
		if clean == "" {
			continue
		}
		key := strings.ToLower(clean)
		if !seen[key] {
			seen[key] = true
			out = append(out, clean)
		}
	}
	if len(out) == 0 {
		out = append(out, DefaultIndustrialDefectTypes...)
	}
	return out
}

// BuildStrictVLMSystemPrompt builds the fixed system prompt with optional object context line.
func BuildStrictVLMSystemPrompt(objectContext string) string {
	ctx := strings.TrimSpace(objectContext)
	if ctx == "" {
		return StrictVLMSystemPromptBase
	}
	return StrictVLMSystemPromptBase + "\n物体情况：" + ctx
}

// BuildStrictVLMUserPrompt builds the programmatic user message with the closed defect type list.
func BuildStrictVLMUserPrompt(types []string) string {
	closed := ResolveDefectTypes(types)
	return fmt.Sprintf(`只依据 IMAGE 3（绿框内裁剪图）判断裁切位置是否准确、框内是否包含真实缺陷；IMAGE 1 / IMAGE 2 仅用于定位绿框和判断姿态/完整性，不能代替 IMAGE 3 判断缺陷。
类型表：%s。
输出严格 JSON：
{"is_defect": true 或 false, "type": "类型表中一项（非缺陷填空）", "reason": "一句话依据", "confidence": 0 到 1, "pose": {"offset": "none|slight|medium|large", "rotation_deg": 0, "shift": "上/下/左/右/无"}, "complete": {"complete": true 或 false, "missing_part": "缺失部位，完整则空"}}`,
		strings.Join(closed, "、"))
}

// BuildContextVLMSystemPrompt builds the context_3img system prompt with optional object context.
func BuildContextVLMSystemPrompt(objectContext string) string {
	ctx := strings.TrimSpace(objectContext)
	if ctx == "" {
		return ContextVLMSystemPromptBase
	}
	return ContextVLMSystemPromptBase + "\n物体情况：" + ctx
}

// BuildContextVLMUserPrompt builds the programmatic user message for context_3img review.
// When verifyOnly is true (preserve YOLO label or fixed Other leak-mining label), it skips
// forcing multi-class classification and focuses purely on true/false defect verification + Chinese rationale.
func BuildContextVLMUserPrompt(types []string, verifyOnly bool, upstreamLabel string) string {
	if verifyOnly {
		labelNote := ""
		if lbl := strings.TrimSpace(upstreamLabel); lbl != "" {
			labelNote = fmt.Sprintf("上游候选标签：%s（只需核验真伪并写明中文理由，无需强行改分类）。\n", lbl)
		}
		return labelNote + `请结合 IMAGE 3（3 倍扩边上下文图，红框为目标）与 IMAGE 1（同位正常 OK 局部参考）判断红框处是否为真实缺陷。
输出严格 JSON：
{"is_defect": true 或 false, "type": "疑似缺陷（非缺陷填空）", "reason": "一句话中文依据", "confidence": 0 到 1, "pose": {"offset": "none|slight|medium|large", "rotation_deg": 0, "shift": "上/下/左/右/无"}, "complete": {"complete": true 或 false, "missing_part": "缺失部位，完整则空"}}`
	}
	closed := ResolveDefectTypes(types)
	return fmt.Sprintf(`请结合 IMAGE 3（3 倍扩边上下文图，红框为目标）与 IMAGE 1（同位正常 OK 局部参考）判断红框处是否为真实缺陷，并从类型表中选择最贴切的一项。
类型表：%s。
输出严格 JSON：
{"is_defect": true 或 false, "type": "类型表中一项（非缺陷填空）", "reason": "一句话中文依据", "confidence": 0 到 1, "pose": {"offset": "none|slight|medium|large", "rotation_deg": 0, "shift": "上/下/左/右/无"}, "complete": {"complete": true 或 false, "missing_part": "缺失部位，完整则空"}}`,
		strings.Join(closed, "、"))
}

// BuildContextThreeImages constructs the context-aware 3-image set validated on small edge
// defects (e.g. 15–30px chips/cracks):
//   - IMAGE 1: Same relative region cropped from refImg (normal OK reference), no box clutter
//   - IMAGE 2: Full target image with GREEN box at exact target bbox
//   - IMAGE 3: Expanded context crop around target bbox (cropExpand x box size, >= minCropPx)
//     with a crisp RED box showing the target inside its surrounding straight-edge context.
func BuildContextThreeImages(targetImg, refImg image.Image, box Box, cropExpand float64, minCropPx int) (StrictThreeImageSet, error) {
	tb := targetImg.Bounds()
	w, h := tb.Dx(), tb.Dy()
	if w <= 0 || h <= 0 {
		return StrictThreeImageSet{}, fmt.Errorf("图片尺寸无效")
	}
	if cropExpand <= 0 || math.IsNaN(cropExpand) || math.IsInf(cropExpand, 0) {
		cropExpand = defaultCropExpand
	}
	cropExpand = clampFloat(cropExpand, 1.0, 8.0)
	if minCropPx <= 0 {
		minCropPx = defaultMinCropPx
	}
	minCropPx = clampInt(minCropPx, 48, 640)

	x1 := clampInt(int(math.Round(box.X1)), 0, w-1)
	y1 := clampInt(int(math.Round(box.Y1)), 0, h-1)
	x2 := clampInt(int(math.Round(box.X2)), x1+1, w)
	y2 := clampInt(int(math.Round(box.Y2)), y1+1, h)

	bw, bh := x2-x1, y2-y1
	sideW := min(w, max(minCropPx, int(math.Round(float64(bw)*cropExpand))))
	sideH := min(h, max(minCropPx, int(math.Round(float64(bh)*cropExpand))))
	cx := (x1 + x2) / 2
	cy := (y1 + y2) / 2
	cropX1 := clampInt(cx-sideW/2, 0, max(0, w-sideW))
	cropY1 := clampInt(cy-sideH/2, 0, max(0, h-sideH))
	cropX2 := min(w, cropX1+sideW)
	cropY2 := min(h, cropY1+sideH)
	cropRect := image.Rect(tb.Min.X+cropX1, tb.Min.Y+cropY1, tb.Min.X+cropX2, tb.Min.Y+cropY2)
	cw, ch := max(1, cropRect.Dx()), max(1, cropRect.Dy())

	targetH := vlmCropHeight
	targetW := max(1, int(math.Round(float64(cw)*float64(targetH)/float64(ch))))
	if targetW > 1920 {
		targetW = 1920
		targetH = max(64, int(math.Round(float64(ch)*float64(targetW)/float64(cw))))
	}

	// IMAGE 1: Same-relative-region OK reference crop.
	var im1RGBA *image.RGBA
	var im1Bytes []byte
	if refImg != nil {
		rb := refImg.Bounds()
		rw, rh := rb.Dx(), rb.Dy()
		if rw > 0 && rh > 0 {
			rcx1 := clampInt(int(math.Round(float64(cropX1)/float64(w)*float64(rw))), 0, rw-1)
			rcy1 := clampInt(int(math.Round(float64(cropY1)/float64(h)*float64(rh))), 0, rh-1)
			rcx2 := clampInt(int(math.Round(float64(cropX2)/float64(w)*float64(rw))), rcx1+1, rw)
			rcy2 := clampInt(int(math.Round(float64(cropY2)/float64(h)*float64(rh))), rcy1+1, rh)
			refRect := image.Rect(rb.Min.X+rcx1, rb.Min.Y+rcy1, rb.Min.X+rcx2, rb.Min.Y+rcy2)
			im1RGBA = image.NewRGBA(image.Rect(0, 0, targetW, targetH))
			xdraw.BiLinear.Scale(im1RGBA, im1RGBA.Bounds(), refImg, refRect, xdraw.Over, nil)
			drawImageBanner(im1RGBA, vlmBannerContextImage1)
			b, err := encodeJPEGBytes(im1RGBA, 90)
			if err != nil {
				return StrictThreeImageSet{}, err
			}
			im1Bytes = b
		}
	}

	// IMAGE 2: Full test image with GREEN box on exact target bbox.
	im2RGBA := resizeProportionalRGBA(targetImg, vlmFullMaxSide)
	sx := float64(im2RGBA.Bounds().Dx()) / float64(w)
	sy := float64(im2RGBA.Bounds().Dy()) / float64(h)
	gx1 := clampInt(int(math.Round(float64(x1)*sx)), 0, im2RGBA.Bounds().Dx()-1)
	gy1 := clampInt(int(math.Round(float64(y1)*sy)), 0, im2RGBA.Bounds().Dy()-1)
	gx2 := clampInt(int(math.Round(float64(x2)*sx)), gx1+1, im2RGBA.Bounds().Dx())
	gy2 := clampInt(int(math.Round(float64(y2)*sy)), gy1+1, im2RGBA.Bounds().Dy())
	drawRectOutline(im2RGBA, image.Rect(gx1, gy1, gx2, gy2), color.RGBA{R: 0, G: 220, B: 110, A: 255}, 3)
	drawImageBanner(im2RGBA, vlmBannerContextImage2)
	im2Bytes, err := encodeJPEGBytes(im2RGBA, 90)
	if err != nil {
		return StrictThreeImageSet{}, err
	}

	// IMAGE 3: 3x expanded context crop with crisp RED target box inside.
	im3RGBA := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
	xdraw.BiLinear.Scale(im3RGBA, im3RGBA.Bounds(), targetImg, cropRect, xdraw.Over, nil)
	rx1 := clampInt(int(math.Round(float64(x1-cropX1)/float64(cw)*float64(targetW))), 0, targetW-1)
	ry1 := clampInt(int(math.Round(float64(y1-cropY1)/float64(ch)*float64(targetH))), 0, targetH-1)
	rx2 := clampInt(int(math.Round(float64(x2-cropX1)/float64(cw)*float64(targetW))), rx1+1, targetW)
	ry2 := clampInt(int(math.Round(float64(y2-cropY1)/float64(ch)*float64(targetH))), ry1+1, targetH)
	drawRectOutline(im3RGBA, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)
	drawImageBanner(im3RGBA, vlmBannerContextImage3)
	im3Bytes, err := encodeJPEGBytes(im3RGBA, 92)
	if err != nil {
		return StrictThreeImageSet{}, err
	}

	panelImages := []*image.RGBA{}
	if im1RGBA != nil {
		panelImages = append(panelImages, im1RGBA)
	}
	panelImages = append(panelImages, im2RGBA, im3RGBA)
	panelBytes, _ := stitchHorizontalPanel(panelImages, 360)

	return StrictThreeImageSet{
		Image1OKRef:    im1Bytes,
		Image2TestBox:  im2Bytes,
		Image3CropOnly: im3Bytes,
		ReviewPanelJPG: panelBytes,
	}, nil
}

// StrictThreeImageSet holds the 3 separate JPEGs sent to the VLM and the stitched human-review panel JPEG.
type StrictThreeImageSet struct {
	Image1OKRef    []byte // nil if no OK reference available
	Image2TestBox  []byte
	Image3CropOnly []byte
	ReviewPanelJPG []byte // horizontal 3-image collage ONLY for UI/report inspection, never sent to VLM
}

// BuildStrictThreeImages constructs the 3 independent labeled images required by
// AUTOLABEL_PIPELINE_SPEC.md Section 5.2, plus a stitched review panel for human audit.
//
// Critical spec invariants:
//   - IMAGE 1: OK reference full image, NO box, banner "IMAGE 1 = OK REF (no box)"
//   - IMAGE 2: Test full image with GREEN box at exact bbox, banner "IMAGE 2 = TEST IMAGE, GREEN BOX = TARGET"
//   - IMAGE 3: STRICT exact original bbox crop (NO expansion, NO box lines), scaled to height 640px,
//     banner "IMAGE 3 = CROP OF GREEN BOX (no box)"
func BuildStrictThreeImages(targetImg, refImg image.Image, box Box) (StrictThreeImageSet, error) {
	tb := targetImg.Bounds()
	w, h := tb.Dx(), tb.Dy()
	if w <= 0 || h <= 0 {
		return StrictThreeImageSet{}, fmt.Errorf("图片尺寸无效")
	}

	x1 := clampInt(int(math.Round(box.X1)), 0, w-1)
	y1 := clampInt(int(math.Round(box.Y1)), 0, h-1)
	x2 := clampInt(int(math.Round(box.X2)), x1+1, w)
	y2 := clampInt(int(math.Round(box.Y2)), y1+1, h)

	// IMAGE 1: Nearest OK reference full image (no box) with top-left banner.
	var im1RGBA *image.RGBA
	var im1Bytes []byte
	if refImg != nil {
		im1RGBA = resizeProportionalRGBA(refImg, vlmFullMaxSide)
		drawImageBanner(im1RGBA, vlmBannerImage1)
		b, err := encodeJPEGBytes(im1RGBA, 90)
		if err != nil {
			return StrictThreeImageSet{}, err
		}
		im1Bytes = b
	}

	// IMAGE 2: Test full image with GREEN box drawn on original bbox (thickness scaled cleanly).
	im2RGBA := resizeProportionalRGBA(targetImg, vlmFullMaxSide)
	sx := float64(im2RGBA.Bounds().Dx()) / float64(w)
	sy := float64(im2RGBA.Bounds().Dy()) / float64(h)
	gx1 := clampInt(int(math.Round(float64(x1)*sx)), 0, im2RGBA.Bounds().Dx()-1)
	gy1 := clampInt(int(math.Round(float64(y1)*sy)), 0, im2RGBA.Bounds().Dy()-1)
	gx2 := clampInt(int(math.Round(float64(x2)*sx)), gx1+1, im2RGBA.Bounds().Dx())
	gy2 := clampInt(int(math.Round(float64(y2)*sy)), gy1+1, im2RGBA.Bounds().Dy())
	// Vivid bright green matching GREEN BOX specification.
	drawRectOutline(im2RGBA, image.Rect(gx1, gy1, gx2, gy2), color.RGBA{R: 0, G: 220, B: 110, A: 255}, 3)
	drawImageBanner(im2RGBA, vlmBannerImage2)
	im2Bytes, err := encodeJPEGBytes(im2RGBA, 90)
	if err != nil {
		return StrictThreeImageSet{}, err
	}

	// IMAGE 3: STRICT exact original bbox crop (no expansion, no box lines), height scaled to 640px.
	cropRect := image.Rect(tb.Min.X+x1, tb.Min.Y+y1, tb.Min.X+x2, tb.Min.Y+y2)
	cw, ch := cropRect.Dx(), cropRect.Dy()
	targetH := vlmCropHeight
	targetW := max(1, int(math.Round(float64(cw)*float64(targetH)/float64(max(1, ch)))))
	if targetW > 1920 {
		targetW = 1920
		targetH = max(64, int(math.Round(float64(ch)*float64(targetW)/float64(max(1, cw)))))
	}
	im3RGBA := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
	xdraw.BiLinear.Scale(im3RGBA, im3RGBA.Bounds(), targetImg, cropRect, xdraw.Over, nil)
	drawImageBanner(im3RGBA, vlmBannerImage3)
	im3Bytes, err := encodeJPEGBytes(im3RGBA, 92)
	if err != nil {
		return StrictThreeImageSet{}, err
	}

	// Stitched horizontal review panel for human audit ONLY (never sent to VLM).
	panelImages := []*image.RGBA{}
	if im1RGBA != nil {
		panelImages = append(panelImages, im1RGBA)
	}
	panelImages = append(panelImages, im2RGBA, im3RGBA)
	panelBytes, _ := stitchHorizontalPanel(panelImages, 360)

	return StrictThreeImageSet{
		Image1OKRef:    im1Bytes,
		Image2TestBox:  im2Bytes,
		Image3CropOnly: im3Bytes,
		ReviewPanelJPG: panelBytes,
	}, nil
}

func resizeProportionalRGBA(src image.Image, maxSide int) *image.RGBA {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	nw, nh := w, h
	if maxSide > 0 && (w > maxSide || h > maxSide) {
		scale := math.Min(float64(maxSide)/float64(w), float64(maxSide)/float64(h))
		nw = max(1, int(math.Round(float64(w)*scale)))
		nh = max(1, int(math.Round(float64(h)*scale)))
	}
	dst := image.NewRGBA(image.Rect(0, 0, nw, nh))
	xdraw.BiLinear.Scale(dst, dst.Bounds(), src, b, xdraw.Over, nil)
	return dst
}

func encodeJPEGBytes(img image.Image, quality int) ([]byte, error) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: quality}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// drawImageBanner draws a high-contrast dark label strip with crisp 2x bitmap ASCII text
// at the top-left of dst so the VLM unmistakably identifies IMAGE 1 / IMAGE 2 / IMAGE 3.
func drawImageBanner(dst *image.RGBA, label string) {
	if dst == nil || label == "" {
		return
	}
	b := dst.Bounds()
	// Render label onto a small 1x bitmap canvas, then scale 2x (or 1x for very narrow crops).
	textW := len(label)*7 + 8
	textH := 17
	tmp := image.NewRGBA(image.Rect(0, 0, textW, textH))
	fillSolid(tmp, color.RGBA{R: 12, G: 16, B: 24, A: 255})
	d := &font.Drawer{
		Dst:  tmp,
		Src:  image.NewUniform(color.RGBA{R: 255, G: 255, B: 255, A: 255}),
		Face: basicfont.Face7x13,
		Dot:  fixed.P(4, 13),
	}
	d.DrawString(label)

	scale := 2
	if b.Dx() < textW*2+8 {
		scale = 1
	}
	bw := min(b.Dx(), textW*scale)
	bh := min(b.Dy(), textH*scale)
	if bw <= 0 || bh <= 0 {
		return
	}
	srcW := min(textW, max(1, bw/scale))
	srcH := min(textH, max(1, bh/scale))
	xdraw.NearestNeighbor.Scale(dst, image.Rect(b.Min.X, b.Min.Y, b.Min.X+bw, b.Min.Y+bh), tmp, image.Rect(0, 0, srcW, srcH), xdraw.Over, nil)
}

func stitchHorizontalPanel(imgs []*image.RGBA, targetH int) ([]byte, error) {
	if len(imgs) == 0 {
		return nil, nil
	}
	gap := 8
	scaled := make([]*image.RGBA, 0, len(imgs))
	totalW := 0
	for _, im := range imgs {
		b := im.Bounds()
		w, h := b.Dx(), b.Dy()
		if w <= 0 || h <= 0 {
			continue
		}
		scale := float64(targetH) / float64(h)
		if float64(w)*scale > 640 {
			scale = 640.0 / float64(w)
		}
		drawW := max(1, int(math.Round(float64(w)*scale)))
		drawH := max(1, min(targetH, int(math.Round(float64(h)*scale))))
		boxW := max(48, drawW)
		dst := image.NewRGBA(image.Rect(0, 0, boxW, targetH))
		fillSolid(dst, color.RGBA{R: 18, G: 20, B: 26, A: 255})
		xOff := (boxW - drawW) / 2
		yOff := (targetH - drawH) / 2
		xdraw.BiLinear.Scale(dst, image.Rect(xOff, yOff, xOff+drawW, yOff+drawH), im, b, xdraw.Over, nil)
		scaled = append(scaled, dst)
		totalW += boxW
	}
	if len(scaled) == 0 {
		return nil, nil
	}
	totalW += (len(scaled) - 1) * gap
	canvas := image.NewRGBA(image.Rect(0, 0, totalW, targetH))
	fillSolid(canvas, color.RGBA{R: 18, G: 20, B: 26, A: 255})
	ox := 0
	for _, s := range scaled {
		xdraw.Copy(canvas, image.Pt(ox, 0), s, s.Bounds(), xdraw.Over, nil)
		ox += s.Bounds().Dx() + gap
	}
	return encodeJPEGBytes(canvas, 86)
}

// ComputeCompactVisualDescriptor extracts a fast L2-normalized 16x16 RGB+luminance-gradient
// feature vector in pure Go for fallback nearest-OK image selection when trainer DINOv2
// embeddings are unavailable (e.g. standalone VLM relabeling without an anomaly step).
func ComputeCompactVisualDescriptor(img image.Image) []float64 {
	const side = 16
	small := image.NewRGBA(image.Rect(0, 0, side, side))
	xdraw.BiLinear.Scale(small, small.Bounds(), img, img.Bounds(), xdraw.Over, nil)

	vec := make([]float64, 0, side*side*4)
	gray := make([]float64, side*side)
	for y := 0; y < side; y++ {
		for x := 0; x < side; x++ {
			c := small.RGBAAt(x, y)
			r := float64(c.R) / 255.0
			g := float64(c.G) / 255.0
			b := float64(c.B) / 255.0
			gray[y*side+x] = 0.299*r + 0.587*g + 0.114*b
			vec = append(vec, r, g, b)
		}
	}
	for y := 0; y < side; y++ {
		for x := 0; x < side; x++ {
			nx := min(side-1, x+1)
			ny := min(side-1, y+1)
			gx := gray[y*side+nx] - gray[y*side+x]
			gy := gray[ny*side+x] - gray[y*side+x]
			vec = append(vec, math.Sqrt(gx*gx+gy*gy))
		}
	}
	var normSq float64
	for _, v := range vec {
		normSq += v * v
	}
	norm := math.Sqrt(normSq)
	if norm > 1e-9 {
		for i := range vec {
			vec[i] /= norm
		}
	}
	return vec
}

func cosineSimFloat64(a, b []float64) float64 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	var dot float64
	for i := 0; i < n; i++ {
		dot += a[i] * b[i]
	}
	return dot
}

// ParseFlexibleIsDefect parses Spec Section 5.6 rule:
// is_defect ∈ {true, 1, "1", "true", "yes", "是", "有"} => true; everything else => false.
func ParseFlexibleIsDefect(raw any) bool {
	if raw == nil {
		return false
	}
	switch v := raw.(type) {
	case bool:
		return v
	case float64:
		return v == 1
	case int:
		return v == 1
	case int64:
		return v == 1
	case json.Number:
		return v.String() == "1"
	case string:
		s := strings.ToLower(strings.TrimSpace(v))
		return s == "true" || s == "1" || s == "yes" || s == "是" || s == "有"
	default:
		return false
	}
}

// ValidateClosedDefectType enforces Spec Section 5.6 closed defect type matching:
//  1. Exact case-insensitive match in types -> return table item
//  2. Substring/contains match (or slash-separated synonym match like "边缘缺损" ≈ "边缘不完整/缺损") -> return table item
//  3. No match -> return "未分类" (never invent classes)
func ValidateClosedDefectType(rawType string, types []string) string {
	closed := ResolveDefectTypes(types)
	clean := strings.TrimSpace(rawType)
	if clean == "" {
		return "未分类"
	}
	lowerClean := strings.ToLower(clean)

	// 1. Exact match
	for _, item := range closed {
		if strings.EqualFold(item, clean) {
			return item
		}
	}
	// 2. Direct contains (require >= 2 runes for substring matches to avoid 1-char false hits like "/" or "不")
	cleanLen := len([]rune(lowerClean))
	for _, item := range closed {
		li := strings.ToLower(item)
		liLen := len([]rune(li))
		if (liLen >= 2 && strings.Contains(lowerClean, li)) || (cleanLen >= 2 && strings.Contains(li, lowerClean)) {
			return item
		}
	}
	// 3. Slash/delimiter sub-term matching (e.g. "边缘缺损" matches "边缘不完整/缺损")
	for _, item := range closed {
		parts := strings.FieldsFunc(item, func(r rune) bool {
			return r == '/' || r == '／' || r == '、' || r == ',' || r == '，'
		})
		for _, p := range parts {
			lp := strings.ToLower(strings.TrimSpace(p))
			if len([]rune(lp)) >= 2 && (strings.Contains(lowerClean, lp) || (cleanLen >= 2 && strings.Contains(lp, lowerClean))) {
				return item
			}
		}
	}
	return "未分类"
}

type strictVLMRawAnswer struct {
	IsDefect   bool
	Type       string
	Reason     string
	Confidence float64
	Pose       *VLMPose
	Complete   *VLMComplete
	RawText    string
}

func parseFlexibleComplete(raw any) bool {
	if raw == nil {
		return true
	}
	if s, ok := raw.(string); ok {
		lower := strings.ToLower(strings.TrimSpace(s))
		if lower == "" || lower == "完整" || lower == "complete" || lower == "ok" || lower == "normal" {
			return true
		}
	}
	return ParseFlexibleIsDefect(raw)
}

func extractJSONObjectCandidates(s string) []string {
	var out []string
	depth := 0
	start := -1
	inStr := false
	escaped := false
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if inStr {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
			} else if ch == '"' {
				inStr = false
			}
			continue
		}
		switch ch {
		case '"':
			if depth > 0 {
				inStr = true
			}
		case '{':
			if depth == 0 {
				start = i
			}
			depth++
		case '}':
			if depth > 0 {
				depth--
				if depth == 0 && start >= 0 {
					out = append(out, s[start:i+1])
					start = -1
				}
			}
		}
	}
	return out
}

// ParseStrictVLMJSON parses the strict JSON object from raw VLM text.
// Requires an explicit non-nil "is_defect" field so malformed JSON triggers needs_review
// retention instead of silently dropping a defect box.
func ParseStrictVLMJSON(reply string) (strictVLMRawAnswer, error) {
	cleaned := cleanJSONText(reply)
	start := strings.IndexByte(cleaned, '{')
	end := strings.LastIndexByte(cleaned, '}')
	if start < 0 || end <= start {
		return strictVLMRawAnswer{RawText: reply}, fmt.Errorf("VLM 返回内容未包含合法 JSON 对象：%s", truncateString(reply, 200))
	}
	jsonPart := cleaned[start : end+1]

	var obj map[string]any
	parseErr := json.Unmarshal([]byte(jsonPart), &obj)
	if parseErr != nil || obj == nil {
		// Fallback: scan balanced top-level JSON objects in case stray braces appear before/after JSON.
		cands := extractJSONObjectCandidates(cleaned)
		var fallback map[string]any
		for i := len(cands) - 1; i >= 0; i-- {
			var m map[string]any
			if err := json.Unmarshal([]byte(cands[i]), &m); err == nil && m != nil {
				if _, ok := m["is_defect"]; ok {
					obj = m
					parseErr = nil
					break
				}
				if fallback == nil {
					fallback = m
				}
			}
		}
		if obj == nil && fallback != nil {
			obj = fallback
			parseErr = nil
		}
	}
	if parseErr != nil || obj == nil {
		return strictVLMRawAnswer{RawText: reply}, fmt.Errorf("VLM 返回 JSON 解析失败（%v）：%s", parseErr, truncateString(reply, 200))
	}

	rawIsDefect, hasIsDefect := obj["is_defect"]
	if !hasIsDefect || rawIsDefect == nil {
		return strictVLMRawAnswer{RawText: reply}, fmt.Errorf("VLM 返回 JSON 缺少必填字段 is_defect：%s", truncateString(reply, 200))
	}

	out := strictVLMRawAnswer{
		IsDefect: ParseFlexibleIsDefect(rawIsDefect),
		RawText:  reply,
	}
	if s, ok := obj["type"].(string); ok {
		out.Type = strings.TrimSpace(s)
	}
	if s, ok := obj["reason"].(string); ok {
		out.Reason = strings.TrimSpace(s)
	}
	out.Confidence = clampFloat(floatParamVal(obj, "confidence", 0.8), 0, 1)

	if rawPose, ok := obj["pose"].(map[string]any); ok {
		offset := strings.ToLower(strings.TrimSpace(strParam(rawPose, "offset", "none")))
		switch offset {
		case "none", "slight", "medium", "large":
		default:
			offset = "none"
		}
		rot := floatParamVal(rawPose, "rotation_deg", 0)
		shift := strings.TrimSpace(strParam(rawPose, "shift", "无"))
		if shift == "" {
			shift = "无"
		}
		out.Pose = &VLMPose{
			Offset:      offset,
			RotationDeg: math.Round(rot*10) / 10,
			Shift:       shift,
		}
	}

	if rawComp, ok := obj["complete"].(map[string]any); ok {
		isComplete := true
		if cv, exists := rawComp["complete"]; exists {
			isComplete = parseFlexibleComplete(cv)
		}
		missing := strings.TrimSpace(strParam(rawComp, "missing_part", ""))
		if isComplete {
			missing = ""
		}
		out.Complete = &VLMComplete{
			Complete:    isComplete,
			MissingPart: missing,
		}
	}

	return out, nil
}

func poseOffsetRank(offset string) int {
	switch strings.ToLower(strings.TrimSpace(offset)) {
	case "slight":
		return 1
	case "medium":
		return 2
	case "large":
		return 3
	default:
		return 0
	}
}

// AggregateImageFlags aggregates pose & completeness across all reviewed boxes in an image
// (taking the most severe across boxes) per AUTOLABEL_PIPELINE_SPEC.md Section 5.6:
//   - offset ∈ {medium, large} OR |rotation_deg| >= 8 -> red warning "倾斜 N°" (with shift if present)
//   - complete == false -> red warning "物品残缺" (with missing_part if present)
//
// These flags are image-level warnings ONLY and must NEVER be written into defect type/classes.
func AggregateImageFlags(records []VLMBoxRecord) ([]ImageFlag, *VLMPose, *VLMComplete) {
	var worstPose *VLMPose
	var worstComp *VLMComplete
	missingParts := []string{}
	seenMissing := map[string]bool{}

	for _, rec := range records {
		if rec.Pose != nil {
			if worstPose == nil {
				cp := *rec.Pose
				worstPose = &cp
			} else {
				curRank := poseOffsetRank(worstPose.Offset)
				newRank := poseOffsetRank(rec.Pose.Offset)
				if newRank > curRank {
					worstPose.Offset = rec.Pose.Offset
				}
				if math.Abs(rec.Pose.RotationDeg) > math.Abs(worstPose.RotationDeg) {
					worstPose.RotationDeg = rec.Pose.RotationDeg
				}
				if (worstPose.Shift == "" || worstPose.Shift == "无") && rec.Pose.Shift != "" && rec.Pose.Shift != "无" {
					worstPose.Shift = rec.Pose.Shift
				}
			}
		}
		if rec.Complete != nil {
			if worstComp == nil {
				cp := *rec.Complete
				worstComp = &cp
			}
			if !rec.Complete.Complete {
				worstComp.Complete = false
				mp := strings.TrimSpace(rec.Complete.MissingPart)
				if mp != "" && !seenMissing[mp] {
					seenMissing[mp] = true
					missingParts = append(missingParts, mp)
				}
			}
		}
	}
	if worstComp != nil && !worstComp.Complete && len(missingParts) > 0 {
		worstComp.MissingPart = strings.Join(missingParts, "、")
	}

	flags := []ImageFlag{}
	if worstPose != nil {
		rank := poseOffsetRank(worstPose.Offset)
		absRot := math.Abs(worstPose.RotationDeg)
		if rank >= 2 || absRot >= 8.0 {
			rot := math.Round(worstPose.RotationDeg*10) / 10
			var text string
			if absRot >= 0.5 {
				text = fmt.Sprintf("倾斜 %g°", rot)
			} else {
				text = fmt.Sprintf("姿态偏移（%s）", worstPose.Offset)
			}
			if worstPose.Shift != "" && worstPose.Shift != "无" {
				text += fmt.Sprintf("（向%s偏移）", worstPose.Shift)
			}
			flags = append(flags, ImageFlag{
				Kind:        "tilt",
				Text:        text,
				Offset:      worstPose.Offset,
				RotationDeg: &rot,
				Shift:       worstPose.Shift,
			})
		}
	}
	if worstComp != nil && !worstComp.Complete {
		text := "物品残缺"
		if worstComp.MissingPart != "" {
			text += fmt.Sprintf("（%s）", worstComp.MissingPart)
		}
		flags = append(flags, ImageFlag{
			Kind:        "incomplete",
			Text:        text,
			MissingPart: worstComp.MissingPart,
		})
	}
	return flags, worstPose, worstComp
}

// StrictVLMOptions holds resolved parameters for strict_3img and context_3img VLM review.
type StrictVLMOptions struct {
	Primary            VLMRuntimeConfig
	Cloud              *VLMRuntimeConfig
	CloudMode          string  // off | low | all
	CloudConfThreshold float64 // default 0.70
	ReviewProtocol     string  // strict_3img (default) | context_3img
	CropExpand         float64 // context_3img expansion ratio (default 3.0)
	MinCropPx          int     // context_3img minimum crop side in px (default 140)
	KeepRejected       bool    // when true (drop_rejected=false), preserve box & mark vlm_conflict
	PreserveLabel      bool    // when true, keep upstream box.Label (e.g. YOLO class) instead of re-classifying
	FixedLabel         string  // when non-empty (e.g. "Other"), assign this label on confirmed leaks without forcing multi-class taxonomy
	Types              []string
	ObjectContext      string
	Votes              int
	DisableThinking    bool
	MaxTokens          int
}

// reviewBoxStrict3Image runs the verified 3-image industrial VLM review (strict_3img or context_3img) with
// fixed system prompt, optional closed defect type table / verify-only mode, voting, optional cloud fallback,
// retry-once, and non-destructive parse-failure retention (ReviewStatusNeedsReview).
func (s *Service) reviewBoxStrict3Image(
	ctx context.Context,
	opts StrictVLMOptions,
	targetImg, refImg image.Image,
	okRefFile string,
	box Box,
	boxID int,
) (VLMBoxVerdict, VLMBoxRecord, []byte) {
	closedTypes := ResolveDefectTypes(opts.Types)
	protocol := strings.ToLower(strings.TrimSpace(opts.ReviewProtocol))
	if protocol == "" {
		protocol = ReviewProtocolStrict3Img
	}
	verifyOnly := opts.PreserveLabel || strings.TrimSpace(opts.FixedLabel) != ""
	var sysPrompt, usrPrompt string
	if protocol == ReviewProtocolContext3Img {
		sysPrompt = BuildContextVLMSystemPrompt(opts.ObjectContext)
		usrPrompt = BuildContextVLMUserPrompt(closedTypes, verifyOnly, box.Label)
	} else {
		sysPrompt = BuildStrictVLMSystemPrompt(opts.ObjectContext)
		usrPrompt = BuildStrictVLMUserPrompt(closedTypes)
	}

	bboxWH := [4]float64{
		math.Round(box.X1*100) / 100,
		math.Round(box.Y1*100) / 100,
		math.Round(math.Max(0, box.X2-box.X1)*100) / 100,
		math.Round(math.Max(0, box.Y2-box.Y1)*100) / 100,
	}

	var (
		imgSet StrictThreeImageSet
		err    error
	)
	if protocol == ReviewProtocolContext3Img {
		imgSet, err = BuildContextThreeImages(targetImg, refImg, box, opts.CropExpand, opts.MinCropPx)
	} else {
		imgSet, err = BuildStrictThreeImages(targetImg, refImg, box)
	}
	if err != nil {
		fallbackType := "未分类"
		if opts.PreserveLabel && strings.TrimSpace(box.Label) != "" {
			fallbackType = strings.TrimSpace(box.Label)
		} else if strings.TrimSpace(opts.FixedLabel) != "" {
			fallbackType = strings.TrimSpace(opts.FixedLabel)
		}
		rec := VLMBoxRecord{
			BoxID:        boxID,
			BBox:         bboxWH,
			IsDefect:     true,
			Status:       ReviewStatusNeedsReview,
			Type:         fallbackType,
			Reason:       "构造三图送审素材失败，已保留待人工复核：" + err.Error(),
			OKRefFile:    okRefFile,
			SystemPrompt: sysPrompt,
			UserPrompt:   usrPrompt,
			Error:        err.Error(),
		}
		verdict := VLMBoxVerdict{
			IsDefect:     true,
			Type:         fallbackType,
			Reason:       rec.Reason,
			Confidence:   0,
			Consistency:  0,
			Votes:        0,
			ReviewStatus: ReviewStatusNeedsReview,
		}
		return verdict, rec, nil
	}

	imgsB64 := make([]string, 0, 3)
	if len(imgSet.Image1OKRef) > 0 {
		imgsB64 = append(imgsB64, base64.StdEncoding.EncodeToString(imgSet.Image1OKRef))
	}
	imgsB64 = append(imgsB64,
		base64.StdEncoding.EncodeToString(imgSet.Image2TestBox),
		base64.StdEncoding.EncodeToString(imgSet.Image3CropOnly),
	)

	votes := opts.Votes
	if votes < 1 {
		votes = 1
	}
	if votes > 5 {
		votes = 5
	}
	maxTokens := opts.MaxTokens
	if maxTokens < 600 {
		maxTokens = 600
	}
	cloudMode := strings.ToLower(strings.TrimSpace(opts.CloudMode))
	if cloudMode == "" {
		cloudMode = "off"
	}
	cloudConfThr := opts.CloudConfThreshold
	if cloudConfThr <= 0 || cloudConfThr > 1 {
		cloudConfThr = 0.70
	}

	callOnceWithRetry := func(cfg VLMRuntimeConfig) (strictVLMRawAnswer, error) {
		var lastErr error
		var lastReply string
		for attempt := 0; attempt < 2; attempt++ {
			reply, callErr := s.callVLMAPIWithSystem(ctx, cfg, sysPrompt, usrPrompt, imgsB64, maxTokens, opts.DisableThinking)
			if callErr != nil {
				lastErr = callErr
				if ctx.Err() != nil {
					break
				}
				continue
			}
			lastReply = reply
			parsed, parseErr := ParseStrictVLMJSON(reply)
			if parseErr != nil {
				lastErr = parseErr
				continue
			}
			return parsed, nil
		}
		return strictVLMRawAnswer{RawText: lastReply}, lastErr
	}

	runVoting := func(cfg VLMRuntimeConfig) ([]strictVLMRawAnswer, string, error) {
		var answers []strictVLMRawAnswer
		var lastRaw string
		var lastErr error
		for i := 0; i < votes; i++ {
			if ctx.Err() != nil {
				break
			}
			ans, aerr := callOnceWithRetry(cfg)
			if ans.RawText != "" {
				lastRaw = ans.RawText
			}
			if aerr != nil {
				lastErr = aerr
				if ctx.Err() != nil {
					break
				}
				continue
			}
			answers = append(answers, ans)
		}
		if len(answers) == 0 {
			return nil, lastRaw, lastErr
		}
		return answers, lastRaw, nil
	}

	useCloudDirect := cloudMode == "all" && opts.Cloud != nil
	usedCloud := false
	var answers []strictVLMRawAnswer
	var lastRaw string
	var runErr error

	if useCloudDirect {
		usedCloud = true
		answers, lastRaw, runErr = runVoting(*opts.Cloud)
	} else {
		answers, lastRaw, runErr = runVoting(opts.Primary)
	}

	// Evaluate primary voting outcome to see if cloud_mode == "low" should escalate.
	aggregateAnswers := func(list []strictVLMRawAnswer) (isDef bool, chosen strictVLMRawAnswer, avgConf, consistency float64, validatedType string) {
		defVotes := 0
		for _, a := range list {
			if a.IsDefect {
				defVotes++
			}
		}
		if len(list) == 2 {
			isDef = defVotes == 2
		} else {
			isDef = defVotes > len(list)/2
		}
		agreed := 0
		var confSum float64
		hasChosen := false
		for _, a := range list {
			if a.IsDefect == isDef {
				agreed++
				confSum += a.Confidence
				if !hasChosen || a.Confidence > chosen.Confidence {
					chosen = a
					hasChosen = true
				}
			}
		}
		if !hasChosen && len(list) > 0 {
			chosen = list[0]
		}
		if agreed > 0 {
			avgConf = confSum / float64(agreed)
		} else {
			avgConf = chosen.Confidence
		}
		consistency = float64(agreed) / float64(max(1, len(list)))
		if isDef {
			type typeStat struct {
				count   int
				confSum float64
				maxConf float64
				bestAns strictVLMRawAnswer
			}
			stats := map[string]*typeStat{}
			for _, a := range list {
				if !a.IsDefect {
					continue
				}
				vt := ValidateClosedDefectType(a.Type, closedTypes)
				st := stats[vt]
				if st == nil {
					st = &typeStat{maxConf: -1}
					stats[vt] = st
				}
				st.count++
				st.confSum += a.Confidence
				if a.Confidence > st.maxConf {
					st.maxConf = a.Confidence
					st.bestAns = a
				}
			}
			var bestType string
			var bestStat *typeStat
			for t, st := range stats {
				if bestStat == nil {
					bestType = t
					bestStat = st
					continue
				}
				if bestType == "未分类" && t != "未分类" {
					bestType = t
					bestStat = st
					continue
				}
				if bestType != "未分类" && t == "未分类" {
					continue
				}
				if st.count > bestStat.count ||
					(st.count == bestStat.count && st.confSum > bestStat.confSum) ||
					(st.count == bestStat.count && st.confSum == bestStat.confSum && st.maxConf > bestStat.maxConf) ||
					(st.count == bestStat.count && st.confSum == bestStat.confSum && st.maxConf == bestStat.maxConf && t < bestType) {
					bestType = t
					bestStat = st
				}
			}
			if bestStat != nil {
				validatedType = bestType
				chosen = bestStat.bestAns
			} else {
				validatedType = ValidateClosedDefectType(chosen.Type, closedTypes)
			}
		}
		return
	}

	if !useCloudDirect && cloudMode == "low" && opts.Cloud != nil && ctx.Err() == nil {
		shouldEscalate := len(answers) == 0
		if !shouldEscalate {
			isDef, _, avgConf, consistency, vType := aggregateAnswers(answers)
			if avgConf < cloudConfThr || consistency < 1.0 || (!verifyOnly && isDef && vType == "未分类") {
				shouldEscalate = true
			}
		}
		if shouldEscalate {
			if cloudAns, cloudRaw, cerr := runVoting(*opts.Cloud); cerr == nil && len(cloudAns) > 0 {
				usedCloud = true
				answers = cloudAns
				lastRaw = cloudRaw
				runErr = nil
			}
		}
	}

	// Spec 5.5: on persistent parse/network failure, RETAIN box and mark needs_review (do NOT delete!).
	if len(answers) == 0 {
		errText := "VLM 调用或 JSON 解析失败"
		if runErr != nil {
			errText = runErr.Error()
		}
		fallbackType := "未分类"
		if opts.PreserveLabel && strings.TrimSpace(box.Label) != "" {
			fallbackType = strings.TrimSpace(box.Label)
		} else if strings.TrimSpace(opts.FixedLabel) != "" {
			fallbackType = strings.TrimSpace(opts.FixedLabel)
		}
		rec := VLMBoxRecord{
			BoxID:        boxID,
			BBox:         bboxWH,
			IsDefect:     true,
			Status:       ReviewStatusNeedsReview,
			Type:         fallbackType,
			Confidence:   0,
			Reason:       "VLM 解析/调用失败，已保留待人工复核：" + truncateString(errText, 180),
			OKRefFile:    okRefFile,
			SystemPrompt: sysPrompt,
			UserPrompt:   usrPrompt,
			RawReply:     lastRaw,
			UsedCloud:    usedCloud,
			Votes:        votes,
			Error:        errText,
		}
		verdict := VLMBoxVerdict{
			IsDefect:     true,
			Type:         fallbackType,
			Reason:       rec.Reason,
			Confidence:   0,
			Consistency:  0,
			Votes:        votes,
			ReviewStatus: ReviewStatusNeedsReview,
			UsedCloud:    usedCloud,
		}
		return verdict, rec, imgSet.ReviewPanelJPG
	}

	isDef, chosen, avgConf, consistency, vType := aggregateAnswers(answers)
	avgConf = math.Round(clampFloat(avgConf, 0, 1)*10000) / 10000
	consistency = math.Round(consistency*1000) / 1000

	status := ReviewStatusVLMDropped
	if isDef {
		if opts.PreserveLabel && strings.TrimSpace(box.Label) != "" {
			vType = strings.TrimSpace(box.Label)
			status = ReviewStatusVLMLabeled
		} else if fixedLbl := strings.TrimSpace(opts.FixedLabel); fixedLbl != "" {
			vType = fixedLbl
			status = ReviewStatusVLMLabeled
		} else if vType == "未分类" {
			status = ReviewStatusNeedsReview
		} else {
			status = ReviewStatusVLMLabeled
		}
	} else if opts.KeepRejected {
		// drop_rejected=false conflict marking: retain original box & class, flag as vlm_conflict.
		status = ReviewStatusVLMConflict
		if strings.TrimSpace(box.Label) != "" {
			vType = strings.TrimSpace(box.Label)
		}
	}

	rec := VLMBoxRecord{
		BoxID:        boxID,
		BBox:         bboxWH,
		IsDefect:     isDef,
		Status:       status,
		Type:         vType,
		Confidence:   avgConf,
		Reason:       chosen.Reason,
		Pose:         chosen.Pose,
		Complete:     chosen.Complete,
		OKRefFile:    okRefFile,
		SystemPrompt: sysPrompt,
		UserPrompt:   usrPrompt,
		RawReply:     chosen.RawText,
		UsedCloud:    usedCloud,
		Votes:        len(answers),
	}
	verdict := VLMBoxVerdict{
		IsDefect:     isDef,
		Type:         vType,
		TypeRaw:      chosen.Type,
		Reason:       chosen.Reason,
		Confidence:   avgConf,
		Consistency:  consistency,
		Votes:        len(answers),
		ReviewStatus: status,
		Pose:         chosen.Pose,
		Complete:     chosen.Complete,
		UsedCloud:    usedCloud,
	}
	return verdict, rec, imgSet.ReviewPanelJPG
}

// applyStrictVLMVerdict applies a VLMBoxVerdict onto a candidate box respecting
// drop_rejected=false (KeepRejected -> keep box & original label with ReviewStatusVLMConflict),
// PreserveLabel (keep upstream YOLO label & score), and FixedLabel (e.g. "Other").
func applyStrictVLMVerdict(b Box, verdict VLMBoxVerdict, opts StrictVLMOptions) (nb Box, accepted, rejected, needsReview bool) {
	nb = b
	vcp := verdict
	nb.VLM = &vcp
	nb.ReviewStatus = verdict.ReviewStatus

	switch {
	case verdict.ReviewStatus == ReviewStatusNeedsReview:
		nb.Rejected = false
		if !opts.PreserveLabel && verdict.Type != "" {
			nb.Label = verdict.Type
		}
		return nb, true, false, true
	case verdict.IsDefect:
		nb.Rejected = false
		if opts.PreserveLabel && strings.TrimSpace(b.Label) != "" {
			nb.Label = strings.TrimSpace(b.Label)
			// Preserve upstream YOLO confidence score when verifying existing YOLO boxes.
		} else {
			if verdict.Type != "" {
				nb.Label = verdict.Type
			}
			nb.Score = verdict.Confidence
		}
		return nb, true, false, false
	case opts.KeepRejected || verdict.ReviewStatus == ReviewStatusVLMConflict:
		// Never delete or drop the original box when drop_rejected=false; mark conflict for review.
		nb.Rejected = false
		nb.ReviewStatus = ReviewStatusVLMConflict
		vcp.ReviewStatus = ReviewStatusVLMConflict
		nb.VLM = &vcp
		return nb, true, false, true
	default:
		nb.Rejected = true
		return nb, false, true, false
	}
}

// callVLMAPIWithSystem sends system + user multimodal messages to OpenAI-compatible or Anthropic
// endpoints with temperature=0.1 and optional thinking disabled (enable_thinking=false).
func (s *Service) callVLMAPIWithSystem(
	ctx context.Context,
	cfg VLMRuntimeConfig,
	systemPrompt, userPrompt string,
	imagesB64 []string,
	maxTokens int,
	disableThinking bool,
) (string, error) {
	reply, statusCode, err := s.doVLMAPIWithSystem(ctx, cfg, systemPrompt, userPrompt, imagesB64, maxTokens, disableThinking)
	// Some strict OpenAI/FastAPI/vLLM providers reject extra keys like enable_thinking / chat_template_kwargs with HTTP 400 or 422.
	if err != nil && disableThinking && cfg.Protocol != ProtocolAnthropic && ctx.Err() == nil &&
		(statusCode == http.StatusBadRequest || statusCode == http.StatusUnprocessableEntity) {
		reply2, _, err2 := s.doVLMAPIWithSystem(ctx, cfg, systemPrompt, userPrompt, imagesB64, maxTokens, false)
		if err2 == nil {
			return reply2, nil
		}
	}
	return reply, err
}

func (s *Service) doVLMAPIWithSystem(
	ctx context.Context,
	cfg VLMRuntimeConfig,
	systemPrompt, userPrompt string,
	imagesB64 []string,
	maxTokens int,
	disableThinking bool,
) (string, int, error) {
	if maxTokens <= 0 {
		maxTokens = 600
	}
	timeout := time.Duration(cfg.TimeoutSeconds) * time.Second
	if timeout <= 0 {
		timeout = defaultVLMTimeout * time.Second
	}
	client := s.httpClient
	if client == nil {
		client = &http.Client{Timeout: timeout}
	} else {
		c := *client
		c.Timeout = timeout
		client = &c
	}

	var endpoint string
	var bodyBytes []byte
	var err error
	if cfg.Protocol == ProtocolAnthropic {
		endpoint = strings.TrimRight(cfg.APIBase, "/") + "/v1/messages"
		if strings.HasSuffix(strings.TrimRight(cfg.APIBase, "/"), "/v1") {
			endpoint = strings.TrimRight(cfg.APIBase, "/") + "/messages"
		}
		content := []map[string]any{}
		for _, img := range imagesB64 {
			if img == "" {
				continue
			}
			content = append(content, map[string]any{
				"type": "image",
				"source": map[string]any{
					"type":       "base64",
					"media_type": "image/jpeg",
					"data":       img,
				},
			})
		}
		content = append(content, map[string]any{"type": "text", "text": userPrompt})
		payload := map[string]any{
			"model":       cfg.Model,
			"max_tokens":  maxTokens,
			"temperature": 0.1,
			"messages":    []map[string]any{{"role": "user", "content": content}},
		}
		if strings.TrimSpace(systemPrompt) != "" {
			payload["system"] = systemPrompt
		}
		bodyBytes, err = json.Marshal(payload)
	} else {
		endpoint = strings.TrimRight(cfg.APIBase, "/") + "/chat/completions"
		content := []map[string]any{}
		for _, img := range imagesB64 {
			if img == "" {
				continue
			}
			content = append(content, map[string]any{
				"type": "image_url",
				"image_url": map[string]any{
					"url": "data:image/jpeg;base64," + img,
				},
			})
		}
		content = append(content, map[string]any{"type": "text", "text": userPrompt})
		msgs := make([]map[string]any, 0, 2)
		if strings.TrimSpace(systemPrompt) != "" {
			msgs = append(msgs, map[string]any{"role": "system", "content": systemPrompt})
		}
		msgs = append(msgs, map[string]any{"role": "user", "content": content})
		payload := map[string]any{
			"model":       cfg.Model,
			"temperature": 0.1,
			"max_tokens":  maxTokens,
			"messages":    msgs,
		}
		if disableThinking {
			payload["enable_thinking"] = false
			payload["chat_template_kwargs"] = map[string]any{"enable_thinking": false}
		}
		bodyBytes, err = json.Marshal(payload)
	}
	if err != nil {
		return "", 0, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", 0, fmt.Errorf("构造 VLM 请求失败：%w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.Protocol == ProtocolAnthropic {
		if cfg.APIKey != "" {
			req.Header.Set("x-api-key", cfg.APIKey)
		}
		req.Header.Set("anthropic-version", "2023-06-01")
	} else if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", 0, fmt.Errorf("调用 VLM 接口失败：%w", err)
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", resp.StatusCode, fmt.Errorf("读取 VLM 响应失败：%w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", resp.StatusCode, fmt.Errorf("VLM 接口返回 HTTP %d：%s", resp.StatusCode, truncateString(string(respBody), 300))
	}

	if cfg.Protocol == ProtocolAnthropic {
		var parsed struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(respBody, &parsed); err != nil {
			return "", resp.StatusCode, fmt.Errorf("解析 Anthropic 响应失败：%w", err)
		}
		var sb strings.Builder
		for _, c := range parsed.Content {
			if c.Type == "text" {
				sb.WriteString(c.Text)
			}
		}
		return strings.TrimSpace(sb.String()), resp.StatusCode, nil
	}

	var parsed struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          any    `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return "", resp.StatusCode, fmt.Errorf("解析 OpenAI 兼容响应失败：%w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", resp.StatusCode, fmt.Errorf("VLM 响应中没有 choices 内容")
	}
	choice := parsed.Choices[0]
	var textOut string
	switch v := choice.Message.Content.(type) {
	case string:
		textOut = strings.TrimSpace(v)
	case []any:
		var sb strings.Builder
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				if txt, ok := m["text"].(string); ok {
					sb.WriteString(txt)
				}
			}
		}
		textOut = strings.TrimSpace(sb.String())
	case nil:
		if choice.FinishReason == "length" || strings.TrimSpace(choice.Message.ReasoningContent) != "" {
			return "", resp.StatusCode, fmt.Errorf("VLM 思考过程耗尽输出长度（finish_reason=%s），请关闭思考模式或提高 max_tokens", choice.FinishReason)
		}
		return "", resp.StatusCode, fmt.Errorf("VLM 响应内容为空")
	default:
		return "", resp.StatusCode, fmt.Errorf("无法识别 VLM 响应内容格式")
	}
	if textOut == "" && (choice.FinishReason == "length" || strings.TrimSpace(choice.Message.ReasoningContent) != "") {
		return "", resp.StatusCode, fmt.Errorf("VLM 思考过程耗尽输出长度（finish_reason=%s），请关闭思考模式或提高 max_tokens", choice.FinishReason)
	}
	return textOut, resp.StatusCode, nil
}
