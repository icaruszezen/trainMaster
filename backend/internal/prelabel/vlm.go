package prelabel

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"io"
	"math"
	"net/http"
	"regexp"
	"strings"
	"time"

	_ "golang.org/x/image/bmp"
	xdraw "golang.org/x/image/draw"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

// vlmPanelSize is the square side (px) of each panel in the 3-panel comparison image.
const vlmPanelSize = 384

// vlmDirectMaxSide is the max side length (px) when encoding full images for direct VLM detection/grounding.
const vlmDirectMaxSide = 1280

var (
	thinkTagRe         = regexp.MustCompile(`(?is)<think>.*?</think>`)
	thoughtTagRe       = regexp.MustCompile(`(?is)<thought>.*?</thought>`)
	unclosedThinkEndRe = regexp.MustCompile(`(?is)^.*</think>`)
	unclosedThoughtRe  = regexp.MustCompile(`(?is)^.*</thought>`)
)

// stripThinkBlocks removes <think>...</think> and <thought>...</thought> reasoning
// preambles emitted by Thinking VLMs (Qwen3.5, Gemma 4, GLM-4.6V, etc.) before JSON parsing.
func stripThinkBlocks(raw string) string {
	s := thinkTagRe.ReplaceAllString(raw, "")
	s = thoughtTagRe.ReplaceAllString(s, "")
	// Handle occasional unclosed opening tag before final JSON if a provider trimmed the opening tag.
	s = unclosedThinkEndRe.ReplaceAllString(s, "")
	s = unclosedThoughtRe.ReplaceAllString(s, "")
	return strings.TrimSpace(s)
}

// decodeImageBytes decodes standard image formats supported by trainMaster.
func decodeImageBytes(data []byte) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("无法解码图片：%w", err)
	}
	return img, nil
}

// encodeProportionalJPEG encodes img preserving exact aspect ratio (no letterbox padding)
// scaled down if max(w,h) > maxSide, so normalized [0,1000] / [0,1] coordinates map linearly to original pixels.
func encodeProportionalJPEG(img image.Image, maxSide int) ([]byte, error) {
	data, _, _, err := encodeProportionalJPEGWithSize(img, maxSide)
	return data, err
}

// encodeProportionalJPEGWithSize encodes img proportionally and also returns the actual
// encoded (sentW, sentH) pixel dimensions so callers can accurately rescale pixel-space VLM outputs.
func encodeProportionalJPEGWithSize(img image.Image, maxSide int) ([]byte, int, int, error) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, 0, 0, fmt.Errorf("图片尺寸无效")
	}
	target := img
	sentW, sentH := w, h
	if maxSide > 0 && (w > maxSide || h > maxSide) {
		scale := math.Min(float64(maxSide)/float64(w), float64(maxSide)/float64(h))
		sentW = max(1, int(math.Round(float64(w)*scale)))
		sentH = max(1, int(math.Round(float64(h)*scale)))
		dst := image.NewRGBA(image.Rect(0, 0, sentW, sentH))
		xdraw.BiLinear.Scale(dst, dst.Bounds(), img, b, xdraw.Over, nil)
		target = dst
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, target, &jpeg.Options{Quality: 90}); err != nil {
		return nil, 0, 0, err
	}
	return buf.Bytes(), sentW, sentH, nil
}

// buildReviewPanel builds a JPEG image for VLM inspection:
//   - If refImg != nil: 3-panel side-by-side layout matching 预标注.md:
//     [Left: target ROI crop with box highlight | Mid: same-region OK reference crop | Right: full target image with box location]
//   - If refImg == nil: 2-panel layout [Left: target ROI crop with box highlight | Right: full target image with box location]
func buildReviewPanel(targetImg, refImg image.Image, box Box) ([]byte, error) {
	panels, err := buildReviewPanelImages(targetImg, refImg, box, vlmPanelSize)
	if err != nil {
		return nil, err
	}
	gap := 8
	totalW := len(panels)*vlmPanelSize + (len(panels)-1)*gap
	canvas := image.NewRGBA(image.Rect(0, 0, totalW, vlmPanelSize))
	fillSolid(canvas, color.RGBA{R: 24, G: 24, B: 27, A: 255})
	for i, p := range panels {
		ox := i * (vlmPanelSize + gap)
		xdraw.Copy(canvas, image.Pt(ox, 0), p, p.Bounds(), xdraw.Over, nil)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, canvas, &jpeg.Options{Quality: 88}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// buildReviewMultiImages encodes each review panel as a separate higher-res (512px) JPEG
// for native multi-image VLMs (Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V).
func buildReviewMultiImages(targetImg, refImg image.Image, box Box) ([][]byte, error) {
	panels, err := buildReviewPanelImages(targetImg, refImg, box, 512)
	if err != nil {
		return nil, err
	}
	out := make([][]byte, 0, len(panels))
	for _, p := range panels {
		var buf bytes.Buffer
		if err := jpeg.Encode(&buf, p, &jpeg.Options{Quality: 90}); err != nil {
			return nil, err
		}
		out = append(out, buf.Bytes())
	}
	return out, nil
}

func buildReviewPanelImages(targetImg, refImg image.Image, box Box, sidePx int) ([]*image.RGBA, error) {
	tb := targetImg.Bounds()
	w, h := tb.Dx(), tb.Dy()
	if w <= 0 || h <= 0 {
		return nil, fmt.Errorf("图片尺寸无效")
	}
	x1 := clampInt(int(math.Round(box.X1)), 0, w-1)
	y1 := clampInt(int(math.Round(box.Y1)), 0, h-1)
	x2 := clampInt(int(math.Round(box.X2)), x1+1, w)
	y2 := clampInt(int(math.Round(box.Y2)), y1+1, h)

	// Expand crop to square context around box (2.2x box side, min 96px) for visual clarity.
	bw, bh := x2-x1, y2-y1
	side := max(max(bw, bh)*22/10, 96)
	cx, cy := (x1+x2)/2, (y1+y2)/2
	cropX1 := clampInt(cx-side/2, 0, max(0, w-side))
	cropY1 := clampInt(cy-side/2, 0, max(0, h-side))
	cropX2 := min(w, cropX1+side)
	cropY2 := min(h, cropY1+side)
	cropRect := image.Rect(tb.Min.X+cropX1, tb.Min.Y+cropY1, tb.Min.X+cropX2, tb.Min.Y+cropY2)

	left := scaleToSquare(targetImg, cropRect, sidePx)
	rx1 := int(float64(x1-cropX1) / float64(max(1, cropX2-cropX1)) * float64(sidePx))
	ry1 := int(float64(y1-cropY1) / float64(max(1, cropY2-cropY1)) * float64(sidePx))
	rx2 := int(float64(x2-cropX1) / float64(max(1, cropX2-cropX1)) * float64(sidePx))
	ry2 := int(float64(y2-cropY1) / float64(max(1, cropY2-cropY1)) * float64(sidePx))
	drawRectOutline(left, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)

	right := scaleLetterbox(targetImg, sidePx)
	fx1, fy1, fx2, fy2 := mapLetterboxRect(w, h, sidePx, x1, y1, x2, y2)
	drawRectOutline(right, image.Rect(fx1, fy1, fx2, fy2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)

	panels := []*image.RGBA{left}
	if refImg != nil {
		rb := refImg.Bounds()
		rw, rh := rb.Dx(), rb.Dy()
		if rw > 0 && rh > 0 {
			rcx1 := clampInt(int(float64(cropX1)/float64(w)*float64(rw)), 0, rw-1)
			rcy1 := clampInt(int(float64(cropY1)/float64(h)*float64(rh)), 0, rh-1)
			rcx2 := clampInt(int(float64(cropX2)/float64(w)*float64(rw)), rcx1+1, rw)
			rcy2 := clampInt(int(float64(cropY2)/float64(h)*float64(rh)), rcy1+1, rh)
			mid := scaleToSquare(refImg, image.Rect(rb.Min.X+rcx1, rb.Min.Y+rcy1, rb.Min.X+rcx2, rb.Min.Y+rcy2), sidePx)
			drawRectOutline(mid, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 34, G: 197, B: 94, A: 255}, 2)
			panels = append(panels, mid)
		}
	}
	panels = append(panels, right)
	return panels, nil
}

// buildWholeImagePanel renders the full target image (and optional OK reference side-by-side) for whole-image VLM review.
func buildWholeImagePanel(targetImg, refImg image.Image) ([]byte, error) {
	side := 640
	left := scaleLetterbox(targetImg, side)
	panels := []*image.RGBA{left}
	if refImg != nil {
		panels = append(panels, scaleLetterbox(refImg, side))
	}
	gap := 8
	totalW := len(panels)*side + (len(panels)-1)*gap
	canvas := image.NewRGBA(image.Rect(0, 0, totalW, side))
	fillSolid(canvas, color.RGBA{R: 24, G: 24, B: 27, A: 255})
	for i, p := range panels {
		ox := i * (side + gap)
		xdraw.Copy(canvas, image.Pt(ox, 0), p, p.Bounds(), xdraw.Over, nil)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, canvas, &jpeg.Options{Quality: 88}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func scaleToSquare(src image.Image, srcRect image.Rectangle, side int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, side, side))
	xdraw.BiLinear.Scale(dst, dst.Bounds(), src, srcRect, xdraw.Over, nil)
	return dst
}

func scaleLetterbox(src image.Image, side int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, side, side))
	fillSolid(dst, color.RGBA{R: 15, G: 23, B: 42, A: 255})
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return dst
	}
	scale := math.Min(float64(side)/float64(w), float64(side)/float64(h))
	nw := max(1, int(math.Round(float64(w)*scale)))
	nh := max(1, int(math.Round(float64(h)*scale)))
	ox := (side - nw) / 2
	oy := (side - nh) / 2
	xdraw.BiLinear.Scale(dst, image.Rect(ox, oy, ox+nw, oy+nh), src, b, xdraw.Over, nil)
	return dst
}

func mapLetterboxRect(w, h, side, x1, y1, x2, y2 int) (int, int, int, int) {
	scale := math.Min(float64(side)/float64(w), float64(side)/float64(h))
	nw := int(math.Round(float64(w) * scale))
	nh := int(math.Round(float64(h) * scale))
	ox := (side - nw) / 2
	oy := (side - nh) / 2
	return ox + int(math.Round(float64(x1)*scale)),
		oy + int(math.Round(float64(y1)*scale)),
		ox + int(math.Round(float64(x2)*scale)),
		oy + int(math.Round(float64(y2)*scale))
}

func fillSolid(dst *image.RGBA, c color.RGBA) {
	b := dst.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			dst.SetRGBA(x, y, c)
		}
	}
}

func drawRectOutline(dst *image.RGBA, r image.Rectangle, c color.RGBA, thickness int) {
	b := dst.Bounds()
	x1 := clampInt(r.Min.X, b.Min.X, b.Max.X-1)
	y1 := clampInt(r.Min.Y, b.Min.Y, b.Max.Y-1)
	x2 := clampInt(r.Max.X, x1+1, b.Max.X)
	y2 := clampInt(r.Max.Y, y1+1, b.Max.Y)
	for t := 0; t < thickness; t++ {
		for x := x1; x < x2; x++ {
			if y1+t < b.Max.Y {
				dst.SetRGBA(x, y1+t, c)
			}
			if y2-1-t >= b.Min.Y {
				dst.SetRGBA(x, y2-1-t, c)
			}
		}
		for y := y1; y < y2; y++ {
			if x1+t < b.Max.X {
				dst.SetRGBA(x1+t, y, c)
			}
			if x2-1-t >= b.Min.X {
				dst.SetRGBA(x2-1-t, y, c)
			}
		}
	}
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// reviewBoxWithVLM runs N-vote VLM verification for a single candidate box (single-panel collage mode).
func (s *Service) reviewBoxWithVLM(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, box Box, hint string, allowedLabels []string) (VLMBoxVerdict, error) {
	return s.reviewBoxWithVLMOpts(ctx, cfg, targetImg, refImg, box, hint, allowedLabels, false)
}

func (s *Service) reviewBoxWithVLMOpts(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, box Box, hint string, allowedLabels []string, multiImage bool) (VLMBoxVerdict, error) {
	var imgs [][]byte
	if multiImage {
		var err error
		imgs, err = buildReviewMultiImages(targetImg, refImg, box)
		if err != nil {
			return VLMBoxVerdict{}, err
		}
	} else {
		panelJPEG, err := buildReviewPanel(targetImg, refImg, box)
		if err != nil {
			return VLMBoxVerdict{}, err
		}
		imgs = [][]byte{panelJPEG}
	}
	prompt := buildBoxReviewPrompt(refImg != nil, multiImage, box.Label, hint, allowedLabels)
	return s.voteVLMBoxMulti(ctx, cfg, imgs, prompt, box.Label, allowedLabels)
}

// reviewWholeImageWithVLM runs N-vote whole-image VLM classification without bounding boxes.
func (s *Service) reviewWholeImageWithVLM(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, hint string, allowedLabels []string) (ImageVerdict, error) {
	return s.reviewWholeImageWithVLMOpts(ctx, cfg, targetImg, refImg, hint, allowedLabels, false)
}

func (s *Service) reviewWholeImageWithVLMOpts(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, hint string, allowedLabels []string, multiImage bool) (ImageVerdict, error) {
	return s.reviewWholeImageWithVLMFull(ctx, cfg, targetImg, refImg, hint, allowedLabels, multiImage, false)
}

func (s *Service) reviewWholeImageWithVLMFull(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, hint string, allowedLabels []string, multiImage, disableThinking bool) (ImageVerdict, error) {
	var imgs [][]byte
	if multiImage {
		tBytes, err := encodeProportionalJPEG(targetImg, vlmDirectMaxSide)
		if err != nil {
			return ImageVerdict{}, err
		}
		imgs = append(imgs, tBytes)
		if refImg != nil {
			if rBytes, rerr := encodeProportionalJPEG(refImg, vlmDirectMaxSide); rerr == nil {
				imgs = append(imgs, rBytes)
			}
		}
	} else {
		panelJPEG, err := buildWholeImagePanel(targetImg, refImg)
		if err != nil {
			return ImageVerdict{}, err
		}
		imgs = [][]byte{panelJPEG}
	}
	prompt := buildWholeImagePrompt(refImg != nil, multiImage, hint, allowedLabels)
	bv, err := s.voteVLMBoxMultiOpts(ctx, cfg, imgs, prompt, "defect", allowedLabels, disableThinking)
	if err != nil {
		return ImageVerdict{}, err
	}
	return ImageVerdict{
		IsDefect:    bv.IsDefect,
		Label:       bv.Type,
		Reason:      bv.Reason,
		Severity:    bv.Severity,
		Confidence:  bv.Confidence,
		Consistency: bv.Consistency,
		Votes:       bv.Votes,
	}, nil
}

// detectWithVLM directly localizes bounding boxes (mode="detect"|"ground") or 2D points (mode="point")
// from an image using a grounding-capable VLM (Qwen3.5, Qwen3-VL, Gemma 4, GLM-4.6V, Claude, GPT-4o, etc.).
func (s *Service) detectWithVLM(
	ctx context.Context,
	cfg VLMRuntimeConfig,
	targetImg, refImg image.Image,
	mode, detectPrompt, hint, coordFormat string,
	allowedLabels []string,
	maxBoxes int,
) ([]Box, [][2]float64, error) {
	tb := targetImg.Bounds()
	w, h := tb.Dx(), tb.Dy()
	if w <= 0 || h <= 0 {
		return nil, nil, fmt.Errorf("图片尺寸无效")
	}
	if maxBoxes <= 0 {
		maxBoxes = 20
	}
	targetJPEG, sentW, sentH, err := encodeProportionalJPEGWithSize(targetImg, vlmDirectMaxSide)
	if err != nil {
		return nil, nil, err
	}
	imgsB64 := []string{base64.StdEncoding.EncodeToString(targetJPEG)}
	hasRef := false
	if refImg != nil {
		if refJPEG, rerr := encodeProportionalJPEG(refImg, vlmDirectMaxSide); rerr == nil {
			imgsB64 = append(imgsB64, base64.StdEncoding.EncodeToString(refJPEG))
			hasRef = true
		}
	}
	prompt := buildDirectDetectPrompt(mode, hasRef, detectPrompt, hint, allowedLabels, maxBoxes)
	reply, err := s.callVLMAPIMulti(ctx, cfg, prompt, imgsB64, 4096)
	if err != nil {
		return nil, nil, err
	}
	return parseVLMDetectJSONWithSentSize(reply, w, h, sentW, sentH, coordFormat, cfg.Model, allowedLabels, maxBoxes)
}

func buildDirectDetectPrompt(mode string, hasRef bool, detectPrompt, hint string, allowedLabels []string, maxBoxes int) string {
	var b strings.Builder
	mode = strings.ToLower(strings.TrimSpace(mode))
	if mode == "point" {
		b.WriteString("你是工业视觉与目标定位专家。请直接定位图中指定目标或缺陷的中心点位坐标。\n")
	} else {
		b.WriteString("你是工业视觉与目标检测专家。请直接定位图中所有符合要求的缺陷或目标，并输出精确的二维边界框。\n")
	}
	if hasRef {
		b.WriteString("第 1 张图是待检测目标图（所有输出坐标必须基于第 1 张图），第 2 张图是正常参考图（OK 样本），请对比第 2 张图排除正常结构与反光干扰。\n")
	}
	q := strings.TrimSpace(detectPrompt)
	if q == "" {
		q = "请定位图中所有表面缺陷、划痕、凹坑、缺口或异物污渍"
	}
	b.WriteString("定位要求：")
	b.WriteString(q)
	b.WriteString("\n")
	if strings.TrimSpace(hint) != "" {
		b.WriteString("补充判定规则：")
		b.WriteString(strings.TrimSpace(hint))
		b.WriteString("\n")
	}
	if len(allowedLabels) > 0 {
		b.WriteString("优先使用以下类别标签命名：")
		b.WriteString(strings.Join(allowedLabels, "、"))
		b.WriteString("\n")
	}
	if mode == "point" {
		b.WriteString(fmt.Sprintf(`坐标采用相对 [0, 1000] 整数归一化坐标系（[x, y]，左上角为 [0, 0]，右下角为 [1000, 1000]），最多输出 %d 个点；若无目标请返回空数组 []。
请严格只输出 JSON 数组（不要输出 Markdown 代码块或多余文字）：
[{"label": "类别名", "point_2d": [x, y], "score": 0.9, "reason": "简短中文依据"}]`, maxBoxes))
	} else {
		b.WriteString(fmt.Sprintf(`坐标采用相对 [0, 1000] 整数归一化坐标系（[x1, y1, x2, y2]，左上角为 [0, 0]，右下角为 [1000, 1000]），最多输出 %d 个框；若无缺陷/目标请严格返回空数组 []。
请严格只输出 JSON 数组（不要输出 Markdown 代码块或多余文字）：
[{"label": "类别名", "bbox_2d": [x1, y1, x2, y2], "score": 0.9, "reason": "简短中文依据"}]`, maxBoxes))
	}
	return b.String()
}

func buildBoxReviewPrompt(hasRef, multiImage bool, initialLabel, hint string, allowedLabels []string) string {
	var b strings.Builder
	b.WriteString("你是工业视觉质检专家。请审核图中红框标出的候选区域是否为真实缺陷或目标。\n")
	if multiImage {
		if hasRef {
			b.WriteString("共提供 3 张图：第 1 张=待检区域放大（红框为候选区域），第 2 张=正常参考图对应区域（绿框），第 3 张=待检全图与候选位置。\n")
		} else {
			b.WriteString("共提供 2 张图：第 1 张=待检区域放大（红框为候选区域），第 2 张=待检全图与候选位置。\n")
		}
	} else if hasRef {
		b.WriteString("图像为三栏对比图：左栏=待检区域放大（红框为候选区域），中栏=正常参考图对应区域（绿框），右栏=待检全图与候选位置。\n")
	} else {
		b.WriteString("图像为两栏图：左栏=待检区域放大（红框为候选区域），右栏=待检全图与候选位置。\n")
	}
	if strings.TrimSpace(hint) != "" {
		b.WriteString("业务判定说明：")
		b.WriteString(strings.TrimSpace(hint))
		b.WriteString("\n")
	}
	if len(allowedLabels) > 0 {
		b.WriteString("优先从以下项目类别中归类（若都不匹配再给简短中文类别名）：")
		b.WriteString(strings.Join(allowedLabels, "、"))
		b.WriteString("\n")
	}
	if strings.TrimSpace(initialLabel) != "" {
		b.WriteString("上游候选标签：")
		b.WriteString(initialLabel)
		b.WriteString("\n")
	}
	b.WriteString(`请严格只输出一个 JSON 对象（不要输出 Markdown 代码块或多余说明）：
{"is_defect": true或false, "type": "归类后的缺陷或目标类别名（非缺陷填正常）", "type_raw": "细粒度现象描述", "reason": "简明中文判定依据", "severity": "low|medium|high|none", "confidence": 0.0到1.0}`)
	return b.String()
}

func buildWholeImagePrompt(hasRef, multiImage bool, hint string, allowedLabels []string) string {
	var b strings.Builder
	b.WriteString("你是工业视觉质检专家。请对整张图片做出 OK/NG 缺陷判定。\n")
	if hasRef {
		if multiImage {
			b.WriteString("第 1 张图=待检产品图，第 2 张图=正常参考图。\n")
		} else {
			b.WriteString("左图=待检产品图，右图=正常参考图。\n")
		}
	}
	if strings.TrimSpace(hint) != "" {
		b.WriteString("业务判定说明：")
		b.WriteString(strings.TrimSpace(hint))
		b.WriteString("\n")
	}
	if len(allowedLabels) > 0 {
		b.WriteString("若存在缺陷，优先从以下类别中命名：")
		b.WriteString(strings.Join(allowedLabels, "、"))
		b.WriteString("\n")
	}
	b.WriteString(`请严格只输出一个 JSON 对象（不要输出 Markdown 代码块或多余说明）：
{"is_defect": true或false, "type": "缺陷类别（正常填OK）", "type_raw": "具体现象", "reason": "简明中文判定依据", "severity": "low|medium|high|none", "confidence": 0.0到1.0}`)
	return b.String()
}

type rawVLMVerdict struct {
	IsDefect   bool    `json:"is_defect"`
	Type       string  `json:"type"`
	TypeRaw    string  `json:"type_raw"`
	Reason     string  `json:"reason"`
	Severity   string  `json:"severity"`
	Confidence float64 `json:"confidence"`
}

func (s *Service) voteVLMBoxMulti(ctx context.Context, cfg VLMRuntimeConfig, imagesJPEG [][]byte, prompt, fallbackLabel string, allowedLabels []string) (VLMBoxVerdict, error) {
	return s.voteVLMBoxMultiOpts(ctx, cfg, imagesJPEG, prompt, fallbackLabel, allowedLabels, false)
}

func (s *Service) voteVLMBoxMultiOpts(ctx context.Context, cfg VLMRuntimeConfig, imagesJPEG [][]byte, prompt, fallbackLabel string, allowedLabels []string, disableThinking bool) (VLMBoxVerdict, error) {
	votes := cfg.Votes
	if votes < 1 {
		votes = 1
	}
	imgsB64 := make([]string, 0, len(imagesJPEG))
	for _, raw := range imagesJPEG {
		if len(raw) > 0 {
			imgsB64 = append(imgsB64, base64.StdEncoding.EncodeToString(raw))
		}
	}
	results := make([]rawVLMVerdict, 0, votes)
	for i := 0; i < votes; i++ {
		var reply string
		var err error
		if disableThinking {
			reply, err = s.callVLMAPIMultiOpts(ctx, cfg, prompt, imgsB64, 600, true)
		} else {
			reply, err = s.callVLMAPIMulti(ctx, cfg, prompt, imgsB64, 2048)
		}
		if err != nil {
			return VLMBoxVerdict{}, err
		}
		parsed, err := parseVLMVerdictJSON(reply)
		if err != nil {
			return VLMBoxVerdict{}, err
		}
		results = append(results, parsed)
	}
	defectVotes := 0
	for _, r := range results {
		if r.IsDefect {
			defectVotes++
		}
	}
	// Strict majority (for 2 votes, require both true to match double-vote false-positive filtering in 预标注.md).
	isDefect := defectVotes > votes/2
	if votes == 2 {
		isDefect = defectVotes == 2
	}
	agreed := 0
	var chosen rawVLMVerdict
	var confSum float64
	for _, r := range results {
		if r.IsDefect == isDefect {
			agreed++
			confSum += clampFloat(r.Confidence, 0, 1)
			if chosen.Reason == "" || r.Confidence > chosen.Confidence {
				chosen = r
			}
		}
	}
	if chosen.Reason == "" && len(results) > 0 {
		chosen = results[0]
	}
	avgConf := chosen.Confidence
	if agreed > 0 {
		avgConf = confSum / float64(agreed)
	}
	label := strings.TrimSpace(chosen.Type)
	if isDefect {
		label = normalizeDefectLabel(label, fallbackLabel, allowedLabels)
	} else if label == "" {
		label = "正常"
	}
	sev := strings.ToLower(strings.TrimSpace(chosen.Severity))
	if sev != "low" && sev != "medium" && sev != "high" && sev != "none" {
		if isDefect {
			sev = "medium"
		} else {
			sev = "none"
		}
	}
	return VLMBoxVerdict{
		IsDefect:    isDefect,
		Type:        label,
		TypeRaw:     strings.TrimSpace(chosen.TypeRaw),
		Reason:      strings.TrimSpace(chosen.Reason),
		Severity:    sev,
		Confidence:  math.Round(clampFloat(avgConf, 0, 1)*10000) / 10000,
		Consistency: math.Round((float64(agreed)/float64(votes))*1000) / 1000,
		Votes:       votes,
	}, nil
}

func normalizeDefectLabel(raw, fallback string, allowed []string) string {
	raw = strings.TrimSpace(raw)
	for _, a := range allowed {
		if strings.EqualFold(a, raw) {
			return a
		}
	}
	if raw != "" && raw != "正常" && raw != "OK" {
		return raw
	}
	if strings.TrimSpace(fallback) != "" {
		return strings.TrimSpace(fallback)
	}
	if len(allowed) > 0 {
		return allowed[0]
	}
	return "defect"
}

func cleanJSONText(reply string) string {
	text := stripThinkBlocks(reply)
	text = strings.TrimSpace(text)
	if strings.HasPrefix(text, "```") {
		if idx := strings.IndexByte(text, '\n'); idx >= 0 {
			text = text[idx+1:]
		} else {
			text = strings.TrimPrefix(text, "```json")
			text = strings.TrimPrefix(text, "```")
		}
		if end := strings.LastIndex(text, "```"); end >= 0 {
			text = text[:end]
		}
	}
	return strings.TrimSpace(text)
}

func parseVLMVerdictJSON(reply string) (rawVLMVerdict, error) {
	text := cleanJSONText(reply)
	start := strings.IndexByte(text, '{')
	end := strings.LastIndexByte(text, '}')
	if start >= 0 && end > start {
		text = text[start : end+1]
	}
	var out rawVLMVerdict
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		return rawVLMVerdict{}, fmt.Errorf("VLM 返回结果不是合法 JSON（%v）：%s", err, truncateString(reply, 200))
	}
	return out, nil
}

func toFloatSlice(raw any) ([]float64, bool) {
	arr, ok := raw.([]any)
	if !ok {
		return nil, false
	}
	out := make([]float64, 0, len(arr))
	for _, el := range arr {
		switch v := el.(type) {
		case float64:
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, false
			}
			out = append(out, v)
		case json.Number:
			f, err := v.Float64()
			if err != nil {
				return nil, false
			}
			out = append(out, f)
		default:
			return nil, false
		}
	}
	return out, true
}

// extractFirstJSONValue finds the first valid JSON array/object embedded in prose
// (avoiding failures when prose contains bracketed citations like "[1]" before the actual JSON).
func extractFirstJSONValue(text string) (any, bool) {
	var best any
	found := false
	for i := 0; i < len(text); i++ {
		if text[i] != '[' && text[i] != '{' {
			continue
		}
		dec := json.NewDecoder(strings.NewReader(text[i:]))
		var cand any
		if err := dec.Decode(&cand); err != nil {
			continue
		}
		switch v := cand.(type) {
		case []any:
			if len(v) == 0 {
				if !found {
					best = v
					found = true
				}
				continue
			}
			if _, ok := v[0].(map[string]any); ok {
				return v, true
			}
			if !found {
				best = v
				found = true
			}
		case map[string]any:
			return v, true
		}
	}
	return best, found
}

func parseVLMDetectJSON(
	reply string,
	width, height int,
	coordFormat, modelName string,
	allowedLabels []string,
	maxBoxes int,
) ([]Box, [][2]float64, error) {
	return parseVLMDetectJSONWithSentSize(reply, width, height, width, height, coordFormat, modelName, allowedLabels, maxBoxes)
}

func parseVLMDetectJSONWithSentSize(
	reply string,
	width, height, sentW, sentH int,
	coordFormat, modelName string,
	allowedLabels []string,
	maxBoxes int,
) ([]Box, [][2]float64, error) {
	text := cleanJSONText(reply)
	lower := strings.ToLower(strings.TrimSpace(text))
	if lower == "" || lower == "[]" || lower == "none" || lower == "null" || lower == "无" || lower == "无缺陷" {
		return []Box{}, nil, nil
	}
	if sentW <= 0 {
		sentW = width
	}
	if sentH <= 0 {
		sentH = height
	}

	// Extract first valid JSON array or object (handling prose or bracket citations before JSON).
	var payload any
	if err := json.Unmarshal([]byte(text), &payload); err != nil {
		var ok bool
		payload, ok = extractFirstJSONValue(text)
		if !ok {
			return nil, nil, fmt.Errorf("VLM 定位输出不是合法 JSON：%s", truncateString(reply, 200))
		}
	}

	var entries []any
	switch v := payload.(type) {
	case []any:
		entries = v
	case map[string]any:
		for _, k := range []string{"boxes", "detections", "objects", "items", "points", "results"} {
			if sub, ok := v[k].([]any); ok {
				entries = append(entries, sub...)
			}
		}
		if len(entries) == 0 {
			// Single detection object.
			if _, ok := v["bbox_2d"]; ok {
				entries = []any{v}
			} else if _, ok := v["box_2d"]; ok {
				entries = []any{v}
			} else if _, ok := v["bbox"]; ok {
				entries = []any{v}
			} else if _, ok := v["point_2d"]; ok {
				entries = []any{v}
			} else if _, ok := v["point"]; ok {
				entries = []any{v}
			}
		}
	}

	cf := strings.ToLower(strings.TrimSpace(coordFormat))
	if cf == "" {
		cf = "auto"
	}
	isGemma := strings.Contains(strings.ToLower(modelName), "gemma") || strings.Contains(strings.ToLower(modelName), "gemini")

	rescaleFromSent := func(x, y float64) (float64, float64) {
		if sentW > 0 && sentH > 0 && (sentW != width || sentH != height) {
			return x * float64(width) / float64(sentW), y * float64(height) / float64(sentH)
		}
		return x, y
	}

	scalePair := func(x, y float64, maxVal float64) (float64, float64) {
		switch cf {
		case "pixel":
			return rescaleFromSent(x, y)
		case "xyxy_1000", "yxyx_1000":
			if maxVal <= 1000.5 {
				return x * float64(width) / 1000.0, y * float64(height) / 1000.0
			}
			return rescaleFromSent(x, y)
		default: // "auto"
			switch {
			case maxVal <= 1.001:
				return x * float64(width), y * float64(height)
			case maxVal <= 1000.5:
				return x * float64(width) / 1000.0, y * float64(height) / 1000.0
			default:
				return rescaleFromSent(x, y)
			}
		}
	}

	boxes := []Box{}
	points := [][2]float64{}
	for _, rawEntry := range entries {
		item, ok := rawEntry.(map[string]any)
		if !ok {
			continue
		}
		labelRaw := ""
		for _, lk := range []string{"label", "type", "class", "category", "name"} {
			if s, ok := item[lk].(string); ok && strings.TrimSpace(s) != "" {
				labelRaw = strings.TrimSpace(s)
				break
			}
		}
		label := normalizeDefectLabel(labelRaw, "defect", allowedLabels)

		score := 0.85
		for _, sk := range []string{"score", "confidence"} {
			if f, ok := item[sk].(float64); ok && !math.IsNaN(f) && !math.IsInf(f, 0) {
				score = clampFloat(f, 0, 1)
				break
			}
		}
		reason, _ := item["reason"].(string)
		reason = strings.TrimSpace(reason)

		// Extract 2D point if present.
		for _, pk := range []string{"point_2d", "point", "xy"} {
			if coords, ok := toFloatSlice(item[pk]); ok && len(coords) >= 2 {
				px, py := coords[0], coords[1]
				maxV := math.Max(math.Abs(px), math.Abs(py))
				if cf == "yxyx_1000" || (cf == "auto" && isGemma && pk == "point") {
					px, py = py, px
				}
				px, py = scalePair(px, py, maxV)
				px = clampFloat(px, 0, float64(width))
				py = clampFloat(py, 0, float64(height))
				points = append(points, [2]float64{math.Round(px*100) / 100, math.Round(py*100) / 100})
				break
			}
		}

		// Extract 2D bounding box if present.
		var boxCoords []float64
		boxKey := ""
		for _, bk := range []string{"bbox_2d", "box_2d", "bbox", "box", "coordinates"} {
			if coords, ok := toFloatSlice(item[bk]); ok && len(coords) >= 4 {
				boxCoords = coords[:4]
				boxKey = bk
				break
			}
		}
		if len(boxCoords) == 4 {
			c0, c1, c2, c3 := boxCoords[0], boxCoords[1], boxCoords[2], boxCoords[3]
			x1, y1, x2, y2 := c0, c1, c2, c3
			if cf == "yxyx_1000" || (cf == "auto" && isGemma && boxKey == "box_2d") {
				y1, x1, y2, x2 = c0, c1, c2, c3
			}
			maxV := math.Max(math.Max(math.Abs(x1), math.Abs(y1)), math.Max(math.Abs(x2), math.Abs(y2)))
			x1, y1 = scalePair(x1, y1, maxV)
			x2, y2 = scalePair(x2, y2, maxV)
			if x1 > x2 {
				x1, x2 = x2, x1
			}
			if y1 > y2 {
				y1, y2 = y2, y1
			}
			x1 = clampFloat(x1, 0, float64(width))
			y1 = clampFloat(y1, 0, float64(height))
			x2 = clampFloat(x2, 0, float64(width))
			y2 = clampFloat(y2, 0, float64(height))
			if x2-x1 < 1.0 || y2-y1 < 1.0 {
				continue
			}
			b := Box{
				X1:          math.Round(x1*100) / 100,
				Y1:          math.Round(y1*100) / 100,
				X2:          math.Round(x2*100) / 100,
				Y2:          math.Round(y2*100) / 100,
				Label:       label,
				Score:       math.Round(score*10000) / 10000,
				SourceModel: ModelVLM,
			}
			if reason != "" {
				b.VLM = &VLMBoxVerdict{
					IsDefect:    true,
					Type:        label,
					Reason:      reason,
					Severity:    "medium",
					Confidence:  b.Score,
					Consistency: 1.0,
					Votes:       1,
				}
			}
			boxes = append(boxes, b)
			if len(boxes) >= maxBoxes {
				break
			}
		}
	}
	if maxBoxes > 0 && len(points) > maxBoxes {
		points = points[:maxBoxes]
	}
	return boxes, points, nil
}

// callVLMAPI sends a single-image (or text-only) multimodal request to OpenAI-compatible or Anthropic endpoints.
func (s *Service) callVLMAPI(ctx context.Context, cfg VLMRuntimeConfig, prompt, imageB64 string) (string, error) {
	var imgs []string
	if imageB64 != "" {
		imgs = []string{imageB64}
	}
	return s.callVLMAPIMulti(ctx, cfg, prompt, imgs, 512)
}

// callVLMAPIMulti sends a text + 0..N images request to OpenAI-compatible or Anthropic endpoints.
func (s *Service) callVLMAPIMulti(ctx context.Context, cfg VLMRuntimeConfig, prompt string, imagesB64 []string, maxTokens int) (string, error) {
	return s.callVLMAPIMultiOpts(ctx, cfg, prompt, imagesB64, maxTokens, false)
}

// callVLMAPIMultiOpts sends a text-first multimodal request with optional disableThinking flags
// (automatically retrying without extra thinking keys if a strict OpenAI-compatible server returns 400/422).
func (s *Service) callVLMAPIMultiOpts(ctx context.Context, cfg VLMRuntimeConfig, prompt string, imagesB64 []string, maxTokens int, disableThinking bool) (string, error) {
	reply, statusCode, err := s.doVLMAPIMulti(ctx, cfg, prompt, imagesB64, maxTokens, disableThinking)
	if err != nil && disableThinking && cfg.Protocol != ProtocolAnthropic && ctx.Err() == nil &&
		(statusCode == http.StatusBadRequest || statusCode == http.StatusUnprocessableEntity) {
		reply2, _, err2 := s.doVLMAPIMulti(ctx, cfg, prompt, imagesB64, maxTokens, false)
		if err2 == nil {
			return reply2, nil
		}
	}
	return reply, err
}

func (s *Service) doVLMAPIMulti(ctx context.Context, cfg VLMRuntimeConfig, prompt string, imagesB64 []string, maxTokens int, disableThinking bool) (string, int, error) {
	if maxTokens <= 0 {
		maxTokens = 768
	}
	timeout := time.Duration(cfg.TimeoutSeconds) * time.Second
	if timeout <= 0 {
		timeout = defaultVLMTimeout * time.Second
	}
	client := s.httpClient
	if client == nil {
		client = &http.Client{Timeout: timeout}
	} else {
		// Copy client with per-request timeout while preserving custom transport (useful in tests).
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
		content = append(content, map[string]any{"type": "text", "text": prompt})
		bodyBytes, err = json.Marshal(map[string]any{
			"model":       cfg.Model,
			"max_tokens":  maxTokens,
			"temperature": 0.1,
			"messages":    []map[string]any{{"role": "user", "content": content}},
		})
	} else {
		endpoint = strings.TrimRight(cfg.APIBase, "/") + "/chat/completions"
		content := []map[string]any{{"type": "text", "text": prompt}}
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
		payload := map[string]any{
			"model":       cfg.Model,
			"temperature": 0.1,
			"max_tokens":  maxTokens,
			"messages":    []map[string]any{{"role": "user", "content": content}},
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
			return "", resp.StatusCode, fmt.Errorf("VLM 思考过程耗尽输出长度（finish_reason=%s），未产出最终 JSON，请换用非思考模式或精简提示词", choice.FinishReason)
		}
		return "", resp.StatusCode, fmt.Errorf("VLM 响应内容为空")
	default:
		return "", resp.StatusCode, fmt.Errorf("无法识别 VLM 响应内容格式")
	}
	if textOut == "" && (choice.FinishReason == "length" || strings.TrimSpace(choice.Message.ReasoningContent) != "") {
		return "", resp.StatusCode, fmt.Errorf("VLM 思考过程耗尽输出长度（finish_reason=%s），未产出最终 JSON，请换用非思考模式或精简提示词", choice.FinishReason)
	}
	return textOut, resp.StatusCode, nil
}

// TestVLM checks connectivity to a saved preset or ad-hoc VLM endpoint.
func (s *Service) TestVLM(ctx context.Context, in VLMTestInput) (VLMTestResult, error) {
	params := map[string]any{}
	if in.PresetID > 0 {
		params["preset_id"] = in.PresetID
	}
	if in.Protocol != "" {
		params["protocol"] = in.Protocol
	}
	if in.APIBase != "" {
		params["api_base"] = in.APIBase
	}
	if in.APIKey != "" {
		params["api_key"] = in.APIKey
	}
	if in.Model != "" {
		params["model"] = in.Model
	}
	if in.TimeoutSeconds > 0 {
		params["timeout_seconds"] = in.TimeoutSeconds
	}
	cfg, err := s.resolveVLMConfig(ctx, params)
	if err != nil {
		return VLMTestResult{}, err
	}
	started := time.Now()
	reply, callErr := s.callVLMAPI(ctx, cfg, `请回复 "OK" 确认服务连通。`, "")
	elapsed := time.Since(started).Milliseconds()
	if callErr != nil {
		return VLMTestResult{
			OK:        false,
			LatencyMS: elapsed,
			Model:     cfg.Model,
			Error:     callErr.Error(),
		}, nil
	}
	return VLMTestResult{
		OK:        true,
		LatencyMS: elapsed,
		Model:     cfg.Model,
		Reply:     truncateString(stripThinkBlocks(reply), 120),
	}, nil
}

func clampFloat(v, lo, hi float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return lo
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func truncateString(s string, maxRunes int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	return string(runes[:maxRunes]) + "…"
}
