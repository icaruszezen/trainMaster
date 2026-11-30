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
	"strings"
	"time"

	_ "golang.org/x/image/bmp"
	xdraw "golang.org/x/image/draw"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

// vlmPanelSize is the square side (px) of each panel in the 3-panel comparison image.
const vlmPanelSize = 384

// decodeImageBytes decodes standard image formats supported by trainMaster.
func decodeImageBytes(data []byte) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("无法解码图片：%w", err)
	}
	return img, nil
}

// buildReviewPanel builds a JPEG image for VLM inspection:
//   - If refImg != nil: 3-panel side-by-side layout matching 预标注.md:
//     [Left: target ROI crop with box highlight | Mid: same-region OK reference crop | Right: full target image with box location]
//   - If refImg == nil: 2-panel layout [Left: target ROI crop with box highlight | Right: full target image with box location]
func buildReviewPanel(targetImg, refImg image.Image, box Box) ([]byte, error) {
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

	left := scaleToSquare(targetImg, cropRect, vlmPanelSize)
	// Draw red highlight rectangle around the box inside the zoomed crop.
	rx1 := int(float64(x1-cropX1) / float64(max(1, cropX2-cropX1)) * float64(vlmPanelSize))
	ry1 := int(float64(y1-cropY1) / float64(max(1, cropY2-cropY1)) * float64(vlmPanelSize))
	rx2 := int(float64(x2-cropX1) / float64(max(1, cropX2-cropX1)) * float64(vlmPanelSize))
	ry2 := int(float64(y2-cropY1) / float64(max(1, cropY2-cropY1)) * float64(vlmPanelSize))
	drawRectOutline(left, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)

	// Full context panel with box location.
	right := scaleLetterbox(targetImg, vlmPanelSize)
	fx1, fy1, fx2, fy2 := mapLetterboxRect(w, h, vlmPanelSize, x1, y1, x2, y2)
	drawRectOutline(right, image.Rect(fx1, fy1, fx2, fy2), color.RGBA{R: 239, G: 68, B: 68, A: 255}, 3)

	panels := []*image.RGBA{left}
	if refImg != nil {
		rb := refImg.Bounds()
		rw, rh := rb.Dx(), rb.Dy()
		if rw > 0 && rh > 0 {
			// Map proportional coordinates onto reference image so slight resolution differences still align.
			rcx1 := clampInt(int(float64(cropX1)/float64(w)*float64(rw)), 0, rw-1)
			rcy1 := clampInt(int(float64(cropY1)/float64(h)*float64(rh)), 0, rh-1)
			rcx2 := clampInt(int(float64(cropX2)/float64(w)*float64(rw)), rcx1+1, rw)
			rcy2 := clampInt(int(float64(cropY2)/float64(h)*float64(rh)), rcy1+1, rh)
			mid := scaleToSquare(refImg, image.Rect(rb.Min.X+rcx1, rb.Min.Y+rcy1, rb.Min.X+rcx2, rb.Min.Y+rcy2), vlmPanelSize)
			drawRectOutline(mid, image.Rect(rx1, ry1, rx2, ry2), color.RGBA{R: 34, G: 197, B: 94, A: 255}, 2)
			panels = append(panels, mid)
		}
	}
	panels = append(panels, right)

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

// reviewBoxWithVLM runs N-vote VLM verification for a single candidate box.
func (s *Service) reviewBoxWithVLM(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, box Box, hint string, allowedLabels []string) (VLMBoxVerdict, error) {
	panelJPEG, err := buildReviewPanel(targetImg, refImg, box)
	if err != nil {
		return VLMBoxVerdict{}, err
	}
	prompt := buildBoxReviewPrompt(refImg != nil, box.Label, hint, allowedLabels)
	return s.voteVLMBox(ctx, cfg, panelJPEG, prompt, box.Label, allowedLabels)
}

// reviewWholeImageWithVLM runs N-vote whole-image VLM classification without bounding boxes.
func (s *Service) reviewWholeImageWithVLM(ctx context.Context, cfg VLMRuntimeConfig, targetImg, refImg image.Image, hint string, allowedLabels []string) (ImageVerdict, error) {
	panelJPEG, err := buildWholeImagePanel(targetImg, refImg)
	if err != nil {
		return ImageVerdict{}, err
	}
	prompt := buildWholeImagePrompt(refImg != nil, hint, allowedLabels)
	bv, err := s.voteVLMBox(ctx, cfg, panelJPEG, prompt, "defect", allowedLabels)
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

func buildBoxReviewPrompt(hasRef bool, initialLabel, hint string, allowedLabels []string) string {
	var b strings.Builder
	b.WriteString("你是工业视觉质检专家。请审核图中红框标出的候选区域是否为真实缺陷或目标。\n")
	if hasRef {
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

func buildWholeImagePrompt(hasRef bool, hint string, allowedLabels []string) string {
	var b strings.Builder
	b.WriteString("你是工业视觉质检专家。请对整张图片做出 OK/NG 缺陷判定。\n")
	if hasRef {
		b.WriteString("左图=待检产品图，右图=正常参考图。\n")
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

func (s *Service) voteVLMBox(ctx context.Context, cfg VLMRuntimeConfig, jpegBytes []byte, prompt, fallbackLabel string, allowedLabels []string) (VLMBoxVerdict, error) {
	votes := cfg.Votes
	if votes < 1 {
		votes = 1
	}
	imgB64 := base64.StdEncoding.EncodeToString(jpegBytes)
	results := make([]rawVLMVerdict, 0, votes)
	for i := 0; i < votes; i++ {
		reply, err := s.callVLMAPI(ctx, cfg, prompt, imgB64)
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

func parseVLMVerdictJSON(reply string) (rawVLMVerdict, error) {
	text := strings.TrimSpace(reply)
	text = strings.TrimPrefix(text, "```json")
	text = strings.TrimPrefix(text, "```")
	text = strings.TrimSuffix(text, "```")
	text = strings.TrimSpace(text)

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

// callVLMAPI sends a multimodal request to either OpenAI-compatible or Anthropic endpoints.
func (s *Service) callVLMAPI(ctx context.Context, cfg VLMRuntimeConfig, prompt, imageB64 string) (string, error) {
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
		if imageB64 != "" {
			content = append(content, map[string]any{
				"type": "image",
				"source": map[string]any{
					"type":       "base64",
					"media_type": "image/jpeg",
					"data":       imageB64,
				},
			})
		}
		content = append(content, map[string]any{"type": "text", "text": prompt})
		bodyBytes, err = json.Marshal(map[string]any{
			"model":       cfg.Model,
			"max_tokens":  512,
			"temperature": 0.1,
			"messages":    []map[string]any{{"role": "user", "content": content}},
		})
	} else {
		endpoint = strings.TrimRight(cfg.APIBase, "/") + "/chat/completions"
		content := []map[string]any{{"type": "text", "text": prompt}}
		if imageB64 != "" {
			content = append(content, map[string]any{
				"type": "image_url",
				"image_url": map[string]any{
					"url": "data:image/jpeg;base64," + imageB64,
				},
			})
		}
		bodyBytes, err = json.Marshal(map[string]any{
			"model":       cfg.Model,
			"temperature": 0.1,
			"max_tokens":  512,
			"messages":    []map[string]any{{"role": "user", "content": content}},
		})
	}
	if err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", fmt.Errorf("构造 VLM 请求失败：%w", err)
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
		return "", fmt.Errorf("调用 VLM 接口失败：%w", err)
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", fmt.Errorf("读取 VLM 响应失败：%w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("VLM 接口返回 HTTP %d：%s", resp.StatusCode, truncateString(string(respBody), 300))
	}

	if cfg.Protocol == ProtocolAnthropic {
		var parsed struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(respBody, &parsed); err != nil {
			return "", fmt.Errorf("解析 Anthropic 响应失败：%w", err)
		}
		var sb strings.Builder
		for _, c := range parsed.Content {
			if c.Type == "text" {
				sb.WriteString(c.Text)
			}
		}
		return strings.TrimSpace(sb.String()), nil
	}

	var parsed struct {
		Choices []struct {
			Message struct {
				Content any `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return "", fmt.Errorf("解析 OpenAI 兼容响应失败：%w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("VLM 响应中没有 choices 内容")
	}
	switch v := parsed.Choices[0].Message.Content.(type) {
	case string:
		return strings.TrimSpace(v), nil
	case []any:
		var sb strings.Builder
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				if txt, ok := m["text"].(string); ok {
					sb.WriteString(txt)
				}
			}
		}
		return strings.TrimSpace(sb.String()), nil
	default:
		return "", fmt.Errorf("无法识别 VLM 响应内容格式")
	}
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
		Reply:     truncateString(reply, 120),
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
