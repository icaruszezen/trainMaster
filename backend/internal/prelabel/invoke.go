package prelabel

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
)

// InvokeModel executes a standalone call to any of the 11 models on one image.
//   - For VLM ("vlm"): runs directly on the Go server and returns the completed Invocation immediately.
//   - For local vision models: if a running resident service is pinned (or auto-matched when prefer_service
//     is enabled and no explicit node/device override was requested), calls the service HTTP port directly
//     for sub-second latency; otherwise enqueues a high-priority prelabel_invoke task (optionally pinned to
//     target_node_id / target_device) and waits up to WaitSeconds.
func (s *Service) InvokeModel(ctx context.Context, modelKey string, in InvokeInput) (Invocation, error) {
	spec, ok := FindModelSpec(modelKey)
	if !ok {
		return Invocation{}, newError(ErrNotFound, "不支持的预标注模型：%s", modelKey)
	}
	in.Model = modelKey
	if in.Params == nil {
		in.Params = map[string]any{}
	}
	// Fill default params without overriding caller values.
	for k, v := range spec.DefaultParams {
		if _, exists := in.Params[k]; !exists {
			in.Params[k] = v
		}
	}

	if in.ImageB64 == "" && (in.DatasetID <= 0 || in.ImageID <= 0) {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: "请提供 dataset_id + image_id 或 image_b64"}
	}
	if modelKey == ModelOpenCV {
		if strings.TrimSpace(strParam(in.Params, "code", "")) == "" {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "OpenCV 节点缺少 Python 代码（params.code 不能为空）"}
		}
		ts := intParam(in.Params, "timeout_seconds", 30)
		if ts < 1 {
			ts = 1
		}
		if ts > 120 {
			ts = 120
		}
		in.Params["timeout_seconds"] = ts
		if in.ServiceID != nil && *in.ServiceID > 0 {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "OpenCV 脚本不支持绑定常驻模型服务，请使用自动调度或指定算力节点"}
		}
	}
	if modelKey == ModelYOLO {
		mid := int64(intParam(in.Params, "model_id", 0))
		if mid <= 0 {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "YOLO 单图调用必须指定模型仓库权重 ID（params.model_id）"}
		}
		if s.models != nil {
			if _, merr := s.models.GetModel(ctx, mid); merr != nil {
				return Invocation{}, newError(ErrInvalid, "绑定的 YOLO 模型 #%d 不存在或已被删除", mid)
			}
		}
		if in.ServiceID != nil && *in.ServiceID > 0 {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "YOLO 仓库模型不支持绑定常驻模型服务，请使用自动调度或指定算力节点"}
		}
	}
	if modelKey == ModelDomainGroup && in.ServiceID != nil && *in.ServiceID > 0 {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: "自动工况分组不支持绑定常驻模型服务，请使用自动调度或指定算力节点"}
	}
	if StepRequiresInputBoxes(modelKey, in.Params) && len(in.Boxes) == 0 && len(in.Points) == 0 {
		switch modelKey {
		case ModelSAM3:
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "SAM 3 在框提示模式下至少需要提供一个候选框（或切换 prompt_mode 为 text 使用概念文本提示直接分割）"}
		case ModelYOLOE26:
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "YOLOE-26 在视觉范例（visual）模式下至少需要提供一个示例框（boxes 或 exemplar_boxes）"}
		default:
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "SAM 2.1 单图调用至少需要提供一个候选框（boxes）或点位（points）"}
		}
	}

	// Resolve optional target service before OK-sample check (a running DINOv2/Anomalib service with a pre-built memory bank does not need caller OK images).
	var targetSvc *ModelService
	var targetSvcKey string
	explicitSvc := in.ServiceID != nil && *in.ServiceID > 0
	preferSvc := in.PreferService == nil || *in.PreferService
	if IsLocalModel(modelKey) && modelKey != ModelOpenCV && modelKey != ModelYOLO && modelKey != ModelDomainGroup {
		if explicitSvc {
			svc, key, err := s.getServiceWithSecret(ctx, *in.ServiceID)
			if err != nil {
				return Invocation{}, err
			}
			if svc.Model != modelKey {
				return Invocation{}, newError(ErrInvalid, "所选常驻服务运行的是 %s，与当前模型 %s 不匹配", svc.Model, modelKey)
			}
			if svc.Status != ServiceStatusRunning {
				return Invocation{}, newError(ErrConflict, "所选常驻模型服务当前状态为 %s，请先启动等待就绪", svc.Status)
			}
			targetSvc = &svc
			targetSvcKey = key
		} else if preferSvc && (in.NodeID == nil || *in.NodeID <= 0) && strings.TrimSpace(in.Device) == "" {
			if svc, key, err := s.findMatchingRunningService(ctx, modelKey, in.OKDatasetID); err == nil && svc != nil {
				targetSvc = svc
				targetSvcKey = key
			}
		}
	}

	hasOKInput := in.OKDatasetID > 0 || len(in.OKImageIDs) > 0
	svcHasMemoryBank := targetSvc != nil && targetSvc.MemoryBankSize > 0
	if StepRequiresOKSamples(modelKey, in.Params) && !hasOKInput && !svcHasMemoryBank {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: "异常检测模型（DINOv2 / Anomalib）单图调用需要提供 ok_dataset_id 或 ok_image_ids 正样本（或选择已加载记忆库的常驻服务，或改用零 OK 的 MuSc）"}
	}

	var targetDevice string
	if strings.TrimSpace(in.Device) != "" {
		norm, err := normalizeServeDevice(in.Device)
		if err != nil {
			return Invocation{}, err
		}
		targetDevice = norm
	}

	// Sanitize request snapshot stored in DB (omit huge raw base64 payloads).
	reqSnap := in
	if len(reqSnap.ImageB64) > 256 {
		reqSnap.ImageB64 = fmt.Sprintf("<base64:%d bytes>", len(in.ImageB64))
	}
	if len(reqSnap.ReferenceB64) > 256 {
		reqSnap.ReferenceB64 = fmt.Sprintf("<base64:%d bytes>", len(in.ReferenceB64))
	}
	if reqSnap.Params != nil {
		cleanParams := make(map[string]any, len(reqSnap.Params))
		for k, v := range reqSnap.Params {
			if k == "api_key" {
				if s, ok := v.(string); ok && s != "" {
					cleanParams[k] = maskAPIKey(s)
				}
				continue
			}
			cleanParams[k] = v
		}
		reqSnap.Params = cleanParams
	}

	// ---- Server-side VLM execution ----
	if modelKey == ModelVLM {
		return s.invokeVLMDirect(ctx, in, reqSnap)
	}

	// ---- Direct call to a running resident model service ----
	if targetSvc != nil {
		inv, fallback, err := s.invokeViaResidentService(ctx, in, reqSnap, *targetSvc, targetSvcKey, explicitSvc)
		if !fallback {
			return inv, err
		}
		s.log.Warn("auto-matched resident prelabel service failed, falling back to trainer task queue",
			"service_id", targetSvc.ID, "model", modelKey, "err", err)
	}

	// ---- Trainer-side GPU model execution (on-demand queue) ----
	var targetNodeID *int64
	if in.NodeID != nil && *in.NodeID > 0 {
		id := *in.NodeID
		targetNodeID = &id
	}
	var invID int64
	if err := s.db.QueryRow(ctx, `INSERT INTO prelabel_invocations (model, status, request, target_node_id, target_device)
		VALUES ($1, 'queued', $2, $3, $4) RETURNING id`, modelKey, in, targetNodeID, targetDevice).Scan(&invID); err != nil {
		return Invocation{}, err
	}
	if s.models != nil {
		s.models.NotifyTasks()
	}

	waitSec := in.WaitSeconds
	if waitSec < 0 {
		waitSec = 0
	}
	if waitSec > 120 {
		waitSec = 120
	}
	if waitSec > 0 {
		s.waitInvocation(ctx, invID, time.Duration(waitSec)*time.Second)
	}
	return s.GetInvocation(ctx, invID)
}

func (s *Service) invokeViaResidentService(
	ctx context.Context,
	in, reqSnap InvokeInput,
	svc ModelService,
	apiKey string,
	explicit bool,
) (Invocation, bool, error) {
	started := time.Now()
	var imgBytes []byte
	if in.ImageB64 != "" {
		raw, err := decodeB64Image(in.ImageB64)
		if err != nil {
			return Invocation{}, false, &Error{Kind: ErrInvalid, Message: "image_b64 解码失败：" + err.Error()}
		}
		imgBytes = raw
	} else {
		raw, err := s.readDatasetImageBytes(ctx, in.DatasetID, in.ImageID)
		if err != nil {
			return Invocation{}, false, &Error{Kind: ErrInvalid, Message: "读取目标图片失败：" + err.Error()}
		}
		imgBytes = raw
	}

	// Only attach per-request OK images when caller supplied a different OK source than the service's pre-bound memory bank.
	var okImagesBytes [][]byte
	spec, _ := FindModelSpec(svc.Model)
	if spec.NeedsOKSamples || svc.Model == ModelMuSc {
		needPerReqOK := false
		if len(in.OKImageIDs) > 0 {
			needPerReqOK = true
		} else if in.OKDatasetID > 0 && (svc.OKDatasetID == nil || *svc.OKDatasetID != in.OKDatasetID || svc.MemoryBankSize == 0) {
			needPerReqOK = true
		}
		if needPerReqOK {
			var refs []StepTaskImage
			if len(in.OKImageIDs) > 0 {
				refs = s.loadServiceOKImagesByIDs(ctx, in.OKImageIDs)
			} else if in.OKDatasetID > 0 {
				refs = s.loadServiceOKImagesByDataset(ctx, in.OKDatasetID)
			}
			for _, ref := range refs {
				if len(okImagesBytes) >= 40 {
					break
				}
				if raw, rerr := s.readDatasetImageBytes(ctx, ref.DatasetID, ref.ImageID); rerr == nil {
					okImagesBytes = append(okImagesBytes, raw)
				}
			}
		}
	}

	resp, callErr := s.callServicePredictWithPoints(ctx, svc, apiKey, imgBytes, in.Boxes, in.Points, in.Params, okImagesBytes)
	if callErr != nil && !explicit {
		return Invocation{}, true, callErr
	}

	var invID int64
	svcID := svc.ID
	nodeID := svc.NodeID
	if err := s.db.QueryRow(ctx, `INSERT INTO prelabel_invocations
		(model, status, request, node_id, target_node_id, target_device, service_id, started_at)
		VALUES ($1, 'running', $2, $3, $3, $4, $5, now()) RETURNING id`,
		svc.Model, reqSnap, nodeID, svc.Device, svcID).Scan(&invID); err != nil {
		return Invocation{}, false, err
	}

	if callErr != nil {
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_invocations SET status = 'failed', error = $2, finished_at = now() WHERE id = $1`,
			invID, truncateString(callErr.Error(), maxErrorRunes))
	} else {
		dev := resp.Device
		if dev == "" {
			dev = svc.ActualDevice
		}
		if dev == "" {
			dev = svc.Device
		}
		meta := resp.Meta
		if meta == nil {
			meta = map[string]any{}
		}
		meta["via_service"] = true
		meta["service_id"] = svc.ID
		meta["service_name"] = svc.Name
		meta["service_port"] = svc.Port
		res := InvokeResult{
			Model:          svc.Model,
			Width:          resp.Width,
			Height:         resp.Height,
			Boxes:          resp.Boxes,
			Points:         resp.Points,
			MaxScore:       resp.MaxScore,
			HeatmapB64:     resp.HeatmapB64,
			MaskOverlayB64: resp.MaskOverlayB64,
			Scalars:        resp.Scalars,
			ElapsedSeconds: time.Since(started).Seconds(),
			Device:         dev,
			Meta:           meta,
		}
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_invocations SET status = 'succeeded', result = $2, finished_at = now() WHERE id = $1`,
			invID, res)
	}
	inv, err := s.GetInvocation(ctx, invID)
	return inv, false, err
}

func (s *Service) invokeVLMDirect(ctx context.Context, in, reqSnap InvokeInput) (Invocation, error) {
	cfg, err := s.resolveVLMConfig(ctx, in.Params)
	if err != nil {
		return Invocation{}, err
	}
	started := time.Now()
	var imgBytes []byte
	if in.ImageB64 != "" {
		raw, derr := decodeB64Image(in.ImageB64)
		if derr != nil {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "image_b64 解码失败：" + derr.Error()}
		}
		imgBytes = raw
	} else {
		raw, rerr := s.readDatasetImageBytes(ctx, in.DatasetID, in.ImageID)
		if rerr != nil {
			return Invocation{}, &Error{Kind: ErrInvalid, Message: "读取目标图片失败：" + rerr.Error()}
		}
		imgBytes = raw
	}
	targetImg, err := decodeImageBytes(imgBytes)
	if err != nil {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: err.Error()}
	}

	var refImg image.Image
	if in.ReferenceB64 != "" {
		if raw, derr := decodeB64Image(in.ReferenceB64); derr == nil {
			refImg, _ = decodeImageBytes(raw)
		}
	} else if in.ReferenceImageID > 0 {
		var refDS int64
		if s.db.QueryRow(ctx, "SELECT dataset_id FROM dataset_images WHERE id = $1", in.ReferenceImageID).Scan(&refDS) == nil {
			if raw, rerr := s.readDatasetImageBytes(ctx, refDS, in.ReferenceImageID); rerr == nil {
				refImg, _ = decodeImageBytes(raw)
			}
		}
	}

	vlmMode := strings.ToLower(strings.TrimSpace(strParam(in.Params, "mode", "review")))
	reviewProtocol := strings.ToLower(strings.TrimSpace(strParam(in.Params, "review_protocol", "")))
	detectPrompt := strParam(in.Params, "detect_prompt", "")
	coordFormat := strParam(in.Params, "coord_format", "auto")
	multiImage := boolParam(in.Params, "multi_image", false)
	maxBoxes := intParam(in.Params, "max_boxes", 20)
	hint := strParam(in.Params, "hint", "")
	objectContext := strings.TrimSpace(strParam(in.Params, "object_context", ""))
	if objectContext == "" {
		objectContext = strings.TrimSpace(hint)
	}
	allowedLabels := strSliceParam(in.Params, "allowed_labels")
	closedTypes := strSliceParam(in.Params, "types")
	if len(closedTypes) == 0 {
		closedTypes = allowedLabels
	}
	dropRejected := boolParam(in.Params, "drop_rejected", true)
	preserveLabels := boolParam(in.Params, "preserve_labels", false)
	fixedLabel := strings.TrimSpace(strParam(in.Params, "fixed_label", ""))
	cropExpand := floatParamVal(in.Params, "crop_expand", defaultCropExpand)
	minCropPx := intParam(in.Params, "min_crop_px", defaultMinCropPx)
	disableThinking := boolParam(in.Params, "disable_thinking", true)
	wholeImageMode := boolParam(in.Params, "whole_image_mode", len(in.Boxes) == 0)

	var invID int64
	if err := s.db.QueryRow(ctx, `INSERT INTO prelabel_invocations (model, status, request, started_at)
		VALUES ($1, 'running', $2, now()) RETURNING id`, ModelVLM, reqSnap).Scan(&invID); err != nil {
		return Invocation{}, err
	}

	tb := targetImg.Bounds()
	res := InvokeResult{
		Model:  ModelVLM,
		Width:  tb.Dx(),
		Height: tb.Dy(),
		Boxes:  []Box{},
		Device: "server",
		Meta:   map[string]any{"vlm_model": cfg.Model, "votes": cfg.Votes, "mode": vlmMode},
	}

	var callErr error
	switch vlmMode {
	case "detect", "ground", "point":
		boxes, pts, derr := s.detectWithVLM(ctx, cfg, targetImg, refImg, vlmMode, detectPrompt, hint, coordFormat, allowedLabels, maxBoxes)
		if derr != nil {
			callErr = derr
		} else {
			res.Boxes = boxes
			res.Points = pts
		}
	case "whole_image":
		v, verr := s.reviewWholeImageWithVLMOpts(ctx, cfg, targetImg, refImg, hint, allowedLabels, multiImage)
		if verr != nil {
			callErr = verr
		} else {
			res.ImageVerdict = &v
		}
	default:
		if len(in.Boxes) == 0 || wholeImageMode {
			v, verr := s.reviewWholeImageWithVLMOpts(ctx, cfg, targetImg, refImg, hint, allowedLabels, multiImage)
			if verr != nil {
				callErr = verr
			} else {
				res.ImageVerdict = &v
			}
		} else if reviewProtocol == ReviewProtocolStrict3Img || reviewProtocol == ReviewProtocolContext3Img {
			strictOpts := StrictVLMOptions{
				Primary:         cfg,
				ReviewProtocol:  reviewProtocol,
				CropExpand:      cropExpand,
				MinCropPx:       minCropPx,
				KeepRejected:    !dropRejected,
				PreserveLabel:   preserveLabels,
				FixedLabel:      fixedLabel,
				Types:           ResolveDefectTypes(closedTypes),
				ObjectContext:   objectContext,
				Votes:           cfg.Votes,
				DisableThinking: disableThinking,
				MaxTokens:       600,
			}
			for bi, b := range in.Boxes {
				verdict, _, _ := s.reviewBoxStrict3Image(ctx, strictOpts, targetImg, refImg, "", b, bi+1)
				nb, _, _, _ := applyStrictVLMVerdict(b, verdict, strictOpts)
				res.Boxes = append(res.Boxes, nb)
			}
		} else {
			for _, b := range in.Boxes {
				v, verr := s.reviewBoxWithVLMOpts(ctx, cfg, targetImg, refImg, b, hint, allowedLabels, multiImage)
				if verr != nil {
					callErr = verr
					break
				}
				nb := b
				vcp := v
				nb.VLM = &vcp
				if v.IsDefect {
					if !preserveLabels {
						if fixedLabel != "" {
							nb.Label = fixedLabel
						} else {
							nb.Label = v.Type
						}
						nb.Score = v.Confidence
					}
					nb.Rejected = false
					nb.ReviewStatus = ReviewStatusVLMLabeled
				} else if !dropRejected {
					nb.Rejected = false
					nb.ReviewStatus = ReviewStatusVLMConflict
					vcp.ReviewStatus = ReviewStatusVLMConflict
					nb.VLM = &vcp
				} else {
					nb.Rejected = true
					nb.ReviewStatus = ReviewStatusVLMDropped
				}
				res.Boxes = append(res.Boxes, nb)
			}
		}
	}
	res.ElapsedSeconds = time.Since(started).Seconds()

	if callErr != nil {
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_invocations SET status = 'failed', error = $2, finished_at = now() WHERE id = $1`,
			invID, truncateString(callErr.Error(), maxErrorRunes))
	} else {
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_invocations SET status = 'succeeded', result = $2, finished_at = now() WHERE id = $1`,
			invID, res)
	}
	return s.GetInvocation(ctx, invID)
}

func decodeB64Image(raw string) ([]byte, error) {
	s := strings.TrimSpace(raw)
	if idx := strings.Index(s, ","); strings.HasPrefix(s, "data:") && idx > 0 {
		s = s[idx+1:]
	}
	return base64.StdEncoding.DecodeString(s)
}

// GetInvocation returns one standalone model invocation by ID.
func (s *Service) GetInvocation(ctx context.Context, id int64) (Invocation, error) {
	var inv Invocation
	var reqRaw, resRaw []byte
	var nodeID *int64
	var nodeName *string
	err := s.db.QueryRow(ctx, `SELECT i.id, i.model, i.status, i.request, i.result, i.error, i.error_detail,
			i.node_id, n.name, i.target_node_id, i.target_device, i.service_id,
			i.created_at, i.started_at, i.finished_at
		FROM prelabel_invocations i LEFT JOIN compute_nodes n ON n.id = i.node_id
		WHERE i.id = $1`, id).Scan(
		&inv.ID, &inv.Model, &inv.Status, &reqRaw, &resRaw, &inv.Error, &inv.ErrorDetail,
		&nodeID, &nodeName, &inv.TargetNodeID, &inv.TargetDevice, &inv.ServiceID,
		&inv.CreatedAt, &inv.StartedAt, &inv.FinishedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return Invocation{}, &Error{Kind: ErrNotFound, Message: "单图调用记录不存在"}
	}
	if err != nil {
		return Invocation{}, err
	}
	inv.Request = redactInvocationRequest(reqRaw)
	if len(resRaw) > 0 && string(resRaw) != "null" {
		var r InvokeResult
		if json.Unmarshal(resRaw, &r) == nil {
			if r.Boxes == nil {
				r.Boxes = []Box{}
			}
			inv.Result = &r
		}
	}
	if nodeID != nil {
		inv.Node = &NodeRef{ID: *nodeID}
		if nodeName != nil {
			inv.Node.Name = *nodeName
		}
	}
	inv.CreatedAt = inv.CreatedAt.UTC()
	inv.StartedAt, inv.FinishedAt = utcPtr(inv.StartedAt), utcPtr(inv.FinishedAt)
	return inv, nil
}

// ListInvocations returns the most recent standalone model invocations.
func (s *Service) ListInvocations(ctx context.Context, modelKey string, limit int) ([]Invocation, error) {
	if limit <= 0 || limit > 100 {
		limit = 20
	}
	args := []any{}
	where := ""
	if strings.TrimSpace(modelKey) != "" {
		where = "WHERE i.model = $1"
		args = append(args, strings.TrimSpace(modelKey))
	}
	args = append(args, limit)
	rows, err := s.db.Query(ctx, fmt.Sprintf(`SELECT i.id, i.model, i.status, i.request, i.result, i.error, i.error_detail,
			i.node_id, n.name, i.target_node_id, i.target_device, i.service_id,
			i.created_at, i.started_at, i.finished_at
		FROM prelabel_invocations i LEFT JOIN compute_nodes n ON n.id = i.node_id
		%s ORDER BY i.id DESC LIMIT $%d`, where, len(args)), args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Invocation{}
	for rows.Next() {
		var inv Invocation
		var reqRaw, resRaw []byte
		var nodeID *int64
		var nodeName *string
		if err := rows.Scan(&inv.ID, &inv.Model, &inv.Status, &reqRaw, &resRaw, &inv.Error, &inv.ErrorDetail,
			&nodeID, &nodeName, &inv.TargetNodeID, &inv.TargetDevice, &inv.ServiceID,
			&inv.CreatedAt, &inv.StartedAt, &inv.FinishedAt); err != nil {
			return nil, err
		}
		inv.Request = redactInvocationRequest(reqRaw)
		if len(resRaw) > 0 && string(resRaw) != "null" {
			var r InvokeResult
			if json.Unmarshal(resRaw, &r) == nil {
				if r.Boxes == nil {
					r.Boxes = []Box{}
				}
				inv.Result = &r
			}
		}
		if nodeID != nil {
			inv.Node = &NodeRef{ID: *nodeID}
			if nodeName != nil {
				inv.Node.Name = *nodeName
			}
		}
		inv.CreatedAt = inv.CreatedAt.UTC()
		inv.StartedAt, inv.FinishedAt = utcPtr(inv.StartedAt), utcPtr(inv.FinishedAt)
		out = append(out, inv)
	}
	return out, rows.Err()
}

func redactInvocationRequest(raw []byte) json.RawMessage {
	if len(raw) == 0 {
		return json.RawMessage("{}")
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return raw
	}
	if b64, ok := m["image_b64"].(string); ok && len(b64) > 128 {
		m["image_b64"] = fmt.Sprintf("<base64:%d bytes>", len(b64))
	}
	if b64, ok := m["reference_b64"].(string); ok && len(b64) > 128 {
		m["reference_b64"] = fmt.Sprintf("<base64:%d bytes>", len(b64))
	}
	if p, ok := m["params"].(map[string]any); ok {
		if key, ok := p["api_key"].(string); ok && key != "" {
			p["api_key"] = maskAPIKey(key)
		}
	}
	out, err := json.Marshal(m)
	if err != nil {
		return raw
	}
	return out
}
