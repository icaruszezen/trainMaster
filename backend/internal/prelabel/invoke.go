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

// InvokeModel executes a standalone call to any of the 6 models on one image.
//   - For VLM ("vlm"): runs directly on the Go server and returns the completed Invocation immediately.
//   - For local vision models: enqueues a high-priority prelabel_invoke task for training nodes,
//     and if in.WaitSeconds > 0 (default up to 120s), blocks until the node finishes or timeout elapses.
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
	if spec.NeedsOKSamples && in.OKDatasetID <= 0 && len(in.OKImageIDs) == 0 {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: "异常检测模型（DINOv2 / Anomalib）单图调用需要提供 ok_dataset_id 或 ok_image_ids 正样本"}
	}
	if spec.NeedsInputBoxes && len(in.Boxes) == 0 {
		return Invocation{}, &Error{Kind: ErrInvalid, Message: "SAM 3 单图调用至少需要提供一个候选框（boxes）"}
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

	// ---- Trainer-side GPU model execution ----
	// Store the real request payload in DB so Claim can read ImageB64 if provided.
	var invID int64
	if err := s.db.QueryRow(ctx, `INSERT INTO prelabel_invocations (model, status, request)
		VALUES ($1, 'queued', $2) RETURNING id`, modelKey, in).Scan(&invID); err != nil {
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

	hint := strParam(in.Params, "hint", "")
	allowedLabels := strSliceParam(in.Params, "allowed_labels")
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
		Meta:   map[string]any{"vlm_model": cfg.Model, "votes": cfg.Votes},
	}

	var callErr error
	if len(in.Boxes) == 0 || wholeImageMode {
		v, verr := s.reviewWholeImageWithVLM(ctx, cfg, targetImg, refImg, hint, allowedLabels)
		if verr != nil {
			callErr = verr
		} else {
			res.ImageVerdict = &v
		}
	} else {
		for _, b := range in.Boxes {
			v, verr := s.reviewBoxWithVLM(ctx, cfg, targetImg, refImg, b, hint, allowedLabels)
			if verr != nil {
				callErr = verr
				break
			}
			nb := b
			vcp := v
			nb.VLM = &vcp
			if v.IsDefect {
				nb.Label = v.Type
				nb.Score = v.Confidence
				nb.Rejected = false
			} else {
				nb.Rejected = true
			}
			res.Boxes = append(res.Boxes, nb)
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
			i.node_id, n.name, i.created_at, i.started_at, i.finished_at
		FROM prelabel_invocations i LEFT JOIN compute_nodes n ON n.id = i.node_id
		WHERE i.id = $1`, id).Scan(
		&inv.ID, &inv.Model, &inv.Status, &reqRaw, &resRaw, &inv.Error, &inv.ErrorDetail,
		&nodeID, &nodeName, &inv.CreatedAt, &inv.StartedAt, &inv.FinishedAt)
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
			i.node_id, n.name, i.created_at, i.started_at, i.finished_at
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
			&nodeID, &nodeName, &inv.CreatedAt, &inv.StartedAt, &inv.FinishedAt); err != nil {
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
