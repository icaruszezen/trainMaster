package okpool

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"

	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

type auditTaskSource struct {
	svc *Service
}

func (a *auditTaskSource) Kind() string { return TaskKindAudit }

func (a *auditTaskSource) Claim(ctx context.Context, nodeID int64) (any, error) {
	return a.svc.ClaimAudit(ctx, nodeID)
}

func (s *Service) auditHeatmapsRoot() string {
	return filepath.Join(s.storage.Dir(storage.Prelabel), "ok_audits")
}

// CreateAudit queues a new dedup + DINO LOO purification audit job on the OK pool.
func (s *Service) CreateAudit(ctx context.Context, projectID, poolID int64, in CreateAuditInput) (Audit, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return Audit{}, err
	}
	scope := strings.ToLower(strings.TrimSpace(in.Scope))
	if scope == "" {
		scope = ScopeStaging
	}
	if scope != ScopeStaging && scope != ScopeVerified && scope != ScopeAll {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "体检范围只能是 staging、verified 或 all"}
	}
	backbone := strings.ToLower(strings.TrimSpace(in.Backbone))
	if backbone == "" {
		backbone = "dinov3_vits16"
	}
	switch backbone {
	case "dinov3_vits16", "dinov3_vitb16", "dinov2_vits14", "dinov2_vitb14":
	default:
		return Audit{}, newError(ErrInvalid, "不支持的体检骨干：%q（可选 dinov3_vits16 / dinov3_vitb16 / dinov2_vits14 / dinov2_vitb14）", backbone)
	}
	resizeMode := strings.ToLower(strings.TrimSpace(in.ResizeMode))
	if resizeMode == "" {
		resizeMode = "letterbox"
	}
	if resizeMode != "letterbox" && resizeMode != "stretch" {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "缩放模式只能是 letterbox 或 stretch"}
	}
	if in.ImageSize != 0 && (in.ImageSize < 64 || in.ImageSize > 2048) {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "图像输入尺寸须在 64–2048 之间"}
	}
	dedupThr := in.DedupSimThreshold
	if math.IsNaN(dedupThr) || math.IsInf(dedupThr, 0) {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "去重余弦相似度阈值无效"}
	}
	if dedupThr == 0 {
		dedupThr = 0.992
	}
	if dedupThr < 0.5 || dedupThr > 1.0 {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "去重余弦相似度阈值须在 0.50–1.00 之间"}
	}
	knnK := in.KNNK
	if knnK == 0 {
		knnK = 3
	}
	if knnK < 1 || knnK > 50 {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "kNN 邻居数须在 1–50 之间"}
	}
	maxTokens := in.MaxMemoryTokens
	if maxTokens == 0 {
		maxTokens = 12000
	}
	if maxTokens < 256 || maxTokens > 200000 {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "特征库最大 token 数须在 256–200000 之间"}
	}
	topK := 20
	if in.TopKHeatmaps != nil {
		topK = *in.TopKHeatmaps
	}
	if topK < 0 || topK > 100 {
		return Audit{}, &Error{Kind: ErrInvalid, Message: "每域高危热力图数须在 0–100 之间"}
	}
	if in.TargetNodeID != nil {
		if *in.TargetNodeID <= 0 {
			return Audit{}, &Error{Kind: ErrInvalid, Message: "指定的训练节点无效"}
		}
		var nodeExists bool
		if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM compute_nodes WHERE id = $1)`, *in.TargetNodeID).Scan(&nodeExists); err != nil {
			return Audit{}, err
		}
		if !nodeExists {
			return Audit{}, &Error{Kind: ErrNotFound, Message: "指定的训练节点不存在"}
		}
	}

	domKeys := make([]string, 0, len(in.DomainKeys))
	for _, dk := range in.DomainKeys {
		if t := strings.TrimSpace(dk); t != "" {
			domKeys = append(domKeys, t)
		}
	}

	optsMap := map[string]any{
		"backbone":            backbone,
		"resize_mode":         resizeMode,
		"dedup_sim_threshold": dedupThr,
		"knn_k":               knnK,
		"max_memory_tokens":   maxTokens,
		"top_k_heatmaps":      topK,
	}
	if in.ImageSize > 0 {
		optsMap["image_size"] = in.ImageSize
	}
	domJSON, _ := json.Marshal(domKeys)
	optsJSON, _ := json.Marshal(optsMap)

	var id int64
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var lockedPoolID int64
		if err := tx.QueryRow(ctx, `SELECT id FROM ok_pools
			WHERE id = $1 AND project_id = $2 AND deleted_at IS NULL FOR UPDATE`, poolID, projectID).Scan(&lockedPoolID); err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return &Error{Kind: ErrNotFound, Message: "OK 样本库不存在"}
			}
			return err
		}
		total, err := s.countAuditItemsTx(ctx, tx, poolID, scope, domKeys)
		if err != nil {
			return err
		}
		if total == 0 {
			return &Error{Kind: ErrInvalid, Message: "所选范围内没有可体检的 OK 样本"}
		}
		var active int
		if err := tx.QueryRow(ctx, `SELECT count(*) FROM ok_pool_audits WHERE pool_id = $1 AND status IN ('queued', 'running')`, poolID).Scan(&active); err != nil {
			return err
		}
		if active > 0 {
			return &Error{Kind: ErrConflict, Message: "该 OK 样本库已有正在排队或运行中的净化体检任务"}
		}
		return tx.QueryRow(ctx, `INSERT INTO ok_pool_audits
			(pool_id, scope, domain_keys, options, status, stage, progress_total, target_node_id, target_device)
			VALUES ($1, $2, $3, $4, 'queued', 'queued', $5, $6, $7)
			RETURNING id`,
			poolID, scope, domJSON, optsJSON, total, in.TargetNodeID, strings.TrimSpace(in.TargetDevice)).Scan(&id)
	})
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return Audit{}, &Error{Kind: ErrConflict, Message: "该 OK 样本库已有正在排队或运行中的净化体检任务"}
		}
		return Audit{}, err
	}
	if s.models != nil {
		s.models.NotifyTasks()
	}
	return s.GetAudit(ctx, projectID, poolID, id)
}

func (s *Service) countAuditItemsTx(ctx context.Context, tx pgx.Tx, poolID int64, scope string, domainKeys []string) (int, error) {
	conds := []string{"i.pool_id = $1", "d.deleted_at IS NULL"}
	args := []any{poolID}
	argIdx := 2
	switch scope {
	case ScopeStaging:
		conds = append(conds, "i.status = 'staging'")
	case ScopeVerified:
		conds = append(conds, "i.status = 'verified'")
	default:
		conds = append(conds, "i.status IN ('staging', 'verified')")
	}
	if len(domainKeys) > 0 {
		conds = append(conds, fmt.Sprintf("i.domain_key = ANY($%d)", argIdx))
		args = append(args, domainKeys)
	}
	var cnt int
	err := tx.QueryRow(ctx, fmt.Sprintf(`SELECT count(*)
		FROM ok_pool_items i
		JOIN datasets d ON d.id = i.dataset_id
		WHERE %s`, strings.Join(conds, " AND ")), args...).Scan(&cnt)
	return cnt, err
}

// ListAudits lists recent audits of a pool.
func (s *Service) ListAudits(ctx context.Context, projectID, poolID int64) ([]Audit, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return nil, err
	}
	rows, err := s.db.Query(ctx, `
		SELECT a.id, a.pool_id, a.scope, a.domain_keys, a.options, a.status, a.stage,
		       a.progress_done, a.progress_total, a.target_node_id, a.target_device,
		       a.node_id, COALESCE(cn.name, ''), a.attempts, a.summary, a.error, a.error_detail,
		       a.created_at, a.updated_at, a.started_at, a.finished_at
		FROM ok_pool_audits a
		LEFT JOIN compute_nodes cn ON cn.id = a.node_id
		WHERE a.pool_id = $1
		ORDER BY a.id DESC
		LIMIT 30`, poolID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]Audit, 0)
	for rows.Next() {
		a, err := scanAudit(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, rows.Err()
}

// GetAudit returns one audit record.
func (s *Service) GetAudit(ctx context.Context, projectID, poolID, auditID int64) (Audit, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return Audit{}, err
	}
	row := s.db.QueryRow(ctx, `
		SELECT a.id, a.pool_id, a.scope, a.domain_keys, a.options, a.status, a.stage,
		       a.progress_done, a.progress_total, a.target_node_id, a.target_device,
		       a.node_id, COALESCE(cn.name, ''), a.attempts, a.summary, a.error, a.error_detail,
		       a.created_at, a.updated_at, a.started_at, a.finished_at
		FROM ok_pool_audits a
		LEFT JOIN compute_nodes cn ON cn.id = a.node_id
		WHERE a.id = $1 AND a.pool_id = $2`, auditID, poolID)
	a, err := scanAudit(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return Audit{}, &Error{Kind: ErrNotFound, Message: "净化体检任务不存在"}
	}
	return a, err
}

func (s *Service) latestAudit(ctx context.Context, poolID int64) (*Audit, error) {
	row := s.db.QueryRow(ctx, `
		SELECT a.id, a.pool_id, a.scope, a.domain_keys, a.options, a.status, a.stage,
		       a.progress_done, a.progress_total, a.target_node_id, a.target_device,
		       a.node_id, COALESCE(cn.name, ''), a.attempts, a.summary, a.error, a.error_detail,
		       a.created_at, a.updated_at, a.started_at, a.finished_at
		FROM ok_pool_audits a
		LEFT JOIN compute_nodes cn ON cn.id = a.node_id
		WHERE a.pool_id = $1
		ORDER BY a.id DESC LIMIT 1`, poolID)
	a, err := scanAudit(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &a, nil
}

func scanAudit(sc poolScanner) (Audit, error) {
	var a Audit
	var domRaw, optsRaw, sumRaw []byte
	if err := sc.Scan(
		&a.ID, &a.PoolID, &a.Scope, &domRaw, &optsRaw, &a.Status, &a.Stage,
		&a.ProgressDone, &a.ProgressTotal, &a.TargetNodeID, &a.TargetDevice,
		&a.NodeID, &a.NodeName, &a.Attempts, &sumRaw, &a.Error, &a.ErrorDetail,
		&a.CreatedAt, &a.UpdatedAt, &a.StartedAt, &a.FinishedAt,
	); err != nil {
		return Audit{}, err
	}
	a.DomainKeys = []string{}
	if len(domRaw) > 0 {
		_ = json.Unmarshal(domRaw, &a.DomainKeys)
	}
	a.Options = json.RawMessage(optsRaw)
	if len(a.Options) == 0 {
		a.Options = json.RawMessage(`{}`)
	}
	a.Summary = json.RawMessage(sumRaw)
	if len(a.Summary) == 0 {
		a.Summary = json.RawMessage(`{}`)
	}
	a.CreatedAt, a.UpdatedAt = a.CreatedAt.UTC(), a.UpdatedAt.UTC()
	if a.StartedAt != nil {
		t := a.StartedAt.UTC()
		a.StartedAt = &t
	}
	if a.FinishedAt != nil {
		t := a.FinishedAt.UTC()
		a.FinishedAt = &t
	}
	return a, nil
}

// CancelAudit cancels a queued or running audit job.
func (s *Service) CancelAudit(ctx context.Context, projectID, poolID, auditID int64) (Audit, error) {
	cur, err := s.GetAudit(ctx, projectID, poolID, auditID)
	if err != nil {
		return Audit{}, err
	}
	if cur.Status != AuditQueued && cur.Status != AuditRunning {
		return cur, nil
	}
	_, err = s.db.Exec(ctx, `UPDATE ok_pool_audits
		SET status = 'canceled', finished_at = now(), updated_at = now()
		WHERE id = $1 AND status IN ('queued', 'running')`, auditID)
	if err != nil {
		return Audit{}, err
	}
	return s.GetAudit(ctx, projectID, poolID, auditID)
}

// ---- Compute Node Agent Queue Callbacks ----

// ClaimAudit hands the oldest queued audit matching nodeID to a training node.
func (s *Service) ClaimAudit(ctx context.Context, nodeID int64) (*AuditTask, error) {
	for {
		var task *AuditTask
		var emptySkipped bool
		err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
			var auditID, poolID int64
			var scope, targetDevice string
			var domRaw, optsRaw []byte
			err := tx.QueryRow(ctx, `
				UPDATE ok_pool_audits
				SET status = 'running', stage = 'claimed', node_id = $1, attempts = attempts + 1,
				    progress_done = 0,
				    lease_expires_at = now() + make_interval(secs => $2),
				    started_at = COALESCE(started_at, now()), updated_at = now()
				WHERE id = (
				    SELECT a.id FROM ok_pool_audits a
				    JOIN ok_pools p ON p.id = a.pool_id
				    WHERE a.status = 'queued' AND p.deleted_at IS NULL
				      AND (a.target_node_id IS NULL OR a.target_node_id = $1)
				    ORDER BY a.id ASC
				    FOR UPDATE OF a SKIP LOCKED
				    LIMIT 1
				)
				RETURNING id, pool_id, scope, domain_keys, options, target_device`,
				nodeID, int(auditLeaseDuration.Seconds())).Scan(&auditID, &poolID, &scope, &domRaw, &optsRaw, &targetDevice)
			if errors.Is(err, pgx.ErrNoRows) {
				return nil
			}
			if err != nil {
				return err
			}

			var domKeys []string
			_ = json.Unmarshal(domRaw, &domKeys)
			opts := map[string]any{}
			_ = json.Unmarshal(optsRaw, &opts)

			conds := []string{"i.pool_id = $1", "d.deleted_at IS NULL"}
			args := []any{poolID}
			argIdx := 2
			switch scope {
			case ScopeStaging:
				conds = append(conds, "i.status = 'staging'")
			case ScopeVerified:
				conds = append(conds, "i.status = 'verified'")
			default:
				conds = append(conds, "i.status IN ('staging', 'verified')")
			}
			if len(domKeys) > 0 {
				conds = append(conds, fmt.Sprintf("i.domain_key = ANY($%d)", argIdx))
				args = append(args, domKeys)
			}

			rows, err := tx.Query(ctx, fmt.Sprintf(`
				SELECT i.id, i.dataset_id, i.image_id, i.domain_key, di.rel_path
				FROM ok_pool_items i
				JOIN dataset_images di ON di.id = i.image_id
				JOIN datasets d ON d.id = i.dataset_id
				WHERE %s
				ORDER BY i.domain_key ASC, i.id ASC`, strings.Join(conds, " AND ")), args...)
			if err != nil {
				return err
			}
			items := make([]AuditTaskItem, 0)
			for rows.Next() {
				var it AuditTaskItem
				if err := rows.Scan(&it.ItemID, &it.DatasetID, &it.ImageID, &it.DomainKey, &it.RelPath); err != nil {
					rows.Close()
					return err
				}
				it.URL = fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", it.DatasetID, it.ImageID)
				items = append(items, it)
			}
			if err := rows.Err(); err != nil {
				rows.Close()
				return err
			}
			rows.Close()

			if len(items) == 0 {
				if _, err := tx.Exec(ctx, `UPDATE ok_pool_audits
					SET status = 'failed', stage = 'failed', progress_total = 0,
					    lease_expires_at = NULL, error = '领取体检任务时所选范围内已无可体检样本',
					    finished_at = now(), updated_at = now()
					WHERE id = $1`, auditID); err != nil {
					return err
				}
				emptySkipped = true
				return nil
			}

			if _, err := tx.Exec(ctx, `UPDATE ok_pool_audits SET progress_total = $2 WHERE id = $1`, auditID, len(items)); err != nil {
				return err
			}

			backbone, _ := opts["backbone"].(string)
			weightModel := "dinov2"
			if strings.HasPrefix(backbone, "dinov3") {
				weightModel = "dinov3"
			} else if backbone == "dinov2_vitb14" {
				weightModel = "anomalib"
			}

			task = &AuditTask{
				Kind:         TaskKindAudit,
				ID:           auditID,
				PoolID:       poolID,
				Device:       targetDevice,
				Options:      opts,
				WeightsURL:   fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", weightModel),
				Items:        items,
				LeaseSeconds: int(auditLeaseDuration.Seconds()),
				ProgressURL:  fmt.Sprintf("/api/v1/compute/agent/ok-audits/%d/progress", auditID),
				CompleteURL:  fmt.Sprintf("/api/v1/compute/agent/ok-audits/%d/complete", auditID),
				FailURL:      fmt.Sprintf("/api/v1/compute/agent/ok-audits/%d/fail", auditID),
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
		if emptySkipped {
			continue
		}
		return task, nil
	}
}

// ReportAuditProgress renews the node lease and updates stage/progress counters.
func (s *Service) ReportAuditProgress(ctx context.Context, nodeID, auditID int64, in AuditProgressInput) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindAudit)
	}
	tag, err := s.db.Exec(ctx, `UPDATE ok_pool_audits
		SET stage = COALESCE(NULLIF($3, ''), stage),
		    progress_done = GREATEST(progress_done, $4),
		    progress_total = CASE WHEN $5 > 0 THEN $5 ELSE progress_total END,
		    lease_expires_at = now() + make_interval(secs => $6),
		    updated_at = now()
		WHERE id = $1 AND node_id = $2 AND status = 'running'`,
		auditID, nodeID, strings.TrimSpace(in.Stage), in.ProgressDone, in.ProgressTotal, int(auditLeaseDuration.Seconds()))
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return &Error{Kind: ErrConflict, Message: "该体检任务已不属于当前节点或已结束"}
	}
	return nil
}

// CompleteAudit persists per-item dedup + LOO scores, saves Top-K heatmaps to disk, and marks the audit succeeded.
func (s *Service) CompleteAudit(ctx context.Context, nodeID, auditID int64, in AuditCompleteInput) error {
	if s.models != nil {
		s.models.TouchWorker(nodeID, TaskKindAudit)
	}
	var poolID int64
	err := s.db.QueryRow(ctx, `SELECT pool_id FROM ok_pool_audits WHERE id = $1 AND node_id = $2 AND status = 'running'`, auditID, nodeID).Scan(&poolID)
	if errors.Is(err, pgx.ErrNoRows) {
		return &Error{Kind: ErrConflict, Message: "该体检任务已不属于当前节点或已结束"}
	}
	if err != nil {
		return err
	}

	// Save any Top-K outlier heatmap JPEGs under storage/prelabel/ok_audits/<auditID>/.
	heatmapRelByItem := make(map[int64]string)
	var writtenDir string
	if s.storage != nil {
		auditDir := filepath.Join(s.auditHeatmapsRoot(), fmt.Sprintf("%d", auditID))
		for _, it := range in.Items {
			if strings.TrimSpace(it.HeatmapB64) == "" {
				continue
			}
			raw, decErr := base64.StdEncoding.DecodeString(strings.TrimSpace(it.HeatmapB64))
			if decErr != nil || len(raw) == 0 {
				continue
			}
			if mkErr := os.MkdirAll(auditDir, 0o755); mkErr != nil {
				continue
			}
			writtenDir = auditDir
			fileName := fmt.Sprintf("item_%d.jpg", it.ItemID)
			if wrErr := os.WriteFile(filepath.Join(auditDir, fileName), raw, 0o644); wrErr == nil {
				heatmapRelByItem[it.ItemID] = fmt.Sprintf("%d/%s", auditID, fileName)
			}
		}
	}

	sumJSON, _ := json.Marshal(in.Summary)
	if len(sumJSON) == 0 {
		sumJSON = []byte(`{}`)
	}

	txErr := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		// Atomically claim completion BEFORE mutating items so a concurrent CancelAudit or reap cannot race.
		tag, err := tx.Exec(ctx, `UPDATE ok_pool_audits
			SET status = 'succeeded', stage = 'completed',
			    progress_done = progress_total, summary = $3,
			    lease_expires_at = NULL, finished_at = now(), updated_at = now()
			WHERE id = $1 AND node_id = $2 AND status = 'running'`,
			auditID, nodeID, sumJSON)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return &Error{Kind: ErrConflict, Message: "该体检任务已不属于当前节点或已结束"}
		}

		for _, it := range in.Items {
			if strings.TrimSpace(it.Error) != "" {
				continue
			}
			hm := heatmapRelByItem[it.ItemID]
			if _, err := tx.Exec(ctx, `UPDATE ok_pool_items
				SET loo_score = $3,
				    loo_rank_pct = $4,
				    dedup_cluster_id = $5,
				    is_dedup_kept = $6,
				    audit_heatmap = $7,
				    updated_at = now()
				WHERE id = $1 AND pool_id = $2`,
				it.ItemID, poolID, it.LOOScore, it.LOORankPct, strings.TrimSpace(it.DedupClusterID), it.IsDedupKept, hm); err != nil {
				return err
			}
		}
		_, _ = tx.Exec(ctx, `UPDATE ok_pools SET updated_at = now() WHERE id = $1`, poolID)
		return nil
	})
	if txErr != nil {
		if writtenDir != "" {
			_ = os.RemoveAll(writtenDir)
		}
		return txErr
	}
	return nil
}

// FailAudit records an audit failure, re-queuing if retryable and attempts remain.
func (s *Service) FailAudit(ctx context.Context, nodeID, auditID int64, in AuditFailInput) error {
	msg := strings.TrimSpace(in.Error)
	if msg == "" {
		msg = "OK 样本库净化体检执行失败"
	}
	var requeued bool
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var attempts int
		err := tx.QueryRow(ctx, `SELECT attempts FROM ok_pool_audits
			WHERE id = $1 AND node_id = $2 AND status = 'running' FOR UPDATE`, auditID, nodeID).Scan(&attempts)
		if errors.Is(err, pgx.ErrNoRows) {
			return &Error{Kind: ErrConflict, Message: "该体检任务已不属于当前节点或已结束"}
		}
		if err != nil {
			return err
		}
		if in.Retryable && attempts < auditMaxAttempts {
			if _, err := tx.Exec(ctx, `UPDATE ok_pool_audits
				SET status = 'queued', stage = 'queued', node_id = NULL, progress_done = 0,
				    lease_expires_at = NULL, error = $2, error_detail = $3, updated_at = now()
				WHERE id = $1 AND node_id = $4 AND status = 'running'`, auditID, msg, in.Detail, nodeID); err != nil {
				return err
			}
			requeued = true
			return nil
		}
		_, err = tx.Exec(ctx, `UPDATE ok_pool_audits
			SET status = 'failed', stage = 'failed', lease_expires_at = NULL,
			    error = $2, error_detail = $3, finished_at = now(), updated_at = now()
			WHERE id = $1 AND node_id = $4 AND status = 'running'`, auditID, msg, in.Detail, nodeID)
		return err
	})
	if err == nil && requeued && s.models != nil {
		s.models.NotifyTasks()
	}
	return err
}

// OpenItemHeatmap safely opens the rendered LOO outlier heatmap JPEG for one OK pool item.
func (s *Service) OpenItemHeatmap(ctx context.Context, projectID, poolID, itemID int64) (*os.File, os.FileInfo, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return nil, nil, err
	}
	var rel string
	err := s.db.QueryRow(ctx, `SELECT audit_heatmap FROM ok_pool_items WHERE id = $1 AND pool_id = $2`, itemID, poolID).Scan(&rel)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil, &Error{Kind: ErrNotFound, Message: "样本不存在"}
	}
	if err != nil {
		return nil, nil, err
	}
	rel = strings.TrimSpace(rel)
	if rel == "" || s.storage == nil {
		return nil, nil, &Error{Kind: ErrNotFound, Message: "该样本尚未生成体检热力图"}
	}
	root, err := os.OpenRoot(s.auditHeatmapsRoot())
	if err != nil {
		return nil, nil, &Error{Kind: ErrNotFound, Message: "体检热力图目录不存在"}
	}
	defer root.Close()
	f, err := root.Open(filepath.FromSlash(rel))
	if err != nil {
		return nil, nil, &Error{Kind: ErrNotFound, Message: "体检热力图文件不存在"}
	}
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() {
		_ = f.Close()
		return nil, nil, &Error{Kind: ErrNotFound, Message: "体检热力图文件无效"}
	}
	return f, fi, nil
}

func (s *Service) reapLoop(ctx context.Context) {
	ticker := time.NewTicker(auditReaperInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.reapExpiredAudits(ctx)
		}
	}
}

func (s *Service) reapExpiredAudits(ctx context.Context) {
	tagRequeue, err := s.db.Exec(ctx, `UPDATE ok_pool_audits
		SET status = 'queued', stage = 'queued', node_id = NULL, progress_done = 0, lease_expires_at = NULL,
		    error = '训练节点失联，已自动重新排队', updated_at = now()
		WHERE status = 'running' AND lease_expires_at < now() AND attempts < $1`, auditMaxAttempts)
	if err == nil && tagRequeue.RowsAffected() > 0 && s.models != nil {
		s.models.NotifyTasks()
	}
	_, _ = s.db.Exec(ctx, `UPDATE ok_pool_audits
		SET status = 'failed', stage = 'failed', lease_expires_at = NULL,
		    error = '训练节点在体检过程中失去联系（已达最大重试次数）', finished_at = now(), updated_at = now()
		WHERE status = 'running' AND lease_expires_at < now() AND attempts >= $1`, auditMaxAttempts)
}
