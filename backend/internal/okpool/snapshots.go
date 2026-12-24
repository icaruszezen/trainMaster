package okpool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
)

// CreateSnapshot freezes all verified items of the OK pool into an immutable versioned snapshot (ok-v1, ok-v2, ...).
func (s *Service) CreateSnapshot(ctx context.Context, projectID, poolID int64, in CreateSnapshotInput) (Snapshot, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return Snapshot{}, err
	}
	desc := strings.TrimSpace(in.Description)
	if len([]rune(desc)) > 500 {
		return Snapshot{}, &Error{Kind: ErrInvalid, Message: "快照说明不能超过 500 个字符"}
	}

	domKeys := make([]string, 0, len(in.DomainKeys))
	for _, dk := range in.DomainKeys {
		if t := strings.TrimSpace(dk); t != "" {
			domKeys = append(domKeys, t)
		}
	}

	var out Snapshot
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var nextVer int
		if err := tx.QueryRow(ctx, `UPDATE ok_pools
			SET snapshot_seq = snapshot_seq + 1, updated_at = now()
			WHERE id = $1 AND project_id = $2 AND deleted_at IS NULL
			RETURNING snapshot_seq`, poolID, projectID).Scan(&nextVer); err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return &Error{Kind: ErrNotFound, Message: "OK 样本库不存在"}
			}
			return err
		}

		conds := []string{"i.pool_id = $1", "i.status = 'verified'", "d.deleted_at IS NULL"}
		args := []any{poolID}
		argIdx := 2
		if !in.IncludeDuplicates {
			conds = append(conds, "i.is_dedup_kept = true")
		}
		if len(domKeys) > 0 {
			conds = append(conds, fmt.Sprintf("i.domain_key = ANY($%d)", argIdx))
			args = append(args, domKeys)
		}

		rows, err := tx.Query(ctx, fmt.Sprintf(`
			SELECT i.dataset_id, i.image_id, i.domain_key, di.rel_path, di.width, di.height
			FROM ok_pool_items i
			JOIN dataset_images di ON di.id = i.image_id
			JOIN datasets d ON d.id = i.dataset_id
			WHERE %s
			ORDER BY i.domain_key ASC, i.image_id ASC`, strings.Join(conds, " AND ")), args...)
		if err != nil {
			return err
		}
		type snapRow struct {
			datasetID int64
			imageID   int64
			domainKey string
			relPath   string
			width     *int
			height    *int
		}
		var items []snapRow
		manifestEntries := make([]manifestEntry, 0)
		domainCounts := make(map[string]int)
		for rows.Next() {
			var r snapRow
			if err := rows.Scan(&r.datasetID, &r.imageID, &r.domainKey, &r.relPath, &r.width, &r.height); err != nil {
				rows.Close()
				return err
			}
			items = append(items, r)
			manifestEntries = append(manifestEntries, manifestEntry{ImageID: r.imageID, DomainKey: r.domainKey})
			domainCounts[r.domainKey]++
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return err
		}
		rows.Close()

		if len(items) == 0 {
			return &Error{Kind: ErrInvalid, Message: "正式 OK 池中没有可冻结的样本，请先导入并转正 OK 样本"}
		}

		manifestHash := ComputeManifestHash(manifestEntries)
		domJSON, _ := json.Marshal(domainCounts)

		var snap Snapshot
		err = tx.QueryRow(ctx, `INSERT INTO ok_pool_snapshots
			(pool_id, project_id, version, description, image_count, domain_counts, manifest_hash)
			VALUES ($1, $2, $3, $4, $5, $6, $7)
			RETURNING id, pool_id, project_id, version, description, image_count, manifest_hash, created_at`,
			poolID, projectID, nextVer, desc, len(items), domJSON, manifestHash).Scan(
			&snap.ID, &snap.PoolID, &snap.ProjectID, &snap.Version, &snap.Description,
			&snap.ImageCount, &snap.ManifestHash, &snap.CreatedAt)
		if err != nil {
			return err
		}
		snap.DomainCounts = domainCounts
		snap.CreatedAt = snap.CreatedAt.UTC()

		copyRows := make([][]any, len(items))
		for i, it := range items {
			copyRows[i] = []any{snap.ID, it.datasetID, it.imageID, it.domainKey, it.relPath, it.width, it.height}
		}
		if _, err := tx.CopyFrom(
			ctx,
			pgx.Identifier{"ok_pool_snapshot_items"},
			[]string{"snapshot_id", "dataset_id", "image_id", "domain_key", "rel_path", "width", "height"},
			pgx.CopyFromRows(copyRows),
		); err != nil {
			return err
		}
		out = snap
		return nil
	})
	if err != nil {
		return Snapshot{}, err
	}
	return out, nil
}

// ListSnapshots lists all frozen snapshots of a pool, newest first.
func (s *Service) ListSnapshots(ctx context.Context, projectID, poolID int64) ([]Snapshot, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return nil, err
	}
	rows, err := s.db.Query(ctx, `
		SELECT id, pool_id, project_id, version, description, image_count, domain_counts, manifest_hash, created_at
		FROM ok_pool_snapshots
		WHERE pool_id = $1
		ORDER BY version DESC`, poolID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]Snapshot, 0)
	for rows.Next() {
		snap, err := scanSnapshot(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, snap)
	}
	return out, rows.Err()
}

// GetSnapshot fetches one snapshot metadata record.
func (s *Service) GetSnapshot(ctx context.Context, projectID, poolID, snapshotID int64) (Snapshot, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return Snapshot{}, err
	}
	row := s.db.QueryRow(ctx, `
		SELECT id, pool_id, project_id, version, description, image_count, domain_counts, manifest_hash, created_at
		FROM ok_pool_snapshots
		WHERE id = $1 AND pool_id = $2`, snapshotID, poolID)
	snap, err := scanSnapshot(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return Snapshot{}, &Error{Kind: ErrNotFound, Message: "OK 快照不存在"}
	}
	return snap, err
}

func (s *Service) latestSnapshot(ctx context.Context, poolID int64) (*Snapshot, error) {
	row := s.db.QueryRow(ctx, `
		SELECT id, pool_id, project_id, version, description, image_count, domain_counts, manifest_hash, created_at
		FROM ok_pool_snapshots
		WHERE pool_id = $1
		ORDER BY version DESC LIMIT 1`, poolID)
	snap, err := scanSnapshot(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &snap, nil
}

func scanSnapshot(sc poolScanner) (Snapshot, error) {
	var snap Snapshot
	var domRaw []byte
	if err := sc.Scan(&snap.ID, &snap.PoolID, &snap.ProjectID, &snap.Version, &snap.Description, &snap.ImageCount, &domRaw, &snap.ManifestHash, &snap.CreatedAt); err != nil {
		return Snapshot{}, err
	}
	snap.DomainCounts = map[string]int{}
	if len(domRaw) > 0 {
		_ = json.Unmarshal(domRaw, &snap.DomainCounts)
	}
	snap.CreatedAt = snap.CreatedAt.UTC()
	return snap, nil
}

// DiffSnapshots computes per-domain added/removed/unchanged image deltas between base and target snapshots.
func (s *Service) DiffSnapshots(ctx context.Context, projectID, poolID, baseID, targetID int64) (SnapshotDiff, error) {
	baseSnap, err := s.GetSnapshot(ctx, projectID, poolID, baseID)
	if err != nil {
		return SnapshotDiff{}, err
	}
	targetSnap, err := s.GetSnapshot(ctx, projectID, poolID, targetID)
	if err != nil {
		return SnapshotDiff{}, err
	}

	loadMap := func(snapID int64) (map[int64]string, error) {
		rows, err := s.db.Query(ctx, `SELECT image_id, domain_key FROM ok_pool_snapshot_items WHERE snapshot_id = $1`, snapID)
		if err != nil {
			return nil, err
		}
		defer rows.Close()
		m := make(map[int64]string)
		for rows.Next() {
			var iid int64
			var dk string
			if err := rows.Scan(&iid, &dk); err != nil {
				return nil, err
			}
			m[iid] = dk
		}
		return m, rows.Err()
	}

	baseMap, err := loadMap(baseID)
	if err != nil {
		return SnapshotDiff{}, err
	}
	targetMap, err := loadMap(targetID)
	if err != nil {
		return SnapshotDiff{}, err
	}

	perDom := make(map[string]DomainDiff)
	var added, removed, unchanged int
	for iid, dk := range targetMap {
		if baseDK, ok := baseMap[iid]; ok {
			if baseDK == dk {
				unchanged++
				d := perDom[dk]
				d.Unchanged++
				perDom[dk] = d
			} else {
				// Image moved from baseDK to dk: count as removed from baseDK and added to dk.
				removed++
				oldD := perDom[baseDK]
				oldD.Removed++
				perDom[baseDK] = oldD

				added++
				newD := perDom[dk]
				newD.Added++
				perDom[dk] = newD
			}
		} else {
			added++
			d := perDom[dk]
			d.Added++
			perDom[dk] = d
		}
	}
	for iid, dk := range baseMap {
		if _, ok := targetMap[iid]; !ok {
			removed++
			d := perDom[dk]
			d.Removed++
			perDom[dk] = d
		}
	}

	return SnapshotDiff{
		BaseSnapshotID:   baseSnap.ID,
		BaseVersion:      baseSnap.Version,
		TargetSnapshotID: targetSnap.ID,
		TargetVersion:    targetSnap.Version,
		AddedCount:       added,
		RemovedCount:     removed,
		UnchangedCount:   unchanged,
		PerDomain:        perDom,
	}, nil
}
