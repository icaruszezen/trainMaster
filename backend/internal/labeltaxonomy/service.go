package labeltaxonomy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Options configures a Service.
type Options struct {
	DB     *pgxpool.Pool
	Logger *slog.Logger
}

// Service manages reusable multi-set label taxonomies.
type Service struct {
	db  *pgxpool.Pool
	log *slog.Logger
}

// NewService constructs a Service.
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	return &Service{db: o.DB, log: log}
}

type querier interface {
	Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}

func mapUniqueError(err error) error {
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) && pgErr.Code == "23505" {
		switch pgErr.ConstraintName {
		case "label_taxonomies_name_lower_key":
			return errNameTaken
		case "label_taxonomy_nodes_class_name_key":
			return &Error{Kind: ErrConflict, Message: "该标签体系中已存在同名类别"}
		case "label_taxonomy_nodes_hotkey_key":
			return &Error{Kind: ErrConflict, Message: "该快捷键已被体系内其它类别占用"}
		}
		return &Error{Kind: ErrConflict, Message: "名称或唯一约束冲突，请检查后重试"}
	}
	return err
}

func escapeLike(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`)
	return r.Replace(s)
}

// List returns all label taxonomies ordered by updated_at desc, id desc,
// optionally filtered by a case-insensitive search substring against taxonomy
// name, description, or contained node names / display names / aliases.
func (s *Service) List(ctx context.Context, search string) ([]Taxonomy, error) {
	search = strings.TrimSpace(search)
	var (
		rows pgx.Rows
		err  error
	)
	const baseSQL = `
		SELECT
			t.id, t.name, t.description, t.strict_mode, t.created_at, t.updated_at,
			COALESCE(ns.class_count, 0),
			COALESCE(ns.active_class_count, 0),
			COALESCE(ns.archived_class_count, 0),
			COALESCE(ns.group_count, 0),
			COALESCE(ns.alias_count, 0),
			COALESCE(ns.hotkey_count, 0),
			COALESCE(ps.bound_project_count, 0)
		FROM label_taxonomies t
		LEFT JOIN (
			SELECT
				taxonomy_id,
				COUNT(*) FILTER (WHERE kind = 'class')::int AS class_count,
				COUNT(*) FILTER (WHERE kind = 'class' AND NOT archived)::int AS active_class_count,
				COUNT(*) FILTER (WHERE kind = 'class' AND archived)::int AS archived_class_count,
				COUNT(*) FILTER (WHERE kind = 'group')::int AS group_count,
				COALESCE(SUM(jsonb_array_length(aliases)) FILTER (WHERE kind = 'class'), 0)::int AS alias_count,
				COUNT(*) FILTER (WHERE kind = 'class' AND hotkey <> '')::int AS hotkey_count
			FROM label_taxonomy_nodes
			GROUP BY taxonomy_id
		) ns ON ns.taxonomy_id = t.id
		LEFT JOIN (
			SELECT label_taxonomy_id, COUNT(*)::int AS bound_project_count
			FROM projects
			WHERE deleted_at IS NULL AND label_taxonomy_id IS NOT NULL
			GROUP BY label_taxonomy_id
		) ps ON ps.label_taxonomy_id = t.id`

	if search == "" {
		rows, err = s.db.Query(ctx, baseSQL+` ORDER BY t.updated_at DESC, t.id DESC`)
	} else {
		pattern := "%" + escapeLike(search) + "%"
		rows, err = s.db.Query(ctx, baseSQL+`
			WHERE t.name ILIKE $1 ESCAPE '\'
			   OR t.description ILIKE $1 ESCAPE '\'
			   OR EXISTS (
					SELECT 1 FROM label_taxonomy_nodes n
					WHERE n.taxonomy_id = t.id
					  AND (
						n.name ILIKE $1 ESCAPE '\'
						OR n.display_name ILIKE $1 ESCAPE '\'
						OR EXISTS (
							SELECT 1 FROM jsonb_array_elements_text(n.aliases) AS a(val)
							WHERE a.val ILIKE $1 ESCAPE '\'
						)
					  )
			   )
			ORDER BY t.updated_at DESC, t.id DESC`, pattern)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := []Taxonomy{}
	for rows.Next() {
		var t Taxonomy
		if err := rows.Scan(
			&t.ID, &t.Name, &t.Description, &t.StrictMode, &t.CreatedAt, &t.UpdatedAt,
			&t.ClassCount, &t.ActiveClassCount, &t.ArchivedClassCount,
			&t.GroupCount, &t.AliasCount, &t.HotkeyCount, &t.BoundProjectCount,
		); err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// Get loads a complete TaxonomyDetail including ordered tree nodes, version
// hash, and bound live projects.
func (s *Service) Get(ctx context.Context, id int64) (TaxonomyDetail, error) {
	return getDetail(ctx, s.db, id, false)
}

func getDetail(ctx context.Context, q querier, id int64, forUpdate bool) (TaxonomyDetail, error) {
	sql := `SELECT id, name, description, strict_mode, created_at, updated_at FROM label_taxonomies WHERE id = $1`
	if forUpdate {
		sql += " FOR UPDATE"
	}
	var t Taxonomy
	err := q.QueryRow(ctx, sql, id).Scan(&t.ID, &t.Name, &t.Description, &t.StrictMode, &t.CreatedAt, &t.UpdatedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return TaxonomyDetail{}, errTaxonomyNotFound
	}
	if err != nil {
		return TaxonomyDetail{}, err
	}

	rawNodes, err := queryNodes(ctx, q, id)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	ordered := orderAndAnnotateNodes(rawNodes)
	for _, n := range ordered {
		if n.Kind == KindGroup {
			t.GroupCount++
		} else {
			t.ClassCount++
			if n.Archived {
				t.ArchivedClassCount++
			} else {
				t.ActiveClassCount++
			}
			t.AliasCount += len(n.Aliases)
			if n.Hotkey != "" {
				t.HotkeyCount++
			}
		}
	}

	projects, err := queryBoundProjects(ctx, q, id)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	t.BoundProjectCount = len(projects)

	return TaxonomyDetail{
		Taxonomy:      t,
		Version:       computeTaxonomyVersion(t, ordered),
		Nodes:         ordered,
		BoundProjects: projects,
	}, nil
}

func queryNodes(ctx context.Context, q querier, taxonomyID int64) ([]Node, error) {
	rows, err := q.Query(ctx, `
		SELECT id, taxonomy_id, parent_id, kind, name, display_name, color, hotkey,
		       aliases, description, distinguishing_tips, archived, sort_order,
		       created_at, updated_at
		FROM label_taxonomy_nodes
		WHERE taxonomy_id = $1
		ORDER BY sort_order ASC, id ASC`, taxonomyID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := []Node{}
	for rows.Next() {
		var (
			n          Node
			aliasesRaw []byte
		)
		if err := rows.Scan(
			&n.ID, &n.TaxonomyID, &n.ParentID, &n.Kind, &n.Name, &n.DisplayName,
			&n.Color, &n.Hotkey, &aliasesRaw, &n.Description, &n.DistinguishingTips,
			&n.Archived, &n.SortOrder, &n.CreatedAt, &n.UpdatedAt,
		); err != nil {
			return nil, err
		}
		if len(aliasesRaw) > 0 {
			_ = json.Unmarshal(aliasesRaw, &n.Aliases)
		}
		if n.Aliases == nil {
			n.Aliases = []string{}
		}
		n.GroupPath = []string{}
		out = append(out, n)
	}
	return out, rows.Err()
}

func queryBoundProjects(ctx context.Context, q querier, taxonomyID int64) ([]ProjectRef, error) {
	rows, err := q.Query(ctx, `
		SELECT id, name, classes
		FROM projects
		WHERE deleted_at IS NULL AND label_taxonomy_id = $1
		ORDER BY lower(name), id`, taxonomyID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type rawCls struct {
		Name string `json:"name"`
	}
	out := []ProjectRef{}
	for rows.Next() {
		var (
			p          ProjectRef
			classesRaw []byte
		)
		if err := rows.Scan(&p.ID, &p.Name, &classesRaw); err != nil {
			return nil, err
		}
		var raw []rawCls
		if len(classesRaw) > 0 {
			_ = json.Unmarshal(classesRaw, &raw)
		}
		names := make([]string, 0, len(raw))
		for _, c := range raw {
			if c.Name != "" {
				names = append(names, c.Name)
			}
		}
		p.ClassNames = names
		p.ClassCount = len(names)
		out = append(out, p)
	}
	return out, rows.Err()
}

func insertNormalizedTree(ctx context.Context, tx pgx.Tx, taxonomyID int64, ordered []normalizedNode) error {
	keyToID := make(map[string]int64, len(ordered))
	for _, n := range ordered {
		var parentID *int64
		if n.parentKey != "" {
			pid, ok := keyToID[n.parentKey]
			if !ok {
				return newError(ErrInvalid, "节点“%s”的父节点顺序无效", n.name)
			}
			parentID = &pid
		}
		aliasesJSON, err := json.Marshal(n.aliases)
		if err != nil {
			return err
		}
		var newID int64
		err = tx.QueryRow(ctx, `
			INSERT INTO label_taxonomy_nodes (
				taxonomy_id, parent_id, kind, name, display_name, color, hotkey,
				aliases, description, distinguishing_tips, archived, sort_order
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12)
			RETURNING id`,
			taxonomyID, parentID, n.kind, n.name, n.displayName, n.color, n.hotkey,
			aliasesJSON, n.description, n.distinguishingTips, n.archived, n.sortOrder,
		).Scan(&newID)
		if err != nil {
			return mapUniqueError(err)
		}
		keyToID[n.key] = newID
	}
	return nil
}

// Create inserts a new label taxonomy (optionally with initial nodes).
func (s *Service) Create(ctx context.Context, in CreateInput) (TaxonomyDetail, error) {
	name, err := NormalizeTaxonomyName(in.Name)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	desc, err := NormalizeTaxonomyDescription(in.Description)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	ordered, err := normalizeAndValidateTree(in.Nodes)
	if err != nil {
		return TaxonomyDetail{}, err
	}

	var id int64
	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		if err := tx.QueryRow(ctx, `
			INSERT INTO label_taxonomies (name, description, strict_mode)
			VALUES ($1, $2, $3)
			RETURNING id`, name, desc, in.StrictMode).Scan(&id); err != nil {
			return mapUniqueError(err)
		}
		if len(ordered) > 0 {
			if err := insertNormalizedTree(ctx, tx, id, ordered); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return s.Get(ctx, id)
}

// Update modifies taxonomy-level name, description, or strict_mode.
func (s *Service) Update(ctx context.Context, id int64, in UpdateInput) (TaxonomyDetail, error) {
	var detail TaxonomyDetail
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, id, true)
		if err != nil {
			return err
		}
		if in.BaseVersion != nil && *in.BaseVersion != cur.Version {
			return errVersionConflict
		}
		name := cur.Name
		if in.Name != nil {
			name, err = NormalizeTaxonomyName(*in.Name)
			if err != nil {
				return err
			}
		}
		desc := cur.Description
		if in.Description != nil {
			desc, err = NormalizeTaxonomyDescription(*in.Description)
			if err != nil {
				return err
			}
		}
		strict := cur.StrictMode
		if in.StrictMode != nil {
			strict = *in.StrictMode
		}
		if name != cur.Name || desc != cur.Description || strict != cur.StrictMode {
			if _, err := tx.Exec(ctx, `
				UPDATE label_taxonomies
				SET name = $2, description = $3, strict_mode = $4, updated_at = now()
				WHERE id = $1`, id, name, desc, strict); err != nil {
				return mapUniqueError(err)
			}
		}
		detail, err = getDetail(ctx, tx, id, false)
		return err
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return detail, nil
}

// Delete deletes a label taxonomy. Any projects bound to it are automatically
// unbound via ON DELETE SET NULL while retaining their own projects.classes.
func (s *Service) Delete(ctx context.Context, id int64) error {
	tag, err := s.db.Exec(ctx, `DELETE FROM label_taxonomies WHERE id = $1`, id)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return errTaxonomyNotFound
	}
	return nil
}

// Duplicate clones an existing taxonomy and its entire tree under a new name.
func (s *Service) Duplicate(ctx context.Context, id int64, rawName string) (TaxonomyDetail, error) {
	src, err := s.Get(ctx, id)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	name := strings.TrimSpace(rawName)
	if name == "" {
		name, err = s.pickCopyName(ctx, src.Name)
		if err != nil {
			return TaxonomyDetail{}, err
		}
	}
	nodes := nodesToReplaceInputs(src.Nodes)
	return s.Create(ctx, CreateInput{
		Name:        name,
		Description: src.Description,
		StrictMode:  src.StrictMode,
		Nodes:       nodes,
	})
}

func (s *Service) pickCopyName(ctx context.Context, base string) (string, error) {
	rows, err := s.db.Query(ctx, `SELECT lower(name) FROM label_taxonomies`)
	if err != nil {
		return "", err
	}
	defer rows.Close()
	taken := map[string]bool{}
	for rows.Next() {
		var n string
		if err := rows.Scan(&n); err != nil {
			return "", err
		}
		taken[n] = true
	}
	if err := rows.Err(); err != nil {
		return "", err
	}
	for i := 1; i <= 999; i++ {
		suffix := " 副本"
		if i > 1 {
			suffix = fmt.Sprintf(" 副本 %d", i)
		}
		candidate := truncateRunes(base, MaxTaxonomyNameRune-len([]rune(suffix))) + suffix
		if !taken[strings.ToLower(candidate)] {
			return candidate, nil
		}
	}
	return "", &Error{Kind: ErrConflict, Message: "无法生成可用的副本名称，请手动输入新名称"}
}

func truncateRunes(s string, max int) string {
	rs := []rune(s)
	if len(rs) <= max {
		return s
	}
	if max <= 0 {
		return ""
	}
	return string(rs[:max])
}

func nodesToReplaceInputs(nodes []Node) []ReplaceNodeInput {
	out := make([]ReplaceNodeInput, len(nodes))
	for i, n := range nodes {
		id := n.ID
		var parentKey string
		if n.ParentID != nil {
			parentKey = "id:" + strconv.FormatInt(*n.ParentID, 10)
		}
		out[i] = ReplaceNodeInput{
			ID:                 &id,
			Key:                "id:" + strconv.FormatInt(n.ID, 10),
			ParentID:           n.ParentID,
			ParentKey:          parentKey,
			Kind:               n.Kind,
			Name:               n.Name,
			DisplayName:        n.DisplayName,
			Color:              n.Color,
			Hotkey:             n.Hotkey,
			Aliases:            slices.Clone(n.Aliases),
			Description:        n.Description,
			DistinguishingTips: n.DistinguishingTips,
			Archived:           n.Archived,
			SortOrder:          n.SortOrder,
		}
	}
	return out
}

// CreateNode inserts a single node into an existing taxonomy after validating
// the resulting full tree (depth, uniqueness, aliases, hotkeys).
func (s *Service) CreateNode(ctx context.Context, taxonomyID int64, in CreateNodeInput) (TaxonomyDetail, error) {
	if in.ParentID != nil && *in.ParentID <= 0 {
		return TaxonomyDetail{}, &Error{Kind: ErrInvalid, Message: "指定的目标父节点不存在"}
	}
	var detail TaxonomyDetail
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		if in.BaseVersion != nil && *in.BaseVersion != cur.Version {
			return errVersionConflict
		}
		if len(cur.Nodes) >= MaxNodes {
			return newError(ErrInvalid, "单套标签体系最多包含 %d 个节点", MaxNodes)
		}

		// Compute default sort_order at the end of the target parent's children.
		sortOrder := 0
		if in.SortOrder != nil {
			sortOrder = *in.SortOrder
		} else {
			maxOrder := -1
			for _, n := range cur.Nodes {
				if sameParentID(n.ParentID, in.ParentID) && n.SortOrder > maxOrder {
					maxOrder = n.SortOrder
				}
			}
			sortOrder = maxOrder + 1
		}

		combined := nodesToReplaceInputs(cur.Nodes)
		var parentKey string
		if in.ParentID != nil && *in.ParentID > 0 {
			parentKey = "id:" + strconv.FormatInt(*in.ParentID, 10)
		}
		combined = append(combined, ReplaceNodeInput{
			Key:                "new:0",
			ParentID:           in.ParentID,
			ParentKey:          parentKey,
			Kind:               in.Kind,
			Name:               in.Name,
			DisplayName:        in.DisplayName,
			Color:              in.Color,
			Hotkey:             in.Hotkey,
			Aliases:            in.Aliases,
			Description:        in.Description,
			DistinguishingTips: in.DistinguishingTips,
			Archived:           in.Archived,
			SortOrder:          sortOrder,
		})
		ordered, err := normalizeAndValidateTree(combined)
		if err != nil {
			return err
		}
		// Locate the validated new node and insert it directly to keep existing IDs stable.
		var created normalizedNode
		for _, n := range ordered {
			if n.key == "new:0" {
				created = n
				break
			}
		}
		var parentID *int64
		if created.parentKey != "" && strings.HasPrefix(created.parentKey, "id:") {
			pid, perr := strconv.ParseInt(strings.TrimPrefix(created.parentKey, "id:"), 10, 64)
			if perr != nil || pid <= 0 {
				return &Error{Kind: ErrInvalid, Message: "指定的目标父节点不存在"}
			}
			parentID = &pid
		}
		aliasesJSON, err := json.Marshal(created.aliases)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO label_taxonomy_nodes (
				taxonomy_id, parent_id, kind, name, display_name, color, hotkey,
				aliases, description, distinguishing_tips, archived, sort_order
			) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12)`,
			taxonomyID, parentID, created.kind, created.name, created.displayName,
			created.color, created.hotkey, aliasesJSON, created.description,
			created.distinguishingTips, created.archived, created.sortOrder,
		); err != nil {
			return mapUniqueError(err)
		}
		if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
			return err
		}
		detail, err = getDetail(ctx, tx, taxonomyID, false)
		return err
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return detail, nil
}

func sameParentID(a, b *int64) bool {
	if a == nil && b == nil {
		return true
	}
	return a != nil && b != nil && *a == *b
}

// UpdateNode modifies a single node in a taxonomy while keeping all node IDs stable.
func (s *Service) UpdateNode(ctx context.Context, taxonomyID, nodeID int64, in UpdateNodeInput) (TaxonomyDetail, error) {
	if in.ParentIDSet && in.ParentID != nil && *in.ParentID <= 0 {
		return TaxonomyDetail{}, &Error{Kind: ErrInvalid, Message: "指定的目标父节点不存在"}
	}
	var detail TaxonomyDetail
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		if in.BaseVersion != nil && *in.BaseVersion != cur.Version {
			return errVersionConflict
		}

		combined := nodesToReplaceInputs(cur.Nodes)
		targetIdx := -1
		for i := range combined {
			if combined[i].ID != nil && *combined[i].ID == nodeID {
				targetIdx = i
				break
			}
		}
		if targetIdx < 0 {
			return errNodeNotFound
		}

		t := &combined[targetIdx]
		if in.ParentIDSet {
			t.ParentID = in.ParentID
			if in.ParentID != nil && *in.ParentID > 0 {
				t.ParentKey = "id:" + strconv.FormatInt(*in.ParentID, 10)
			} else {
				t.ParentKey = ""
			}
		}
		if in.Kind != nil {
			t.Kind = *in.Kind
			if t.Kind == KindGroup {
				t.Hotkey = ""
				t.Aliases = []string{}
			}
		}
		if in.Name != nil {
			t.Name = *in.Name
		}
		if in.DisplayName != nil {
			t.DisplayName = *in.DisplayName
		}
		if in.Color != nil {
			t.Color = *in.Color
		}
		if in.Hotkey != nil {
			t.Hotkey = *in.Hotkey
		}
		if in.Aliases != nil {
			t.Aliases = slices.Clone(*in.Aliases)
		}
		if in.Description != nil {
			t.Description = *in.Description
		}
		if in.DistinguishingTips != nil {
			t.DistinguishingTips = *in.DistinguishingTips
		}
		if in.Archived != nil {
			t.Archived = *in.Archived
		}
		if in.SortOrder != nil {
			t.SortOrder = *in.SortOrder
		}

		ordered, err := normalizeAndValidateTree(combined)
		if err != nil {
			return err
		}

		targetKey := "id:" + strconv.FormatInt(nodeID, 10)
		var updated normalizedNode
		for _, n := range ordered {
			if n.key == targetKey {
				updated = n
				break
			}
		}

		var parentID *int64
		if updated.parentKey != "" && strings.HasPrefix(updated.parentKey, "id:") {
			pid, _ := strconv.ParseInt(strings.TrimPrefix(updated.parentKey, "id:"), 10, 64)
			parentID = &pid
		}
		aliasesJSON, err := json.Marshal(updated.aliases)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `
			UPDATE label_taxonomy_nodes
			SET parent_id = $2, kind = $3, name = $4, display_name = $5, color = $6,
			    hotkey = $7, aliases = $8::jsonb, description = $9, distinguishing_tips = $10,
			    archived = $11, sort_order = $12, updated_at = now()
			WHERE id = $1 AND taxonomy_id = $13`,
			nodeID, parentID, updated.kind, updated.name, updated.displayName, updated.color,
			updated.hotkey, aliasesJSON, updated.description, updated.distinguishingTips,
			updated.archived, updated.sortOrder, taxonomyID,
		); err != nil {
			return mapUniqueError(err)
		}
		if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
			return err
		}
		detail, err = getDetail(ctx, tx, taxonomyID, false)
		return err
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return detail, nil
}

// DeleteNode deletes a node from a taxonomy. When promoteChildren is true, its
// direct children move up to the deleted node's parent (if valid); otherwise
// the entire subtree is removed via ON DELETE CASCADE.
func (s *Service) DeleteNode(ctx context.Context, taxonomyID, nodeID int64, promoteChildren bool, baseVersion *string) (TaxonomyDetail, error) {
	var detail TaxonomyDetail
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		if baseVersion != nil && *baseVersion != cur.Version {
			return errVersionConflict
		}
		var target *Node
		for i := range cur.Nodes {
			if cur.Nodes[i].ID == nodeID {
				target = &cur.Nodes[i]
				break
			}
		}
		if target == nil {
			return errNodeNotFound
		}

		if promoteChildren {
			var parentSiblings []Node
			var directChildren []Node
			for _, n := range cur.Nodes {
				if sameParentID(n.ParentID, target.ParentID) {
					parentSiblings = append(parentSiblings, n)
				}
				if n.ParentID != nil && *n.ParentID == nodeID {
					directChildren = append(directChildren, n)
				}
			}
			mergedSiblings := make([]Node, 0, len(parentSiblings)-1+len(directChildren))
			for _, s := range parentSiblings {
				if s.ID == nodeID {
					mergedSiblings = append(mergedSiblings, directChildren...)
				} else {
					mergedSiblings = append(mergedSiblings, s)
				}
			}
			for idx, sib := range mergedSiblings {
				if _, err := tx.Exec(ctx, `
					UPDATE label_taxonomy_nodes
					SET parent_id = $2, sort_order = $3, updated_at = now()
					WHERE taxonomy_id = $1 AND id = $4`,
					taxonomyID, target.ParentID, idx, sib.ID); err != nil {
					return mapUniqueError(err)
				}
			}
		}
		if _, err := tx.Exec(ctx, `DELETE FROM label_taxonomy_nodes WHERE id = $1 AND taxonomy_id = $2`, nodeID, taxonomyID); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
			return err
		}
		// Re-validate resulting tree (catches sibling group name collision on promote).
		detail, err = getDetail(ctx, tx, taxonomyID, false)
		if err != nil {
			return err
		}
		if promoteChildren {
			if _, verr := normalizeAndValidateTree(nodesToReplaceInputs(detail.Nodes)); verr != nil {
				return verr
			}
		}
		return nil
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return detail, nil
}

// ReplaceNodes replaces the full node tree of a taxonomy atomically (used for
// drag/drop reordering, reparenting, or batch edits) with optimistic locking,
// preserving existing node IDs and created_at timestamps for kept nodes.
func (s *Service) ReplaceNodes(ctx context.Context, taxonomyID int64, nodes []ReplaceNodeInput, baseVersion *string) (TaxonomyDetail, error) {
	ordered, err := normalizeAndValidateTree(nodes)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	var detail TaxonomyDetail
	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		if baseVersion != nil && *baseVersion != cur.Version {
			return errVersionConflict
		}

		validExisting := make(map[int64]bool, len(cur.Nodes))
		for _, n := range cur.Nodes {
			validExisting[n.ID] = true
		}
		keepSet := make(map[int64]bool, len(ordered))
		keepIDs := make([]int64, 0, len(ordered))
		for i := range ordered {
			if ordered[i].existingID == nil {
				continue
			}
			eid := *ordered[i].existingID
			if !validExisting[eid] {
				ordered[i].existingID = nil
				continue
			}
			if keepSet[eid] {
				return newError(ErrInvalid, "节点 ID %d 重复", eid)
			}
			keepSet[eid] = true
			keepIDs = append(keepIDs, eid)
		}

		// Phase A: neutralize kept rows before deleting removed nodes so
		// ON DELETE CASCADE from deleted parents cannot drop reparented kept
		// children, and unique indexes on (taxonomy_id, name) / (taxonomy_id, hotkey)
		// never conflict when swapping names or hotkeys in one batch.
		if len(keepIDs) > 0 {
			if _, err := tx.Exec(ctx, `
				UPDATE label_taxonomy_nodes
				SET parent_id = NULL,
				    hotkey = '',
				    name = '__tm_swap_' || md5(random()::text) || '_' || id::text
				WHERE taxonomy_id = $1 AND id = ANY($2)`,
				taxonomyID, keepIDs); err != nil {
				return err
			}
		}

		// Phase B: delete removed rows.
		if len(keepIDs) == 0 {
			if _, err := tx.Exec(ctx, `DELETE FROM label_taxonomy_nodes WHERE taxonomy_id = $1`, taxonomyID); err != nil {
				return err
			}
		} else {
			if _, err := tx.Exec(ctx, `DELETE FROM label_taxonomy_nodes WHERE taxonomy_id = $1 AND NOT (id = ANY($2))`, taxonomyID, keepIDs); err != nil {
				return err
			}
		}

		// Phase C: apply updates and inserts in parent-before-child DFS order.
		keyToID := make(map[string]int64, len(ordered))
		for _, n := range ordered {
			var parentID *int64
			if n.parentKey != "" {
				pid, ok := keyToID[n.parentKey]
				if !ok {
					return newError(ErrInvalid, "节点“%s”的父节点顺序无效", n.name)
				}
				parentID = &pid
			}
			aliasesJSON, err := json.Marshal(n.aliases)
			if err != nil {
				return err
			}
			if n.existingID != nil && keepSet[*n.existingID] {
				eid := *n.existingID
				if _, err := tx.Exec(ctx, `
					UPDATE label_taxonomy_nodes
					SET parent_id = $2, kind = $3, name = $4, display_name = $5, color = $6,
					    hotkey = $7, aliases = $8::jsonb, description = $9, distinguishing_tips = $10,
					    archived = $11, sort_order = $12, updated_at = now()
					WHERE id = $1 AND taxonomy_id = $13`,
					eid, parentID, n.kind, n.name, n.displayName, n.color,
					n.hotkey, aliasesJSON, n.description, n.distinguishingTips,
					n.archived, n.sortOrder, taxonomyID,
				); err != nil {
					return mapUniqueError(err)
				}
				keyToID[n.key] = eid
			} else {
				var newID int64
				if err := tx.QueryRow(ctx, `
					INSERT INTO label_taxonomy_nodes (
						taxonomy_id, parent_id, kind, name, display_name, color, hotkey,
						aliases, description, distinguishing_tips, archived, sort_order
					) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12)
					RETURNING id`,
					taxonomyID, parentID, n.kind, n.name, n.displayName, n.color, n.hotkey,
					aliasesJSON, n.description, n.distinguishingTips, n.archived, n.sortOrder,
				).Scan(&newID); err != nil {
					return mapUniqueError(err)
				}
				keyToID[n.key] = newID
			}
		}

		if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
			return err
		}
		detail, err = getDetail(ctx, tx, taxonomyID, false)
		return err
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return detail, nil
}

// ExportJSON returns the portable JSON payload for a taxonomy.
func (s *Service) ExportJSON(ctx context.Context, id int64) (ExportPayload, error) {
	detail, err := s.Get(ctx, id)
	if err != nil {
		return ExportPayload{}, err
	}
	return ExportPayload{
		SchemaVersion: ExportSchemaVersion,
		Name:          detail.Name,
		Description:   detail.Description,
		StrictMode:    detail.StrictMode,
		Nodes:         buildExportTree(detail.Nodes),
	}, nil
}

// ImportJSON creates a new taxonomy from a portable ExportPayload.
func (s *Service) ImportJSON(ctx context.Context, payload ExportPayload, nameOverride string) (TaxonomyDetail, error) {
	if payload.SchemaVersion != 0 && payload.SchemaVersion != ExportSchemaVersion {
		return TaxonomyDetail{}, newError(ErrInvalid, "不支持的标签体系文件版本：%d", payload.SchemaVersion)
	}
	if payload.Nodes == nil {
		return TaxonomyDetail{}, &Error{Kind: ErrInvalid, Message: "标签体系 JSON 缺少 nodes 节点列表"}
	}
	name := strings.TrimSpace(nameOverride)
	if name == "" {
		name = payload.Name
	}
	flat, err := flattenExportNodes(payload.Nodes)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return s.Create(ctx, CreateInput{
		Name:        name,
		Description: payload.Description,
		StrictMode:  payload.StrictMode,
		Nodes:       flat,
	})
}

// ExportClassesTxt exports active (or all) class canonical names in tree order,
// one per line, compatible with YOLO / LabelImg classes.txt.
func (s *Service) ExportClassesTxt(ctx context.Context, id int64, includeArchived bool) (name string, content string, err error) {
	detail, err := s.Get(ctx, id)
	if err != nil {
		return "", "", err
	}
	var lines []string
	for _, n := range detail.Nodes {
		if n.Kind != KindClass {
			continue
		}
		if n.Archived && !includeArchived {
			continue
		}
		lines = append(lines, n.Name)
	}
	if len(lines) == 0 {
		return detail.Name, "", nil
	}
	return detail.Name, strings.Join(lines, "\n") + "\n", nil
}

// ImportClassesTxt appends missing class names from a classes.txt payload into
// an existing taxonomy (optionally under parentID), skipping duplicates or
// names already claimed as aliases.
func (s *Service) ImportClassesTxt(ctx context.Context, taxonomyID int64, text string, parentID *int64) (ImportClassesTxtResult, error) {
	if parentID != nil && *parentID <= 0 {
		return ImportClassesTxtResult{}, &Error{Kind: ErrInvalid, Message: "指定的目标父节点不存在"}
	}
	names, err := ParseClassesTxt(text)
	if err != nil {
		return ImportClassesTxtResult{}, err
	}

	var res ImportClassesTxtResult
	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		existingNames := map[string]bool{}
		existingAliases := map[string]bool{}
		maxOrder := -1
		var parentDepth int
		if parentID != nil {
			found := false
			for _, n := range cur.Nodes {
				if n.ID == *parentID {
					found = true
					parentDepth = n.Depth
					break
				}
			}
			if !found {
				return &Error{Kind: ErrInvalid, Message: "指定的目标父节点不存在"}
			}
			if parentDepth >= MaxDepth {
				return newError(ErrInvalid, "目标父节点已达最大层级深度（%d 级），无法继续在其下导入", MaxDepth)
			}
		}
		for _, n := range cur.Nodes {
			if n.Kind == KindClass {
				existingNames[n.Name] = true
				for _, a := range n.Aliases {
					existingAliases[a] = true
				}
			}
			sameParent := (n.ParentID == nil && parentID == nil) ||
				(n.ParentID != nil && parentID != nil && *n.ParentID == *parentID)
			if sameParent && n.SortOrder > maxOrder {
				maxOrder = n.SortOrder
			}
		}

		toAdd := make([]string, 0, len(names))
		for _, name := range names {
			if existingNames[name] || existingAliases[name] {
				res.Skipped++
				continue
			}
			toAdd = append(toAdd, name)
		}
		if len(cur.Nodes)+len(toAdd) > MaxNodes {
			return newError(ErrInvalid, "导入后节点总数将超过上限（最多 %d 个）", MaxNodes)
		}

		for i, name := range toAdd {
			if _, err := tx.Exec(ctx, `
				INSERT INTO label_taxonomy_nodes (
					taxonomy_id, parent_id, kind, name, sort_order
				) VALUES ($1, $2, 'class', $3, $4)`,
				taxonomyID, parentID, name, maxOrder+1+i); err != nil {
				return mapUniqueError(err)
			}
			res.Added++
		}
		if res.Added > 0 {
			if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
				return err
			}
		}
		detail, err := getDetail(ctx, tx, taxonomyID, false)
		if err != nil {
			return err
		}
		res.Taxonomy = detail
		return nil
	})
	if err != nil {
		return ImportClassesTxtResult{}, err
	}
	return res, nil
}

// ExtractFromProject creates a new label taxonomy from an existing project's
// classes and VLM visual profiles, optionally binding that project immediately.
func (s *Service) ExtractFromProject(ctx context.Context, in ExtractFromProjectInput) (TaxonomyDetail, error) {
	if in.ProjectID <= 0 {
		return TaxonomyDetail{}, &Error{Kind: ErrInvalid, Message: "请选择有效的项目"}
	}
	var (
		projectName string
		classesRaw  []byte
		sourceTaxID *int64
	)
	err := s.db.QueryRow(ctx, `
		SELECT name, classes, label_taxonomy_id FROM projects
		WHERE id = $1 AND deleted_at IS NULL`, in.ProjectID).Scan(&projectName, &classesRaw, &sourceTaxID)
	if errors.Is(err, pgx.ErrNoRows) {
		return TaxonomyDetail{}, errProjectNotFound
	}
	if err != nil {
		return TaxonomyDetail{}, err
	}

	type rawClass struct {
		Name  string `json:"name"`
		Color string `json:"color"`
	}
	var classes []rawClass
	if len(classesRaw) > 0 {
		_ = json.Unmarshal(classesRaw, &classes)
	}
	if len(classes) == 0 {
		return TaxonomyDetail{}, newError(ErrInvalid, "项目“%s”还没有类别列表，无法提取为标签体系", projectName)
	}

	sourceMeta, err := ResolveMetaWithQuerier(ctx, s.db, sourceTaxID)
	if err != nil {
		return TaxonomyDetail{}, err
	}

	// Load existing VLM / manual class profiles from project_class_profiles.
	type rawProfile struct {
		DisplayName        string
		VisualDescription  string
		DistinguishingTips string
	}
	profiles := map[string]rawProfile{}
	prows, err := s.db.Query(ctx, `
		SELECT class_name, display_name, visual_description, distinguishing_tips
		FROM project_class_profiles
		WHERE project_id = $1`, in.ProjectID)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	for prows.Next() {
		var cname string
		var p rawProfile
		if err := prows.Scan(&cname, &p.DisplayName, &p.VisualDescription, &p.DistinguishingTips); err != nil {
			prows.Close()
			return TaxonomyDetail{}, err
		}
		profiles[cname] = p
	}
	prows.Close()
	if err := prows.Err(); err != nil {
		return TaxonomyDetail{}, err
	}

	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = truncateRunes(projectName, MaxTaxonomyNameRune-len([]rune(" 标签体系"))) + " 标签体系"
	}
	name, err = NormalizeTaxonomyName(name)
	if err != nil {
		return TaxonomyDetail{}, err
	}
	desc, err := NormalizeTaxonomyDescription(in.Description)
	if err != nil {
		return TaxonomyDetail{}, err
	}

	inProjectClass := make(map[string]bool, len(classes))
	for _, c := range classes {
		inProjectClass[strings.TrimSpace(c.Name)] = true
	}
	usedHotkeys := make(map[string]bool)
	usedAliases := make(map[string]bool)

	sanitizeSingleLine := func(raw string) string {
		return strings.Map(func(r rune) rune {
			if isControlChar(r) {
				return ' '
			}
			return r
		}, raw)
	}

	replaceNodes := make([]ReplaceNodeInput, 0, len(classes))
	for i, c := range classes {
		p := profiles[c.Name]
		color := c.Color
		displayName := sanitizeSingleLine(p.DisplayName)
		visualDesc := p.VisualDescription
		tips := p.DistinguishingTips
		var hotkey string
		var aliases []string
		if sourceMeta != nil {
			if tm, ok := sourceMeta.ByName[c.Name]; ok {
				if strings.TrimSpace(color) == "" {
					color = tm.Color
				}
				if strings.TrimSpace(displayName) == "" {
					displayName = tm.DisplayName
				}
				if strings.TrimSpace(visualDesc) == "" {
					visualDesc = tm.Description
				}
				if strings.TrimSpace(tips) == "" {
					tips = tm.DistinguishingTips
				}
				if tm.Hotkey != "" && !usedHotkeys[tm.Hotkey] {
					hotkey = tm.Hotkey
					usedHotkeys[tm.Hotkey] = true
				}
				for _, a := range tm.Aliases {
					if !inProjectClass[a] && !usedAliases[a] {
						usedAliases[a] = true
						aliases = append(aliases, a)
					}
				}
			}
		}
		replaceNodes = append(replaceNodes, ReplaceNodeInput{
			Key:                "ext:" + strconv.Itoa(i),
			Kind:               KindClass,
			Name:               c.Name,
			DisplayName:        displayName,
			Color:              color,
			Hotkey:             hotkey,
			Aliases:            aliases,
			Description:        visualDesc,
			DistinguishingTips: tips,
			SortOrder:          i,
		})
	}
	ordered, err := normalizeAndValidateTree(replaceNodes)
	if err != nil {
		return TaxonomyDetail{}, err
	}

	var taxonomyID int64
	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		if err := tx.QueryRow(ctx, `
			INSERT INTO label_taxonomies (name, description, strict_mode)
			VALUES ($1, $2, $3)
			RETURNING id`, name, desc, in.StrictMode).Scan(&taxonomyID); err != nil {
			return mapUniqueError(err)
		}
		if err := insertNormalizedTree(ctx, tx, taxonomyID, ordered); err != nil {
			return err
		}
		if in.BindProject {
			if _, err := tx.Exec(ctx, `
				UPDATE projects SET label_taxonomy_id = $2, updated_at = now()
				WHERE id = $1 AND deleted_at IS NULL`, in.ProjectID, taxonomyID); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return TaxonomyDetail{}, err
	}
	return s.Get(ctx, taxonomyID)
}

// ResolveMeta returns live resolved metadata for one taxonomy, or nil if
// taxonomyID is nil or no longer exists.
func (s *Service) ResolveMeta(ctx context.Context, taxonomyID *int64) (*ResolvedMeta, error) {
	return ResolveMetaWithQuerier(ctx, s.db, taxonomyID)
}

// ResolveMetaWithQuerier resolves taxonomy metadata using any pgx querier.
func ResolveMetaWithQuerier(ctx context.Context, q querier, taxonomyID *int64) (*ResolvedMeta, error) {
	if taxonomyID == nil || *taxonomyID <= 0 {
		return nil, nil
	}
	var (
		tName      string
		strictMode bool
	)
	err := q.QueryRow(ctx, `SELECT name, strict_mode FROM label_taxonomies WHERE id = $1`, *taxonomyID).Scan(&tName, &strictMode)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	rawNodes, err := queryNodes(ctx, q, *taxonomyID)
	if err != nil {
		return nil, err
	}
	ordered := orderAndAnnotateNodes(rawNodes)
	meta := &ResolvedMeta{
		TaxonomyID:       *taxonomyID,
		TaxonomyName:     tName,
		StrictMode:       strictMode,
		ByName:           make(map[string]ClassMeta, len(ordered)),
		Ordered:          make([]ClassMeta, 0, len(ordered)),
		AliasToCanonical: make(map[string]string),
	}
	for _, n := range ordered {
		if n.Kind != KindClass {
			continue
		}
		cm := ClassMeta{
			NodeID:             n.ID,
			Name:               n.Name,
			DisplayName:        n.DisplayName,
			Color:              n.Color,
			Hotkey:             n.Hotkey,
			Aliases:            slices.Clone(n.Aliases),
			GroupPath:          slices.Clone(n.GroupPath),
			Description:        n.Description,
			DistinguishingTips: n.DistinguishingTips,
			Archived:           n.Archived,
			SortOrder:          n.SortOrder,
		}
		meta.ByName[n.Name] = cm
		meta.Ordered = append(meta.Ordered, cm)
		for _, a := range n.Aliases {
			meta.AliasToCanonical[a] = n.Name
		}
	}
	return meta, nil
}

// BuildAliasMap filters a taxonomy's alias map to only entries whose canonical
// target is in targetClassNames and whose alias itself is NOT an exact member
// of targetClassNames (exact class names always take precedence).
func BuildAliasMap(meta *ResolvedMeta, targetClassNames []string) map[string]string {
	if meta == nil || len(meta.AliasToCanonical) == 0 || len(targetClassNames) == 0 {
		return nil
	}
	inTarget := make(map[string]bool, len(targetClassNames))
	for _, name := range targetClassNames {
		inTarget[name] = true
	}
	out := make(map[string]string)
	for alias, canonical := range meta.AliasToCanonical {
		if inTarget[canonical] && !inTarget[alias] {
			out[alias] = canonical
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// PushProfiles writes VLM/manual visual profile definitions into matching class
// nodes of a taxonomy. When overwrite is false, only blank fields on the target
// taxonomy node are filled.
func (s *Service) PushProfiles(ctx context.Context, taxonomyID int64, items []ProfilePushItem, overwrite bool) (ProfilePushResult, error) {
	if len(items) == 0 {
		return ProfilePushResult{}, nil
	}
	var res ProfilePushResult
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, err := getDetail(ctx, tx, taxonomyID, true)
		if err != nil {
			return err
		}
		byName := make(map[string]Node, len(cur.Nodes))
		for _, n := range cur.Nodes {
			if n.Kind == KindClass {
				byName[n.Name] = n
			}
		}
		for _, item := range items {
			node, ok := byName[strings.TrimSpace(item.ClassName)]
			if !ok {
				res.Skipped++
				continue
			}
			dn, err := NormalizeDisplayName(item.DisplayName)
			if err != nil {
				return err
			}
			desc, err := NormalizeLongText(item.VisualDescription, "缺陷定义", MaxDescriptionRune)
			if err != nil {
				return err
			}
			tips, err := NormalizeLongText(item.DistinguishingTips, "判定要点", MaxTipsRune)
			if err != nil {
				return err
			}
			nextDN := node.DisplayName
			nextDesc := node.Description
			nextTips := node.DistinguishingTips
			if overwrite {
				if dn != "" {
					nextDN = dn
				}
				if desc != "" {
					nextDesc = desc
				}
				if tips != "" {
					nextTips = tips
				}
			} else {
				if nextDN == "" && dn != "" {
					nextDN = dn
				}
				if nextDesc == "" && desc != "" {
					nextDesc = desc
				}
				if nextTips == "" && tips != "" {
					nextTips = tips
				}
			}
			if nextDN == node.DisplayName && nextDesc == node.Description && nextTips == node.DistinguishingTips {
				res.Skipped++
				continue
			}
			if _, err := tx.Exec(ctx, `
				UPDATE label_taxonomy_nodes
				SET display_name = $2, description = $3, distinguishing_tips = $4, updated_at = now()
				WHERE id = $1 AND taxonomy_id = $5`,
				node.ID, nextDN, nextDesc, nextTips, taxonomyID); err != nil {
				return err
			}
			node.DisplayName = nextDN
			node.Description = nextDesc
			node.DistinguishingTips = nextTips
			byName[node.Name] = node
			res.Updated++
		}
		if res.Updated > 0 {
			if _, err := tx.Exec(ctx, `UPDATE label_taxonomies SET updated_at = now() WHERE id = $1`, taxonomyID); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return ProfilePushResult{}, err
	}
	return res, nil
}
