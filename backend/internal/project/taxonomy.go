package project

import (
	"context"
	"errors"
	"slices"
	"strings"

	"github.com/jackc/pgx/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
)

// TaxonomyRef summarizes the label taxonomy bound to a project.
type TaxonomyRef struct {
	ID         int64  `json:"id"`
	Name       string `json:"name"`
	StrictMode bool   `json:"strict_mode"`
}

// EnrichedClass pairs a project class entry (preserving raw Color for editor
// fidelity) with live metadata inherited from its bound label taxonomy.
type EnrichedClass struct {
	Name               string   `json:"name"`
	Color              string   `json:"color"`
	TaxonomyColor      string   `json:"taxonomy_color,omitempty"`
	DisplayName        string   `json:"display_name,omitempty"`
	Hotkey             string   `json:"hotkey,omitempty"`
	Aliases            []string `json:"aliases,omitempty"`
	GroupPath          []string `json:"group_path,omitempty"`
	Description        string   `json:"description,omitempty"`
	DistinguishingTips string   `json:"distinguishing_tips,omitempty"`
	Archived           bool     `json:"archived,omitempty"`
	InTaxonomy         bool     `json:"in_taxonomy,omitempty"`
}

// EnrichedClassList is the class list of a project enriched with bound taxonomy
// metadata while preserving the exact ClassList.Version hash of projects.classes.
type EnrichedClassList struct {
	Classes  []EnrichedClass
	Version  string
	Taxonomy *TaxonomyRef
}

// DatasetClassList is the merged class list across a dataset's projects with
// taxonomy metadata and strict-mode indicator for annotation workspaces.
type DatasetClassList struct {
	Classes    []EnrichedClass
	StrictMode bool
}

// ColorDiff describes a class whose project override color differs from its
// bound taxonomy color.
type ColorDiff struct {
	ClassName     string `json:"class_name"`
	ProjectColor  string `json:"project_color"`
	TaxonomyColor string `json:"taxonomy_color"`
}

// TaxonomyDiff reports structural and color differences between a project's
// class list and its currently bound label taxonomy.
type TaxonomyDiff struct {
	Taxonomy           *TaxonomyRef              `json:"taxonomy"`
	Version            string                    `json:"version"`
	NewInTaxonomy      []labeltaxonomy.ClassMeta `json:"new_in_taxonomy"`
	ArchivedInTaxonomy []string                  `json:"archived_in_taxonomy"`
	MissingInTaxonomy  []string                  `json:"missing_in_taxonomy"`
	ColorOverrides     []ColorDiff               `json:"color_overrides"`
	HasChanges         bool                      `json:"has_changes"`
}

// SyncFromTaxonomyInput applies selected non-destructive updates from the bound
// taxonomy into a project's class list.
type SyncFromTaxonomyInput struct {
	// AddClasses names classes from the bound taxonomy to append to the end of
	// projects.classes (preserving existing YOLO class IDs).
	AddClasses []string `json:"add_classes"`
	// ResetColors names classes whose project-level custom color override should
	// be cleared ("") so they inherit the taxonomy's live color.
	ResetColors []string `json:"reset_colors"`
	// BaseVersion guards against concurrent class list edits when set.
	BaseVersion *string `json:"base_version,omitempty"`
}

func enrichClass(c Class, meta *labeltaxonomy.ResolvedMeta) EnrichedClass {
	ec := EnrichedClass{Name: c.Name, Color: c.Color}
	if meta == nil {
		return ec
	}
	tm, ok := meta.ByName[c.Name]
	if !ok {
		return ec
	}
	ec.InTaxonomy = true
	ec.TaxonomyColor = tm.Color
	ec.DisplayName = tm.DisplayName
	ec.Hotkey = tm.Hotkey
	if len(tm.Aliases) > 0 {
		ec.Aliases = slices.Clone(tm.Aliases)
	}
	if len(tm.GroupPath) > 0 {
		ec.GroupPath = slices.Clone(tm.GroupPath)
	}
	ec.Description = tm.Description
	ec.DistinguishingTips = tm.DistinguishingTips
	ec.Archived = tm.Archived
	return ec
}

// ListClassesEnriched returns a project's class list enriched with live
// metadata from its bound taxonomy (if any).
func (s *Service) ListClassesEnriched(ctx context.Context, projectID int64) (EnrichedClassList, error) {
	var (
		classes []Class
		taxID   *int64
	)
	err := s.db.QueryRow(ctx, `SELECT classes, label_taxonomy_id FROM projects WHERE id = $1 AND deleted_at IS NULL`, projectID).
		Scan(&classes, &taxID)
	if errors.Is(err, pgx.ErrNoRows) {
		return EnrichedClassList{}, errProjectNotFound
	}
	if err != nil {
		return EnrichedClassList{}, err
	}
	if classes == nil {
		classes = []Class{}
	}
	meta, err := labeltaxonomy.ResolveMetaWithQuerier(ctx, s.db, taxID)
	if err != nil {
		return EnrichedClassList{}, err
	}
	items := make([]EnrichedClass, len(classes))
	for i, c := range classes {
		items[i] = enrichClass(c, meta)
	}
	var ref *TaxonomyRef
	if meta != nil {
		ref = &TaxonomyRef{
			ID:         meta.TaxonomyID,
			Name:       meta.TaxonomyName,
			StrictMode: meta.StrictMode,
		}
	}
	return EnrichedClassList{
		Classes:  items,
		Version:  ClassListVersion(classes),
		Taxonomy: ref,
	}, nil
}

// DatasetClassesEnriched merges the enriched class lists of all projects
// containing datasetID (ordered by project name; first project wins on
// duplicate class names or hotkey/alias collisions).
func (s *Service) DatasetClassesEnriched(ctx context.Context, datasetID int64) (DatasetClassList, error) {
	if err := s.datasetExists(ctx, datasetID); err != nil {
		return DatasetClassList{}, err
	}
	rows, err := s.db.Query(ctx, `
		SELECT p.classes, p.label_taxonomy_id
		FROM project_datasets pd
		JOIN projects p ON p.id = pd.project_id AND p.deleted_at IS NULL
		WHERE pd.dataset_id = $1
		ORDER BY lower(p.name), p.id`, datasetID)
	if err != nil {
		return DatasetClassList{}, err
	}
	defer rows.Close()

	type rowItem struct {
		classes []Class
		taxID   *int64
	}
	var list []rowItem
	for rows.Next() {
		var r rowItem
		if err := rows.Scan(&r.classes, &r.taxID); err != nil {
			return DatasetClassList{}, err
		}
		list = append(list, r)
	}
	if err := rows.Err(); err != nil {
		return DatasetClassList{}, err
	}

	metaCache := make(map[int64]*labeltaxonomy.ResolvedMeta)
	out := []EnrichedClass{}
	seenName := map[string]bool{}
	usedHotkeys := map[string]bool{}
	usedAliases := map[string]bool{}
	strictMode := false

	for _, item := range list {
		var meta *labeltaxonomy.ResolvedMeta
		if item.taxID != nil {
			var cached bool
			if meta, cached = metaCache[*item.taxID]; !cached {
				meta, err = labeltaxonomy.ResolveMetaWithQuerier(ctx, s.db, item.taxID)
				if err != nil {
					return DatasetClassList{}, err
				}
				metaCache[*item.taxID] = meta
			}
			if len(item.classes) > 0 && meta != nil && meta.StrictMode {
				strictMode = true
			}
		}
		for _, c := range item.classes {
			if seenName[c.Name] {
				continue
			}
			seenName[c.Name] = true
			ec := enrichClass(c, meta)
			if ec.Hotkey != "" {
				if usedHotkeys[ec.Hotkey] {
					ec.Hotkey = ""
				} else {
					usedHotkeys[ec.Hotkey] = true
				}
			}
			if len(ec.Aliases) > 0 {
				filtered := make([]string, 0, len(ec.Aliases))
				for _, a := range ec.Aliases {
					if !usedAliases[a] && !seenName[a] {
						usedAliases[a] = true
						filtered = append(filtered, a)
					}
				}
				ec.Aliases = filtered
			}
			out = append(out, ec)
		}
	}
	// Drop any alias that matches a canonical class name appearing later in the
	// merged list so exact class names always win.
	for i := range out {
		if len(out[i].Aliases) == 0 {
			continue
		}
		filtered := make([]string, 0, len(out[i].Aliases))
		for _, a := range out[i].Aliases {
			if !seenName[a] {
				filtered = append(filtered, a)
			}
		}
		out[i].Aliases = filtered
	}
	return DatasetClassList{Classes: out, StrictMode: strictMode}, nil
}

// BindTaxonomy binds a project to taxonomyID (or unbinds when nil). When
// syncNewClasses is true and taxonomyID is non-nil, active classes in the
// taxonomy not already present in projects.classes are appended to the end
// with empty project override color (inheriting taxonomy color live).
func (s *Service) BindTaxonomy(ctx context.Context, projectID int64, taxonomyID *int64, syncNewClasses bool) (Project, error) {
	if taxonomyID != nil && *taxonomyID <= 0 {
		return Project{}, &Error{Kind: ErrInvalid, Message: "标签体系 ID 无效"}
	}
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		classes, err := queryClasses(ctx, tx, projectID, true)
		if err != nil {
			return err
		}
		var meta *labeltaxonomy.ResolvedMeta
		if taxonomyID != nil {
			meta, err = labeltaxonomy.ResolveMetaWithQuerier(ctx, tx, taxonomyID)
			if err != nil {
				return err
			}
			if meta == nil {
				return &Error{Kind: ErrNotFound, Message: "所选标签体系不存在"}
			}
		}

		nextClasses := classes
		if syncNewClasses && meta != nil {
			existing := make(map[string]bool, len(classes))
			for _, c := range classes {
				existing[c.Name] = true
			}
			for _, tm := range meta.Ordered {
				if tm.Archived || existing[tm.Name] {
					continue
				}
				if len(nextClasses) >= 1000 {
					break
				}
				existing[tm.Name] = true
				nextClasses = append(nextClasses, Class{Name: tm.Name, Color: ""})
			}
		}
		if nextClasses == nil {
			nextClasses = []Class{}
		}
		_, err = tx.Exec(ctx, `
			UPDATE projects
			SET label_taxonomy_id = $2, classes = $3, updated_at = now()
			WHERE id = $1 AND deleted_at IS NULL`,
			projectID, taxonomyID, nextClasses)
		return err
	})
	if err != nil {
		return Project{}, err
	}
	return s.GetProject(ctx, projectID)
}

// TaxonomySyncDiff compares a project's current class list against its bound
// taxonomy. Returns an empty diff with Taxonomy == nil when unbound.
func (s *Service) TaxonomySyncDiff(ctx context.Context, projectID int64) (TaxonomyDiff, error) {
	var (
		classes []Class
		taxID   *int64
	)
	err := s.db.QueryRow(ctx, `SELECT classes, label_taxonomy_id FROM projects WHERE id = $1 AND deleted_at IS NULL`, projectID).
		Scan(&classes, &taxID)
	if errors.Is(err, pgx.ErrNoRows) {
		return TaxonomyDiff{}, errProjectNotFound
	}
	if err != nil {
		return TaxonomyDiff{}, err
	}
	if classes == nil {
		classes = []Class{}
	}
	diff := TaxonomyDiff{
		Version:            ClassListVersion(classes),
		NewInTaxonomy:      []labeltaxonomy.ClassMeta{},
		ArchivedInTaxonomy: []string{},
		MissingInTaxonomy:  []string{},
		ColorOverrides:     []ColorDiff{},
	}
	meta, err := labeltaxonomy.ResolveMetaWithQuerier(ctx, s.db, taxID)
	if err != nil {
		return TaxonomyDiff{}, err
	}
	if meta == nil {
		return diff, nil
	}
	diff.Taxonomy = &TaxonomyRef{
		ID:         meta.TaxonomyID,
		Name:       meta.TaxonomyName,
		StrictMode: meta.StrictMode,
	}

	inProject := make(map[string]Class, len(classes))
	for _, c := range classes {
		inProject[c.Name] = c
	}
	for _, tm := range meta.Ordered {
		if tm.Archived {
			continue
		}
		if _, ok := inProject[tm.Name]; !ok {
			diff.NewInTaxonomy = append(diff.NewInTaxonomy, tm)
		}
	}
	for _, c := range classes {
		tm, ok := meta.ByName[c.Name]
		if !ok {
			diff.MissingInTaxonomy = append(diff.MissingInTaxonomy, c.Name)
			continue
		}
		if tm.Archived {
			diff.ArchivedInTaxonomy = append(diff.ArchivedInTaxonomy, c.Name)
		}
		if c.Color != "" && tm.Color != "" && !strings.EqualFold(c.Color, tm.Color) {
			diff.ColorOverrides = append(diff.ColorOverrides, ColorDiff{
				ClassName:     c.Name,
				ProjectColor:  c.Color,
				TaxonomyColor: tm.Color,
			})
		}
	}
	diff.HasChanges = len(diff.NewInTaxonomy) > 0 ||
		len(diff.ArchivedInTaxonomy) > 0 ||
		len(diff.MissingInTaxonomy) > 0 ||
		len(diff.ColorOverrides) > 0
	return diff, nil
}

// SyncFromTaxonomy selectively appends chosen new classes from the bound
// taxonomy to the end of projects.classes (preserving existing YOLO IDs) and
// optionally clears project color overrides so live taxonomy colors apply.
func (s *Service) SyncFromTaxonomy(ctx context.Context, projectID int64, in SyncFromTaxonomyInput) (EnrichedClassList, error) {
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var (
			classes []Class
			taxID   *int64
		)
		err := tx.QueryRow(ctx, `
			SELECT classes, label_taxonomy_id FROM projects
			WHERE id = $1 AND deleted_at IS NULL FOR NO KEY UPDATE`, projectID).Scan(&classes, &taxID)
		if errors.Is(err, pgx.ErrNoRows) {
			return errProjectNotFound
		}
		if err != nil {
			return err
		}
		if classes == nil {
			classes = []Class{}
		}
		curVersion := ClassListVersion(classes)
		if in.BaseVersion != nil && *in.BaseVersion != curVersion {
			return errClassesChanged
		}
		meta, err := labeltaxonomy.ResolveMetaWithQuerier(ctx, tx, taxID)
		if err != nil {
			return err
		}
		if meta == nil {
			return &Error{Kind: ErrConflict, Message: "当前项目未关联标签体系，无法执行同步"}
		}

		addSet := make(map[string]bool, len(in.AddClasses))
		for _, name := range in.AddClasses {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			if _, ok := meta.ByName[name]; !ok {
				return newError(ErrInvalid, "类别“%s”不在关联的标签体系中", name)
			}
			addSet[name] = true
		}
		resetSet := make(map[string]bool, len(in.ResetColors))
		for _, name := range in.ResetColors {
			resetSet[strings.TrimSpace(name)] = true
		}

		next := slices.Clone(classes)
		existing := make(map[string]bool, len(next))
		for i, c := range next {
			existing[c.Name] = true
			if resetSet[c.Name] && c.Color != "" {
				next[i].Color = ""
			}
		}
		// Append new classes in taxonomy tree order to preserve deterministic ordering.
		for _, tm := range meta.Ordered {
			if addSet[tm.Name] && !existing[tm.Name] {
				existing[tm.Name] = true
				next = append(next, Class{Name: tm.Name, Color: ""})
			}
		}
		next, err = NormalizeClassList(next)
		if err != nil {
			return err
		}
		if slices.Equal(next, classes) {
			return nil
		}
		_, err = tx.Exec(ctx, `UPDATE projects SET classes = $2, updated_at = now() WHERE id = $1`, projectID, next)
		return err
	})
	if err != nil {
		return EnrichedClassList{}, err
	}
	return s.ListClassesEnriched(ctx, projectID)
}

// ExportClassesWithAliases returns the ordered class names of a project for
// YOLO export, plus the optional alias -> canonical map from its bound label
// taxonomy when applyAliases is true.
func (s *Service) ExportClassesWithAliases(ctx context.Context, projectID, datasetID int64, applyAliases bool) ([]string, map[string]string, error) {
	names, err := s.ExportClasses(ctx, projectID, datasetID)
	if err != nil {
		return nil, nil, err
	}
	if !applyAliases {
		return names, nil, nil
	}
	var taxID *int64
	if err := s.db.QueryRow(ctx, `SELECT label_taxonomy_id FROM projects WHERE id = $1 AND deleted_at IS NULL`, projectID).Scan(&taxID); err != nil {
		return nil, nil, err
	}
	meta, err := labeltaxonomy.ResolveMetaWithQuerier(ctx, s.db, taxID)
	if err != nil {
		return nil, nil, err
	}
	return names, labeltaxonomy.BuildAliasMap(meta, names), nil
}

// PushClassProfilesToTaxonomy writes project-level visual profiles (manual or
// VLM auto-summarized) back into matching class nodes of the project's bound
// label taxonomy.
func (s *Service) PushClassProfilesToTaxonomy(
	ctx context.Context,
	projectID int64,
	taxSvc *labeltaxonomy.Service,
	classNames []string,
	overwrite bool,
) (labeltaxonomy.ProfilePushResult, error) {
	if taxSvc == nil {
		return labeltaxonomy.ProfilePushResult{}, &Error{Kind: ErrConflict, Message: "标签体系服务未初始化"}
	}
	var taxID *int64
	err := s.db.QueryRow(ctx, `SELECT label_taxonomy_id FROM projects WHERE id = $1 AND deleted_at IS NULL`, projectID).Scan(&taxID)
	if errors.Is(err, pgx.ErrNoRows) {
		return labeltaxonomy.ProfilePushResult{}, errProjectNotFound
	}
	if err != nil {
		return labeltaxonomy.ProfilePushResult{}, err
	}
	if taxID == nil {
		return labeltaxonomy.ProfilePushResult{}, &Error{Kind: ErrConflict, Message: "当前项目未关联标签体系，请先关联或提取为标签体系"}
	}

	profiles, err := s.ListClassProfiles(ctx, projectID)
	if err != nil {
		return labeltaxonomy.ProfilePushResult{}, err
	}
	filterSet := map[string]bool{}
	for _, n := range classNames {
		if trimmed := strings.TrimSpace(n); trimmed != "" {
			filterSet[trimmed] = true
		}
	}
	items := make([]labeltaxonomy.ProfilePushItem, 0, len(profiles))
	for _, p := range profiles {
		if !p.HasProfile || p.Source == ClassProfileSourceTaxonomy {
			continue
		}
		if len(filterSet) > 0 && !filterSet[p.ClassName] {
			continue
		}
		items = append(items, labeltaxonomy.ProfilePushItem{
			ClassName:          p.ClassName,
			DisplayName:        p.DisplayName,
			VisualDescription:  p.VisualDescription,
			DistinguishingTips: p.DistinguishingTips,
		})
	}
	if len(items) == 0 {
		return labeltaxonomy.ProfilePushResult{}, &Error{Kind: ErrInvalid, Message: "当前项目没有可回写的视觉档案（仅会回写本项目中手动编辑或 VLM 总结的类别档案）"}
	}
	return taxSvc.PushProfiles(ctx, *taxID, items, overwrite)
}
