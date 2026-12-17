package project

import (
	"context"
	"encoding/json"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
)

const (
	ClassProfileSourceManual   = "manual"
	ClassProfileSourceVLMAuto  = "vlm_auto"
	ClassProfileSourceTaxonomy = "taxonomy"

	maxProfileDisplayRunes = 80
	maxProfileDescRunes    = 800
	maxProfileTipsRunes    = 800
)

// ClassProfileSampleRef records one labeled sample crop used by VLM when
// auto-summarizing a class's visual definition.
type ClassProfileSampleRef struct {
	DatasetID   int64   `json:"dataset_id"`
	DatasetName string  `json:"dataset_name"`
	ImageID     int64   `json:"image_id"`
	FileName    string  `json:"file_name"`
	X1          float64 `json:"x1"`
	Y1          float64 `json:"y1"`
	X2          float64 `json:"x2"`
	Y2          float64 `json:"y2"`
}

// ClassProfile pairs a project class with its optional Chinese visual
// definition, distinguishing tips, provenance, and live labeled sample counts.
type ClassProfile struct {
	ClassName          string                  `json:"class_name"`
	Color              string                  `json:"color"`
	DisplayName        string                  `json:"display_name"`
	VisualDescription  string                  `json:"visual_description"`
	DistinguishingTips string                  `json:"distinguishing_tips"`
	Source             string                  `json:"source"` // manual | vlm_auto
	SampleCount        int                     `json:"sample_count"`
	SampleRefs         []ClassProfileSampleRef `json:"sample_refs"`
	VLMPresetID        *int64                  `json:"vlm_preset_id,omitempty"`
	LabeledObjectCount int                     `json:"labeled_object_count"`
	LabeledImageCount  int                     `json:"labeled_image_count"`
	HasProfile         bool                    `json:"has_profile"`
	UpdatedAt          *time.Time              `json:"updated_at,omitempty"`
}

// UpsertClassProfileInput updates or creates the visual profile of one class.
type UpsertClassProfileInput struct {
	ClassName          string                  `json:"class_name"`
	DisplayName        string                  `json:"display_name"`
	VisualDescription  string                  `json:"visual_description"`
	DistinguishingTips string                  `json:"distinguishing_tips"`
	Source             string                  `json:"source,omitempty"`
	SampleCount        *int                    `json:"sample_count,omitempty"`
	SampleRefs         []ClassProfileSampleRef `json:"sample_refs,omitempty"`
	VLMPresetID        *int64                  `json:"vlm_preset_id,omitempty"`
}

// ListClassProfiles returns one ClassProfile per class in the project's class
// list (preserving class order), merged with persisted project_class_profiles
// rows and live labeled sample counts across the project's datasets.
func (s *Service) ListClassProfiles(ctx context.Context, projectID int64) ([]ClassProfile, error) {
	cl, err := s.ListClasses(ctx, projectID)
	if err != nil {
		return nil, err
	}
	var taxID *int64
	_ = s.db.QueryRow(ctx, `SELECT label_taxonomy_id FROM projects WHERE id = $1 AND deleted_at IS NULL`, projectID).Scan(&taxID)
	taxMeta, err := labeltaxonomy.ResolveMetaWithQuerier(ctx, s.db, taxID)
	if err != nil {
		return nil, err
	}
	labels, err := queryLabels(ctx, s.db, projectID)
	if err != nil {
		return nil, err
	}
	labelByName := make(map[string]Label, len(labels))
	for _, lb := range labels {
		labelByName[lb.Name] = lb
	}

	// Also count objects stored in the latest ready review version per
	// (dataset_id, rel_path) so projects whose annotations live mainly in review
	// versions report accurate, deduplicated counts (without multiplying across
	// cumulative CI/CD review versions).
	verRows, err := s.db.Query(ctx, `WITH latest_ver_imgs AS (
			SELECT DISTINCT ON (d.id, vi.rel_path) vi.labels
			FROM project_datasets pd
			JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL
			JOIN dataset_versions dv ON dv.dataset_id = d.id AND dv.status = 'ready' AND dv.deleted_at IS NULL
			JOIN dataset_version_images vi ON vi.version_id = dv.id
			WHERE pd.project_id = $1
			ORDER BY d.id, vi.rel_path, dv.major DESC, dv.minor DESC, dv.id DESC
		)
		SELECT lc.key, sum(lc.value::bigint)::bigint, count(*)::int
		FROM latest_ver_imgs lvi
		CROSS JOIN LATERAL jsonb_each_text(lvi.labels) AS lc
		WHERE lc.value::bigint > 0
		GROUP BY lc.key`, projectID)
	if err == nil {
		for verRows.Next() {
			var k string
			var objs int64
			var imgs int
			if verRows.Scan(&k, &objs, &imgs) == nil {
				cur := labelByName[k]
				if cur.ObjectCount == 0 {
					cur.Name = k
					cur.ObjectCount = int(objs)
					cur.ImageCount = imgs
					labelByName[k] = cur
				}
			}
		}
		verRows.Close()
	}

	rows, err := s.db.Query(ctx, `SELECT class_name, display_name, visual_description, distinguishing_tips,
			source, sample_count, sample_refs, vlm_preset_id, updated_at
		FROM project_class_profiles
		WHERE project_id = $1`, projectID)
	if err != nil {
		return nil, err
	}
	type persistedRow struct {
		displayName string
		visualDesc  string
		tips        string
		source      string
		sampleCount int
		sampleRefs  []ClassProfileSampleRef
		vlmPresetID *int64
		updatedAt   time.Time
	}
	persisted := make(map[string]persistedRow)
	for rows.Next() {
		var (
			name      string
			r         persistedRow
			sampleRaw []byte
		)
		if scanErr := rows.Scan(
			&name, &r.displayName, &r.visualDesc, &r.tips,
			&r.source, &r.sampleCount, &sampleRaw, &r.vlmPresetID, &r.updatedAt,
		); scanErr != nil {
			rows.Close()
			return nil, scanErr
		}
		if len(sampleRaw) > 0 {
			_ = json.Unmarshal(sampleRaw, &r.sampleRefs)
		}
		if r.sampleRefs == nil {
			r.sampleRefs = []ClassProfileSampleRef{}
		}
		persisted[name] = r
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := make([]ClassProfile, 0, len(cl.Classes))
	for _, c := range cl.Classes {
		lb := labelByName[c.Name]
		item := ClassProfile{
			ClassName:          c.Name,
			Color:              c.Color,
			Source:             ClassProfileSourceManual,
			SampleRefs:         []ClassProfileSampleRef{},
			LabeledObjectCount: lb.ObjectCount,
			LabeledImageCount:  lb.ImageCount,
		}
		if p, ok := persisted[c.Name]; ok {
			item.DisplayName = p.displayName
			item.VisualDescription = p.visualDesc
			item.DistinguishingTips = p.tips
			item.Source = p.source
			item.SampleCount = p.sampleCount
			item.SampleRefs = p.sampleRefs
			item.VLMPresetID = p.vlmPresetID
			t := p.updatedAt.UTC()
			item.UpdatedAt = &t
			item.HasProfile = strings.TrimSpace(p.displayName) != "" ||
				strings.TrimSpace(p.visualDesc) != "" ||
				strings.TrimSpace(p.tips) != ""
		}
		if taxMeta != nil {
			if tm, ok := taxMeta.ByName[c.Name]; ok {
				if strings.TrimSpace(item.DisplayName) == "" && strings.TrimSpace(tm.DisplayName) != "" {
					item.DisplayName = tm.DisplayName
				}
				if !item.HasProfile {
					hasTaxProfile := strings.TrimSpace(tm.Description) != "" ||
						strings.TrimSpace(tm.DistinguishingTips) != ""
					if hasTaxProfile {
						item.VisualDescription = tm.Description
						item.DistinguishingTips = tm.DistinguishingTips
						item.Source = ClassProfileSourceTaxonomy
						item.HasProfile = true
					}
				}
				if item.Color == "" && tm.Color != "" {
					item.Color = tm.Color
				}
			}
		}
		out = append(out, item)
	}
	return out, nil
}

// UpsertClassProfiles saves or updates one or more class visual profiles for a
// project and returns the refreshed full profile list.
func (s *Service) UpsertClassProfiles(ctx context.Context, projectID int64, items []UpsertClassProfileInput) ([]ClassProfile, error) {
	cl, err := s.ListClasses(ctx, projectID)
	if err != nil {
		return nil, err
	}
	if len(items) == 0 {
		return s.ListClassProfiles(ctx, projectID)
	}
	validClasses := make(map[string]bool, len(cl.Classes))
	for _, c := range cl.Classes {
		validClasses[c.Name] = true
	}

	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		for _, in := range items {
			name := strings.TrimSpace(in.ClassName)
			if name == "" {
				return newError(ErrInvalid, "类别名称不能为空")
			}
			if !validClasses[name] {
				return newError(ErrInvalid, "类别「%s」不在当前项目的类别列表中", name)
			}
			display := strings.TrimSpace(in.DisplayName)
			if utf8.RuneCountInString(display) > maxProfileDisplayRunes {
				display = string([]rune(display)[:maxProfileDisplayRunes])
			}
			desc := strings.TrimSpace(in.VisualDescription)
			if utf8.RuneCountInString(desc) > maxProfileDescRunes {
				desc = string([]rune(desc)[:maxProfileDescRunes])
			}
			tips := strings.TrimSpace(in.DistinguishingTips)
			if utf8.RuneCountInString(tips) > maxProfileTipsRunes {
				tips = string([]rune(tips)[:maxProfileTipsRunes])
			}
			source := strings.TrimSpace(in.Source)
			if source != ClassProfileSourceVLMAuto {
				source = ClassProfileSourceManual
			}
			sampleCount := 0
			if in.SampleCount != nil && *in.SampleCount >= 0 {
				sampleCount = *in.SampleCount
			}
			refs := in.SampleRefs
			if refs == nil {
				refs = []ClassProfileSampleRef{}
			}
			refsJSON, merr := json.Marshal(refs)
			if merr != nil {
				return merr
			}
			var presetID *int64
			if in.VLMPresetID != nil && *in.VLMPresetID > 0 {
				v := *in.VLMPresetID
				presetID = &v
			}

			if in.SampleCount == nil && in.SampleRefs == nil && source == ClassProfileSourceManual {
				// Preserve existing sample provenance when a user manually refines text.
				if _, err := tx.Exec(ctx, `INSERT INTO project_class_profiles (
						project_id, class_name, display_name, visual_description, distinguishing_tips,
						source, sample_count, sample_refs, vlm_preset_id, updated_at
					) VALUES ($1, $2, $3, $4, $5, 'manual', 0, '[]'::jsonb, $6, now())
					ON CONFLICT (project_id, class_name) DO UPDATE SET
						display_name = EXCLUDED.display_name,
						visual_description = EXCLUDED.visual_description,
						distinguishing_tips = EXCLUDED.distinguishing_tips,
						source = 'manual',
						updated_at = now()`,
					projectID, name, display, desc, tips, presetID); err != nil {
					return err
				}
			} else {
				if _, err := tx.Exec(ctx, `INSERT INTO project_class_profiles (
						project_id, class_name, display_name, visual_description, distinguishing_tips,
						source, sample_count, sample_refs, vlm_preset_id, updated_at
					) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, now())
					ON CONFLICT (project_id, class_name) DO UPDATE SET
						display_name = EXCLUDED.display_name,
						visual_description = EXCLUDED.visual_description,
						distinguishing_tips = EXCLUDED.distinguishing_tips,
						source = EXCLUDED.source,
						sample_count = EXCLUDED.sample_count,
						sample_refs = EXCLUDED.sample_refs,
						vlm_preset_id = EXCLUDED.vlm_preset_id,
						updated_at = now()`,
					projectID, name, display, desc, tips, source, sampleCount, refsJSON, presetID); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return s.ListClassProfiles(ctx, projectID)
}
