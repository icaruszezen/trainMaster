package review

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path"
	"slices"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/reviewfile"
)

// PrelabelImageInput describes one pre-annotated target image that becomes
// part of a prelabel-generated review task.
type PrelabelImageInput struct {
	DatasetID   int64
	ImageID     int64
	Boxes       []ResultBox
	Error       string          // non-empty when pre-annotation failed on this image
	AIMetadata  json.RawMessage // optional structured VLM rationale / mask refs
	AIBucket    string          // optional AI triage priority bucket (p0_leak..p3_ok)
	AIRiskScore float64         // optional risk score [0, 1] for descending risk sorting
}

// CreatePrelabelReviewInput describes a ready review task generated
// automatically upon completion of a pre-annotation job.
type CreatePrelabelReviewInput struct {
	PrelabelJobID int64
	Name          string
	Description   string
	ProjectID     *int64
	ProjectName   string
	PrelabelRef   PrelabelRef
	ClassNames    []string
	DatasetIDs    []int64
	Images        []PrelabelImageInput
	StartedAt     *time.Time
}

// CreateFromPrelabel creates a ready review task populated with the results
// of a completed pre-annotation job: only the target images (not OK samples)
// are included, all images start with status "pending" for human review,
// VOC files are written into the review folder, and AI rationale metadata is
// preserved per image.
func (s *Service) CreateFromPrelabel(ctx context.Context, in CreatePrelabelReviewInput) (Review, error) {
	if len(in.Images) == 0 {
		return Review{}, &Error{Kind: ErrInvalid, Message: "没有可生成审图任务的预标注图片"}
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = fmt.Sprintf("预标注 #%d 审图", in.PrelabelJobID)
	}
	name, err := normalizeName(name)
	if err != nil {
		return Review{}, err
	}
	desc, err := normalizeDescription(in.Description)
	if err != nil {
		return Review{}, err
	}

	// Preserve dataset order from in.DatasetIDs, keeping only datasets that
	// actually have target images in in.Images.
	byDataset := map[int64][]PrelabelImageInput{}
	var orderedDatasetIDs []int64
	for _, img := range in.Images {
		byDataset[img.DatasetID] = append(byDataset[img.DatasetID], img)
	}
	for _, did := range in.DatasetIDs {
		if len(byDataset[did]) > 0 && !slices.Contains(orderedDatasetIDs, did) {
			orderedDatasetIDs = append(orderedDatasetIDs, did)
		}
	}
	for did := range byDataset {
		if !slices.Contains(orderedDatasetIDs, did) {
			orderedDatasetIDs = append(orderedDatasetIDs, did)
		}
	}
	if len(orderedDatasetIDs) == 0 {
		return Review{}, &Error{Kind: ErrInvalid, Message: "没有可生成审图任务的数据集"}
	}

	// Collect unique class names from explicit list + predicted boxes.
	classSeen := map[string]bool{}
	classNames := make([]string, 0, len(in.ClassNames))
	addClass := func(raw string) {
		c := cleanLabel(raw, maxLabelRunes)
		if c != "" && !classSeen[c] {
			classSeen[c] = true
			classNames = append(classNames, c)
		}
	}
	for _, c := range in.ClassNames {
		addClass(c)
	}
	for _, img := range in.Images {
		for _, b := range img.Boxes {
			addClass(b.Name)
		}
	}

	projName := strings.TrimSpace(in.ProjectName)
	if projName == "" {
		projName = "智能预标注"
	}
	var projIDVal int64
	if in.ProjectID != nil {
		projIDVal = *in.ProjectID
	}
	ref := ModelRef{
		ID:          0,
		ProjectID:   projIDVal,
		ProjectName: projName,
		Version:     0,
		YOLOVersion: "prelabel",
		Task:        "detect",
		FileName:    strings.Join(in.PrelabelRef.Models, " → "),
		ClassNames:  classNames,
	}
	if ref.FileName == "" {
		ref.FileName = "智能预标注"
	}
	options := InferenceOptions{
		Conf:   defaultConf,
		IoU:    defaultIoU,
		MaxDet: defaultMaxDet,
	}
	pref := in.PrelabelRef
	if pref.Models == nil {
		pref.Models = []string{}
	}

	ctx, cancel := s.detach(ctx)
	defer cancel()

	var reviewID int64
	var dir string
	now := s.clock().UTC()
	startedAt := now
	if in.StartedAt != nil {
		startedAt = in.StartedAt.UTC()
	}

	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		datasets, err := lockDatasets(ctx, tx, orderedDatasetIDs)
		if err != nil {
			return err
		}
		// Resolve live dataset_images rows for each target image so we keep
		// exact path, size, mod_time, width, height, and skip deleted images.
		imageIDs := make([]int64, 0, len(in.Images))
		for _, img := range in.Images {
			imageIDs = append(imageIDs, img.ImageID)
		}
		rows, err := tx.Query(ctx, `SELECT id, dataset_id, rel_path, size_bytes, mod_time, width, height
			FROM dataset_images WHERE id = ANY($1)`, imageIDs)
		if err != nil {
			return err
		}
		type liveImg struct {
			id, datasetID int64
			relPath       string
			size          int64
			modTime       time.Time
			width, height *int
		}
		live := map[int64]liveImg{}
		var li liveImg
		if _, err := pgx.ForEachRow(rows, []any{&li.id, &li.datasetID, &li.relPath, &li.size, &li.modTime, &li.width, &li.height}, func() error {
			c := li
			live[li.id] = c
			return nil
		}); err != nil {
			return err
		}

		// Filter to existing images and compute layout paths.
		used := map[string]bool{}
		var layout []reviewfile.LayoutImage
		type entry struct {
			ds    *datasetRow
			live  liveImg
			input PrelabelImageInput
		}
		var entries []entry
		var activeDatasets []*datasetRow
		for _, d := range datasets {
			d.folder = reviewfile.Folder(d.dirName, d.id, func(key string) bool { return used[key] })
			used[reviewfile.FoldKey(d.folder)] = true
			count := 0
			for _, inp := range byDataset[d.id] {
				l, ok := live[inp.ImageID]
				if !ok || l.datasetID != d.id {
					continue
				}
				layout = append(layout, reviewfile.LayoutImage{Folder: d.folder, RelPath: l.relPath})
				entries = append(entries, entry{ds: d, live: l, input: inp})
				count++
			}
			if count > 0 {
				activeDatasets = append(activeDatasets, d)
			}
		}
		if len(entries) == 0 {
			return &Error{Kind: ErrInvalid, Message: "预标注的目标图片已不在数据集中，无法生成审图任务"}
		}
		placements := reviewfile.Layout(layout)

		// Validate optional project still exists.
		var validProjectID *int64
		if in.ProjectID != nil && *in.ProjectID > 0 {
			var exists bool
			if err := tx.QueryRow(ctx, "SELECT EXISTS (SELECT 1 FROM projects WHERE id = $1 AND deleted_at IS NULL)", *in.ProjectID).Scan(&exists); err != nil {
				return err
			}
			if exists {
				pid := *in.ProjectID
				validProjectID = &pid
			}
		}

		if err := tx.QueryRow(ctx, `INSERT INTO reviews (
				name, description, source_kind, prelabel_job_id, prelabel_ref,
				model_id, project_id, model_ref, options, status, started_at, finished_at
			) VALUES ($1, $2, $3, $4, $5, NULL, $6, $7, $8, 'ready', $9, $10) RETURNING id`,
			name, desc, SourceKindPrelabel, in.PrelabelJobID, pref,
			validProjectID, ref, options, startedAt, now).Scan(&reviewID); err != nil {
			return err
		}

		dsRows := make([][]any, len(activeDatasets))
		for i, d := range activeDatasets {
			dsRows[i] = []any{reviewID, d.id, i, d.folder, d.name}
		}
		if _, err := tx.CopyFrom(ctx, pgx.Identifier{"review_datasets"},
			[]string{"review_id", "dataset_id", "position", "folder", "dataset_name"}, pgx.CopyFromRows(dsRows)); err != nil {
			return fmt.Errorf("insert prelabel review datasets: %w", err)
		}

		dir = s.reviewDir(reviewID)
		s.busy.add(dir)
		if err := s.createReviewFolder(dir, taskDescription{
			ReviewID: reviewID, Name: name, Description: desc, Model: ref, Options: options,
			Datasets: manifestDatasets(activeDatasets), ImageCount: len(entries), CreatedAt: now,
		}); err != nil {
			return err
		}
		root, err := os.OpenRoot(dir)
		if err != nil {
			return fmt.Errorf("open review folder: %w", err)
		}
		defer root.Close()

		imgRows := make([][]any, 0, len(entries))
		for pos, e := range entries {
			p := placements[pos]
			var (
				infErr      string
				predictions []Prediction
				objCount    int
				labels      map[string]int
				annVersion  string
			)
			if e.input.Error != "" {
				infErr = cleanText(strings.TrimSpace(e.input.Error), maxErrorRunes)
				predictions = []Prediction{}
				labels = map[string]int{}
			} else {
				w, h := 0, 0
				if e.live.width != nil && e.live.height != nil {
					w, h = *e.live.width, *e.live.height
				}
				predictions = sanitizeBoxes(e.input.Boxes, w, h)
				objects := reviewfile.PredictionObjects(predictions)
				data := reviewfile.EncodeAnnotation(e.live.relPath, e.live.width, e.live.height, objects)
				if err := reviewfile.WriteFile(root, p.Annotation, data); err != nil {
					return fmt.Errorf("write prelabel review annotation: %w", err)
				}
				objCount = len(objects)
				labels = reviewfile.LabelCounts(objects)
				annVersion = reviewfile.AnnotationVersion(data)
			}
			var aiMeta any
			if len(e.input.AIMetadata) > 0 && string(e.input.AIMetadata) != "null" {
				aiMeta = []byte(e.input.AIMetadata)
			}
			aiBucket := strings.TrimSpace(e.input.AIBucket)
			if aiBucket != "" && !reviewfile.ValidAIBucket(aiBucket) {
				aiBucket = ""
			}
			aiRisk := e.input.AIRiskScore
			if math.IsNaN(aiRisk) || math.IsInf(aiRisk, -1) || aiRisk < 0 {
				aiRisk = 0
			} else if math.IsInf(aiRisk, 1) || aiRisk > 1 {
				aiRisk = 1
			}
			imgRows = append(imgRows, []any{
				reviewID, e.ds.id, e.live.id, pos, e.live.relPath, path.Base(e.live.relPath),
				p.Image, p.Annotation, dataset.ImageVersion(e.live.size, e.live.modTime),
				e.live.width, e.live.height, true, infErr, predictions, objCount, labels,
				false, annVersion, reviewfile.StatusPending, aiMeta, aiBucket, aiRisk,
			})
		}
		if _, err := tx.CopyFrom(ctx, pgx.Identifier{"review_images"},
			[]string{
				"review_id", "dataset_id", "image_id", "position", "rel_path", "file_name",
				"package_path", "annotation_path", "image_version", "width", "height",
				"inferred", "inference_error", "predictions", "object_count", "labels",
				"edited", "annotation_version", "status", "ai_metadata", "ai_bucket", "ai_risk_score",
			}, pgx.CopyFromRows(imgRows)); err != nil {
			return fmt.Errorf("insert prelabel review images: %w", err)
		}
		return nil
	})
	if dir != "" {
		defer s.busy.remove(dir)
		if err != nil {
			if rerr := os.RemoveAll(dir); rerr != nil {
				s.log.Warn("remove prelabel review folder after failed creation", "path", dir, "err", rerr)
			}
		}
	}
	if err != nil {
		return Review{}, err
	}
	r, err := s.GetReview(ctx, reviewID)
	if err == nil {
		s.log.Info("review generated from prelabel job", "review_id", reviewID, "prelabel_job_id", in.PrelabelJobID, "images", r.Counts.Total)
	}
	return r, err
}

// ReadReviewBoxes loads the current review annotation boxes for every image
// in reviewID, keyed by dataset_images.id. Used when standalone VLM/SAM 3
// pre-annotation jobs use an existing review task as their input box source.
func (s *Service) ReadReviewBoxes(ctx context.Context, reviewID int64) (map[int64][]dataset.AnnotationObject, error) {
	if err := s.reviewExists(ctx, s.db, reviewID); err != nil {
		return nil, err
	}
	rows, err := s.db.Query(ctx, `SELECT image_id, annotation_path, inferred, inference_error
		FROM review_images WHERE review_id = $1`, reviewID)
	if err != nil {
		return nil, err
	}
	type item struct {
		imageID        int64
		annotationPath string
		inferred       bool
		inferenceError string
	}
	list, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (item, error) {
		var it item
		err := row.Scan(&it.imageID, &it.annotationPath, &it.inferred, &it.inferenceError)
		return it, err
	})
	if err != nil {
		return nil, err
	}
	out := make(map[int64][]dataset.AnnotationObject, len(list))
	root, err := os.OpenRoot(s.reviewDir(reviewID))
	if err != nil {
		return out, nil
	}
	defer root.Close()
	for _, it := range list {
		if !it.inferred || it.inferenceError != "" {
			continue
		}
		a, err := readAnnotationIn(root, it.annotationPath)
		if err != nil || a.err != "" {
			continue
		}
		out[it.imageID] = a.file.Objects
	}
	return out, nil
}

// PrelabelImageUpdate replaces the boxes and optional AI metadata of one image
// inside an existing prelabel-generated review task (used when CI/CD VLM
// true-label re-classification updates P0 boxes before human review gate).
type PrelabelImageUpdate struct {
	ImageID    int64
	Boxes      []ResultBox
	AIMetadata json.RawMessage
}

// ApplyPrelabelImageUpdates updates the VOC annotation files and cached
// predictions/labels/AI metadata for a subset of images in reviewID.
func (s *Service) ApplyPrelabelImageUpdates(ctx context.Context, reviewID int64, updates []PrelabelImageUpdate) error {
	if len(updates) == 0 {
		return nil
	}
	if err := s.reviewExists(ctx, s.db, reviewID); err != nil {
		return err
	}
	root, err := os.OpenRoot(s.reviewDir(reviewID))
	if err != nil {
		return fmt.Errorf("open review folder: %w", err)
	}
	defer root.Close()

	newClasses := map[string]bool{}
	for _, u := range updates {
		var (
			riID           int64
			relPath        string
			annotationPath string
			width, height  *int
		)
		err := s.db.QueryRow(ctx, `SELECT id, rel_path, annotation_path, width, height
			FROM review_images WHERE review_id = $1 AND image_id = $2`,
			reviewID, u.ImageID).Scan(&riID, &relPath, &annotationPath, &width, &height)
		if err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				continue
			}
			return err
		}
		unlock, lerr := s.lockImage(ctx, riID)
		if lerr != nil {
			return lerr
		}
		w, h := 0, 0
		if width != nil && height != nil {
			w, h = *width, *height
		}
		preds := sanitizeBoxes(u.Boxes, w, h)
		objects := reviewfile.PredictionObjects(preds)
		for _, o := range objects {
			if c := cleanLabel(o.Name, maxLabelRunes); c != "" {
				newClasses[c] = true
			}
		}
		data := reviewfile.EncodeAnnotation(relPath, width, height, objects)
		werr := reviewfile.WriteFile(root, annotationPath, data)
		if werr != nil {
			unlock()
			return fmt.Errorf("write updated review annotation: %w", werr)
		}
		labels := reviewfile.LabelCounts(objects)
		annVersion := reviewfile.AnnotationVersion(data)
		var aiMeta any
		if len(u.AIMetadata) > 0 && string(u.AIMetadata) != "null" {
			aiMeta = []byte(u.AIMetadata)
		}
		_, uerr := s.db.Exec(ctx, `UPDATE review_images
			SET predictions = $2, object_count = $3, labels = $4,
				annotation_version = $5,
				ai_metadata = CASE
					WHEN $6::jsonb IS NULL THEN ai_metadata
					WHEN ai_metadata IS NULL OR jsonb_typeof(ai_metadata) <> 'object' THEN $6::jsonb
					ELSE ai_metadata || $6::jsonb
				END,
				revision = revision + 1, updated_at = now()
			WHERE id = $1`,
			riID, preds, len(objects), labels, annVersion, aiMeta)
		unlock()
		if uerr != nil {
			return uerr
		}
	}

	if len(newClasses) > 0 {
		var ref ModelRef
		if err := s.db.QueryRow(ctx, `SELECT model_ref FROM reviews WHERE id = $1`, reviewID).Scan(&ref); err == nil {
			seen := map[string]bool{}
			for _, c := range ref.ClassNames {
				seen[c] = true
			}
			added := false
			for c := range newClasses {
				if !seen[c] {
					ref.ClassNames = append(ref.ClassNames, c)
					seen[c] = true
					added = true
				}
			}
			if added {
				slices.Sort(ref.ClassNames)
				_, _ = s.db.Exec(ctx, `UPDATE reviews SET model_ref = $2, updated_at = now() WHERE id = $1`, reviewID, ref)
			}
		}
	}
	return nil
}
