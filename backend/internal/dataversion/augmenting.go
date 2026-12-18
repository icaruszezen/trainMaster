package dataversion

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/augment"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

// The augmenting stage: offline augmented copies of the train originals
// (package augment does the image work), written next to their original
// as <stem>-aug<k>.jpg|.png with their label files. Copies are made by
// parallel workers, a chunk of originals at a time, and inserted in
// position order (right after their original).

const (
	// augmentChunk is how many originals the workers augment before their
	// copies are inserted.
	augmentChunk = 64
	// maxAugmentMemory: an image whose copy would need more memory is not
	// augmented (augment_skipped).
	maxAugmentMemory = 1 << 30
)

// augmentWorkers is the number of parallel augmenting workers: half the
// CPUs (the server shares them with the web UI).
func augmentWorkers() int { return max(1, runtime.NumCPU()/2) }

// augmentResult is what the workers made of one original.
type augmentResult struct {
	copies  []*buildCopy
	skipped bool // no copy could be made
	err     error
}

// repeatBaselineImages creates distinct hard-linked (or copied on remote storage)
// training entries for baseline train originals when Config.BaselineRepeatWeight > 1.
// Distinct paths are required because Ultralytics BaseDataset.cache_labels keys by
// im_file and would silently deduplicate duplicate lines in train.txt.
func (b *build) repeatBaselineImages() error {
	repeatExtra := max(0, b.job.Config.BaselineRepeatWeight-1)
	if repeatExtra <= 0 {
		return nil
	}
	excludeVers := map[int64]bool{}
	for _, vid := range b.job.Config.RepeatExcludeVersionIDs {
		excludeVers[vid] = true
	}
	var originals []*buildImage
	var totalBytes int64
	for _, img := range b.images {
		if !img.inserted || img.split != SplitTrain {
			continue
		}
		if img.annotation != nil && excludeVers[*img.annotation] {
			continue
		}
		originals = append(originals, img)
		totalBytes += img.size
	}
	if len(originals) == 0 {
		return nil
	}
	if b.verDir.LocalDir() == "" && totalBytes > 0 {
		b.space.force()
		if err := b.space.before(totalBytes * int64(repeatExtra)); err != nil {
			return err
		}
	}
	ids := b.classIDs()
	var batch []*buildCopy
	flushBatch := func() error {
		if len(batch) == 0 {
			return nil
		}
		summary, err := b.flushDockerStageSummary()
		if err != nil {
			return err
		}
		if summary != nil {
			for _, c := range batch {
				if mt, ok := summary.ModTimes[c.path]; ok {
					c.modTime = dbTime(mt)
				}
			}
		}
		rows := make([]imageRow, len(batch))
		for i, c := range batch {
			rows[i] = b.copyRow(c)
		}
		if _, err := b.insertRows(rows); err != nil {
			return err
		}
		for _, c := range batch {
			b.copies = append(b.copies, c)
			b.written += c.size
			b.stats.Storage.GeneratedBytes += c.size
		}
		batch = batch[:0]
		return nil
	}

	for _, img := range originals {
		if err := b.ctx.Err(); err != nil {
			return err
		}
		for k := 1; k <= repeatExtra; k++ {
			repPath := b.namer.repeatPath(img.path, k)
			sz, copied, mt, err := b.writeRepeatImage(img.path, repPath)
			if err != nil {
				return err
			}
			if copied {
				b.space.wrote(sz)
			}
			if err := b.writeLabels(repPath, img.objects, img.width, img.height, ids); err != nil {
				return err
			}
			batch = append(batch, &buildCopy{
				orig:     img,
				k:        k,
				path:     repPath,
				width:    img.width,
				height:   img.height,
				objects:  img.objects,
				methods:  []string{"repeat"},
				size:     sz,
				modTime:  mt,
				position: img.position + k,
			})
			if len(batch) >= insertBatch {
				if err := flushBatch(); err != nil {
					return err
				}
			}
		}
	}
	if err := flushBatch(); err != nil {
		return err
	}
	return b.flushDockerStage(nil)
}

func (b *build) writeRepeatImage(srcRel, dstRel string) (int64, bool, time.Time, error) {
	if b.verDir.LocalDir() != "" {
		srcName := filepath.Join(b.verDir.LocalDir(), filepath.FromSlash(srcRel))
		dstName := filepath.Join(b.verDir.LocalDir(), filepath.FromSlash(dstRel))
		if err := os.Link(srcName, dstName); err == nil {
			fi, err := os.Lstat(dstName)
			if err != nil {
				return 0, false, time.Time{}, err
			}
			return fi.Size(), false, dbTime(fi.ModTime()), nil
		}
		// Fallback to copying file bytes if hardlinking fails (e.g., filesystem limit).
		raw, err := os.ReadFile(srcName)
		if err != nil {
			return 0, false, time.Time{}, fmt.Errorf("read repeat source image: %w", err)
		}
		if err := b.space.before(int64(len(raw))); err != nil {
			return 0, false, time.Time{}, err
		}
		if err := os.WriteFile(dstName, raw, 0o644); err != nil {
			return 0, false, time.Time{}, fmt.Errorf("write repeat image: %w", err)
		}
		fi, err := os.Lstat(dstName)
		if err != nil {
			return 0, false, time.Time{}, err
		}
		return fi.Size(), true, dbTime(fi.ModTime()), nil
	}

	f, err := b.verDir.Open(srcRel)
	if err != nil {
		return 0, false, time.Time{}, fmt.Errorf("open repeat source image: %w", err)
	}
	raw, err := io.ReadAll(f)
	_ = f.Close()
	if err != nil {
		return 0, false, time.Time{}, fmt.Errorf("read repeat source image: %w", err)
	}
	if err := b.space.before(int64(len(raw))); err != nil {
		return 0, false, time.Time{}, err
	}
	if ok, mt, err := b.stageDockerBytesWithModTime(dstRel, raw, true); err != nil {
		return 0, false, time.Time{}, fmt.Errorf("write repeat image: %w", err)
	} else if ok {
		return int64(len(raw)), true, dbTime(mt), nil
	}
	if err := b.mkdirFor(dstRel); err != nil {
		return 0, false, time.Time{}, err
	}
	if err := b.verDir.CreateExclusive(b.ctx, dstRel, raw, 0o644); err != nil {
		return 0, false, time.Time{}, fmt.Errorf("write repeat image: %w", err)
	}
	fi, err := b.verDir.Lstat(dstRel)
	if err != nil {
		return 0, false, time.Time{}, err
	}
	return fi.Size(), true, dbTime(fi.ModTime()), nil
}

// augmentImages makes the augmented copies of the train originals.
func (b *build) augmentImages() error {
	aug := b.job.Config.Augmentation
	if aug == nil || aug.Copies < 1 {
		return nil
	}
	methods := make([]augment.Method, len(aug.Methods))
	for i, m := range aug.Methods {
		methods[i] = augment.Method(m)
	}
	skipVers := map[int64]bool{}
	for _, vid := range aug.SkipReviewVersionIDs {
		skipVers[vid] = true
	}
	var originals []*buildImage
	var bytes int64
	for _, img := range b.images {
		if img.inserted && img.split == SplitTrain &&
			(len(img.objects) > 0 || !aug.OnlyWithObjects) &&
			(img.annotation == nil || !skipVers[*img.annotation]) {
			originals = append(originals, img)
			bytes += img.size
		}
	}
	if len(originals) == 0 {
		return nil
	}
	if err := b.setStage(StageAugmenting, len(originals)*aug.Copies); err != nil {
		return err
	}
	// The whole stage, estimated from the originals' sizes.
	b.space.force()
	if err := b.space.before(bytes * int64(aug.Copies)); err != nil {
		return err
	}
	avg := bytes / int64(len(originals))

	ids := b.classIDs()
	workers := b.s.augmentWorkers
	if workers < 1 {
		workers = augmentWorkers()
	}
	for start := 0; start < len(originals); start += augmentChunk {
		chunk := originals[start:min(start+augmentChunk, len(originals))]
		if err := b.space.before(avg * int64(len(chunk)*aug.Copies)); err != nil {
			return err
		}
		// Names first, in position order, so that they are deterministic.
		stems := make([][]string, len(chunk))
		for i, img := range chunk {
			stems[i] = make([]string, aug.Copies)
			for k := range aug.Copies {
				stems[i][k] = b.namer.copyStem(img.path, k+1)
			}
		}
		results := make([]augmentResult, len(chunk))
		var wg sync.WaitGroup
		next := make(chan int)
		for range min(workers, len(chunk)) {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range next {
					results[i] = b.augmentOne(chunk[i], methods, stems[i])
				}
			}()
		}
		for i := range chunk {
			next <- i
		}
		close(next)
		wg.Wait()

		var made []*buildCopy
		for _, r := range results {
			if r.err != nil {
				return r.err
			}
			if r.skipped || len(r.copies) < aug.Copies {
				b.stats.Skipped.AugmentSkipped++
			}
			for _, c := range r.copies {
				if err := b.writeLabels(c.path, c.objects, c.width, c.height, ids); err != nil {
					return err
				}
				made = append(made, c)
				b.space.wrote(c.size)
			}
			if err := b.tick(aug.Copies); err != nil {
				return err
			}
		}
		summary, err := b.flushDockerStageSummary()
		if err != nil {
			return err
		}
		if summary != nil {
			for _, c := range made {
				if mt, ok := summary.ModTimes[c.path]; ok {
					c.modTime = dbTime(mt)
				}
			}
		}
		if len(made) > 0 {
			rows := make([]imageRow, len(made))
			for i, c := range made {
				rows[i] = b.copyRow(c)
			}
			if _, err := b.insertRows(rows); err != nil {
				return err
			}
		}
		for _, c := range made {
			b.copies = append(b.copies, c)
			b.written += c.size
			b.stats.Storage.GeneratedBytes += c.size
		}
	}
	if err := b.flushDockerStage(nil); err != nil {
		return err
	}
	return nil
}

// augmentCost estimates the memory needed to make the copies of the image
// in f: the decoded image (dataset.DecodeCost, raised for the decoders that
// return more than the header says), and 8 bytes per pixel for the result
// (4) and the encoder and scratch buffers. Too many pixels count as more
// than maxAugmentMemory.
func augmentCost(f io.ReaderAt, format string, cfg image.Config) int64 {
	w, h := int64(max(cfg.Width, 0)), int64(max(cfg.Height, 0))
	if h > 0 && w > maxAugmentMemory/8/h {
		return maxAugmentMemory + 1
	}
	pixels := w * h
	decoded := dataset.DecodeCost(f, format, cfg)
	switch format {
	case "png":
		// A gray image with a transparent color decodes as NRGBA (NRGBA64).
		bpp := int64(4)
		if m := cfg.ColorModel; m == color.Gray16Model || m == color.RGBA64Model || m == color.NRGBA64Model {
			bpp = 8
		}
		decoded = max(decoded, bpp*pixels)
	case "webp":
		if augment.IsLosslessWebP(f) { // NRGBA and the decoder's ARGB buffer
			decoded = max(decoded, 8*pixels)
		}
	}
	return decoded + 8*pixels
}

// augmentOne makes the copies of one original (stems: their paths without
// extension). An image that cannot be decoded, or would need too much
// memory, gets no copies (skipped).
func (b *build) augmentOne(img *buildImage, methods []augment.Method, stems []string) augmentResult {
	f, err := b.verDir.Open(img.path)
	if err != nil {
		return augmentResult{err: fmt.Errorf("open image to augment: %w", err)}
	}
	defer f.Close()
	cfg, format, err := dataset.DecodeImageConfig(f)
	if err != nil {
		b.log.Info("data version: cannot augment an image", "path", img.path, "err", err)
		return augmentResult{skipped: true}
	}
	cost := augmentCost(f, format, cfg)
	if cost > maxAugmentMemory {
		b.log.Info("data version: image too large to augment", "path", img.path, "width", cfg.Width, "height", cfg.Height)
		return augmentResult{skipped: true}
	}
	release, err := dataset.ReserveImageMemory(b.ctx, cost)
	if err != nil {
		return augmentResult{err: err}
	}
	defer release()
	if _, err := f.Seek(0, 0); err != nil {
		return augmentResult{err: err}
	}
	src, err := dataset.DecodeImage(f)
	if err != nil {
		b.log.Info("data version: cannot augment an image", "path", img.path, "err", err)
		return augmentResult{skipped: true}
	}
	lossless := format == "webp" && augment.IsLosslessWebP(f)
	if format == "webp" && !lossless {
		src = augment.LimitedRange(src) // as libwebp and the training tools read it
	}
	outFormat, ext := augment.OutputFormat(format, lossless)
	boxes := make([]augment.Box, len(img.objects))
	minSide := 0
	for i, o := range img.objects {
		boxes[i] = augment.Box{Label: o.Name, Xmin: o.Xmin, Ymin: o.Ymin, Xmax: o.Xmax, Ymax: o.Ymax,
			Difficult: o.Difficult, Truncated: o.Truncated}
		side := min(o.Xmax-o.Xmin, o.Ymax-o.Ymin)
		if i == 0 || side < minSide {
			minSide = side
		}
	}
	var out augmentResult
	for k, stem := range stems {
		if err := b.ctx.Err(); err != nil {
			return augmentResult{err: err}
		}
		plan := augment.NewPlan(b.job.Config.Split.Seed, img.path, k+1, methods, minSide)
		if len(plan.Steps) == 0 {
			continue // cannot differ from the original and the other copies
		}
		result, moved := augment.Apply(src, boxes, plan)
		repeatOffset := max(0, b.job.Config.BaselineRepeatWeight-1)
		c := &buildCopy{orig: img, k: k + 1, path: stem + ext, methods: plan.Methods(), position: img.position + repeatOffset + k + 1,
			objects: []dataset.AnnotationObject{}}
		c.width, c.height = result.Bounds().Dx(), result.Bounds().Dy()
		for _, m := range moved {
			c.objects = append(c.objects, dataset.AnnotationObject{Name: m.Label, Xmin: m.Xmin, Ymin: m.Ymin,
				Xmax: m.Xmax, Ymax: m.Ymax, Difficult: m.Difficult, Truncated: m.Truncated})
		}
		if c.size, c.modTime, err = b.writeImage(c.path, result, outFormat); err != nil {
			return augmentResult{err: err}
		}
		out.copies = append(out.copies, c)
	}
	out.skipped = len(out.copies) == 0
	return out
}

// writeImage encodes img in format at the version path p and returns the
// file's size and modification time.
func (b *build) writeImage(p string, img image.Image, format string) (int64, time.Time, error) {
	if b.verDir.LocalDir() != "" {
		name := filepath.Join(b.verDir.LocalDir(), filepath.FromSlash(p))
		f, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return 0, time.Time{}, fmt.Errorf("write augmented image: %w", err)
		}
		err = augment.Encode(f, img, format)
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			_ = os.Remove(name)
			return 0, time.Time{}, fmt.Errorf("write augmented image: %w", err)
		}
		fi, err := os.Lstat(name)
		if err != nil {
			return 0, time.Time{}, err
		}
		return fi.Size(), dbTime(fi.ModTime()), nil
	}

	var buf bytes.Buffer
	if err := augment.Encode(&buf, img, format); err != nil {
		return 0, time.Time{}, fmt.Errorf("write augmented image: %w", err)
	}
	if ok, mt, err := b.stageDockerBytesWithModTime(p, buf.Bytes(), true); err != nil {
		return 0, time.Time{}, fmt.Errorf("write augmented image: %w", err)
	} else if ok {
		return int64(buf.Len()), dbTime(mt), nil
	}
	if err := b.mkdirFor(p); err != nil {
		return 0, time.Time{}, err
	}
	if err := b.verDir.CreateExclusive(b.ctx, p, buf.Bytes(), 0o644); err != nil {
		return 0, time.Time{}, fmt.Errorf("write augmented image: %w", err)
	}
	fi, err := b.verDir.Lstat(p)
	if err != nil {
		return 0, time.Time{}, err
	}
	return fi.Size(), dbTime(fi.ModTime()), nil
}

// copyRow is the row of an augmented copy: a train image with its
// original's provenance.
func (b *build) copyRow(c *buildCopy) imageRow {
	o := c.orig
	from := o.id
	methods := c.methods
	if methods == nil {
		methods = []string{}
	}
	return imageRow{Position: c.position, Split: SplitTrain, SplitBy: o.splitBy, Path: c.path, SizeBytes: c.size,
		ModTime: c.modTime, Width: c.width, Height: c.height, Objects: c.objects, ObjectCount: len(c.objects),
		Labels: objectLabels(c.objects), DatasetID: b.job.Sources[o.source].DatasetID, SourcePath: o.rel,
		SourceSize: o.sourceSize, SourceModTime: o.sourceMod, AnnotationSource: o.annotation, AugmentedFrom: &from,
		Augment: methods, Stored: StoredGenerated}
}
