package dataversion

import (
	"cmp"
	"maps"
	"slices"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

// Filters (过滤): which images a version takes and which of their objects.
// An image with an annotation file that cannot be read is never taken. The
// scope of its source decides about the rest (see ScopeAnnotated): an
// image without an annotation is taken, as a negative sample, only by the
// background and all scopes; an image with objects is skipped by the
// background scope. Objects of the ignored labels are dropped; any label in
// alias_map (not exact class and not ignored) is canonicalized to its target
// class without modifying source VOC files; any other label not in the class
// list makes the image skipped (unlisted: it may show a real defect that would
// otherwise train as background). An image left without objects is a negative
// sample: the annotated scope takes it only with include_empty, the others
// always. Boxes are clipped to the image; a box without area after clipping is
// dropped (degenerate). The preview applies the same rules to the label counts
// of the index.

// labelFilter holds the class list, ignored labels, and optional frozen alias
// map of a version.
type labelFilter struct {
	classes      map[string]int    // canonical name -> YOLO class id
	ignore       map[string]bool
	aliases      map[string]string // alias -> canonical name (excluding exact classes & ignored)
	includeEmpty bool
}

func newLabelFilter(classes []Class, cfg Config) labelFilter {
	f := labelFilter{
		classes:      map[string]int{},
		ignore:       map[string]bool{},
		aliases:      map[string]string{},
		includeEmpty: cfg.IncludeEmpty,
	}
	for i, c := range classes {
		f.classes[c.Name] = i
	}
	for _, l := range cfg.IgnoreLabels {
		f.ignore[l] = true
	}
	if cfg.ApplyAliases && len(cfg.AliasMap) > 0 {
		for alias, canonical := range cfg.AliasMap {
			if f.has(canonical) && !f.has(alias) && !f.ignore[alias] {
				f.aliases[alias] = canonical
			}
		}
	}
	return f
}

// isMappedAlias reports whether name is mapped via aliases (and neither an
// exact class nor explicitly ignored).
func (f labelFilter) isMappedAlias(name string) bool {
	if f.has(name) || f.ignore[name] {
		return false
	}
	_, ok := f.aliases[name]
	return ok
}

// countResult is what the filter makes of the label counts of an image.
type countResult struct {
	unlisted    bool           // a label neither in the class list, mapped by alias, nor ignored
	kept        map[string]int // objects per canonical class
	aliasMapped map[string]int // objects mapped from alias -> count (keyed by original alias)
	objects     int            // kept objects
	dropped     int            // objects of ignored labels
}

// counts filters the label counts of an image (the index).
func (f labelFilter) counts(labels map[string]int) countResult {
	r := countResult{kept: map[string]int{}}
	for name, n := range labels {
		if n <= 0 {
			continue
		}
		switch {
		case f.ignore[name]:
			r.dropped += n
		case f.has(name):
			r.kept[name] += n
			r.objects += n
		case f.isMappedAlias(name):
			canonical := f.aliases[name]
			r.kept[canonical] += n
			r.objects += n
			if r.aliasMapped == nil {
				r.aliasMapped = map[string]int{}
			}
			r.aliasMapped[name] += n
		default:
			r.unlisted = true
		}
	}
	return r
}

// takesNegatives reports whether a source with the scope takes the images
// left without objects.
func (f labelFilter) takesNegatives(scope string) bool {
	return scope != ScopeAnnotated || f.includeEmpty
}

// hasObjects reports whether label counts have an object.
func hasObjects(labels map[string]int) bool {
	for _, n := range labels {
		if n > 0 {
			return true
		}
	}
	return false
}

func (f labelFilter) has(name string) bool {
	_, ok := f.classes[name]
	return ok
}

// objectResult is what the filter makes of the objects of an image.
type objectResult struct {
	unlisted    bool
	kept        []dataset.AnnotationObject // clipped & canonicalized, never nil
	aliasMapped map[string]int             // count of kept objects canonicalized from each alias
	dropped     int
	degenerate  int
}

// objects filters the objects of an image of width x height pixels, applies
// alias canonicalization in-memory, and clips their boxes.
func (f labelFilter) objects(objs []dataset.AnnotationObject, width, height int) objectResult {
	r := objectResult{kept: []dataset.AnnotationObject{}}
	for _, o := range objs {
		if !f.ignore[o.Name] && !f.has(o.Name) && !f.isMappedAlias(o.Name) {
			r.unlisted = true
			return r
		}
	}
	for _, o := range objs {
		if f.ignore[o.Name] {
			r.dropped++
			continue
		}
		origName := o.Name
		mapped := false
		if !f.has(o.Name) {
			if canonical, ok := f.aliases[o.Name]; ok {
				o.Name = canonical
				mapped = true
			}
		}
		c, ok := clipObject(o, width, height)
		if !ok {
			r.degenerate++
			continue
		}
		if mapped {
			if r.aliasMapped == nil {
				r.aliasMapped = map[string]int{}
			}
			r.aliasMapped[origName]++
		}
		r.kept = append(r.kept, c)
	}
	return r
}

// clipObject clips a box to the image: 0 <= xmin < xmax <= width, the same
// for y. ok is false when nothing is left.
func clipObject(o dataset.AnnotationObject, width, height int) (dataset.AnnotationObject, bool) {
	x1, x2 := min(o.Xmin, o.Xmax), max(o.Xmin, o.Xmax)
	y1, y2 := min(o.Ymin, o.Ymax), max(o.Ymin, o.Ymax)
	o.Xmin, o.Xmax = min(max(x1, 0), width), min(max(x2, 0), width)
	o.Ymin, o.Ymax = min(max(y1, 0), height), min(max(y2, 0), height)
	return o, o.Xmax > o.Xmin && o.Ymax > o.Ymin
}

// objectLabels counts the objects per label.
func objectLabels(objs []dataset.AnnotationObject) map[string]int {
	out := map[string]int{}
	for _, o := range objs {
		out[o.Name]++
	}
	return out
}

// sortedAliasStats turns per-alias counters into a deterministically ordered
// slice of AliasMappingStat (most objects first, then alias asc).
func sortedAliasStats(stats map[string]*AliasMappingStat) (int, []AliasMappingStat) {
	if len(stats) == 0 {
		return 0, nil
	}
	total := 0
	out := make([]AliasMappingStat, 0, len(stats))
	for _, k := range slices.Sorted(maps.Keys(stats)) {
		st := *stats[k]
		total += st.Objects
		out = append(out, st)
	}
	slices.SortStableFunc(out, func(a, b AliasMappingStat) int {
		return cmp.Or(cmp.Compare(b.Objects, a.Objects), cmp.Compare(a.Alias, b.Alias))
	})
	return total, out
}
