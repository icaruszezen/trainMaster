package review

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/reviewfile"
)

func TestIntegrationOKSampleLifecycleAndRoundTrip(t *testing.T) {
	e := newTestEnv(t)
	ctx := context.Background()
	r, images, _ := e.inferredReview(t, "ok-")
	// images:
	// [0] NG/c.png (2 boxes, inferred)
	// [1] a.png    (1 box, inferred)
	// [2] b.png    (0 boxes, inferred)
	// [3] d.png    (inference failed, 0 boxes, inferred)
	// [4] e.png    (1 box, inferred)
	// [5] f.png    (not inferred)

	// 1. Marking an image with boxes as OK sample is rejected.
	if _, err := e.svc.SetOKSample(ctx, r.ID, images[0].ID, true); !errors.Is(err, ErrInvalid) {
		t.Fatalf("SetOKSample on boxed image: got %v, want ErrInvalid", err)
	}

	// 2. Marking an uninferred image is rejected.
	if _, err := e.svc.SetOKSample(ctx, r.ID, images[5].ID, true); !errors.Is(err, ErrConflict) {
		t.Fatalf("SetOKSample on uninferred image: got %v, want ErrConflict", err)
	}

	// 3. Marking a pending 0-box image (b.png) as OK atomically transitions pending -> approved.
	got, err := e.svc.SetOKSample(ctx, r.ID, images[2].ID, true)
	if err != nil {
		t.Fatalf("SetOKSample(b.png, true): %v", err)
	}
	if !got.OKSample || got.Status != reviewfile.StatusApproved || got.ReviewedAt == nil {
		t.Fatalf("b.png after SetOKSample(true) = %+v", got)
	}

	// 4. Unmarking OK clears ok_sample but keeps approved status unchanged.
	got, err = e.svc.SetOKSample(ctx, r.ID, images[2].ID, false)
	if err != nil {
		t.Fatalf("SetOKSample(b.png, false): %v", err)
	}
	if got.OKSample || got.Status != reviewfile.StatusApproved {
		t.Fatalf("b.png after SetOKSample(false) = %+v", got)
	}

	// 5. Re-marking OK on an already needs_sample 0-box image keeps needs_sample.
	if _, err := e.svc.SetStatus(ctx, r.ID, images[2].ID, reviewfile.StatusNeedsSample); err != nil {
		t.Fatal(err)
	}
	got, err = e.svc.SetOKSample(ctx, r.ID, images[2].ID, true)
	if err != nil {
		t.Fatalf("SetOKSample on needs_sample: %v", err)
	}
	if !got.OKSample || got.Status != reviewfile.StatusNeedsSample {
		t.Fatalf("b.png after SetOKSample on needs_sample = %+v", got)
	}

	// 6. Clear boxes on a.png, then mark OK -> transitions pending -> approved.
	if _, err := e.svc.SaveAnnotation(ctx, r.ID, images[1].ID, SaveInput{Force: true, Objects: []dataset.AnnotationObject{}}); err != nil {
		t.Fatal(err)
	}
	gotA, err := e.svc.SetOKSample(ctx, r.ID, images[1].ID, true)
	if err != nil {
		t.Fatalf("SetOKSample(a.png, true): %v", err)
	}
	if !gotA.OKSample || gotA.Status != reviewfile.StatusApproved {
		t.Fatalf("a.png after SetOKSample = %+v", gotA)
	}

	// 7. Filter by ok_sample=ok & verify counts.
	okImgs := e.images(t, r.ID, ImageQuery{OKSample: FilterOKSample})
	if gotPaths := paths(okImgs); !slices.Equal(gotPaths, []string{"a.png", "b.png"}) {
		t.Fatalf("ok_sample=ok images = %v, want [a.png b.png]", gotPaths)
	}
	rev := e.review(t, r.ID)
	if rev.Counts.OKSample != 2 || rev.Datasets[0].Counts.OKSample != 2 || rev.Datasets[1].Counts.OKSample != 0 {
		t.Fatalf("OKSample counts mismatch: review=%+v ds0=%+v ds1=%+v", rev.Counts, rev.Datasets[0].Counts, rev.Datasets[1].Counts)
	}
	if _, _, err := e.svc.ListImages(ctx, r.ID, ImageQuery{OKSample: "invalid"}); !errors.Is(err, ErrBadRequest) {
		t.Fatalf("invalid ok_sample filter: got %v, want ErrBadRequest", err)
	}

	// 8. Saving a new box onto an OK-marked image automatically clears ok_sample.
	savedB, err := e.svc.SaveAnnotation(ctx, r.ID, images[2].ID, SaveInput{
		Force: true,
		Objects: []dataset.AnnotationObject{
			{Name: "dent", Xmin: 1, Ymin: 1, Xmax: 10, Ymax: 10},
		},
	})
	if err != nil {
		t.Fatalf("SaveAnnotation adding box to OK image: %v", err)
	}
	if savedB.OKSample {
		t.Fatalf("expected ok_sample to auto-clear when boxes are added, got %+v", savedB)
	}

	// 9. Package download carries base_ok_sample & ok_sample; uploading modified results updates ok_sample.
	ticket, err := e.svc.CreatePackage(ctx, r.ID, PackageInput{})
	if err != nil {
		t.Fatalf("CreatePackage: %v", err)
	}
	pkg, err := e.svc.OpenPackage(ctx, r.ID, ticket.Token)
	if err != nil {
		t.Fatalf("OpenPackage: %v", err)
	}
	var pkgBuf bytes.Buffer
	if err := pkg.Write(ctx, &pkgBuf); err != nil {
		pkg.Close()
		t.Fatalf("Package.Write: %v", err)
	}
	pkg.Close()

	zr, err := zip.NewReader(bytes.NewReader(pkgBuf.Bytes()), int64(pkgBuf.Len()))
	if err != nil {
		t.Fatalf("open package zip: %v", err)
	}
	var manifest *reviewfile.Manifest
	for _, f := range zr.File {
		if f.Name == ticket.FileName[:len(ticket.FileName)-4]+"/"+reviewfile.ManifestFile {
			rc, err := f.Open()
			if err != nil {
				t.Fatal(err)
			}
			manifest, err = reviewfile.ReadManifest(rc, maxManifestBytes)
			rc.Close()
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if manifest == nil {
		t.Fatalf("review.json not found in package")
	}

	// Verify manifest recorded a.png as base_ok_sample=true, and simulate offline toggle:
	// unmark a.png (true -> false) and mark d.png (0-box, false -> true + approved).
	foundA := false
	for i := range manifest.Images {
		mi := &manifest.Images[i]
		if mi.ID == images[1].ID {
			foundA = true
			if !mi.BaseOKSample || !mi.OKSample {
				t.Fatalf("expected a.png base_ok_sample=true in manifest, got %+v", mi)
			}
			mi.OKSample = false
		}
		if mi.ID == images[3].ID {
			if mi.BaseOKSample || mi.OKSample {
				t.Fatalf("expected d.png base_ok_sample=false in manifest, got %+v", mi)
			}
			mi.OKSample = true
			mi.Status = reviewfile.StatusApproved
		}
	}
	if !foundA {
		t.Fatalf("a.png missing from manifest")
	}

	// Write a results zip and upload it.
	manifest.Kind = reviewfile.KindResults
	var resBuf bytes.Buffer
	zw := zip.NewWriter(&resBuf)
	w, err := zw.Create("results/" + reviewfile.ManifestFile)
	if err != nil {
		t.Fatal(err)
	}
	if err := reviewfile.WriteManifest(w, manifest); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	up, err := e.svc.UploadResults(ctx, r.ID, ResultsInput{
		FileName: "results.zip",
		Size:     int64(resBuf.Len()),
		Body:     bytes.NewReader(resBuf.Bytes()),
	})
	if err != nil {
		t.Fatalf("UploadResults: %v", err)
	}
	if up.Summary.Applied != 2 || up.Summary.OKSampleChanges != 2 || up.Summary.StatusChanges != 1 {
		t.Fatalf("unexpected upload summary: %+v (problems=%+v)", up.Summary, up.Problems)
	}
	afterA := e.detail(t, r.ID, images[1].ID)
	afterD := e.detail(t, r.ID, images[3].ID)
	if afterA.OKSample {
		t.Fatalf("expected a.png ok_sample=false after upload, got %+v", afterA)
	}
	if !afterD.OKSample || afterD.Status != reviewfile.StatusApproved {
		t.Fatalf("expected d.png ok_sample=true & approved after upload, got %+v", afterD)
	}
}
