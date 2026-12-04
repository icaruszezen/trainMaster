package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"

	"github.com/icaruszezen/trainmaster/backend/internal/database/dbtest"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
)

func TestPipelineCatalogAndValidateWithoutDB(t *testing.T) {
	svc := pipeline.NewService(pipeline.Options{})
	h := NewHandler(Options{Logger: slog.New(slog.DiscardHandler), Pipelines: svc})

	// GET /api/v1/pipelines/node-catalog
	req := httptest.NewRequest(http.MethodGet, "/api/v1/pipelines/node-catalog", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET node-catalog status=%d body=%s", rec.Code, rec.Body.String())
	}
	var cat pipeline.NodeCatalogResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &cat); err != nil {
		t.Fatalf("decode catalog: %v", err)
	}
	if len(cat.Nodes) != 18 {
		t.Fatalf("expected 18 node specs, got %d", len(cat.Nodes))
	}

	// POST /api/v1/pipelines/validate
	spec := pipeline.BuiltinTemplateSpecs()[0]
	body, _ := json.Marshal(map[string]any{"graph": spec.Graph})
	req2 := httptest.NewRequest(http.MethodPost, "/api/v1/pipelines/validate", bytes.NewReader(body))
	req2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("POST validate status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	var valResp struct {
		Validation pipeline.ValidationResult `json:"validation"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &valResp); err != nil {
		t.Fatalf("decode validate response: %v", err)
	}
	if !valResp.Validation.Valid || !valResp.Validation.PrelabelCompatible {
		t.Fatalf("expected valid & prelabel compatible, got %+v", valResp.Validation)
	}
}

func TestPipelineEndpointsCRUDAndImportExport(t *testing.T) {
	db := dbtest.New(t)
	svc := pipeline.NewService(pipeline.Options{DB: db.Pool})
	if err := svc.Start(context.Background()); err != nil {
		t.Fatalf("pipeline Start: %v", err)
	}
	h := NewHandler(Options{Logger: slog.New(slog.DiscardHandler), DB: db, Pipelines: svc})

	// List built-in templates.
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/pipelines", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/pipelines status=%d body=%s", rec.Code, rec.Body.String())
	}
	var list List[pipeline.Template]
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil {
		t.Fatalf("decode list: %v", err)
	}
	if len(list.Items) < 12 {
		t.Fatalf("expected >=12 built-in templates, got %d", len(list.Items))
	}

	builtin := list.Items[0]

	// Attempting to delete built-in returns 403.
	recDelBuiltin := httptest.NewRecorder()
	h.ServeHTTP(recDelBuiltin, httptest.NewRequest(http.MethodDelete, "/api/v1/pipelines/"+strconv.FormatInt(builtin.ID, 10), nil))
	if recDelBuiltin.Code != http.StatusForbidden {
		t.Fatalf("DELETE builtin status=%d want 403", recDelBuiltin.Code)
	}

	// Clone built-in template.
	recClone := httptest.NewRecorder()
	h.ServeHTTP(recClone, httptest.NewRequest(http.MethodPost, "/api/v1/pipelines/"+strconv.FormatInt(builtin.ID, 10)+"/clone", nil))
	if recClone.Code != http.StatusCreated {
		t.Fatalf("POST clone status=%d body=%s", recClone.Code, recClone.Body.String())
	}
	var cloned pipeline.Template
	if err := json.Unmarshal(recClone.Body.Bytes(), &cloned); err != nil {
		t.Fatalf("decode clone: %v", err)
	}

	// Clone built-in template with chunked empty body (ContentLength == -1).
	reqChunked := httptest.NewRequest(
		http.MethodPost,
		"/api/v1/pipelines/"+strconv.FormatInt(builtin.ID, 10)+"/clone",
		io.NopCloser(bytes.NewReader(nil)),
	)
	reqChunked.ContentLength = -1
	recChunked := httptest.NewRecorder()
	h.ServeHTTP(recChunked, reqChunked)
	if recChunked.Code != http.StatusCreated {
		t.Fatalf("POST clone chunked empty body status=%d body=%s", recChunked.Code, recChunked.Body.String())
	}

	// Export cloned template, then import it back.
	recExp := httptest.NewRecorder()
	h.ServeHTTP(recExp, httptest.NewRequest(http.MethodGet, "/api/v1/pipelines/"+strconv.FormatInt(cloned.ID, 10)+"/export", nil))
	if recExp.Code != http.StatusOK {
		t.Fatalf("GET export status=%d body=%s", recExp.Code, recExp.Body.String())
	}

	recImp := httptest.NewRecorder()
	reqImp := httptest.NewRequest(http.MethodPost, "/api/v1/pipelines/import", bytes.NewReader(recExp.Body.Bytes()))
	reqImp.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(recImp, reqImp)
	if recImp.Code != http.StatusCreated {
		t.Fatalf("POST import status=%d body=%s", recImp.Code, recImp.Body.String())
	}

	// Import with invalid format must be rejected with 422.
	badImpBody, _ := json.Marshal(map[string]any{
		"format":  "unknown.format",
		"version": 1,
		"name":    "非法格式",
		"graph":   cloned.Graph,
	})
	recBadImp := httptest.NewRecorder()
	reqBadImp := httptest.NewRequest(http.MethodPost, "/api/v1/pipelines/import", bytes.NewReader(badImpBody))
	reqBadImp.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(recBadImp, reqBadImp)
	if recBadImp.Code != http.StatusUnprocessableEntity {
		t.Fatalf("POST import invalid format status=%d want 422 body=%s", recBadImp.Code, recBadImp.Body.String())
	}
}
