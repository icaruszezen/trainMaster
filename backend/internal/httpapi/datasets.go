package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/go-chi/chi/v5"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

// Dataset API: /api/v1/datasets. The JSON shapes are defined by the types in
// internal/dataset; this file maps HTTP onto dataset.Service.

func (s *server) datasetRoutes(r chi.Router) {
	r.Get("/", s.listDatasets)
	r.Post("/", s.createDataset)
	r.Get("/directories", s.listDatasetDirectories)
	r.Route("/{datasetID}", func(r chi.Router) {
		r.Get("/", s.getDataset)
		r.Patch("/", s.updateDataset)
		r.Delete("/", s.deleteDataset)
		r.Get("/images", s.listDatasetImages)
		r.Get("/images/{imageID}", s.getDatasetImage)
		r.Get("/images/{imageID}/file", s.serveDatasetImage)
		r.Get("/images/{imageID}/thumbnail", s.serveDatasetThumbnail)
		r.Get("/images/{imageID}/neighbors", s.getImageNeighbors)
		r.Put("/images/{imageID}/annotation", s.saveImageAnnotation)
		r.Delete("/images/{imageID}/annotation", s.deleteImageAnnotation)
		r.Get("/labels", s.listDatasetLabels)
		r.Post("/scan", s.scanDataset)
		r.Get("/imports", s.listDatasetImports)
		r.Post("/imports", s.createDatasetImport)
		r.Get("/imports/{importID}", s.getDatasetImport)
		r.Get("/imports/{importID}/renames", s.listImportRenames)
		r.Put("/imports/{importID}/archive", s.uploadImportArchive)
		r.Post("/imports/{importID}/files", s.uploadImportFiles)
		r.Post("/imports/{importID}/commit", s.commitDatasetImport)
		r.Post("/imports/{importID}/cancel", s.cancelDatasetImport)
		r.Get("/versions", s.listDatasetVersions)
		r.Get("/versions/{versionID}", s.getDatasetVersion)
		r.Patch("/versions/{versionID}", s.updateDatasetVersion)
		r.Delete("/versions/{versionID}", s.deleteDatasetVersion)
		r.Post("/exports", s.createDatasetExport)
		r.Get("/exports/preview", s.previewDatasetExport) // before {token}, which "preview" is not
		r.Get("/exports/{token}", s.downloadDatasetExport)
		if s.projects != nil {
			r.Put("/projects", s.setDatasetProjects)
			r.Get("/classes", s.listDatasetClasses)
		}
		if s.reviews != nil {
			r.Get("/reviews", s.listDatasetReviews)
		}
	})
}

// datasetError writes the response for an error returned by
// dataset.Service.
func (s *server) datasetError(w http.ResponseWriter, r *http.Request, err error) {
	var de *dataset.Error
	if errors.As(err, &de) {
		status, code := datasetErrorStatus(de.Kind)
		writeError(w, status, code, de.Message)
		return
	}
	s.unexpectedError(w, r, err)
}

// unexpectedError logs an error that is not the client's fault and
// answers 500. Structured storagenode errors bubbling up from dataset,
// data version, or review operations are mapped to their HTTP status first.
func (s *server) unexpectedError(w http.ResponseWriter, r *http.Request, err error) {
	if r.Context().Err() != nil && errors.Is(err, context.Canceled) {
		return // the client went away; nobody reads the response
	}
	if writeStorageNodeError(w, err) {
		return
	}
	s.log.Error("request failed", "method", r.Method, "path", r.URL.Path,
		"request_id", RequestID(r.Context()), "err", err)
	writeError(w, http.StatusInternalServerError, codeInternal, msgInternalError)
}

func datasetErrorStatus(kind error) (int, string) {
	switch kind {
	case dataset.ErrNotFound:
		return http.StatusNotFound, codeNotFound
	case dataset.ErrInvalid:
		return http.StatusUnprocessableEntity, codeValidationFailed
	case dataset.ErrBadRequest:
		return http.StatusBadRequest, codeBadRequest
	case dataset.ErrConflict:
		return http.StatusConflict, codeConflict
	case dataset.ErrNameTaken:
		return http.StatusConflict, codeNameTaken
	case dataset.ErrOffsetMismatch:
		return http.StatusConflict, codeUploadOffsetMismatch
	case dataset.ErrTooLarge:
		return http.StatusRequestEntityTooLarge, codePayloadTooLarge
	case dataset.ErrInsufficientStorage:
		return http.StatusInsufficientStorage, codeInsufficientStorage
	case dataset.ErrUnsupportedImage:
		return http.StatusUnprocessableEntity, codeUnsupportedImage
	case dataset.ErrAnnotationChanged:
		return http.StatusConflict, codeAnnotationConflict
	case dataset.ErrAnnotationUnpatchable:
		return http.StatusConflict, codeAnnotationUnpatchable
	}
	return http.StatusInternalServerError, codeInternal
}

func badRequest(w http.ResponseWriter, message string) {
	writeError(w, http.StatusBadRequest, codeBadRequest, message)
}

// maxJSONBody bounds JSON request bodies.
const maxJSONBody = 1 << 20

// decodeJSON reads a JSON request body into v. Unknown fields are
// ignored. It writes the error response and returns false on failure.
func decodeJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	return decodeJSONLimit(w, r, v, maxJSONBody)
}

// decodeJSONLimit is decodeJSON for bodies of up to limit bytes.
func decodeJSONLimit(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	err := dec.Decode(v)
	if err == nil && dec.More() {
		err = errors.New("trailing data after the JSON value")
	}
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, "请求内容过大")
		} else {
			badRequest(w, msgMalformedRequest)
		}
		return false
	}
	return true
}

// pathID parses a positive decimal ID from the URL. Anything else is a
// resource that does not exist.
func pathID(r *http.Request, name string) (int64, bool) {
	v := chi.URLParam(r, name)
	if v == "" || len(v) > 18 || strings.Trim(v, "0123456789") != "" {
		return 0, false
	}
	id, err := strconv.ParseInt(v, 10, 64)
	return id, err == nil && id > 0
}

func notFoundMessage(w http.ResponseWriter, message string) {
	writeError(w, http.StatusNotFound, codeNotFound, message)
}

// datasetIDs parses {datasetID} and, unless child is "", the child ID
// parameter ("imageID", "importID" or "versionID"). It answers 404 for invalid IDs.
func datasetIDs(w http.ResponseWriter, r *http.Request, child string) (datasetID, childID int64, ok bool) {
	if datasetID, ok = pathID(r, "datasetID"); !ok {
		notFoundMessage(w, "数据集不存在")
		return 0, 0, false
	}
	switch child {
	case "imageID":
		if childID, ok = pathID(r, child); !ok {
			notFoundMessage(w, "图片不存在")
		}
	case "importID":
		if childID, ok = pathID(r, child); !ok {
			notFoundMessage(w, "导入任务不存在")
		}
	case "versionID":
		if childID, ok = pathID(r, child); !ok {
			notFoundMessage(w, "版本不存在（可能已被删除）")
		}
	}
	return datasetID, childID, ok
}

// intParam parses an optional integer query parameter within [lo, hi].
func intParam(w http.ResponseWriter, r *http.Request, name string, def, lo, hi int) (int, bool) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return def, true
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < lo || n > hi {
		badRequest(w, "参数 "+name+" 无效，取值范围为 "+strconv.Itoa(lo)+"–"+strconv.Itoa(hi))
		return 0, false
	}
	return n, true
}

// searchParam returns the optional search text q of a list. PostgreSQL
// text holds neither invalid UTF-8 nor NUL bytes, so those are answered
// with 400 (it writes the response and returns false).
func searchParam(w http.ResponseWriter, r *http.Request) (string, bool) {
	q := r.URL.Query().Get("q")
	if !utf8.ValidString(q) || strings.ContainsRune(q, 0) {
		badRequest(w, "参数 q 无效：搜索内容包含无效字符")
		return "", false
	}
	return q, true
}

// enumParam parses an optional query parameter that must be one of values
// (the first is the default).
func enumParam(w http.ResponseWriter, r *http.Request, name string, values ...string) (string, bool) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return values[0], true
	}
	for _, allowed := range values {
		if v == allowed {
			return v, true
		}
	}
	badRequest(w, "参数 "+name+" 无效，可选值："+strings.Join(values, "、"))
	return "", false
}

// ---- datasets ----

func (s *server) listDatasets(w http.ResponseWriter, r *http.Request) {
	search, ok := searchParam(w, r)
	if !ok {
		return
	}
	q := dataset.DatasetQuery{Search: search}
	// project_id: a project's datasets, or "none" for those in no project.
	switch v := r.URL.Query().Get("project_id"); v {
	case "":
	case "none":
		q.NoProject = true
	default:
		id, err := strconv.ParseInt(v, 10, 64)
		if err != nil || id <= 0 {
			badRequest(w, "参数 project_id 无效，应为项目 ID 或 none")
			return
		}
		q.ProjectID = id
	}
	// status: one status, or "none" for the datasets not marked.
	switch v := r.URL.Query().Get("status"); {
	case v == "":
	case v == "none":
		none := dataset.DatasetStatusNone
		q.Status = &none
	case slices.Contains(dataset.DatasetStatuses, v):
		q.Status = &v
	default:
		badRequest(w, "参数 status 无效，可选值："+strings.Join(dataset.DatasetStatuses, "、")+"、none")
		return
	}
	items, err := s.datasets.ListDatasets(r.Context(), q)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

type createDatasetRequest struct {
	Name        string  `json:"name"`
	Description string  `json:"description"`
	Directory   *string `json:"directory"`
}

func (s *server) createDataset(w http.ResponseWriter, r *http.Request) {
	var req createDatasetRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	d, err := s.datasets.CreateDataset(r.Context(), dataset.CreateDatasetInput{
		Name: req.Name, Description: req.Description, Directory: req.Directory,
	})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, d)
}

func (s *server) listDatasetDirectories(w http.ResponseWriter, r *http.Request) {
	items, err := s.datasets.ListDirectories(r.Context())
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) getDataset(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	d, err := s.datasets.GetDataset(r.Context(), id)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, d)
}

type updateDatasetRequest struct {
	Name        *string `json:"name"`
	Description *string `json:"description"`
	Status      *string `json:"status"` // "" clears it
}

func (s *server) updateDataset(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	var req updateDatasetRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	d, err := s.datasets.UpdateDataset(r.Context(), id, dataset.UpdateDatasetInput{Name: req.Name, Description: req.Description,
		Status: req.Status})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, d)
}

func (s *server) deleteDataset(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	deleteFiles := false
	if v := r.URL.Query().Get("delete_files"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			badRequest(w, "参数 delete_files 无效，应为 true 或 false")
			return
		}
		deleteFiles = b
	}
	// To the recycle bin; with delete_files its folder is removed when it
	// is purged.
	if err := s.datasets.DeleteDataset(r.Context(), id, deleteFiles); err != nil {
		s.datasetError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// ---- images and labels ----

func (s *server) listDatasetImages(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	q, ok := imageFilters(w, r)
	if !ok {
		return
	}
	if q.Offset, ok = intParam(w, r, "offset", 0, 0, 1<<31-1); !ok {
		return
	}
	if q.Limit, ok = intParam(w, r, "limit", 60, 1, 200); !ok {
		return
	}
	items, total, err := s.datasets.ListImages(r.Context(), id, q)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, total))
}

// imageFilters parses the filters of an image list: status, label and q
// (a substring of the path).
func imageFilters(w http.ResponseWriter, r *http.Request) (dataset.ImageQuery, bool) {
	search, ok := searchParam(w, r)
	if !ok {
		return dataset.ImageQuery{}, false
	}
	q := dataset.ImageQuery{Label: r.URL.Query().Get("label"), Search: strings.TrimSpace(search)}
	q.Status, ok = enumParam(w, r, "status", dataset.FilterAll, dataset.FilterAnnotated, dataset.FilterEmpty,
		dataset.FilterInvalid, dataset.FilterUnannotated)
	return q, ok
}

func (s *server) getDatasetImage(w http.ResponseWriter, r *http.Request) {
	id, imageID, ok := datasetIDs(w, r, "imageID")
	if !ok {
		return
	}
	img, err := s.datasets.GetImage(r.Context(), id, imageID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, img)
}

func (s *server) serveDatasetImage(w http.ResponseWriter, r *http.Request) {
	id, imageID, ok := datasetIDs(w, r, "imageID")
	if !ok {
		return
	}
	f, err := s.datasets.OpenImage(r.Context(), id, imageID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	w.Header().Set("Content-Disposition", inlineDisposition(f.Name))
	serveImageFile(w, r, f)
}

func (s *server) serveDatasetThumbnail(w http.ResponseWriter, r *http.Request) {
	id, imageID, ok := datasetIDs(w, r, "imageID")
	if !ok {
		return
	}
	size, ok := enumParam(w, r, "size", dataset.ThumbSmall, dataset.ThumbLarge)
	if !ok {
		return
	}
	f, err := s.datasets.OpenThumbnail(r.Context(), id, imageID, size)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	serveImageFile(w, r, f)
}

// serveImageFile sends an image with Range and conditional request
// support. A URL whose v matches the file's current version never changes,
// so browsers may cache it for good; anything else must be revalidated.
func serveImageFile(w http.ResponseWriter, r *http.Request, f *dataset.ImageFile) {
	defer f.File.Close()
	h := w.Header()
	h.Set("Content-Type", f.ContentType)
	h.Set("X-Content-Type-Options", "nosniff")
	if v := r.URL.Query().Get("v"); v != "" && v == f.Version {
		h.Set("Cache-Control", "private, max-age=31536000, immutable")
	} else {
		h.Set("Cache-Control", "private, no-cache")
	}
	http.ServeContent(w, r, f.Name, f.ModTime, f.File)
}

// inlineDisposition builds a Content-Disposition header that keeps
// non-ASCII file names (RFC 6266 / RFC 5987), with an ASCII fallback for
// old clients.
func inlineDisposition(name string) string { return contentDisposition("inline", name) }

// attachmentDisposition is inlineDisposition for a file to save.
func attachmentDisposition(name string) string { return contentDisposition("attachment", name) }

func contentDisposition(kind, name string) string {
	var fallback, encoded strings.Builder
	for _, r := range name {
		if r < 0x80 && r >= 0x20 && r != '"' && r != '\\' && r != 0x7f {
			fallback.WriteRune(r)
		} else {
			fallback.WriteByte('_')
		}
	}
	for _, b := range []byte(name) {
		if isAttrChar(b) {
			encoded.WriteByte(b)
		} else {
			fmt.Fprintf(&encoded, "%%%02X", b)
		}
	}
	return kind + `; filename="` + fallback.String() + `"; filename*=UTF-8''` + encoded.String()
}

// isAttrChar reports whether b may appear unescaped in an RFC 5987 value.
func isAttrChar(b byte) bool {
	switch {
	case 'a' <= b && b <= 'z', 'A' <= b && b <= 'Z', '0' <= b && b <= '9':
		return true
	}
	return strings.IndexByte("!#$&+-.^_`|~", b) >= 0
}

func (s *server) listDatasetLabels(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	items, err := s.datasets.ListLabels(r.Context(), id)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

// ---- jobs ----

func (s *server) scanDataset(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	job, err := s.datasets.StartScan(r.Context(), id)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *server) listDatasetImports(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	var q dataset.ImportQuery
	if q.Limit, ok = intParam(w, r, "limit", 20, 1, 100); !ok {
		return
	}
	// Optional filters, e.g. the last successful YOLO import for its class
	// order.
	if r.URL.Query().Get("annotation_format") != "" {
		if q.Format, ok = enumParam(w, r, "annotation_format", dataset.FormatVOC, dataset.FormatXAnyLabeling, dataset.FormatYOLO); !ok {
			return
		}
	}
	if r.URL.Query().Get("status") != "" {
		if q.Status, ok = enumParam(w, r, "status", dataset.StatusUploading, dataset.StatusQueued, dataset.StatusRunning,
			dataset.StatusSucceeded, dataset.StatusFailed, dataset.StatusCanceled); !ok {
			return
		}
	}
	items, total, err := s.datasets.ListImports(r.Context(), id, q)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, total))
}

type createImportRequest struct {
	Source           string   `json:"source"`
	FileName         string   `json:"file_name"`
	FileSize         int64    `json:"file_size"`
	FileCount        int      `json:"file_count"`
	OnConflict       string   `json:"on_conflict"`
	AnnotationFormat string   `json:"annotation_format"`
	Classes          []string `json:"classes"`
}

func (s *server) createDatasetImport(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	var req createImportRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	job, err := s.datasets.CreateImport(r.Context(), id, dataset.CreateImportInput{
		Source: req.Source, FileName: req.FileName, FileSize: req.FileSize, FileCount: req.FileCount, OnConflict: req.OnConflict,
		AnnotationFormat: req.AnnotationFormat, Classes: req.Classes,
	})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *server) getDatasetImport(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	job, err := s.datasets.GetImport(r.Context(), id, importID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

// listImportRenames lists the images an import renamed because another
// image of the dataset has their name, and those it kept because their
// content is the same (kind=renamed / identical filters them).
func (s *server) listImportRenames(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	var q dataset.RenameQuery
	if r.URL.Query().Get("kind") != "" {
		if q.Kind, ok = enumParam(w, r, "kind", dataset.RenameRenamed, dataset.RenameIdentical); !ok {
			return
		}
	}
	if q.Offset, ok = intParam(w, r, "offset", 0, 0, 1<<31-1); !ok {
		return
	}
	if q.Limit, ok = intParam(w, r, "limit", 100, 1, 500); !ok {
		return
	}
	items, total, err := s.datasets.ListImportRenames(r.Context(), id, importID, q)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, total))
}

// limitBody caps a request body at limit bytes; reading past it fails with
// a dataset error of kind ErrTooLarge carrying message.
func limitBody(w http.ResponseWriter, r *http.Request, limit int64, message string) io.ReadCloser {
	return tooLargeReader{ReadCloser: http.MaxBytesReader(w, r.Body, limit),
		tooLarge: &dataset.Error{Kind: dataset.ErrTooLarge, Message: message}}
}

// tooLargeReader replaces the error of reading past a MaxBytesReader's
// limit with tooLarge.
type tooLargeReader struct {
	io.ReadCloser
	tooLarge error
}

func (t tooLargeReader) Read(p []byte) (int, error) {
	n, err := t.ReadCloser.Read(p)
	var mbe *http.MaxBytesError
	if errors.As(err, &mbe) {
		err = t.tooLarge
	}
	return n, err
}

const (
	msgChunkTooLarge  = "单次上传的数据不能超过 64 MiB"
	msgFolderTooLarge = "单次上传的文件总大小不能超过 256 MiB"
)

func (s *server) uploadImportArchive(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	offset, err := strconv.ParseInt(r.URL.Query().Get("offset"), 10, 64)
	if err != nil || offset < 0 {
		badRequest(w, "参数 offset 无效，应为已上传的字节数")
		return
	}
	if r.ContentLength > dataset.MaxChunkBytes {
		writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, msgChunkTooLarge)
		return
	}
	body := limitBody(w, r, dataset.MaxChunkBytes, msgChunkTooLarge)
	job, err := s.datasets.WriteArchiveChunk(r.Context(), id, importID, offset, body)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

// maxPathField bounds the "path" form field of folder uploads.
const maxPathField = 4096

func (s *server) uploadImportFiles(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	if r.ContentLength > dataset.MaxFolderRequestBytes {
		writeError(w, http.StatusRequestEntityTooLarge, codePayloadTooLarge, msgFolderTooLarge)
		return
	}
	r.Body = limitBody(w, r, dataset.MaxFolderRequestBytes, msgFolderTooLarge)
	mr, err := r.MultipartReader()
	if err != nil {
		badRequest(w, "请求格式不正确：需要 multipart/form-data")
		return
	}
	job, err := s.datasets.AddFolderFiles(r.Context(), id, importID, folderFiles(mr))
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

// folderFiles reads the parts of a folder upload: each "file" part must be
// preceded by a "path" part with its relative path inside the folder
// (Part.FileName drops directories, so it is not used). Other fields are
// ignored.
func folderFiles(mr *multipart.Reader) dataset.FileSource {
	return func() (string, io.Reader, error) {
		path, havePath := "", false
		for {
			part, err := mr.NextPart()
			if err == io.EOF {
				if havePath {
					return "", nil, malformedMultipart("path 字段之后缺少 file 字段")
				}
				return "", nil, io.EOF
			}
			if err != nil {
				return "", nil, multipartError(err)
			}
			switch part.FormName() {
			case "path":
				b, err := io.ReadAll(io.LimitReader(part, maxPathField+1))
				if err != nil {
					return "", nil, multipartError(err)
				}
				if len(b) > maxPathField {
					return "", nil, malformedMultipart("path 字段过长")
				}
				path, havePath = string(b), true
			case "file":
				if !havePath {
					return "", nil, malformedMultipart("每个 file 字段之前必须有对应的 path 字段")
				}
				return path, part, nil
			}
		}
	}
}

func malformedMultipart(detail string) error {
	return &dataset.Error{Kind: dataset.ErrBadRequest, Message: msgMalformedRequest + "：" + detail}
}

// multipartError keeps size-limit errors and reports anything else as a
// malformed body.
func multipartError(err error) error {
	var de *dataset.Error
	if errors.As(err, &de) {
		return de
	}
	return malformedMultipart("multipart 数据无效")
}

func (s *server) commitDatasetImport(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	job, err := s.datasets.CommitImport(r.Context(), id, importID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *server) cancelDatasetImport(w http.ResponseWriter, r *http.Request) {
	id, importID, ok := datasetIDs(w, r, "importID")
	if !ok {
		return
	}
	job, err := s.datasets.CancelImport(r.Context(), id, importID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

// ---- versions ----

func (s *server) listDatasetVersions(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	items, err := s.datasets.ListVersions(r.Context(), id)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, NewList(items, len(items)))
}

func (s *server) getDatasetVersion(w http.ResponseWriter, r *http.Request) {
	id, versionID, ok := datasetIDs(w, r, "versionID")
	if !ok {
		return
	}
	v, err := s.datasets.GetVersion(r.Context(), id, versionID)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, v)
}

type updateVersionRequest struct {
	Note *string `json:"note"`
}

func (s *server) updateDatasetVersion(w http.ResponseWriter, r *http.Request) {
	id, versionID, ok := datasetIDs(w, r, "versionID")
	if !ok {
		return
	}
	var req updateVersionRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	v, err := s.datasets.UpdateVersion(r.Context(), id, versionID, dataset.UpdateVersionInput{Note: req.Note})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, v)
}

func (s *server) deleteDatasetVersion(w http.ResponseWriter, r *http.Request) {
	id, versionID, ok := datasetIDs(w, r, "versionID")
	if !ok {
		return
	}
	if err := s.datasets.DeleteVersion(r.Context(), id, versionID); err != nil {
		s.datasetError(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// ---- downloads ----

type createExportRequest struct {
	Format string `json:"format"`
	// YOLO only, one of the two: ProjectID names a project of the dataset
	// whose class list gives the class ids (the order of its classes);
	// Classes is an order given by hand (for a dataset in no project).
	// With both, ProjectID wins; other formats ignore them.
	ProjectID *int64   `json:"project_id"`
	Classes   []string `json:"classes"`
	// YOLO with ProjectID: whether bound label taxonomy aliases should be
	// mapped to canonical class IDs (defaults to true when omitted).
	ApplyAliases *bool `json:"apply_aliases"`
	// The versions combined (dataset.VersionSelection): the base version
	// (default true) and review versions by ID (default none).
	IncludeBase *bool   `json:"include_base"`
	VersionIDs  []int64 `json:"version_ids"`
}

// versionSelection is the selection of a download request; nil for the
// base version alone.
func versionSelection(includeBase *bool, versionIDs []int64) *dataset.VersionSelection {
	base := includeBase == nil || *includeBase
	if base && len(versionIDs) == 0 {
		return nil
	}
	return &dataset.VersionSelection{IncludeBase: base, VersionIDs: versionIDs}
}

// previewDatasetExport describes what a download of the versions selected
// by the query parameters include_base (true or false, default true) and
// version_ids (comma-separated IDs, default none) would contain.
func (s *server) previewDatasetExport(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	q := r.URL.Query()
	base := true
	if v := q.Get("include_base"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			badRequest(w, "参数 include_base 无效，应为 true 或 false")
			return
		}
		base = b
	}
	var ids []int64
	if v := q.Get("version_ids"); v != "" {
		for _, f := range strings.Split(v, ",") {
			n, err := strconv.ParseInt(strings.TrimSpace(f), 10, 64)
			if err != nil || n <= 0 {
				badRequest(w, "参数 version_ids 无效，应为以逗号分隔的版本 ID")
				return
			}
			ids = append(ids, n)
		}
	}
	p, err := s.datasets.PreviewExport(r.Context(), id, dataset.VersionSelection{IncludeBase: base, VersionIDs: ids})
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, p)
}

type exportResponse struct {
	URL       string    `json:"url"`
	FileName  string    `json:"file_name"`
	ExpiresAt time.Time `json:"expires_at"`
}

func (s *server) createDatasetExport(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	var req createExportRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	in := dataset.ExportInput{Format: req.Format, Classes: req.Classes,
		Versions: versionSelection(req.IncludeBase, req.VersionIDs)}
	if req.Format == dataset.FormatYOLO && req.ProjectID != nil {
		// Datasets have no class order of their own: the class ids come
		// from the class list of one of the dataset's projects.
		if s.projects == nil {
			notFoundMessage(w, "项目不存在")
			return
		}
		applyAliases := req.ApplyAliases == nil || *req.ApplyAliases
		classes, aliasMap, err := s.projects.ExportClassesWithAliases(r.Context(), *req.ProjectID, id, applyAliases)
		if err != nil {
			s.projectError(w, r, err)
			return
		}
		in.Classes = classes
		in.AliasMap = aliasMap
	}
	t, err := s.datasets.CreateExport(r.Context(), id, in)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, exportResponse{
		URL:      fmt.Sprintf("/api/v1/datasets/%d/exports/%s", id, t.Token),
		FileName: t.FileName, ExpiresAt: t.ExpiresAt,
	})
}

// downloadDatasetExport streams a prepared download. The archive is
// generated on the fly, so there is no Content-Length; when it fails
// midway the connection is aborted, so that the browser reports the
// download as failed instead of saving a truncated zip.
func (s *server) downloadDatasetExport(w http.ResponseWriter, r *http.Request) {
	id, _, ok := datasetIDs(w, r, "")
	if !ok {
		return
	}
	token := chi.URLParam(r, "token")
	if token == "" || len(token) > 64 || strings.Trim(token, "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567") != "" {
		notFoundMessage(w, "下载链接已失效，请重新下载")
		return
	}
	e, err := s.datasets.OpenExport(r.Context(), id, token)
	if err != nil {
		s.datasetError(w, r, err)
		return
	}
	defer e.Close()
	h := w.Header()
	h.Set("Content-Type", "application/zip")
	h.Set("Content-Disposition", attachmentDisposition(e.FileName))
	h.Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	if err := e.Write(r.Context(), w); err != nil {
		if r.Context().Err() == nil {
			s.log.Error("dataset download failed", "dataset_id", id, "request_id", RequestID(r.Context()), "err", err)
		}
		panic(http.ErrAbortHandler)
	}
}
