// Package prelabel implements intelligent pre-annotation (智能预标注):
// standalone and multi-step orchestration of DINOv2, GroundingDINO, SAM 3,
// VLM review, LocateAnything-3B, and Anomalib, reusing existing training
// node Docker containers for GPU vision models and executing VLM API calls
// concurrently from the Go platform backend.
package prelabel

import (
	"errors"
	"fmt"
)

// Sentinel error kinds mapped to HTTP status codes in internal/httpapi.
var (
	ErrNotFound             = errors.New("prelabel: not found")
	ErrInvalid              = errors.New("prelabel: invalid")
	ErrConflict             = errors.New("prelabel: conflict")
	ErrBadRequest           = errors.New("prelabel: bad request")
	ErrInsufficientStorage  = errors.New("prelabel: insufficient storage")
	ErrUploadOffsetMismatch = errors.New("prelabel: upload offset mismatch")
)

// Error is a user-facing error with a sentinel Kind and Chinese Message.
type Error struct {
	Kind    error
	Message string
}

func (e *Error) Error() string { return e.Message }
func (e *Error) Unwrap() error { return e.Kind }

func newError(kind error, format string, args ...any) *Error {
	return &Error{Kind: kind, Message: fmt.Sprintf(format, args...)}
}
