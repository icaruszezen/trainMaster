package okpool

import (
	"errors"
	"fmt"
)

var (
	ErrNotFound   = errors.New("okpool: not found")
	ErrInvalid    = errors.New("okpool: invalid")
	ErrConflict   = errors.New("okpool: conflict")
	ErrBadRequest = errors.New("okpool: bad request")
)

// Error is a user-facing domain error mapped to HTTP status codes by httpapi.
type Error struct {
	Kind    error
	Message string
}

func (e *Error) Error() string { return e.Message }
func (e *Error) Unwrap() error { return e.Kind }

func newError(kind error, format string, args ...any) *Error {
	return &Error{Kind: kind, Message: fmt.Sprintf(format, args...)}
}
