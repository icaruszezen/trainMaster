package labeltaxonomy

import (
	"errors"
	"fmt"
)

// Error kinds returned by Service methods for client-actionable problems.
var (
	ErrNotFound  = errors.New("not found")
	ErrInvalid   = errors.New("invalid input")
	ErrConflict  = errors.New("conflict")
	ErrNameTaken = errors.New("name taken")
)

// Error is a user-facing error whose Message is in Chinese and shown as is.
type Error struct {
	Kind    error
	Message string
}

func (e *Error) Error() string { return e.Message }

func (e *Error) Unwrap() error { return e.Kind }

func newError(kind error, format string, args ...any) *Error {
	return &Error{Kind: kind, Message: fmt.Sprintf(format, args...)}
}

var (
	errTaxonomyNotFound = &Error{Kind: ErrNotFound, Message: "标签体系不存在"}
	errNodeNotFound     = &Error{Kind: ErrNotFound, Message: "标签节点不存在"}
	errProjectNotFound  = &Error{Kind: ErrNotFound, Message: "项目不存在"}
	errNameTaken        = &Error{Kind: ErrNameTaken, Message: "已存在同名的标签体系"}
	errVersionConflict  = &Error{Kind: ErrConflict, Message: "标签体系已被其他人修改，请刷新最新内容后再保存"}
)
