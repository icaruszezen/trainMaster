package pipeline

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	maxTemplateNameRunes = 120
	maxTemplateDescRunes = 2000
	maxTagsPerTemplate   = 12
	maxTagRunes          = 32
	maxNodesPerGraph     = 64
	maxEdgesPerGraph     = 256
	pgUniqueViolation    = "23505"
	exportFormatID       = "trainmaster.ai_pipeline_template"
	exportFormatVersion  = 1
)

// Options holds dependencies of pipeline.Service.
type Options struct {
	DB     *pgxpool.Pool
	Logger *slog.Logger
	Now    func() time.Time
}

// Service manages AI pipeline template persistence, validation, built-ins, and import/export.
type Service struct {
	db    *pgxpool.Pool
	log   *slog.Logger
	clock func() time.Time
}

// NewService constructs a pipeline Service.
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.Default()
	}
	clock := o.Now
	if clock == nil {
		clock = time.Now
	}
	return &Service{
		db:    o.DB,
		log:   log,
		clock: clock,
	}
}

// Start ensures system built-in templates are seeded into PostgreSQL.
func (s *Service) Start(ctx context.Context) error {
	if err := s.EnsureBuiltinTemplates(ctx); err != nil {
		return err
	}
	return nil
}

// NodeCatalog returns a deep copy of the authoritative node & port-type catalog.
func (s *Service) NodeCatalog() NodeCatalogResponse {
	return NodeCatalogResponse{
		Nodes:     CloneNodeCatalog(),
		PortTypes: slices.Clone(PortTypeCatalog),
	}
}

// Validate runs stateless graph normalization & validation.
func (s *Service) Validate(g Graph) (Graph, ValidationResult, error) {
	if err := checkGraphLimits(g); err != nil {
		return Graph{}, ValidationResult{}, err
	}
	norm := NormalizeGraph(g)
	return norm, ValidateGraph(norm), nil
}

func checkGraphLimits(g Graph) error {
	if len(g.Nodes) > maxNodesPerGraph {
		return newError(ErrInvalid, "单条流水线最多包含 %d 个节点", maxNodesPerGraph)
	}
	if len(g.Edges) > maxEdgesPerGraph {
		return newError(ErrInvalid, "单条流水线最多包含 %d 条连线", maxEdgesPerGraph)
	}
	return nil
}

func normalizeTemplateName(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", newError(ErrInvalid, "请输入流水线模板名称")
	}
	for _, r := range s {
		if unicode.IsControl(r) || r == '\u2028' || r == '\u2029' {
			return "", newError(ErrInvalid, "模板名称不能包含换行或控制字符")
		}
	}
	if utf8.RuneCountInString(s) > maxTemplateNameRunes {
		return "", newError(ErrInvalid, "模板名称不能超过 %d 个字符", maxTemplateNameRunes)
	}
	return s, nil
}

func normalizeTemplateDescription(raw string) (string, error) {
	s := strings.ReplaceAll(raw, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	s = strings.TrimSpace(s)
	if utf8.RuneCountInString(s) > maxTemplateDescRunes {
		return "", newError(ErrInvalid, "模板说明不能超过 %d 个字符", maxTemplateDescRunes)
	}
	for _, r := range s {
		if r != '\n' && r != '\t' && unicode.IsControl(r) {
			return "", newError(ErrInvalid, "模板说明不能包含控制字符")
		}
	}
	return s, nil
}

func normalizeTags(raw []string) ([]string, error) {
	if len(raw) == 0 {
		return []string{}, nil
	}
	out := make([]string, 0, len(raw))
	seen := map[string]bool{}
	for _, t := range raw {
		v := strings.TrimSpace(t)
		if v == "" {
			continue
		}
		for _, r := range v {
			if unicode.IsControl(r) || r == '\u2028' || r == '\u2029' {
				return nil, newError(ErrInvalid, "标签不能包含换行或控制字符")
			}
		}
		if utf8.RuneCountInString(v) > maxTagRunes {
			return nil, newError(ErrInvalid, "单个标签不能超过 %d 个字符", maxTagRunes)
		}
		key := strings.ToLower(v)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, v)
		if len(out) > maxTagsPerTemplate {
			return nil, newError(ErrInvalid, "最多只能添加 %d 个标签", maxTagsPerTemplate)
		}
	}
	return out, nil
}

func resolveCategory(raw string, val ValidationResult) (string, error) {
	c := strings.TrimSpace(raw)
	if c != "" {
		if !ValidCategory(c) {
			return "", newError(ErrInvalid, "无效的模板分类：%s（支持 local、vlm、dag、custom）", c)
		}
		return c, nil
	}
	if !val.PrelabelCompatible {
		return CategoryDAG, nil
	}
	if val.Prelabel.UsesVLM {
		return CategoryVLM, nil
	}
	return CategoryLocal, nil
}

func isUniqueTemplateNameError(err error) bool {
	var pgErr *pgconn.PgError
	if !errors.As(err, &pgErr) || pgErr.Code != pgUniqueViolation {
		return false
	}
	return pgErr.ConstraintName == "ai_pipeline_templates_name_key" ||
		strings.Contains(pgErr.Message, "ai_pipeline_templates_name_key")
}

const templateSelectCols = `id, name, description, category, tags, graph,
	is_builtin, COALESCE(builtin_key, ''), node_count, is_valid, prelabel_compatible, model_keys,
	created_at, updated_at`

func scanTemplateRow(row pgx.Row) (Template, error) {
	var (
		tpl      Template
		graphRaw []byte
	)
	if err := row.Scan(
		&tpl.ID, &tpl.Name, &tpl.Description, &tpl.Category, &tpl.Tags, &graphRaw,
		&tpl.IsBuiltin, &tpl.BuiltinKey, &tpl.NodeCount, &tpl.IsValid, &tpl.PrelabelCompatible, &tpl.ModelKeys,
		&tpl.CreatedAt, &tpl.UpdatedAt,
	); err != nil {
		return Template{}, err
	}
	if tpl.Tags == nil {
		tpl.Tags = []string{}
	}
	if tpl.ModelKeys == nil {
		tpl.ModelKeys = []string{}
	}
	var g Graph
	if len(graphRaw) > 0 {
		if err := json.Unmarshal(graphRaw, &g); err == nil {
			tpl.Graph = NormalizeGraph(g)
		}
	}
	if tpl.Graph.Version <= 0 {
		tpl.Graph = NormalizeGraph(Graph{Version: 1})
	}
	tpl.Validation = ValidateGraph(tpl.Graph)
	tpl.NodeCount = len(tpl.Graph.Nodes)
	tpl.IsValid = tpl.Validation.Valid
	tpl.PrelabelCompatible = tpl.Validation.PrelabelCompatible
	tpl.ModelKeys = ExtractModelKeys(tpl.Graph, tpl.Validation.TopologicalOrder)
	tpl.CreatedAt = tpl.CreatedAt.UTC()
	tpl.UpdatedAt = tpl.UpdatedAt.UTC()
	return tpl, nil
}

// ListTemplates returns pipeline templates ordered with custom templates first
// (most recently updated), then system built-ins in curated order.
func (s *Service) ListTemplates(ctx context.Context, q ListTemplatesQuery) ([]Template, error) {
	search := strings.TrimSpace(q.Search)
	cat := strings.TrimSpace(q.Category)
	if strings.EqualFold(cat, "all") {
		cat = ""
	}
	rows, err := s.db.Query(ctx, `SELECT `+templateSelectCols+`
		FROM ai_pipeline_templates
		WHERE ($1 = ''
			OR strpos(lower(name), lower($1)) > 0
			OR strpos(lower(description), lower($1)) > 0
			OR EXISTS (SELECT 1 FROM unnest(tags) t WHERE strpos(lower(t), lower($1)) > 0))
		  AND ($2 = '' OR category = $2)
		ORDER BY is_builtin ASC, builtin_order ASC, updated_at DESC, id DESC`,
		search, cat,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := []Template{}
	for rows.Next() {
		tpl, err := scanTemplateRow(rows)
		if err != nil {
			return nil, err
		}
		if q.CompatibleOnly && !tpl.PrelabelCompatible {
			continue
		}
		if q.ValidOnly && !tpl.IsValid {
			continue
		}
		out = append(out, tpl)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// GetTemplate fetches one pipeline template by ID.
func (s *Service) GetTemplate(ctx context.Context, id int64) (Template, error) {
	tpl, err := scanTemplateRow(s.db.QueryRow(ctx,
		`SELECT `+templateSelectCols+` FROM ai_pipeline_templates WHERE id = $1`, id))
	if errors.Is(err, pgx.ErrNoRows) {
		return Template{}, newError(ErrNotFound, "流水线模板不存在")
	}
	if err != nil {
		return Template{}, err
	}
	return tpl, nil
}

// CreateTemplate saves a new custom pipeline template (drafts with validation
// errors are permitted so users can save work-in-progress canvases).
func (s *Service) CreateTemplate(ctx context.Context, in CreateTemplateInput) (Template, error) {
	name, err := normalizeTemplateName(in.Name)
	if err != nil {
		return Template{}, err
	}
	desc, err := normalizeTemplateDescription(in.Description)
	if err != nil {
		return Template{}, err
	}
	tags, err := normalizeTags(in.Tags)
	if err != nil {
		return Template{}, err
	}
	graph, val, err := s.Validate(in.Graph)
	if err != nil {
		return Template{}, err
	}
	category, err := resolveCategory(in.Category, val)
	if err != nil {
		return Template{}, err
	}
	modelKeys := ExtractModelKeys(graph, val.TopologicalOrder)
	graphJSON, err := json.Marshal(graph)
	if err != nil {
		return Template{}, fmt.Errorf("marshal pipeline graph: %w", err)
	}

	row := s.db.QueryRow(ctx, `INSERT INTO ai_pipeline_templates (
			name, description, category, tags, graph,
			is_builtin, builtin_key, builtin_order,
			node_count, is_valid, prelabel_compatible, model_keys
		) VALUES ($1, $2, $3, $4, $5, false, NULL, 0, $6, $7, $8, $9)
		RETURNING `+templateSelectCols,
		name, desc, category, tags, graphJSON,
		len(graph.Nodes), val.Valid, val.PrelabelCompatible, modelKeys,
	)
	tpl, err := scanTemplateRow(row)
	if isUniqueTemplateNameError(err) {
		return Template{}, newError(ErrConflict, "已存在同名的流水线模板「%s」", name)
	}
	if err != nil {
		return Template{}, err
	}
	return tpl, nil
}

// UpdateTemplate modifies an existing custom pipeline template.
func (s *Service) UpdateTemplate(ctx context.Context, id int64, in UpdateTemplateInput) (Template, error) {
	existing, err := s.GetTemplate(ctx, id)
	if err != nil {
		return Template{}, err
	}
	if existing.IsBuiltin {
		return Template{}, newError(ErrForbidden, "系统内置流水线模板为只读状态，请先「复制为自定义模板」后再修改")
	}

	name := existing.Name
	if in.Name != nil {
		name, err = normalizeTemplateName(*in.Name)
		if err != nil {
			return Template{}, err
		}
	}
	desc := existing.Description
	if in.Description != nil {
		desc, err = normalizeTemplateDescription(*in.Description)
		if err != nil {
			return Template{}, err
		}
	}
	tags := existing.Tags
	if in.Tags != nil {
		tags, err = normalizeTags(*in.Tags)
		if err != nil {
			return Template{}, err
		}
	}
	graph := existing.Graph
	val := existing.Validation
	if in.Graph != nil {
		graph, val, err = s.Validate(*in.Graph)
		if err != nil {
			return Template{}, err
		}
	}
	category := existing.Category
	if in.Category != nil {
		category, err = resolveCategory(*in.Category, val)
		if err != nil {
			return Template{}, err
		}
	}
	modelKeys := ExtractModelKeys(graph, val.TopologicalOrder)
	graphJSON, err := json.Marshal(graph)
	if err != nil {
		return Template{}, fmt.Errorf("marshal pipeline graph: %w", err)
	}

	row := s.db.QueryRow(ctx, `UPDATE ai_pipeline_templates
		SET name = $1, description = $2, category = $3, tags = $4, graph = $5,
			node_count = $6, is_valid = $7, prelabel_compatible = $8, model_keys = $9,
			updated_at = now()
		WHERE id = $10 AND NOT is_builtin
		RETURNING `+templateSelectCols,
		name, desc, category, tags, graphJSON,
		len(graph.Nodes), val.Valid, val.PrelabelCompatible, modelKeys, id,
	)
	tpl, err := scanTemplateRow(row)
	if isUniqueTemplateNameError(err) {
		return Template{}, newError(ErrConflict, "已存在同名的流水线模板「%s」", name)
	}
	if errors.Is(err, pgx.ErrNoRows) {
		return Template{}, newError(ErrNotFound, "流水线模板不存在")
	}
	if err != nil {
		return Template{}, err
	}
	return tpl, nil
}

// DeleteTemplate removes a custom pipeline template; built-in templates are protected.
func (s *Service) DeleteTemplate(ctx context.Context, id int64) error {
	existing, err := s.GetTemplate(ctx, id)
	if err != nil {
		return err
	}
	if existing.IsBuiltin {
		return newError(ErrForbidden, "系统内置流水线模板不允许删除")
	}
	tag, err := s.db.Exec(ctx, `DELETE FROM ai_pipeline_templates WHERE id = $1 AND NOT is_builtin`, id)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return newError(ErrNotFound, "流水线模板不存在")
	}
	return nil
}

// CloneTemplate duplicates any template (including built-in templates) into a new editable custom template.
func (s *Service) CloneTemplate(ctx context.Context, id int64, in CloneTemplateInput) (Template, error) {
	src, err := s.GetTemplate(ctx, id)
	if err != nil {
		return Template{}, err
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		const copySuffix = "（副本）"
		maxPrefix := maxTemplateNameRunes - 12 - utf8.RuneCountInString(copySuffix)
		prefix := src.Name
		if utf8.RuneCountInString(prefix) > maxPrefix {
			prefix = strings.TrimSpace(string([]rune(prefix)[:maxPrefix]))
		}
		name, err = s.pickUniqueName(ctx, prefix+copySuffix)
		if err != nil {
			return Template{}, err
		}
	}
	desc := src.Description
	if strings.TrimSpace(in.Description) != "" {
		desc = in.Description
	}
	return s.CreateTemplate(ctx, CreateTemplateInput{
		Name:        name,
		Description: desc,
		Category:    src.Category,
		Tags:        src.Tags,
		Graph:       src.Graph,
	})
}

// ExportTemplate returns a versioned JSON export envelope for a template.
func (s *Service) ExportTemplate(ctx context.Context, id int64) (ExportPayload, error) {
	tpl, err := s.GetTemplate(ctx, id)
	if err != nil {
		return ExportPayload{}, err
	}
	return ExportPayload{
		Format:      exportFormatID,
		Version:     exportFormatVersion,
		ExportedAt:  s.clock().UTC(),
		Name:        tpl.Name,
		Description: tpl.Description,
		Category:    tpl.Category,
		Tags:        tpl.Tags,
		Graph:       tpl.Graph,
	}, nil
}

// ImportTemplate creates a new custom template from an exported JSON payload.
// If the imported name collides with an existing template, a unique suffix is picked automatically.
func (s *Service) ImportTemplate(ctx context.Context, in ImportTemplateInput) (Template, error) {
	if f := strings.TrimSpace(in.Format); f != "" && f != exportFormatID {
		return Template{}, newError(ErrInvalid, "不支持的流水线导出格式：%s", f)
	}
	if in.Version != 0 && in.Version != exportFormatVersion {
		return Template{}, newError(ErrInvalid, "不支持的流水线导出版本：%d", in.Version)
	}
	if len(in.Graph.Nodes) == 0 {
		return Template{}, newError(ErrInvalid, "导入的流水线 JSON 不包含任何节点")
	}
	baseName := strings.TrimSpace(in.Name)
	if baseName == "" {
		baseName = "导入流水线模板"
	} else {
		for _, r := range baseName {
			if unicode.IsControl(r) || r == '\u2028' || r == '\u2029' {
				return Template{}, newError(ErrInvalid, "模板名称不能包含换行或控制字符")
			}
		}
	}
	name, err := s.pickUniqueName(ctx, baseName)
	if err != nil {
		return Template{}, err
	}
	return s.CreateTemplate(ctx, CreateTemplateInput{
		Name:        name,
		Description: in.Description,
		Category:    in.Category,
		Tags:        in.Tags,
		Graph:       in.Graph,
	})
}

func (s *Service) pickUniqueName(ctx context.Context, base string) (string, error) {
	base = strings.TrimSpace(base)
	if utf8.RuneCountInString(base) > maxTemplateNameRunes-12 {
		base = strings.TrimSpace(string([]rune(base)[:maxTemplateNameRunes-12]))
	}
	if base == "" {
		base = "流水线模板"
	}
	for i := 0; i < 100; i++ {
		cand := base
		if i > 0 {
			cand = fmt.Sprintf("%s %d", base, i+1)
		}
		var exists bool
		err := s.db.QueryRow(ctx,
			`SELECT EXISTS(SELECT 1 FROM ai_pipeline_templates WHERE lower(name) = lower($1))`,
			cand,
		).Scan(&exists)
		if err != nil {
			return "", err
		}
		if !exists {
			return cand, nil
		}
	}
	return fmt.Sprintf("%s %d", base, s.clock().Unix()), nil
}
