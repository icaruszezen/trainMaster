package prelabel

import (
	"context"
	"errors"
	"net/url"
	"strings"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

const (
	maxPresetNameRunes = 64
	maxAPIBaseRunes    = 512
	maxAPIKeyRunes     = 512
	maxModelNameRunes  = 128
	defaultVLMVotes    = 2
	defaultVLMTimeout  = 60
)

func maskAPIKey(key string) string {
	k := strings.TrimSpace(key)
	if k == "" {
		return ""
	}
	runes := []rune(k)
	if len(runes) <= 8 {
		return "****"
	}
	return string(runes[:4]) + "****" + string(runes[len(runes)-4:])
}

func validatePresetFields(name, protocol, apiBase, modelName string, votes, timeoutSec int) error {
	name = strings.TrimSpace(name)
	if name == "" {
		return &Error{Kind: ErrInvalid, Message: "请填写 VLM 预设名称"}
	}
	if utf8.RuneCountInString(name) > maxPresetNameRunes {
		return newError(ErrInvalid, "预设名称不能超过 %d 个字符", maxPresetNameRunes)
	}
	if protocol != ProtocolOpenAI && protocol != ProtocolAnthropic {
		return &Error{Kind: ErrInvalid, Message: "protocol 只能是 openai 或 anthropic"}
	}
	apiBase = strings.TrimSpace(apiBase)
	if apiBase == "" || utf8.RuneCountInString(apiBase) > maxAPIBaseRunes {
		return &Error{Kind: ErrInvalid, Message: "请填写合法的 API Base URL"}
	}
	u, err := url.Parse(apiBase)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return &Error{Kind: ErrInvalid, Message: "API Base URL 必须是以 http:// 或 https:// 开头的完整地址"}
	}
	modelName = strings.TrimSpace(modelName)
	if modelName == "" || utf8.RuneCountInString(modelName) > maxModelNameRunes {
		return &Error{Kind: ErrInvalid, Message: "请填写模型名称（例如 Qwen/Qwen3.5-27B、Qwen/Qwen3-VL-32B-Instruct 或 google/gemma-4-26b-a4b-it）"}
	}
	if votes < 1 || votes > 5 {
		return &Error{Kind: ErrInvalid, Message: "默认投票次数必须在 1–5 之间"}
	}
	if timeoutSec < 5 || timeoutSec > 600 {
		return &Error{Kind: ErrInvalid, Message: "超时时间必须在 5–600 秒之间"}
	}
	return nil
}

func scanVLMPreset(row pgx.Row) (VLMPreset, string, error) {
	var p VLMPreset
	var rawKey string
	err := row.Scan(&p.ID, &p.Name, &p.Protocol, &p.APIBase, &rawKey, &p.Model,
		&p.DefaultVotes, &p.TimeoutSeconds, &p.IsDefault, &p.CreatedAt, &p.UpdatedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return p, "", &Error{Kind: ErrNotFound, Message: "VLM 预设不存在"}
	}
	if err != nil {
		return p, "", err
	}
	p.HasAPIKey = strings.TrimSpace(rawKey) != ""
	p.APIKeyMasked = maskAPIKey(rawKey)
	p.CreatedAt = p.CreatedAt.UTC()
	p.UpdatedAt = p.UpdatedAt.UTC()
	return p, rawKey, nil
}

const vlmPresetCols = `id, name, protocol, api_base, api_key, model, default_votes, timeout_seconds, is_default, created_at, updated_at`

// ListVLMPresets returns all saved VLM presets (default first, then newest).
func (s *Service) ListVLMPresets(ctx context.Context) ([]VLMPreset, error) {
	rows, err := s.db.Query(ctx, "SELECT "+vlmPresetCols+" FROM prelabel_vlm_presets ORDER BY is_default DESC, id DESC")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []VLMPreset{}
	for rows.Next() {
		p, _, err := scanVLMPreset(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

// CreateVLMPreset creates a new VLM endpoint preset.
func (s *Service) CreateVLMPreset(ctx context.Context, in CreateVLMPresetInput) (VLMPreset, error) {
	if in.Protocol == "" {
		in.Protocol = ProtocolOpenAI
	}
	if in.DefaultVotes == 0 {
		in.DefaultVotes = defaultVLMVotes
	}
	if in.TimeoutSeconds == 0 {
		in.TimeoutSeconds = defaultVLMTimeout
	}
	in.Name = strings.TrimSpace(in.Name)
	in.APIBase = strings.TrimRight(strings.TrimSpace(in.APIBase), "/")
	in.APIKey = strings.TrimSpace(in.APIKey)
	in.Model = strings.TrimSpace(in.Model)
	if err := validatePresetFields(in.Name, in.Protocol, in.APIBase, in.Model, in.DefaultVotes, in.TimeoutSeconds); err != nil {
		return VLMPreset{}, err
	}
	if utf8.RuneCountInString(in.APIKey) > maxAPIKeyRunes {
		return VLMPreset{}, &Error{Kind: ErrInvalid, Message: "API Key 过长"}
	}

	var out VLMPreset
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		// Make the very first preset default automatically.
		var count int
		if err := tx.QueryRow(ctx, "SELECT count(*) FROM prelabel_vlm_presets").Scan(&count); err != nil {
			return err
		}
		isDefault := in.IsDefault || count == 0
		if isDefault {
			if _, err := tx.Exec(ctx, "UPDATE prelabel_vlm_presets SET is_default = false WHERE is_default"); err != nil {
				return err
			}
		}
		p, _, err := scanVLMPreset(tx.QueryRow(ctx, `INSERT INTO prelabel_vlm_presets
			(name, protocol, api_base, api_key, model, default_votes, timeout_seconds, is_default)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING `+vlmPresetCols,
			in.Name, in.Protocol, in.APIBase, in.APIKey, in.Model, in.DefaultVotes, in.TimeoutSeconds, isDefault))
		if err != nil {
			var pe *pgconn.PgError
			if errors.As(err, &pe) && pe.Code == "23505" {
				return &Error{Kind: ErrConflict, Message: "已存在同名的 VLM 预设"}
			}
			return err
		}
		out = p
		return nil
	})
	return out, err
}

// UpdateVLMPreset modifies a saved VLM preset.
func (s *Service) UpdateVLMPreset(ctx context.Context, id int64, in UpdateVLMPresetInput) (VLMPreset, error) {
	var out VLMPreset
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		cur, rawKey, err := scanVLMPreset(tx.QueryRow(ctx, "SELECT "+vlmPresetCols+" FROM prelabel_vlm_presets WHERE id = $1 FOR UPDATE", id))
		if err != nil {
			return err
		}
		name, proto, base, key, modelName := cur.Name, cur.Protocol, cur.APIBase, rawKey, cur.Model
		votes, timeoutSec, isDefault := cur.DefaultVotes, cur.TimeoutSeconds, cur.IsDefault

		if in.Name != nil {
			name = strings.TrimSpace(*in.Name)
		}
		if in.Protocol != nil {
			proto = strings.TrimSpace(*in.Protocol)
		}
		if in.APIBase != nil {
			base = strings.TrimRight(strings.TrimSpace(*in.APIBase), "/")
		}
		if in.APIKey != nil {
			trimmed := strings.TrimSpace(*in.APIKey)
			if utf8.RuneCountInString(trimmed) > maxAPIKeyRunes {
				return &Error{Kind: ErrInvalid, Message: "API Key 过长"}
			}
			key = trimmed
		}
		if in.Model != nil {
			modelName = strings.TrimSpace(*in.Model)
		}
		if in.DefaultVotes != nil {
			votes = *in.DefaultVotes
		}
		if in.TimeoutSeconds != nil {
			timeoutSec = *in.TimeoutSeconds
		}
		if in.IsDefault != nil {
			isDefault = *in.IsDefault
		}
		if err := validatePresetFields(name, proto, base, modelName, votes, timeoutSec); err != nil {
			return err
		}
		if isDefault {
			if _, err := tx.Exec(ctx, "UPDATE prelabel_vlm_presets SET is_default = false WHERE id <> $1 AND is_default", id); err != nil {
				return err
			}
		}
		p, _, err := scanVLMPreset(tx.QueryRow(ctx, `UPDATE prelabel_vlm_presets
			SET name = $2, protocol = $3, api_base = $4, api_key = $5, model = $6,
				default_votes = $7, timeout_seconds = $8, is_default = $9, updated_at = now()
			WHERE id = $1 RETURNING `+vlmPresetCols,
			id, name, proto, base, key, modelName, votes, timeoutSec, isDefault))
		if err != nil {
			var pe *pgconn.PgError
			if errors.As(err, &pe) && pe.Code == "23505" {
				return &Error{Kind: ErrConflict, Message: "已存在同名的 VLM 预设"}
			}
			return err
		}
		out = p
		return nil
	})
	return out, err
}

// DeleteVLMPreset deletes a saved VLM preset.
func (s *Service) DeleteVLMPreset(ctx context.Context, id int64) error {
	tag, err := s.db.Exec(ctx, "DELETE FROM prelabel_vlm_presets WHERE id = $1", id)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return &Error{Kind: ErrNotFound, Message: "VLM 预设不存在"}
	}
	return nil
}

// resolveVLMConfig merges saved preset credentials with optional per-request overrides.
func (s *Service) resolveVLMConfig(ctx context.Context, params map[string]any) (VLMRuntimeConfig, error) {
	cfg := VLMRuntimeConfig{
		Protocol:       ProtocolOpenAI,
		Votes:          defaultVLMVotes,
		TimeoutSeconds: defaultVLMTimeout,
	}
	presetID := int64Param(params, "preset_id", 0)
	if presetID > 0 {
		p, rawKey, err := scanVLMPreset(s.db.QueryRow(ctx, "SELECT "+vlmPresetCols+" FROM prelabel_vlm_presets WHERE id = $1", presetID))
		if err != nil {
			return cfg, err
		}
		cfg.PresetID = p.ID
		cfg.Protocol = p.Protocol
		cfg.APIBase = p.APIBase
		cfg.APIKey = rawKey
		cfg.Model = p.Model
		cfg.Votes = p.DefaultVotes
		cfg.TimeoutSeconds = p.TimeoutSeconds
	} else if strParam(params, "api_base", "") == "" {
		// Fall back to default preset when no explicit api_base override was passed.
		p, rawKey, err := scanVLMPreset(s.db.QueryRow(ctx, "SELECT "+vlmPresetCols+" FROM prelabel_vlm_presets ORDER BY is_default DESC, id ASC LIMIT 1"))
		if err == nil {
			cfg.PresetID = p.ID
			cfg.Protocol = p.Protocol
			cfg.APIBase = p.APIBase
			cfg.APIKey = rawKey
			cfg.Model = p.Model
			cfg.Votes = p.DefaultVotes
			cfg.TimeoutSeconds = p.TimeoutSeconds
		}
	}

	if v := strings.TrimSpace(strParam(params, "protocol", "")); v != "" {
		cfg.Protocol = v
	}
	if v := strings.TrimRight(strings.TrimSpace(strParam(params, "api_base", "")), "/"); v != "" {
		cfg.APIBase = v
	}
	if v := strings.TrimSpace(strParam(params, "api_key", "")); v != "" {
		cfg.APIKey = v
	}
	if v := strings.TrimSpace(strParam(params, "model", "")); v != "" {
		cfg.Model = v
	}
	if v := intParam(params, "votes", 0); v > 0 {
		cfg.Votes = v
	}
	if v := intParam(params, "timeout_seconds", 0); v > 0 {
		cfg.TimeoutSeconds = v
	}

	if cfg.Protocol != ProtocolOpenAI && cfg.Protocol != ProtocolAnthropic {
		return cfg, &Error{Kind: ErrInvalid, Message: "VLM protocol 必须是 openai 或 anthropic"}
	}
	if cfg.APIBase == "" || cfg.Model == "" {
		return cfg, &Error{Kind: ErrInvalid, Message: "未配置 VLM 预设或 API 地址与模型名，请先在「VLM 预设」页面配置或在步骤参数中填写"}
	}
	if cfg.Votes < 1 {
		cfg.Votes = 1
	}
	if cfg.Votes > 5 {
		cfg.Votes = 5
	}
	if cfg.TimeoutSeconds < 5 {
		cfg.TimeoutSeconds = 5
	}
	if cfg.TimeoutSeconds > 600 {
		cfg.TimeoutSeconds = 600
	}
	return cfg, nil
}
