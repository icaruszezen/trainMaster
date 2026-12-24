package okpool

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"
	"unicode"
)

const defaultDomainName = "default"

// NormalizeDomainRule validates and normalizes a DomainRule.
func NormalizeDomainRule(in *DomainRule) (DomainRule, error) {
	if in == nil {
		return DomainRule{Mode: DomainModeLeafFolder, DefaultDomain: defaultDomainName}, nil
	}
	rule := DomainRule{
		Mode:          strings.ToLower(strings.TrimSpace(in.Mode)),
		Regex:         strings.TrimSpace(in.Regex),
		DefaultDomain: sanitizeDomainKey(in.DefaultDomain, defaultDomainName),
	}
	if rule.Mode == "" {
		rule.Mode = DomainModeLeafFolder
	}
	switch rule.Mode {
	case DomainModeLeafFolder, DomainModeManual, DomainModeFlat:
		rule.Regex = ""
	case DomainModeRegex:
		if rule.Regex == "" {
			return DomainRule{}, &Error{Kind: ErrInvalid, Message: "正则分域模式下必须填写正则表达式"}
		}
		if _, err := regexp.Compile(rule.Regex); err != nil {
			return DomainRule{}, newError(ErrInvalid, "分域正则表达式无效：%v", err)
		}
	default:
		return DomainRule{}, newError(ErrInvalid, "不支持的分域模式：%q（可选 leaf_folder / regex / manual / flat）", rule.Mode)
	}
	return rule, nil
}

func sanitizeDomainKey(raw, fallback string) string {
	// Strip ASCII/Unicode control characters (including NUL, CR, LF, TAB) before trimming.
	s := strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, raw)
	s = strings.TrimSpace(s)
	if s == "" {
		return fallback
	}
	// Avoid slashes inside a domain key.
	s = strings.ReplaceAll(s, "\\", "_")
	s = strings.ReplaceAll(s, "/", "_")
	// Truncate by rune count (never raw bytes) so multi-byte UTF-8 characters stay valid.
	if runes := []rune(s); len(runes) > 120 {
		s = strings.TrimSpace(string(runes[:120]))
	}
	if s == "" || s == "." || s == ".." {
		return fallback
	}
	return s
}

// escapeLikePattern escapes %, _, and \ for PostgreSQL LIKE/ILIKE queries using ESCAPE '\'.
func escapeLikePattern(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`)
	return r.Replace(s)
}

// ExtractDomainKey computes a domain key from an image's relative path according to rule and optional override.
func ExtractDomainKey(relPath string, rule DomainRule, override string) string {
	fallback := sanitizeDomainKey(rule.DefaultDomain, defaultDomainName)
	if ov := strings.TrimSpace(override); ov != "" {
		return sanitizeDomainKey(ov, fallback)
	}
	norm := strings.ReplaceAll(strings.TrimSpace(relPath), "\\", "/")
	norm = strings.TrimPrefix(norm, "/")
	switch rule.Mode {
	case DomainModeFlat, DomainModeManual:
		return fallback
	case DomainModeRegex:
		if rule.Regex != "" {
			if re, err := regexp.Compile(rule.Regex); err == nil {
				if m := re.FindStringSubmatch(norm); len(m) > 0 {
					if len(m) > 1 && strings.TrimSpace(m[1]) != "" {
						return sanitizeDomainKey(m[1], fallback)
					}
					if strings.TrimSpace(m[0]) != "" {
						return sanitizeDomainKey(m[0], fallback)
					}
				}
			}
		}
		return fallback
	default: // DomainModeLeafFolder
		dir := path.Dir(norm)
		if dir == "." || dir == "/" || dir == "" {
			return fallback
		}
		leaf := path.Base(dir)
		return sanitizeDomainKey(leaf, fallback)
	}
}

type manifestEntry struct {
	ImageID   int64
	DomainKey string
}

// ComputeManifestHash produces a deterministic SHA-256 fingerprint over sorted (image_id, domain_key) pairs.
func ComputeManifestHash(entries []manifestEntry) string {
	cp := slices.Clone(entries)
	slices.SortFunc(cp, func(a, b manifestEntry) int {
		if a.ImageID != b.ImageID {
			if a.ImageID < b.ImageID {
				return -1
			}
			return 1
		}
		return strings.Compare(a.DomainKey, b.DomainKey)
	})
	h := sha256.New()
	for _, e := range cp {
		fmt.Fprintf(h, "%d:%s\n", e.ImageID, e.DomainKey)
	}
	return hex.EncodeToString(h.Sum(nil))
}
