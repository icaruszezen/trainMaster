package labeltaxonomy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

var (
	colorPattern = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)
	validHotkeys = func() map[string]bool {
		m := make(map[string]bool, len(ValidHotkeys))
		for _, k := range ValidHotkeys {
			m[k] = true
		}
		return m
	}()
)

func isControlChar(r rune) bool { return r < 0x20 || r == 0x7f }

func hasControlChar(s string) bool {
	return strings.ContainsFunc(s, isControlChar)
}

func hasInvalidMultilineControlChar(s string) bool {
	return strings.ContainsFunc(s, func(r rune) bool {
		return r != '\n' && r != '\r' && r != '\t' && isControlChar(r)
	})
}

// NormalizeTaxonomyName trims and validates a taxonomy name.
func NormalizeTaxonomyName(raw string) (string, error) {
	name := strings.TrimSpace(raw)
	switch {
	case name == "":
		return "", &Error{Kind: ErrInvalid, Message: "标签体系名称不能为空"}
	case !utf8.ValidString(name):
		return "", &Error{Kind: ErrInvalid, Message: "标签体系名称包含无效字符"}
	case utf8.RuneCountInString(name) > MaxTaxonomyNameRune:
		return "", newError(ErrInvalid, "标签体系名称不能超过 %d 个字符", MaxTaxonomyNameRune)
	case hasControlChar(name):
		return "", &Error{Kind: ErrInvalid, Message: "标签体系名称不能包含换行、制表符等控制字符"}
	}
	return name, nil
}

// NormalizeTaxonomyDescription trims and validates a taxonomy description.
func NormalizeTaxonomyDescription(raw string) (string, error) {
	d := strings.TrimSpace(raw)
	if !utf8.ValidString(d) || hasInvalidMultilineControlChar(d) {
		return "", &Error{Kind: ErrInvalid, Message: "描述包含无效字符"}
	}
	if utf8.RuneCountInString(d) > MaxTaxDescRune {
		return "", newError(ErrInvalid, "描述不能超过 %d 个字符", MaxTaxDescRune)
	}
	return d, nil
}

// NormalizeNodeKind validates node kind ("group" or "class").
func NormalizeNodeKind(raw string) (string, error) {
	k := strings.TrimSpace(raw)
	if k == "" {
		return KindClass, nil
	}
	if k != KindGroup && k != KindClass {
		return "", &Error{Kind: ErrInvalid, Message: "节点类型无效，仅支持 group（分组目录）或 class（可标注类别）"}
	}
	return k, nil
}

// NormalizeNodeName validates a group or class node name.
func NormalizeNodeName(kind, raw string) (string, error) {
	name := strings.TrimSpace(raw)
	if kind == KindGroup {
		switch {
		case name == "":
			return "", &Error{Kind: ErrInvalid, Message: "分组名称不能为空"}
		case !utf8.ValidString(name):
			return "", &Error{Kind: ErrInvalid, Message: "分组名称包含无效字符"}
		case utf8.RuneCountInString(name) > MaxGroupNameRune:
			return "", newError(ErrInvalid, "分组名称不能超过 %d 个字符", MaxGroupNameRune)
		case hasControlChar(name):
			return "", &Error{Kind: ErrInvalid, Message: "分组名称不能包含换行、制表符等控制字符"}
		}
		return name, nil
	}
	if problem := dataset.ClassNameProblem(name); problem != "" {
		return "", newError(ErrInvalid, "类别%s", problem)
	}
	return name, nil
}

// NormalizeDisplayName trims and validates an optional human-friendly display name.
func NormalizeDisplayName(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", nil
	}
	if !utf8.ValidString(s) || hasControlChar(s) {
		return "", &Error{Kind: ErrInvalid, Message: "显示名称不能包含换行、制表符等控制字符"}
	}
	if utf8.RuneCountInString(s) > MaxDisplayNameRune {
		return "", newError(ErrInvalid, "显示名称不能超过 %d 个字符", MaxDisplayNameRune)
	}
	return s, nil
}

// NormalizeColor validates "" or "#rrggbb" (returned lowercase).
func NormalizeColor(raw string) (string, error) {
	c := strings.TrimSpace(raw)
	if c == "" {
		return "", nil
	}
	if !colorPattern.MatchString(c) {
		return "", newError(ErrInvalid, "颜色“%s”必须是 #rrggbb 格式", c)
	}
	return strings.ToLower(c), nil
}

// NormalizeHotkey validates "" or one of the 20 supported hotkey slots.
func NormalizeHotkey(raw string) (string, error) {
	k := strings.TrimSpace(raw)
	if k == "" {
		return "", nil
	}
	// Normalize case for "shift+1" -> "Shift+1".
	if strings.HasPrefix(strings.ToLower(k), "shift+") {
		k = "Shift+" + k[len("shift+"):]
	}
	if !validHotkeys[k] {
		return "", newError(ErrInvalid, "快捷键“%s”无效，仅支持数字键 1–9、0 或 Shift+1–9、Shift+0", raw)
	}
	return k, nil
}

// NormalizeAliases cleans and validates a node's aliases list.
func NormalizeAliases(raw []string, canonicalName string) ([]string, error) {
	if len(raw) == 0 {
		return []string{}, nil
	}
	if len(raw) > MaxAliasesPerNode {
		return nil, newError(ErrInvalid, "单个类别的别名数量不能超过 %d 个", MaxAliasesPerNode)
	}
	out := make([]string, 0, len(raw))
	seen := make(map[string]bool, len(raw))
	for _, a := range raw {
		alias := strings.TrimSpace(a)
		if alias == "" {
			continue
		}
		if problem := dataset.ClassNameProblem(alias); problem != "" {
			return nil, newError(ErrInvalid, "别名“%s”无效：%s", alias, problem)
		}
		if alias == canonicalName {
			return nil, newError(ErrInvalid, "别名“%s”不能与自身规范名相同", alias)
		}
		if seen[alias] {
			continue
		}
		seen[alias] = true
		out = append(out, alias)
	}
	return out, nil
}

// NormalizeLongText validates description or distinguishing tips.
func NormalizeLongText(raw, field string, maxRunes int) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", nil
	}
	if !utf8.ValidString(s) || hasInvalidMultilineControlChar(s) {
		return "", newError(ErrInvalid, "%s包含无效字符", field)
	}
	if utf8.RuneCountInString(s) > maxRunes {
		return "", newError(ErrInvalid, "%s不能超过 %d 个字符", field, maxRunes)
	}
	return s, nil
}

// normalizedNode is an internal validated node prior to persistence.
type normalizedNode struct {
	key                string
	parentKey          string
	existingID         *int64
	kind               string
	name               string
	displayName        string
	color              string
	hotkey             string
	aliases            []string
	description        string
	distinguishingTips string
	archived           bool
	sortOrder          int
}

// normalizeAndValidateTree validates an entire tree of ReplaceNodeInput items
// and returns them ordered in canonical parent-before-child DFS order with
// normalized sibling sort_order values (0, 1, 2...).
func normalizeAndValidateTree(raw []ReplaceNodeInput) ([]normalizedNode, error) {
	if len(raw) > MaxNodes {
		return nil, newError(ErrInvalid, "单套标签体系最多包含 %d 个节点", MaxNodes)
	}
	if len(raw) == 0 {
		return []normalizedNode{}, nil
	}

	nodes := make([]normalizedNode, len(raw))
	byKey := make(map[string]int, len(raw))
	classNames := make(map[string]bool, len(raw))
	hotkeys := make(map[string]string, len(raw))

	for i, in := range raw {
		kind, err := NormalizeNodeKind(in.Kind)
		if err != nil {
			return nil, err
		}
		name, err := NormalizeNodeName(kind, in.Name)
		if err != nil {
			return nil, err
		}
		displayName, err := NormalizeDisplayName(in.DisplayName)
		if err != nil {
			return nil, err
		}
		color, err := NormalizeColor(in.Color)
		if err != nil {
			return nil, err
		}
		desc, err := NormalizeLongText(in.Description, "缺陷定义", MaxDescriptionRune)
		if err != nil {
			return nil, err
		}
		tips, err := NormalizeLongText(in.DistinguishingTips, "判定要点", MaxTipsRune)
		if err != nil {
			return nil, err
		}

		var hotkey string
		var aliases []string
		if kind == KindClass {
			hotkey, err = NormalizeHotkey(in.Hotkey)
			if err != nil {
				return nil, err
			}
			aliases, err = NormalizeAliases(in.Aliases, name)
			if err != nil {
				return nil, err
			}
			if classNames[name] {
				return nil, newError(ErrInvalid, "类别规范名“%s”重复", name)
			}
			classNames[name] = true
			if hotkey != "" {
				if owner, taken := hotkeys[hotkey]; taken {
					return nil, newError(ErrInvalid, "快捷键“%s”冲突：同时分配给了“%s”和“%s”", hotkey, owner, name)
				}
				hotkeys[hotkey] = name
			}
		} else {
			if strings.TrimSpace(in.Hotkey) != "" {
				return nil, newError(ErrInvalid, "分组目录“%s”不能配置快捷键", name)
			}
			if len(in.Aliases) > 0 {
				for _, a := range in.Aliases {
					if strings.TrimSpace(a) != "" {
						return nil, newError(ErrInvalid, "分组目录“%s”不能配置别名", name)
					}
				}
			}
			aliases = []string{}
		}

		key := strings.TrimSpace(in.Key)
		if key == "" {
			if in.ID != nil && *in.ID > 0 {
				key = "id:" + strconv.FormatInt(*in.ID, 10)
			} else {
				key = "idx:" + strconv.Itoa(i)
			}
		}
		if _, dup := byKey[key]; dup {
			return nil, newError(ErrInvalid, "节点标识“%s”重复", key)
		}
		byKey[key] = i

		parentKey := strings.TrimSpace(in.ParentKey)
		if parentKey == "" && in.ParentID != nil && *in.ParentID > 0 {
			parentKey = "id:" + strconv.FormatInt(*in.ParentID, 10)
		}

		nodes[i] = normalizedNode{
			key:                key,
			parentKey:          parentKey,
			existingID:         in.ID,
			kind:               kind,
			name:               name,
			displayName:        displayName,
			color:              color,
			hotkey:             hotkey,
			aliases:            aliases,
			description:        desc,
			distinguishingTips: tips,
			archived:           in.Archived,
			sortOrder:          in.SortOrder,
		}
	}

	// Second pass: check alias collisions against all class canonical names and
	// across all nodes, and validate parent references.
	aliasOwner := make(map[string]string)
	siblingGroups := make(map[string]map[string]bool) // parentKey -> group name
	children := make(map[string][]int)

	for i := range nodes {
		n := &nodes[i]
		if n.parentKey != "" {
			if n.parentKey == n.key {
				return nil, newError(ErrInvalid, "节点“%s”不能将自身设为父节点", n.name)
			}
			if _, ok := byKey[n.parentKey]; !ok {
				return nil, newError(ErrInvalid, "节点“%s”引用的父节点不存在", n.name)
			}
		}
		if n.kind == KindGroup {
			if siblingGroups[n.parentKey] == nil {
				siblingGroups[n.parentKey] = map[string]bool{}
			}
			if siblingGroups[n.parentKey][n.name] {
				return nil, newError(ErrInvalid, "同一层级下已存在同名分组“%s”", n.name)
			}
			siblingGroups[n.parentKey][n.name] = true
		} else {
			for _, alias := range n.aliases {
				if classNames[alias] {
					return nil, newError(ErrInvalid, "类别“%s”的别名“%s”与体系内已有类别规范名冲突", n.name, alias)
				}
				if owner, taken := aliasOwner[alias]; taken {
					return nil, newError(ErrInvalid, "别名“%s”冲突：同时出现在“%s”和“%s”中", alias, owner, n.name)
				}
				aliasOwner[alias] = n.name
			}
		}
		children[n.parentKey] = append(children[n.parentKey], i)
	}

	// Sort children of each parent by (sortOrder, original index) for stability.
	for pk, list := range children {
		slices.SortStableFunc(list, func(a, b int) int {
			if nodes[a].sortOrder != nodes[b].sortOrder {
				if nodes[a].sortOrder < nodes[b].sortOrder {
					return -1
				}
				return 1
			}
			return a - b
		})
		children[pk] = list
	}

	// Traverse DFS from roots to verify acyclicity (every node reachable) and
	// enforce MaxDepth.
	ordered := make([]normalizedNode, 0, len(nodes))
	visited := make([]bool, len(nodes))

	var walk func(parentKey string, depth int) error
	walk = func(parentKey string, depth int) error {
		for siblingPos, idx := range children[parentKey] {
			if visited[idx] {
				return newError(ErrInvalid, "节点层级存在循环引用")
			}
			if depth > MaxDepth {
				return newError(ErrInvalid, "节点“%s”超过最大层级深度限制（最多 %d 级）", nodes[idx].name, MaxDepth)
			}
			visited[idx] = true
			n := nodes[idx]
			n.sortOrder = siblingPos
			ordered = append(ordered, n)
			if err := walk(n.key, depth+1); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk("", 1); err != nil {
		return nil, err
	}
	if len(ordered) != len(nodes) {
		return nil, &Error{Kind: ErrInvalid, Message: "节点层级存在循环引用"}
	}
	return ordered, nil
}

// flattenExportNodes converts nested ExportNode items into flat ReplaceNodeInput
// entries preserving hierarchy and order.
func flattenExportNodes(items []ExportNode) ([]ReplaceNodeInput, error) {
	out := make([]ReplaceNodeInput, 0, len(items))
	counter := 0
	var walk func(list []ExportNode, parentKey string, depth int) error
	walk = func(list []ExportNode, parentKey string, depth int) error {
		if depth > MaxDepth {
			return newError(ErrInvalid, "导入的标签树超过最大层级深度限制（最多 %d 级）", MaxDepth)
		}
		for i, item := range list {
			counter++
			if counter > MaxNodes {
				return newError(ErrInvalid, "单套标签体系最多包含 %d 个节点", MaxNodes)
			}
			key := "exp:" + strconv.Itoa(counter)
			out = append(out, ReplaceNodeInput{
				Key:                key,
				ParentKey:          parentKey,
				Kind:               item.Kind,
				Name:               item.Name,
				DisplayName:        item.DisplayName,
				Color:              item.Color,
				Hotkey:             item.Hotkey,
				Aliases:            item.Aliases,
				Description:        item.Description,
				DistinguishingTips: item.DistinguishingTips,
				Archived:           item.Archived,
				SortOrder:          i,
			})
			if len(item.Children) > 0 {
				if err := walk(item.Children, key, depth+1); err != nil {
					return err
				}
			}
		}
		return nil
	}
	if err := walk(items, "", 1); err != nil {
		return nil, err
	}
	return out, nil
}

// orderAndAnnotateNodes sorts raw database rows into DFS tree order and
// populates Depth (1..MaxDepth) and GroupPath (ancestor labels).
func orderAndAnnotateNodes(raw []Node) []Node {
	if len(raw) == 0 {
		return []Node{}
	}
	byID := make(map[int64]Node, len(raw))
	children := make(map[int64][]int64, len(raw))
	for _, n := range raw {
		if n.Aliases == nil {
			n.Aliases = []string{}
		}
		byID[n.ID] = n
	}
	var roots []int64
	for _, n := range raw {
		if n.ParentID != nil {
			if _, ok := byID[*n.ParentID]; ok {
				children[*n.ParentID] = append(children[*n.ParentID], n.ID)
				continue
			}
		}
		roots = append(roots, n.ID)
	}
	sortIDs := func(ids []int64) {
		slices.SortFunc(ids, func(a, b int64) int {
			na, nb := byID[a], byID[b]
			if na.SortOrder != nb.SortOrder {
				if na.SortOrder < nb.SortOrder {
					return -1
				}
				return 1
			}
			if na.ID < nb.ID {
				return -1
			}
			if na.ID > nb.ID {
				return 1
			}
			return 0
		})
	}
	sortIDs(roots)
	for pid := range children {
		sortIDs(children[pid])
	}

	out := make([]Node, 0, len(raw))
	visited := make(map[int64]bool, len(raw))
	var walk func(ids []int64, depth int, path []string)
	walk = func(ids []int64, depth int, path []string) {
		for _, id := range ids {
			if visited[id] {
				continue
			}
			visited[id] = true
			n := byID[id]
			n.Depth = depth
			n.GroupPath = slices.Clone(path)
			if n.GroupPath == nil {
				n.GroupPath = []string{}
			}
			out = append(out, n)
			if kids := children[id]; len(kids) > 0 {
				label := n.Name
				if n.DisplayName != "" {
					label = n.DisplayName
				}
				nextPath := append(slices.Clone(path), label)
				walk(kids, depth+1, nextPath)
			}
		}
	}
	walk(roots, 1, []string{})
	return out
}

// buildExportTree builds nested ExportNode items from DFS-ordered Nodes.
func buildExportTree(nodes []Node) []ExportNode {
	if len(nodes) == 0 {
		return []ExportNode{}
	}
	children := make(map[int64][]Node)
	var roots []Node
	byID := make(map[int64]bool, len(nodes))
	for _, n := range nodes {
		byID[n.ID] = true
	}
	for _, n := range nodes {
		if n.ParentID != nil && byID[*n.ParentID] {
			children[*n.ParentID] = append(children[*n.ParentID], n)
		} else {
			roots = append(roots, n)
		}
	}
	var convert func(list []Node) []ExportNode
	convert = func(list []Node) []ExportNode {
		out := make([]ExportNode, 0, len(list))
		for _, n := range list {
			item := ExportNode{
				Kind:               n.Kind,
				Name:               n.Name,
				DisplayName:        n.DisplayName,
				Color:              n.Color,
				Hotkey:             n.Hotkey,
				Aliases:            n.Aliases,
				Description:        n.Description,
				DistinguishingTips: n.DistinguishingTips,
				Archived:           n.Archived,
			}
			if len(item.Aliases) == 0 {
				item.Aliases = nil
			}
			if kids := children[n.ID]; len(kids) > 0 {
				item.Children = convert(kids)
			}
			out = append(out, item)
		}
		return out
	}
	return convert(roots)
}

// computeTaxonomyVersion hashes taxonomy metadata + ordered nodes for
// optimistic concurrency checks (base_version).
func computeTaxonomyVersion(t Taxonomy, orderedNodes []Node) string {
	type nodeSnap struct {
		ID                 int64    `json:"id"`
		ParentID           *int64   `json:"parent_id"`
		Kind               string   `json:"kind"`
		Name               string   `json:"name"`
		DisplayName        string   `json:"display_name"`
		Color              string   `json:"color"`
		Hotkey             string   `json:"hotkey"`
		Aliases            []string `json:"aliases"`
		Description        string   `json:"description"`
		DistinguishingTips string   `json:"distinguishing_tips"`
		Archived           bool     `json:"archived"`
		SortOrder          int      `json:"sort_order"`
	}
	type snap struct {
		Name        string     `json:"name"`
		Description string     `json:"description"`
		StrictMode  bool       `json:"strict_mode"`
		Nodes       []nodeSnap `json:"nodes"`
	}
	ns := make([]nodeSnap, len(orderedNodes))
	for i, n := range orderedNodes {
		aliases := n.Aliases
		if aliases == nil {
			aliases = []string{}
		}
		ns[i] = nodeSnap{
			ID:                 n.ID,
			ParentID:           n.ParentID,
			Kind:               n.Kind,
			Name:               n.Name,
			DisplayName:        n.DisplayName,
			Color:              n.Color,
			Hotkey:             n.Hotkey,
			Aliases:            aliases,
			Description:        n.Description,
			DistinguishingTips: n.DistinguishingTips,
			Archived:           n.Archived,
			SortOrder:          n.SortOrder,
		}
	}
	data, _ := json.Marshal(snap{
		Name:        t.Name,
		Description: t.Description,
		StrictMode:  t.StrictMode,
		Nodes:       ns,
	})
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:16])
}

// ParseClassesTxt parses newline-delimited class names (LabelImg / YOLO classes.txt).
func ParseClassesTxt(text string) ([]string, error) {
	text = strings.TrimPrefix(text, "\uFEFF")
	rawLines := strings.Split(strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n"), "\n")
	names := make([]string, 0, len(rawLines))
	seen := make(map[string]bool)
	for _, line := range rawLines {
		name := strings.TrimSpace(line)
		if name == "" {
			continue
		}
		if problem := dataset.ClassNameProblem(name); problem != "" {
			return nil, newError(ErrInvalid, "类别“%s”无效：%s", name, problem)
		}
		if !seen[name] {
			seen[name] = true
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return nil, &Error{Kind: ErrInvalid, Message: "未解析到任何有效类别名称"}
	}
	if len(names) > MaxNodes {
		return nil, newError(ErrInvalid, "单次导入的类别数量不能超过 %d 个", MaxNodes)
	}
	return names, nil
}
