package pipeline

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
)

const maxPrelabelCompiledSteps = 24

// NormalizeGraph returns a defensive copy of g with initialized slices/maps and
// default handles/outputs populated where omitted.
func NormalizeGraph(g Graph) Graph {
	out := Graph{
		Version: g.Version,
		Nodes:   make([]Node, 0, len(g.Nodes)),
		Edges:   make([]Edge, 0, len(g.Edges)),
	}
	if out.Version <= 0 {
		out.Version = 1
	}

	nodeTypeByID := make(map[string]string, len(g.Nodes))
	for _, n := range g.Nodes {
		id := strings.TrimSpace(n.ID)
		nodeType := strings.TrimSpace(n.Type)
		spec, hasSpec := FindNodeSpec(nodeType)

		title := strings.TrimSpace(n.Title)
		if title == "" && hasSpec {
			title = spec.ShortName
		}

		inputs := make(map[string]InputBinding, len(n.Inputs))
		for rawKey, b := range n.Inputs {
			k := strings.TrimSpace(rawKey)
			if k == "" {
				continue
			}
			srcNode := strings.TrimSpace(b.SourceNodeID)
			srcOut := strings.TrimSpace(b.SourceOutput)
			mode := strings.TrimSpace(b.Mode)
			if mode == "" {
				if srcNode != "" && srcOut != "" {
					mode = BindRef
				} else if b.StaticValue != nil {
					mode = BindStatic
				} else {
					mode = BindNone
				}
			}
			inputs[k] = InputBinding{
				Mode:         mode,
				SourceNodeID: srcNode,
				SourceOutput: srcOut,
				StaticValue:  b.StaticValue,
			}
		}

		params := make(map[string]any, len(n.Params))
		if hasSpec {
			for k, v := range spec.DefaultParams {
				params[k] = deepCopyAny(v)
			}
		}
		for k, v := range n.Params {
			params[k] = deepCopyAny(v)
		}

		outputs := make([]NodeOutputField, 0, len(n.Outputs))
		for _, o := range n.Outputs {
			outputs = append(outputs, NodeOutputField{
				Key:         strings.TrimSpace(o.Key),
				Label:       strings.TrimSpace(o.Label),
				Type:        strings.TrimSpace(o.Type),
				Enabled:     o.Enabled,
				Builtin:     o.Builtin,
				Required:    o.Required,
				Description: strings.TrimSpace(o.Description),
			})
		}
		if len(outputs) == 0 && hasSpec && nodeType != NodeEnd {
			for _, ps := range spec.Outputs {
				outputs = append(outputs, NodeOutputField{
					Key:         ps.Key,
					Label:       ps.Label,
					Type:        ps.Type,
					Enabled:     ps.DefaultEnabled,
					Builtin:     true,
					Required:    ps.Required,
					Description: ps.Description,
				})
			}
		}

		binding := n.Binding
		binding.Mode = strings.TrimSpace(binding.Mode)
		if binding.Mode == "" {
			binding.Mode = "auto"
		}
		binding.Device = strings.TrimSpace(binding.Device)
		binding.WarehouseModelName = strings.TrimSpace(binding.WarehouseModelName)
		binding.WarehouseModelTask = strings.TrimSpace(binding.WarehouseModelTask)

		nodeTypeByID[id] = nodeType
		out.Nodes = append(out.Nodes, Node{
			ID:          id,
			Type:        nodeType,
			Title:       title,
			Description: strings.TrimSpace(n.Description),
			Position:    n.Position,
			Inputs:      inputs,
			Outputs:     outputs,
			Params:      params,
			Binding:     binding,
		})
	}

	for i, e := range g.Edges {
		src := strings.TrimSpace(e.Source)
		dst := strings.TrimSpace(e.Target)
		sh := strings.TrimSpace(e.SourceHandle)
		if sh == "" {
			if nodeTypeByID[src] == NodeIfElse {
				sh = HandleTrue
			} else {
				sh = HandleOut
			}
		}
		th := strings.TrimSpace(e.TargetHandle)
		if th == "" {
			th = HandleIn
		}
		eid := strings.TrimSpace(e.ID)
		if eid == "" {
			eid = fmt.Sprintf("edge_%d_%s_%s", i+1, src, dst)
		}
		out.Edges = append(out.Edges, Edge{
			ID:           eid,
			Source:       src,
			SourceHandle: sh,
			Target:       dst,
			TargetHandle: th,
		})
	}

	return out
}

// ValidateGraph validates structural DAG rules, typed variable references,
// node-specific parameters, and computes prelabel compatibility.
func ValidateGraph(raw Graph) ValidationResult {
	g := NormalizeGraph(raw)
	res := ValidationResult{
		Errors:           []ValidationIssue{},
		Warnings:         []ValidationIssue{},
		TopologicalOrder: []string{},
		Prelabel: PrelabelCompilation{
			Reasons: []string{},
			Steps:   []prelabel.PipelineStep{},
		},
	}

	addErr := func(code, nodeID, edgeID, portKey, msg string) {
		res.Errors = append(res.Errors, ValidationIssue{
			Severity: "error",
			Code:     code,
			NodeID:   nodeID,
			EdgeID:   edgeID,
			PortKey:  portKey,
			Message:  msg,
		})
	}
	addWarn := func(code, nodeID, edgeID, portKey, msg string) {
		res.Warnings = append(res.Warnings, ValidationIssue{
			Severity: "warning",
			Code:     code,
			NodeID:   nodeID,
			EdgeID:   edgeID,
			PortKey:  portKey,
			Message:  msg,
		})
	}

	nodeMap := make(map[string]Node, len(g.Nodes))
	nodeOutputs := make(map[string]map[string]NodeOutputField, len(g.Nodes))
	var startNodes []Node
	var endNodes []Node

	for _, n := range g.Nodes {
		if n.ID == "" {
			addErr("empty_node_id", "", "", "", "存在缺少 ID 的节点")
			continue
		}
		if _, dup := nodeMap[n.ID]; dup {
			addErr("duplicate_node_id", n.ID, "", "", fmt.Sprintf("存在重复的节点 ID：%s", n.ID))
			continue
		}
		if _, ok := FindNodeSpec(n.Type); !ok {
			addErr("unknown_node_type", n.ID, "", "", fmt.Sprintf("节点「%s」使用了未知类型：%s", n.Title, n.Type))
		}
		nodeMap[n.ID] = n
		if n.Type == NodeStart {
			startNodes = append(startNodes, n)
		}
		if n.Type == NodeEnd {
			endNodes = append(endNodes, n)
		}

		// Index outputs and validate keys/types.
		outByKey := make(map[string]NodeOutputField, len(n.Outputs))
		for _, o := range n.Outputs {
			if o.Key == "" {
				addErr("empty_output_key", n.ID, "", "", fmt.Sprintf("节点「%s」存在未命名的输出字段", n.Title))
				continue
			}
			if _, dup := outByKey[o.Key]; dup {
				addErr("duplicate_output_key", n.ID, "", o.Key, fmt.Sprintf("节点「%s」的输出字段名重复：%s", n.Title, o.Key))
				continue
			}
			if !ValidPortType(o.Type) {
				addErr("invalid_port_type", n.ID, "", o.Key, fmt.Sprintf("节点「%s」的输出字段 %s 数据类型无效：%s", n.Title, o.Key, o.Type))
			}
			outByKey[o.Key] = o
		}
		nodeOutputs[n.ID] = outByKey

		if n.Type == NodeStart {
			imgOut, ok := outByKey["image"]
			if !ok || !imgOut.Enabled {
				addErr("start_missing_image", n.ID, "", "image", "开始节点必须启用「目标图片 (image)」输入槽位")
			} else if imgOut.Type != PortImage {
				addErr("start_invalid_image_type", n.ID, "", "image", "开始节点的「目标图片 (image)」槽位类型必须为图片 (image)")
			}
		}
	}

	if len(startNodes) == 0 {
		addErr("missing_start", "", "", "", "流水线必须包含 1 个「开始（输入）」节点")
	} else if len(startNodes) > 1 {
		for _, sn := range startNodes[1:] {
			addErr("multiple_starts", sn.ID, "", "", "流水线只能包含 1 个「开始（输入）」节点")
		}
	}
	if len(endNodes) == 0 {
		addErr("missing_end", "", "", "", "流水线至少需要包含 1 个「结束（输出）」节点")
	}

	// Build adjacency lists and validate edges.
	outEdges := make(map[string][]Edge, len(g.Nodes))
	inEdges := make(map[string][]Edge, len(g.Nodes))
	seenEdge := make(map[string]bool, len(g.Edges))

	for _, e := range g.Edges {
		srcNode, srcOK := nodeMap[e.Source]
		dstNode, dstOK := nodeMap[e.Target]
		if !srcOK || !dstOK {
			addErr("dangling_edge", "", e.ID, "", "存在指向不存在节点的无效连线")
			continue
		}
		if e.Source == e.Target {
			addErr("self_loop", e.Source, e.ID, "", fmt.Sprintf("节点「%s」不能连接到自身", srcNode.Title))
			continue
		}
		if srcNode.Type == NodeEnd {
			addErr("end_outgoing_edge", srcNode.ID, e.ID, "", fmt.Sprintf("结束节点「%s」不能再连接下游节点", srcNode.Title))
			continue
		}
		if dstNode.Type == NodeStart {
			addErr("start_incoming_edge", dstNode.ID, e.ID, "", fmt.Sprintf("开始节点「%s」不能作为下游连线目标", dstNode.Title))
			continue
		}
		handleInvalid := false
		if srcNode.Type == NodeIfElse {
			if e.SourceHandle != HandleTrue && e.SourceHandle != HandleFalse {
				addErr("invalid_branch_handle", srcNode.ID, e.ID, "", fmt.Sprintf("条件分支节点「%s」的连线出口必须是 IF 或 ELSE", srcNode.Title))
				handleInvalid = true
			}
		} else if e.SourceHandle != HandleOut {
			addErr("invalid_source_handle", srcNode.ID, e.ID, "", fmt.Sprintf("节点「%s」的连线出口标识无效：%s", srcNode.Title, e.SourceHandle))
			handleInvalid = true
		}
		if e.TargetHandle != HandleIn {
			addErr("invalid_target_handle", dstNode.ID, e.ID, "", fmt.Sprintf("节点「%s」的连线入口标识无效：%s", dstNode.Title, e.TargetHandle))
			handleInvalid = true
		}
		if handleInvalid {
			continue
		}
		sig := e.Source + "|" + e.SourceHandle + "->" + e.Target + "|" + e.TargetHandle
		if seenEdge[sig] {
			addWarn("duplicate_edge", e.Source, e.ID, "", fmt.Sprintf("节点「%s」到「%s」存在重复连线", srcNode.Title, dstNode.Title))
			continue
		}
		seenEdge[sig] = true
		outEdges[e.Source] = append(outEdges[e.Source], e)
		inEdges[e.Target] = append(inEdges[e.Target], e)
	}

	// Topological sort (Kahn) + cycle detection.
	inDegree := make(map[string]int, len(nodeMap))
	for id := range nodeMap {
		inDegree[id] = len(inEdges[id])
	}
	ready := make([]string, 0, len(nodeMap))
	for id, deg := range inDegree {
		if deg == 0 {
			ready = append(ready, id)
		}
	}
	sortNodeIDsByPosition(ready, nodeMap)

	topo := make([]string, 0, len(nodeMap))
	for len(ready) > 0 {
		cur := ready[0]
		ready = ready[1:]
		topo = append(topo, cur)
		for _, e := range outEdges[cur] {
			inDegree[e.Target]--
			if inDegree[e.Target] == 0 {
				ready = append(ready, e.Target)
				sortNodeIDsByPosition(ready, nodeMap)
			}
		}
	}

	hasCycle := len(topo) != len(nodeMap)
	if hasCycle {
		cyclicIDs := make([]string, 0)
		for id, deg := range inDegree {
			if deg > 0 {
				cyclicIDs = append(cyclicIDs, id)
			}
		}
		sortNodeIDsByPosition(cyclicIDs, nodeMap)
		for _, id := range cyclicIDs {
			n := nodeMap[id]
			addErr("cycle_detected", id, "", "", fmt.Sprintf("流水线存在循环依赖（涉及节点「%s」），请移除回环连线", n.Title))
		}
	} else {
		res.TopologicalOrder = topo
	}

	// Compute strict upstream ancestors per node (only exact when acyclic, still best-effort via BFS).
	ancestors := make(map[string]map[string]bool, len(nodeMap))
	for id := range nodeMap {
		anc := map[string]bool{}
		queue := []string{id}
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			for _, e := range inEdges[cur] {
				if !anc[e.Source] {
					anc[e.Source] = true
					queue = append(queue, e.Source)
				}
			}
		}
		ancestors[id] = anc
	}

	// Compute reachability from start and reachability to any end.
	reachableFromStart := map[string]bool{}
	if len(startNodes) > 0 {
		q := []string{startNodes[0].ID}
		reachableFromStart[startNodes[0].ID] = true
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			for _, e := range outEdges[cur] {
				if !reachableFromStart[e.Target] {
					reachableFromStart[e.Target] = true
					q = append(q, e.Target)
				}
			}
		}
	}

	canReachEnd := map[string]bool{}
	if len(endNodes) > 0 {
		q := make([]string, 0, len(endNodes))
		for _, en := range endNodes {
			canReachEnd[en.ID] = true
			q = append(q, en.ID)
		}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			for _, e := range inEdges[cur] {
				if !canReachEnd[e.Source] {
					canReachEnd[e.Source] = true
					q = append(q, e.Source)
				}
			}
		}
	}

	// Helper to validate a single input binding on node n.
	// Returns the resolved upstream output field when a ref binding resolves cleanly.
	validateRef := func(n Node, portKey, expectedType string, b InputBinding, required bool, slotLabel string) (NodeOutputField, bool) {
		switch b.Mode {
		case BindNone, "":
			if required {
				addErr("missing_required_input", n.ID, "", portKey, fmt.Sprintf("节点「%s」缺少必填输入「%s」的来源绑定", n.Title, slotLabel))
			}
			return NodeOutputField{}, false
		case BindStatic:
			if n.Type == NodeEnd || (expectedType != "" && !IsPrimitivePortType(expectedType)) {
				addErr("static_not_supported", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」不支持静态值，请绑定上游输出变量", n.Title, slotLabel))
				return NodeOutputField{}, false
			}
			if required && isEmptyStatic(b.StaticValue) {
				addErr("empty_static_input", n.ID, "", portKey, fmt.Sprintf("节点「%s」的必填输入「%s」静态值为空", n.Title, slotLabel))
			}
			return NodeOutputField{}, false
		case BindRef:
			if b.SourceNodeID == "" || b.SourceOutput == "" {
				if required || b.SourceNodeID != "" || b.SourceOutput != "" {
					addErr("incomplete_input_binding", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」未完整指定上游节点与输出字段", n.Title, slotLabel))
				}
				return NodeOutputField{}, false
			}
			srcNode, ok := nodeMap[b.SourceNodeID]
			if !ok {
				addErr("missing_source_node", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」引用了不存在的节点 %s", n.Title, slotLabel, b.SourceNodeID))
				return NodeOutputField{}, false
			}
			if !ancestors[n.ID][b.SourceNodeID] {
				addErr("non_upstream_reference", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」引用了「%s」，但两者之间尚未建立上游连线路径", n.Title, slotLabel, srcNode.Title))
				return NodeOutputField{}, false
			}
			srcOut, ok := nodeOutputs[b.SourceNodeID][b.SourceOutput]
			if !ok {
				addErr("missing_source_output", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」引用了「%s」不存在的输出字段 %s", n.Title, slotLabel, srcNode.Title, b.SourceOutput))
				return NodeOutputField{}, false
			}
			if !srcOut.Enabled {
				addErr("disabled_source_output", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」引用的「%s.%s」已关闭，请先在上游节点启用该输出", n.Title, slotLabel, srcNode.Title, srcOut.Label))
				return NodeOutputField{}, false
			}
			if expectedType != "" && !ArePortTypesCompatible(srcOut.Type, expectedType) {
				addErr("type_mismatch", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」期望类型 %s，但「%s.%s」类型为 %s", n.Title, slotLabel, expectedType, srcNode.Title, srcOut.Label, srcOut.Type))
				return NodeOutputField{}, false
			}
			return srcOut, true
		default:
			addErr("invalid_binding_mode", n.ID, "", portKey, fmt.Sprintf("节点「%s」的输入「%s」绑定模式无效：%s", n.Title, slotLabel, b.Mode))
			return NodeOutputField{}, false
		}
	}

	// Validate per-node reachability, inputs, and specialized rules.
	seenValidated := make(map[string]bool, len(nodeMap))
	for _, n := range g.Nodes {
		if n.ID == "" || seenValidated[n.ID] {
			continue
		}
		seenValidated[n.ID] = true

		spec, hasSpec := FindNodeSpec(n.Type)
		if !hasSpec {
			continue
		}

		if n.Type != NodeStart && len(startNodes) > 0 && !reachableFromStart[n.ID] {
			addWarn("unreachable_node", n.ID, "", "", fmt.Sprintf("节点「%s」尚未从「开始」节点连入，不会参与执行", n.Title))
		}
		if n.Type != NodeEnd && len(endNodes) > 0 && !canReachEnd[n.ID] {
			addWarn("dead_end_node", n.ID, "", "", fmt.Sprintf("节点「%s」尚未连接到任何「结束」节点", n.Title))
		}

		if spec.IsLocalModel && n.Binding.Mode == "node" && n.Binding.Device != "" {
			if _, ok := NormalizeDeviceSpecifier(n.Binding.Device); !ok {
				addErr("invalid_device", n.ID, "", "", fmt.Sprintf("节点「%s」指定的运行设备格式无效：%s（请使用 cuda:0、cuda:1 或 cpu）", n.Title, n.Binding.Device))
			}
		}

		switch n.Type {
		case NodeStart:
			if len(outEdges[n.ID]) == 0 {
				addWarn("start_unconnected", n.ID, "", "", "「开始」节点尚未连接下游节点")
			}

		case NodeEnd:
			enabledCount := 0
			for _, o := range n.Outputs {
				if o.Key == "" || !o.Enabled {
					continue
				}
				enabledCount++
				b, exists := n.Inputs[o.Key]
				if !exists {
					b = InputBinding{Mode: BindNone}
				}
				label := o.Label
				if label == "" {
					label = o.Key
				}
				validateRef(n, o.Key, o.Type, b, true, label)
			}
			if enabledCount == 0 {
				addWarn("end_no_outputs", n.ID, "", "", fmt.Sprintf("结束节点「%s」尚未配置已启用的输出字段", n.Title))
			}

		case NodeResultMerge:
			keys := make([]string, 0, len(n.Inputs))
			for k := range n.Inputs {
				if strings.HasPrefix(k, spec.MultiInputPrefix) {
					keys = append(keys, k)
				}
			}
			slices.SortFunc(keys, func(a, b string) int {
				return compareMultiInputKeys(a, b, spec.MultiInputPrefix)
			})
			boundCount := 0
			boundKeys := make([]string, 0, len(keys))
			for idx, k := range keys {
				b := n.Inputs[k]
				if b.Mode == BindRef && b.SourceNodeID != "" && b.SourceOutput != "" {
					boundCount++
					boundKeys = append(boundKeys, k)
				}
				validateRef(n, k, spec.MultiInputType, b, false, fmt.Sprintf("检测框路 %d", idx+1))
			}
			if boundCount < spec.MinMultiInputs {
				addErr("merge_too_few_inputs", n.ID, "", "boxes_1", fmt.Sprintf("多路结果合并节点「%s」至少需要绑定 %d 路检测框输入（当前 %d 路）", n.Title, spec.MinMultiInputs, boundCount))
			}
			strat := strings.ToLower(strings.TrimSpace(stringParam(n.Params, "strategy", "mask_union")))
			switch strat {
			case "mask_union", "mask_intersection", "union", "intersection", "nms", "wbf", "concat", "prefer_consensus", "triage_merge":
			default:
				addErr("merge_invalid_strategy", n.ID, "", "", fmt.Sprintf("多路结果合并节点「%s」的融合策略无效：%s", n.Title, strat))
			}
			if len(boundKeys) > 0 {
				enabledFlags := prelabel.ParseEnabledMergeBranches(n.Params, len(keys))
				anyActive := false
				for idx, k := range keys {
					b := n.Inputs[k]
					if b.Mode == BindRef && b.SourceNodeID != "" && b.SourceOutput != "" {
						if idx < len(enabledFlags) && enabledFlags[idx] {
							anyActive = true
							break
						}
					}
				}
				if !anyActive {
					addErr("merge_all_disabled", n.ID, "", "boxes_1", fmt.Sprintf("多路结果合并节点「%s」至少需要启用 1 路输入分支", n.Title))
				}
			}

		case NodeIfElse:
			if rawLogic, ok := n.Params["logical_operator"]; ok && rawLogic != nil {
				logic := strings.ToLower(strings.TrimSpace(fmt.Sprint(rawLogic)))
				if logic != "" && logic != "and" && logic != "or" {
					addErr("ifelse_invalid_logic", n.ID, "", "", fmt.Sprintf("条件分支节点「%s」的逻辑组合方式无效：%s（仅支持 and / or）", n.Title, logic))
				}
			}
			conds := extractConditions(n.Params)
			if len(conds) == 0 {
				addErr("ifelse_no_conditions", n.ID, "", "", fmt.Sprintf("条件分支节点「%s」至少需要配置 1 条判断条件", n.Title))
			}
			for idx, c := range conds {
				opValid := ValidConditionOperator(c.Operator)
				if !opValid {
					addErr("ifelse_invalid_operator", n.ID, "", "", fmt.Sprintf("条件分支节点「%s」第 %d 条规则运算符无效：%s", n.Title, idx+1, c.Operator))
				}
				srcOut, resolved := validateRef(n, fmt.Sprintf("cond_%d", idx+1), "", InputBinding{
					Mode:         BindRef,
					SourceNodeID: c.SourceNodeID,
					SourceOutput: c.SourceOutput,
				}, true, fmt.Sprintf("条件 %d 判断变量", idx+1))
				if opValid {
					valStr := strings.TrimSpace(string(c.Value))
					if IsNumericConditionOperator(c.Operator) {
						if resolved && srcOut.Type != PortNumber {
							addErr("ifelse_type_mismatch", n.ID, "", fmt.Sprintf("cond_%d", idx+1), fmt.Sprintf("条件分支节点「%s」第 %d 条规则的数值比较运算符仅适用于数值类型变量", n.Title, idx+1))
						}
						if valStr == "" {
							addErr("ifelse_invalid_value", n.ID, "", fmt.Sprintf("cond_%d", idx+1), fmt.Sprintf("条件分支节点「%s」第 %d 条规则缺少数值比较目标", n.Title, idx+1))
						} else if f, err := strconv.ParseFloat(valStr, 64); err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
							addErr("ifelse_invalid_value", n.ID, "", fmt.Sprintf("cond_%d", idx+1), fmt.Sprintf("条件分支节点「%s」第 %d 条规则比较值「%s」不是有效数字", n.Title, idx+1, valStr))
						}
					} else if IsBooleanConditionOperator(c.Operator) {
						if resolved && srcOut.Type != PortBoolean {
							addErr("ifelse_type_mismatch", n.ID, "", fmt.Sprintf("cond_%d", idx+1), fmt.Sprintf("条件分支节点「%s」第 %d 条规则的布尔运算符仅适用于布尔值类型变量", n.Title, idx+1))
						}
					} else if ConditionOperatorNeedsValue(c.Operator) && valStr == "" {
						addErr("ifelse_empty_value", n.ID, "", fmt.Sprintf("cond_%d", idx+1), fmt.Sprintf("条件分支节点「%s」第 %d 条规则缺少比较值", n.Title, idx+1))
					}
				}
			}
			hasTrue, hasFalse := false, false
			for _, e := range outEdges[n.ID] {
				if e.SourceHandle == HandleTrue {
					hasTrue = true
				}
				if e.SourceHandle == HandleFalse {
					hasFalse = true
				}
			}
			if !hasTrue && !hasFalse {
				addWarn("ifelse_unconnected", n.ID, "", "", fmt.Sprintf("条件分支节点「%s」尚未连接 IF 或 ELSE 下游分支", n.Title))
			} else if !hasTrue || !hasFalse {
				addWarn("ifelse_single_branch", n.ID, "", "", fmt.Sprintf("条件分支节点「%s」仅连接了单侧分支，建议补全 IF 与 ELSE 去向", n.Title))
			}

		default:
			for _, inp := range spec.Inputs {
				b, exists := n.Inputs[inp.Key]
				if !exists {
					b = InputBinding{Mode: BindNone}
				}
				req := inp.Required
				if (n.Type == NodeDINOv2 || n.Type == NodeDINOv3 || n.Type == NodeAnomalib) && inp.Key == "ok_samples" {
					req = prelabel.StepRequiresOKSamples(n.Type, n.Params)
				}
				if n.Type == NodeSAM3 && inp.Key == "boxes" {
					pm := strings.ToLower(strings.TrimSpace(stringParam(n.Params, "prompt_mode", "box")))
					ptsB := n.Inputs["points"]
					hasPts := ptsB.Mode == BindRef && ptsB.SourceNodeID != "" && ptsB.SourceOutput != ""
					req = prelabel.StepRequiresInputBoxes(NodeSAM3, n.Params) && !(pm == "point" && hasPts)
				}
				if n.Type == NodeSAM2 && inp.Key == "boxes" {
					ptsB := n.Inputs["points"]
					hasPts := ptsB.Mode == BindRef && ptsB.SourceNodeID != "" && ptsB.SourceOutput != ""
					req = !hasPts
				}
				if n.Type == NodeYOLOE26 && inp.Key == "boxes" {
					req = prelabel.StepRequiresInputBoxes(NodeYOLOE26, n.Params)
				}
				validateRef(n, inp.Key, inp.Type, b, req, inp.Label)
			}
			if n.Type == NodeOpenCV {
				if strings.TrimSpace(stringParam(n.Params, "code", "")) == "" {
					addErr("opencv_empty_code", n.ID, "", "", fmt.Sprintf("OpenCV 节点「%s」的 Python 代码不能为空", n.Title))
				}
				if ts, okTS := floatParam(n.Params, "timeout_seconds"); okTS && (ts < 1 || ts > 120) {
					addErr("invalid_param_range", n.ID, "", "", fmt.Sprintf("OpenCV 节点「%s」的单图超时时间 (%.0f 秒) 需在 1–120 秒之间", n.Title, ts))
				}
				if n.Binding.Mode == "service" {
					addErr("opencv_service_not_supported", n.ID, "", "", fmt.Sprintf("OpenCV 节点「%s」不支持绑定常驻模型服务，请使用自动调度或指定算力节点", n.Title))
				}
			}
			if n.Type == NodeBoxFilter {
				minScore, okMin := floatParam(n.Params, "min_score")
				maxScore, okMax := floatParam(n.Params, "max_score")
				if okMin && okMax && minScore > maxScore {
					addErr("invalid_param_range", n.ID, "", "", fmt.Sprintf("检测框后处理节点「%s」的最低置信度 (%.2f) 不能大于最高置信度 (%.2f)", n.Title, minScore, maxScore))
				}
				minFrac, okMinF := floatParam(n.Params, "min_box_frac")
				maxFrac, okMaxF := floatParam(n.Params, "max_box_frac")
				if okMinF && okMaxF && minFrac > 0 && maxFrac > 0 && minFrac > maxFrac {
					addErr("invalid_param_range", n.ID, "", "", fmt.Sprintf("检测框后处理节点「%s」的最小尺寸占比 (%.4f) 不能大于最大尺寸占比 (%.4f)", n.Title, minFrac, maxFrac))
				}
			}
		}
	}

	res.Valid = len(res.Errors) == 0
	res.Prelabel = compilePrelabel(g, nodeMap, nodeOutputs, outEdges, inEdges, res.TopologicalOrder, reachableFromStart, canReachEnd, res.Valid)
	res.PrelabelCompatible = res.Prelabel.Compatible
	return res
}

type flexString string

func (f *flexString) UnmarshalJSON(data []byte) error {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" || trimmed == "null" {
		*f = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = flexString(s)
		return nil
	}
	var num json.Number
	if err := json.Unmarshal(data, &num); err == nil {
		*f = flexString(num.String())
		return nil
	}
	var b bool
	if err := json.Unmarshal(data, &b); err == nil {
		*f = flexString(strconv.FormatBool(b))
		return nil
	}
	*f = flexString(trimmed)
	return nil
}

type conditionRule struct {
	ID           string     `json:"id"`
	SourceNodeID string     `json:"source_node_id"`
	SourceOutput string     `json:"source_output"`
	Operator     string     `json:"operator"`
	Value        flexString `json:"value"`
}

func extractConditions(params map[string]any) []conditionRule {
	raw, ok := params["conditions"]
	if !ok || raw == nil {
		return nil
	}
	b, err := json.Marshal(raw)
	if err != nil {
		return nil
	}
	var out []conditionRule
	if err := json.Unmarshal(b, &out); err != nil {
		return nil
	}
	for i := range out {
		out[i].SourceNodeID = strings.TrimSpace(out[i].SourceNodeID)
		out[i].SourceOutput = strings.TrimSpace(out[i].SourceOutput)
		out[i].Operator = strings.TrimSpace(out[i].Operator)
	}
	return out
}

func compareMultiInputKeys(a, b, prefix string) int {
	na, errA := strconv.Atoi(strings.TrimPrefix(a, prefix))
	nb, errB := strconv.Atoi(strings.TrimPrefix(b, prefix))
	if errA == nil && errB == nil && na != nb {
		return cmp.Compare(na, nb)
	}
	return cmp.Compare(a, b)
}

func stringParam(params map[string]any, key, def string) string {
	if params == nil {
		return def
	}
	v, ok := params[key]
	if !ok || v == nil {
		return def
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprintf("%v", v)
}

func floatParam(params map[string]any, key string) (float64, bool) {
	v, ok := params[key]
	if !ok || v == nil {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, !math.IsNaN(n) && !math.IsInf(n, 0)
	case float32:
		f := float64(n)
		return f, !math.IsNaN(f) && !math.IsInf(f, 0)
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
	default:
		return 0, false
	}
}

func compilePrelabel(
	g Graph,
	nodeMap map[string]Node,
	nodeOutputs map[string]map[string]NodeOutputField,
	outEdges map[string][]Edge,
	inEdges map[string][]Edge,
	topo []string,
	reachableFromStart map[string]bool,
	canReachEnd map[string]bool,
	graphValid bool,
) PrelabelCompilation {
	comp := PrelabelCompilation{
		Compatible: false,
		Reasons:    []string{},
		Steps:      []prelabel.PipelineStep{},
	}
	if !graphValid {
		comp.Reasons = append(comp.Reasons, "画布存在未解决的结构或输入绑定错误")
		return comp
	}

	var startNode *Node
	var endNode *Node
	endCount := 0
	var nonPrelabelTypes []string

	for i := range g.Nodes {
		n := &g.Nodes[i]
		switch n.Type {
		case NodeStart:
			startNode = n
		case NodeEnd:
			endCount++
			endNode = n
		default:
			spec, ok := FindNodeSpec(n.Type)
			if !ok || (!spec.IsPrelabelModel && n.Type != NodeBoxFilter && n.Type != NodeResultMerge && n.Type != NodeIfElse) {
				if !slices.Contains(nonPrelabelTypes, spec.ShortName) && spec.ShortName != "" {
					nonPrelabelTypes = append(nonPrelabelTypes, spec.ShortName)
				}
			}
		}
	}

	if len(nonPrelabelTypes) > 0 {
		comp.Reasons = append(comp.Reasons, fmt.Sprintf("包含非预标注扩展节点（%s），当前智能预标注批量引擎仅支持内置 AI 模型、YOLO 仓库模型、工况分组、OpenCV Python、条件分流、框后处理与多路结果合并节点", strings.Join(nonPrelabelTypes, "、")))
	}
	if endCount != 1 || endNode == nil {
		comp.Reasons = append(comp.Reasons, fmt.Sprintf("包含 %d 个结束节点（智能预标注批量任务仅支持单终点汇总交付）", endCount))
	}
	if startNode == nil {
		comp.Reasons = append(comp.Reasons, "缺少开始节点")
		return comp
	}
	if endNode != nil && len(inEdges[endNode.ID]) != 1 {
		comp.Reasons = append(comp.Reasons, "多路并行分支需先经「多路结果合并 (result_merge)」汇聚后再连向唯一「结束」节点")
	}

	// Ensure every node is reachable from Start and can reach End (no detached islands or dead branches).
	for _, n := range g.Nodes {
		if n.Type != NodeStart && !reachableFromStart[n.ID] {
			comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」未从「开始」节点连入，存在游离节点", n.Title))
			break
		}
		if n.Type != NodeEnd && !canReachEnd[n.ID] {
			comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」未连向「结束」节点，存在死分支", n.Title))
			break
		}
	}

	// Collect executable nodes in topological order (excluding Start and End).
	chain := make([]Node, 0, len(topo))
	for _, id := range topo {
		n, ok := nodeMap[id]
		if !ok || n.Type == NodeStart || n.Type == NodeEnd {
			continue
		}
		chain = append(chain, n)
	}

	if len(chain) == 0 {
		comp.Reasons = append(comp.Reasons, "请至少在开始与结束节点之间放置 1 个 AI 模型节点")
	}
	if len(chain) > maxPrelabelCompiledSteps {
		comp.Reasons = append(comp.Reasons, fmt.Sprintf("模型步骤超过预标注单任务上限（最多 %d 步）", maxPrelabelCompiledSteps))
	}

	if len(comp.Reasons) > 0 {
		return comp
	}

	// Verify the final node in topological order is the unique predecessor of End so final boxes flow cleanly.
	if endNode != nil && len(inEdges[endNode.ID]) == 1 {
		endPredID := inEdges[endNode.ID][0].Source
		if chain[len(chain)-1].ID != endPredID {
			// Reorder only if endPredID is in chain — topological sort guarantees all its ancestors precede it,
			// so moving endPredID to the tail is safe only if it has no other outgoing edges except to End.
			if len(outEdges[endPredID]) == 1 && outEdges[endPredID][0].Target == endNode.ID {
				reordered := make([]Node, 0, len(chain))
				var tailNode Node
				for _, cn := range chain {
					if cn.ID == endPredID {
						tailNode = cn
						continue
					}
					reordered = append(reordered, cn)
				}
				chain = append(reordered, tailNode)
			}
		}
	}

	// Compute whether graph contains any parallel fan-out / fan-in or conditional routing.
	isDAG := false
	for _, n := range chain {
		if len(outEdges[n.ID]) > 1 || len(inEdges[n.ID]) > 1 || n.Type == NodeResultMerge || n.Type == NodeIfElse {
			isDAG = true
			break
		}
	}

	// Build step index map & compile typed DAG references into PipelineStep list.
	chainIdxByID := make(map[string]int, len(chain))
	for i, n := range chain {
		chainIdxByID[n.ID] = i
	}

	// Precompute branch reachability for every if_else node so downstream steps on an
	// exclusive true/false branch receive exact RouteGuards while convergence nodes do not.
	type ifBranchReach struct {
		stepIdx    int
		trueReach  map[string]bool
		falseReach map[string]bool
	}
	reachFromHandle := func(ifNodeID, handle string) map[string]bool {
		seen := map[string]bool{}
		q := []string{}
		for _, e := range outEdges[ifNodeID] {
			if e.SourceHandle == handle && !seen[e.Target] {
				seen[e.Target] = true
				q = append(q, e.Target)
			}
		}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			for _, e := range outEdges[cur] {
				if !seen[e.Target] {
					seen[e.Target] = true
					q = append(q, e.Target)
				}
			}
		}
		return seen
	}
	var ifReaches []ifBranchReach
	for idx, n := range chain {
		if n.Type == NodeIfElse {
			ifReaches = append(ifReaches, ifBranchReach{
				stepIdx:    idx,
				trueReach:  reachFromHandle(n.ID, HandleTrue),
				falseReach: reachFromHandle(n.ID, HandleFalse),
			})
		}
	}

	// Resolve image passthrough through DomainGroup nodes back to Start or upstream OpenCV.
	var resolveImageSource func(nodeID string, maxIdx int, depth int) (*int, bool)
	resolveImageSource = func(nodeID string, maxIdx int, depth int) (*int, bool) {
		if depth > len(chain)+2 {
			return nil, false
		}
		if nodeID == startNode.ID {
			return nil, true
		}
		srcIdx, inChain := chainIdxByID[nodeID]
		if !inChain || srcIdx >= maxIdx {
			return nil, false
		}
		srcNode := chain[srcIdx]
		if srcNode.Type == NodeOpenCV {
			idxCopy := srcIdx
			return &idxCopy, true
		}
		if srcNode.Type == NodeDomainGroup {
			if upImg, ok := srcNode.Inputs["image"]; ok && upImg.Mode == BindRef && upImg.SourceNodeID != "" {
				return resolveImageSource(upImg.SourceNodeID, srcIdx, depth+1)
			}
			return nil, true
		}
		return nil, false
	}

	// Helper: check if srcID is a strict topological ancestor of dstID.
	isAncestor := func(srcID, dstID string) bool {
		seen := map[string]bool{dstID: true}
		q := []string{dstID}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			for _, e := range inEdges[cur] {
				if e.Source == srcID {
					return true
				}
				if !seen[e.Source] {
					seen[e.Source] = true
					q = append(q, e.Source)
				}
			}
		}
		return false
	}

	steps := make([]prelabel.PipelineStep, 0, len(chain))
	for i, n := range chain {
		spec, _ := FindNodeSpec(n.Type)
		params := make(map[string]any, len(n.Params))
		for k, v := range n.Params {
			params[k] = deepCopyAny(v)
		}
		if n.Type == NodeVLM {
			if n.Binding.Mode == "vlm_preset" && n.Binding.VLMPresetID != nil && *n.Binding.VLMPresetID > 0 {
				params["preset_id"] = *n.Binding.VLMPresetID
			} else {
				delete(params, "preset_id")
			}
		}
		if n.Type == NodeYOLO {
			if n.Binding.WarehouseModelID != nil && *n.Binding.WarehouseModelID > 0 {
				params["model_id"] = *n.Binding.WarehouseModelID
			}
		}
		if n.Type == NodeIfElse {
			rawConds := extractConditions(n.Params)
			compiled := make([]prelabel.CompiledCondition, 0, len(rawConds))
			for _, rc := range rawConds {
				srcIdx, ok := chainIdxByID[rc.SourceNodeID]
				if !ok || srcIdx >= i {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("条件分支节点「%s」引用的判断来源节点 %s 不在当前执行链上游", n.Title, rc.SourceNodeID))
					continue
				}
				compiled = append(compiled, prelabel.CompiledCondition{
					SourceStepIndex: srcIdx,
					SourceOutput:    rc.SourceOutput,
					Operator:        rc.Operator,
					Value:           string(rc.Value),
				})
			}
			params["compiled_conditions"] = compiled
		}
		if n.Type == NodeOpenCV {
			if pB, ok := n.Inputs["prompt"]; ok && pB.Mode == BindStatic && pB.StaticValue != nil {
				params["prompt"] = fmt.Sprint(pB.StaticValue)
			}
		}

		// Verify image input references Start's original image, an upstream OpenCV node's output image,
		// or a passthrough DomainGroup node.
		var imageSourceStep *int
		if imgB, ok := n.Inputs["image"]; ok && imgB.Mode == BindRef && imgB.SourceNodeID != "" {
			if imgB.SourceNodeID != startNode.ID {
				if imgB.SourceOutput != "image" {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」的目标图片输入仅支持绑定「开始」原图、工况分组透传图或上游 OpenCV 节点的「处理后图片 (image)」输出", n.Title))
				} else if resolved, okImg := resolveImageSource(imgB.SourceNodeID, i, 0); okImg {
					imageSourceStep = resolved
				} else {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」的目标图片输入仅支持绑定「开始」原图、工况分组透传图或上游 OpenCV 节点的「处理后图片 (image)」输出", n.Title))
				}
			}
		}

		// Verify ok_samples input references Start's OK samples OR an upstream OpenCV node's ok_samples output.
		var okSourceStep *int
		if okB, ok := n.Inputs["ok_samples"]; ok && okB.Mode == BindRef && okB.SourceNodeID != "" {
			if okB.SourceNodeID == startNode.ID {
				if n.Type == NodeOpenCV {
					comp.NeedsOKSamples = true
				}
			} else if srcIdx, inChain := chainIdxByID[okB.SourceNodeID]; inChain && srcIdx < i && chain[srcIdx].Type == NodeOpenCV && okB.SourceOutput == "ok_samples" {
				idxCopy := srcIdx
				okSourceStep = &idxCopy
				steps[srcIdx].ProcessOKSamples = true
				comp.NeedsOKSamples = true
			} else {
				comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」的 OK 正样本输入仅支持绑定「开始」节点或上游 OpenCV 节点的「预处理 OK 图集 (ok_samples)」输出", n.Title))
			}
		}
		if n.Type == NodeOpenCV {
			if okRefB, ok := n.Inputs["ok_reference"]; ok && okRefB.Mode == BindRef && okRefB.SourceNodeID == startNode.ID {
				comp.NeedsOKSamples = true
			}
		}

		// Resolve boxes source step (supports DAG multi-branch references).
		var boxesSourceStep *int
		if b, ok := n.Inputs["boxes"]; ok && b.Mode == BindRef && b.SourceNodeID != "" {
			if b.SourceNodeID == startNode.ID {
				onlyOpenCVBefore := true
				for prev := 0; prev < i; prev++ {
					if chain[prev].Type != NodeOpenCV {
						onlyOpenCVBefore = false
						break
					}
				}
				if i == 0 || onlyOpenCVBefore {
					if srcOut, ok := nodeOutputs[startNode.ID][b.SourceOutput]; ok && srcOut.Type == PortBoxes {
						comp.NeedsInputBoxes = true
						comp.SuggestedBoxSrc = prelabel.BoxSourceDatasetBase
					}
				} else {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」在非首步直接引用「开始」已有候选框，请改用上游检测或汇总节点的输出框", n.Title))
				}
			} else if srcIdx, inChain := chainIdxByID[b.SourceNodeID]; inChain && srcIdx < i {
				if isDAG || srcIdx != i-1 {
					idxCopy := srcIdx
					boxesSourceStep = &idxCopy
				}
			}
		}

		// Resolve masks source step.
		var masksSourceStep *int
		if m, ok := n.Inputs["masks"]; ok && m.Mode == BindRef && m.SourceNodeID != "" {
			if srcIdx, inChain := chainIdxByID[m.SourceNodeID]; inChain && srcIdx < i {
				idxCopy := srcIdx
				masksSourceStep = &idxCopy
			}
		}

		// Resolve heatmap source step.
		var heatmapSourceStep *int
		if hm, ok := n.Inputs["heatmap"]; ok && hm.Mode == BindRef && hm.SourceNodeID != "" {
			if srcIdx, inChain := chainIdxByID[hm.SourceNodeID]; inChain && srcIdx < i {
				idxCopy := srcIdx
				heatmapSourceStep = &idxCopy
			}
		}

		// Resolve points source step.
		var pointsSourceStep *int
		if p, ok := n.Inputs["points"]; ok && p.Mode == BindRef && p.SourceNodeID != "" {
			if p.SourceNodeID == startNode.ID {
				comp.Reasons = append(comp.Reasons, fmt.Sprintf("节点「%s」绑定了开始节点的外部点位输入，预标注引擎暂不支持从开始节点导入外部点位", n.Title))
			} else if srcIdx, inChain := chainIdxByID[p.SourceNodeID]; inChain && srcIdx < i {
				if isDAG || srcIdx != i-1 {
					idxCopy := srcIdx
					pointsSourceStep = &idxCopy
				}
				if n.Type == NodeSAM2 {
					params["use_points"] = true
				}
			}
		}

		// Resolve result_merge multi-branch inputs, labels, and normalized enabled_inputs map.
		var mergeSourceSteps []int
		var mergeSourceLabels []string
		if n.Type == NodeResultMerge {
			slotKeys := make([]string, 0, len(n.Inputs))
			for k := range n.Inputs {
				if strings.HasPrefix(k, spec.MultiInputPrefix) {
					slotKeys = append(slotKeys, k)
				}
			}
			slices.SortFunc(slotKeys, func(a, b string) int {
				return compareMultiInputKeys(a, b, spec.MultiInputPrefix)
			})
			origEnabled := prelabel.ParseEnabledMergeBranches(params, len(slotKeys))
			origLabels := map[string]string{}
			if rawLabels, ok := params["branch_labels"].(map[string]any); ok {
				for lk, lv := range rawLabels {
					if lv != nil {
						origLabels[lk] = strings.TrimSpace(fmt.Sprint(lv))
					}
				}
			} else if rawLabels, ok := params["branch_labels"].(map[string]string); ok {
				for lk, lv := range rawLabels {
					origLabels[lk] = strings.TrimSpace(lv)
				}
			}

			normEnabled := map[string]bool{}
			normLabels := map[string]string{}
			for slotIdx, k := range slotKeys {
				b := n.Inputs[k]
				if b.Mode != BindRef || b.SourceNodeID == "" || b.SourceOutput == "" {
					continue
				}
				if b.SourceNodeID == startNode.ID {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("多路结果合并节点「%s」的输入「%s」暂不支持直接引用「开始」节点", n.Title, k))
					continue
				}
				srcIdx, inChain := chainIdxByID[b.SourceNodeID]
				if !inChain || srcIdx >= i {
					comp.Reasons = append(comp.Reasons, fmt.Sprintf("多路结果合并节点「%s」的输入「%s」未指向有效上游步骤", n.Title, k))
					continue
				}
				branchNum := len(mergeSourceSteps) + 1
				normKey := fmt.Sprintf("boxes_%d", branchNum)
				en := true
				if slotIdx < len(origEnabled) {
					en = origEnabled[slotIdx]
				}
				normEnabled[normKey] = en
				lbl := origLabels[k]
				if lbl == "" {
					lbl = chain[srcIdx].Title
				}
				normLabels[normKey] = lbl
				mergeSourceSteps = append(mergeSourceSteps, srcIdx)
				mergeSourceLabels = append(mergeSourceLabels, lbl)
			}
			params["enabled_inputs"] = normEnabled
			params["branch_labels"] = normLabels

			strat := strings.ToLower(strings.TrimSpace(stringParam(params, "strategy", "mask_union")))
			if strat == "mask_union" || strat == "mask_intersection" || strat == "union" || strat == "intersection" {
				// Attach nearest upstream heatmap-producing ancestor so pixel-mask merge preserves heat_stats.
				// Box-only merges (nms/wbf/concat/prefer_consensus/triage_merge) never consume raw heatmaps
				// and must NOT pin an anomaly branch when the user disables it via enabled_inputs.
				for prev := i - 1; prev >= 0; prev-- {
					pm := chain[prev].Type
					emitsHM := (pm != NodeOpenCV && prelabel.ModelProducesHeatmaps(pm)) ||
						(pm == NodeOpenCV && nodeOutputs[chain[prev].ID]["heatmap"].Enabled)
					if emitsHM && isAncestor(chain[prev].ID, n.ID) {
						idxCopy := prev
						heatmapSourceStep = &idxCopy
						break
					}
				}
				comp.ProducesMasks = true
			}
		}

		if prelabel.StepRequiresOKSamples(n.Type, params) {
			comp.NeedsOKSamples = true
		}
		if n.Type == NodeOpenCV {
			if outHm, ok := nodeOutputs[n.ID]["heatmap"]; ok && outHm.Enabled {
				comp.ProducesHeatmaps = true
			}
			if outMask, ok := nodeOutputs[n.ID]["masks"]; ok && outMask.Enabled {
				comp.ProducesMasks = true
			}
		} else if n.Type != NodeResultMerge {
			if prelabel.ModelProducesHeatmaps(n.Type) {
				comp.ProducesHeatmaps = true
			}
			if prelabel.ModelProducesMasks(n.Type) {
				comp.ProducesMasks = true
			}
		}
		if n.Type == NodeVLM {
			comp.UsesVLM = true
		}
		if i == 0 && prelabel.StepRequiresInputBoxes(n.Type, params) {
			comp.NeedsInputBoxes = true
			comp.SuggestedBoxSrc = prelabel.BoxSourceDatasetBase
		}

		var routeGuards []prelabel.RouteGuard
		for _, ir := range ifReaches {
			if ir.stepIdx >= i {
				continue
			}
			inT := ir.trueReach[n.ID]
			inF := ir.falseReach[n.ID]
			if inT && !inF {
				routeGuards = append(routeGuards, prelabel.RouteGuard{IfStepIndex: ir.stepIdx, Branch: HandleTrue})
			} else if inF && !inT {
				routeGuards = append(routeGuards, prelabel.RouteGuard{IfStepIndex: ir.stepIdx, Branch: HandleFalse})
			}
		}

		step := prelabel.PipelineStep{
			StepIndex:           i,
			NodeKey:             n.ID,
			Title:               n.Title,
			Model:               n.Type,
			Params:              params,
			ImageSourceStep:     imageSourceStep,
			OKSamplesSourceStep: okSourceStep,
			BoxesSourceStep:     boxesSourceStep,
			MasksSourceStep:     masksSourceStep,
			HeatmapSourceStep:   heatmapSourceStep,
			PointsSourceStep:    pointsSourceStep,
			MergeSourceSteps:    mergeSourceSteps,
			MergeSourceLabels:   mergeSourceLabels,
			RouteGuards:         routeGuards,
		}
		if spec.IsLocalModel {
			switch n.Binding.Mode {
			case "service":
				if n.Type != NodeOpenCV && n.Type != NodeYOLO && n.Type != NodeDomainGroup && n.Binding.ServiceID != nil && *n.Binding.ServiceID > 0 {
					sid := *n.Binding.ServiceID
					step.ServiceID = &sid
				}
			case "node", "warehouse_model":
				if n.Binding.NodeID != nil && *n.Binding.NodeID > 0 {
					nid := *n.Binding.NodeID
					step.NodeID = &nid
					if comp.DefaultTargetNode == nil {
						comp.DefaultTargetNode = &nid
					}
				}
				if n.Binding.Device != "" {
					if normDev, ok := NormalizeDeviceSpecifier(n.Binding.Device); ok && normDev != "" {
						step.Device = normDev
						if comp.DefaultDevice == "" {
							comp.DefaultDevice = normDev
						}
					}
				}
			}
		}
		steps = append(steps, step)
	}

	if len(comp.Reasons) > 0 {
		return comp
	}

	prelabel.ResolveDisabledDAGSteps(steps)
	comp.Compatible = true
	comp.Steps = steps
	return comp
}

// ExtractModelKeys returns the deduplicated list of model node types in execution order.
func ExtractModelKeys(g Graph, topo []string) []string {
	nodeMap := make(map[string]Node, len(g.Nodes))
	for _, n := range g.Nodes {
		nodeMap[n.ID] = n
	}
	order := topo
	if len(order) == 0 {
		order = make([]string, 0, len(g.Nodes))
		for _, n := range g.Nodes {
			order = append(order, n.ID)
		}
	}
	keys := make([]string, 0)
	for _, id := range order {
		n, ok := nodeMap[id]
		if !ok {
			continue
		}
		if n.Type == NodeStart || n.Type == NodeEnd {
			continue
		}
		if !slices.Contains(keys, n.Type) {
			keys = append(keys, n.Type)
		}
	}
	return keys
}

func sortNodeIDsByPosition(ids []string, nodeMap map[string]Node) {
	slices.SortFunc(ids, func(a, b string) int {
		na, nb := nodeMap[a], nodeMap[b]
		if c := cmp.Compare(na.Position.X, nb.Position.X); c != 0 {
			return c
		}
		if c := cmp.Compare(na.Position.Y, nb.Position.Y); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
}

func isEmptyStatic(v any) bool {
	if v == nil {
		return true
	}
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s) == ""
	}
	return false
}

func deepCopyAny(v any) any {
	if v == nil {
		return nil
	}
	b, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		return v
	}
	return out
}
