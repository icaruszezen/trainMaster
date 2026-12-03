package pipeline

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// PortTypeCatalog lists all supported port data types with labels and accent hues.
var PortTypeCatalog = []PortTypeMeta{
	{Type: PortImage, Label: "图片", Color: "sky"},
	{Type: PortImageList, Label: "图片集", Color: "cyan"},
	{Type: PortBoxes, Label: "检测框", Color: "amber"},
	{Type: PortMasks, Label: "像素掩码", Color: "fuchsia"},
	{Type: PortHeatmap, Label: "异常热图", Color: "orange"},
	{Type: PortPoints, Label: "目标点位", Color: "teal"},
	{Type: PortVerdict, Label: "审核结论", Color: "violet"},
	{Type: PortNumber, Label: "数值", Color: "emerald"},
	{Type: PortText, Label: "文本", Color: "slate"},
	{Type: PortBoolean, Label: "布尔值", Color: "rose"},
}

// NodeCatalog lists all 12 built-in node specifications for visual pipeline authoring.
var NodeCatalog = []NodeSpec{
	{
		Type:          NodeStart,
		Name:          "开始（流水线输入）",
		ShortName:     "开始",
		Category:      NodeCategoryIO,
		Description:   "定义整条流水线的外部输入参数，默认提供目标图片与常用视觉输入槽位，并支持自定义扩展输入变量。",
		AccentColor:   "emerald",
		Inputs:        []PortSpec{},
		OutputHandles: []string{HandleOut},
		Outputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, DefaultEnabled: true, Description: "待检测或待标注的主输入图像"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, DefaultEnabled: false, Description: "供 DINOv2 / Anomalib 建立正常记忆库的 OK 正样本"},
			{Key: "ok_reference", Label: "正常参考图", Type: PortImage, DefaultEnabled: false, Description: "供 VLM 三栏对比审核使用的单张正常品对照图"},
			{Key: "input_boxes", Label: "已有候选框", Type: PortBoxes, DefaultEnabled: false, Description: "来自数据集基础标注、审图版本或已有审图任务的初始检测框"},
			{Key: "prompt", Label: "文本提示词", Type: PortText, DefaultEnabled: false, Description: "可注入到检测或 VLM 节点的外部提示词 / 类别文本"},
		},
		DefaultParams: map[string]any{},
	},
	{
		Type:            NodeDINOv2,
		Name:            "DINOv2 特征记忆库",
		ShortName:       "DINOv2",
		Category:        NodeCategoryAI,
		Description:     "使用正常品 OK 正样本构建 ViT-S/14 patch 特征记忆库，计算异常热力图并提取候选缺陷框。",
		AccentColor:     "orange",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Required: true, Description: "用于构建正常品特征记忆库的 OK 图集"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, DefaultEnabled: true, Description: "按异常连通区域提取的候选缺陷框列表"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: true, Description: "像素级异常热力图叠加结果"},
			{Key: "max_score", Label: "最高异常分", Type: PortNumber, DefaultEnabled: true, Description: "整图最高 patch 异常得分 (0–1)"},
		},
		DefaultParams: map[string]any{
			"max_boxes":       3,
			"score_threshold": 0.45,
			"min_area":        120,
			"default_label":   "defect",
		},
	},
	{
		Type:            NodeAnomalib,
		Name:            "Anomalib 工业异常检测",
		ShortName:       "Anomalib",
		Category:        NodeCategoryAI,
		Description:     "工业级异常检测套件（PatchCore / AnomalyDINO / CFA），以 OK 样本建库并输出高精度热图与候选缺陷框。",
		AccentColor:     "amber",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Required: true, Description: "用于建立异常检测模板的 OK 正样本"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, DefaultEnabled: true, Description: "异常区域提取的候选缺陷框"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: true, Description: "像素级异常得分热力图"},
			{Key: "max_score", Label: "最高异常分", Type: PortNumber, DefaultEnabled: true, Description: "图像级异常得分"},
		},
		DefaultParams: map[string]any{
			"algorithm":       "patchcore",
			"max_boxes":       3,
			"score_threshold": 0.50,
			"min_area":        120,
			"default_label":   "defect",
		},
	},
	{
		Type:            NodeGroundingDINO,
		Name:            "GroundingDINO 开放词表检测",
		ShortName:       "GroundingDINO",
		Category:        NodeCategoryAI,
		Description:     "根据英文词表文本提示（如 defect . scratch . dent）进行零样本目标检测，无需 OK 正样本。",
		AccentColor:     "blue",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "prompt", Label: "动态词表提示", Type: PortText, Required: false, Description: "可选：覆盖节点内配置的静态 caption 提示词"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "检测框列表", Type: PortBoxes, DefaultEnabled: true, Description: "开放词表定位输出的目标框"},
		},
		DefaultParams: map[string]any{
			"caption":        "defect . scratch . dent . stain",
			"box_threshold":  0.30,
			"text_threshold": 0.25,
			"max_boxes":      20,
		},
	},
	{
		Type:                 NodeLocateAnything,
		Name:                 "LocateAnything-3B 视觉定位",
		ShortName:            "LocateAnything",
		Category:             NodeCategoryAI,
		Description:          "NVIDIA 视觉定位大模型，支持开放检测（detect）、短语指代定位（ground）与点位定位（point）。",
		AccentColor:          "cyan",
		IsPrelabelModel:      true,
		IsLocalModel:         true,
		CommercialRestricted: true,
		LicenseWarning:       "LocateAnything-3B 为非商用许可，仅限实验研究与技术验证。",
		OutputHandles:        []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待定位的目标图片"},
			{Key: "prompt", Label: "定位短语 / 类别", Type: PortText, Required: false, Description: "可选：覆盖短语或类别文本"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "定位框列表", Type: PortBoxes, DefaultEnabled: true, Description: "detect / ground 模式产出的边界框"},
			{Key: "points", Label: "目标点位", Type: PortPoints, DefaultEnabled: false, Description: "point 模式产出的目标坐标点列表"},
		},
		DefaultParams: map[string]any{
			"mode":       "detect",
			"categories": []string{"defect", "scratch", "dent"},
			"phrase":     "",
			"threshold":  0.30,
			"max_boxes":  30,
		},
	},
	{
		Type:                 NodeSAM3,
		Name:                 "SAM 3 像素级分割",
		ShortName:            "SAM 3",
		Category:             NodeCategoryAI,
		Description:          "基于上游检测框生成像素级掩码（PNG + COCO RLE），并可选以 Mask 外接矩形收紧目标框。",
		AccentColor:          "fuchsia",
		IsPrelabelModel:      true,
		IsLocalModel:         true,
		CommercialRestricted: true,
		LicenseWarning:       "SAM 3 遵循 SAM License（商用受限），请确保用于合规场景。",
		OutputHandles:        []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待分割的原图"},
			{Key: "boxes", Label: "上游检测框", Type: PortBoxes, Required: true, Description: "作为分割提示输入的目标框集合"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "精修检测框", Type: PortBoxes, DefaultEnabled: true, Description: "附带掩码信息及可选收紧后的目标框"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: true, Description: "每个框对应的 PNG + COCO RLE 掩码"},
			{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, DefaultEnabled: false, Description: "可视化掩码叠加渲染图"},
		},
		DefaultParams: map[string]any{
			"mask_mode":            "largest",
			"confidence_threshold": 0.50,
			"tighten_boxes":        true,
		},
	},
	{
		Type:            NodeVLM,
		Name:            "VLM 视觉大模型审核",
		ShortName:       "VLM 审核",
		Category:        NodeCategoryAI,
		Description:     "调用 OpenAI 兼容或 Anthropic 多模态大模型，结合正常参考图与多次投票判定真假缺陷、归类并给出文字依据。",
		AccentColor:     "violet",
		IsPrelabelModel: true,
		IsLocalModel:    false,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待审核的原始图片"},
			{Key: "boxes", Label: "待审核候选框", Type: PortBoxes, Required: false, Description: "上游模型产出的候选框；不绑定时可配合整图模式做 OK/NG 判定"},
			{Key: "ok_reference", Label: "正常参考图", Type: PortImage, Required: false, Description: "可选：用于三栏对比的正常品参考图"},
			{Key: "prompt", Label: "附加判定规则", Type: PortText, Required: false, Description: "可选：动态注入缺陷判定提示词"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "审核后检测框", Type: PortBoxes, DefaultEnabled: true, Description: "携带 VLM 归类标签、判定依据与误报过滤标记的检测框"},
			{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, DefaultEnabled: true, Description: "每个候选框的真假缺陷判定、置信度与一致性"},
			{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, DefaultEnabled: false, Description: "整图级别的缺陷结论与理由"},
		},
		DefaultParams: map[string]any{
			"votes":            2,
			"workers":          4,
			"hint":             "正常边缘应完整光滑；边缘缺口、裂纹、划痕、凹坑、明显污渍算缺陷，正常反光和均匀纹理不算缺陷。",
			"whole_image_mode": false,
			"drop_rejected":    true,
		},
	},
	{
		Type:            NodeYOLO,
		Name:            "YOLO 模型推理",
		ShortName:       "YOLO 模型",
		Category:        NodeCategoryRepo,
		Description:     "引用「模型仓库」中已训练或上传的 Ultralytics YOLO 权重（detect / segment / obb / pose / classify）进行高速推理。",
		AccentColor:     "indigo",
		IsPrelabelModel: false,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "送入 YOLO 模型推理的图像"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, DefaultEnabled: true, Description: "模型输出的带类别与置信度目标框"},
			{Key: "masks", Label: "分割掩码", Type: PortMasks, DefaultEnabled: false, Description: "segment 任务时产出的实例分割掩码"},
			{Key: "box_count", Label: "目标数量", Type: PortNumber, DefaultEnabled: true, Description: "当前图片检出的目标总数，可供条件分支使用"},
		},
		DefaultParams: map[string]any{
			"conf":    0.25,
			"iou":     0.45,
			"imgsz":   640,
			"max_det": 100,
		},
	},
	{
		Type:          NodeBoxFilter,
		Name:          "检测框过滤",
		ShortName:     "框过滤",
		Category:      NodeCategoryControl,
		Description:   "按置信度区间、面积阈值、类别白名单/黑名单以及 VLM 拒绝状态对上游检测框进行过滤与裁剪。",
		AccentColor:   "teal",
		OutputHandles: []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "boxes", Label: "输入检测框", Type: PortBoxes, Required: true, Description: "需要过滤的上游检测框列表"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "保留检测框", Type: PortBoxes, DefaultEnabled: true, Description: "通过过滤规则保留下来的目标框"},
			{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, DefaultEnabled: false, Description: "未通过过滤规则的检测框，可供旁路分析"},
			{Key: "box_count", Label: "保留框数量", Type: PortNumber, DefaultEnabled: true, Description: "过滤后剩余框数，便于接入条件分支"},
		},
		DefaultParams: map[string]any{
			"min_score":      0.30,
			"max_score":      1.0,
			"min_area":       0,
			"max_boxes":      50,
			"include_labels": []string{},
			"exclude_labels": []string{},
			"drop_rejected":  true,
		},
	},
	{
		Type:               NodeResultMerge,
		Name:               "多路结果合并",
		ShortName:          "结果合并",
		Category:           NodeCategoryControl,
		Description:        "汇聚多路并行检测节点的输出框，支持直接拼接、NMS 去重或 WBF 加权框融合，输出统一候选框集合。",
		AccentColor:        "sky",
		OutputHandles:      []string{HandleOut},
		AcceptsMultiInputs: true,
		MultiInputPrefix:   "boxes_",
		MultiInputType:     PortBoxes,
		MinMultiInputs:     2,
		Inputs: []PortSpec{
			{Key: "boxes_1", Label: "检测框路 1", Type: PortBoxes, Required: true, Description: "第一路待合并检测框"},
			{Key: "boxes_2", Label: "检测框路 2", Type: PortBoxes, Required: true, Description: "第二路待合并检测框"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "合并后检测框", Type: PortBoxes, DefaultEnabled: true, Description: "多路融合去重后的统一检测框列表"},
			{Key: "box_count", Label: "合并框数量", Type: PortNumber, DefaultEnabled: true, Description: "合并后的目标框总数"},
		},
		DefaultParams: map[string]any{
			"strategy":       "nms",
			"iou_threshold":  0.50,
			"label_conflict": "highest_score",
		},
	},
	{
		Type:          NodeIfElse,
		Name:          "条件分支（IF / ELSE）",
		ShortName:     "条件分支",
		Category:      NodeCategoryControl,
		Description:   "基于上游数值（如异常分、框数）、检测框是否为空或审核结论进行条件判断，按 IF / ELSE 路由到不同下游分支。",
		AccentColor:   "rose",
		OutputHandles: []string{HandleTrue, HandleFalse},
		Inputs:        []PortSpec{},
		Outputs: []PortSpec{
			{Key: "matched", Label: "分支命中结果", Type: PortBoolean, DefaultEnabled: true, Description: "条件表达式求值后的布尔结果"},
		},
		DefaultParams: map[string]any{
			"logical_operator": "and",
			"conditions": []map[string]any{
				{
					"id":             "cond_1",
					"source_node_id": "",
					"source_output":  "",
					"operator":       "gt",
					"value":          "0",
				},
			},
		},
	},
	{
		Type:          NodeEnd,
		Name:          "结束（流水线输出）",
		ShortName:     "结束",
		Category:      NodeCategoryIO,
		Description:   "声明流水线的最终产出字段，可从任意可达上游节点的已启用输出中挑选映射并自定义输出名称；支持多个结束节点分别承接不同分支。",
		AccentColor:   "slate",
		Inputs:        []PortSpec{},
		OutputHandles: []string{},
		Outputs: []PortSpec{
			{Key: "final_boxes", Label: "最终检测框", Type: PortBoxes, DefaultEnabled: true, Description: "流水线最终交付的检测框标注"},
		},
		DefaultParams: map[string]any{
			"sink_mode": "review_task",
		},
	},
}

// FindNodeSpec returns the catalog entry for nodeType.
func FindNodeSpec(nodeType string) (NodeSpec, bool) {
	for _, spec := range NodeCatalog {
		if spec.Type == nodeType {
			return spec, true
		}
	}
	return NodeSpec{}, false
}

// ValidPortType reports whether t is a known port data type.
func ValidPortType(t string) bool {
	for _, p := range PortTypeCatalog {
		if p.Type == t {
			return true
		}
	}
	return false
}

// ArePortTypesCompatible reports whether sourceType can feed into targetType.
func ArePortTypesCompatible(sourceType, targetType string) bool {
	if sourceType == "" || targetType == "" {
		return false
	}
	return sourceType == targetType
}

// ValidCategory reports whether c is a valid template category.
func ValidCategory(c string) bool {
	return slices.Contains([]string{CategoryLocal, CategoryVLM, CategoryDAG, CategoryCustom}, c)
}

// ValidConditionOperator reports whether op is supported on an if_else rule.
func ValidConditionOperator(op string) bool {
	return slices.Contains([]string{
		"gt", "gte", "lt", "lte", "eq", "neq",
		"contains", "is_empty", "not_empty", "is_true", "is_false",
	}, op)
}

// IsNumericConditionOperator reports whether op requires a numeric operand and comparison value.
func IsNumericConditionOperator(op string) bool {
	return slices.Contains([]string{"gt", "gte", "lt", "lte"}, op)
}

// IsBooleanConditionOperator reports whether op requires a boolean operand.
func IsBooleanConditionOperator(op string) bool {
	return op == "is_true" || op == "is_false"
}

// ConditionOperatorNeedsValue reports whether op requires a non-empty comparison value.
func ConditionOperatorNeedsValue(op string) bool {
	return slices.Contains([]string{"gt", "gte", "lt", "lte", "eq", "neq", "contains"}, op)
}

// IsPrimitivePortType reports whether t supports literal static value binding.
func IsPrimitivePortType(t string) bool {
	return t == PortText || t == PortNumber || t == PortBoolean
}

var cudaDeviceSpecRe = regexp.MustCompile(`^cuda:(\d+)$`)

// NormalizeDeviceSpecifier validates and canonicalizes an optional device string
// ("", "cpu", "0", "cuda:0", etc.), matching prelabel.normalizeServeDevice.
func NormalizeDeviceSpecifier(raw string) (string, bool) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return "", true
	}
	if s == "cpu" {
		return "cpu", true
	}
	if idx, err := strconv.Atoi(s); err == nil {
		if idx < 0 || idx > 64 {
			return "", false
		}
		return fmt.Sprintf("cuda:%d", idx), true
	}
	if m := cudaDeviceSpecRe.FindStringSubmatch(s); m != nil {
		idx, err := strconv.Atoi(m[1])
		if err != nil || idx < 0 || idx > 64 {
			return "", false
		}
		return fmt.Sprintf("cuda:%d", idx), true
	}
	return "", false
}

// CloneNodeCatalog returns a deep copy of NodeCatalog so callers cannot mutate package state.
func CloneNodeCatalog() []NodeSpec {
	out := make([]NodeSpec, len(NodeCatalog))
	for i, spec := range NodeCatalog {
		cp := spec
		cp.Inputs = slices.Clone(spec.Inputs)
		cp.Outputs = slices.Clone(spec.Outputs)
		cp.OutputHandles = slices.Clone(spec.OutputHandles)
		if spec.DefaultParams != nil {
			params := make(map[string]any, len(spec.DefaultParams))
			for k, v := range spec.DefaultParams {
				params[k] = deepCopyAny(v)
			}
			cp.DefaultParams = params
		}
		out[i] = cp
	}
	return out
}
