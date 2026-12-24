package pipeline

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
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

// NodeCatalog lists all 18 built-in node specifications for visual pipeline authoring.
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
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, DefaultEnabled: false, Description: "供 DINOv2 / Anomalib 建立正常子空间或记忆库的 OK 正样本"},
			{Key: "ok_reference", Label: "正常参考图", Type: PortImage, DefaultEnabled: false, Description: "供 VLM 对比审核或直接定位使用的单张正常品对照图"},
			{Key: "input_boxes", Label: "已有候选框", Type: PortBoxes, DefaultEnabled: false, Description: "来自数据集基础标注、审图版本或已有审图任务的初始检测框"},
			{Key: "prompt", Label: "文本提示词", Type: PortText, DefaultEnabled: false, Description: "可注入到检测、概念分割或 VLM 节点的外部提示词 / 类别文本"},
		},
		DefaultParams: map[string]any{},
	},
	{
		Type:            NodeDINOv2,
		Name:            "DINOv2 / SubspaceAD 异常检测",
		ShortName:       "DINOv2",
		Category:        NodeCategoryAI,
		Description:     "支持 SubspaceAD PCA 子空间残差（CVPR 2026）与特征记忆库模式，基于 DINOv2/DINOv3 计算异常热力图并提取候选缺陷框。",
		AccentColor:     "orange",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Required: false, Description: "常规模式必填；开启 batch_zero_shot 时可留空"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, DefaultEnabled: true, Description: "按异常连通区域提取的候选缺陷框列表"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: true, Description: "像素级异常热力图叠加结果"},
			{Key: "max_score", Label: "最高异常分", Type: PortNumber, DefaultEnabled: true, Description: "整图最高 patch 异常得分 (0–1)"},
		},
		DefaultParams: map[string]any{
			"method":               "subspacead",
			"backbone":             "dinov2_vits14",
			"image_size":           518,
			"pca_ev":               0.99,
			"batch_zero_shot":      false,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "heat",
			"heat_ratio":           0.55,
			"min_core_ratio":       0.20,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    3,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            10,
			"score_threshold":      0.45,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Type:            NodeDINOv3,
		Name:            "DINOv3 异常检测",
		ShortName:       "DINOv3",
		Category:        NodeCategoryAI,
		Description:     "基于 Meta DINOv3 ViT-S/16（lvd1689m，默认保纵横比 letterbox），支持特征记忆库与 SubspaceAD 子空间模式，计算像素级异常热力图并提取候选缺陷框。",
		AccentColor:     "orange",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Required: false, Description: "常规模式必填；开启 auto_bootstrap_ok 或 batch_zero_shot 时可留空"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, DefaultEnabled: true, Description: "按异常连通区域提取的候选缺陷框列表"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: true, Description: "像素级异常热力图叠加结果"},
			{Key: "max_score", Label: "最高异常分", Type: PortNumber, DefaultEnabled: true, Description: "整图最高 patch 异常得分"},
		},
		DefaultParams: map[string]any{
			"method":               "memory_bank",
			"backbone":             "dinov3_vits16",
			"resize_mode":          "letterbox",
			"image_size":           512,
			"pca_ev":               0.99,
			"batch_zero_shot":      false,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "heat",
			"heat_ratio":           0.55,
			"min_core_ratio":       0.20,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    3,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            10,
			"score_threshold":      0.45,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Type:            NodeAnomalib,
		Name:            "Anomalib 工业异常检测",
		ShortName:       "Anomalib",
		Category:        NodeCategoryAI,
		Description:     "工业级异常检测套件（PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA），以 OK 样本建库并自动校准 P99 阈值，保留原始异常热图并输出候选缺陷框。",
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
			"algorithm":            "patchcore",
			"image_size":           518,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "mask",
			"heat_ratio":           0.55,
			"min_core_ratio":       0.20,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    3,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            10,
			"score_threshold":      0.50,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Type:            NodeMuSc,
		Name:            "MuSc 零样本互评异常检测",
		ShortName:       "MuSc",
		Category:        NodeCategoryAI,
		Description:     "MIT 许可零 OK 样本批量互评异常检测（LNAMD + MSM + RsCIN），无需挑正样本，复用 DINOv2 ViT-B/14 直接输出热图与异常框。",
		AccentColor:     "orange",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "批量待检目标图片（同批次图间自动互评）"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, DefaultEnabled: true, Description: "互评高异常区域提取的候选缺陷框"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: true, Description: "零样本互评像素级异常热力图"},
			{Key: "max_score", Label: "最高异常分", Type: PortNumber, DefaultEnabled: true, Description: "图像级异常得分"},
		},
		DefaultParams: map[string]any{
			"r_list":          []int{1, 3, 5},
			"batch_size":      16,
			"score_threshold": 0.45,
			"min_area":        120,
			"max_boxes":       3,
			"default_label":   "defect",
		},
	},
	{
		Type:            NodeLLMDet,
		Name:            "LLMDet 开放词表检测",
		ShortName:       "LLMDet",
		Category:        NodeCategoryAI,
		Description:     "CVPR 2025 Highlight（Apache-2.0）高召回开放词表目标检测器，长尾与罕见缺陷召回显著优于 GroundingDINO。",
		AccentColor:     "blue",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测的目标图片"},
			{Key: "prompt", Label: "动态词表提示", Type: PortText, Required: false, Description: "可选：覆盖节点内配置的静态 caption 提示词"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "检测框列表", Type: PortBoxes, DefaultEnabled: true, Description: "开放词表高召回目标框"},
		},
		DefaultParams: map[string]any{
			"caption":        "defect . scratch . dent . stain",
			"box_threshold":  0.30,
			"text_threshold": 0.25,
			"max_boxes":      25,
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
		Type:                 NodeYOLOE26,
		Name:                 "YOLOE-26 实时开放检测与分割",
		ShortName:            "YOLOE-26",
		Category:             NodeCategoryAI,
		Description:          "2026 实时开放词表检测与实例分割模型，支持文本提示、视觉示例框（SAVPE）与免提示 4,585 类扫描，单步同时输出框与 Mask。",
		AccentColor:          "indigo",
		IsPrelabelModel:      true,
		IsLocalModel:         true,
		CommercialRestricted: true,
		LicenseWarning:       "YOLOE-26 遵循 AGPL-3.0 许可，闭源商业分发需遵循 AGPL-3.0 或获取 Ultralytics 商业授权。",
		OutputHandles:        []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待检测与分割的目标图片"},
			{Key: "boxes", Label: "视觉示例框", Type: PortBoxes, Required: false, Description: "可选：视觉提示（SAVPE）模式下作为示例目标框"},
			{Key: "prompt", Label: "类别文本提示", Type: PortText, Required: false, Description: "可选：文本提示模式下覆盖类别列表"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "检测框列表", Type: PortBoxes, DefaultEnabled: true, Description: "实时开放检测目标框"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: true, Description: "单步同步产出的实例分割 Mask"},
			{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, DefaultEnabled: false, Description: "可视化掩码叠加图"},
		},
		DefaultParams: map[string]any{
			"prompt_mode":  "text",
			"classes":      []string{"defect", "scratch", "dent", "stain"},
			"conf":         0.25,
			"iou":          0.50,
			"max_boxes":    30,
			"output_masks": true,
		},
	},
	{
		Type:            NodeWeVisOne,
		Name:            "WeVisOne-VL 统一视觉大模型",
		ShortName:       "WeVisOne-VL",
		Category:        NodeCategoryAI,
		Description:     "腾讯 Apache-2.0 统一视觉大模型，内置 9.6M 像素解码器，一步完成开放检测、指代定位、语言分割、抠图、点位与 OCR。",
		AccentColor:     "teal",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待理解、定位或分割的目标图片"},
			{Key: "prompt", Label: "自然语言指令", Type: PortText, Required: false, Description: "可选：覆盖查询短语或类别列表"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "定位框列表", Type: PortBoxes, DefaultEnabled: true, Description: "检测、指代定位或分割外接框"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: true, Description: "segmentation / matting 模式直接产出的像素掩码"},
			{Key: "points", Label: "目标点位", Type: PortPoints, DefaultEnabled: false, Description: "point 模式产出的目标坐标点"},
		},
		DefaultParams: map[string]any{
			"task":           "detection",
			"query":          "defect, scratch, dent, stain",
			"max_boxes":      30,
			"tighten_boxes":  true,
			"mask_threshold": 0.50,
		},
	},
	{
		Type:                 NodeLocateAnything,
		Name:                 "LocateAnything-3B 视觉定位",
		ShortName:            "LocateAnything",
		Category:             NodeCategoryAI,
		Description:          "NVIDIA 视觉定位大模型，官方并行框解码（PBD），支持开放检测（detect）、短语定位（ground）、点位（point）与文字定位（detect_text）。",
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
			{Key: "boxes", Label: "定位框列表", Type: PortBoxes, DefaultEnabled: true, Description: "detect / ground / detect_text 模式产出的边界框"},
			{Key: "points", Label: "目标点位", Type: PortPoints, DefaultEnabled: false, Description: "point 模式产出的目标坐标点列表"},
		},
		DefaultParams: map[string]any{
			"mode":            "detect",
			"generation_mode": "hybrid",
			"categories":      []string{"defect", "scratch", "dent"},
			"phrase":          "",
			"threshold":       0.30,
			"max_boxes":       30,
		},
	},
	{
		Type:            NodeSAM2,
		Name:            "SAM 2.1 像素级分割",
		ShortName:       "SAM 2.1",
		Category:        NodeCategoryAI,
		Description:     "Meta 纯 Apache-2.0 可商用像素级分割模型（162 MB），单次图像编码批量解码候选框或点位，输出 PNG/RLE 掩码与紧致框。",
		AccentColor:     "fuchsia",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待分割的原图"},
			{Key: "boxes", Label: "上游检测框", Type: PortBoxes, Required: false, Description: "作为分割提示输入的目标框集合（与点位至少绑定一项）"},
			{Key: "points", Label: "上游目标点位", Type: PortPoints, Required: false, Description: "可选：使用上游点位作为分割提示"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "精修检测框", Type: PortBoxes, DefaultEnabled: true, Description: "附带掩码信息及可选收紧后的目标框"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: true, Description: "每个框/点对应的 PNG + COCO RLE 掩码"},
			{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, DefaultEnabled: false, Description: "可视化掩码叠加渲染图"},
		},
		DefaultParams: map[string]any{
			"mask_mode":              "largest",
			"confidence_threshold":   0.50,
			"tighten_boxes":          true,
			"use_points":             true,
			"drop_invalid_mask":      true,
			"fallback_to_input_mask": false,
			"split_components":       true,
			"union_masks":            false,
		},
	},
	{
		Type:                 NodeSAM3,
		Name:                 "SAM 3 / 3.1 概念与像素分割",
		ShortName:            "SAM 3",
		Category:             NodeCategoryAI,
		Description:          "支持概念文本直接分割（PCS，无需上游框）、视觉示例框分割、点提示及传统框提示像素级分割（兼容 SAM 3.1），支持无效掩码丢弃、热核掩码兜底与连通域拆框。",
		AccentColor:          "fuchsia",
		IsPrelabelModel:      true,
		IsLocalModel:         true,
		CommercialRestricted: true,
		LicenseWarning:       "SAM 3 遵循 Meta SAM License（允许免版税商用但须遵守署名及特定限制条款）；纯 Apache-2.0 场景推荐 SAM 2.1。",
		OutputHandles:        []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待分割的原图"},
			{Key: "boxes", Label: "上游检测框 / 示例框", Type: PortBoxes, Required: false, Description: "box/exemplar 模式下的输入框；text 概念分割模式可留空"},
			{Key: "points", Label: "上游目标点位", Type: PortPoints, Required: false, Description: "可选：point 模式下的点位提示"},
			{Key: "prompt", Label: "概念文本提示", Type: PortText, Required: false, Description: "可选：PCS 文本模式下覆盖 text_prompt"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "精修检测框", Type: PortBoxes, DefaultEnabled: true, Description: "附带掩码信息及可选收紧后的目标框"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: true, Description: "每个实例对应的 PNG + COCO RLE 掩码"},
			{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, DefaultEnabled: false, Description: "可视化掩码叠加渲染图"},
		},
		DefaultParams: map[string]any{
			"prompt_mode":            "box",
			"text_prompt":            "",
			"mask_mode":              "largest",
			"confidence_threshold":   0.50,
			"tighten_boxes":          true,
			"drop_invalid_mask":      true,
			"fallback_to_input_mask": false,
			"split_components":       true,
			"union_masks":            false,
		},
	},
	{
		Type:            NodeVLM,
		Name:            "VLM 视觉大模型（严格三图审核 & 定位）",
		ShortName:       "VLM",
		Category:        NodeCategoryAI,
		Description:     "调用 OpenAI 兼容或 Anthropic 多模态大模型（Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V），默认严格三图独立送审（最近 OK 参考 + 绿框全图 + 无扩边原框裁剪）、封闭缺陷表归类、姿态/完整性提醒与可选云端兜底。",
		AccentColor:     "violet",
		IsPrelabelModel: true,
		IsLocalModel:    false,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待审核或直接定位的原始图片"},
			{Key: "boxes", Label: "待审核候选框", Type: PortBoxes, Required: false, Description: "review 模式下的候选框；detect/ground/point 直接定位模式可留空"},
			{Key: "ok_reference", Label: "正常参考图", Type: PortImage, Required: false, Description: "可选：用于对比审核或差异定位的正常品参考图（未指定时自动匹配最近 OK 样本）"},
			{Key: "prompt", Label: "附加规则 / 物体背景", Type: PortText, Required: false, Description: "可选：动态注入物体材质/拍摄背景或检测提示词"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "审核 / 定位检测框", Type: PortBoxes, DefaultEnabled: true, Description: "审核后保留框或直接定位输出的目标框"},
			{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, DefaultEnabled: true, Description: "每个候选框的真假缺陷判定、置信度与一致性"},
			{Key: "points", Label: "目标点位", Type: PortPoints, DefaultEnabled: false, Description: "point 直接点定位模式输出的坐标点"},
			{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, DefaultEnabled: false, Description: "整图级别的缺陷结论与理由"},
		},
		DefaultParams: map[string]any{
			"mode":                 "review",
			"review_protocol":      "strict_3img",
			"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
			"object_context":       "",
			"disable_thinking":     true,
			"cloud_mode":           "off",
			"cloud_conf_threshold": 0.70,
			"detect_prompt":        "请定位图中所有表面缺陷、划痕、凹坑、缺口或异物污渍",
			"coord_format":         "auto",
			"multi_image":          false,
			"votes":                1,
			"workers":              4,
			"hint":                 "",
			"whole_image_mode":     false,
			"drop_rejected":        true,
			"preserve_labels":      false,
			"fixed_label":          "",
			"crop_expand":          3.0,
			"min_crop_px":          140,
			"use_pseudo_ok_ref":    false,
			"max_boxes":            20,
		},
	},
	{
		Type:            NodeYOLO,
		Name:            "YOLO 模型推理",
		ShortName:       "YOLO 模型",
		Category:        NodeCategoryRepo,
		Description:     "引用「模型仓库」中已训练或上传的 Ultralytics YOLO 权重（detect / segment / obb / pose）进行高速批量推理，支持低阈值初筛并输出最高置信度 max_conf 供下游条件分流。",
		AccentColor:     "indigo",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "送入 YOLO 模型推理的图像"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, DefaultEnabled: true, Description: "模型输出的带类别与置信度目标框"},
			{Key: "masks", Label: "分割掩码", Type: PortMasks, DefaultEnabled: false, Description: "segment 任务时产出的实例分割掩码"},
			{Key: "box_count", Label: "目标数量", Type: PortNumber, DefaultEnabled: true, Description: "当前图片检出的目标总数，可供条件分支使用"},
			{Key: "max_conf", Label: "最高置信度", Type: PortNumber, DefaultEnabled: true, Description: "当前图片最高 YOLO 检测置信度 (0–1)，常用于三桶条件分流"},
		},
		DefaultParams: map[string]any{
			"conf":    0.25,
			"iou":     0.45,
			"imgsz":   640,
			"max_det": 100,
		},
	},
	{
		Type:            NodeDomainGroup,
		Name:            "自动工况分组（DomainGroup）",
		ShortName:       "工况分组",
		Category:        NodeCategoryAI,
		Description:     "按目录、图像尺寸与 DINOv2-S/14 全局视觉特征自动聚类混合工况/多相机子域，为下游分域伪 OK 自举与同域正常对照匹配写入 domain_group 标签。",
		AccentColor:     "cyan",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待分组的原始图像（节点原样透传图像供下游消费）"},
		},
		Outputs: []PortSpec{
			{Key: "image", Label: "目标图片（透传）", Type: PortImage, DefaultEnabled: true, Description: "原样透传的目标图片，便于串联下游模型"},
			{Key: "domain_group", Label: "工况子域标签", Type: PortText, DefaultEnabled: true, Description: "自动聚类生成的子域标识（如 camera_4_train__c0）"},
		},
		DefaultParams: map[string]any{
			"mode":                "folder_and_visual",
			"folder_key_mode":     "full",
			"clusters_per_folder": 3,
			"max_clusters":        24,
			"min_cluster_size":    12,
			"size_weight":         0.35,
			"image_size":          224,
		},
	},
	{
		Type:            NodeOpenCV,
		Name:            "OpenCV Python 视觉脚本",
		ShortName:       "OpenCV",
		Category:        NodeCategoryControl,
		Description:     "在算力节点独立 Python 子进程中运行自定义 Python + OpenCV 代码，标准化输入输出（支持前处理产图、OK 样本同步预处理、ROI/仿射自动坐标还原、传统视觉检出与后处理），内置常用算法模板库。",
		AccentColor:     "cyan",
		IsPrelabelModel: true,
		IsLocalModel:    true,
		OutputHandles:   []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "image", Label: "目标图片", Type: PortImage, Required: true, Description: "待处理的输入图像（BGR uint8）"},
			{Key: "ok_reference", Label: "正常参考图", Type: PortImage, Required: false, Description: "可选：供模板匹配、图像差分或轮廓对齐使用的正常品参考图"},
			{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Required: false, Description: "可选：供 setup() 统计背景模板，或与输出 ok_samples 联动对正样本做同步预处理"},
			{Key: "boxes", Label: "上游检测框", Type: PortBoxes, Required: false, Description: "可选：接收上游检测框做过滤、裁剪或后处理（未修改时默认透传）"},
			{Key: "masks", Label: "上游像素掩码", Type: PortMasks, Required: false, Description: "可选：接收上游二值掩码做形态学精修或连通域拆分"},
			{Key: "heatmap", Label: "上游异常热图", Type: PortHeatmap, Required: false, Description: "可选：接收上游原始 float32 异常分数图进行自定义阈值或区域分析"},
			{Key: "points", Label: "上游目标点位", Type: PortPoints, Required: false, Description: "可选：接收上游目标坐标点"},
			{Key: "prompt", Label: "文本参数 / 提示词", Type: PortText, Required: false, Description: "可选：传入脚本 inputs[\"prompt\"] 的动态文本"},
		},
		Outputs: []PortSpec{
			{Key: "image", Label: "处理后图片", Type: PortImage, DefaultEnabled: true, Description: "OpenCV 处理后的图像，可直接连给下游 AI 模型或后续 OpenCV 节点"},
			{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, DefaultEnabled: false, Description: "启用并连给下游异常检测模型时，引擎自动对所有 OK 样本应用同一脚本"},
			{Key: "boxes", Label: "输出检测框", Type: PortBoxes, DefaultEnabled: true, Description: "传统视觉检出或精修后的标准检测框列表"},
			{Key: "masks", Label: "像素级掩码", Type: PortMasks, DefaultEnabled: false, Description: "二值掩码（自动编码为 PNG + COCO RLE，仅返回 masks 时自动推导检测框）"},
			{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, DefaultEnabled: false, Description: "float32 分数图（自动渲染彩色热图与 TMHM 原始热图）"},
			{Key: "points", Label: "目标点位", Type: PortPoints, DefaultEnabled: false, Description: "标准 [[x, y], ...] 目标坐标点列表"},
			{Key: "max_score", Label: "最高得分", Type: PortNumber, DefaultEnabled: true, Description: "图像级得分，可供条件分支或排序使用"},
			{Key: "box_count", Label: "输出框数量", Type: PortNumber, DefaultEnabled: true, Description: "输出检测框总数，便于接入条件分支"},
		},
		DefaultParams: prelabel.OpenCVDefaultParams(),
	},
	{
		Type:          NodeBoxFilter,
		Name:          "检测框后处理与过滤",
		ShortName:     "框后处理",
		Category:      NodeCategoryControl,
		Description:   "工业级候选框确定性后处理（NMS 去重、小框包含剔除、宽高占比过滤、面积与分数区间过滤及单图上限截断），支持直接编译进入智能预标注流水线。",
		AccentColor:   "teal",
		OutputHandles: []string{HandleOut},
		Inputs: []PortSpec{
			{Key: "boxes", Label: "输入检测框", Type: PortBoxes, Required: true, Description: "需要后处理与过滤的上游检测框列表"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "保留检测框", Type: PortBoxes, DefaultEnabled: true, Description: "通过 NMS / 包含去重与尺寸过滤后保留下来的目标框"},
			{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, DefaultEnabled: false, Description: "未通过过滤规则的检测框，可供旁路分析"},
			{Key: "box_count", Label: "保留框数量", Type: PortNumber, DefaultEnabled: true, Description: "过滤后剩余框数，便于接入条件分支"},
		},
		DefaultParams: map[string]any{
			"min_score":      0.0,
			"max_score":      1.0,
			"min_area":       120,
			"min_box_frac":   0.0002,
			"max_box_frac":   0.70,
			"nms_iou":        0.40,
			"contain_thr":    0.85,
			"max_boxes":      10,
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
		Description:        "汇聚多路并行分支的输出框与像素掩码，支持像素级掩码并集（mask_union）/ 交集（mask_intersection）按连通域出框，以及框级 NMS / WBF / 直接拼接，并支持各路独立开关（停用支路自动跳过）。",
		AccentColor:        "sky",
		OutputHandles:      []string{HandleOut},
		AcceptsMultiInputs: true,
		MultiInputPrefix:   "boxes_",
		MultiInputType:     PortBoxes,
		MinMultiInputs:     2,
		Inputs: []PortSpec{
			{Key: "boxes_1", Label: "检测框路 1", Type: PortBoxes, Required: true, Description: "第一路待合并检测框（携带像素掩码）"},
			{Key: "boxes_2", Label: "检测框路 2", Type: PortBoxes, Required: true, Description: "第二路待合并检测框（携带像素掩码）"},
		},
		Outputs: []PortSpec{
			{Key: "boxes", Label: "合并后检测框", Type: PortBoxes, DefaultEnabled: true, Description: "多路融合后的统一检测框列表"},
			{Key: "masks", Label: "汇总像素掩码", Type: PortMasks, DefaultEnabled: true, Description: "像素级掩码并集/交集按连通域生成的统一掩码"},
			{Key: "box_count", Label: "合并框数量", Type: PortNumber, DefaultEnabled: true, Description: "合并后的目标框总数"},
		},
		DefaultParams: prelabel.ResultMergeDefaultParams(),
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
