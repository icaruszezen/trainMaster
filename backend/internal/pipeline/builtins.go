package pipeline

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/jackc/pgx/v5"
)

// BuiltinTemplateSpec defines a read-only system built-in AI pipeline template.
type BuiltinTemplateSpec struct {
	Key         string
	Order       int
	Name        string
	Description string
	Category    string
	Tags        []string
	Graph       Graph
}

func startOutputs(okSamples, okRef, inputBoxes, prompt bool) []NodeOutputField {
	return []NodeOutputField{
		{Key: "image", Label: "目标图片", Type: PortImage, Enabled: true, Builtin: true, Required: true},
		{Key: "ok_samples", Label: "OK 正样本图集", Type: PortImageList, Enabled: okSamples, Builtin: true},
		{Key: "ok_reference", Label: "正常参考图", Type: PortImage, Enabled: okRef, Builtin: true},
		{Key: "input_boxes", Label: "已有候选框", Type: PortBoxes, Enabled: inputBoxes, Builtin: true},
		{Key: "prompt", Label: "文本提示词", Type: PortText, Enabled: prompt, Builtin: true},
	}
}

func ref(nodeID, outputKey string) InputBinding {
	return InputBinding{Mode: BindRef, SourceNodeID: nodeID, SourceOutput: outputKey}
}

func edge(id, src, sh, dst string) Edge {
	if sh == "" {
		sh = HandleOut
	}
	return Edge{ID: id, Source: src, SourceHandle: sh, Target: dst, TargetHandle: HandleIn}
}

var builtinTemplateSpecs = []BuiltinTemplateSpec{
	{
		Key:         "builtin_industrial_autolabel_3branch_py",
		Order:       1,
		Name:        "工业缺陷三路并行智能标注流水线（Python 前处理 → Anomalib → mask/heat/vis 三路汇总 → VLM 严格三图）",
		Description: "基于最新工业外观缺陷自动标注规范构建：Python 节点前处理（可选去噪滤波与轮廓/SIFT 对齐，同步处理 OK 图集）→ Anomalib (PatchCore + DINOv2) 建模与 OK 阈值校准 → 从原始异常热图分叉三路并行（路 1：Python 热核 SAM 提示框 → SAM 3 含热核兜底；路 2：Python heat 热核收缩直出；路 3：Python vis 整图 0~255 二值化）→ 多路结果合并执行像素级并集/交集（默认启用 mask + heat，vis 一键开关且停用支路自动跳过）→ 框后处理 → VLM 严格三图审核与闭集打标签。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "最新规范", "Python 节点", "三路并行汇总", "严格三图 VLM", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 384},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, true, false, false),
				},
				{
					ID: "py_preprocess", Type: NodeOpenCV, Title: "Python 前处理（滤波 / 工件对齐）",
					Position: Position{X: 464, Y: 312},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"ok_samples":   ref("start_1", "ok_samples"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: true, Builtin: true},
						{Key: "boxes", Label: "输出检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "industrial_preprocess",
						"code":            prelabel.IndustrialPreprocessPyCode,
						"timeout_seconds": 30,
						"default_label":   "defect",
						"user_params": map[string]any{
							"filter_mode":   "none",
							"filter_kernel": 3,
							"align_mode":    "none",
							"max_angle_deg": 45.0,
						},
					},
				},
				{
					ID: "anomalib_1", Type: NodeAnomalib, Title: "Anomalib 正常建模与 OK 校准",
					Position: Position{X: 880, Y: 344},
					Inputs: map[string]InputBinding{
						"image":      ref("py_preprocess", "image"),
						"ok_samples": ref("py_preprocess", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"algorithm":            "patchcore",
						"image_size":           518,
						"calibration_mode":     "p99",
						"threshold_multiplier": 1.0,
						"box_source":           "heat",
						"heat_ratio":           0.80,
						"min_core_ratio":       0.20,
						"peak_window":          3,
						"aug_filter":           "none",
						"aug_filter_kernel":    3,
						"align_impl":           "none",
						"max_boxes":            2,
						"score_threshold":      0.50,
						"min_area":             120,
						"default_label":        "defect",
					},
				},
				{
					ID: "py_sam_prompt", Type: NodeOpenCV, Title: "路 1a · Python 热核 SAM 提示框",
					Position: Position{X: 1296, Y: 48},
					Inputs: map[string]InputBinding{
						"image":   ref("start_1", "image"),
						"heatmap": ref("anomalib_1", "heatmap"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "SAM 提示框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "热核兜底掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "heatmap_sam_prompt",
						"code":            prelabel.IndustrialHeatSAMPromptPyCode,
						"timeout_seconds": 30,
						"default_label":   "defect",
						"user_params": map[string]any{
							"sam_ratio":            0.80,
							"min_core_ratio":       0.20,
							"peak_window":          3,
							"min_area":             120,
							"max_boxes":            2,
							"threshold_multiplier": 1.0,
							"label":                "defect",
						},
					},
				},
				{
					ID: "sam3_1", Type: NodeSAM3, Title: "路 1b · SAM 3 分割（热核兜底）",
					Position: Position{X: 1712, Y: 56},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("py_sam_prompt", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"prompt_mode":            "box",
						"mask_mode":              "largest",
						"confidence_threshold":   0.20,
						"tighten_boxes":          true,
						"drop_invalid_mask":      false,
						"fallback_to_input_mask": true,
						"split_components":       true,
						"union_masks":            true,
					},
				},
				{
					ID: "py_heat", Type: NodeOpenCV, Title: "路 2 · Python heat 热核直出",
					Position: Position{X: 1504, Y: 344},
					Inputs: map[string]InputBinding{
						"image":   ref("start_1", "image"),
						"heatmap": ref("anomalib_1", "heatmap"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "热核检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "热核像素掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "heatmap_heat_core",
						"code":            prelabel.IndustrialHeatCorePyCode,
						"timeout_seconds": 30,
						"default_label":   "defect",
						"user_params": map[string]any{
							"heat_ratio":           0.80,
							"min_core_ratio":       0.20,
							"peak_window":          3,
							"min_area":             120,
							"max_boxes":            2,
							"threshold_multiplier": 1.0,
							"label":                "defect",
						},
					},
				},
				{
					ID: "py_vis", Type: NodeOpenCV, Title: "路 3 · Python vis 整图阈值",
					Position: Position{X: 1504, Y: 640},
					Inputs: map[string]InputBinding{
						"image":   ref("start_1", "image"),
						"heatmap": ref("anomalib_1", "heatmap"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "粗定位框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "整图阈值掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "heatmap_vis_threshold",
						"code":            prelabel.IndustrialVisThresholdPyCode,
						"timeout_seconds": 30,
						"default_label":   "defect",
						"user_params": map[string]any{
							"vis_thr":   200,
							"min_area":  120,
							"max_boxes": 2,
							"label":     "defect",
						},
					},
				},
				{
					ID: "merge_1", Type: NodeResultMerge, Title: "三路掩码汇总（并集 / 交集）",
					Position: Position{X: 2128, Y: 312},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("sam3_1", "boxes"),
						"boxes_2": ref("py_heat", "boxes"),
						"boxes_3": ref("py_vis", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "合并后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "汇总像素掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "合并框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"strategy":       "mask_union",
						"min_area":       40,
						"iou_threshold":  0.50,
						"label_conflict": "highest_score",
						"default_label":  "defect",
						"enabled_inputs": map[string]bool{
							"boxes_1": true,
							"boxes_2": true,
							"boxes_3": false,
						},
						"branch_labels": map[string]string{
							"boxes_1": "mask（SAM 分割）",
							"boxes_2": "heat（热核直出）",
							"boxes_3": "vis（整图阈值）",
						},
					},
				},
				{
					ID: "filter_1", Type: NodeBoxFilter, Title: "框后处理（包含 / 占比 / 上限）",
					Position: Position{X: 2544, Y: 368},
					Inputs: map[string]InputBinding{
						"boxes": ref("merge_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.0,
						"max_score":     1.0,
						"min_area":      120,
						"min_box_frac":  0.0002,
						"max_box_frac":  0.70,
						"nms_iou":       0.0,
						"contain_thr":   0.90,
						"max_boxes":     2,
						"drop_rejected": true,
					},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 严格三图审核与分类",
					Position: Position{X: 2960, Y: 344},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("filter_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核 / 定位检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":                 "review",
						"review_protocol":      "strict_3img",
						"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
						"object_context":       "",
						"disable_thinking":     true,
						"cloud_mode":           "off",
						"cloud_conf_threshold": 0.70,
						"votes":                1,
						"workers":              4,
						"drop_rejected":        true,
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 3376, Y: 352},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("vlm_1", "boxes"),
						"masks":       ref("merge_1", "masks"),
						"heatmap":     ref("anomalib_1", "heatmap"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终审核标注框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "汇总像素级掩码", Type: PortMasks, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "verdicts", Label: "VLM 审计轨迹", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "py_preprocess"),
				edge("e2", "py_preprocess", HandleOut, "anomalib_1"),
				edge("e3", "anomalib_1", HandleOut, "py_sam_prompt"),
				edge("e4", "py_sam_prompt", HandleOut, "sam3_1"),
				edge("e5", "anomalib_1", HandleOut, "py_heat"),
				edge("e6", "anomalib_1", HandleOut, "py_vis"),
				edge("e7", "sam3_1", HandleOut, "merge_1"),
				edge("e8", "py_heat", HandleOut, "merge_1"),
				edge("e9", "py_vis", HandleOut, "merge_1"),
				edge("e10", "merge_1", HandleOut, "filter_1"),
				edge("e11", "filter_1", HandleOut, "vlm_1"),
				edge("e12", "vlm_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_industrial_autolabel_full",
		Order:       2,
		Name:        "工业缺陷预标注完整流水线（Anomalib → SAM 3 → 框后处理 → VLM 严格三图审核）",
		Description: "已验证工业级自动预标注全流程：Anomalib（OK 建库与 P99 阈值自校准、保留原始热图）→ SAM 3 像素分割收紧并按连通域拆框 → 框后处理（NMS / 包含去重 / 宽高占比过滤）→ VLM 严格三图独立送审（最近 OK 对照 + 绿框全图 + 无扩边原框裁剪）与封闭缺陷表归类、姿态/完整性提醒。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "工业已验证", "严格三图 VLM", "Anomalib", "SAM 3", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, true, false, false),
				},
				{
					ID: "anomalib_1", Type: NodeAnomalib, Title: "Anomalib 异常建库与热图",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"algorithm":            "patchcore",
						"image_size":           518,
						"calibration_mode":     "p99",
						"threshold_multiplier": 1.0,
						"box_source":           "mask",
						"heat_ratio":           0.55,
						"peak_window":          3,
						"aug_filter":           "none",
						"aug_filter_kernel":    3,
						"align_impl":           "none",
						"max_boxes":            10,
						"score_threshold":      0.50,
						"min_area":             120,
						"default_label":        "defect",
					},
				},
				{
					ID: "sam3_1", Type: NodeSAM3, Title: "SAM 3 像素抠图与拆框",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("anomalib_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"prompt_mode":          "box",
						"mask_mode":            "largest",
						"confidence_threshold": 0.50,
						"tighten_boxes":        true,
						"drop_invalid_mask":    true,
						"split_components":     true,
					},
				},
				{
					ID: "filter_1", Type: NodeBoxFilter, Title: "框后处理（NMS / 包含 / 尺寸）",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"boxes": ref("sam3_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":    0.0,
						"max_score":    1.0,
						"min_area":     120,
						"min_box_frac": 0.0002,
						"max_box_frac": 0.70,
						"nms_iou":      0.40,
						"contain_thr":  0.85,
						"max_boxes":    10,
					},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 严格三图审核与分类",
					Position: Position{X: 1712, Y: 200},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("filter_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核 / 定位检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":                 "review",
						"review_protocol":      "strict_3img",
						"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
						"object_context":       "",
						"disable_thinking":     true,
						"cloud_mode":           "off",
						"cloud_conf_threshold": 0.70,
						"votes":                1,
						"workers":              4,
						"drop_rejected":        true,
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 2128, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("vlm_1", "boxes"),
						"masks":       ref("sam3_1", "masks"),
						"heatmap":     ref("anomalib_1", "heatmap"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终审核标注框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "verdicts", Label: "VLM 审计轨迹", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "anomalib_1"),
				edge("e2", "anomalib_1", HandleOut, "sam3_1"),
				edge("e3", "sam3_1", HandleOut, "filter_1"),
				edge("e4", "filter_1", HandleOut, "vlm_1"),
				edge("e5", "vlm_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_dinov2_fast_autolabel",
		Order:       3,
		Name:        "DINOv2 / DINOv3 快速异常预标注流水线（kNN 热核 → 框后处理 → VLM 严格三图审核）",
		Description: "高频迭代与低显存工业场景优选：DINOv2 kNN 直接以热核收缩产出候选框与掩码（免 SAM 推理），支持阈值滑块实时重算，经确定性框后处理后送入 VLM 严格三图独立审核与封闭缺陷表归类。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "高速迭代", "热核直出", "严格三图 VLM", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, true, false, false),
				},
				{
					ID: "dinov2_1", Type: NodeDINOv2, Title: "DINOv2 kNN 异常与热核抽框",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"method":               "memory_bank",
						"backbone":             "dinov2_vits14",
						"image_size":           518,
						"calibration_mode":     "p99",
						"threshold_multiplier": 1.0,
						"box_source":           "heat",
						"heat_ratio":           0.55,
						"peak_window":          3,
						"aug_filter":           "none",
						"aug_filter_kernel":    3,
						"align_impl":           "none",
						"max_boxes":            10,
						"score_threshold":      0.45,
						"min_area":             120,
						"default_label":        "defect",
					},
				},
				{
					ID: "filter_1", Type: NodeBoxFilter, Title: "框后处理（NMS / 包含 / 尺寸）",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"boxes": ref("dinov2_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":    0.0,
						"max_score":    1.0,
						"min_area":     120,
						"min_box_frac": 0.0002,
						"max_box_frac": 0.70,
						"nms_iou":      0.40,
						"contain_thr":  0.85,
						"max_boxes":    10,
					},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 严格三图审核与分类",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("filter_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核 / 定位检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":                 "review",
						"review_protocol":      "strict_3img",
						"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
						"object_context":       "",
						"disable_thinking":     true,
						"cloud_mode":           "off",
						"cloud_conf_threshold": 0.70,
						"votes":                1,
						"workers":              4,
						"drop_rejected":        true,
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1712, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("vlm_1", "boxes"),
						"heatmap":     ref("dinov2_1", "heatmap"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终审核标注框", Type: PortBoxes, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "verdicts", Label: "VLM 审计轨迹", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "dinov2_1"),
				edge("e2", "dinov2_1", HandleOut, "filter_1"),
				edge("e3", "filter_1", HandleOut, "vlm_1"),
				edge("e4", "vlm_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_dinov2_local",
		Order:       4,
		Name:        "DINOv2 纯本地异常检测流水线",
		Description: "无需配置 VLM。由开始节点传入目标图与 OK 正常品正样本，DINOv2 输出像素级异常热力图、异常分与候选缺陷框，可直接用于智能预标注。",
		Category:    CategoryLocal,
		Tags:        []string{"纯本地", "异常检测", "热力图", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 64, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, false, false, false),
				},
				{
					ID: "dinov2_1", Type: NodeDINOv2, Title: "DINOv2 异常检测",
					Position: Position{X: 480, Y: 200},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"max_boxes": 3, "score_threshold": 0.45, "min_area": 120, "default_label": "defect"},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 896, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("dinov2_1", "boxes"),
						"heatmap":     ref("dinov2_1", "heatmap"),
						"max_score":   ref("dinov2_1", "max_score"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终候选缺陷框", Type: PortBoxes, Enabled: true},
						{Key: "heatmap", Label: "像素异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "dinov2_1"),
				edge("e2", "dinov2_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_anomalib_sam3",
		Order:       5,
		Name:        "Anomalib 异常检测 + SAM 3 像素分割",
		Description: "纯本地工业异常检测进阶流程：先通过 Anomalib (PatchCore) 定位异常区域与热力图，再将候选框送入 SAM 3 生成像素级 Mask 并收紧外接框。",
		Category:    CategoryLocal,
		Tags:        []string{"纯本地", "Anomalib", "SAM 3", "像素掩码"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, false, false, false),
				},
				{
					ID: "anomalib_1", Type: NodeAnomalib, Title: "Anomalib PatchCore",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"algorithm": "patchcore", "max_boxes": 3, "score_threshold": 0.50, "min_area": 120, "default_label": "defect"},
				},
				{
					ID: "sam3_1", Type: NodeSAM3, Title: "SAM 3 像素抠图",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("anomalib_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("sam3_1", "boxes"),
						"masks":       ref("sam3_1", "masks"),
						"heatmap":     ref("anomalib_1", "heatmap"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "收紧后检测框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级 Mask", Type: PortMasks, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "anomalib_1"),
				edge("e2", "anomalib_1", HandleOut, "sam3_1"),
				edge("e3", "sam3_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_groundingdino_local",
		Order:       6,
		Name:        "GroundingDINO 开放词表零样本检测",
		Description: "无需 OK 正常样本与 VLM，直接按文本词表提示（scratch / dent / stain 等）零样本定位目标并输出检测框。",
		Category:    CategoryLocal,
		Tags:        []string{"纯本地", "无需 OK 图", "开放词表"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 64, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, true),
				},
				{
					ID: "gdino_1", Type: NodeGroundingDINO, Title: "GroundingDINO 检测",
					Position: Position{X: 480, Y: 200},
					Inputs: map[string]InputBinding{
						"image":  ref("start_1", "image"),
						"prompt": ref("start_1", "prompt"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "检测框列表", Type: PortBoxes, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 896, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("gdino_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终检测框", Type: PortBoxes, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "gdino_1"),
				edge("e2", "gdino_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_dinov2_vlm_sam3",
		Order:       7,
		Name:        "工业缺陷三段式闭环（DINOv2 → VLM → SAM 3）",
		Description: "经典工业质检全自动预标注流水线：DINOv2 提取异常候选框与热图 → VLM 结合正常参考图三栏对比剔除误报并归类 → SAM 3 生成像素级 Mask 并收紧边界框。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "VLM 复核", "三段闭环", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, true, false, false),
				},
				{
					ID: "dinov2_1", Type: NodeDINOv2, Title: "DINOv2 候选框提取",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"max_boxes": 3, "score_threshold": 0.45, "min_area": 120, "default_label": "defect"},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 对比复核与归类",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("dinov2_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"votes": 2, "workers": 4, "drop_rejected": true, "whole_image_mode": false,
						"hint": "正常边缘完整光滑；边缘缺口、裂纹、划痕、凹坑、明显污渍算缺陷，反光和均匀纹理不算。",
					},
				},
				{
					ID: "sam3_1", Type: NodeSAM3, Title: "SAM 3 掩码收紧",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("vlm_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1712, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("sam3_1", "boxes"),
						"masks":       ref("sam3_1", "masks"),
						"heatmap":     ref("dinov2_1", "heatmap"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终精修框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true},
						{Key: "heatmap", Label: "DINOv2 热力图", Type: PortHeatmap, Enabled: true},
						{Key: "verdicts", Label: "VLM 判定理由", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "dinov2_1"),
				edge("e2", "dinov2_1", HandleOut, "vlm_1"),
				edge("e3", "vlm_1", HandleOut, "sam3_1"),
				edge("e4", "sam3_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_open_vocab_vlm",
		Order:       8,
		Name:        "开放词表定位 + VLM 复核归类",
		Description: "无需 OK 正样本，先用 GroundingDINO 按词表提示快速检出候选区域，再由 VLM 审核剔除误报并完成精细类别命名。",
		Category:    CategoryVLM,
		Tags:        []string{"无需 OK 图", "VLM 复核", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, true, false, false),
				},
				{
					ID: "gdino_1", Type: NodeGroundingDINO, Title: "GroundingDINO 初检",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "检测框列表", Type: PortBoxes, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 审核确认",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("gdino_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"votes": 2, "workers": 4, "drop_rejected": true, "whole_image_mode": false,
						"hint": "确认检测框内是否为真实目标或缺陷，过滤误报并给出准确类别名称。",
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("vlm_1", "boxes"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终审核框", Type: PortBoxes, Enabled: true},
						{Key: "verdicts", Label: "审核依据", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "gdino_1"),
				edge("e2", "gdino_1", HandleOut, "vlm_1"),
				edge("e3", "vlm_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_parallel_ensemble_dag",
		Order:       9,
		Name:        "双路并行初检 + NMS 融合 + VLM 复核（DAG 示例）",
		Description: "展示 Dify 风格多路并行编排：DINOv2（未知异常）与 GroundingDINO（已知词表）并行检出候选框 → 多路结果合并执行 NMS 去重 → 检测框过滤 → VLM 终审。",
		Category:    CategoryDAG,
		Tags:        []string{"DAG 并行", "多路融合", "NMS", "VLM 复核"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 232},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(true, true, false, false),
				},
				{
					ID: "dinov2_1", Type: NodeDINOv2, Title: "DINOv2 未知异常",
					Position: Position{X: 464, Y: 64},
					Inputs: map[string]InputBinding{
						"image":      ref("start_1", "image"),
						"ok_samples": ref("start_1", "ok_samples"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"max_boxes": 5, "score_threshold": 0.42, "min_area": 100, "default_label": "anomaly"},
				},
				{
					ID: "gdino_1", Type: NodeGroundingDINO, Title: "GroundingDINO 已知缺陷",
					Position: Position{X: 464, Y: 368},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "检测框列表", Type: PortBoxes, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"caption": "scratch . dent . crack . stain", "box_threshold": 0.28, "text_threshold": 0.25, "max_boxes": 15},
				},
				{
					ID: "merge_1", Type: NodeResultMerge, Title: "多路 NMS 合并",
					Position: Position{X: 880, Y: 192},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("dinov2_1", "boxes"),
						"boxes_2": ref("gdino_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "合并后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "合并框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"strategy": "nms", "iou_threshold": 0.50, "label_conflict": "highest_score"},
				},
				{
					ID: "filter_1", Type: NodeBoxFilter, Title: "低分噪点过滤",
					Position: Position{X: 1296, Y: 224},
					Inputs: map[string]InputBinding{
						"boxes": ref("merge_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"min_score": 0.30, "max_score": 1.0, "min_area": 80, "max_boxes": 15, "drop_rejected": true},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 联合终审",
					Position: Position{X: 1712, Y: 192},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("filter_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"votes": 2, "workers": 4, "drop_rejected": true, "whole_image_mode": false, "hint": "综合多模型候选框做最终真假缺陷复核。"},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（联合输出）",
					Position: Position{X: 2128, Y: 208},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("vlm_1", "boxes"),
						"heatmap":     ref("dinov2_1", "heatmap"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终融合审核框", Type: PortBoxes, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "verdicts", Label: "VLM 审核结论", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "dinov2_1"),
				edge("e2", "start_1", HandleOut, "gdino_1"),
				edge("e3", "dinov2_1", HandleOut, "merge_1"),
				edge("e4", "gdino_1", HandleOut, "merge_1"),
				edge("e5", "merge_1", HandleOut, "filter_1"),
				edge("e6", "filter_1", HandleOut, "vlm_1"),
				edge("e7", "vlm_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_yolo_branch_dag",
		Order:       10,
		Name:        "YOLO 初检 + 条件分流 + VLM/SAM 3 精修（DAG 分支示例）",
		Description: "展示模型仓库 YOLO 与 IF/ELSE 多结束节点编排：YOLO 高速初检后经条件分支判断是否存在疑似框；有框走 VLM 复核 + SAM 3 像素精修，无框直接放行结束。",
		Category:    CategoryDAG,
		Tags:        []string{"YOLO", "IF/ELSE 分支", "多结束节点", "DAG"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 232},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, true, false, false),
				},
				{
					ID: "yolo_1", Type: NodeYOLO, Title: "YOLO 高速初检",
					Position: Position{X: 464, Y: 208},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "分割掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "目标数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"conf": 0.25, "iou": 0.45, "imgsz": 640, "max_det": 100},
				},
				{
					ID: "if_1", Type: NodeIfElse, Title: "检出目标分流",
					Position: Position{X: 880, Y: 216},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "分支命中结果", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_1",
								"source_node_id": "yolo_1",
								"source_output":  "box_count",
								"operator":       "gt",
								"value":          "0",
							},
						},
					},
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 复核疑似缺陷",
					Position: Position{X: 1296, Y: 64},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"boxes":        ref("yolo_1", "boxes"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核后检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"votes": 2, "workers": 4, "drop_rejected": true, "whole_image_mode": false, "hint": "复核 YOLO 检出的疑似缺陷框，剔除误报。"},
				},
				{
					ID: "sam3_1", Type: NodeSAM3, Title: "SAM 3 像素精修",
					Position: Position{X: 1712, Y: 72},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("vlm_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
				},
				{
					ID: "end_ng", Type: NodeEnd, Title: "结束（缺陷精修输出）",
					Position: Position{X: 2128, Y: 80},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("sam3_1", "boxes"),
						"masks":       ref("sam3_1", "masks"),
						"verdicts":    ref("vlm_1", "verdicts"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "精修缺陷框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "缺陷像素掩码", Type: PortMasks, Enabled: true},
						{Key: "verdicts", Label: "复核理由", Type: PortVerdict, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
				{
					ID: "end_ok", Type: NodeEnd, Title: "结束（OK 直通放行）",
					Position: Position{X: 1296, Y: 384},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "空框直通输出", Type: PortBoxes, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "structured_output"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "yolo_1"),
				edge("e2", "yolo_1", HandleOut, "if_1"),
				edge("e3", "if_1", HandleTrue, "vlm_1"),
				edge("e4", "vlm_1", HandleOut, "sam3_1"),
				edge("e5", "sam3_1", HandleOut, "end_ng"),
				edge("e6", "if_1", HandleFalse, "end_ok"),
			},
		},
	},
	{
		Key:         "builtin_llmdet_sam2_apache",
		Order:       11,
		Name:        "LLMDet + SAM 2.1 纯商用开放检测与分割",
		Description: "全链路 Apache-2.0 纯商用零样本方案：CVPR 2025 LLMDet 开放词表高召回检出目标，串联 Meta SAM 2.1 批量生成像素级 Mask 并收紧检测框。",
		Category:    CategoryLocal,
		Tags:        []string{"Apache-2.0", "LLMDet", "SAM 2.1", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, true),
				},
				{
					ID: "llmdet_1", Type: NodeLLMDet, Title: "LLMDet 开放检测",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":  ref("start_1", "image"),
						"prompt": ref("start_1", "prompt"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "检测框列表", Type: PortBoxes, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 25},
				},
				{
					ID: "sam2_1", Type: NodeSAM2, Title: "SAM 2.1 像素分割",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("llmdet_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true, "use_points": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("sam2_1", "boxes"),
						"masks":       ref("sam2_1", "masks"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终精修框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级 Mask", Type: PortMasks, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "llmdet_1"),
				edge("e2", "llmdet_1", HandleOut, "sam2_1"),
				edge("e3", "sam2_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_wevisone_allinone",
		Order:       12,
		Name:        "WeVisOne-VL 一体化语言检测与分割",
		Description: "腾讯 Apache-2.0 统一视觉大模型，内置 9.6M 像素解码器，单节点一步输出自然语言指代检测框与像素级 Mask，无需外接 SAM。",
		Category:    CategoryLocal,
		Tags:        []string{"Apache-2.0", "WeVisOne-VL", "一步分割", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 64, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, true),
				},
				{
					ID: "wevisone_1", Type: NodeWeVisOne, Title: "WeVisOne-VL 统一分割",
					Position: Position{X: 480, Y: 200},
					Inputs: map[string]InputBinding{
						"image":  ref("start_1", "image"),
						"prompt": ref("start_1", "prompt"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "定位框列表", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"task": "segmentation", "query": "defect, scratch, dent, stain", "max_boxes": 30, "tighten_boxes": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 896, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("wevisone_1", "boxes"),
						"masks":       ref("wevisone_1", "masks"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终检测框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级 Mask", Type: PortMasks, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "wevisone_1"),
				edge("e2", "wevisone_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_yoloe26_realtime",
		Order:       13,
		Name:        "YOLOE-26 实时开放词表检测与分割",
		Description: "Ultralytics 实时开放检测与实例分割流水线，单步毫秒级同时产出检测框与 Mask，支持文本词表、视觉示例框或免提示 4,585 类扫描。",
		Category:    CategoryLocal,
		Tags:        []string{"纯本地", "YOLOE-26", "实时分割", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 64, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, true),
				},
				{
					ID: "yoloe26_1", Type: NodeYOLOE26, Title: "YOLOE-26 检测与分割",
					Position: Position{X: 480, Y: 200},
					Inputs: map[string]InputBinding{
						"image":  ref("start_1", "image"),
						"prompt": ref("start_1", "prompt"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "检测框列表", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"prompt_mode": "text", "classes": []string{"defect", "scratch", "dent", "stain"}, "conf": 0.25, "iou": 0.50, "max_boxes": 30, "output_masks": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 896, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("yoloe26_1", "boxes"),
						"masks":       ref("yoloe26_1", "masks"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终检测框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级 Mask", Type: PortMasks, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "yoloe26_1"),
				edge("e2", "yoloe26_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_musc_zero_ok",
		Order:       14,
		Name:        "MuSc 零 OK 样本批量互评异常检测",
		Description: "MIT 许可零样本异常检测流水线：完全无需挑选 OK 正样本，通过批量图间互评直接输出像素级异常热力图与缺陷框。",
		Category:    CategoryLocal,
		Tags:        []string{"MIT", "零 OK 样本", "MuSc", "热力图", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 64, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, false),
				},
				{
					ID: "musc_1", Type: NodeMuSc, Title: "MuSc 零样本互评",
					Position: Position{X: 480, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{"r_list": []int{1, 3, 5}, "batch_size": 16, "score_threshold": 0.45, "min_area": 120, "max_boxes": 3, "default_label": "defect"},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 896, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("musc_1", "boxes"),
						"heatmap":     ref("musc_1", "heatmap"),
						"max_score":   ref("musc_1", "max_score"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终候选框", Type: PortBoxes, Enabled: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "musc_1"),
				edge("e2", "musc_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_vlm_direct_sam2",
		Order:       15,
		Name:        "VLM 中文直接定位 + SAM 2.1 像素精修",
		Description: "无需上游检测器与 OK 图：直接以中文自然语言指令调用 Qwen3.5 / Qwen3-VL / Gemma 4 产出目标框，再经 SAM 2.1 生成像素级 Mask 并收紧边界框。",
		Category:    CategoryVLM,
		Tags:        []string{"VLM 直接定位", "中文提示", "SAM 2.1", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（输入）",
					Position: Position{X: 48, Y: 200},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, true, false, false),
				},
				{
					ID: "vlm_1", Type: NodeVLM, Title: "VLM 中文直接定位",
					Position: Position{X: 464, Y: 200},
					Inputs: map[string]InputBinding{
						"image":        ref("start_1", "image"),
						"ok_reference": ref("start_1", "ok_reference"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核 / 定位检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mode": "detect", "detect_prompt": "请定位图中所有表面缺陷、划痕、凹坑、缺口或异物污渍", "coord_format": "auto", "workers": 4, "max_boxes": 20},
				},
				{
					ID: "sam2_1", Type: NodeSAM2, Title: "SAM 2.1 像素精修",
					Position: Position{X: 880, Y: 200},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("vlm_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "精修检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: true, Builtin: true},
						{Key: "mask_overlay", Label: "掩码叠加图", Type: PortImage, Enabled: false, Builtin: true},
					},
					Params: map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true, "use_points": true},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（输出）",
					Position: Position{X: 1296, Y: 200},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("sam2_1", "boxes"),
						"masks":       ref("sam2_1", "masks"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终精修框", Type: PortBoxes, Enabled: true},
						{Key: "masks", Label: "像素级 Mask", Type: PortMasks, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "vlm_1"),
				edge("e2", "vlm_1", HandleOut, "sam2_1"),
				edge("e3", "sam2_1", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_yolo_leak_triage",
		Order:       16,
		Name:        "YOLO 漏检挖掘与全量智能分层审图（自动工况分组 → YOLO 三桶分流 → 伪 OK 自举 DINOv2 + OpenCV → context_3img VLM）",
		Description: "面向「已有 YOLO 模型 + 少 OK 正样本 + 多工况混合」工业缺陷数据集的通用智能漏检挖掘与审图分流流水线：先按目录+视觉特征自动聚类工况子域，再以低阈值（conf=0.05）运行仓库 YOLO 模型分三桶——桶 A（≥0.25）由本地 VLM context_3img 复核只标存疑不删框；桶 B（0.05–0.25 灰带）由同域伪 OK 对照审核捞回漏检；桶 C（<0.05 零框池）分域 SubspaceAD 自动自举伪 OK 池（极少样本自动降级零 OK MuSc），并行运行 DINOv2-S/14 记忆库（去倒影）+ OpenCV 边缘崩缺/表面黑帽融合候选，经 VLM context_3img 终审标 Other 并自动汇总为 P0/P1/P2b/P2a/P3 五级风险分桶审图任务。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "YOLO 漏检挖掘", "少 OK 自举", "多工况分域", "context_3img VLM", "五桶审图", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（待审数据集）",
					Position: Position{X: 48, Y: 368},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, false),
				},
				{
					ID: "domain_1", Type: NodeDomainGroup, Title: "自动工况子域聚类",
					Position: Position{X: 464, Y: 344},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "目标图片（透传）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "domain_group", Label: "工况子域标签", Type: PortText, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"mode":                "folder_and_visual",
						"clusters_per_folder": 3,
						"max_clusters":        24,
						"min_cluster_size":    12,
						"size_weight":         0.35,
						"image_size":          224,
					},
				},
				{
					ID: "yolo_1", Type: NodeYOLO, Title: "YOLO 低阈值初筛 (conf=0.05)",
					Position: Position{X: 880, Y: 336},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "分割掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "目标数量", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "max_conf", Label: "最高置信度", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"conf":    0.05,
						"iou":     0.45,
						"imgsz":   640,
						"max_det": 100,
					},
				},
				{
					ID: "if_high", Type: NodeIfElse, Title: "桶 A 分流（conf ≥ 0.25）",
					Position: Position{X: 1296, Y: 344},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中高置信桶 A", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_high_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.25",
							},
						},
					},
				},
				{
					ID: "filter_a", Type: NodeBoxFilter, Title: "桶 A · 高置信过滤 (conf ≥ 0.25)",
					Position: Position{X: 1712, Y: 64},
					Inputs: map[string]InputBinding{
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.25,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     100,
						"drop_rejected": true,
					},
				},
				{
					ID: "if_gray", Type: NodeIfElse, Title: "桶 B 分流（0.05 ≤ conf < 0.25）",
					Position: Position{X: 1712, Y: 480},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中低置信灰带桶 B", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_gray_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.05",
							},
						},
					},
				},
				{
					ID: "dino_c", Type: NodeDINOv2, Title: "桶 C1 · 分域伪 OK 自举 DINOv2",
					Position: Position{X: 2128, Y: 560},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"method":               "memory_bank",
						"backbone":             "dinov2_vits14",
						"image_size":           518,
						"group_by":             "domain_group",
						"auto_bootstrap_ok":    true,
						"bootstrap_keep_ratio": 0.70,
						"bootstrap_min_ok":     20,
						"bootstrap_max_ok":     60,
						"bootstrap_fallback":   "musc",
						"de_reflection":        true,
						"calibration_mode":     "p99",
						"threshold_multiplier": 0.72,
						"box_source":           "heat",
						"heat_ratio":           0.55,
						"min_core_ratio":       0.20,
						"peak_window":          3,
						"max_boxes":            5,
						"min_area":             64,
						"default_label":        "Other",
					},
				},
				{
					ID: "cv_c", Type: NodeOpenCV, Title: "桶 C2 · OpenCV 边缘崩缺 + 表面黑帽",
					Position: Position{X: 2128, Y: 824},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "边缘与黑帽候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "side_edge_blackhat",
						"code":            prelabel.IndustrialSideEdgeBlackhatPyCode,
						"timeout_seconds": 30,
						"default_label":   "Other",
						"user_params": map[string]any{
							"blackhat_kernel":             15,
							"blackhat_thresh":             34,
							"min_area":                    28,
							"max_aspect_ratio":            6.0,
							"bottom_chamfer_exclude_frac": 0.08,
							"max_boxes":                   5,
							"label":                       "Other",
						},
					},
				},
				{
					ID: "merge_c", Type: NodeResultMerge, Title: "桶 C · 双路互补候选融合",
					Position: Position{X: 2544, Y: 680},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("dino_c", "boxes"),
						"boxes_2": ref("cv_c", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "融合漏检候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "融合像素掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "合并框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"strategy":         "nms",
						"iou_threshold":    0.45,
						"prefer_consensus": true,
						"label_conflict":   "highest_score",
						"default_label":    "Other",
						"enabled_inputs": map[string]bool{
							"boxes_1": true,
							"boxes_2": true,
						},
						"branch_labels": map[string]string{
							"boxes_1": "DINOv2 记忆库",
							"boxes_2": "OpenCV 边缘黑帽",
						},
					},
				},
				{
					ID: "vlm_a", Type: NodeVLM, Title: "桶 A · VLM 复核（只标存疑不删框）",
					Position: Position{X: 2960, Y: 64},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("filter_a", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     false,
						"preserve_labels":   true,
						"use_pseudo_ok_ref": true,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_b", Type: NodeVLM, Title: "桶 B · 灰带漏检 VLM 审核",
					Position: Position{X: 2960, Y: 360},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "确认漏检框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     true,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_c", Type: NodeVLM, Title: "桶 C · 漏检候选 VLM 终审",
					Position: Position{X: 2960, Y: 696},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("merge_c", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "确认漏检框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     true,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "merge_final", Type: NodeResultMerge, Title: "三桶结果汇聚与五级风险分桶",
					Position: Position{X: 3376, Y: 328},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("vlm_a", "boxes"),
						"boxes_2": ref("vlm_b", "boxes"),
						"boxes_3": ref("vlm_c", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "最终审图框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "融合像素掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "最终框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"strategy":     "concat",
						"triage_merge": true,
						"enabled_inputs": map[string]bool{
							"boxes_1": true,
							"boxes_2": true,
							"boxes_3": true,
						},
						"branch_labels": map[string]string{
							"boxes_1": "桶 A · YOLO 复核",
							"boxes_2": "桶 B · 灰带漏检",
							"boxes_3": "桶 C · 零框深挖",
						},
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（生成五桶智能审图任务）",
					Position: Position{X: 3792, Y: 408},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("merge_final", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终分桶检测框", Type: PortBoxes, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "domain_1"),
				edge("e2", "domain_1", HandleOut, "yolo_1"),
				edge("e3", "yolo_1", HandleOut, "if_high"),
				edge("e4", "if_high", HandleTrue, "filter_a"),
				edge("e5", "filter_a", HandleOut, "vlm_a"),
				edge("e6", "if_high", HandleFalse, "if_gray"),
				edge("e7", "if_gray", HandleTrue, "vlm_b"),
				edge("e8", "if_gray", HandleFalse, "dino_c"),
				edge("e9", "if_gray", HandleFalse, "cv_c"),
				edge("e10", "dino_c", HandleOut, "merge_c"),
				edge("e11", "cv_c", HandleOut, "merge_c"),
				edge("e12", "merge_c", HandleOut, "vlm_c"),
				edge("e13", "vlm_a", HandleOut, "merge_final"),
				edge("e14", "vlm_b", HandleOut, "merge_final"),
				edge("e15", "vlm_c", HandleOut, "merge_final"),
				edge("e16", "merge_final", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_yolo_leak_triage_plane",
		Order:       17,
		Name:        "YOLO 单模型平面/长侧多模态漏检挖掘与高效审图（黑帧拦截 + cam8 ROI → 64 簇分域 → 桶 A 0.65 门控 → DINOv2 + 白边后滤 → VLM 不删框）",
		Description: "面向「明场平面 + 暗场蓝光 + 大白背景剪影长侧（camera_8）+ 镜面反射双条长侧」多模态工业磁材/镀锌件数据集的单模型极速漏检挖掘与五桶审图流水线：先经 OpenCV 前处理拦截纯黑触发失败帧并对大白背景长侧执行紧致 ROI 裁剪（自动逆映射坐标回原图，其余 7 路相机零拷贝透传）；再以 max_clusters=64 / clusters_per_folder=4 分域聚类；单模型 YOLO（conf=0.05, imgsz=640）低阈值初筛后，桶 A 增加 max_conf≥0.65 置信度门控直通 P2a（仅 0.25–0.65 中置信送 vlm_a，省 88%+ VLM 算力）；桶 B 灰带由同域伪 OK 对照捞回漏检；桶 C 停用 side_edge_blackhat，采用分域伪 OK 自举 DINOv2-S/14（关闭去倒影、修复小域 MuSc 自适应阈值）+ 纯白背景偏移框后滤，并由桶 C VLM（drop_rejected=false，内置平面/长侧与镜面反射说明）将显著漏检置顶 P0、存疑微缺陷保全在 P1 而不埋入 P3_OK。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "平面/多模态", "YOLO 单模型", "camera_8 ROI", "桶 A 门控", "少 OK 自举", "五桶审图", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（多模态平面/长侧待审集）",
					Position: Position{X: 48, Y: 416},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, false),
				},
				{
					ID: "pre_roi", Type: NodeOpenCV, Title: "前处理 · 黑帧拦截 + camera_8 紧致 ROI",
					Position: Position{X: 464, Y: 368},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片（ROI / 透传）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "输出检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "is_black_frame", Label: "是否纯黑异常帧", Type: PortBoolean, Enabled: true, Builtin: false},
					},
					Params: map[string]any{
						"template_key":    "plane_cam8_roi_preprocess",
						"code":            prelabel.IndustrialPlaneCam8RoiPreprocessPyCode,
						"timeout_seconds": 30,
						"default_label":   "Other",
						"user_params": map[string]any{
							"black_frame_luma_thresh": 15.0,
							"white_luma_thresh":       235,
							"white_row_frac":          0.98,
							"min_top_white_frac":      0.55,
							"min_roi_trigger_height":  200,
							"edge_dark_frac":          0.15,
							"pad_x":                   24,
							"pad_top":                 18,
							"pad_bottom":              28,
							"min_roi_w":               64,
							"min_roi_h":               32,
						},
					},
				},
				{
					ID: "if_black", Type: NodeIfElse, Title: "纯黑触发失败帧拦截（is_black_frame）",
					Position: Position{X: 880, Y: 392},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否纯黑触发失败帧", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_black_frame",
								"source_node_id": "pre_roi",
								"source_output":  "is_black_frame",
								"operator":       "is_true",
								"value":          "",
							},
						},
					},
				},
				{
					ID: "filter_black", Type: NodeBoxFilter, Title: "异常拦截 · 纯黑帧隔离",
					Position: Position{X: 1296, Y: 48},
					Inputs: map[string]InputBinding{
						"boxes": ref("pre_roi", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     1.0,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     1,
						"drop_rejected": true,
					},
				},
				{
					ID: "domain_1", Type: NodeDomainGroup, Title: "自动工况子域聚类 (max=64, cpf=4)",
					Position: Position{X: 1296, Y: 392},
					Inputs: map[string]InputBinding{
						"image": ref("pre_roi", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "目标图片（透传）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "domain_group", Label: "工况子域标签", Type: PortText, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"mode":                "folder_and_visual",
						"clusters_per_folder": 4,
						"max_clusters":        64,
						"min_cluster_size":    12,
						"size_weight":         0.35,
						"image_size":          224,
					},
				},
				{
					ID: "yolo_1", Type: NodeYOLO, Title: "单模型 YOLO 低阈值初筛 (conf=0.05, 640)",
					Position: Position{X: 1712, Y: 384},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "分割掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "目标数量", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "max_conf", Label: "最高置信度", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"conf":    0.05,
						"iou":     0.45,
						"imgsz":   640,
						"max_det": 100,
					},
				},
				{
					ID: "if_high", Type: NodeIfElse, Title: "桶 A 分流（conf ≥ 0.25）",
					Position: Position{X: 2128, Y: 392},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中高置信桶 A", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_high_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.25",
							},
						},
					},
				},
				{
					ID: "if_a_gate", Type: NodeIfElse, Title: "桶 A 门控（conf ≥ 0.65 直通 P2a）",
					Position: Position{X: 2544, Y: 280},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否直通 P2a（跳过 VLM）", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_a_gate",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.65",
							},
						},
					},
				},
				{
					ID: "if_gray", Type: NodeIfElse, Title: "桶 B 分流（0.05 ≤ conf < 0.25）",
					Position: Position{X: 2544, Y: 664},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中低置信灰带桶 B", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_gray_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.05",
							},
						},
					},
				},
				{
					ID: "filter_a_high", Type: NodeBoxFilter, Title: "桶 A1 · 高信直通 P2a (conf ≥ 0.65)",
					Position: Position{X: 2960, Y: 128},
					Inputs: map[string]InputBinding{
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.25,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     100,
						"drop_rejected": true,
					},
				},
				{
					ID: "filter_a_mid", Type: NodeBoxFilter, Title: "桶 A2 · 中信过滤 (0.25 ≤ conf < 0.65)",
					Position: Position{X: 2960, Y: 384},
					Inputs: map[string]InputBinding{
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.25,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     100,
						"drop_rejected": true,
					},
				},
				{
					ID: "dino_c", Type: NodeDINOv2, Title: "桶 C · 分域伪 OK 自举 DINOv2-S/14",
					Position: Position{X: 2960, Y: 944},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"method":               "memory_bank",
						"backbone":             "dinov2_vits14",
						"image_size":           518,
						"group_by":             "domain_group",
						"auto_bootstrap_ok":    true,
						"bootstrap_keep_ratio": 0.70,
						"bootstrap_min_ok":     20,
						"bootstrap_max_ok":     60,
						"bootstrap_fallback":   "musc",
						"de_reflection":        false,
						"calibration_mode":     "p99",
						"threshold_multiplier": 0.72,
						"box_source":           "heat",
						"heat_ratio":           0.55,
						"min_core_ratio":       0.20,
						"peak_window":          3,
						"max_boxes":            5,
						"min_area":             64,
						"default_label":        "Other",
					},
				},
				{
					ID: "cv_white_filter", Type: NodeOpenCV, Title: "桶 C · 纯白背景偏移框后滤",
					Position: Position{X: 3376, Y: 936},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("dino_c", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "去白边候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":     "white_bg_box_filter",
						"code":             prelabel.IndustrialWhiteBgBoxFilterPyCode,
						"timeout_seconds":  30,
						"default_label":    "Other",
						"skip_if_no_boxes": true,
						"user_params": map[string]any{
							"white_luma_thresh": 235.0,
							"white_frac_thresh": 0.88,
							"std_thresh":        18.0,
							"fg_luma_thresh":    220.0,
							"max_fg_overlap":    0.15,
							"close_ksize":       9,
						},
					},
				},
				{
					ID: "vlm_a", Type: NodeVLM, Title: "桶 A2 · 中信 VLM 复核（只标存疑不删框）",
					Position: Position{X: 3792, Y: 384},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("filter_a_mid", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     false,
						"preserve_labels":   true,
						"use_pseudo_ok_ref": true,
						"object_context":    prelabel.PlaneMultiModalVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_b", Type: NodeVLM, Title: "桶 B · 灰带漏检 VLM 审核",
					Position: Position{X: 3792, Y: 664},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "确认漏检框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     true,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"object_context":    prelabel.PlaneMultiModalVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_c", Type: NodeVLM, Title: "桶 C · VLM 优先级排序（升 P0 / 存疑进 P1 不删框）",
					Position: Position{X: 3792, Y: 944},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("cv_white_filter", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "分级漏检候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     false,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"object_context":    prelabel.PlaneMultiModalVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "merge_final", Type: NodeResultMerge, Title: "五路结果汇聚与五级风险分桶",
					Position: Position{X: 4208, Y: 304},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("filter_a_high", "boxes"),
						"boxes_2": ref("vlm_a", "boxes"),
						"boxes_3": ref("vlm_b", "boxes"),
						"boxes_4": ref("vlm_c", "boxes"),
						"boxes_5": ref("filter_black", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "最终审图框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "融合像素掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "最终框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"strategy":     "concat",
						"triage_merge": true,
						"enabled_inputs": map[string]bool{
							"boxes_1": true,
							"boxes_2": true,
							"boxes_3": true,
							"boxes_4": true,
							"boxes_5": true,
						},
						"branch_labels": map[string]string{
							"boxes_1": "桶 A1 · 高信直通 P2a",
							"boxes_2": "桶 A2 · 中信 VLM 复核",
							"boxes_3": "桶 B · 灰带漏检",
							"boxes_4": "桶 C · 零框深挖",
							"boxes_5": "异常拦截 · 纯黑帧",
						},
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（生成五桶智能审图任务）",
					Position: Position{X: 4624, Y: 400},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("merge_final", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终分桶检测框", Type: PortBoxes, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "pre_roi"),
				edge("e2", "pre_roi", HandleOut, "if_black"),
				edge("e3", "if_black", HandleTrue, "filter_black"),
				edge("e4", "if_black", HandleFalse, "domain_1"),
				edge("e5", "domain_1", HandleOut, "yolo_1"),
				edge("e6", "yolo_1", HandleOut, "if_high"),
				edge("e7", "if_high", HandleTrue, "if_a_gate"),
				edge("e8", "if_a_gate", HandleTrue, "filter_a_high"),
				edge("e9", "if_a_gate", HandleFalse, "filter_a_mid"),
				edge("e10", "filter_a_mid", HandleOut, "vlm_a"),
				edge("e11", "if_high", HandleFalse, "if_gray"),
				edge("e12", "if_gray", HandleTrue, "vlm_b"),
				edge("e13", "if_gray", HandleFalse, "dino_c"),
				edge("e14", "dino_c", HandleOut, "cv_white_filter"),
				edge("e15", "cv_white_filter", HandleOut, "vlm_c"),
				edge("e16", "filter_a_high", HandleOut, "merge_final"),
				edge("e17", "vlm_a", HandleOut, "merge_final"),
				edge("e18", "vlm_b", HandleOut, "merge_final"),
				edge("e19", "vlm_c", HandleOut, "merge_final"),
				edge("e20", "filter_black", HandleOut, "merge_final"),
				edge("e21", "merge_final", HandleOut, "end_1"),
			},
		},
	},
	{
		Key:         "builtin_yolo_leak_triage_blued_plane",
		Order:       18,
		Name:        "YOLO 发蓝正面专版漏检挖掘与五桶审图（分文件夹未裁剪 ROI → 叶目录分域 → 桶 A 0.75 门控 → 仿射摆正与逆矩阵还原 → 零框 VLM 整图兜底）",
		Description: "面向「样机发蓝正面四路相机（暗场蓝边黑底 camera_11/12 含玻璃盘划痕与 2448×800 未裁剪大图 + 明场白底倾斜 camera_13/14 + 断片短件）」专用的智能漏检挖掘与五桶审图流水线：先由 OpenCV 按文件夹成像特性拦截纯黑异常帧并仅对未裁剪大图执行紧致 ROI 裁剪（已裁剪与多件图零拷贝透传）；按相机末级叶目录合并分域（folder_key_mode=leaf，跨时段合并同一相机并隔离多件图）；样机平面 YOLO（conf=0.05, imgsz=640）低阈值初筛后，桶 A 采用跨材质保守门控（max_conf≥0.75 直通 P2a，0.25–0.75 送 VLM 复核不删框）；桶 B 灰带经同域伪 OK 审核捞回漏检；桶 C 在进入 DINOv2 前执行分文件夹 2D 仿射旋转摆正 + 留 10px 边距紧致裁剪（多件图独立分域保护），由 DINOv2-S/14 在摆正工件图上执行精确 token 级 Leave-One-Out 伪 OK 自举（P95 校准）与 patch 级 MuSc 异常定位，提交结果时自动通过复合逆矩阵将框与热力图精确还原回原图坐标；再经双模态空背景偏移框后滤与专用发蓝正面 VLM 终审（drop_rejected=false + whole_image_mode=true 零框整图复核，显著升 P0、存疑与多件异常保全在 P1），最终人工审核与训练严格基于原图。",
		Category:    CategoryVLM,
		Tags:        []string{"推荐", "发蓝正面专版", "仿射矫正与逆映射", "分文件夹前处理", "桶 A 0.75 门控", "五桶审图", "可直连预标注"},
		Graph: Graph{
			Version: 1,
			Nodes: []Node{
				{
					ID: "start_1", Type: NodeStart, Title: "开始（发蓝正面四路相机待审集）",
					Position: Position{X: 48, Y: 416},
					Inputs:   map[string]InputBinding{},
					Outputs:  startOutputs(false, false, false, false),
				},
				{
					ID: "pre_crop", Type: NodeOpenCV, Title: "前处理 · 黑帧拦截 + 分文件夹未裁剪 ROI",
					Position: Position{X: 464, Y: 368},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片（未裁剪 ROI / 透传）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "输出检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "is_black_frame", Label: "是否纯黑异常帧", Type: PortBoolean, Enabled: true, Builtin: false},
					},
					Params: map[string]any{
						"template_key":    "blued_plane_uncrop_preprocess",
						"code":            prelabel.IndustrialBluedPlaneUncropPyCode,
						"timeout_seconds": 30,
						"default_label":   "Other",
						"user_params": map[string]any{
							"black_frame_luma_thresh": 10.0,
							"black_frame_p99_thresh":  35.0,
							"bright_bg_thresh":        180.0,
							"min_trigger_height":      420,
							"min_trigger_width":       1150,
							"max_fg_area_frac":        0.55,
							"max_crop_area_frac":      0.82,
							"pad_x":                   28,
							"pad_y":                   24,
							"min_roi_w":               64,
							"min_roi_h":               32,
						},
					},
				},
				{
					ID: "if_black", Type: NodeIfElse, Title: "纯黑触发失败帧拦截（is_black_frame）",
					Position: Position{X: 880, Y: 392},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否纯黑触发失败帧", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_black_frame",
								"source_node_id": "pre_crop",
								"source_output":  "is_black_frame",
								"operator":       "is_true",
								"value":          "",
							},
						},
					},
				},
				{
					ID: "filter_black", Type: NodeBoxFilter, Title: "异常拦截 · 纯黑帧隔离",
					Position: Position{X: 1296, Y: 48},
					Inputs: map[string]InputBinding{
						"boxes": ref("pre_crop", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     1.0,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     1,
						"drop_rejected": true,
					},
				},
				{
					ID: "domain_1", Type: NodeDomainGroup, Title: "自动工况子域聚类（按相机叶目录合并 · max=16）",
					Position: Position{X: 1296, Y: 392},
					Inputs: map[string]InputBinding{
						"image": ref("pre_crop", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "目标图片（透传）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "domain_group", Label: "工况子域标签", Type: PortText, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"mode":                "folder_and_visual",
						"folder_key_mode":     "leaf",
						"clusters_per_folder": 2,
						"max_clusters":        16,
						"min_cluster_size":    25,
						"size_weight":         0.45,
						"image_size":          224,
					},
				},
				{
					ID: "yolo_1", Type: NodeYOLO, Title: "样机平面 YOLO 低阈值初筛 (conf=0.05, 640)",
					Position: Position{X: 1712, Y: 384},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "YOLO 检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "分割掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "目标数量", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "max_conf", Label: "最高置信度", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"conf":    0.05,
						"iou":     0.45,
						"imgsz":   640,
						"max_det": 100,
					},
				},
				{
					ID: "if_high", Type: NodeIfElse, Title: "桶 A 分流（conf ≥ 0.25）",
					Position: Position{X: 2128, Y: 392},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中高置信桶 A", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_high_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.25",
							},
						},
					},
				},
				{
					ID: "if_a_gate", Type: NodeIfElse, Title: "桶 A 门控（conf ≥ 0.75 直通 P2a）",
					Position: Position{X: 2544, Y: 280},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否直通 P2a（跳过 VLM）", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_a_gate",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.75",
							},
						},
					},
				},
				{
					ID: "if_gray", Type: NodeIfElse, Title: "桶 B 分流（0.05 ≤ conf < 0.25）",
					Position: Position{X: 2544, Y: 664},
					Inputs:   map[string]InputBinding{},
					Outputs: []NodeOutputField{
						{Key: "matched", Label: "是否命中低置信灰带桶 B", Type: PortBoolean, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"logical_operator": "and",
						"conditions": []map[string]any{
							{
								"id":             "cond_gray_conf",
								"source_node_id": "yolo_1",
								"source_output":  "max_conf",
								"operator":       "gte",
								"value":          "0.05",
							},
						},
					},
				},
				{
					ID: "filter_a_high", Type: NodeBoxFilter, Title: "桶 A1 · 高信直通 P2a (conf ≥ 0.75)",
					Position: Position{X: 2960, Y: 128},
					Inputs: map[string]InputBinding{
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.25,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     100,
						"drop_rejected": true,
					},
				},
				{
					ID: "filter_a_mid", Type: NodeBoxFilter, Title: "桶 A2 · 中信过滤 (0.25 ≤ conf < 0.75)",
					Position: Position{X: 2960, Y: 384},
					Inputs: map[string]InputBinding{
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "保留检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "rejected_boxes", Label: "被滤除框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "保留框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"min_score":     0.25,
						"max_score":     1.0,
						"min_area":      0,
						"min_box_frac":  0.0,
						"max_box_frac":  1.0,
						"nms_iou":       0.0,
						"contain_thr":   0.0,
						"max_boxes":     100,
						"drop_rejected": true,
					},
				},
				{
					ID: "rectify_c", Type: NodeOpenCV, Title: "桶 C · 分文件夹仿射摆正与紧致裁剪",
					Position: Position{X: 2960, Y: 944},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "摆正后工件图（含 3×3 变换矩阵）", Type: PortImage, Enabled: true, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "输出检测框", Type: PortBoxes, Enabled: false, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":    "blued_plane_rectify",
						"code":            prelabel.IndustrialBluedPlaneRectifyPyCode,
						"timeout_seconds": 30,
						"default_label":   "Other",
						"user_params": map[string]any{
							"bright_bg_thresh": 180.0,
							"pad_px":           10,
							"max_angle_deg":    15.0,
							"min_angle_deg":    0.15,
						},
					},
				},
				{
					ID: "dino_c", Type: NodeDINOv2, Title: "桶 C · 矫正后分域伪 OK 自举 DINOv2-S/14",
					Position: Position{X: 3376, Y: 944},
					Inputs: map[string]InputBinding{
						"image": ref("rectify_c", "image"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "候选缺陷框（自动逆矩阵还原原图）", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "heatmap", Label: "异常热力图（自动逆变换原图）", Type: PortHeatmap, Enabled: true, Builtin: true},
						{Key: "max_score", Label: "最高异常分", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"method":                "memory_bank",
						"backbone":              "dinov2_vits14",
						"image_size":            518,
						"group_by":              "domain_group",
						"folder_key_mode":       "leaf",
						"auto_bootstrap_ok":     true,
						"bootstrap_keep_ratio":  0.70,
						"bootstrap_min_ok":      20,
						"bootstrap_max_ok":      60,
						"bootstrap_fallback":    "musc",
						"musc_threshold_mode":   "patch",
						"musc_patch_percentile": 99.5,
						"musc_patch_p95_mult":   1.5,
						"musc_min_threshold":    0.12,
						"de_reflection":         false,
						"calibration_mode":      "p95",
						"threshold_multiplier":  0.72,
						"box_source":            "heat",
						"heat_ratio":            0.55,
						"min_core_ratio":        0.20,
						"peak_window":           3,
						"max_boxes":             5,
						"min_area":              64,
						"default_label":         "Other",
					},
				},
				{
					ID: "cv_bg_filter", Type: NodeOpenCV, Title: "桶 C · 双模态空背景偏移框后滤",
					Position: Position{X: 3792, Y: 936},
					Inputs: map[string]InputBinding{
						"image": ref("start_1", "image"),
						"boxes": ref("dino_c", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "image", Label: "处理后图片", Type: PortImage, Enabled: false, Builtin: true},
						{Key: "ok_samples", Label: "预处理 OK 图集", Type: PortImageList, Enabled: false, Builtin: true},
						{Key: "boxes", Label: "去空背景候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "像素级掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "heatmap", Label: "异常热力图", Type: PortHeatmap, Enabled: false, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "max_score", Label: "最高得分", Type: PortNumber, Enabled: true, Builtin: true},
						{Key: "box_count", Label: "输出框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"template_key":     "blued_plane_bg_box_filter",
						"code":             prelabel.IndustrialBluedPlaneBgBoxFilterPyCode,
						"timeout_seconds":  30,
						"default_label":    "Other",
						"skip_if_no_boxes": true,
						"user_params": map[string]any{
							"bright_bg_thresh":  180.0,
							"white_luma_thresh": 235.0,
							"white_frac_thresh": 0.88,
							"std_thresh":        18.0,
							"fg_luma_thresh":    220.0,
							"max_fg_overlap":    0.15,
							"edge_protect_pad":  6,
							"close_ksize":       9,
						},
					},
				},
				{
					ID: "vlm_a", Type: NodeVLM, Title: "桶 A2 · 中信 VLM 复核（只标存疑不删框）",
					Position: Position{X: 4208, Y: 384},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("filter_a_mid", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "审核检测框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     false,
						"preserve_labels":   true,
						"use_pseudo_ok_ref": true,
						"object_context":    prelabel.BluedPlaneVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_b", Type: NodeVLM, Title: "桶 B · 灰带漏检 VLM 审核",
					Position: Position{X: 4208, Y: 664},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("yolo_1", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "确认漏检框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: false, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     true,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"object_context":    prelabel.BluedPlaneVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "vlm_c", Type: NodeVLM, Title: "桶 C · VLM 优先级排序与零框整图兜底（升 P0 / 存疑进 P1）",
					Position: Position{X: 4208, Y: 944},
					Inputs: map[string]InputBinding{
						"image": ref("domain_1", "image"),
						"boxes": ref("cv_bg_filter", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "分级漏检候选框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "verdicts", Label: "逐框审核结论", Type: PortVerdict, Enabled: true, Builtin: true},
						{Key: "points", Label: "目标点位", Type: PortPoints, Enabled: false, Builtin: true},
						{Key: "image_verdict", Label: "整图 OK/NG 判定", Type: PortVerdict, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"mode":              "review",
						"review_protocol":   "context_3img",
						"crop_expand":       3.0,
						"min_crop_px":       140,
						"drop_rejected":     false,
						"whole_image_mode":  true,
						"fixed_label":       "Other",
						"use_pseudo_ok_ref": true,
						"hint":              prelabel.BluedPlaneWholeImageHint,
						"object_context":    prelabel.BluedPlaneVLMContext,
						"disable_thinking":  true,
						"cloud_mode":        "off",
						"votes":             1,
						"workers":           6,
					},
				},
				{
					ID: "merge_final", Type: NodeResultMerge, Title: "五路结果汇聚与五级风险分桶",
					Position: Position{X: 4624, Y: 304},
					Inputs: map[string]InputBinding{
						"boxes_1": ref("filter_a_high", "boxes"),
						"boxes_2": ref("vlm_a", "boxes"),
						"boxes_3": ref("vlm_b", "boxes"),
						"boxes_4": ref("vlm_c", "boxes"),
						"boxes_5": ref("filter_black", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "boxes", Label: "最终审图框", Type: PortBoxes, Enabled: true, Builtin: true},
						{Key: "masks", Label: "融合像素掩码", Type: PortMasks, Enabled: false, Builtin: true},
						{Key: "box_count", Label: "最终框数量", Type: PortNumber, Enabled: true, Builtin: true},
					},
					Params: map[string]any{
						"strategy":     "concat",
						"triage_merge": true,
						"enabled_inputs": map[string]bool{
							"boxes_1": true,
							"boxes_2": true,
							"boxes_3": true,
							"boxes_4": true,
							"boxes_5": true,
						},
						"branch_labels": map[string]string{
							"boxes_1": "桶 A1 · 高信直通 P2a",
							"boxes_2": "桶 A2 · 中信 VLM 复核",
							"boxes_3": "桶 B · 灰带漏检",
							"boxes_4": "桶 C · 矫正 DINOv2 深挖",
							"boxes_5": "异常拦截 · 纯黑帧",
						},
					},
				},
				{
					ID: "end_1", Type: NodeEnd, Title: "结束（生成原图五桶智能审图任务）",
					Position: Position{X: 5040, Y: 400},
					Inputs: map[string]InputBinding{
						"final_boxes": ref("merge_final", "boxes"),
					},
					Outputs: []NodeOutputField{
						{Key: "final_boxes", Label: "最终分桶检测框（原图坐标）", Type: PortBoxes, Enabled: true},
					},
					Params: map[string]any{"sink_mode": "review_task"},
				},
			},
			Edges: []Edge{
				edge("e1", "start_1", HandleOut, "pre_crop"),
				edge("e2", "pre_crop", HandleOut, "if_black"),
				edge("e3", "if_black", HandleTrue, "filter_black"),
				edge("e4", "if_black", HandleFalse, "domain_1"),
				edge("e5", "domain_1", HandleOut, "yolo_1"),
				edge("e6", "yolo_1", HandleOut, "if_high"),
				edge("e7", "if_high", HandleTrue, "if_a_gate"),
				edge("e8", "if_a_gate", HandleTrue, "filter_a_high"),
				edge("e9", "if_a_gate", HandleFalse, "filter_a_mid"),
				edge("e10", "filter_a_mid", HandleOut, "vlm_a"),
				edge("e11", "if_high", HandleFalse, "if_gray"),
				edge("e12", "if_gray", HandleTrue, "vlm_b"),
				edge("e13", "if_gray", HandleFalse, "rectify_c"),
				edge("e14", "rectify_c", HandleOut, "dino_c"),
				edge("e15", "dino_c", HandleOut, "cv_bg_filter"),
				edge("e16", "cv_bg_filter", HandleOut, "vlm_c"),
				edge("e17", "filter_a_high", HandleOut, "merge_final"),
				edge("e18", "vlm_a", HandleOut, "merge_final"),
				edge("e19", "vlm_b", HandleOut, "merge_final"),
				edge("e20", "vlm_c", HandleOut, "merge_final"),
				edge("e21", "filter_black", HandleOut, "merge_final"),
				edge("e22", "merge_final", HandleOut, "end_1"),
			},
		},
	},
}

// BuiltinTemplateSpecs returns a shallow copy of the authoritative system built-in templates.
func BuiltinTemplateSpecs() []BuiltinTemplateSpec {
	return slices.Clone(builtinTemplateSpecs)
}

// EnsureBuiltinTemplates idempotently inserts or refreshes all system built-in
// AI pipeline templates without modifying any user-created custom templates.
func (s *Service) EnsureBuiltinTemplates(ctx context.Context) error {
	if s.db == nil {
		return nil
	}
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return fmt.Errorf("begin ensure builtin pipeline templates: %w", err)
	}
	defer tx.Rollback(ctx)

	for _, spec := range builtinTemplateSpecs {
		graph := NormalizeGraph(spec.Graph)
		val := ValidateGraph(graph)
		modelKeys := ExtractModelKeys(graph, val.TopologicalOrder)
		graphJSON, err := json.Marshal(graph)
		if err != nil {
			return fmt.Errorf("marshal builtin pipeline %q: %w", spec.Key, err)
		}

		var existingID int64
		lookupErr := tx.QueryRow(ctx,
			`SELECT id FROM ai_pipeline_templates WHERE builtin_key = $1 FOR UPDATE`,
			spec.Key,
		).Scan(&existingID)
		if lookupErr != nil && !errors.Is(lookupErr, pgx.ErrNoRows) {
			return fmt.Errorf("lookup builtin pipeline %q: %w", spec.Key, lookupErr)
		}
		notFound := errors.Is(lookupErr, pgx.ErrNoRows)

		name, err := resolveBuiltinPipelineName(ctx, tx, spec.Name, spec.Key, existingID)
		if err != nil {
			return fmt.Errorf("resolve builtin pipeline name %q: %w", spec.Key, err)
		}

		if notFound {
			if _, err := tx.Exec(ctx, `INSERT INTO ai_pipeline_templates (
					name, description, category, tags, graph,
					is_builtin, builtin_key, builtin_order,
					node_count, is_valid, prelabel_compatible, model_keys
				) VALUES ($1, $2, $3, $4, $5, true, $6, $7, $8, $9, $10, $11)`,
				name, spec.Description, spec.Category, spec.Tags, graphJSON,
				spec.Key, spec.Order,
				len(graph.Nodes), val.Valid, val.PrelabelCompatible, modelKeys,
			); err != nil {
				return fmt.Errorf("insert builtin pipeline %q: %w", spec.Key, err)
			}
			continue
		}

		if _, err := tx.Exec(ctx, `UPDATE ai_pipeline_templates
			SET name = $1, description = $2, category = $3, tags = $4, graph = $5,
				builtin_order = $6, node_count = $7, is_valid = $8,
				prelabel_compatible = $9, model_keys = $10
			WHERE id = $11`,
			name, spec.Description, spec.Category, spec.Tags, graphJSON,
			spec.Order, len(graph.Nodes), val.Valid, val.PrelabelCompatible, modelKeys, existingID,
		); err != nil {
			return fmt.Errorf("sync builtin pipeline %q: %w", spec.Key, err)
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return fmt.Errorf("commit ensure builtin pipeline templates: %w", err)
	}
	return nil
}

func resolveBuiltinPipelineName(ctx context.Context, tx pgx.Tx, baseName, key string, selfID int64) (string, error) {
	candidates := []string{
		baseName,
		baseName + "（系统内置）",
		fmt.Sprintf("%s（系统内置-%s）", baseName, key),
	}
	for _, cand := range candidates {
		var conflictID int64
		err := tx.QueryRow(ctx,
			`SELECT id FROM ai_pipeline_templates WHERE lower(name) = lower($1) AND id <> $2`,
			cand, selfID,
		).Scan(&conflictID)
		if errors.Is(err, pgx.ErrNoRows) {
			return cand, nil
		}
		if err != nil {
			return "", err
		}
	}
	return candidates[len(candidates)-1], nil
}
