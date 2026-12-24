package prelabel

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// ModelCatalog lists all 11 supported pre-annotation models.
var ModelCatalog = []ModelSpec{
	{
		Key:               ModelDINOv2,
		Name:              "DINOv2 / SubspaceAD 异常检测",
		Category:          "anomaly",
		Description:       "支持 SubspaceAD PCA 子空间重构残差（CVPR 2026，极简高效且支持批量零样本）与传统特征记忆库两种模式，基于 DINOv2（可选 DINOv3）生成像素级异常热图与候选缺陷框。",
		Execution:         "trainer",
		Venv:              "prelabel-core",
		License:           "Apache-2.0",
		NeedsOKSamples:    true,
		SupportsBatchMode: true,
		ProducesBoxes:     true,
		ProducesHeatmaps:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vits14_pretrain.pth",
				IsDir:       false,
				Description: "DINOv2 ViT-S/14 预训练权重（纯 Apache-2.0 默认骨干）",
				ApproxSize:  "85 MB",
				DownloadURL: "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
			},
		},
		DownloadHint: "curl -fL -o /data/prelabel/models/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
		DefaultParams: map[string]any{
			"method":               "subspacead",
			"backbone":             "dinov2_vits14",
			"image_size":           518,
			"pca_ev":               0.99,
			"batch_zero_shot":      false,
			"auto_calibrate":       true,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "heat",
			"heat_ratio":           0.55,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    5,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            3,
			"score_threshold":      0.45,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Key:               ModelDINOv3,
		Name:              "DINOv3 异常检测与特征骨干",
		Category:          "anomaly",
		Description:       "基于 Meta DINOv3 ViT-S/16（lvd1689m，支持 safetensors 目录与保纵横比 letterbox 预处理），提供高精度局部缺陷定位、OK 样本库离群净化及与 DINOv2 互补的双骨干建模底座。",
		Execution:         "trainer",
		Venv:              "prelabel-core",
		License:           "DINOv3",
		NeedsOKSamples:    true,
		SupportsBatchMode: true,
		ProducesBoxes:     true,
		ProducesHeatmaps:  true,
		Weights: []WeightFileSpec{
			{
				Path:         "dinov3-vits16",
				IsDir:        true,
				Alternatives: []string{"dinov3_vits16_timm", "dinov3_vits16_pretrain.pth"},
				Description:  "DINOv3 ViT-S/16 预训练权重目录（含 model.safetensors 与 config.json）",
				ApproxSize:   "83 MB",
				HFRepo:       "timm/vit_small_patch16_dinov3.lvd1689m",
			},
			{
				Path:         "dinov3-vitb16",
				IsDir:        true,
				Optional:     true,
				Alternatives: []string{"dinov3_vitb16_timm", "dinov3_vitb16_pretrain.pth"},
				Description:  "可选：DINOv3 ViT-B/16 大骨干权重目录（手动放置后可用于高精度模式）",
				ApproxSize:   "343 MB",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download timm/vit_small_patch16_dinov3.lvd1689m --local-dir /data/prelabel/models/dinov3-vits16",
		DefaultParams: map[string]any{
			"method":               "memory_bank",
			"backbone":             "dinov3_vits16",
			"resize_mode":          "letterbox",
			"image_size":           512,
			"pca_ev":               0.99,
			"batch_zero_shot":      false,
			"auto_calibrate":       true,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "heat",
			"heat_ratio":           0.55,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    5,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            3,
			"score_threshold":      0.45,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Key:              ModelAnomalib,
		Name:             "Anomalib 工业异常检测",
		Category:         "anomaly",
		Description:      "工业级异常检测套件，真正按所选算法分发执行 PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA，利用 OK 正样本建库、自动校准原始分阈值并输出高精度异常热力图与缺陷框。",
		Execution:        "trainer",
		Venv:             "prelabel-anomalib",
		License:          "Apache-2.0",
		NeedsOKSamples:   true,
		ProducesBoxes:    true,
		ProducesHeatmaps: true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vitb14_timm",
				IsDir:       true,
				Description: "DINOv2 ViT-B/14 骨干权重目录（与 MuSc 共享，免重复下载）",
				ApproxSize:  "330 MB",
				HFRepo:      "timm/vit_base_patch14_dinov2.lvd142m",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download timm/vit_base_patch14_dinov2.lvd142m --local-dir /data/prelabel/models/dinov2_vitb14_timm",
		DefaultParams: map[string]any{
			"algorithm":            "patchcore",
			"image_size":           518,
			"auto_calibrate":       true,
			"calibration_mode":     "p99",
			"threshold_multiplier": 1.0,
			"box_source":           "mask",
			"heat_ratio":           0.55,
			"peak_window":          3,
			"aug_filter":           "none",
			"aug_filter_kernel":    5,
			"align_impl":           "none",
			"group_by":             "none",
			"auto_bootstrap_ok":    false,
			"bootstrap_keep_ratio": 0.70,
			"bootstrap_min_ok":     20,
			"bootstrap_max_ok":     60,
			"bootstrap_fallback":   "musc",
			"de_reflection":        false,
			"max_boxes":            2,
			"score_threshold":      0.50,
			"min_area":             120,
			"default_label":        "defect",
		},
	},
	{
		Key:               ModelMuSc,
		Name:              "MuSc 零样本互评异常检测",
		Category:          "anomaly",
		Description:       "ICLR 2024 / TPAMI 2026 零样本工业异常检测（MIT 许可），完全无需 OK 正样本。通过多尺度邻域聚合（LNAMD）与批量图间互评打分（MSM + RsCIN）从同批次未标注图中直接定位异常区域与热力图，复用 DINOv2 ViT-B/14 权重零额外体积。",
		Execution:         "trainer",
		Venv:              "prelabel-core",
		License:           "MIT",
		NeedsOKSamples:    false,
		SupportsBatchMode: true,
		ProducesBoxes:     true,
		ProducesHeatmaps:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vitb14_timm",
				IsDir:       true,
				Description: "DINOv2 ViT-B/14 骨干权重目录（与 Anomalib 共享，零额外权重）",
				ApproxSize:  "330 MB",
				HFRepo:      "timm/vit_base_patch14_dinov2.lvd142m",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download timm/vit_base_patch14_dinov2.lvd142m --local-dir /data/prelabel/models/dinov2_vitb14_timm",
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
		Key:            ModelLLMDet,
		Name:           "LLMDet 开放词表检测",
		Category:       "detection",
		Description:    "CVPR 2025 Highlight 开放词表目标检测器（Apache-2.0），通过大语言模型协同训练显著提升长尾与罕见缺陷召回率（LVIS 较 GroundingDINO 提升 6~10 AP），原生 transformers 运行。",
		Execution:      "trainer",
		Venv:           "prelabel-core",
		License:        "Apache-2.0",
		NeedsOKSamples: false,
		ProducesBoxes:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "llmdet",
				IsDir:       true,
				Description: "LLMDet-Tiny HuggingFace 权重目录（亦兼容 llmdet_base / llmdet_large）",
				ApproxSize:  "690 MB",
				HFRepo:      "iSEE-Laboratory/llmdet_tiny",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download iSEE-Laboratory/llmdet_tiny --local-dir /data/prelabel/models/llmdet",
		DefaultParams: map[string]any{
			"caption":        "defect . scratch . dent . stain",
			"box_threshold":  0.30,
			"text_threshold": 0.25,
			"max_boxes":      25,
		},
	},
	{
		Key:            ModelGroundingDINO,
		Name:           "GroundingDINO 开放词表检测",
		Category:       "detection",
		Description:    "按英文/词表文本提示（如 scratch . dent . stain）进行零样本目标检测，适用于零部件定位或已知缺陷类型初筛。",
		Execution:      "trainer",
		Venv:           "prelabel-core",
		License:        "Apache-2.0",
		NeedsOKSamples: false,
		ProducesBoxes:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "groundingdino_swint_ogc.pth",
				IsDir:       false,
				Description: "GroundingDINO Swin-T 检测权重",
				ApproxSize:  "662 MB",
				DownloadURL: "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
			},
			{
				Path:        "bert-base-uncased",
				IsDir:       true,
				Description: "BERT-base-uncased 文本编码器目录",
				ApproxSize:  "421 MB",
				HFRepo:      "google-bert/bert-base-uncased",
			},
		},
		DownloadHint: "将 groundingdino_swint_ogc.pth 与 bert-base-uncased/ 放置于 /data/prelabel/models/ 下（亦兼容 HuggingFace IDEA-Research/grounding-dino-tiny 目录）。",
		DefaultParams: map[string]any{
			"caption":        "defect . scratch . dent . stain",
			"box_threshold":  0.30,
			"text_threshold": 0.25,
			"max_boxes":      20,
		},
	},
	{
		Key:                  ModelYOLOE26,
		Name:                 "YOLOE-26 实时开放检测与分割",
		Category:             "detection",
		Description:          "2026 Ultralytics 实时开放词表检测与实例分割模型（单步同时产出检测框与像素级 Mask），支持文本提示（Text）、视觉示例框提示（SAVPE Visual Prompt）与 4,585 类免提示（Prompt-Free）三种模式。",
		Execution:            "trainer",
		Venv:                 "prelabel-core",
		License:              "AGPL-3.0",
		CommercialRestricted: true,
		LicenseWarning:       "YOLOE-26 采用 AGPL-3.0 许可：企业内部自用或开源项目免费；闭源商业分发需遵循 AGPL-3.0 或获取 Ultralytics 商业授权。",
		NeedsOKSamples:       false,
		ProducesBoxes:        true,
		ProducesMasks:        true,
		Weights: []WeightFileSpec{
			{
				Path:        "yoloe26/yoloe-26s-seg.pt",
				IsDir:       false,
				Description: "YOLOE-26s-seg 实时检测与分割权重（支持文本与视觉提示）",
				ApproxSize:  "25 MB",
				DownloadURL: "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt",
			},
			{
				Path:        "yoloe26/mobileclip2_b.ts",
				IsDir:       false,
				Optional:    true,
				Description: "MobileCLIP2-B 离线文本编码器（纯离线环境使用文本提示时建议放置）",
				ApproxSize:  "140 MB",
				DownloadURL: "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts",
			},
			{
				Path:        "yoloe26/yoloe-26s-seg-pf.pt",
				IsDir:       false,
				Optional:    true,
				Description: "YOLOE-26s-seg-pf 免提示权重（内置 4,585 类词表，无需输入提示词）",
				ApproxSize:  "28 MB",
				DownloadURL: "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg-pf.pt",
			},
		},
		DownloadHint: "mkdir -p /data/prelabel/models/yoloe26 && curl -fL -o /data/prelabel/models/yoloe26/yoloe-26s-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt",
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
		Key:            ModelWeVisOne,
		Name:           "WeVisOne-VL 统一视觉大模型",
		Category:       "detection",
		Description:    "腾讯开源（Apache-2.0，纯商用友好）统一多模态视觉定位与分割大模型（2B/4B）。内置 9.6M 轻量像素解码器，一步支持开放检测、自然语言指代定位、语言直接分割、前景抠图、点位定位、计数与 OCR，且具备极高无目标拒检准确率。",
		Execution:      "trainer",
		Venv:           "prelabel-vlm",
		License:        "Apache-2.0",
		NeedsOKSamples: false,
		ProducesBoxes:  true,
		ProducesMasks:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "wevisone",
				IsDir:       true,
				Description: "WeVisOne-VL-4B（或 2B）HuggingFace 权重目录",
				ApproxSize:  "8.2 GB",
				HFRepo:      "tencent/WeVisOne-VL-4B",
				MSRepo:      "tencent-community/WeVisOne-VL-4B",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download tencent/WeVisOne-VL-4B --local-dir /data/prelabel/models/wevisone",
		DefaultParams: map[string]any{
			"task":           "detection",
			"query":          "defect, scratch, dent, stain",
			"max_boxes":      30,
			"tighten_boxes":  true,
			"mask_threshold": 0.50,
		},
	},
	{
		Key:                  ModelLocateAnything,
		Name:                 "LocateAnything-3B 视觉定位",
		Category:             "detection",
		Description:          "NVIDIA 视觉定位大模型，采用官方混合并行框解码（Parallel Box Decoding），支持密集与长尾目标的开放检测（detect）、短语定位（ground）、点定位（point）与文字定位（detect_text），在训练节点独立虚拟环境中运行。",
		Execution:            "trainer",
		Venv:                 "prelabel-locate",
		License:              "NVIDIA License（仅非商用）",
		CommercialRestricted: true,
		LicenseWarning:       "LocateAnything-3B 为非商用许可，仅限实验研究与技术验证；如需可商用同类能力请改用 WeVisOne-VL 或 LLMDet。",
		ProducesBoxes:        true,
		Weights: []WeightFileSpec{
			{
				Path:        "locateanything",
				IsDir:       true,
				Description: "LocateAnything-3B HuggingFace 权重目录",
				ApproxSize:  "7.3 GB",
				HFRepo:      "nvidia/LocateAnything-3B",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download nvidia/LocateAnything-3B --local-dir /data/prelabel/models/locateanything",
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
		Key:             ModelSAM2,
		Name:            "SAM 2.1 像素级分割",
		Category:        "segmentation",
		Description:     "Meta 纯 Apache-2.0 可商用像素级分割模型（Hiera-Base+ 仅 162 MB），通过原生 transformers 单次图像编码批量解码所有候选框/点提示，极速产出 PNG/COCO RLE 掩码与精修外接框。",
		Execution:       "trainer",
		Venv:            "prelabel-core",
		License:         "Apache-2.0",
		NeedsInputBoxes: true,
		ProducesBoxes:   true,
		ProducesMasks:   true,
		Weights: []WeightFileSpec{
			{
				Path:        "sam2",
				IsDir:       true,
				Description: "SAM 2.1 Hiera-Base+ HuggingFace 目录（亦兼容 tiny / small / large）",
				ApproxSize:  "162 MB",
				HFRepo:      "facebook/sam2.1-hiera-base-plus",
				MSRepo:      "facebook/sam2.1-hiera-base-plus",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download facebook/sam2.1-hiera-base-plus --local-dir /data/prelabel/models/sam2",
		DefaultParams: map[string]any{
			"mask_mode":            "largest",
			"confidence_threshold": 0.50,
			"tighten_boxes":        true,
			"use_points":           true,
		},
	},
	{
		Key:                  ModelSAM3,
		Name:                 "SAM 3 / 3.1 概念与像素分割",
		Category:             "segmentation",
		Description:          "支持提示概念分割（PCS：直接输入英文概念文本或单个视觉示例框分割全图所有同类实例，无需上游检测框）及传统框/点提示像素级分割（兼容 sam3.pt 与 sam3.1_multiplex.pt，单图仅编码一次）。",
		Execution:            "trainer",
		Venv:                 "prelabel-core",
		License:              "SAM License（Meta 定制许可）",
		CommercialRestricted: true,
		LicenseWarning:       "SAM 3 遵循 Meta SAM License（允许免版税商用但须遵守署名及特定限制条款）；如需纯 Apache-2.0 分割请选用 SAM 2.1。",
		NeedsInputBoxes:      true,
		ProducesBoxes:        true,
		ProducesMasks:        true,
		Weights: []WeightFileSpec{
			{
				Path:         "sam3/sam3.pt",
				IsDir:        false,
				Alternatives: []string{"sam3/sam3.1_multiplex.pt"},
				Description:  "SAM 3 或 SAM 3.1 模型权重（兼容 sam3.pt 与 sam3.1_multiplex.pt）",
				ApproxSize:   "3.3 GB",
				MSRepo:       "facebook/sam3",
			},
		},
		DownloadHint: "modelscope download --model facebook/sam3 --local-dir /data/prelabel/models/sam3 --include '*.pt' '*.json' '*.txt' 'LICENSE'",
		DefaultParams: map[string]any{
			"prompt_mode":          "box",
			"text_prompt":          "",
			"mask_mode":            "largest",
			"confidence_threshold": 0.50,
			"tighten_boxes":        true,
		},
	},
	{
		Key:                ModelVLM,
		Name:               "VLM 视觉大模型（审核 & 直接定位）",
		Category:           "review",
		Description:        "由平台服务端直连 OpenAI 兼容或 Anthropic 多模态大模型（推荐 Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V），自动兼容 Thinking 思维链标签剥离。既可结合正常参考图逐框三栏/多图投票审核去伪，也支持无需上游框直接按中英文提示定位缺陷框（detect/ground）与点位（point）。",
		Execution:          "server",
		Venv:               "",
		License:            "外部/内网 API",
		SupportsWholeImage: true,
		ProducesBoxes:      true,
		ProducesVerdicts:   true,
		Weights:            []WeightFileSpec{},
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
			"multi_image":          true,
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
		Key:              ModelOpenCV,
		Name:             "OpenCV Python 图像处理与视觉脚本",
		Category:         "vision",
		Description:      "在算力节点隔离 Python 子进程中运行自定义 Python + OpenCV 代码，标准化输入输出（image / ok_reference / ok_samples / boxes / masks / heatmap / points / prompt），支持内置算法模板库、ROI/仿射坐标自动逆映射与 OK 正样本同步预处理，零权重依赖。",
		Execution:        "trainer",
		Venv:             "prelabel-core",
		License:          "Apache-2.0",
		NeedsOKSamples:   false,
		ProducesBoxes:    true,
		ProducesMasks:    true,
		ProducesHeatmaps: true,
		Weights:          []WeightFileSpec{},
		DefaultParams:    OpenCVDefaultParams(),
	},
	{
		Key:            ModelYOLO,
		Name:           "YOLO 模型仓库推理",
		Category:       "detection",
		Description:    "加载 TrainMaster 模型仓库中已训练或上传的 Ultralytics YOLO 权重执行高速检测/分割，支持极低阈值初筛（如 conf=0.05）并输出最高置信度 max_conf 供下游条件分流。",
		Execution:      "trainer",
		Venv:           "prelabel-core",
		License:        "仓库权重",
		NeedsOKSamples: false,
		ProducesBoxes:  true,
		ProducesMasks:  true,
		Weights:        []WeightFileSpec{},
		DefaultParams: map[string]any{
			"model_id": 0,
			"conf":     0.05,
			"iou":      0.45,
			"imgsz":    640,
			"max_det":  100,
		},
	},
	{
		Key:               ModelDomainGroup,
		Name:              "自动工况分组（DomainGroup）",
		Category:          "vision",
		Description:       "按目录结构、图像尺寸与 DINOv2-S/14 全局视觉特征自动聚类多工况/多相机子域，为下游分域伪 OK 自举建库与同域正常对照匹配提供 domain_group 标签。",
		Execution:         "trainer",
		Venv:              "prelabel-core",
		License:           "Apache-2.0",
		NeedsOKSamples:    false,
		SupportsBatchMode: true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vits14_pretrain.pth",
				IsDir:       false,
				Optional:    true,
				Description: "DINOv2 ViT-S/14 预训练权重（folder 模式下可不安装）",
				ApproxSize:  "85 MB",
				DownloadURL: "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
			},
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
}

func intPtr(v int) *int { return &v }

// RecommendedPresets defines built-in recommended workflows grouped into
// pure-local (no VLM required) and VLM-assisted pipelines.
var RecommendedPresets = []WorkflowPreset{
	{
		Key:              "industrial_autolabel_3branch_py",
		Name:             "工业缺陷三路并行智能标注（Python 前处理 → Anomalib → mask/heat/vis 三路汇总 → VLM）",
		Badge:            "最新规范 · 三路并行",
		Category:         "vlm",
		Description:      "完整落地最新工业缺陷自动标注规范：Python 前处理（可选滤波/对齐，同步处理 OK 图）→ Anomalib (PatchCore + DINOv2) 建模与 OK 阈值校准 → 从原始异常热图分叉三路并行（路 1：Python 热核 SAM 提示框 → SAM 3 含热核兜底；路 2：Python heat 热核直出；路 3：Python vis 整图阈值二值化）→ 三路像素掩码并集/交集汇总（默认启用 mask + heat，vis 一键开关且停用支路自动跳过）→ 框后处理 → VLM 严格三图审核与闭集打标签。",
		NeedsOKSamples:   true,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:            ModelOpenCV,
				NodeKey:          "py_preprocess",
				Title:            "Python 前处理（去噪滤波 / 工件对齐）",
				ProcessOKSamples: true,
				Params: map[string]any{
					"template_key":    "industrial_preprocess",
					"code":            IndustrialPreprocessPyCode,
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
				Model:               ModelAnomalib,
				NodeKey:             "anomalib_1",
				Title:               "Anomalib PatchCore 正常建模与 OK 校准",
				ImageSourceStep:     intPtr(0),
				OKSamplesSourceStep: intPtr(0),
				Params: map[string]any{
					"algorithm":            "patchcore",
					"image_size":           518,
					"auto_calibrate":       true,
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
					"min_area":             120,
					"default_label":        "defect",
				},
			},
			{
				Model:             ModelOpenCV,
				NodeKey:           "py_sam_prompt",
				Title:             "分支 1a · Python 热核 SAM 提示框",
				HeatmapSourceStep: intPtr(1),
				Params: map[string]any{
					"template_key":    "heatmap_sam_prompt",
					"code":            IndustrialHeatSAMPromptPyCode,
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
				Model:           ModelSAM3,
				NodeKey:         "sam3_1",
				Title:           "分支 1b · SAM 3 分割（失败热核兜底）",
				BoxesSourceStep: intPtr(2),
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
				Model:             ModelOpenCV,
				NodeKey:           "py_heat",
				Title:             "分支 2 · Python heat 热核直出",
				HeatmapSourceStep: intPtr(1),
				Params: map[string]any{
					"template_key":    "heatmap_heat_core",
					"code":            IndustrialHeatCorePyCode,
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
				Model:             ModelOpenCV,
				NodeKey:           "py_vis",
				Title:             "分支 3 · Python vis 整图阈值二值化",
				HeatmapSourceStep: intPtr(1),
				Disabled:          true,
				Params: map[string]any{
					"template_key":    "heatmap_vis_threshold",
					"code":            IndustrialVisThresholdPyCode,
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
				Model:             ModelResultMerge,
				NodeKey:           "merge_1",
				Title:             "三路像素掩码汇总（并集 / 交集）",
				HeatmapSourceStep: intPtr(1),
				MergeSourceSteps:  []int{3, 4, 5},
				MergeSourceLabels: []string{"mask（SAM 分割）", "heat（热核直出）", "vis（整图阈值）"},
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
				Model:           ModelBoxFilter,
				NodeKey:         "filter_1",
				Title:           "确定性框后处理（包含 / 占比 / 上限）",
				BoxesSourceStep: intPtr(6),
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
				Model:           ModelVLM,
				NodeKey:         "vlm_1",
				Title:           "VLM 严格三图审核与闭集打标签",
				BoxesSourceStep: intPtr(7),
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
		},
	},
	{
		Key:              "yolo_leak_triage",
		Name:             "YOLO 漏检挖掘与全量智能分层审图（自动工况分组 → YOLO 三桶分流 → 伪 OK 自举 DINOv2 + OpenCV → VLM）",
		Badge:            "YOLO 漏检 · 无需 OK",
		Category:         "vlm",
		Description:      "无需外部 OK 数据集！只需为第 2 步绑定一个模型仓库中的 YOLO 模型，即可自动按目录+视觉特征聚类工况子域，低阈值初筛分三桶（桶 A ≥0.25 经高置信过滤后 VLM 复核不删框；桶 B 0.05–0.25 灰带捞回漏检；桶 C 零框池自动分域伪 OK 自举 DINOv2 + OpenCV 互补深挖），自动生成 P0/P1/P2b/P2a/P3 五级风险分桶审图任务。",
		NeedsOKSamples:   false,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:   ModelDomainGroup,
				NodeKey: "domain_1",
				Title:   "自动工况子域聚类",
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
				Model:   ModelYOLO,
				NodeKey: "yolo_1",
				Title:   "YOLO 低阈值初筛 (conf=0.05)",
				Params: map[string]any{
					"model_id": 0,
					"conf":     0.05,
					"iou":      0.45,
					"imgsz":    640,
					"max_det":  100,
				},
			},
			{
				Model:   ModelIfElse,
				NodeKey: "if_high",
				Title:   "桶 A 分流（conf ≥ 0.25）",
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"},
					},
				},
			},
			{
				Model:           ModelBoxFilter,
				NodeKey:         "filter_a",
				Title:           "桶 A · 高置信过滤 (conf ≥ 0.25)",
				BoxesSourceStep: intPtr(1),
				RouteGuards:     []RouteGuard{{IfStepIndex: 2, Branch: "true"}},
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
				Model:       ModelIfElse,
				NodeKey:     "if_gray",
				Title:       "桶 B 分流（0.05 ≤ conf < 0.25）",
				RouteGuards: []RouteGuard{{IfStepIndex: 2, Branch: "false"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 1, SourceOutput: "max_conf", Operator: "gte", Value: "0.05"},
					},
				},
			},
			{
				Model:       ModelDINOv2,
				NodeKey:     "dino_c",
				Title:       "桶 C1 · 分域伪 OK 自举 DINOv2",
				RouteGuards: []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "false"}},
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
				Model:       ModelOpenCV,
				NodeKey:     "cv_c",
				Title:       "桶 C2 · OpenCV 边缘崩缺 + 表面黑帽",
				RouteGuards: []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "false"}},
				Params: map[string]any{
					"template_key":    "side_edge_blackhat",
					"code":            IndustrialSideEdgeBlackhatPyCode,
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
				Model:             ModelResultMerge,
				NodeKey:           "merge_c",
				Title:             "桶 C · 双路互补候选融合",
				MergeSourceSteps:  []int{5, 6},
				MergeSourceLabels: []string{"DINOv2 记忆库", "OpenCV 边缘黑帽"},
				RouteGuards:       []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "false"}},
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
				Model:           ModelVLM,
				NodeKey:         "vlm_a",
				Title:           "桶 A · VLM 复核（只标存疑不删框）",
				BoxesSourceStep: intPtr(3),
				RouteGuards:     []RouteGuard{{IfStepIndex: 2, Branch: "true"}},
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
				Model:           ModelVLM,
				NodeKey:         "vlm_b",
				Title:           "桶 B · 灰带漏检 VLM 审核",
				BoxesSourceStep: intPtr(1),
				RouteGuards:     []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "true"}},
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
				Model:           ModelVLM,
				NodeKey:         "vlm_c",
				Title:           "桶 C · 漏检候选 VLM 终审",
				BoxesSourceStep: intPtr(7),
				RouteGuards:     []RouteGuard{{IfStepIndex: 2, Branch: "false"}, {IfStepIndex: 4, Branch: "false"}},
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
				Model:             ModelResultMerge,
				NodeKey:           "merge_final",
				Title:             "三桶结果汇聚与五级风险分桶",
				MergeSourceSteps:  []int{8, 9, 10},
				MergeSourceLabels: []string{"桶 A · YOLO 复核", "桶 B · 灰带漏检", "桶 C · 零框深挖"},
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
		},
	},
	{
		Key:              "yolo_leak_triage_plane",
		Name:             "YOLO 单模型平面/长侧多模态漏检挖掘与高效审图（cam8 紧致 ROI + 桶 A 0.65 门控 + 白边后滤 + 桶 C 不删框）",
		Badge:            "平面多模态 · 10× 提速",
		Category:         "vlm",
		Description:      "面向「明场平面 + 暗场蓝光 + 大白背景剪影长侧（camera_8）+ 镜面反射双条长侧」多模态工业磁材/镀锌件数据集的单模型极速漏检挖掘与五桶审图流水线：先由 OpenCV 自动拦截纯黑触发失败帧并对大白背景长侧执行紧致 ROI 裁剪（自动逆映射回原图，其余视角零拷贝透传）；按 64 簇/每目录 4 簇自动分域聚类；单模型 YOLO 低阈值（conf=0.05, imgsz=640）初筛后，桶 A 增加 max_conf≥0.65 门控直通 P2a（仅 0.25–0.65 中置信送 VLM 复核，省 88%+ VLM 算力）；桶 B 灰带经同域伪 OK 审核捞回漏检；桶 C 停用不兼容的侧面黑帽脚本，改用分域伪 OK 自举 DINOv2-S/14（关闭去倒影、修复小域 MuSc 自适应阈值）+ 纯白背景偏移框后滤，并由桶 C VLM（drop_rejected=false，内置多模态与镜面反射说明）将显著漏检置顶 P0、存疑微缺陷保全在 P1 而不埋入 P3_OK。",
		NeedsOKSamples:   false,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:   ModelOpenCV,
				NodeKey: "pre_roi",
				Title:   "前处理 · 黑帧拦截 + camera_8 紧致 ROI",
				Params: map[string]any{
					"template_key":    "plane_cam8_roi_preprocess",
					"code":            IndustrialPlaneCam8RoiPreprocessPyCode,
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
				Model:   ModelIfElse,
				NodeKey: "if_black",
				Title:   "纯黑触发失败帧拦截（is_black_frame）",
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 0, SourceOutput: "is_black_frame", Operator: "is_true", Value: ""},
					},
				},
			},
			{
				Model:           ModelBoxFilter,
				NodeKey:         "filter_black",
				Title:           "异常拦截 · 纯黑帧隔离",
				BoxesSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "true"}},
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
				Model:           ModelDomainGroup,
				NodeKey:         "domain_1",
				Title:           "自动工况子域聚类 (max=64, cpf=4)",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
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
				Model:           ModelYOLO,
				NodeKey:         "yolo_1",
				Title:           "单模型 YOLO 低阈值初筛 (conf=0.05, 640)",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
				Params: map[string]any{
					"model_id": 0,
					"conf":     0.05,
					"iou":      0.45,
					"imgsz":    640,
					"max_det":  100,
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_high",
				Title:       "桶 A 分流（conf ≥ 0.25）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"},
					},
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_a_gate",
				Title:       "桶 A 门控（conf ≥ 0.65 直通 P2a）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.65"},
					},
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_gray",
				Title:       "桶 B 分流（0.05 ≤ conf < 0.25）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.05"},
					},
				},
			},
			{
				Model:           ModelBoxFilter,
				NodeKey:         "filter_a_high",
				Title:           "桶 A1 · 高信直通 P2a (conf ≥ 0.65)",
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "true"}},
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
				Model:           ModelBoxFilter,
				NodeKey:         "filter_a_mid",
				Title:           "桶 A2 · 中信过滤 (0.25 ≤ conf < 0.65)",
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "false"}},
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
				Model:           ModelDINOv2,
				NodeKey:         "dino_c",
				Title:           "桶 C · 分域伪 OK 自举 DINOv2-S/14",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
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
				Model:           ModelOpenCV,
				NodeKey:         "cv_white_filter",
				Title:           "桶 C · 纯白背景偏移框后滤",
				BoxesSourceStep: intPtr(10),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
				Params: map[string]any{
					"template_key":     "white_bg_box_filter",
					"code":             IndustrialWhiteBgBoxFilterPyCode,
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
				Model:           ModelVLM,
				NodeKey:         "vlm_a",
				Title:           "桶 A2 · 中信 VLM 复核（只标存疑不删框）",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(9),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "false"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     false,
					"preserve_labels":   true,
					"use_pseudo_ok_ref": true,
					"object_context":    PlaneMultiModalVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:           ModelVLM,
				NodeKey:         "vlm_b",
				Title:           "桶 B · 灰带漏检 VLM 审核",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "true"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     true,
					"fixed_label":       "Other",
					"use_pseudo_ok_ref": true,
					"object_context":    PlaneMultiModalVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:           ModelVLM,
				NodeKey:         "vlm_c",
				Title:           "桶 C · VLM 优先级排序（升 P0 / 存疑进 P1 不删框）",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(11),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     false,
					"fixed_label":       "Other",
					"use_pseudo_ok_ref": true,
					"object_context":    PlaneMultiModalVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:             ModelResultMerge,
				NodeKey:           "merge_final",
				Title:             "五路结果汇聚与五级风险分桶",
				MergeSourceSteps:  []int{8, 12, 13, 14, 2},
				MergeSourceLabels: []string{"桶 A1 · 高信直通 P2a", "桶 A2 · 中信 VLM 复核", "桶 B · 灰带漏检", "桶 C · 零框深挖", "异常拦截 · 纯黑帧"},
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
		},
	},
	{
		Key:              "yolo_leak_triage_blued_plane",
		Name:             "YOLO 发蓝正面专版漏检挖掘与五桶审图（分文件夹未裁剪 ROI + 叶目录分域 + 仿射摆正与逆矩阵还原 + 零框 VLM 整图兜底）",
		Badge:            "发蓝正面 · 仿射矫正",
		Category:         "vlm",
		Description:      "面向「样机发蓝正面四路相机（暗场蓝边黑底 camera_11/12 含玻璃盘划痕与 2448×800 未裁剪大图 + 明场白底倾斜 camera_13/14 + 断片短件）」的专用漏检挖掘与五桶审图流水线：前处理按文件夹成像效果拦截纯黑帧并仅对未裁剪大图执行紧致 ROI 裁剪（已裁剪与多件图零拷贝透传）；按相机末级叶目录合并分域（folder_key_mode=leaf，跨时段合并同一相机并隔离多件图）；样机平面 YOLO（conf=0.05, imgsz=640）低阈值初筛后，桶 A 采用 max_conf≥0.75 保守门控直通 P2a（0.25–0.75 送 VLM 复核不删框）；桶 B 灰带由同域伪 OK 对照捞回漏检；桶 C 在进入 DINOv2 前执行分文件夹 2D 仿射旋转摆正 + 10px 边距紧致裁剪，DINOv2-S/14 在摆正图上完成精确 token 级 LOO 伪 OK 自举（P95 校准）与 patch 级 MuSc 异常定位并自动用复合逆矩阵将框与热力图还原回原图坐标，经双模态空背景偏移框后滤与专用发蓝正面 VLM 终审（drop_rejected=false + whole_image_mode=true 零框整图兜底，升 P0 保 P1）生成原图五桶审图任务。",
		NeedsOKSamples:   false,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:   ModelOpenCV,
				NodeKey: "pre_crop",
				Title:   "前处理 · 黑帧拦截 + 分文件夹未裁剪 ROI",
				Params: map[string]any{
					"template_key":    "blued_plane_uncrop_preprocess",
					"code":            IndustrialBluedPlaneUncropPyCode,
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
				Model:   ModelIfElse,
				NodeKey: "if_black",
				Title:   "纯黑触发失败帧拦截（is_black_frame）",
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 0, SourceOutput: "is_black_frame", Operator: "is_true", Value: ""},
					},
				},
			},
			{
				Model:           ModelBoxFilter,
				NodeKey:         "filter_black",
				Title:           "异常拦截 · 纯黑帧隔离",
				BoxesSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "true"}},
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
				Model:           ModelDomainGroup,
				NodeKey:         "domain_1",
				Title:           "自动工况子域聚类（按相机叶目录合并 · max=16）",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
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
				Model:           ModelYOLO,
				NodeKey:         "yolo_1",
				Title:           "样机平面 YOLO 低阈值初筛 (conf=0.05, 640)",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
				Params: map[string]any{
					"model_id": 0,
					"conf":     0.05,
					"iou":      0.45,
					"imgsz":    640,
					"max_det":  100,
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_high",
				Title:       "桶 A 分流（conf ≥ 0.25）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.25"},
					},
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_a_gate",
				Title:       "桶 A 门控（conf ≥ 0.75 直通 P2a）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.75"},
					},
				},
			},
			{
				Model:       ModelIfElse,
				NodeKey:     "if_gray",
				Title:       "桶 B 分流（0.05 ≤ conf < 0.25）",
				RouteGuards: []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}},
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
					"compiled_conditions": []CompiledCondition{
						{SourceStepIndex: 4, SourceOutput: "max_conf", Operator: "gte", Value: "0.05"},
					},
				},
			},
			{
				Model:           ModelBoxFilter,
				NodeKey:         "filter_a_high",
				Title:           "桶 A1 · 高信直通 P2a (conf ≥ 0.75)",
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "true"}},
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
				Model:           ModelBoxFilter,
				NodeKey:         "filter_a_mid",
				Title:           "桶 A2 · 中信过滤 (0.25 ≤ conf < 0.75)",
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "false"}},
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
				Model:           ModelOpenCV,
				NodeKey:         "rectify_c",
				Title:           "桶 C · 分文件夹仿射摆正与紧致裁剪",
				ImageSourceStep: intPtr(0),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
				Params: map[string]any{
					"template_key":    "blued_plane_rectify",
					"code":            IndustrialBluedPlaneRectifyPyCode,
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
				Model:           ModelDINOv2,
				NodeKey:         "dino_c",
				Title:           "桶 C · 矫正后分域伪 OK 自举 DINOv2-S/14",
				ImageSourceStep: intPtr(10),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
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
				Model:           ModelOpenCV,
				NodeKey:         "cv_bg_filter",
				Title:           "桶 C · 双模态空背景偏移框后滤",
				BoxesSourceStep: intPtr(11),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
				Params: map[string]any{
					"template_key":     "blued_plane_bg_box_filter",
					"code":             IndustrialBluedPlaneBgBoxFilterPyCode,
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
				Model:           ModelVLM,
				NodeKey:         "vlm_a",
				Title:           "桶 A2 · 中信 VLM 复核（只标存疑不删框）",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(9),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "true"}, {IfStepIndex: 6, Branch: "false"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     false,
					"preserve_labels":   true,
					"use_pseudo_ok_ref": true,
					"object_context":    BluedPlaneVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:           ModelVLM,
				NodeKey:         "vlm_b",
				Title:           "桶 B · 灰带漏检 VLM 审核",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(4),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "true"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     true,
					"fixed_label":       "Other",
					"use_pseudo_ok_ref": true,
					"object_context":    BluedPlaneVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:           ModelVLM,
				NodeKey:         "vlm_c",
				Title:           "桶 C · VLM 优先级排序与零框整图兜底（升 P0 / 存疑进 P1）",
				ImageSourceStep: intPtr(0),
				BoxesSourceStep: intPtr(12),
				RouteGuards:     []RouteGuard{{IfStepIndex: 1, Branch: "false"}, {IfStepIndex: 5, Branch: "false"}, {IfStepIndex: 7, Branch: "false"}},
				Params: map[string]any{
					"mode":              "review",
					"review_protocol":   "context_3img",
					"crop_expand":       3.0,
					"min_crop_px":       140,
					"drop_rejected":     false,
					"whole_image_mode":  true,
					"fixed_label":       "Other",
					"use_pseudo_ok_ref": true,
					"hint":              BluedPlaneWholeImageHint,
					"object_context":    BluedPlaneVLMContext,
					"disable_thinking":  true,
					"cloud_mode":        "off",
					"votes":             1,
					"workers":           6,
				},
			},
			{
				Model:             ModelResultMerge,
				NodeKey:           "merge_final",
				Title:             "五路结果汇聚与五级风险分桶",
				MergeSourceSteps:  []int{8, 13, 14, 15, 2},
				MergeSourceLabels: []string{"桶 A1 · 高信直通 P2a", "桶 A2 · 中信 VLM 复核", "桶 B · 灰带漏检", "桶 C · 矫正 DINOv2 深挖", "异常拦截 · 纯黑帧"},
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
		},
	},
	{
		Key:              "industrial_autolabel_full",
		Name:             "工业缺陷预标注完整流水线（Anomalib → SAM 3 → 后处理 → VLM 严格三图审核）",
		Badge:            "已验证闭环 · 首选",
		Category:         "vlm",
		Description:      "完整落地已验证工业预标注闭环：Anomalib (PatchCore DINOv2-B) 建库与 OK 原始分阈值校准 → SAM 3 按连通块细化像素 Mask → 确定性框后处理（包含过滤 / 占比 / NMS）→ VLM 严格三图审核打标签（固定系统提示词、封闭类型表、最近 OK 参考图、姿态/残缺红字提醒）。支持事后免重训调阈值重算与独立 VLM 重标。",
		NeedsOKSamples:   true,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model: ModelAnomalib,
				Title: "Anomalib PatchCore 正常建模与阈值校准",
				Params: map[string]any{
					"algorithm":            "patchcore",
					"image_size":           518,
					"auto_calibrate":       true,
					"calibration_mode":     "p99",
					"threshold_multiplier": 1.0,
					"box_source":           "mask",
					"heat_ratio":           0.55,
					"peak_window":          3,
					"aug_filter":           "none",
					"aug_filter_kernel":    5,
					"align_impl":           "none",
					"max_boxes":            2,
					"min_area":             120,
					"default_label":        "defect",
				},
			},
			{
				Model: ModelSAM3,
				Title: "SAM 3 像素分割与连通块框细化",
				Params: map[string]any{
					"prompt_mode":          "box",
					"mask_mode":            "largest",
					"confidence_threshold": 0.20,
					"tighten_boxes":        true,
					"drop_invalid_mask":    true,
					"split_components":     true,
				},
			},
			{
				Model: ModelBoxFilter,
				Title: "确定性框后处理（包含过滤 / 占比 / NMS）",
				Params: map[string]any{
					"min_score":     0.0,
					"max_score":     1.0,
					"min_area":      0,
					"min_box_frac":  0.0002,
					"max_box_frac":  0.70,
					"nms_iou":       0.0,
					"contain_thr":   0.90,
					"max_boxes":     8,
					"drop_rejected": true,
				},
			},
			{
				Model: ModelVLM,
				Title: "VLM 严格三图逐框审核与封闭类型打标",
				Params: map[string]any{
					"mode":                 "review",
					"review_protocol":      "strict_3img",
					"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
					"object_context":       "",
					"votes":                1,
					"workers":              4,
					"disable_thinking":     true,
					"cloud_mode":           "off",
					"cloud_conf_threshold": 0.70,
					"drop_rejected":        true,
				},
			},
		},
	},
	{
		Key:              "industrial_autolabel_fast_knn",
		Name:             "DINOv2 / DINOv3 快速异常预标注（kNN 热核 → 后处理 → VLM 严格三图审核）",
		Badge:            "免分割快速验证",
		Category:         "vlm",
		Description:      "无需训练模板与分割模型：DINOv2/DINOv3 现场建记忆库并按 OK 校准阈值输出热核 Mask/RLE → 确定性框后处理 → VLM 严格三图审核与封闭类型打标，适合快速验证与细纹理小缺陷。",
		NeedsOKSamples:   true,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model: ModelDINOv2,
				Title: "DINOv2 / DINOv3 记忆库与热核出框",
				Params: map[string]any{
					"method":               "memory_bank",
					"backbone":             "dinov2_vits14",
					"image_size":           518,
					"auto_calibrate":       true,
					"calibration_mode":     "p99",
					"threshold_multiplier": 1.0,
					"box_source":           "heat",
					"heat_ratio":           0.55,
					"peak_window":          3,
					"aug_filter":           "none",
					"aug_filter_kernel":    5,
					"align_impl":           "none",
					"max_boxes":            3,
					"min_area":             120,
					"default_label":        "defect",
				},
			},
			{
				Model: ModelBoxFilter,
				Title: "确定性框后处理（包含过滤 / 占比 / NMS）",
				Params: map[string]any{
					"min_score":     0.0,
					"max_score":     1.0,
					"min_area":      0,
					"min_box_frac":  0.0002,
					"max_box_frac":  0.70,
					"nms_iou":       0.0,
					"contain_thr":   0.90,
					"max_boxes":     8,
					"drop_rejected": true,
				},
			},
			{
				Model: ModelVLM,
				Title: "VLM 严格三图逐框审核与封闭类型打标",
				Params: map[string]any{
					"mode":                 "review",
					"review_protocol":      "strict_3img",
					"types":                []string{"边缘不完整/缺损", "凹陷", "磕碰", "开裂", "划痕", "脏污", "刮伤", "异物"},
					"object_context":       "",
					"votes":                1,
					"workers":              4,
					"disable_thinking":     true,
					"cloud_mode":           "off",
					"cloud_conf_threshold": 0.70,
					"drop_rejected":        true,
				},
			},
		},
	},
	{
		Key:              "dinov2_local",
		Name:             "SubspaceAD / DINOv2 纯本地异常检测与热力图",
		Badge:            "纯本地推荐",
		Category:         "local",
		Description:      "无需 VLM。默认启用 SubspaceAD PCA 子空间残差，仅用少量 OK 正常品图即可极速生成像素级异常热力图与候选缺陷框，可选串联 SAM 2.1（Apache-2.0）或 SAM 3 抠图收紧边界框。",
		NeedsOKSamples:   true,
		UsesVLM:          false,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:  ModelDINOv2,
				Title:  "SubspaceAD / DINOv2 异常检测",
				Params: map[string]any{"method": "subspacead", "pca_ev": 0.99, "max_boxes": 3, "score_threshold": 0.45, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级分割（Apache-2.0）",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 抠图与外接框收紧",
				Params:   map[string]any{"prompt_mode": "box", "mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "musc_zero_ok_local",
		Name:             "MuSc 零 OK 样本批量互评异常检测",
		Badge:            "零 OK · MIT",
		Category:         "local",
		Description:      "完全无需挑选 OK 正样本、无需 VLM！利用批量未标注产线图之间的互评打分直接找出异常区域与热力图，纯 MIT 许可且复用 DINOv2 ViT-B/14 权重。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:  ModelMuSc,
				Title:  "MuSc 零样本互评异常检测",
				Params: map[string]any{"r_list": []int{1, 3, 5}, "batch_size": 16, "score_threshold": 0.50, "min_area": 120, "max_boxes": 3, "default_label": "defect"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级分割（Apache-2.0）",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "llmdet_sam2_local",
		Name:             "LLMDet + SAM 2.1 纯商用开放检测与分割",
		Badge:            "Apache-2.0 商用",
		Category:         "local",
		Description:      "全链路 Apache-2.0 无商用顾虑。使用 CVPR 2025 Highlight LLMDet 根据英文/项目类别高召回零样本检出目标，可选串联 SAM 2.1 批量生成像素级 Mask 与紧致框。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelLLMDet,
				Title:  "LLMDet 开放词表高召回检测",
				Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级分割（Apache-2.0）",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "wevisone_local",
		Name:             "WeVisOne-VL 一体化语言检测与分割",
		Badge:            "全能 · Apache-2.0",
		Category:         "local",
		Description:      "腾讯 Apache-2.0 统一视觉大模型。支持中英文自然语言描述一步输出检测框与内置像素解码器 Mask（无需外接 SAM），无目标拒检率极高。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelWeVisOne,
				Title:  "WeVisOne-VL 一体化检测/分割",
				Params: map[string]any{"task": "segmentation", "query": "defect, scratch, dent, stain", "max_boxes": 30, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "yoloe26_local",
		Name:             "YOLOE-26 实时开放检测与实例分割",
		Badge:            "极速 · 框+Mask",
		Category:         "local",
		Description:      "毫秒级单步同时产出检测框与像素级 Mask，支持文本词表、视觉示例框（SAVPE）或 4,585 类免提示全图扫描，适合大规模数据集高速批跑。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelYOLOE26,
				Title:  "YOLOE-26 实时开放检测与分割",
				Params: map[string]any{"prompt_mode": "text", "classes": []string{"defect", "scratch", "dent", "stain"}, "conf": 0.25, "iou": 0.50, "max_boxes": 30, "output_masks": true},
			},
		},
	},
	{
		Key:              "sam3_text_local",
		Name:             "SAM 3 PCS 概念文本一步分割",
		Badge:            "一步直出 Mask",
		Category:         "local",
		Description:      "解锁 SAM 3 Promptable Concept Segmentation 能力：无需上游检测框，直接输入英文概念提示词即一步分割全图所有同类实例并产出紧致检测框与 Mask。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelSAM3,
				Title:  "SAM 3 概念文本分割（PCS）",
				Params: map[string]any{"prompt_mode": "text", "text_prompt": "scratch, dent, crack", "mask_mode": "all", "confidence_threshold": 0.45, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "anomalib_local",
		Name:             "Anomalib 纯本地工业异常检测与热力图",
		Badge:            "工业异常",
		Category:         "local",
		Description:      "无需 VLM。基于 Anomalib（PatchCore / AnomalyDINO / Dinomaly / AnomalyVFM / WinCLIP / CFA）用 OK 样本建立异常模板，输出高精度异常热力图与缺陷框，可选串联 SAM 2.1 / SAM 3。",
		NeedsOKSamples:   true,
		UsesVLM:          false,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:  ModelAnomalib,
				Title:  "Anomalib 异常检测模板评分",
				Params: map[string]any{"algorithm": "patchcore", "max_boxes": 3, "score_threshold": 0.50, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级 mask",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 像素级 mask",
				Params:   map[string]any{"prompt_mode": "box", "mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "groundingdino_local",
		Name:             "GroundingDINO 纯本地开放词表检测",
		Badge:            "经典 · 无需 OK",
		Category:         "local",
		Description:      "无需 OK 正常图与 VLM。直接根据英文/项目类别文本提示零样本定位零部件或已知缺陷，可选串联 SAM 2.1 / SAM 3 生成像素级 mask。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelGroundingDINO,
				Title:  "GroundingDINO 文本提示定位",
				Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 抠图与外接框收紧",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 抠图与外接框收紧",
				Params:   map[string]any{"prompt_mode": "box", "mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "locate_recommended",
		Name:             "LocateAnything-3B 密集 / 长尾目标定位",
		Badge:            "长尾定位",
		Category:         "local",
		Description:      "无需 VLM 与 OK 图。使用 NVIDIA LocateAnything-3B（官方并行框解码）定位密集或长尾目标（非商用许可），可选串联 SAM 2.1 / SAM 3。",
		NeedsOKSamples:   false,
		UsesVLM:          false,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelLocateAnything,
				Title:  "LocateAnything-3B 定位",
				Params: map[string]any{"mode": "detect", "generation_mode": "hybrid", "categories": []string{"part", "defect"}, "threshold": 0.30, "max_boxes": 30},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 像素级分割",
				Params:   map[string]any{"prompt_mode": "box", "mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "defect_recommended",
		Name:             "工业缺陷自动标注（SubspaceAD → VLM）",
		Badge:            "VLM 复核",
		Category:         "vlm",
		Description:      "先用 OK 正样本建立 SubspaceAD / DINOv2 特征子空间产出异常热力图与候选框，再由 VLM 结合正常参考图对比与双次投票过滤误报并归类，可选串联 SAM 2.1 / SAM 3。",
		NeedsOKSamples:   true,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:  ModelDINOv2,
				Title:  "SubspaceAD / DINOv2 候选框",
				Params: map[string]any{"method": "subspacead", "pca_ev": 0.99, "max_boxes": 3, "score_threshold": 0.45, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:  ModelVLM,
				Title:  "VLM 对比审核与缺陷命名",
				Params: map[string]any{"mode": "review", "votes": 2, "workers": 4, "drop_rejected": true, "hint": "正常边缘完整光滑；边缘缺口、裂纹、划痕、凹坑、深色污渍算缺陷，反光和均匀纹理不算。"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 抠图与外接框收紧（Apache-2.0）",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 抠图与外接框收紧",
				Params:   map[string]any{"prompt_mode": "box", "mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "vlm_direct_detect",
		Name:             "VLM 中文直接定位 + SAM 2.1 精修",
		Badge:            "中文直出框",
		Category:         "vlm",
		Description:      "无需上游检测模型与 OK 图！直接用中文描述让 Qwen3.5 / Qwen3-VL / Gemma 4 / GLM-4.6V 输出缺陷坐标框与类别，可选串联 SAM 2.1 产出像素级 Mask 并收紧坐标框。",
		NeedsOKSamples:   false,
		UsesVLM:          true,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelVLM,
				Title:  "VLM 中文自然语言直接定位",
				Params: map[string]any{"mode": "detect", "detect_prompt": "请定位图中所有表面缺陷、划痕、凹坑、缺口或异物污渍", "coord_format": "auto", "workers": 4, "max_boxes": 20},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级分割与框精修",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "anomalib_defect_recommended",
		Name:             "工业异常检测进阶（Anomalib → VLM）",
		Badge:            "工业异常 · VLM",
		Category:         "vlm",
		Description:      "使用 Anomalib（PatchCore / AnomalyDINO / Dinomaly / CFA）建立 OK 模板并产出热力图与候选框，经 VLM 对比复核归类，可选串联 SAM 2.1 / SAM 3。",
		NeedsOKSamples:   true,
		UsesVLM:          true,
		ProducesHeatmaps: true,
		Steps: []PresetStep{
			{
				Model:  ModelAnomalib,
				Title:  "Anomalib 异常检测模板评分",
				Params: map[string]any{"algorithm": "patchcore", "max_boxes": 3, "score_threshold": 0.50, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:  ModelVLM,
				Title:  "VLM 对比审核与归类",
				Params: map[string]any{"mode": "review", "votes": 2, "workers": 4, "drop_rejected": true, "hint": "对比正常参考图判断候选区是否为真实缺陷，并归类缺陷类型。"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 像素级 mask",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:              "open_vocab_recommended",
		Name:             "零部件 / 开放词表复核（LLMDet → VLM）",
		Badge:            "无需 OK 图 · VLM",
		Category:         "vlm",
		Description:      "无需正常图，使用 LLMDet 高召回定位目标，再经 VLM 复核滤除误报并归类，可选串联 SAM 2.1 产出纯 Apache-2.0 精细 mask。",
		NeedsOKSamples:   false,
		UsesVLM:          true,
		ProducesHeatmaps: false,
		Steps: []PresetStep{
			{
				Model:  ModelLLMDet,
				Title:  "LLMDet 文本提示定位",
				Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
			},
			{
				Model:  ModelVLM,
				Title:  "VLM 审核确认与归类",
				Params: map[string]any{"mode": "review", "votes": 2, "workers": 4, "drop_rejected": true, "hint": "确认检测框内是否为真实目标/缺陷并给出准确类别。"},
			},
			{
				Model:    ModelSAM2,
				Optional: true,
				Title:    "SAM 2.1 抠图与外接框收紧",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
}

// FindModelSpec returns the catalog entry for key, if supported.
func FindModelSpec(key string) (ModelSpec, bool) {
	for _, m := range ModelCatalog {
		if m.Key == key {
			return m, true
		}
	}
	return ModelSpec{}, false
}

// ValidModelKey reports whether key is one of the 11 supported models.
func ValidModelKey(key string) bool {
	_, ok := FindModelSpec(key)
	return ok
}

// ValidStepKey reports whether key is a valid executable pre-annotation pipeline step
// (any local/server model OR deterministic server-side box_filter / result_merge / if_else).
func ValidStepKey(key string) bool {
	return ValidModelKey(key) || key == ModelBoxFilter || key == ModelResultMerge || key == ModelIfElse
}

// BoxFilterDefaultParams returns default deterministic box post-processing parameters.
func BoxFilterDefaultParams() map[string]any {
	return map[string]any{
		"min_score":      0.0,
		"max_score":      1.0,
		"min_area":       0,
		"min_box_frac":   0.0002,
		"max_box_frac":   0.70,
		"nms_iou":        0.0,
		"contain_thr":    0.90,
		"max_boxes":      8,
		"include_labels": []string{},
		"exclude_labels": []string{},
		"drop_rejected":  true,
	}
}

// DefaultOpenCVStarterCode is the default runnable Python+OpenCV node script
// demonstrating the standardized TrainMaster inputs/params/ctx -> dict contract.
const DefaultOpenCVStarterCode = `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """标准化 OpenCV 节点入口：
    inputs: image (BGR uint8), ok_reference, ok_samples, boxes, masks, heatmap, points, prompt
    params: 节点自定义参数字典 (user_params)
    ctx:    image_id, width, height, role, ok_paths, state
    """
    img = inputs["image"]
    # 示例：直接返回原图与上游检测框（可在上方一键切换内置 OpenCV 算法模板）
    return {
        "image": img,
        "boxes": inputs["boxes"],
        "scalars": {
            "mean_luma": round(float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))), 2),
        },
    }
`

// OpenCVDefaultParams returns the default parameters for an OpenCV Python script node.
func OpenCVDefaultParams() map[string]any {
	return map[string]any{
		"template_key":    "passthrough",
		"code":            DefaultOpenCVStarterCode,
		"user_params":     map[string]any{},
		"timeout_seconds": 30,
		"default_label":   "defect",
	}
}

// LocalModelKeys lists models that run on training nodes.
var LocalModelKeys = []string{
	ModelDINOv2,
	ModelDINOv3,
	ModelAnomalib,
	ModelMuSc,
	ModelLLMDet,
	ModelGroundingDINO,
	ModelYOLOE26,
	ModelWeVisOne,
	ModelLocateAnything,
	ModelSAM2,
	ModelSAM3,
	ModelOpenCV,
	ModelYOLO,
	ModelDomainGroup,
}

// IsLocalModel reports whether model executes on a GPU/CPU training node.
func IsLocalModel(key string) bool {
	return slices.Contains(LocalModelKeys, key)
}

// ModelProducesMasks reports whether model can generate pixel masks.
func ModelProducesMasks(key string) bool {
	if spec, ok := FindModelSpec(key); ok {
		return spec.ProducesMasks
	}
	return false
}

// ModelProducesHeatmaps reports whether model generates anomaly heatmaps.
func ModelProducesHeatmaps(key string) bool {
	if spec, ok := FindModelSpec(key); ok {
		return spec.ProducesHeatmaps
	}
	return false
}

func hasNonEmptySliceParam(params map[string]any, key string) bool {
	if params == nil {
		return false
	}
	raw, ok := params[key]
	if !ok || raw == nil {
		return false
	}
	switch v := raw.(type) {
	case []any:
		return len(v) > 0
	case []Box:
		return len(v) > 0
	case [][]float64:
		return len(v) > 0
	case []map[string]any:
		return len(v) > 0
	default:
		return false
	}
}

// StepRequiresInputBoxes reports whether a step running as step 0 (without upstream boxes)
// requires an explicit input_box_source (or manual boxes in single-image invoke).
// SAM 2.1 requires boxes (unless points are provided); SAM 3 requires boxes ONLY in box/exemplar
// mode without inline exemplar_boxes, and does NOT require boxes in PCS "text" mode;
// YOLOE-26 requires boxes ONLY in "visual" (SAVPE) mode without inline exemplar_boxes.
func StepRequiresInputBoxes(model string, params map[string]any) bool {
	switch model {
	case ModelSAM2, ModelBoxFilter:
		return true
	case ModelSAM3:
		mode := strings.ToLower(strings.TrimSpace(strParam(params, "prompt_mode", "box")))
		textPrompt := strings.TrimSpace(strParam(params, "text_prompt", ""))
		if mode == "text" || (mode == "" && textPrompt != "") {
			return false
		}
		if mode == "exemplar" && hasNonEmptySliceParam(params, "exemplar_boxes") {
			return false
		}
		return true
	case ModelYOLOE26:
		mode := strings.ToLower(strings.TrimSpace(strParam(params, "prompt_mode", "text")))
		if mode == "visual" && !hasNonEmptySliceParam(params, "exemplar_boxes") {
			return true
		}
		return false
	default:
		return false
	}
}

// StepUsesBatchMode reports whether a step relies on cross-image batch mutual scoring,
// global domain clustering, or multi-subdomain pseudo-OK bootstrapping and therefore
// must execute via the trainer batch queue rather than auto-binding to a single-image service.
func StepUsesBatchMode(model string, params map[string]any) bool {
	if model == ModelMuSc || model == ModelDomainGroup {
		return true
	}
	if model == ModelDINOv2 || model == ModelDINOv3 || model == ModelAnomalib {
		groupBy := strings.ToLower(strings.TrimSpace(strParam(params, "group_by", "none")))
		if (groupBy != "" && groupBy != "none") || boolParam(params, "auto_bootstrap_ok", false) {
			return true
		}
	}
	if model == ModelDINOv2 || model == ModelDINOv3 {
		method := strings.ToLower(strings.TrimSpace(strParam(params, "method", "subspacead")))
		return method != "memory_bank" && boolParam(params, "batch_zero_shot", false)
	}
	return false
}

// StepRequiresOKSamples reports whether a step requires OK positive samples.
// DINOv2 with batch_zero_shot=true (SubspaceAD batch PCA), Anomalib WinCLIP,
// auto_bootstrap_ok=true (pseudo-OK bootstrapping), and MuSc require zero external OK samples.
func StepRequiresOKSamples(model string, params map[string]any) bool {
	spec, ok := FindModelSpec(model)
	if !ok || !spec.NeedsOKSamples {
		return false
	}
	if (model == ModelDINOv2 || model == ModelDINOv3 || model == ModelAnomalib) && boolParam(params, "auto_bootstrap_ok", false) {
		return false
	}
	if model == ModelDINOv2 || model == ModelDINOv3 {
		method := strings.ToLower(strings.TrimSpace(strParam(params, "method", "subspacead")))
		if method != "memory_bank" && boolParam(params, "batch_zero_shot", false) {
			return false
		}
	}
	if model == ModelAnomalib {
		alg := strings.ToLower(strings.TrimSpace(strParam(params, "algorithm", "patchcore")))
		if alg == "winclip" {
			return false
		}
	}
	return true
}

// probeWeights inspects modelsDir on disk for all required (and optional) files of spec.
func probeWeights(modelsDir string, spec ModelSpec) (bool, []WeightFileStatus) {
	if len(spec.Weights) == 0 {
		return true, []WeightFileStatus{}
	}
	allReady := true
	statuses := make([]WeightFileStatus, 0, len(spec.Weights))
	for _, w := range spec.Weights {
		st := WeightFileStatus{WeightFileSpec: w}
		candidates := append([]string{w.Path}, w.Alternatives...)
		for _, rel := range candidates {
			full := filepath.Join(modelsDir, filepath.FromSlash(rel))
			fi, err := os.Stat(full)
			if err != nil {
				continue
			}
			if w.IsDir {
				if fi.IsDir() {
					sz, files := dirSizeAndCount(full)
					if files > 0 {
						st.Present = true
						st.SizeBytes = sz
						break
					}
				}
			} else if fi.Mode().IsRegular() && fi.Size() > 0 {
				st.Present = true
				st.SizeBytes = fi.Size()
				break
			}
		}
		if !st.Present && !w.Optional {
			allReady = false
		}
		statuses = append(statuses, st)
	}
	return allReady, statuses
}

func dirSizeAndCount(root string) (int64, int) {
	var total int64
	var count int
	_ = filepath.WalkDir(root, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if fi, err := d.Info(); err == nil && fi.Mode().IsRegular() && fi.Size() > 0 {
			total += fi.Size()
			count++
		}
		return nil
	})
	return total, count
}
