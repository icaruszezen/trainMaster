package prelabel

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
)

// ModelCatalog lists all 6 supported pre-annotation models from 预标注.md.
var ModelCatalog = []ModelSpec{
	{
		Key:            ModelDINOv2,
		Name:           "DINOv2 特征记忆库",
		Category:       "anomaly",
		Description:    "基于正常产品图（OK 正样本）构建 DINOv2 ViT-S/14 patch 特征记忆库，对异常图计算差异热图并提取候选缺陷框。",
		Execution:      "trainer",
		Venv:           "prelabel-core",
		License:        "Apache-2.0",
		NeedsOKSamples: true,
		ProducesBoxes:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vits14_pretrain.pth",
				IsDir:       false,
				Description: "DINOv2 ViT-S/14 预训练权重",
				ApproxSize:  "85 MB",
				DownloadURL: "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
			},
		},
		DownloadHint: "curl -fL -o /data/prelabel/models/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
		DefaultParams: map[string]any{
			"max_boxes":       3,
			"score_threshold": 0.45,
			"min_area":        120,
			"default_label":   "defect",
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
		Key:                  ModelSAM3,
		Name:                 "SAM 3 像素级分割",
		Category:             "segmentation",
		Description:          "基于上游检测框或已有标注框生成像素级缺陷 mask（PNG + COCO RLE），并可选以 mask 最小外接矩形收紧目标框。",
		Execution:            "trainer",
		Venv:                 "prelabel-core",
		License:              "SAM License",
		CommercialRestricted: true,
		LicenseWarning:       "SAM 3 遵循 SAM License（商用受限），请确保用于研究或合规授权场景。",
		NeedsInputBoxes:      true,
		ProducesBoxes:        true,
		ProducesMasks:        true,
		Weights: []WeightFileSpec{
			{
				Path:        "sam3/sam3.pt",
				IsDir:       false,
				Description: "SAM 3 模型权重（亦兼容 sam3 目录下的权重文件）",
				ApproxSize:  "3.3 GB",
				MSRepo:      "facebook/sam3",
			},
		},
		DownloadHint: "modelscope download --model facebook/sam3 --local-dir /data/prelabel/models/sam3 --include '*.pt' '*.json' '*.txt' 'LICENSE'",
		DefaultParams: map[string]any{
			"mask_mode":            "largest",
			"confidence_threshold": 0.50,
			"tighten_boxes":        true,
		},
	},
	{
		Key:                ModelVLM,
		Name:               "VLM 视觉大模型审核",
		Category:           "review",
		Description:        "由平台服务端直连 OpenAI 兼容或 Anthropic 视觉大模型（如 Qwen3-VL），支持正常参考图三栏对比与多次投票，判定真假缺陷、归类并输出文字依据；支持逐框审核与无框整图判定。",
		Execution:          "server",
		Venv:               "",
		License:            "外部/内网 API",
		SupportsWholeImage: true,
		ProducesBoxes:      true,
		ProducesVerdicts:   true,
		Weights:            []WeightFileSpec{},
		DefaultParams: map[string]any{
			"votes":            2,
			"workers":          4,
			"hint":             "正常边缘应完整光滑；边缘缺口、裂纹、划痕、凹坑、明显污渍算缺陷，正常反光和均匀纹理不算缺陷。",
			"whole_image_mode": false,
			"drop_rejected":    true,
		},
	},
	{
		Key:                  ModelLocateAnything,
		Name:                 "LocateAnything-3B 视觉定位",
		Category:             "detection",
		Description:          "NVIDIA 视觉定位大模型，支持密集与长尾目标的开放检测（detect）、短语定位（ground）与点定位（point），在训练节点独立虚拟环境中运行。",
		Execution:            "trainer",
		Venv:                 "prelabel-locate",
		License:              "NVIDIA License（仅非商用）",
		CommercialRestricted: true,
		LicenseWarning:       "LocateAnything-3B 为非商用许可，仅限实验研究与技术验证。",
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
			"mode":       "detect",
			"categories": []string{"defect", "scratch", "dent"},
			"phrase":     "",
			"threshold":  0.30,
			"max_boxes":  30,
		},
	},
	{
		Key:            ModelAnomalib,
		Name:           "Anomalib 工业异常检测",
		Category:       "anomaly",
		Description:    "工业级异常检测套件（PatchCore / CFA / AnomalyDINO），使用 OK 正样本训练模板并评分出框，可替代 DINOv2 特征记忆库，在训练节点独立虚拟环境中运行。",
		Execution:      "trainer",
		Venv:           "prelabel-anomalib",
		License:        "Apache-2.0",
		NeedsOKSamples: true,
		ProducesBoxes:  true,
		Weights: []WeightFileSpec{
			{
				Path:        "dinov2_vitb14_timm",
				IsDir:       true,
				Description: "Anomalib DINOv2 ViT-B/14 骨干权重目录",
				ApproxSize:  "330 MB",
				HFRepo:      "timm/vit_base_patch14_dinov2.lvd142m",
			},
		},
		DownloadHint: "HF_ENDPOINT=https://hf-mirror.com hf download timm/vit_base_patch14_dinov2.lvd142m --local-dir /data/prelabel/models/dinov2_vitb14_timm",
		DefaultParams: map[string]any{
			"algorithm":       "patchcore",
			"max_boxes":       3,
			"score_threshold": 0.50,
			"min_area":        120,
			"default_label":   "defect",
		},
	},
}

// RecommendedPresets defines built-in recommended workflows from 预标注.md.
// Users may pick one as a starting point, customize steps, or run any single model alone.
var RecommendedPresets = []WorkflowPreset{
	{
		Key:            "defect_recommended",
		Name:           "推荐流程：工业缺陷自动标注（DINOv2 → VLM → SAM 3）",
		Badge:          "推荐",
		Description:    "先用 OK 正样本建立 DINOv2 正常特征记忆库提取异常候选框，再由 VLM 结合正常参考图三栏对比与双次投票过滤误报并归类，最后用 SAM 3 生成像素级 mask 并收紧外接框。",
		NeedsOKSamples: true,
		Steps: []PresetStep{
			{
				Model:  ModelDINOv2,
				Title:  "DINOv2 正常记忆库候选框",
				Params: map[string]any{"max_boxes": 3, "score_threshold": 0.45, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:  ModelVLM,
				Title:  "VLM 对比审核与缺陷命名",
				Params: map[string]any{"votes": 2, "workers": 4, "drop_rejected": true, "hint": "正常边缘完整光滑；边缘缺口、裂纹、划痕、凹坑、深色污渍算缺陷，反光和均匀纹理不算。"},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 抠图与外接框收紧",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:            "anomalib_defect_recommended",
		Name:           "工业异常检测进阶（Anomalib → VLM → SAM 3）",
		Badge:          "工业异常",
		Description:    "使用 Anomalib（PatchCore / CFA / AnomalyDINO）替代手搓记忆库建立 OK 模板并出框，经 VLM 复核后由 SAM 3 生成像素级 mask。",
		NeedsOKSamples: true,
		Steps: []PresetStep{
			{
				Model:  ModelAnomalib,
				Title:  "Anomalib 异常检测模板评分",
				Params: map[string]any{"algorithm": "patchcore", "max_boxes": 3, "score_threshold": 0.50, "min_area": 120, "default_label": "defect"},
			},
			{
				Model:  ModelVLM,
				Title:  "VLM 对比审核与归类",
				Params: map[string]any{"votes": 2, "workers": 4, "drop_rejected": true, "hint": "对比正常参考图判断候选区是否为真实缺陷，并归类缺陷类型。"},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 像素级 mask",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:            "open_vocab_recommended",
		Name:           "推荐流程：零部件 / 开放词表定位（GroundingDINO → VLM → SAM 3）",
		Badge:          "无需 OK 图",
		Description:    "无需正常图，使用 GroundingDINO 根据英文/项目类别提示定位目标，可选经 VLM 复核去误报并用 SAM 3 产出精细 mask。",
		NeedsOKSamples: false,
		Steps: []PresetStep{
			{
				Model:  ModelGroundingDINO,
				Title:  "GroundingDINO 文本提示定位",
				Params: map[string]any{"caption": "defect . scratch . dent . stain", "box_threshold": 0.30, "text_threshold": 0.25, "max_boxes": 20},
			},
			{
				Model:    ModelVLM,
				Optional: true,
				Title:    "VLM 审核确认与归类",
				Params:   map[string]any{"votes": 2, "workers": 4, "drop_rejected": true, "hint": "确认检测框内是否为真实目标/缺陷并给出准确类别。"},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 抠图与外接框收紧",
				Params:   map[string]any{"mask_mode": "largest", "confidence_threshold": 0.50, "tighten_boxes": true},
			},
		},
	},
	{
		Key:            "locate_recommended",
		Name:           "密集 / 长尾目标定位（LocateAnything-3B → SAM 3）",
		Badge:          "长尾定位",
		Description:    "使用 NVIDIA LocateAnything-3B 定位密集或长尾目标，再由 SAM 3 生成像素级 mask 与紧致边界框。",
		NeedsOKSamples: false,
		Steps: []PresetStep{
			{
				Model:  ModelLocateAnything,
				Title:  "LocateAnything-3B 定位",
				Params: map[string]any{"mode": "detect", "categories": []string{"part", "defect"}, "threshold": 0.30, "max_boxes": 30},
			},
			{
				Model:    ModelSAM3,
				Optional: true,
				Title:    "SAM 3 像素级分割",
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

// ValidModelKey reports whether key is one of the 6 supported models.
func ValidModelKey(key string) bool {
	_, ok := FindModelSpec(key)
	return ok
}

// LocalModelKeys lists the 5 models that run on training nodes.
var LocalModelKeys = []string{
	ModelDINOv2,
	ModelGroundingDINO,
	ModelSAM3,
	ModelLocateAnything,
	ModelAnomalib,
}

// IsLocalModel reports whether model executes on a GPU/CPU training node.
func IsLocalModel(key string) bool {
	return slices.Contains(LocalModelKeys, key)
}

// probeWeights inspects modelsDir on disk for all required files of spec.
func probeWeights(modelsDir string, spec ModelSpec) (bool, []WeightFileStatus) {
	if len(spec.Weights) == 0 {
		return true, []WeightFileStatus{}
	}
	allReady := true
	statuses := make([]WeightFileStatus, 0, len(spec.Weights))
	for _, w := range spec.Weights {
		st := WeightFileStatus{WeightFileSpec: w}
		full := filepath.Join(modelsDir, filepath.FromSlash(w.Path))
		fi, err := os.Stat(full)
		if err == nil {
			if w.IsDir {
				if fi.IsDir() {
					sz, files := dirSizeAndCount(full)
					if files > 0 {
						st.Present = true
						st.SizeBytes = sz
					}
				}
			} else if fi.Mode().IsRegular() && fi.Size() > 0 {
				st.Present = true
				st.SizeBytes = fi.Size()
			}
		}
		if !st.Present {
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
