# 工业外观缺陷智能预标注流水线（原生集成指南）

本文档说明 TrainMaster 原生集成的工业缺陷 7 阶段 AI 自动预标注流水线的完整架构、内置模板、参数调优、非破坏式版本与阶段级免重跑能力，以及导出与人工审图闭环。

---

## 1. 核心架构与 7 阶段流水线

TrainMaster 将经过产线验证的工业外观缺陷预标注流程完整融入 `pipeline`、`prelabel`、`trainer`、`review` 与前端控制台，**零外部服务依赖**：

```text
Stage ① 数据质检与去重
  ├─ 校验 OK 正样本数（推荐 50–100 张；<20 张给出非阻断黄色提醒）
  ├─ 按内容 SHA-256 对 OK 样本自动去重，记录去重统计
  └─ 自动继承关联项目类别表（未关联项目时回退默认 8 类闭集工业缺陷）
        │
Stage ② Python 前处理 + 异常检测 + OK 自校准 + 原始浮点热图持久化
  ├─ 显式 Python（OpenCV）前处理节点：可选去噪滤波（gaussian / bilateral / mean）与工件对齐（contour / sift），自动同步处理 OK 图集，支持 coord_transform 自动坐标还原
  ├─ 异常检测模型（Anomalib PatchCore + DINOv2 等，或 DINOv2 SubspaceAD / Memory Bank）
  ├─ OK 样本 P99 / 均值+3σ 自动阈值校准 + OK 回检误报统计（ok_recheck_fp），校准阈值自动透传给下游 Python 节点（ctx.calibration）
  ├─ 持久化未归一化原始 float32 异常分数图（raw_heatmaps/*.tmhm.gz，TMHM 二进制压缩格式）
  └─ 基于 DINOv2 全局向量为每张 NG 自动匹配最相似 OK 参考图（nearest_ok）
        │
Stage ③ 三路并行掩码生成 + result_merge 像素级汇总（支持各路独立开关与自动跳过）
  ├─ 支路 1（mask · 默认启用）：Python 热核 SAM 提示框（sam_ratio=0.80, min_core_ratio=0.20，同时输出热核兜底掩码）→ SAM 3 像素分割（sam_conf=0.20, fallback_to_input_mask=true, union_masks=true）
  ├─ 支路 2（heat · 默认启用）：Python heat 热核收缩直出（heat_ratio=0.80, min_core_ratio=0.20，直接输出热核掩码与框）
  ├─ 支路 3（vis · 默认停用可一键开启）：Python vis 整图 min-max 映射 0–255 后按 vis_thr=200 二值化提取 8-连通域
  └─ result_merge 多路掩码汇总：像素级并集（mask_union，默认）或交集（mask_intersection）→ 8-连通域统一出框 + PNG Mask + COCO RLE + heat_stats；停用支路的独占上游节点自动标记 skipped 跳过执行
        │
Stage ④ 确定性几何后处理（box_filter）
  └─ 置信度范围 → 面积占比过滤（min_box_frac=0.0002, max_box_frac=0.70）→ 像素最小面积 → NMS IoU（默认 0 关闭）→ 嵌套包含去重（contain_thr=0.90）→ Top-K 截断（max_boxes=2）
        │
Stage ⑤⑥ 严格三图协议 VLM 审核与闭集打标签（strict_3img）
  ├─ 固定不可改 System Prompt（工业质检专家规则）+ 可选 object_context 追加为「物体情况：…」
  ├─ 闭集缺陷类型严格校验（仅允许项目类别 / 预设列表，未命中归入「未分类」，严禁编造新类）
  ├─ 3 张带左上角标图片独立发送（IMAGE 1 最相似 OK 原图 · IMAGE 2 带框待检整图 · IMAGE 3 严格原始 bbox 零外扩 640px 高清特写）
  ├─ 横向拼接三图对比板落盘 review_panels/，仅供人工复核与审计溯源，绝不拼图送给模型
  ├─ temperature=0.1，默认 enable_thinking=false（兼容 vLLM / Ollama / SGLang，HTTP 400 自动回退）；失败重试 1 次
  ├─ 解析失败保留候选框并标记 review_status="needs_review"（绝不自动删除）
  ├─ 可选云端复核兜底（cloud_mode: off | low | all + cloud_preset_id + cloud_conf_threshold）
  └─ 位置姿态（倾斜 N°）与物品完整性（物品残缺）仅作红色图级提醒，严格不写入缺陷标签或 COCO/YOLO 类别
        │
Stage ⑦ 五联图质检、漏斗指标、阶段重跑、导出与人工审图闭环
  ├─ 预标注任务详情页：漏斗 KPI 条、OK 自校准卡片、非破坏式版本切换、五联对比图（原图|热图|Mask|候选框|标注框）、逐框 VLM 审计弹窗
  ├─ 阶段级免重跑：调阈值/后处理秒级重算出框支持 mask / heat / vis 多选 + union / intersection 像素组合（免重跑异常推理）；VLM 独立审核打标签（免重跑检测与 SAM）
  ├─ 按需导出：全量 ZIP / 仅 COCO / 仅 YOLO / 仅 Mask / 在线 HTML 质检报告
  └─ 一键同步任意激活版本到「模型审图」工作台（携带热力图、红字提醒与三图对照板）
```

---

## 2. 内置可视化流水线模板与快捷预设

### 2.1 可视化流水线模板（AI 流水线画布）

排序前三位的内置模板覆盖最新三路并行 Python 工业规范方案、单路完整方案与极速方案（原有全部内置模板完整保留于其后）：

| 排序 | 内置 Key | 模板名称 | 节点链路 | 适用场景 |
| --- | --- | --- | --- | --- |
| 1 | `builtin_industrial_autolabel_3branch_py` | 工业缺陷智能预标注（Python 前处理 → Anomalib → 三路并行 mask/heat/vis 汇总 → VLM） | `Start → Python 前处理 → Anomalib → [Python SAM 提示框 → SAM 3 ‖ Python heat 热核 ‖ Python vis 阈值] → result_merge (mask_union) → box_filter → VLM (strict_3img) → End` | 最新工业质检标准方案，支持 Python 前处理、三路并行输出像素级并/交集汇总、单路开关自动跳过与热核兜底 |
| 2 | `builtin_industrial_autolabel_full` | 工业缺陷全自动预标注（Anomalib → SAM 3 → 框后处理 → VLM 严格三图） | `Start → Anomalib → SAM 3 → box_filter → VLM (strict_3img) → End` | 高精度单路产线外观质检，需像素级 Mask + 严格三图去误报分类 |
| 3 | `builtin_dinov2_fast_autolabel` | 工业缺陷极速预标注（DINOv2 kNN 热核出框 → 框后处理 → VLM 严格三图） | `Start → DINOv2 (heat) → box_filter → VLM (strict_3img) → End` | 快速冷启动与大批量筛查，免跑 SAM，直接由热核收缩出框与 Mask |

此外，OpenCV Python 节点内置模板库新增 4 套标准工业脚本模板：`industrial_preprocess`（去噪+对齐）、`heatmap_sam_prompt`（热核 SAM 提示框与兜底掩码）、`heatmap_heat_core`（热核收缩直出）、`heatmap_vis_threshold`（整图 0–255 阈值二值化）。

### 2.2 新建预标注任务快捷预设

- `industrial_autolabel_3branch_py`：**工业缺陷三路并行 Python 预标注（默认启用 `mask + heat` 掩码并集，`vis` 一键可开）**（有 VLM 预设时默认首选推荐）。
- `industrial_autolabel_full`：**工业缺陷完整预标注（Anomalib → SAM 3 → 框后处理 → VLM）**。
- `industrial_autolabel_fast_knn`：**工业缺陷极速预标注（DINOv2 热核 → 框后处理 → VLM）**。

---

## 3. 阶段级重跑与非破坏式标注版本

所有阶段重跑均写入 `prelabel_job_annotations` 与 `prelabel_job_annotation_images`，**绝不覆盖历史版本**，可在详情页随时切换激活版本并同步到人工审图任务。

| 接口 | 方法 | 作用 |
| --- | --- | --- |
| `/api/v1/prelabel/jobs/{id}/annotations` | `GET` | 列出任务的所有非破坏式标注版本（v1, v2, ...）及漏斗统计 |
| `/api/v1/prelabel/jobs/{id}/annotations/{annID}/activate` | `POST` | 切换并激活指定标注版本，同步刷新任务图库与汇总统计 |
| `/api/v1/prelabel/jobs/{id}/recompute-boxes` | `POST` | 基于 `raw_heatmaps/*.tmhm.gz` 与已有 Mask 支持多选 `box_sources`（`mask`/`heat`/`vis`）、`combine_mode`（`union`/`intersection`）、阈值倍率、`heat_ratio`、`min_core_ratio`、`vis_thr` 及后处理参数秒级重算出框，生成新版本 |
| `/api/v1/prelabel/jobs/{id}/vlm-relabel` | `POST` | 基于指定候选框版本独立执行严格三图 VLM 审核打标签（免重跑检测与 SAM），生成新版本 |
| `/api/v1/prelabel/jobs/{id}/sync-review` | `POST` | 将当前激活版本（或指定 `annotation_id`）同步生成新的「模型审图」任务 |
| `/api/v1/prelabel/jobs/{id}/images/{jobImageID}/compare5` | `GET` | 服务端实时合成五联对比 JPEG（`原图 \| 热图 \| Mask \| 无标签框 \| 带编号+类型标注框`） |
| `/api/v1/prelabel/jobs/{id}/report` | `GET` | 在线渲染全链路 HTML 质检报告（含漏斗、OK 校准、类别分布、五联图与红字异常汇总） |
| `/api/v1/prelabel/jobs/{id}/exports?what=all\|coco\|yolo\|masks\|report` | `POST` | 创建按需导出下载票据 |

---

## 4. 关键参数调优建议

1. **OK 正样本数量与质量**
   - 建议 **50–100 张**覆盖正常光照、纹理和微小位移变化的 OK 图（少于 20 张会在界面提示非阻断黄色警告）。
   - 系统自动按 SHA-256 去除完全重复的 OK 图，避免偏置 P99 阈值。
2. **三路并行出框与 `result_merge` 开关**
   - 默认启用 **`mask` + `heat`（`mask_union` 像素并集）**：`mask` 支路通过 SAM 3（`sam_conf=0.20` + `fallback_to_input_mask=true`）贴合清晰边缘，`heat` 支路（`heat_ratio=0.80, min_core_ratio=0.20`）保底低对比度划痕与渐变脏污。
   - 若需额外引入整图 min-max 归一化高热区，可在 `result_merge` 中一键打开 **`vis`**（`vis_thr=200`）；若追求极低误报，可将汇总策略切换为 **`mask_intersection`（像素交集）**。
   - 停用任意支路后，执行引擎自动跳过该支路的独占上游节点（记录 `skipped`），零额外算力浪费。
3. **阈值倍率（`threshold_multiplier`）与二次重算**
   - 首轮运行建议保持 `calibration_mode="p99"`、`threshold_multiplier=1.0`。
   - 若发现漏检，可在详情页点击**「调阈值/后处理重算」**将倍率下调至 `0.7×–0.85×` 或开启 `vis` 支路，秒级查看新版本结果；若背景噪点过多，上调至 `1.15×–1.4×` 或改用 `intersection` 交集。
4. **预处理滤波与自动对齐**
   - 传感器高频噪点多时可在 Python 前处理节点中开启 `aug_filter="bilateral"`（保边去噪）或 `"gaussian"`（核大小取奇数 3/5）。
   - 治具存在轻微旋转/位移时可尝试 `align_impl="contour"` 或 `"sift"`；若某张图对齐失败会自动回退原图并通过 `coord_transform` 确保输出框坐标始终还原至原始图像坐标系。
5. **VLM 严格三图审核与云端兜底**
   - `review_protocol="strict_3img"` 默认关闭思考链（`disable_thinking=true`），大幅降低延迟并稳定 JSON 格式。
   - 在 `object_context` 中用 1–2 句话描述产品的正常纹理、倒角反光等“非缺陷特征”，可显著降低 VLM 误杀率。
   - 对关键批次可开启 `cloud_mode="low"` + `cloud_conf_threshold=0.65`，仅将本地小模型拿不准或解析失败的候选框送云端大模型复核，兼顾成本与准确率。

---

## 5. 默认工业缺陷闭集类别表

当预标注任务未关联项目（或关联项目未配置类别）时，严格三图 VLM 审核默认使用以下 8 类闭集缺陷表：

`边缘不完整/缺损`、`凹陷`、`磕碰`、`开裂`、`划痕`、`脏污`、`刮伤`、`异物`

- VLM 返回的 `type` 会与闭集表做严格校验（支持空白归一化与精确子串匹配）；未命中任何允许类别时一律归一化为 **`未分类`**，绝不产生脏类别。
- 位置偏移（`倾斜 N°`）与物品残缺（`物品残缺`）只记录于 `image_flags` 字段，在五联图卡片、HTML 报告和审图侧边栏以醒目红色标签提醒，**绝不写入 VOC/COCO/YOLO 缺陷标签**。
