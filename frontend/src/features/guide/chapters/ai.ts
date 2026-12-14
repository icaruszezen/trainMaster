import aiConfigCenterImg from "@/features/guide/assets/ai-config-center.webp"
import aiPipelinesEditorImg from "@/features/guide/assets/ai-pipelines-editor.webp"
import aiPipelinesLibraryImg from "@/features/guide/assets/ai-pipelines-library.webp"
import prelabelHubImg from "@/features/guide/assets/prelabel-hub.webp"
import prelabelJobDetailImg from "@/features/guide/assets/prelabel-job-detail.webp"
import type { GuideChapter } from "@/features/guide/types"

export const aiChapters: GuideChapter[] = [
  {
    id: "prelabel",
    groupId: "ai",
    title: "智能预标注与自动审图闭环",
    shortTitle: "智能预标注",
    summary:
      "位于侧边栏「AI → 智能预标注」，集成 DINOv2 / SubspaceAD、Anomalib、MuSc（零 OK 互评）、LLMDet、GroundingDINO、YOLOE-26、WeVisOne-VL、LocateAnything-3B、SAM 2.1、SAM 3（支持 PCS 概念分割）与多模态 LLM / VLM（审核与直接定位）11 大模型：支持单模型独立试跑调参，或自由编排纯本地/含 LLM 复核的推荐流程并自动生成待复核的模型审图任务。",
    moduleId: "prelabel",
    targetPath: "/ai/prelabel",
    targetLabel: "智能预标注",
    keywords: [
      "AI",
      "智能预标注",
      "预标注",
      "DINOv2",
      "SubspaceAD",
      "MuSc",
      "LLMDet",
      "GroundingDINO",
      "YOLOE-26",
      "WeVisOne-VL",
      "SAM 2.1",
      "SAM 3",
      "VLM",
      "LLM",
      "LocateAnything",
      "Anomalib",
      "OK 正样本",
      "单图试跑",
      "异常热力图",
      "自动审图",
      "COCO",
      "Mask",
    ],
    sections: [
      {
        id: "prelabel-hub",
        title: "智能预标注主工作区",
        summary:
          "聚焦「预标注任务」与「单图试跑与调参」两大高频执行入口，顶部同时汇总模型在线服务与已就绪模型状态，点击可直达「AI配置中心」。",
        figures: [
          {
            id: "fig-prelabel-hub",
            src: prelabelHubImg,
            alt: "智能预标注主页面截图，展示 AI 侧边栏分组、任务统计、预标注任务列表与直达人工审图入口",
            caption:
              "智能预标注工作区：KPI 概览、预标注任务/单图试跑切换、AI配置中心快捷入口与自动生成审图",
            width: 1440,
            height: 940,
            callouts: [
              {
                index: 1,
                label: "AI配置中心、单图试跑与新建任务",
                description:
                  "右上角可快速跳转「AI配置中心」管理模型服务/权重/LLM，或进入「单图试跑」对单个模型交互式调参验证，满意后再发起「新建预标注任务」。",
                x: 85.0,
                y: 10.2,
                box: { x: 72.5, y: 8.2, width: 25.8, height: 4.0 },
              },
              {
                index: 2,
                label: "任务与 AI 基础设施概览卡片",
                description:
                  "实时展示预标注任务数、已自动生成的审图任务数，以及运行中的模型在线服务数与已就绪模型/在线节点数；点击右侧两张卡片可直接进入「AI配置中心」对应页签。",
                x: 59.0,
                y: 25.8,
                box: { x: 19.3, y: 19.2, width: 79.0, height: 13.2 },
              },
              {
                index: 3,
                label: "预标注任务与单图试跑页签",
                description:
                  "在「预标注任务」批量调度列表与「单图试跑与调参」交互画布之间快速切换；单图试跑支持优先复用已部署的模型在线服务或指定节点/显卡按需执行。",
                x: 28.0,
                y: 36.7,
                box: { x: 19.3, y: 34.7, width: 17.5, height: 4.0 },
              },
              {
                index: 4,
                label: "一键进入自动生成的审图工作台",
                description:
                  "批量预标注完成后会自动创建待复核的模型审图任务（排除已选 OK 正样本），点击「进入人工审图」即可逐图核对并合并为审图版本。",
                x: 85.0,
                y: 51.5,
                box: { x: 81.3, y: 49.8, width: 7.5, height: 3.3 },
              },
            ],
          },
        ],
        steps: [
          {
            title: "前置检查：在「AI配置中心」就绪权重或 LLM 接口",
            description:
              "首次使用前可在侧边栏「AI → AI配置中心」上传或在线拉取本地模型权重、按需部署常驻模型在线服务，以及配置多模态 LLM / VLM 接口预设。",
          },
          {
            title: "选择多数据集与 OK 正常正样本",
            description:
              "点击「新建预标注任务」，选择 1–50 个数据集并可选绑定项目；通过缩略图点选、整库 OK 开关或子目录前缀标记正常品 OK 正样本，并可星标 1 张作为对照参考图。",
          },
          {
            title: "套用纯本地或 LLM 复核预设流程",
            description:
              "既可直接选用无需 LLM 的纯本地异常热力图/开放检测流程，也可串联 LLM / VLM 三栏对比投票与 SAM 3 像素分割；运行中支持优先复用常驻模型在线服务。",
          },
        ],
      },
      {
        id: "prelabel-detail-and-review",
        title: "任务结果回看、导出与审图闭环",
        summary:
          "任务详情页完整呈现每步流水线产出、有效框/VLM 拒绝误报框统计与结果画廊，并自动衔接人工审图与 COCO + Mask 导出。",
        figures: [
          {
            id: "fig-prelabel-job-detail",
            src: prelabelJobDetailImg,
            alt: "预标注任务详情页截图，显示 3 步流程链路、统计指标与带框/Mask 徽标的待预标注结果画廊",
            caption:
              "预标注任务详情：多步流水线状态、类别分布、结果筛选画廊与审图/导出入口",
            width: 1600,
            height: 1244,
            callouts: [
              {
                index: 1,
                label: "审图工作台直达与 COCO+Mask 导出",
                description:
                  "点击「进入人工审图工作台」打开自动生成的审图任务（右侧栏将展示 VLM 判定依据与 SAM 3 掩码/热力图链接）；或导出含 coco.json、RLE 掩码、masks/*.png 与 summary.json 的完整压缩包。",
                x: 34.0,
                y: 16.5,
                box: { x: 19.3, y: 14.2, width: 37.0, height: 4.5 },
              },
              {
                index: 2,
                label: "流水线执行链路与自动生成审图状态",
                description:
                  "按步骤展示各模型产出框数与 VLM 拒检误报数，并在末端清晰标注自动生成的审图任务编号。",
                x: 42.0,
                y: 30.5,
                box: { x: 20.5, y: 26.5, width: 48.0, height: 7.5 },
              },
              {
                index: 3,
                label: "结果画廊与多维筛选",
                description:
                  "在「待预标注结果」与「OK 正样本」之间切换，按有效框、无框/OK、含 VLM 拒绝框、含 SAM 3 Mask 筛选并点击任意缩略图查看热力图、掩码与 VLM 文字依据。",
                x: 56.0,
                y: 64.0,
                box: { x: 20.5, y: 56.0, width: 76.5, height: 22.0 },
              },
            ],
          },
        ],
      },
    ],
  },
  {
    id: "ai-pipelines",
    groupId: "ai",
    title: "AI流水线：Dify 风格可视化节点模板编排",
    shortTitle: "AI流水线",
    summary:
      "位于侧边栏「AI → AI流水线」，支持以节点式画布自由编排 11 大 AI 视觉模型、模型仓库 YOLO 模型以及框过滤、多路结果合并与条件分支（IF/ELSE）节点，精细配置每个节点的上游输入变量映射与启用输出产物，并与「智能预标注」双向打通。",
    moduleId: "ai-pipelines",
    targetPath: "/ai/pipelines",
    targetLabel: "AI流水线",
    keywords: [
      "AI",
      "AI流水线",
      "流水线",
      "模板",
      "节点",
      "DAG",
      "Dify",
      "输入输出",
      "变量映射",
      "条件分支",
      "IF/ELSE",
      "多路结果合并",
      "NMS",
      "检测框过滤",
      "YOLO",
      "JSON 导入导出",
    ],
    sections: [
      {
        id: "ai-pipelines-library",
        title: "流水线模板库与迷你拓扑预览",
        summary:
          "统一管理自定义流水线与系统内置起始模板，每张卡片内置迷你拓扑预览图、结构校验状态及「智能预标注」兼容徽标。",
        figures: [
          {
            id: "fig-ai-pipelines-library",
            src: aiPipelinesLibraryImg,
            alt: "AI流水线模板库页面截图，展示 KPI 概览、分类筛选、迷你拓扑预览卡片及新建与 JSON 导入入口",
            caption:
              "AI流水线模板库：KPI 统计、分类过滤、可视化迷你拓扑卡片与一键发起预标注入口",
            width: 1440,
            height: 940,
            callouts: [
              {
                index: 1,
                label: "导入 JSON 与新建流水线模板",
                description:
                  "右上角可一键进入全屏画布新建空白流水线，或导入由其他环境导出的 `.pipeline.json` 模板文件。",
                x: 88.5,
                y: 10.2,
                box: { x: 80.2, y: 8.2, width: 18.2, height: 4.0 },
              },
              {
                index: 2,
                label: "分类与预标注兼容筛选条",
                description:
                  "按「可直连智能预标注」「纯本地视觉」「VLM 复核」「DAG 高级编排」或「我的自定义」快速筛选并关键词检索模板。",
                x: 42.0,
                y: 38.6,
                box: { x: 19.3, y: 36.8, width: 79.0, height: 3.8 },
              },
              {
                index: 3,
                label: "迷你拓扑预览与快捷操作",
                description:
                  "每张模板卡片直接渲染节点拓扑缩略图、校验通过/草稿徽标与模型构成；兼容模板可直接点击「发起预标注」带入批量任务，系统内置模板支持只读浏览或一键复制为自定义模板。",
                x: 59.0,
                y: 66.0,
                box: { x: 46.0, y: 43.2, width: 25.8, height: 47.0 },
              },
            ],
          },
        ],
      },
      {
        id: "ai-pipelines-editor",
        title: "可视化节点画布与类型化输入输出映射",
        summary:
          "全屏画布编辑器采用左中右三栏布局：左侧 17 类节点组件库、中央交互式贝塞尔连线画布与小地图、右侧 Dify 风格节点属性抽屉。",
        figures: [
          {
            id: "fig-ai-pipelines-editor",
            src: aiPipelinesEditorImg,
            alt: "AI流水线全屏画布编辑器截图，展示左侧节点库、中央多路合并与 IF/ELSE 分支 DAG 以及右侧条件规则与输出开关面板",
            caption:
              "AI流水线画布编辑器：17 类模型与控制节点、带数据类型徽章的连线、小地图导览与右侧变量映射/输出配置抽屉",
            width: 1440,
            height: 940,
            callouts: [
              {
                index: 1,
                label: "左侧 17 类节点组件库",
                description:
                  "按「入口与出口 / AI 视觉模型 / 模型仓库 / 处理与逻辑控制」分组，支持搜索、点击添加或直接拖拽到画布指定位置。",
                x: 12.0,
                y: 45.0,
                box: { x: 3.2, y: 12.0, width: 17.8, height: 86.0 },
              },
              {
                index: 2,
                label: "交互式 DAG 画布与类型数据连线",
                description:
                  "从节点右侧圆点拖出连线即自动按端口类型智能绑定上游输出，连线上实时展示传递的数据徽章（如检测框、数值、IF/ELSE）；底部提供缩放、适应视图、一键整理布局与缩略导览。",
                x: 47.0,
                y: 55.0,
                box: { x: 21.5, y: 38.0, width: 51.0, height: 34.0 },
              },
              {
                index: 3,
                label: "右侧节点属性与输入/输出映射抽屉",
                description:
                  "支持精细改绑任意可达上游节点的已启用输出（如 `{{节点名.boxes}}`）、调节模型超参、配置 IF/ELSE 分支条件、按需开关本节点输出产物以及可选绑定在线服务、节点/GPU、VLM 预设或仓库 YOLO 版本。",
                x: 86.5,
                y: 52.0,
                box: { x: 73.2, y: 12.0, width: 26.5, height: 86.0 },
              },
              {
                index: 4,
                label: "实时结构校验与预标注兼容状态栏",
                description:
                  "顶栏实时展示校验状态（点击可逐条定位高亮问题节点）、预标注兼容状态、撤销/重做、导出 JSON、随时保存草稿以及兼容模板的「发起预标注」直达入口。",
                x: 83.5,
                y: 8.8,
                box: { x: 67.5, y: 6.4, width: 31.8, height: 4.8 },
              },
            ],
          },
        ],
        steps: [
          {
            title: "配置「开始」节点输入并拖入模型与处理节点",
            description:
              "「开始」节点默认提供目标图片与 OK 正样本集、正常参考图、已有候选框、文本提示词等标准槽位，并支持添加自定义输入变量；从左侧组件库拖入所需 AI 模型、YOLO 模型或框过滤/合并/IF-ELSE 节点。",
          },
          {
            title: "连线自动绑定与右侧精细配置输入输出",
            description:
              "从上游节点右侧输出口拉线至下游节点即可自动匹配兼容类型；选中节点后可在右侧抽屉重新绑定任意可达上游节点的具体输出字段、配置模型参数、勾选开启/关闭本节点输出，并在「结束」节点汇总命名最终交付产物（支持多个结束节点承接不同分支）。",
          },
          {
            title: "与「智能预标注」双向复用",
            description:
              "校验通过且为 11 大 AI 模型线性链路的模板会自动标记「可直连预标注」，可直接点击「发起预标注」或在「新建预标注任务」页面选用；反之，在「新建预标注任务」中微调好的多步编排也可一键「另存为流水线模板」。",
          },
        ],
      },
    ],
  },
  {
    id: "model-cicd",
    groupId: "ai",
    title: "模型 CI/CD：基于 AI 流水线的自动迭代训练",
    shortTitle: "模型 CI/CD",
    summary:
      "位于侧边栏「AI → 模型 CI/CD」，复用现有含 YOLO 节点的 AI 流水线（如 YOLO 漏检挖掘），自动完成 P0 目标的 VLM 二次真标签识别、项目类别视觉特征总结、非破坏性累积数据版本构建、YOLO 自动训练、可选固定集防退化评估与 ONNX 导出，并自动替换模型反复迭代。",
    moduleId: "model-cicd",
    targetPath: "/ai/cicd",
    targetLabel: "打开模型 CI/CD",
    keywords: [
      "模型 CI/CD",
      "CI/CD",
      "自动迭代",
      "漏检挖掘",
      "P0 真实标签",
      "类别视觉档案",
      "防退化门控",
      "持续训练",
    ],
    sections: [
      {
        id: "model-cicd-overview",
        title: "端到端自动迭代闭环与类别视觉档案",
        summary:
          "将 AI 流水线产出自动接入「VLM 真标签二次分类 → 审图版本沉淀 → 冻结 DataVersion → YOLO 再训练 → 评估门控 → 替换模型复跑」多轮循环。",
        figures: [
          {
            id: "fig-model-cicd-entry",
            src: aiPipelinesLibraryImg,
            alt: "从 AI 流水线模板库或侧边栏模型 CI/CD 发起自动迭代闭环",
            caption:
              "兼容 YOLO 节点的 AI 流水线模板（如 YOLO 通用漏检挖掘）可直接点击「CI/CD」发起多轮自动迭代闭环",
            width: 1440,
            height: 940,
            callouts: [
              {
                index: 1,
                label: "复用已有 AI 流水线模板",
                description:
                  "在 AI 流水线模板库或新建模型 CI/CD 页面中选中任意含 YOLO 节点的流水线模板，每轮自动将最新晋级模型写入 YOLO 节点复跑。",
                x: 59.0,
                y: 66.0,
                box: { x: 46.0, y: 43.2, width: 25.8, height: 47.0 },
              },
            ],
          },
        ],
        steps: [
          {
            title: "项目级类别视觉档案（VLM 自动从已标注图总结）",
            description:
              "在「项目详情 → 类别」或新建 CI/CD 页面点击「AI 总结全部有标注类别」，系统会从项目已标注数据集中按类别抽样 3–6 张上下文裁剪图交由 VLM 总结中文定义与区分要点；本地暂无样本的类别自动回退为手填中文说明。",
          },
          {
            title: "P0 漏检目标二次真标签识别与双模式门禁",
            description:
              "每轮 AI 流水线输出五桶结果后，系统仅对 P0 漏检桶（可选扩展至 P1）调用独立 VLM 预设做项目闭集分类，并按置信度阈值过滤噪声；支持全自动无人值守与人工审核门禁（暂停于审图工作台确认后再训练）双模式。",
          },
          {
            title: "基线底池 + 跨轮累积版本、评估门控与自动续跑",
            description:
              "每轮新增有效样本以非破坏性审图版本叠加到基线底池构建冻结 DataVersion，自动训练并入库 best.pt；可选绑定固定评估集拦截退化、自动导出 ONNX，并在任务完结后随时追加新数据集继续再跑 N 轮。",
          },
        ],
      },
    ],
  },
  {
    id: "ai-config",
    groupId: "ai",
    title: "AI配置中心：在线服务、权重与 LLM 接入",
    shortTitle: "AI配置中心",
    summary:
      "位于侧边栏「AI → AI配置中心」，集中管理 10 大本地视觉模型的常驻在线服务部署与开放 HTTP API 端口、11 大模型权重上传与在线拉取，以及 OpenAI 兼容 / Anthropic 多模态 LLM 接口预设。",
    moduleId: "ai-config",
    targetPath: "/ai/config",
    targetLabel: "AI配置中心",
    keywords: [
      "AI",
      "AI配置中心",
      "模型在线服务",
      "常驻服务",
      "开放端口",
      "指定显卡",
      "API Key",
      "模型权重配置",
      "权重上传",
      "在线拉取",
      "LLM配置",
      "LLM",
      "VLM",
      "OpenAI",
      "Anthropic",
      "连通性测试",
    ],
    sections: [
      {
        id: "ai-config-overview",
        title: "三大 AI 基础设施配置页签",
        summary:
          "将模型在线服务、模型权重配置与 LLM配置从预标注工作流中解耦出来统一运维，为智能预标注与外部产线系统提供稳定的模型底座。",
        figures: [
          {
            id: "fig-ai-config-center",
            src: aiConfigCenterImg,
            alt: "AI配置中心主页面截图，展示 KPI 概览卡片以及模型在线服务、模型权重配置、LLM配置三大页签",
            caption:
              "AI配置中心：运行态 KPI 概览、三大配置页签切换与常驻模型在线服务卡片",
            width: 1440,
            height: 940,
            callouts: [
              {
                index: 1,
                label: "四项 AI 基础设施状态概览",
                description:
                  "直观呈现模型在线服务运行数、模型权重就绪度、LLM 预设数量（含默认预设名）及在线算力节点/GPU 数量；点击前三张卡片可直接切换至对应配置页签。",
                x: 59.0,
                y: 25.8,
                box: { x: 19.3, y: 19.2, width: 79.0, height: 13.2 },
              },
              {
                index: 2,
                label: "模型在线服务 / 模型权重配置 / LLM配置",
                description:
                  "在「模型在线服务」「模型权重配置」「LLM配置」三个页签间一键切换，分别负责常驻部署开放 API、权重文件管理以及多模态大模型端点接入。",
                x: 34.8,
                y: 36.7,
                box: { x: 19.3, y: 34.7, width: 31.0, height: 4.0 },
              },
              {
                index: 3,
                label: "一键部署常驻模型服务",
                description:
                  "点击「部署模型服务」，按模型、训练节点、物理 GPU 卡与开放端口号部署常驻推理服务，自动推荐空闲端口并支持预加载 OK 记忆库。",
                x: 92.5,
                y: 43.6,
                box: { x: 88.2, y: 41.6, width: 9.1, height: 4.0 },
              },
              {
                index: 4,
                label: "API 示例与在线联调",
                description:
                  "每个常驻模型服务卡片均展示直连 API 地址、平台反代地址与实时调用统计，点击「API 示例与联调」即可复制 cURL / Python 代码或上传测试图在线联调。",
                x: 52.6,
                y: 76.6,
                box: { x: 48.5, y: 75.0, width: 8.3, height: 3.3 },
              },
            ],
          },
        ],
      },
      {
        id: "ai-config-online-services",
        title: "模型在线服务：指定训练节点、显卡与开放 API 端口",
        summary:
          "可将已就绪的 5 大本地视觉模型（DINOv2、GroundingDINO、SAM 3、LocateAnything-3B、Anomalib）部署到任意在线训练节点的指定 GPU 卡（或 CPU）常驻运行，自动开放 HTTP 端口供产线视觉程序或外部系统直接调用。",
        steps: [
          {
            title: "选择模型、训练节点、物理显卡与端口",
            description:
              "在「模型在线服务」页签点击「部署模型服务」（或在「模型权重配置」卡片点击「部署服务」）。向导会实时展示每台训练节点上每块 GPU 的型号、已用/剩余显存、温度以及已部署的服务徽标；支持同节点多实例与同卡多实例部署，并自动推荐端口区间内（Docker 默认 18100–18120）的空闲端口。",
          },
          {
            title: "按需预置 OK 记忆库、API Key 与生命周期策略",
            description:
              "部署 DINOv2 / Anomalib 时可预先绑定一个 OK 正常样本数据集，启动时自动提取特征常驻显存，后续调用无需重复传 OK 图（也可在运行时通过 POST/DELETE /memory-bank 热更新）。默认无鉴权方便内网快速接入，一键开启 API Key 后自动校验 Authorization: Bearer 或 X-API-Key；可按实例配置节点重启自动恢复与空闲自动停止时长。",
          },
          {
            title: "直接通过开放端口调用或网页端在线联调",
            description:
              "服务就绪后可直接访问 http://<节点IP>:<端口>/predict（同时支持 application/json Base64 与 multipart/form-data 图片上传）以及 /health、/info、/docs；点击卡片上的「API 示例与联调」即可复制带鉴权头的 cURL / Python 调用代码，或通过平台反代上传本地图片进行可视化叠加框测试。智能预标注中的单图试跑与批量任务也可直接复用运行中的常驻服务，实现毫秒级免冷启动响应。",
            tip: "在「计算资源」页面中，每台训练节点的各张 GPU 卡也会同步显示其上正在运行的常驻模型服务与端口号，点击可直接跳回本页管理。",
          },
        ],
      },
      {
        id: "ai-config-weights-and-llm",
        title: "模型权重配置与 LLM配置",
        summary:
          "集中维护本地视觉模型权重目录与多模态 LLM / VLM 接口预设，统一服务于智能预标注与在线模型服务。",
        steps: [
          {
            title: "模型权重配置：上传、在线拉取与一键部署/试跑",
            description:
              "在「模型权重配置」页签查看各模型的运行时就绪节点数与权重文件清单，支持浏览器分片上传本地权重压缩包、下发训练节点在线拉取，或复制离线放置命令；权重就绪后可直接点击「部署服务」切到模型在线服务部署，或点击「单图试跑」跳转至「智能预标注」试跑调参。",
          },
          {
            title: "LLM配置：多组视觉大模型端点管理与连通性测试",
            description:
              "在「LLM配置」页签新增或编辑 OpenAI 兼容（如 SiliconFlow Qwen3-VL / 内网 vLLM）及 Anthropic 协议的多模态视觉大模型接口，API Key 仅保存在平台服务端并脱敏展示；支持保存前/后一键测试连通性与耗时，以及指定平台默认预设。",
          },
        ],
      },
    ],
  },
]
