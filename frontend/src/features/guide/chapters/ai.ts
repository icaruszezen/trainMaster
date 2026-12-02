import aiConfigCenterImg from "@/features/guide/assets/ai-config-center.webp"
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
      "位于侧边栏「AI → 智能预标注」，集成 DINOv2、Anomalib、GroundingDINO、LocateAnything-3B、SAM 3 与多模态 LLM / VLM 审核 6 大模型：支持单模型独立试跑调参，或自由编排纯本地/含 LLM 复核的推荐流程并自动生成待复核的模型审图任务。",
    moduleId: "prelabel",
    targetPath: "/ai/prelabel",
    targetLabel: "智能预标注",
    keywords: [
      "AI",
      "智能预标注",
      "预标注",
      "DINOv2",
      "GroundingDINO",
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
    id: "ai-config",
    groupId: "ai",
    title: "AI配置中心：在线服务、权重与 LLM 接入",
    shortTitle: "AI配置中心",
    summary:
      "位于侧边栏「AI → AI配置中心」，集中管理 5 大本地视觉模型的常驻在线服务部署与开放 HTTP API 端口、6 大模型权重上传与在线拉取，以及 OpenAI 兼容 / Anthropic 多模态 LLM 接口预设。",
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
