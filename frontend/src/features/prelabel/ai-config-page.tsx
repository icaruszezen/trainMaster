import { useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import {
  Bot,
  BrainCircuit,
  HardDrive,
  Radio,
  Server,
  Sparkles,
  Workflow,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  prelabelModelsQuery,
  prelabelServeNodesQuery,
  prelabelServicesQuery,
  prelabelVLMPresetsQuery,
  type PrelabelModelKey,
} from "@/features/prelabel/api"
import { ModelsAndWeightsTab } from "@/features/prelabel/components/models-and-weights-tab"
import { ServicesTab } from "@/features/prelabel/components/services-tab"
import { VLMPresetsTab } from "@/features/prelabel/components/vlm-presets-tab"
import {
  parseAiConfigTab,
  PRELABEL_PATH,
  prelabelPlaygroundPath,
  type AiConfigTab,
} from "@/features/prelabel/paths"
import { cn } from "@/lib/utils"

export function AiConfigPage() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const activeTab = parseAiConfigTab(searchParams.get("tab"))

  const [deployModelRequest, setDeployModelRequest] =
    useState<PrelabelModelKey | null>(null)

  const modelsQ = useQuery(prelabelModelsQuery())
  const vlmQ = useQuery(prelabelVLMPresetsQuery())
  const servicesQ = useQuery(prelabelServicesQuery())
  const serveNodesQ = useQuery(prelabelServeNodesQuery())

  const models = modelsQ.data?.items ?? []
  const vlmPresets = vlmQ.data?.items ?? []
  const services = servicesQ.data?.items ?? []
  const serveNodes = serveNodesQ.data?.items ?? []

  const setTab = (tab: AiConfigTab) => {
    const next = new URLSearchParams(searchParams)
    if (tab === "services") {
      next.delete("tab")
    } else {
      next.set("tab", tab)
    }
    setSearchParams(next, { replace: true })
  }

  const runningServicesCount = services.filter(
    (s) => s.status === "running"
  ).length
  const readyModelsCount = models.filter((m) => m.weights_ready).length
  const defaultPreset =
    vlmPresets.find((p) => p.is_default) ?? vlmPresets[0] ?? null
  const onlineNodes = serveNodes.filter((n) => n.online)
  const workersOnline = Math.max(
    models.find((m) => m.execution === "trainer")?.workers_online ?? 0,
    onlineNodes.length
  )
  const onlineGpuCount = onlineNodes.reduce(
    (sum, node) => sum + node.gpus.length,
    0
  )

  return (
    <div className="mx-auto grid w-full max-w-7xl gap-6">
      {/* 顶部标题区 */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="grid min-w-0 max-w-3xl flex-1 gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <BrainCircuit className="size-5 text-primary" />
            <h1 className="text-2xl font-semibold tracking-tight">AI配置中心</h1>
            <Badge variant="secondary" className="text-xs">
              模型在线服务 · 模型权重配置 · LLM配置
            </Badge>
          </div>
          <p className="text-sm text-muted-foreground">
            集中管理本地视觉模型的常驻在线服务部署（指定训练节点、显卡与开放 HTTP
            API 端口）、模型权重上传与在线拉取，以及多模态 LLM / VLM 接口配置与连通性测试。
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" asChild>
            <Link to="/training/compute">
              <Server className="size-4" />
              计算资源
            </Link>
          </Button>
          <Button variant="outline" size="sm" asChild>
            <Link to="/ai/pipelines">
              <Workflow className="size-4" />
              AI流水线
            </Link>
          </Button>
          <Button variant="outline" size="sm" asChild>
            <Link to={PRELABEL_PATH}>
              <Sparkles className="size-4" />
              智能预标注
            </Link>
          </Button>
        </div>
      </div>

      {/* KPI 概览条 */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <button
          type="button"
          className="block w-full rounded-xl text-left focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          onClick={() => setTab("services")}
        >
          <Card
            className={cn(
              "h-full transition hover:border-primary/40",
              activeTab === "services" && "border-primary/50 bg-primary/[0.02]"
            )}
          >
            <CardContent className="flex items-center justify-between py-3.5">
              <div>
                <div className="text-xs text-muted-foreground">模型在线服务</div>
                <div className="mt-0.5 text-xl font-semibold tabular-nums">
                  {runningServicesCount} / {services.length}
                  <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                    运行中
                  </span>
                </div>
              </div>
              <Radio className="size-5 text-emerald-500/80" />
            </CardContent>
          </Card>
        </button>

        <button
          type="button"
          className="block w-full rounded-xl text-left focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          onClick={() => setTab("models")}
        >
          <Card
            className={cn(
              "h-full transition hover:border-primary/40",
              activeTab === "models" && "border-primary/50 bg-primary/[0.02]"
            )}
          >
            <CardContent className="flex items-center justify-between py-3.5">
              <div>
                <div className="text-xs text-muted-foreground">模型权重配置</div>
                <div className="mt-0.5 text-xl font-semibold tabular-nums">
                  {readyModelsCount} / {models.length || 11}
                  <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                    已就绪
                  </span>
                </div>
              </div>
              <HardDrive className="size-5 text-blue-500/80" />
            </CardContent>
          </Card>
        </button>

        <button
          type="button"
          className="block w-full rounded-xl text-left focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          onClick={() => setTab("llm")}
        >
          <Card
            className={cn(
              "h-full transition hover:border-primary/40",
              activeTab === "llm" && "border-primary/50 bg-primary/[0.02]"
            )}
          >
            <CardContent className="flex items-center justify-between gap-2 py-3.5">
              <div className="min-w-0">
                <div className="text-xs text-muted-foreground">LLM配置</div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="text-xl font-semibold tabular-nums">
                    {vlmPresets.length}
                  </span>
                  <span className="truncate text-xs text-muted-foreground">
                    {defaultPreset ? `默认：${defaultPreset.name}` : "个预设 · 待配置"}
                  </span>
                </div>
              </div>
              <Bot className="size-5 shrink-0 text-violet-500/80" />
            </CardContent>
          </Card>
        </button>

        <Link to="/training/compute" className="block">
          <Card className="h-full transition hover:border-primary/40">
            <CardContent className="flex items-center justify-between py-3.5">
              <div>
                <div className="text-xs text-muted-foreground">在线算力节点</div>
                <div className="mt-0.5 text-xl font-semibold tabular-nums">
                  {workersOnline} 节点
                  {onlineGpuCount > 0 && (
                    <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                      · {onlineGpuCount} GPU
                    </span>
                  )}
                </div>
              </div>
              <Server className="size-5 text-amber-500/80" />
            </CardContent>
          </Card>
        </Link>
      </div>

      {/* 主标签页 */}
      <Tabs
        value={activeTab}
        onValueChange={(v) => setTab(parseAiConfigTab(v))}
        className="grid gap-4"
      >
        <TabsList className="w-fit flex-wrap">
          <TabsTrigger value="services" className="gap-1.5">
            <Radio className="size-3.5" />
            模型在线服务 ({runningServicesCount}/{services.length})
          </TabsTrigger>
          <TabsTrigger value="models" className="gap-1.5">
            <HardDrive className="size-3.5" />
            模型权重配置 ({readyModelsCount}/{models.length || 11})
          </TabsTrigger>
          <TabsTrigger value="llm" className="gap-1.5">
            <Bot className="size-3.5" />
            LLM配置 ({vlmPresets.length})
          </TabsTrigger>
        </TabsList>

        <TabsContent value="services">
          <ServicesTab
            models={models}
            deployModelRequest={deployModelRequest}
            onClearDeployModelRequest={() => setDeployModelRequest(null)}
          />
        </TabsContent>

        <TabsContent value="models">
          <ModelsAndWeightsTab
            models={models}
            onGoVLMTab={() => setTab("llm")}
            onGoServicesTab={() => setTab("services")}
            onDeployModel={(m) => {
              setDeployModelRequest(m.key)
              setTab("services")
            }}
            onTryModel={(m) => {
              navigate(prelabelPlaygroundPath(m.key))
            }}
          />
        </TabsContent>

        <TabsContent value="llm">
          <VLMPresetsTab presets={vlmPresets} />
        </TabsContent>
      </Tabs>
    </div>
  )
}
