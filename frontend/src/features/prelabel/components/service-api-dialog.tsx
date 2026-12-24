import { useEffect, useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import {
  CheckCircle2,
  Code2,
  Copy,
  ExternalLink,
  Eye,
  KeyRound,
  Play,
  RefreshCw,
  Terminal,
  Upload,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Spinner } from "@/components/ui/spinner"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Textarea } from "@/components/ui/textarea"
import {
  buildServiceCurlSnippet,
  buildServicePythonSnippet,
  MODEL_LABELS,
  prelabelKeys,
  resolveServiceDirectUrl,
  resolveServiceProxyUrl,
  revealModelServiceKey,
  rotateModelServiceKey,
  testModelServicePredict,
  type ModelService,
  type ServicePredictResponse,
} from "@/features/prelabel/api"
import {
  DEFAULT_HEATMAP_OPACITY,
  HeatmapControlBar,
  type HeatmapViewMode,
} from "@/features/prelabel/components/heatmap-controls"
import { PrelabelCanvas } from "@/features/prelabel/components/prelabel-canvas"
import { copyText } from "@/lib/clipboard"

type Props = {
  service: ModelService | null
  onOpenChange: (open: boolean) => void
}

export function ServiceApiDialog({ service, onOpenChange }: Props) {
  const qc = useQueryClient()
  const [channel, setChannel] = useState<"direct" | "proxy">("direct")
  const [revealedKey, setRevealedKey] = useState<string>("")
  const [revealing, setRevealing] = useState(false)
  const [rotating, setRotating] = useState(false)

  // Online API tester state
  const [testFile, setTestFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [paramsText, setParamsText] = useState("{}")
  const [boxesText, setBoxesText] = useState("")
  const [testing, setTesting] = useState(false)
  const [testStatus, setTestStatus] = useState<number | null>(null)
  const [testResp, setTestResp] = useState<ServicePredictResponse | null>(null)
  const [heatmapMode, setHeatmapMode] = useState<HeatmapViewMode>("overlay")
  const [heatmapOpacity, setHeatmapOpacity] = useState(DEFAULT_HEATMAP_OPACITY)

  const serviceKey = service
    ? `${service.id}:${service.config_version}:${service.api_key ?? ""}`
    : ""
  const [prevServiceKey, setPrevServiceKey] = useState<string>("")

  if (prevServiceKey !== serviceKey) {
    setPrevServiceKey(serviceKey)
    if (service) {
      setRevealedKey(service.api_key ?? "")
      setParamsText(JSON.stringify(service.default_params ?? {}, null, 2))
      setBoxesText(
        service.model === "sam2" ||
          (service.model === "sam3" &&
            String(service.default_params?.prompt_mode ?? "box").toLowerCase() !== "text")
          ? JSON.stringify([{ x1: 60, y1: 60, x2: 240, y2: 220, label: "defect" }], null, 2)
          : ""
      )
      setTestFile(null)
      setPreviewUrl(null)
      setTestStatus(null)
      setTestResp(null)
      setHeatmapMode("overlay")
      setHeatmapOpacity(DEFAULT_HEATMAP_OPACITY)
    }
  }

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  if (!service) return null

  const directBase = resolveServiceDirectUrl(service)
  const proxyBase = resolveServiceProxyUrl(service)
  const needsOK =
    service.model === "dinov2" ||
    service.model === "dinov3" ||
    service.model === "anomalib" ||
    service.model === "musc"

  const curlMultipart = buildServiceCurlSnippet(service, {
    mode: "multipart",
    channel,
    apiKey: revealedKey || undefined,
  })
  const curlJson = buildServiceCurlSnippet(service, {
    mode: "json",
    channel,
    apiKey: revealedKey || undefined,
  })
  const pythonSnippet = buildServicePythonSnippet(service, {
    channel,
    apiKey: revealedKey || undefined,
  })

  const activeBase = channel === "direct" ? directBase : proxyBase
  const authHeaderLine = service.auth_enabled
    ? ` \\\n  -H "Authorization: Bearer ${revealedKey || "<YOUR_API_KEY>"}"`
    : ""
  const memoryBankCurl = `curl -X POST "${activeBase}/memory-bank"${authHeaderLine} \\\n  -F "files=@ok_01.jpg" \\\n  -F "files=@ok_02.jpg"`

  const handleReveal = async () => {
    setRevealing(true)
    try {
      const full = await revealModelServiceKey(service.id)
      setRevealedKey(full.api_key ?? "")
      if (full.api_key) {
        void copyText(full.api_key)
        toast.success("已显示完整 API Key 并复制到剪贴板")
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "获取 API Key 失败")
    } finally {
      setRevealing(false)
    }
  }

  const handleRotate = async () => {
    setRotating(true)
    try {
      const rotated = await rotateModelServiceKey(service.id)
      setRevealedKey(rotated.api_key ?? "")
      if (rotated.api_key) {
        void copyText(rotated.api_key)
      }
      toast.success("已轮换 API Key 并复制到剪贴板，节点将在数秒内重载生效")
      void qc.invalidateQueries({ queryKey: prelabelKeys.all })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "轮换密钥失败")
    } finally {
      setRotating(false)
    }
  }

  const handleFilePick = (file: File | null) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setTestFile(file)
    setPreviewUrl(file ? URL.createObjectURL(file) : null)
    setTestResp(null)
    setTestStatus(null)
  }

  const handleSendTest = async () => {
    if (!testFile) {
      toast.error("请先选择一张本地测试图片")
      return
    }
    let keyToUse = revealedKey
    if (service.auth_enabled && !keyToUse) {
      try {
        const full = await revealModelServiceKey(service.id)
        keyToUse = full.api_key ?? ""
        setRevealedKey(keyToUse)
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "获取鉴权密钥失败")
        return
      }
    }
    const form = new FormData()
    form.append("file", testFile, testFile.name)
    if (paramsText.trim()) {
      form.append("params", paramsText.trim())
    }
    if (boxesText.trim()) {
      form.append("boxes", boxesText.trim())
    }
    setTesting(true)
    setTestResp(null)
    setTestStatus(null)
    try {
      const res = await testModelServicePredict(service.id, form, keyToUse || undefined)
      setTestStatus(res.status)
      setTestResp(res.data)
      if (res.status >= 200 && res.status < 300 && res.data.ok) {
        toast.success(`接口响应成功（${res.data.boxes?.length ?? 0} 个检测框）`)
        void qc.invalidateQueries({ queryKey: prelabelKeys.services() })
      } else {
        toast.error(res.data.error || `请求失败（HTTP ${res.status}）`)
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "调用失败")
    } finally {
      setTesting(false)
    }
  }

  return (
    <Dialog open={Boolean(service)} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle className="flex flex-wrap items-center gap-2">
            <Code2 className="size-4 text-primary" />
            <span>{service.name}</span>
            <Badge variant="secondary" className="text-xs">
              {MODEL_LABELS[service.model]}
            </Badge>
            <Badge variant="outline" className="font-mono text-xs">
              {service.node_name} · {service.actual_device || service.device} · :{service.port}
            </Badge>
          </DialogTitle>
          <DialogDescription>
            支持外部脚本、产线视觉系统直连节点开放端口，或通过平台统一反向代理网关调用。
          </DialogDescription>
        </DialogHeader>

        {/* 双通道访问地址卡 */}
        <div className="grid gap-2 rounded-lg border bg-muted/25 p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2">
              <Badge className="bg-emerald-600 text-[10px] hover:bg-emerald-600">节点直连端口</Badge>
              <code className="truncate font-mono text-foreground">{directBase}/predict</code>
            </div>
            <div className="flex items-center gap-1">
              <Button
                size="xs"
                variant="outline"
                onClick={() => {
                  void copyText(`${directBase}/predict`)
                  toast.success("已复制节点直连 API 地址")
                }}
              >
                <Copy className="size-3" />
                复制
              </Button>
              <Button size="xs" variant="ghost" asChild>
                <a href={`${directBase}/docs`} target="_blank" rel="noreferrer">
                  <ExternalLink className="size-3" />
                  /docs
                </a>
              </Button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2">
            <div className="flex min-w-0 items-center gap-2">
              <Badge variant="secondary" className="text-[10px]">平台代理兜底</Badge>
              <code className="truncate font-mono text-muted-foreground">{proxyBase}/predict</code>
            </div>
            <Button
              size="xs"
              variant="outline"
              onClick={() => {
                void copyText(`${proxyBase}/predict`)
                toast.success("已复制平台代理 API 地址")
              }}
            >
              <Copy className="size-3" />
              复制
            </Button>
          </div>

          {service.auth_enabled && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2">
              <div className="flex min-w-0 items-center gap-2">
                <KeyRound className="size-3.5 text-amber-600" />
                <span className="text-muted-foreground">API Key：</span>
                <code className="truncate rounded bg-background px-1.5 py-0.5 font-mono text-[11px]">
                  {revealedKey || service.api_key_masked || "••••••••"}
                </code>
              </div>
              <div className="flex items-center gap-1.5">
                <Button size="xs" variant="outline" disabled={revealing} onClick={() => void handleReveal()}>
                  <Eye className="size-3" />
                  {revealedKey ? "复制完整 Key" : "显示并复制"}
                </Button>
                <Button size="xs" variant="ghost" disabled={rotating} onClick={() => void handleRotate()}>
                  <RefreshCw className="size-3" />
                  轮换密钥
                </Button>
              </div>
            </div>
          )}
        </div>

        <Tabs defaultValue="snippets" className="grid gap-3">
          <TabsList className="w-fit">
            <TabsTrigger value="snippets" className="gap-1.5">
              <Terminal className="size-3.5" />
              API 调用示例
            </TabsTrigger>
            <TabsTrigger value="tester" className="gap-1.5">
              <Play className="size-3.5" />
              在线联调测试
            </TabsTrigger>
          </TabsList>

          {/* Tab 1: 代码示例 */}
          <TabsContent value="snippets" className="grid gap-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-muted-foreground">示例代码目标通道：</span>
              <div className="inline-flex rounded-md border p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setChannel("direct")}
                  className={`rounded px-2.5 py-1 transition ${
                    channel === "direct" ? "bg-primary text-primary-foreground" : "text-muted-foreground"
                  }`}
                >
                  节点直连（推荐）
                </button>
                <button
                  type="button"
                  onClick={() => setChannel("proxy")}
                  className={`rounded px-2.5 py-1 transition ${
                    channel === "proxy" ? "bg-primary text-primary-foreground" : "text-muted-foreground"
                  }`}
                >
                  平台反向代理
                </button>
              </div>
            </div>

            <CodeBlock title="cURL · 文件直传（multipart/form-data）" code={curlMultipart} />
            <CodeBlock title="cURL · JSON Base64" code={curlJson} />
            <CodeBlock title="Python · requests 文件直传" code={pythonSnippet} />
            {needsOK && (
              <CodeBlock
                title={`动态更新 OK 正样本特征记忆库（${MODEL_LABELS[service.model]} 专属）`}
                code={memoryBankCurl}
              />
            )}
          </TabsContent>

          {/* Tab 2: 在线联调 */}
          <TabsContent value="tester" className="grid gap-4">
            {service.status !== "running" && (
              <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-300">
                当前服务状态为「{service.status}」，请待服务变为「运行中」后再发起在线联调。
              </div>
            )}

            <div className="grid gap-4 md:grid-cols-2">
              <div className="grid gap-3">
                <div className="grid gap-1.5">
                  <Label className="text-xs">上传待检测图片</Label>
                  <Input
                    type="file"
                    accept="image/*"
                    onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
                  />
                </div>

                <div className="grid gap-1.5">
                  <Label className="text-xs">params（JSON，可选覆写默认参数）</Label>
                  <Textarea
                    rows={4}
                    value={paramsText}
                    onChange={(e) => setParamsText(e.target.value)}
                    className="font-mono text-xs"
                  />
                </div>

                {(service.model === "sam2" || service.model === "sam3") && (
                  <div className="grid gap-1.5">
                    <Label className="text-xs">
                      boxes（{MODEL_LABELS[service.model]} 候选框 JSON 数组
                      {service.model === "sam3" ? "，PCS 文本模式可留空" : ""}）
                    </Label>
                    <Textarea
                      rows={4}
                      value={boxesText}
                      onChange={(e) => setBoxesText(e.target.value)}
                      className="font-mono text-xs"
                    />
                  </div>
                )}

                <Button
                  disabled={testing || !testFile || service.status !== "running"}
                  onClick={() => void handleSendTest()}
                >
                  {testing ? <Spinner className="size-4" /> : <Upload className="size-4" />}
                  {testing ? "正在推理…" : "发送 POST /predict 请求"}
                </Button>
              </div>

              <div className="grid gap-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium">预测预览</span>
                  {testStatus !== null && (
                    <Badge
                      variant={testStatus < 400 ? "default" : "destructive"}
                      className={testStatus < 400 ? "bg-emerald-600 hover:bg-emerald-600" : ""}
                    >
                      {testStatus < 400 && <CheckCircle2 className="mr-1 size-3" />}
                      HTTP {testStatus}
                      {testResp?.elapsed_seconds != null &&
                        ` · ${Math.round(testResp.elapsed_seconds * 1000)} ms`}
                    </Badge>
                  )}
                </div>

                {previewUrl ? (
                  <div className="grid gap-2">
                    {testResp?.heatmap_b64 && (
                      <HeatmapControlBar
                        mode={heatmapMode}
                        onModeChange={setHeatmapMode}
                        opacity={heatmapOpacity}
                        onOpacityChange={setHeatmapOpacity}
                        maxScore={testResp.max_score}
                        model={service.model}
                        heatmapUrl={`data:image/png;base64,${testResp.heatmap_b64}`}
                        downloadName={`${service.model}-heatmap.png`}
                        allowSplit={false}
                        compact
                      />
                    )}
                    <div className="flex justify-center overflow-hidden rounded-lg border bg-zinc-950/90 p-2">
                      <PrelabelCanvas
                        imageUrl={previewUrl}
                        width={testResp?.width}
                        height={testResp?.height}
                        boxes={testResp?.boxes ?? []}
                        points={testResp?.points}
                        heatmapUrl={
                          testResp?.heatmap_b64
                            ? `data:image/png;base64,${testResp.heatmap_b64}`
                            : undefined
                        }
                        heatmapMode={testResp?.heatmap_b64 ? heatmapMode : "original"}
                        heatmapOpacity={heatmapOpacity}
                        maxScore={testResp?.max_score}
                        heatmapModel={service.model}
                        showHeatmapLegend={Boolean(testResp?.heatmap_b64)}
                        maskOverlayUrl={
                          testResp?.mask_overlay_b64
                            ? `data:image/png;base64,${testResp.mask_overlay_b64}`
                            : undefined
                        }
                        showMaskOverlay={Boolean(testResp?.mask_overlay_b64)}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="flex min-h-[200px] items-center justify-center rounded-lg border border-dashed text-xs text-muted-foreground">
                    选择一张图片后点击发送即可查看检测框与返回 JSON
                  </div>
                )}
              </div>
            </div>

            {testResp && (
              <div className="grid gap-1.5">
                <Label className="text-xs">响应 JSON（已省略大体积图像 Base64 字段）</Label>
                <pre className="max-h-56 overflow-auto rounded-lg bg-zinc-950 p-3 font-mono text-[11px] text-zinc-100">
                  {JSON.stringify(
                    {
                      ...testResp,
                      heatmap_b64: testResp.heatmap_b64
                        ? `<png base64: ${testResp.heatmap_b64.length} chars>`
                        : undefined,
                      mask_overlay_b64: testResp.mask_overlay_b64
                        ? `<png base64: ${testResp.mask_overlay_b64.length} chars>`
                        : undefined,
                    },
                    null,
                    2
                  )}
                </pre>
              </div>
            )}
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  )
}

function CodeBlock({ title, code }: { title: string; code: string }) {
  return (
    <div className="grid gap-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-foreground">{title}</span>
        <Button
          size="xs"
          variant="ghost"
          onClick={() => {
            void copyText(code)
            toast.success("已复制示例代码")
          }}
        >
          <Copy className="size-3" />
          复制
        </Button>
      </div>
      <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-100">
        <code>{code}</code>
      </pre>
    </div>
  )
}
