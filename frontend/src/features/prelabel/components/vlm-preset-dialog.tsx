import { useState } from "react"
import { CheckCircle2, PlugZap, XCircle } from "lucide-react"
import { toast } from "sonner"

import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import {
  createVLMPreset,
  testVLMAdhoc,
  updateVLMPreset,
  type VLMPreset,
  type VLMProtocol,
  type VLMTestResult,
} from "@/features/prelabel/api"

type Props = {
  open: boolean
  onOpenChange: (open: boolean) => void
  preset?: VLMPreset | null
  onSaved: () => void
}

export function VLMPresetDialog({ open, onOpenChange, preset, onSaved }: Props) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      {open && (
        <VLMPresetDialogBody
          key={preset ? `edit-${preset.id}` : "new"}
          preset={preset}
          onOpenChange={onOpenChange}
          onSaved={onSaved}
        />
      )}
    </Dialog>
  )
}

function VLMPresetDialogBody({
  preset,
  onOpenChange,
  onSaved,
}: Omit<Props, "open">) {
  const [name, setName] = useState(preset?.name ?? "")
  const [protocol, setProtocol] = useState<VLMProtocol>(
    preset?.protocol ?? "openai"
  )
  const [apiBase, setApiBase] = useState(
    preset?.api_base ?? "https://api.siliconflow.cn/v1"
  )
  const [apiKey, setApiKey] = useState("")
  const [model, setModel] = useState(
    preset?.model ?? "Qwen/Qwen3-VL-32B-Instruct"
  )
  const [defaultVotes, setDefaultVotes] = useState(preset?.default_votes ?? 2)
  const [timeoutSeconds, setTimeoutSeconds] = useState(
    preset?.timeout_seconds ?? 60
  )
  const [isDefault, setIsDefault] = useState(preset?.is_default ?? false)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [testResult, setTestResult] = useState<VLMTestResult | null>(null)

  const handleTest = async () => {
    setTesting(true)
    setTestResult(null)
    try {
      const res = await testVLMAdhoc({
        protocol,
        api_base: apiBase.trim(),
        api_key: apiKey.trim(),
        model: model.trim(),
        timeout_seconds: timeoutSeconds,
      })
      setTestResult(res)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "连通性测试失败")
    } finally {
      setTesting(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      if (preset) {
        await updateVLMPreset(preset.id, {
          name: name.trim(),
          protocol,
          api_base: apiBase.trim(),
          ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
          model: model.trim(),
          default_votes: defaultVotes,
          timeout_seconds: timeoutSeconds,
          is_default: isDefault,
        })
        toast.success("VLM 预设已更新")
      } else {
        await createVLMPreset({
          name: name.trim(),
          protocol,
          api_base: apiBase.trim(),
          api_key: apiKey.trim(),
          model: model.trim(),
          default_votes: defaultVotes,
          timeout_seconds: timeoutSeconds,
          is_default: isDefault,
        })
        toast.success("VLM 预设已创建")
      }
      onSaved()
      onOpenChange(false)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "保存失败")
    } finally {
      setSaving(false)
    }
  }

  return (
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{preset ? "编辑 VLM 预设" : "新建 VLM 预设"}</DialogTitle>
          <DialogDescription>
            由平台服务端直连视觉大模型接口（OpenAI 兼容或 Anthropic 协议），API Key
            仅保存在平台数据库且脱敏展示，不会下发到训练节点。
          </DialogDescription>
        </DialogHeader>

        <div className="grid gap-3 py-2">
          <div className="grid gap-1.5">
            <Label>预设名称</Label>
            <Input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如：Qwen3.5-27B / Gemma 4 / GLM-4.6V / 内网 vLLM"
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label>接口协议</Label>
              <Select
                value={protocol}
                onValueChange={(v) => setProtocol(v as VLMProtocol)}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="openai">OpenAI 兼容 (/chat/completions)</SelectItem>
                  <SelectItem value="anthropic">Anthropic (/v1/messages)</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="grid gap-1.5">
              <Label>模型名 (model)</Label>
              <Input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Qwen/Qwen3.5-27B"
              />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
            <span>2026 推荐模型快填：</span>
            {[
              { label: "Qwen3.5-27B", value: "Qwen/Qwen3.5-27B" },
              { label: "Qwen3-VL-32B", value: "Qwen/Qwen3-VL-32B-Instruct" },
              { label: "Gemma 4 26B", value: "google/gemma-4-26b-a4b-it" },
              { label: "GLM-4.6V-Flash", value: "zai-org/GLM-4.6V-Flash" },
            ].map((chip) => (
              <button
                key={chip.value}
                type="button"
                onClick={() => {
                  setModel(chip.value)
                  if (!name.trim()) setName(chip.label)
                }}
                className="rounded-full border bg-muted/40 px-2 py-0.5 text-[11px] text-foreground transition hover:border-primary/50 hover:bg-primary/10"
              >
                {chip.label}
              </button>
            ))}
          </div>
          <div className="grid gap-1.5">
            <Label>API Base URL</Label>
            <Input
              value={apiBase}
              onChange={(e) => setApiBase(e.target.value)}
              placeholder="https://api.siliconflow.cn/v1"
            />
          </div>
          <div className="grid gap-1.5">
            <Label>
              API Key{" "}
              {preset?.has_api_key && (
                <span className="font-normal text-muted-foreground">
                  （留空保持当前密钥：{preset.api_key_masked}）
                </span>
              )}
            </Label>
            <Input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={preset ? "留空则不修改密钥" : "sk-xxxxxxxx（内网无鉴权可留空）"}
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label>默认投票次数</Label>
              <Input
                type="number"
                min={1}
                max={5}
                value={defaultVotes}
                onChange={(e) => setDefaultVotes(parseInt(e.target.value, 10) || 2)}
              />
            </div>
            <div className="grid gap-1.5">
              <Label>单次请求超时（秒）</Label>
              <Input
                type="number"
                min={5}
                max={600}
                value={timeoutSeconds}
                onChange={(e) => setTimeoutSeconds(parseInt(e.target.value, 10) || 60)}
              />
            </div>
          </div>
          <div className="flex items-center justify-between rounded-md border px-3 py-2">
            <Label className="text-sm font-normal">设为平台默认 VLM 预设</Label>
            <Switch checked={isDefault} onCheckedChange={setIsDefault} />
          </div>

          {testResult && (
            <div
              className={`flex items-start gap-2 rounded-md border px-3 py-2 text-xs ${
                testResult.ok
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-destructive/40 bg-destructive/10 text-destructive"
              }`}
            >
              {testResult.ok ? (
                <CheckCircle2 className="mt-0.5 size-4 shrink-0" />
              ) : (
                <XCircle className="mt-0.5 size-4 shrink-0" />
              )}
              <div className="min-w-0 flex-1">
                {testResult.ok ? (
                  <>
                    <div className="font-medium">
                      连接成功（{testResult.latency_ms} ms）
                    </div>
                    {testResult.reply && (
                      <div className="mt-0.5 truncate opacity-85">
                        回复：{testResult.reply}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="break-all">连接失败：{testResult.error}</div>
                )}
              </div>
            </div>
          )}
        </div>

        <DialogFooter className="gap-2 sm:justify-between">
          <Button
            type="button"
            variant="outline"
            onClick={() => void handleTest()}
            disabled={testing || !apiBase.trim() || !model.trim()}
          >
            {testing ? <Spinner /> : <PlugZap className="size-4" />}
            测试连通性
          </Button>
          <div className="flex gap-2">
            <Button variant="outline" onClick={() => onOpenChange(false)}>
              取消
            </Button>
            <Button
              onClick={() => void handleSave()}
              disabled={saving || !name.trim() || !apiBase.trim() || !model.trim()}
            >
              {saving && <Spinner />}
              保存预设
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
  )
}
