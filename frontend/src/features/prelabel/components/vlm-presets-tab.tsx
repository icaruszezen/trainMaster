import { useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import {
  CheckCircle2,
  Pencil,
  PlugZap,
  Plus,
  Star,
  Trash2,
} from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Spinner } from "@/components/ui/spinner"
import {
  deleteVLMPreset,
  prelabelKeys,
  testVLMPreset,
  updateVLMPreset,
  type VLMPreset,
} from "@/features/prelabel/api"
import { VLMPresetDialog } from "@/features/prelabel/components/vlm-preset-dialog"
import { formatDateTime } from "@/lib/format"

type Props = {
  presets: VLMPreset[]
}

export function VLMPresetsTab({ presets }: Props) {
  const qc = useQueryClient()
  const [dialogOpen, setDialogOpen] = useState(false)
  const [editing, setEditing] = useState<VLMPreset | null>(null)
  const [testingId, setTestingId] = useState<number | null>(null)

  const refresh = () => {
    void qc.invalidateQueries({ queryKey: prelabelKeys.vlmPresets() })
    void qc.invalidateQueries({ queryKey: prelabelKeys.models() })
  }

  const handleTest = async (p: VLMPreset) => {
    setTestingId(p.id)
    try {
      const res = await testVLMPreset(p.id)
      if (res.ok) {
        toast.success(`${p.name} 连通正常（${res.latency_ms} ms）`)
      } else {
        toast.error(`${p.name} 连通失败：${res.error}`)
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "测试失败")
    } finally {
      setTestingId(null)
    }
  }

  const handleSetDefault = async (p: VLMPreset) => {
    try {
      await updateVLMPreset(p.id, { is_default: true })
      toast.success(`已将 ${p.name} 设为默认 VLM 预设`)
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "设置失败")
    }
  }

  const handleDelete = async (p: VLMPreset) => {
    try {
      await deleteVLMPreset(p.id)
      toast.success(`已删除预设 ${p.name}`)
      refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "删除失败")
    }
  }

  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          配置 OpenAI 兼容（如 SiliconFlow Qwen3-VL / 内网 vLLM）或 Anthropic 多模态大模型（LLM / VLM）接口，由平台服务端并发调用。
        </p>
        <Button
          size="sm"
          onClick={() => {
            setEditing(null)
            setDialogOpen(true)
          }}
        >
          <Plus className="size-4" />
          新建 LLM / VLM 预设
        </Button>
      </div>

      {presets.length === 0 ? (
        <Card className="border-dashed">
          <CardContent className="flex flex-col items-center justify-center gap-3 py-12 text-center">
            <PlugZap className="size-8 text-muted-foreground/60" />
            <div>
              <div className="font-medium">还没有配置 LLM / VLM 预设</div>
              <p className="mt-1 text-xs text-muted-foreground">
                添加多模态大模型端点后，即可在智能预标注推荐流程与单图试跑中启用 AI 三栏对比审核与双次投票。
              </p>
            </div>
            <Button
              size="sm"
              onClick={() => {
                setEditing(null)
                setDialogOpen(true)
              }}
            >
              <Plus className="size-4" />
              添加第一个 LLM / VLM 预设
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-3">
          {presets.map((p) => (
            <Card key={p.id}>
              <CardContent className="flex flex-wrap items-center justify-between gap-4 py-4">
                <div className="grid gap-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium">{p.name}</span>
                    {p.is_default && (
                      <Badge className="bg-emerald-600 text-[11px] hover:bg-emerald-600">
                        <CheckCircle2 className="mr-1 size-3" />
                        默认
                      </Badge>
                    )}
                    <Badge variant="outline" className="text-[11px]">
                      {p.protocol === "anthropic" ? "Anthropic" : "OpenAI 兼容"}
                    </Badge>
                    <Badge variant="secondary" className="font-mono text-[11px]">
                      {p.model}
                    </Badge>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
                    <span className="font-mono">{p.api_base}</span>
                    <span>密钥：{p.has_api_key ? p.api_key_masked : "无密钥"}</span>
                    <span>默认投票：{p.default_votes} 次</span>
                    <span>超时：{p.timeout_seconds}s</span>
                    <span>更新于 {formatDateTime(p.updated_at)}</span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={testingId === p.id}
                    onClick={() => void handleTest(p)}
                  >
                    {testingId === p.id ? <Spinner /> : <PlugZap className="size-3.5" />}
                    测试连通
                  </Button>
                  {!p.is_default && (
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => void handleSetDefault(p)}
                    >
                      <Star className="size-3.5" />
                      设为默认
                    </Button>
                  )}
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={() => {
                      setEditing(p)
                      setDialogOpen(true)
                    }}
                  >
                    <Pencil className="size-3.5" />
                    编辑
                  </Button>
                  <Button
                    size="xs"
                    variant="ghost"
                    className="text-destructive hover:text-destructive"
                    onClick={() => void handleDelete(p)}
                  >
                    <Trash2 className="size-3.5" />
                    删除
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      <VLMPresetDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
        preset={editing}
        onSaved={refresh}
      />
    </div>
  )
}
