import { useRef, useState } from "react"
import { Upload } from "lucide-react"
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
import { Label } from "@/components/ui/label"
import { Progress } from "@/components/ui/progress"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import {
  uploadModelWeightFile,
  type ModelStatus,
} from "@/features/prelabel/api"
import { formatBytes } from "@/lib/format"

type Props = {
  model: ModelStatus | null
  onOpenChange: (open: boolean) => void
  onUploaded: () => void
}

export function WeightUploadDialog({ model, onOpenChange, onUploaded }: Props) {
  const [targetPath, setTargetPath] = useState("")
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [percent, setPercent] = useState(0)
  const abortRef = useRef<AbortController | null>(null)

  const weights = model?.weight_files ?? []
  const activeTarget = targetPath || weights[0]?.path || ""
  const activeSpec = weights.find((w) => w.path === activeTarget)

  const handleStart = async () => {
    if (!model || !file || !activeTarget) return
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setUploading(true)
    setPercent(0)
    try {
      await uploadModelWeightFile(
        model.key,
        activeTarget,
        file,
        Boolean(activeSpec?.is_dir),
        setPercent,
        ctrl.signal
      )
      toast.success(`已上传并安装 ${activeTarget}`)
      setFile(null)
      onUploaded()
      onOpenChange(false)
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        toast.error(err instanceof Error ? err.message : "上传失败")
      }
    } finally {
      setUploading(false)
      abortRef.current = null
    }
  }

  return (
    <Dialog
      open={model !== null}
      onOpenChange={(next) => {
        if (!next && uploading) {
          abortRef.current?.abort()
        }
        if (!next) {
          setFile(null)
          setTargetPath("")
          setPercent(0)
        }
        onOpenChange(next)
      }}
    >
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>上传模型权重 · {model?.name}</DialogTitle>
          <DialogDescription>
            权重将分块上传并放置于共享目录 <code className="text-xs">{model?.models_dir}</code>，兼容{" "}
            <code className="text-xs">预标注.md</code> 约定的路径结构。
          </DialogDescription>
        </DialogHeader>

        <div className="grid gap-4 py-2">
          <div className="grid gap-1.5">
            <Label>目标权重项</Label>
            <Select
              value={activeTarget}
              onValueChange={setTargetPath}
              disabled={uploading}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {weights.map((w) => (
                  <SelectItem key={w.path} value={w.path}>
                    {w.path}（{w.approx_size}
                    {w.is_dir ? "，目录包 .zip/.tar.gz" : ""}）
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {activeSpec && (
              <p className="text-xs text-muted-foreground">
                {activeSpec.description}
                {activeSpec.is_dir
                  ? " —— 请将该权重目录打包为 .zip 或 .tar.gz 上传，平台将自动安全解压。"
                  : ""}
              </p>
            )}
          </div>

          <div className="grid gap-1.5">
            <Label>选择本地文件</Label>
            <input
              type="file"
              disabled={uploading}
              accept={activeSpec?.is_dir ? ".zip,.tar,.gz,.tgz" : ".pth,.pt,.safetensors,.bin"}
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="block w-full cursor-pointer rounded-md border border-input bg-background px-3 py-2 text-xs file:mr-3 file:rounded file:border-0 file:bg-primary/10 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-primary"
            />
            {file && (
              <p className="text-xs text-muted-foreground">
                已选择：{file.name}（{formatBytes(file.size)}）
              </p>
            )}
          </div>

          {uploading && (
            <div className="grid gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <span>正在分块上传并落盘…</span>
                <span className="tabular-nums">{percent}%</span>
              </div>
              <Progress value={percent} />
            </div>
          )}
        </div>

        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => {
              if (uploading) abortRef.current?.abort()
              onOpenChange(false)
            }}
          >
            {uploading ? "取消上传" : "关闭"}
          </Button>
          <Button onClick={() => void handleStart()} disabled={uploading || !file}>
            <Upload className="size-4" />
            开始上传
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
