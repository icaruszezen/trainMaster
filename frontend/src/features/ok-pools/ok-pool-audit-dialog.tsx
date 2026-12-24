import { useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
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
import { createOKPoolAudit, type OKAudit } from "@/features/ok-pools/api"
import { computeNodesQuery } from "@/features/training/compute-api"

type Props = {
  projectId: number
  poolId: number
  stagingCount: number
  verifiedCount: number
  open: boolean
  onOpenChange: (open: boolean) => void
  onCreated: (audit: OKAudit) => void
}

export function OKPoolAuditDialog({
  projectId,
  poolId,
  stagingCount,
  verifiedCount,
  open,
  onOpenChange,
  onCreated,
}: Props) {
  const nodes = useQuery({ ...computeNodesQuery, enabled: open })
  const [scopeChoice, setScopeChoice] = useState<
    "staging" | "verified" | "all" | null
  >(null)
  const scope: "staging" | "verified" | "all" =
    scopeChoice ?? (stagingCount > 0 ? "staging" : "verified")
  const [backbone, setBackbone] = useState("dinov3_vits16")
  const [resizeMode, setResizeMode] = useState<"letterbox" | "stretch">(
    "letterbox"
  )
  const [dedupThr, setDedupThr] = useState("0.992")
  const [topKHeatmaps, setTopKHeatmaps] = useState("20")
  const [nodeId, setNodeId] = useState<string>("auto")
  const [device, setDevice] = useState<string>("auto")
  const [submitting, setSubmitting] = useState(false)

  const onlineNodes = useMemo(
    () => (nodes.data?.items ?? []).filter((n) => n.status === "online"),
    [nodes.data]
  )
  const selectedNode = useMemo(
    () => onlineNodes.find((n) => String(n.id) === nodeId) ?? onlineNodes[0],
    [nodeId, onlineNodes]
  )
  const gpuDevices = useMemo(() => {
    const gpus = selectedNode?.hardware?.gpus ?? []
    return gpus.map((g) => ({
      value: `cuda:${g.index}`,
      label: `GPU ${g.index} · ${g.name}`,
    }))
  }, [selectedNode])
  const nodeLoadedWithoutGPUs = Boolean(
    nodes.data && selectedNode && gpuDevices.length === 0
  )

  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen) {
      setScopeChoice(null)
    }
    onOpenChange(nextOpen)
  }

  const handleStart = async () => {
    const parsedDedup = Number(dedupThr)
    if (!Number.isFinite(parsedDedup) || parsedDedup < 0.5 || parsedDedup > 1) {
      toast.error("去重相似度阈值须在 0.50–1.00 之间")
      return
    }
    const trimmedTopK = topKHeatmaps.trim()
    const parsedTopK = trimmedTopK === "" ? 20 : Number(trimmedTopK)
    if (
      !Number.isFinite(parsedTopK) ||
      !Number.isInteger(parsedTopK) ||
      parsedTopK < 0 ||
      parsedTopK > 100
    ) {
      toast.error("每域高危热力图数须为 0–100 之间的整数")
      return
    }
    setSubmitting(true)
    try {
      const created = await createOKPoolAudit(projectId, poolId, {
        scope,
        backbone,
        resize_mode: resizeMode,
        dedup_sim_threshold: parsedDedup,
        top_k_heatmaps: parsedTopK,
        target_node_id: nodeId === "auto" ? null : Number(nodeId),
        target_device: device === "auto" ? "" : device,
      })
      toast.success("已发起 OK 样本库 DINO 净化体检任务")
      onCreated(created)
      handleOpenChange(false)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "发起体检失败")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>发起 OK 样本库净化体检（去重 + DINO LOO）</DialogTitle>
          <DialogDescription>
            在训练节点 GPU 上按相机/光学域分别执行近重复折叠与 patch 级
            Leave-One-Out 异常打分，自动将疑似混入缺陷的离群图排在最前并生成热力图。
          </DialogDescription>
        </DialogHeader>

        <div className="grid gap-4">
          <div className="grid grid-cols-2 gap-3">
            <div className="grid gap-1.5">
              <Label>体检范围</Label>
              <Select
                value={scope}
                onValueChange={(v) =>
                  setScopeChoice(v as "staging" | "verified" | "all")
                }
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="staging">
                    待净化候选池（{stagingCount} 张）
                  </SelectItem>
                  <SelectItem value="verified">
                    正式 OK 池复检（{verifiedCount} 张）
                  </SelectItem>
                  <SelectItem value="all">
                    全部样本（{stagingCount + verifiedCount} 张）
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-1.5">
              <Label>特征骨干</Label>
              <Select value={backbone} onValueChange={setBackbone}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="dinov3_vits16">
                    DINOv3 ViT-S/16（推荐）
                  </SelectItem>
                  <SelectItem value="dinov2_vits14">DINOv2 ViT-S/14</SelectItem>
                  <SelectItem value="dinov2_vitb14">DINOv2 ViT-B/14</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="grid gap-1.5">
              <Label>缩放模式</Label>
              <Select
                value={resizeMode}
                onValueChange={(v) =>
                  setResizeMode(v as "letterbox" | "stretch")
                }
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="letterbox">Letterbox（推荐）</SelectItem>
                  <SelectItem value="stretch">直接拉伸</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-1.5">
              <Label htmlFor="audit-dedup">去重相似度阈值</Label>
              <Input
                id="audit-dedup"
                type="number"
                step="0.002"
                min="0.5"
                max="1.0"
                value={dedupThr}
                onChange={(e) => setDedupThr(e.target.value)}
              />
            </div>

            <div className="grid gap-1.5">
              <Label htmlFor="audit-topk">每域高危热力图数</Label>
              <Input
                id="audit-topk"
                type="number"
                min="0"
                max="100"
                value={topKHeatmaps}
                onChange={(e) => setTopKHeatmaps(e.target.value)}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="grid gap-1.5">
              <Label>训练节点</Label>
              <Select value={nodeId} onValueChange={setNodeId}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">自动调度在线节点</SelectItem>
                  {onlineNodes.map((n) => (
                    <SelectItem key={n.id} value={String(n.id)}>
                      {n.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-1.5">
              <Label>指定 GPU 设备（建议避开占用卡）</Label>
              <Select value={device} onValueChange={setDevice}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">节点自动选卡</SelectItem>
                  {gpuDevices.length > 0 ? (
                    gpuDevices.map((g) => (
                      <SelectItem key={g.value} value={g.value}>
                        {g.label}
                      </SelectItem>
                    ))
                  ) : nodeLoadedWithoutGPUs ? null : (
                    <>
                      <SelectItem value="cuda:0">GPU 0 (cuda:0)</SelectItem>
                      <SelectItem value="cuda:2">GPU 2 (cuda:2)</SelectItem>
                    </>
                  )}
                  <SelectItem value="cpu">CPU</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>
        </div>

        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => handleOpenChange(false)}
            disabled={submitting}
          >
            取消
          </Button>
          <Button onClick={handleStart} disabled={submitting}>
            {submitting ? "提交中…" : "开始净化体检"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
