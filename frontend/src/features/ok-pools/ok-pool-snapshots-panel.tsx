import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Camera, GitCompareArrows, Snowflake } from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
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
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import {
  createOKPoolSnapshot,
  okPoolSnapshotDiffQuery,
  okPoolSnapshotsQuery,
} from "@/features/ok-pools/api"
import { formatDateTime, formatNumber } from "@/lib/format"

type Props = {
  projectId: number
  poolId: number
  verifiedCount: number
  onFrozen: () => void
}

export function OKPoolSnapshotsPanel({
  projectId,
  poolId,
  verifiedCount,
  onFrozen,
}: Props) {
  const snapshotsQuery = useQuery(okPoolSnapshotsQuery(projectId, poolId))
  const snapshots = snapshotsQuery.data?.items ?? []

  const [freezeOpen, setFreezeOpen] = useState(false)
  const [description, setDescription] = useState("")
  const [includeDup, setIncludeDup] = useState(false)
  const [freezing, setFreezing] = useState(false)

  const [baseId, setBaseId] = useState<number>(0)
  const [targetId, setTargetId] = useState<number>(0)

  const effectiveTargetId = snapshots.some((s) => s.id === targetId)
    ? targetId
    : (snapshots[0]?.id ?? 0)
  const effectiveBaseId = snapshots.some((s) => s.id === baseId)
    ? baseId
    : (snapshots[1]?.id ?? 0)
  const diffQuery = useQuery(
    okPoolSnapshotDiffQuery(
      projectId,
      poolId,
      effectiveBaseId,
      effectiveTargetId
    )
  )

  const handleFreeze = async () => {
    setFreezing(true)
    try {
      const snap = await createOKPoolSnapshot(projectId, poolId, {
        description: description.trim() || undefined,
        include_duplicates: includeDup,
      })
      toast.success(
        `已冻结不可变快照 ok-v${snap.version}（${formatNumber(snap.image_count)} 张）`
      )
      setDescription("")
      setFreezeOpen(false)
      await snapshotsQuery.refetch()
      onFrozen()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "冻结快照失败")
    } finally {
      setFreezing(false)
    }
  }

  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm text-muted-foreground">
          每次冻结都会把当前「正式 OK 池」固化为不可变版本（ok-v1 /
          ok-v2…），供后续 DINOv2 / DINOv3 / Anomalib 建模完整溯源。
        </div>
        <Button
          size="sm"
          onClick={() => setFreezeOpen(true)}
          disabled={verifiedCount === 0}
        >
          <Snowflake className="size-4" />
          冻结新快照
        </Button>
      </div>

      {snapshots.length === 0 ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-muted-foreground">
            尚未冻结任何 OK 快照。请先在「正式 OK
            池」中确认各相机域样本充足后点击「冻结新快照」。
          </CardContent>
        </Card>
      ) : (
        <div className="rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-24">版本</TableHead>
                <TableHead>说明</TableHead>
                <TableHead className="w-28">样本数</TableHead>
                <TableHead>各域分布</TableHead>
                <TableHead className="w-32">清单指纹</TableHead>
                <TableHead className="w-40">冻结时间</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {snapshots.map((snap) => (
                <TableRow key={snap.id}>
                  <TableCell className="font-mono font-semibold">
                    ok-v{snap.version}
                  </TableCell>
                  <TableCell className="text-sm">
                    {snap.description || (
                      <span className="text-muted-foreground">—</span>
                    )}
                  </TableCell>
                  <TableCell className="tabular-nums">
                    {formatNumber(snap.image_count)}
                  </TableCell>
                  <TableCell>
                    <div className="flex flex-wrap gap-1">
                      {Object.entries(snap.domain_counts ?? {})
                        .sort(([a], [b]) => a.localeCompare(b))
                        .map(([dk, cnt]) => (
                          <Badge
                            key={dk}
                            variant="outline"
                            className="gap-1 font-normal tabular-nums"
                          >
                            <Camera className="size-3" />
                            {dk}: {formatNumber(cnt)}
                          </Badge>
                        ))}
                    </div>
                  </TableCell>
                  <TableCell className="font-mono text-xs text-muted-foreground">
                    {snap.manifest_hash.slice(0, 12)}
                  </TableCell>
                  <TableCell className="text-xs text-muted-foreground">
                    {formatDateTime(snap.created_at)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      {snapshots.length >= 2 && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <GitCompareArrows className="size-4" />
              快照版本差异对比
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-2">
                <Label className="text-xs text-muted-foreground">基线</Label>
                <Select
                  value={String(effectiveBaseId)}
                  onValueChange={(v) => setBaseId(Number(v))}
                >
                  <SelectTrigger className="h-8 w-32">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {snapshots.map((s) => (
                      <SelectItem key={s.id} value={String(s.id)}>
                        ok-v{s.version}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <span className="text-xs text-muted-foreground">→</span>
              <div className="flex items-center gap-2">
                <Label className="text-xs text-muted-foreground">目标</Label>
                <Select
                  value={String(effectiveTargetId)}
                  onValueChange={(v) => setTargetId(Number(v))}
                >
                  <SelectTrigger className="h-8 w-32">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {snapshots.map((s) => (
                      <SelectItem key={s.id} value={String(s.id)}>
                        ok-v{s.version}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              {effectiveBaseId === effectiveTargetId ? (
                <span className="text-xs text-muted-foreground">
                  请选择两个不同的快照版本进行对比
                </span>
              ) : (
                diffQuery.data && (
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <Badge className="bg-emerald-600 text-white hover:bg-emerald-600 tabular-nums">
                      +{formatNumber(diffQuery.data.added_count)} 新增
                    </Badge>
                    <Badge variant="destructive" className="tabular-nums">
                      -{formatNumber(diffQuery.data.removed_count)} 移除
                    </Badge>
                    <Badge variant="secondary" className="tabular-nums">
                      {formatNumber(diffQuery.data.unchanged_count)} 不变
                    </Badge>
                  </div>
                )
              )}
            </div>

            {diffQuery.data && (
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(diffQuery.data.per_domain ?? {})
                  .sort(([a], [b]) => a.localeCompare(b))
                  .map(([dk, d]) => (
                    <Badge
                      key={dk}
                      variant="outline"
                      className="font-normal tabular-nums"
                    >
                      {dk}: +{d.added} / -{d.removed}（不变 {d.unchanged}）
                    </Badge>
                  ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      <Dialog open={freezeOpen} onOpenChange={setFreezeOpen}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>冻结 OK 样本库快照</DialogTitle>
            <DialogDescription>
              将当前「正式 OK
              池」的样本清单与分域归属固化为不可变版本，后续增删样本不会影响该快照。
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-3">
            <div className="grid gap-1.5">
              <Label htmlFor="snap-desc">版本说明（选填）</Label>
              <Input
                id="snap-desc"
                placeholder="如：8路相机首版净化底库（剔除Top 5%离群）"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <label className="flex cursor-pointer items-center gap-2 text-sm">
              <Checkbox
                checked={includeDup}
                onCheckedChange={(v) => setIncludeDup(Boolean(v))}
              />
              <span>包含去重折叠的近重复帧（默认跳过重复帧以防稀释特征库）</span>
            </label>
          </div>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setFreezeOpen(false)}
              disabled={freezing}
            >
              取消
            </Button>
            <Button onClick={handleFreeze} disabled={freezing}>
              {freezing ? "冻结中…" : "确认冻结"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
