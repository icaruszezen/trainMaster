import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  Flame,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react"
import { toast } from "sonner"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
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
import { Progress } from "@/components/ui/progress"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  batchOKPoolItems,
  cancelOKPoolAudit,
  isAuditActive,
  okItemFileUrl,
  okItemHeatmapUrl,
  okItemThumbnailUrl,
  okPoolAuditsQuery,
  okPoolItemsQuery,
  okPoolKeys,
  okPoolsQuery,
  promoteSafeOKPoolItems,
  type OKPoolItem,
  type OKPoolItemStatus,
  type OKSourceKind,
} from "@/features/ok-pools/api"
import { OKPoolAuditDialog } from "@/features/ok-pools/ok-pool-audit-dialog"
import { OKPoolImportDialog } from "@/features/ok-pools/ok-pool-import-dialog"
import { OKPoolSnapshotsPanel } from "@/features/ok-pools/ok-pool-snapshots-panel"
import { formatNumber } from "@/lib/format"

const SOURCE_LABELS: Record<OKSourceKind, string> = {
  manual_upload: "直传 OK",
  dataset_empty: "空标注",
  dataset_subfolder: "子目录",
  review_p3_ok: "审图 p3_ok",
  review_p2_fp: "审图误报",
  review_manual_ok: "人工审查 OK",
  unlabeled_screen: "无标初筛",
  other: "其它",
}

type Props = {
  projectId: number
}

export function ProjectOKPools({ projectId }: Props) {
  const qc = useQueryClient()
  const poolsQuery = useQuery(okPoolsQuery(projectId))
  const pools = useMemo(
    () => poolsQuery.data?.items ?? [],
    [poolsQuery.data?.items]
  )
  const [selectedPoolId, setSelectedPoolId] = useState<number>(0)

  const pool = useMemo(
    () => pools.find((p) => p.id === selectedPoolId) ?? pools[0] ?? null,
    [pools, selectedPoolId]
  )

  const [subTab, setSubTab] = useState<
    OKPoolItemStatus | "snapshots"
  >("staging")
  const [domainFilter, setDomainFilter] = useState<string>("")
  const [search, setSearch] = useState("")
  const [sort, setSort] = useState<"loo_desc" | "loo_asc" | "newest">(
    "loo_desc"
  )
  const [onlyKept, setOnlyKept] = useState(false)
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [page, setPage] = useState(1)
  const [selectedIds, setSelectedIds] = useState<number[]>([])

  const [importOpen, setImportOpen] = useState(false)
  const [auditOpen, setAuditOpen] = useState(false)
  const [safePromoteOpen, setSafePromoteOpen] = useState(false)
  const [safePct, setSafePct] = useState("90")
  const [safeExcludeDup, setSafeExcludeDup] = useState(true)
  const [previewItem, setPreviewItem] = useState<OKPoolItem | null>(null)
  const [busy, setBusy] = useState(false)

  const effectiveStatus: OKPoolItemStatus =
    subTab === "snapshots" ? "verified" : subTab

  const itemsQuery = useQuery({
    ...okPoolItemsQuery(projectId, pool?.id ?? 0, {
      status: effectiveStatus,
      domain_key: domainFilter || undefined,
      search,
      sort,
      only_dedup_kept: onlyKept,
      page,
      page_size: 48,
    }),
    enabled: Boolean(pool) && subTab !== "snapshots",
  })

  const auditsQuery = useQuery({
    ...okPoolAuditsQuery(projectId, pool?.id ?? 0),
    enabled: Boolean(pool),
  })

  const latestAudit = auditsQuery.data?.items?.[0] ?? pool?.latest_audit ?? null
  const auditRunning = isAuditActive(latestAudit)
  const activePoolId = pool?.id ?? 0

  const refreshAll = useCallback(() => {
    void qc.invalidateQueries({ queryKey: okPoolKeys.all(projectId) })
    if (activePoolId > 0) {
      void qc.invalidateQueries({
        queryKey: okPoolKeys.audits(projectId, activePoolId),
      })
      void qc.invalidateQueries({
        queryKey: ["projects", projectId, "ok-pools", activePoolId, "items"],
      })
      void qc.invalidateQueries({
        queryKey: okPoolKeys.snapshots(projectId, activePoolId),
      })
    }
  }, [qc, projectId, activePoolId])

  // Auto-refresh pool stats & image grid when a running audit transitions to a terminal state.
  const prevAuditStateRef = useRef<{ id: number; active: boolean } | null>(null)
  useEffect(() => {
    if (!latestAudit) return
    const prev = prevAuditStateRef.current
    const nowActive = isAuditActive(latestAudit)
    if (prev && prev.id === latestAudit.id && prev.active && !nowActive) {
      refreshAll()
    }
    prevAuditStateRef.current = { id: latestAudit.id, active: nowActive }
  }, [latestAudit, refreshAll])

  const items = itemsQuery.data?.items ?? []
  const totalItems = itemsQuery.data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(totalItems / 48))

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const toggleSelectAllPage = () => {
    const pageIds = items.map((i) => i.id)
    const allSelected =
      pageIds.length > 0 && pageIds.every((id) => selectedIds.includes(id))
    if (allSelected) {
      setSelectedIds((prev) => prev.filter((id) => !pageIds.includes(id)))
    } else {
      setSelectedIds((prev) => Array.from(new Set([...prev, ...pageIds])))
    }
  }

  const runBatch = async (
    action: "promote" | "reject" | "stage" | "delete",
    ids = selectedIds
  ) => {
    if (!pool || ids.length === 0) return
    setBusy(true)
    try {
      const res = await batchOKPoolItems(projectId, pool.id, {
        item_ids: ids,
        action,
      })
      const labelMap = {
        promote: "转正到正式 OK 池",
        reject: "剔除至已剔除列表",
        stage: "移回待净化候选池",
        delete: "移除",
      }
      toast.success(`已${labelMap[action]} ${formatNumber(res.affected)} 张样本`)
      setSelectedIds([])
      refreshAll()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "批量操作失败")
    } finally {
      setBusy(false)
    }
  }

  const handleSafePromote = async () => {
    if (!pool) return
    const trimmed = safePct.trim()
    const pct = Number(trimmed)
    if (trimmed === "" || !Number.isFinite(pct) || pct < 0 || pct > 100) {
      toast.error("请输入 0–100 之间的有效百分位上限")
      return
    }
    setBusy(true)
    try {
      const res = await promoteSafeOKPoolItems(projectId, pool.id, {
        domain_key: domainFilter || undefined,
        max_loo_rank_pct: pct,
        exclude_duplicates: safeExcludeDup,
      })
      toast.success(
        `已一键转正 ${formatNumber(res.promoted)} 张低危候选样本到正式 OK 池`
      )
      setSafePromoteOpen(false)
      setSelectedIds([])
      refreshAll()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "一键转正失败")
    } finally {
      setBusy(false)
    }
  }

  const handleCancelAudit = async () => {
    if (!pool || !latestAudit) return
    try {
      await cancelOKPoolAudit(projectId, pool.id, latestAudit.id)
      toast.success("已取消净化体检任务")
      refreshAll()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "取消任务失败")
    }
  }

  if (poolsQuery.isPending) {
    return (
      <div className="grid gap-4">
        <Skeleton className="h-24 w-full rounded-xl" />
        <Skeleton className="h-64 w-full rounded-xl" />
      </div>
    )
  }

  if (!pool) {
    return (
      <Card>
        <CardContent className="py-10 text-center text-sm text-muted-foreground">
          无法加载项目 OK 样本库，请刷新重试。
        </CardContent>
      </Card>
    )
  }

  return (
    <div className="grid gap-4">
      {/* 顶部控制栏 */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {pools.length > 1 ? (
            <Select
              value={String(pool.id)}
              onValueChange={(v) => {
                setSelectedPoolId(Number(v))
                setDomainFilter("")
                setPage(1)
                setSelectedIds([])
              }}
            >
              <SelectTrigger className="w-56">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {pools.map((p) => (
                  <SelectItem key={p.id} value={String(p.id)}>
                    {p.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <div className="flex items-center gap-2">
              <ShieldCheck className="size-4 text-emerald-600" />
              <span className="font-medium">{pool.name}</span>
            </div>
          )}
          <Badge variant="secondary" className="tabular-nums">
            正式 OK {formatNumber(pool.verified_count)}
          </Badge>
          <Badge variant="outline" className="tabular-nums">
            待净化 {formatNumber(pool.staging_count)}
          </Badge>
          {pool.latest_snapshot && (
            <Badge variant="outline" className="font-mono text-xs">
              最新快照 ok-v{pool.latest_snapshot.version}
            </Badge>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setAuditOpen(true)}
            disabled={
              auditRunning || pool.staging_count + pool.verified_count === 0
            }
          >
            <Sparkles className="size-4" />
            净化体检（DINO LOO）
          </Button>
          <Button size="sm" onClick={() => setImportOpen(true)}>
            <Plus className="size-4" />
            导入 OK 样本
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="size-8"
            onClick={refreshAll}
            title="刷新"
          >
            <RefreshCw className="size-4" />
          </Button>
        </div>
      </div>

      {/* 正在运行的体检任务横幅 */}
      {latestAudit && auditRunning && (
        <Alert>
          <Sparkles className="size-4 animate-pulse" />
          <AlertTitle className="flex items-center justify-between gap-2">
            <span>
              净化体检运行中（任务 #{latestAudit.id} ·{" "}
              {latestAudit.stage || latestAudit.status}）
            </span>
            <Button
              variant="outline"
              size="sm"
              className="h-7"
              onClick={handleCancelAudit}
            >
              取消任务
            </Button>
          </AlertTitle>
          <AlertDescription className="mt-2 grid gap-1.5">
            <Progress
              value={
                latestAudit.progress_total > 0
                  ? Math.round(
                      (latestAudit.progress_done / latestAudit.progress_total) *
                        100
                    )
                  : 0
              }
              className="h-1.5"
            />
            <span className="text-xs tabular-nums">
              已处理 {formatNumber(latestAudit.progress_done)} /{" "}
              {formatNumber(latestAudit.progress_total)} 张
              {latestAudit.node_name ? ` · 节点 ${latestAudit.node_name}` : ""}
            </span>
          </AlertDescription>
        </Alert>
      )}

      {latestAudit && latestAudit.status === "failed" && latestAudit.error && (
        <Alert variant="destructive">
          <AlertTriangle className="size-4" />
          <AlertTitle>最近一次净化体检失败（#{latestAudit.id}）</AlertTitle>
          <AlertDescription className="text-xs">
            {latestAudit.error}
          </AlertDescription>
        </Alert>
      )}

      {/* 分域覆盖度看板（支持一键按相机域筛选 + 低样本告警） */}
      {pool.domains.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border bg-muted/20 p-2.5">
          <button
            type="button"
            onClick={() => {
              setDomainFilter("")
              setPage(1)
              setSelectedIds([])
            }}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition ${
              domainFilter === ""
                ? "border-primary bg-primary text-primary-foreground"
                : "bg-background hover:bg-muted"
            }`}
          >
            全部域（{pool.domains.length}）
          </button>
          {pool.domains.map((d) => {
            const active = domainFilter === d.domain_key
            return (
              <button
                key={d.domain_key}
                type="button"
                onClick={() => {
                  setDomainFilter(active ? "" : d.domain_key)
                  setPage(1)
                  setSelectedIds([])
                }}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition tabular-nums ${
                  active
                    ? "border-primary bg-primary text-primary-foreground"
                    : d.below_minimum
                      ? "border-amber-400/70 bg-amber-50/70 text-amber-900 hover:bg-amber-100/70 dark:bg-amber-950/30 dark:text-amber-200"
                      : "bg-background hover:bg-muted"
                }`}
                title={
                  d.below_minimum
                    ? `正式去重样本 ${d.verified_kept_count} < 建议下限 ${pool.min_domain_samples}`
                    : `正式 ${d.verified_count} / 候选 ${d.staging_count} / 折叠重复 ${d.dedup_dropped_count}`
                }
              >
                <Camera className="size-3" />
                <span>{d.domain_key}</span>
                <span className="opacity-80">
                  {d.verified_count}/{d.staging_count}
                </span>
                {d.below_minimum && (
                  <AlertTriangle className="size-3 text-amber-600 dark:text-amber-400" />
                )}
              </button>
            )
          })}
        </div>
      )}

      {/* 子标签页：待净化候选池 / 正式 OK 池 / 已剔除 / 冻结快照 */}
      <Tabs
        value={subTab}
        onValueChange={(v) => {
          setSubTab(v as OKPoolItemStatus | "snapshots")
          setPage(1)
          setSelectedIds([])
        }}
        className="gap-4"
      >
        <TabsList>
          <TabsTrigger value="staging" className="gap-1.5">
            待净化候选池
            <span className="text-xs text-muted-foreground tabular-nums">
              {formatNumber(pool.staging_count)}
            </span>
          </TabsTrigger>
          <TabsTrigger value="verified" className="gap-1.5">
            正式 OK 池
            <span className="text-xs text-muted-foreground tabular-nums">
              {formatNumber(pool.verified_count)}
            </span>
          </TabsTrigger>
          <TabsTrigger value="rejected" className="gap-1.5">
            已剔除
            <span className="text-xs text-muted-foreground tabular-nums">
              {formatNumber(pool.rejected_count)}
            </span>
          </TabsTrigger>
          <TabsTrigger value="snapshots" className="gap-1.5">
            冻结快照
            <span className="text-xs text-muted-foreground tabular-nums">
              {formatNumber(pool.snapshot_seq)}
            </span>
          </TabsTrigger>
        </TabsList>

        {subTab !== "snapshots" ? (
          <TabsContent value={subTab} className="grid gap-3">
            {/* 筛选与批量操作栏 */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Input
                  placeholder="搜索路径或域名称…"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value)
                    setPage(1)
                  }}
                  className="h-8 w-52"
                />
                <Select
                  value={sort}
                  onValueChange={(v) =>
                    setSort(v as "loo_desc" | "loo_asc" | "newest")
                  }
                >
                  <SelectTrigger className="h-8 w-44">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="loo_desc">
                      LOO 高危离群优先
                    </SelectItem>
                    <SelectItem value="loo_asc">LOO 最正常优先</SelectItem>
                    <SelectItem value="newest">最新导入优先</SelectItem>
                  </SelectContent>
                </Select>
                <label className="flex cursor-pointer items-center gap-1.5 text-xs">
                  <Checkbox
                    checked={onlyKept}
                    onCheckedChange={(v) => {
                      setOnlyKept(Boolean(v))
                      setPage(1)
                    }}
                  />
                  <span>隐藏折叠重复帧</span>
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 text-xs">
                  <Checkbox
                    checked={showHeatmap}
                    onCheckedChange={(v) => setShowHeatmap(Boolean(v))}
                  />
                  <span>优先显示体检热力图</span>
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {subTab === "staging" && pool.staging_count > 0 && (
                  <Button
                    size="sm"
                    variant="secondary"
                    className="h-8"
                    onClick={() => setSafePromoteOpen(true)}
                  >
                    <CheckCircle2 className="size-3.5" />
                    一键转正低危候选
                  </Button>
                )}
                <Button
                  size="sm"
                  variant="outline"
                  className="h-8"
                  onClick={toggleSelectAllPage}
                  disabled={items.length === 0}
                >
                  全选本页
                </Button>
                {selectedIds.length > 0 && (
                  <>
                    {subTab !== "verified" && (
                      <Button
                        size="sm"
                        className="h-8"
                        disabled={busy}
                        onClick={() => runBatch("promote")}
                      >
                        <CheckCircle2 className="size-3.5" />
                        转正 ({selectedIds.length})
                      </Button>
                    )}
                    {subTab !== "rejected" && (
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-8"
                        disabled={busy}
                        onClick={() => runBatch("reject")}
                      >
                        <XCircle className="size-3.5" />
                        剔除 ({selectedIds.length})
                      </Button>
                    )}
                    {subTab !== "staging" && (
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-8"
                        disabled={busy}
                        onClick={() => runBatch("stage")}
                      >
                        移回候选 ({selectedIds.length})
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="destructive"
                      className="h-8"
                      disabled={busy}
                      onClick={() => runBatch("delete")}
                    >
                      <Trash2 className="size-3.5" />
                      删除
                    </Button>
                  </>
                )}
              </div>
            </div>

            {/* 图片网格 */}
            {itemsQuery.isPending ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                {Array.from({ length: 12 }).map((_, i) => (
                  <Skeleton key={i} className="aspect-[4/3] rounded-lg" />
                ))}
              </div>
            ) : items.length === 0 ? (
              <Card>
                <CardContent className="py-12 text-center text-sm text-muted-foreground">
                  当前筛选条件下暂无 OK 样本。点击右上角「导入 OK 样本」即可从审图分桶、数据集空标注或本地文件夹快速导入。
                </CardContent>
              </Card>
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                {items.map((item) => {
                  const checked = selectedIds.includes(item.id)
                  const useHm = showHeatmap && item.has_heatmap
                  const imgSrc = useHm
                    ? okItemHeatmapUrl(
                        projectId,
                        pool.id,
                        item.id,
                        item.audit_heatmap || item.updated_at
                      )
                    : okItemThumbnailUrl(item.dataset_id, item.image_id)
                  const highRisk =
                    item.loo_rank_pct !== null && item.loo_rank_pct >= 90

                  return (
                    <div
                      key={item.id}
                      className={`group relative overflow-hidden rounded-lg border bg-card transition ${
                        checked
                          ? "ring-2 ring-primary"
                          : highRisk
                            ? "border-rose-400/70"
                            : ""
                      }`}
                    >
                      <div className="relative aspect-[4/3] overflow-hidden bg-muted">
                        <img
                          src={imgSrc}
                          alt={item.file_name}
                          loading="lazy"
                          className="h-full w-full object-contain"
                        />
                        <div className="absolute left-1.5 top-1.5 flex items-center gap-1">
                          <Checkbox
                            checked={checked}
                            onCheckedChange={() => toggleSelect(item.id)}
                            className="bg-background/90"
                          />
                        </div>
                        <button
                          type="button"
                          onClick={() => setPreviewItem(item)}
                          className="absolute right-1.5 top-1.5 rounded bg-black/60 p-1 text-white opacity-0 transition group-hover:opacity-100"
                          title="放大对比原图与热力图"
                        >
                          <Eye className="size-3.5" />
                        </button>
                        {item.loo_score !== null && (
                          <div
                            className={`absolute bottom-1 right-1 inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium tabular-nums ${
                              highRisk
                                ? "bg-rose-600/90 text-white"
                                : "bg-black/70 text-white"
                            }`}
                          >
                            {highRisk && <Flame className="size-2.5" />}
                            LOO {item.loo_score.toFixed(3)}
                            {item.loo_rank_pct !== null
                              ? ` (P${Math.round(item.loo_rank_pct)})`
                              : ""}
                          </div>
                        )}
                      </div>

                      <div className="grid gap-1 p-2">
                        <div
                          className="truncate text-xs font-medium"
                          title={item.rel_path}
                        >
                          {item.file_name}
                        </div>
                        <div className="flex flex-wrap items-center gap-1">
                          <Badge
                            variant="outline"
                            className="h-4 px-1 text-[10px] font-normal"
                          >
                            {item.domain_key}
                          </Badge>
                          <Badge
                            variant="secondary"
                            className="h-4 px-1 text-[10px] font-normal"
                          >
                            {SOURCE_LABELS[item.source_kind] ?? item.source_kind}
                          </Badge>
                          {!item.is_dedup_kept && (
                            <Badge
                              variant="outline"
                              className="h-4 border-amber-400 px-1 text-[10px] text-amber-700"
                            >
                              重复折叠
                            </Badge>
                          )}
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}

            {/* 分页栏 */}
            {totalItems > 48 && (
              <div className="flex items-center justify-between pt-2 text-xs text-muted-foreground">
                <span className="tabular-nums">
                  共 {formatNumber(totalItems)} 张 · 第 {page} / {totalPages} 页
                </span>
                <div className="flex items-center gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    className="h-7"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    上一页
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    className="h-7"
                    disabled={page >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  >
                    下一页
                  </Button>
                </div>
              </div>
            )}
          </TabsContent>
        ) : (
          <TabsContent value="snapshots">
            <OKPoolSnapshotsPanel
              projectId={projectId}
              poolId={pool.id}
              verifiedCount={pool.verified_count}
              onFrozen={refreshAll}
            />
          </TabsContent>
        )}
      </Tabs>

      {/* 对话框：导入 / 净化体检 / 一键转正低危 / 原图+热力图预览 */}
      <OKPoolImportDialog
        projectId={projectId}
        poolId={pool.id}
        open={importOpen}
        onOpenChange={setImportOpen}
        onImported={(res) => {
          setSubTab(res.target_status)
          refreshAll()
        }}
      />

      <OKPoolAuditDialog
        projectId={projectId}
        poolId={pool.id}
        stagingCount={pool.staging_count}
        verifiedCount={pool.verified_count}
        open={auditOpen}
        onOpenChange={setAuditOpen}
        onCreated={() => refreshAll()}
      />

      <Dialog open={safePromoteOpen} onOpenChange={setSafePromoteOpen}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>一键转正低危候选样本</DialogTitle>
            <DialogDescription>
              将已完成 DINO LOO
              体检且风险百分位不超过阈值的候选图批量转正入「正式 OK
              池」，顶部高危离群图保留在候选池供人工复核。
              {domainFilter
                ? `（当前仅作用于已筛选域：${domainFilter}）`
                : "（作用于全部域）"}
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-3">
            <div className="grid gap-1.5">
              <Label htmlFor="safe-pct">
                转正 LOO 百分位上限（如填 90 表示转正底部 90%，留出最可疑 10%）
              </Label>
              <Input
                id="safe-pct"
                type="number"
                min="1"
                max="100"
                value={safePct}
                onChange={(e) => setSafePct(e.target.value)}
              />
            </div>
            <label className="flex cursor-pointer items-center gap-2 text-sm">
              <Checkbox
                checked={safeExcludeDup}
                onCheckedChange={(v) => setSafeExcludeDup(Boolean(v))}
              />
              <span>跳过被去重折叠的近重复帧（推荐）</span>
            </label>
          </div>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setSafePromoteOpen(false)}
              disabled={busy}
            >
              取消
            </Button>
            <Button onClick={handleSafePromote} disabled={busy}>
              {busy ? "转正中…" : "确认批量转正"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog
        open={Boolean(previewItem)}
        onOpenChange={(o) => !o && setPreviewItem(null)}
      >
        <DialogContent className="max-w-4xl">
          {previewItem && (
            <>
              <DialogHeader>
                <DialogTitle className="truncate">
                  {previewItem.file_name}
                </DialogTitle>
                <DialogDescription className="flex flex-wrap items-center gap-2">
                  <span>域：{previewItem.domain_key}</span>
                  <span>· 来源数据集：{previewItem.dataset_name}</span>
                  {previewItem.loo_score !== null && (
                    <span>
                      · LOO 异常分：{previewItem.loo_score.toFixed(4)}（域内 P
                      {Math.round(previewItem.loo_rank_pct ?? 0)}）
                    </span>
                  )}
                </DialogDescription>
              </DialogHeader>
              <div
                className={`grid gap-3 ${
                  previewItem.has_heatmap ? "grid-cols-1 md:grid-cols-2" : ""
                }`}
              >
                <div className="grid gap-1">
                  <span className="text-xs text-muted-foreground">原图</span>
                  <img
                    src={okItemFileUrl(
                      previewItem.dataset_id,
                      previewItem.image_id
                    )}
                    alt={previewItem.file_name}
                    className="max-h-[60vh] w-full rounded border bg-muted object-contain"
                  />
                </div>
                {previewItem.has_heatmap && (
                  <div className="grid gap-1">
                    <span className="text-xs text-muted-foreground">
                      DINO LOO 异常热力图叠加
                    </span>
                    <img
                      src={okItemHeatmapUrl(
                        projectId,
                        pool.id,
                        previewItem.id,
                        previewItem.audit_heatmap || previewItem.updated_at
                      )}
                      alt="LOO Heatmap"
                      className="max-h-[60vh] w-full rounded border bg-muted object-contain"
                    />
                  </div>
                )}
              </div>
              <DialogFooter className="gap-2">
                {previewItem.status !== "rejected" && (
                  <Button
                    variant="destructive"
                    size="sm"
                    onClick={async () => {
                      await runBatch("reject", [previewItem.id])
                      setPreviewItem(null)
                    }}
                  >
                    <XCircle className="size-4" />
                    剔除（疑似 NG）
                  </Button>
                )}
                {previewItem.status !== "verified" && (
                  <Button
                    size="sm"
                    onClick={async () => {
                      await runBatch("promote", [previewItem.id])
                      setPreviewItem(null)
                    }}
                  >
                    <CheckCircle2 className="size-4" />
                    确认正常并转正
                  </Button>
                )}
              </DialogFooter>
            </>
          )}
        </DialogContent>
      </Dialog>
    </div>
  )
}
