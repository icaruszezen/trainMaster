import { useMemo, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Database, FolderUp, Layers, Sparkles } from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  importOKFromDataset,
  importOKFromReviews,
  okPoolImportSourcesQuery,
  uploadPureOKImages,
  type OKImportResult,
} from "@/features/ok-pools/api"
import { formatDateTime, formatNumber } from "@/lib/format"

type Props = {
  projectId: number
  poolId: number
  open: boolean
  onOpenChange: (open: boolean) => void
  onImported: (result: OKImportResult) => void
}

export function OKPoolImportDialog({
  projectId,
  poolId,
  open,
  onOpenChange,
  onImported,
}: Props) {
  const sources = useQuery({
    ...okPoolImportSourcesQuery(projectId),
    enabled: open,
  })

  const [tab, setTab] = useState<"reviews" | "dataset" | "upload">("reviews")
  const [submitting, setSubmitting] = useState(false)
  const [uploadProgress, setUploadProgress] = useState("")

  // ---- Tab 1: Review Triage Buckets ----
  const [selectedReviewIds, setSelectedReviewIds] = useState<number[]>([])
  const [consensus, setConsensus] = useState<"intersection" | "union">(
    "intersection"
  )
  const [buckets, setBuckets] = useState<string[]>(["p3_ok"])
  const [reviewMaxPerDomain, setReviewMaxPerDomain] = useState("150")
  const [reviewTargetStatus, setReviewTargetStatus] = useState<
    "staging" | "verified"
  >("staging")
  const [reviewDomainOverride, setReviewDomainOverride] = useState("")

  // ---- Tab 2: Dataset Zero-Copy ----
  const [datasetId, setDatasetId] = useState<string>("")
  const [annState, setAnnState] = useState<"empty" | "none" | "all">("empty")
  const [leafFolder, setLeafFolder] = useState<string>("__all__")
  const [dsMaxPerDomain, setDsMaxPerDomain] = useState("0")
  const [dsTargetStatus, setDsTargetStatus] = useState<"verified" | "staging">(
    "verified"
  )
  const [dsDomainOverride, setDsDomainOverride] = useState("")

  // ---- Tab 3: Direct Upload ----
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadDomain, setUploadDomain] = useState("")
  const [uploadTargetStatus, setUploadTargetStatus] = useState<
    "verified" | "staging"
  >("verified")

  const clearUploadSelection = () => {
    setUploadFiles([])
    if (fileInputRef.current) {
      fileInputRef.current.value = ""
    }
  }

  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen) {
      clearUploadSelection()
      setUploadProgress("")
    }
    onOpenChange(nextOpen)
  }

  const selectedDataset = useMemo(() => {
    const idNum = Number(datasetId)
    return sources.data?.datasets.find((d) => d.id === idNum) ?? null
  }, [datasetId, sources.data])

  const toggleReview = (id: number) => {
    setSelectedReviewIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const toggleBucket = (bucket: string) => {
    setBuckets((prev) =>
      prev.includes(bucket)
        ? prev.filter((x) => x !== bucket)
        : [...prev, bucket]
    )
  }

  const handleSubmit = async () => {
    setSubmitting(true)
    setUploadProgress("")
    try {
      let res: OKImportResult
      if (tab === "reviews") {
        if (selectedReviewIds.length === 0) {
          toast.error("请至少选择一个审图任务")
          return
        }
        if (buckets.length === 0) {
          toast.error("请至少选择一个分桶（如 p3_ok 或 p2_yolo_fp）")
          return
        }
        res = await importOKFromReviews(projectId, poolId, {
          review_ids: selectedReviewIds,
          consensus,
          triage_buckets: buckets,
          target_status: reviewTargetStatus,
          domain_override: reviewDomainOverride.trim() || undefined,
          max_per_domain: Math.max(0, Number(reviewMaxPerDomain) || 0),
        })
      } else if (tab === "dataset") {
        const did = Number(datasetId)
        if (!did) {
          toast.error("请先选择来源数据集")
          return
        }
        res = await importOKFromDataset(projectId, poolId, {
          dataset_id: did,
          annotation_state: annState,
          leaf_folder: leafFolder === "__all__" ? undefined : leafFolder,
          target_status: dsTargetStatus,
          domain_override: dsDomainOverride.trim() || undefined,
          max_per_domain: Math.max(0, Number(dsMaxPerDomain) || 0),
        })
      } else {
        if (uploadFiles.length === 0) {
          toast.error("请先选择要上传的纯 OK 图片")
          return
        }
        res = await uploadPureOKImages({
          projectId,
          poolId,
          files: uploadFiles,
          domainKey: uploadDomain,
          targetStatus: uploadTargetStatus,
          onProgress: setUploadProgress,
        })
      }

      const domCount = Object.keys(res.domain_counts ?? {}).length
      toast.success(
        `已导入 ${formatNumber(res.imported)} 张 OK 样本（覆盖 ${domCount} 个域，跳过已存在 ${formatNumber(res.skipped_existing)} 张）`
      )
      clearUploadSelection()
      onImported(res)
      onOpenChange(false)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "导入 OK 样本失败")
    } finally {
      setSubmitting(false)
      setUploadProgress("")
    }
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>导入 OK 正样本</DialogTitle>
          <DialogDescription>
            支持从审图分桶、数据集（零拷贝引用）或直接上传新采集的纯 OK
            图入库。来自 AI 分桶的候选默认进入「待净化候选池」，经 DINO LOO
            体检剔除疑似漏检后再批量转正。
          </DialogDescription>
        </DialogHeader>

        <Tabs
          value={tab}
          onValueChange={(v) => setTab(v as "reviews" | "dataset" | "upload")}
          className="gap-4"
        >
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="reviews" className="gap-1.5">
              <Sparkles className="size-3.5" />
              审图分桶（推荐）
            </TabsTrigger>
            <TabsTrigger value="dataset" className="gap-1.5">
              <Database className="size-3.5" />
              数据集零拷贝
            </TabsTrigger>
            <TabsTrigger value="upload" className="gap-1.5">
              <FolderUp className="size-3.5" />
              直传纯 OK 图
            </TabsTrigger>
          </TabsList>

          {/* Tab 1: Review Triage */}
          <TabsContent value="reviews" className="grid gap-4">
            <div className="grid gap-2">
              <Label>选择已就绪的预标注审图任务（多选可取交集提纯）</Label>
              <div className="max-h-44 space-y-1.5 overflow-y-auto rounded-md border p-2">
                {sources.isPending ? (
                  <p className="py-4 text-center text-xs text-muted-foreground">
                    正在加载项目审图列表…
                  </p>
                ) : (sources.data?.reviews.length ?? 0) === 0 ? (
                  <p className="py-4 text-center text-xs text-muted-foreground">
                    当前项目暂无已就绪的审图记录
                  </p>
                ) : (
                  sources.data?.reviews.map((rv) => {
                    const checked = selectedReviewIds.includes(rv.id)
                    return (
                      <label
                        key={rv.id}
                        className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 hover:bg-muted/60"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <Checkbox
                            checked={checked}
                            onCheckedChange={() => toggleReview(rv.id)}
                          />
                          <div className="min-w-0">
                            <div className="truncate text-sm font-medium">
                              #{rv.id} {rv.name}
                            </div>
                            <div className="text-xs text-muted-foreground">
                              共 {formatNumber(rv.total_count)} 张 ·{" "}
                              {formatDateTime(rv.created_at)}
                            </div>
                          </div>
                        </div>
                        <div className="flex shrink-0 items-center gap-1.5">
                          <Badge variant="secondary" className="tabular-nums">
                            p3_ok {formatNumber(rv.p3_ok_count)}
                          </Badge>
                          <Badge variant="outline" className="tabular-nums">
                            p2_fp {formatNumber(rv.p2_yolo_fp_count)}
                          </Badge>
                        </div>
                      </label>
                    )
                  })
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="grid gap-2">
                <Label>导入分桶</Label>
                <div className="flex flex-wrap gap-3 pt-1">
                  <label className="flex cursor-pointer items-center gap-2 text-sm">
                    <Checkbox
                      checked={buckets.includes("p3_ok")}
                      onCheckedChange={() => toggleBucket("p3_ok")}
                    />
                    <span>p3_ok（高置信正常）</span>
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-sm">
                    <Checkbox
                      checked={buckets.includes("p2_yolo_fp")}
                      onCheckedChange={() => toggleBucket("p2_yolo_fp")}
                    />
                    <span>p2_yolo_fp（VLM 驳回误报）</span>
                  </label>
                </div>
              </div>

              <div className="grid gap-2">
                <Label>多审图合并策略</Label>
                <Select
                  value={consensus}
                  onValueChange={(v) =>
                    setConsensus(v as "intersection" | "union")
                  }
                  disabled={selectedReviewIds.length < 2}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="intersection">
                      取交集（多轮审图共同判定，纯度最高）
                    </SelectItem>
                    <SelectItem value="union">取并集（扩大召回）</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div className="grid gap-1.5">
                <Label htmlFor="rv-max-dom">每域抽样上限（0=不限）</Label>
                <Input
                  id="rv-max-dom"
                  type="number"
                  min={0}
                  value={reviewMaxPerDomain}
                  onChange={(e) => setReviewMaxPerDomain(e.target.value)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label>入库位置</Label>
                <Select
                  value={reviewTargetStatus}
                  onValueChange={(v) =>
                    setReviewTargetStatus(v as "staging" | "verified")
                  }
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="staging">
                      待净化候选池（推荐）
                    </SelectItem>
                    <SelectItem value="verified">直接进正式 OK 池</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-1.5">
                <Label htmlFor="rv-dom-ov">覆盖域名称（选填）</Label>
                <Input
                  id="rv-dom-ov"
                  placeholder="留空按叶目录自动分域"
                  value={reviewDomainOverride}
                  onChange={(e) => setReviewDomainOverride(e.target.value)}
                />
              </div>
            </div>
          </TabsContent>

          {/* Tab 2: Dataset Zero-Copy */}
          <TabsContent value="dataset" className="grid gap-4">
            <div className="grid gap-1.5">
              <Label>来源数据集（含本项目数据集与未绑定独立集）</Label>
              <Select
                value={datasetId}
                onValueChange={(v) => {
                  setDatasetId(v)
                  setLeafFolder("__all__")
                }}
              >
                <SelectTrigger>
                  <SelectValue placeholder="请选择数据集" />
                </SelectTrigger>
                <SelectContent>
                  {(sources.data?.datasets ?? []).length === 0 ? (
                    <div className="px-2 py-4 text-center text-xs text-muted-foreground">
                      暂无可用数据集，可切换至「直传纯 OK 图」上传
                    </div>
                  ) : (
                    (sources.data?.datasets ?? []).map((ds) => (
                      <SelectItem key={ds.id} value={String(ds.id)}>
                        #{ds.id} {ds.name}（共 {formatNumber(ds.image_count)}{" "}
                        张，空标注 {formatNumber(ds.empty_count)} 张）
                      </SelectItem>
                    ))
                  )}
                </SelectContent>
              </Select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-1.5">
                <Label>标注状态筛选</Label>
                <Select
                  value={annState}
                  onValueChange={(v) => {
                    const next = v as "empty" | "none" | "all"
                    setAnnState(next)
                    setDsTargetStatus(next === "empty" ? "verified" : "staging")
                  }}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="empty">
                      仅空标注（已人工确认无缺陷）
                    </SelectItem>
                    <SelectItem value="none">
                      仅未标注（如独立采集 OK / 合格子目录）
                    </SelectItem>
                    <SelectItem value="all">全部图片</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="grid gap-1.5">
                <Label>子目录筛选（选填）</Label>
                <Select
                  value={leafFolder}
                  onValueChange={setLeafFolder}
                  disabled={!selectedDataset}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="全部子目录" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__all__">全部子目录</SelectItem>
                    {(selectedDataset?.leaf_folders ?? []).map((f) => (
                      <SelectItem key={f.name} value={f.name}>
                        {f.name}（{formatNumber(f.total)} 张，空标注{" "}
                        {formatNumber(f.empty_count)}）
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div className="grid gap-1.5">
                <Label htmlFor="ds-max-dom">每域抽样上限（0=不限）</Label>
                <Input
                  id="ds-max-dom"
                  type="number"
                  min={0}
                  value={dsMaxPerDomain}
                  onChange={(e) => setDsMaxPerDomain(e.target.value)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label>入库位置</Label>
                <Select
                  value={dsTargetStatus}
                  onValueChange={(v) =>
                    setDsTargetStatus(v as "verified" | "staging")
                  }
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="verified">正式 OK 池</SelectItem>
                    <SelectItem value="staging">待净化候选池</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-1.5">
                <Label htmlFor="ds-dom-ov">覆盖域名称（选填）</Label>
                <Input
                  id="ds-dom-ov"
                  placeholder="留空按目录自动分域"
                  value={dsDomainOverride}
                  onChange={(e) => setDsDomainOverride(e.target.value)}
                />
              </div>
            </div>
          </TabsContent>

          {/* Tab 3: Direct Upload */}
          <TabsContent value="upload" className="grid gap-4">
            <div className="rounded-lg border border-dashed p-5 text-center">
              <Layers className="mx-auto mb-2 size-6 text-muted-foreground" />
              <p className="text-sm font-medium">
                选择本地纯 OK 样本图片（支持多选）
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                图片自动上传至项目专属 OK 数据集（落盘于活跃存储节点 NAS），并零拷贝注册到本 OK 样本库。
              </p>
              <Input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="mx-auto mt-3 max-w-sm cursor-pointer"
                onChange={(e) =>
                  setUploadFiles(Array.from(e.target.files ?? []))
                }
              />
              {uploadFiles.length > 0 && (
                <p className="mt-2 text-xs text-primary">
                  已选 {formatNumber(uploadFiles.length)} 张图片
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-1.5">
                <Label htmlFor="up-domain">所属相机/光学域（建议填写）</Label>
                <Input
                  id="up-domain"
                  placeholder="如 camera_11_train（留空则为 default）"
                  value={uploadDomain}
                  onChange={(e) => setUploadDomain(e.target.value)}
                />
              </div>
              <div className="grid gap-1.5">
                <Label>入库位置</Label>
                <Select
                  value={uploadTargetStatus}
                  onValueChange={(v) =>
                    setUploadTargetStatus(v as "verified" | "staging")
                  }
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="verified">
                      正式 OK 池（人工纯 OK 直通）
                    </SelectItem>
                    <SelectItem value="staging">待净化候选池</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            {uploadProgress && (
              <p className="text-xs text-muted-foreground">{uploadProgress}</p>
            )}
          </TabsContent>
        </Tabs>

        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => handleOpenChange(false)}
            disabled={submitting}
          >
            取消
          </Button>
          <Button onClick={handleSubmit} disabled={submitting}>
            {submitting ? "导入中…" : "确认导入"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
