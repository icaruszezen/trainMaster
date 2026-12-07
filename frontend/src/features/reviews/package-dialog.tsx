/**
 * 下载审图包：所选图片、它们的审图标注（VOC）与 review.json 的 zip，在本地审图
 * 程序中打开。可以只下载某些审核状态、某个数据集的图片。
 */
import { useId, useState, type FormEvent } from "react"
import { useMutation } from "@tanstack/react-query"
import { Download, Info } from "lucide-react"
import { toast } from "sonner"

import { Alert, AlertDescription } from "@/components/ui/alert"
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
import { Field, FieldLabel } from "@/components/ui/field"
import { Spinner } from "@/components/ui/spinner"
import {
  AI_BUCKET_META,
  AI_BUCKET_ORDER,
  hasAIBucketCounts,
  selectedBucketImageCount,
} from "@/features/reviews/ai-triage"
import {
  createReviewPackage,
  reviewKeys,
  type Review,
  type ReviewAIBucket,
  type ReviewImageStatus,
} from "@/features/reviews/api"
import {
  DatasetScopeSelect,
  StatusCheckboxes,
} from "@/features/reviews/review-fields"
import {
  inferredImageCount,
  packageInput,
} from "@/features/reviews/review-format"
import {
  REVIEW_IMAGE_STATUSES,
  isInferring,
  scopedCounts,
} from "@/features/reviews/review-status"
import { ApiError } from "@/lib/api"
import { startDownload } from "@/lib/download"
import { formatNumber } from "@/lib/format"
import { queryClient } from "@/lib/query-client"
import { cn } from "@/lib/utils"

const STATUS_HINTS: Partial<Record<ReviewImageStatus, string>> = {
  pending: "还没有审核的图片",
  approved: "可以在本地复查",
  needs_sample: "可以在本地复查",
}

export function DownloadPackageDialog({
  review,
  open,
  onOpenChange,
}: {
  review: Review
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-xl">
        {open && (
          <PackageForm review={review} onDone={() => onOpenChange(false)} />
        )}
      </DialogContent>
    </Dialog>
  )
}

function PackageForm({
  review,
  onDone,
}: {
  review: Review
  onDone: () => void
}) {
  const datasetFieldId = useId()
  const bucketGroupId = useId()
  const [statuses, setStatuses] = useState<Set<ReviewImageStatus>>(
    () => new Set(REVIEW_IMAGE_STATUSES)
  )
  const [datasetId, setDatasetId] = useState<number | null>(null)
  const [aiBuckets, setAIBuckets] = useState<Set<ReviewAIBucket>>(
    () => new Set(AI_BUCKET_ORDER)
  )

  const counts = scopedCounts(review, datasetId)
  const bucketCounts = counts.bucket_counts ?? null
  const hasBuckets = hasAIBucketCounts(bucketCounts)
  const imageCount = inferredImageCount(counts, statuses)
  const bucketSelectedCount = hasBuckets
    ? selectedBucketImageCount(bucketCounts, aiBuckets)
    : imageCount
  const bucketFiltered =
    hasBuckets && aiBuckets.size < AI_BUCKET_ORDER.length
  const notInferred = counts.total - counts.inferred
  const canSubmit =
    statuses.size > 0 &&
    imageCount > 0 &&
    (!hasBuckets || (aiBuckets.size > 0 && bucketSelectedCount > 0))

  const mutation = useMutation({
    mutationFn: () =>
      createReviewPackage(
        review.id,
        packageInput(
          statuses,
          datasetId,
          hasBuckets ? aiBuckets : undefined
        )
      ),
    onSuccess: (pkg) => {
      startDownload(pkg.url, pkg.file_name)
      toast.success("已开始下载审图包", {
        description: `${formatNumber(pkg.image_count)} 张图片。压缩包在下载时实时生成，图片较多时需要一些时间，可在浏览器的下载列表中查看进度。`,
      })
      onDone()
    },
    onError: (error) => {
      if (error instanceof ApiError && error.status === 409) {
        // 图片数变了（如别人刚标记了图片）：显示最新的数量。
        void queryClient.invalidateQueries({
          queryKey: reviewKeys.detail(review.id),
          exact: true,
        })
      }
    },
  })

  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (canSubmit) {
      mutation.mutate()
    }
  }

  const toggleBucket = (bucket: ReviewAIBucket, checked: boolean) => {
    const next = new Set(aiBuckets)
    if (checked) {
      next.add(bucket)
    } else {
      next.delete(bucket)
    }
    setAIBuckets(next)
    mutation.reset()
  }

  const applyBucketPreset = (preset: readonly ReviewAIBucket[]) => {
    setAIBuckets(new Set(preset))
    mutation.reset()
  }

  const pending = mutation.isPending

  return (
    <form
      onSubmit={submit}
      className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-6"
      noValidate
    >
      <DialogHeader>
        <DialogTitle>下载审图包</DialogTitle>
        <DialogDescription>
          审图包中有所选的图片、它们的审图标注（VOC）与
          review.json，用本地审图程序打开后离线审图，完成后把导出的审图结果上传回这里。
        </DialogDescription>
      </DialogHeader>

      <Field>
        <FieldLabel asChild>
          <span>审核状态</span>
        </FieldLabel>
        <StatusCheckboxes
          statuses={REVIEW_IMAGE_STATUSES}
          value={statuses}
          onChange={(next) => {
            setStatuses(next)
            mutation.reset()
          }}
          counts={counts}
          hints={STATUS_HINTS}
          disabled={pending}
          label="下载哪些审核状态的图片"
        />
      </Field>

      {hasBuckets && bucketCounts && (
        <Field>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <FieldLabel asChild>
              <span>AI 优先级分桶</span>
            </FieldLabel>
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <Button
                type="button"
                variant="outline"
                size="xs"
                disabled={pending}
                onClick={() => applyBucketPreset(["p0_leak", "p1_suspect"])}
              >
                仅 P0+P1 漏检
              </Button>
              <Button
                type="button"
                variant="outline"
                size="xs"
                disabled={pending}
                onClick={() =>
                  applyBucketPreset(["p0_leak", "p1_suspect", "p2_yolo_fp"])
                }
              >
                P0+P1+P2b 待复核
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                disabled={pending}
                onClick={() => applyBucketPreset(AI_BUCKET_ORDER)}
              >
                全选
              </Button>
            </div>
          </div>
          <div
            role="group"
            aria-label="下载哪些 AI 优先级分桶的图片"
            className="grid gap-2 sm:grid-cols-2"
          >
            {AI_BUCKET_ORDER.map((bucket) => {
              const id = `${bucketGroupId}-${bucket}`
              const checked = aiBuckets.has(bucket)
              const meta = AI_BUCKET_META[bucket]
              const count = bucketCounts[bucket] ?? 0
              return (
                <label
                  key={bucket}
                  htmlFor={id}
                  className={cn(
                    "flex min-w-0 cursor-pointer items-start gap-2.5 rounded-lg border p-2.5 transition-colors hover:bg-muted/40",
                    checked && "border-primary/60 bg-muted/40",
                    pending && "pointer-events-none opacity-60"
                  )}
                >
                  <Checkbox
                    id={id}
                    checked={checked}
                    onCheckedChange={(next) =>
                      toggleBucket(bucket, next === true)
                    }
                    disabled={pending}
                    className="mt-0.5"
                  />
                  <span className="grid min-w-0 flex-1 gap-0.5">
                    <span className="flex items-center justify-between gap-2 text-xs font-medium">
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className={cn("size-2 rounded-full", meta.dot)}
                          aria-hidden
                        />
                        {meta.label}
                      </span>
                      <span className="text-muted-foreground tabular-nums">
                        {formatNumber(count)} 张
                      </span>
                    </span>
                    <span className="text-[11px] leading-snug text-muted-foreground">
                      {meta.description}
                    </span>
                  </span>
                </label>
              )
            })}
          </div>
          <p className="text-xs text-muted-foreground">
            审图包会自动打包所选图片的异常热力图与 VLM 三图审核对照图（_ai_assets/），在本地审图程序中离线可直接查看。
          </p>
        </Field>
      )}

      {review.datasets.length > 1 && (
        <Field>
          <FieldLabel htmlFor={datasetFieldId}>数据集</FieldLabel>
          <DatasetScopeSelect
            id={datasetFieldId}
            review={review}
            value={datasetId}
            onChange={(next) => {
              setDatasetId(next)
              mutation.reset()
            }}
            disabled={pending}
          />
        </Field>
      )}

      {notInferred > 0 && (
        <Alert>
          <Info />
          <AlertDescription>
            还有 {formatNumber(notInferred)} 张图片
            {isInferring(review) ? "正在识别" : "没有识别"}
            ，不在审图包中；识别完成后可以再下载一个审图包审核它们。
          </AlertDescription>
        </Alert>
      )}

      <p className="text-sm text-muted-foreground tabular-nums">
        {statuses.size === 0
          ? "请至少选择一种审核状态。"
          : hasBuckets && aiBuckets.size === 0
            ? "请至少选择一个 AI 优先级分桶。"
            : imageCount === 0 || bucketSelectedCount === 0
              ? "没有符合条件的图片。"
              : bucketFiltered
                ? `所选 AI 分桶含 ${formatNumber(bucketSelectedCount)} 张（按审核状态取交集，下载时统计实际数量）。`
                : `共 ${formatNumber(imageCount)} 张图片。`}
      </p>

      {mutation.error && (
        <p role="alert" className="text-sm text-destructive">
          {mutation.error.message}
        </p>
      )}
      <DialogFooter>
        <Button
          type="button"
          variant="outline"
          onClick={onDone}
          disabled={pending}
        >
          取消
        </Button>
        <Button type="submit" disabled={pending || !canSubmit}>
          {pending ? <Spinner aria-hidden /> : <Download />}
          下载审图包
        </Button>
      </DialogFooter>
    </form>
  )
}
