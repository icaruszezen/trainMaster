import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { CheckCircle2, Search, XCircle } from "lucide-react"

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
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Label } from "@/components/ui/label"

import { cicdRoundVLMItemsQuery } from "../api"
import type { CICDRoundVLMItem } from "../types"

export function RoundVLMItemsDialog({
  open,
  onOpenChange,
  cicdId,
  roundNo,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  cicdId: number
  roundNo: number | null
}) {
  const [acceptedOnly, setAcceptedOnly] = useState(false)
  const [search, setSearch] = useState("")
  const [page, setPage] = useState(0)
  const limit = 18

  const query = useQuery({
    ...cicdRoundVLMItemsQuery(cicdId, roundNo ?? 1, {
      acceptedOnly,
      search,
      offset: page * limit,
      limit,
    }),
    enabled: open && roundNo !== null && roundNo > 0,
  })

  const items = query.data?.items ?? []
  const total = query.data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / limit))

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-5xl max-h-[85vh] flex flex-col">
        <DialogHeader>
          <DialogTitle>第 {roundNo} 轮 · VLM P0 真实标签二次识别抽检</DialogTitle>
          <DialogDescription>
            查看本轮进入 VLM 二次真标签识别的目标图、识别出的项目真实类别、置信度与过滤理由。
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3">
          <div className="relative flex-1 min-w-52 max-w-sm">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-muted-foreground" />
            <Input
              value={search}
              onChange={(e) => {
                setSearch(e.target.value)
                setPage(0)
              }}
              placeholder="按文件名或路径筛选…"
              className="pl-8 h-9"
            />
          </div>
          <div className="flex items-center gap-2">
            <Switch
              id="vlm-accepted-only"
              checked={acceptedOnly}
              onCheckedChange={(v) => {
                setAcceptedOnly(v)
                setPage(0)
              }}
            />
            <Label htmlFor="vlm-accepted-only" className="text-xs cursor-pointer">
              仅看通过门控入训的图片
            </Label>
            <Badge variant="secondary" className="ml-2">
              共 {total} 张
            </Badge>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto py-3">
          {query.isPending ? (
            <div className="flex items-center justify-center gap-2 py-12 text-sm text-muted-foreground">
              <Spinner />
              加载 VLM 识别明细…
            </div>
          ) : items.length === 0 ? (
            <div className="py-12 text-center text-sm text-muted-foreground">
              没有符合条件的识别记录
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
              {items.map((item: CICDRoundVLMItem) => (
                <div
                  key={item.id}
                  className="rounded-lg border bg-card overflow-hidden flex flex-col"
                >
                  <div className="relative aspect-4/3 bg-muted/40 overflow-hidden">
                    <img
                      src={item.thumbnail_url}
                      alt={item.file_name}
                      loading="lazy"
                      className="size-full object-contain"
                    />
                    <div className="absolute left-2 top-2 flex gap-1">
                      <Badge variant="secondary" className="text-[10px] backdrop-blur-xs">
                        {item.source_bucket || "target"}
                      </Badge>
                      {item.accepted_count > 0 ? (
                        <Badge className="gap-0.5 bg-emerald-600 text-[10px] text-white">
                          <CheckCircle2 className="size-2.5" />
                          入训 {item.accepted_count} 框
                        </Badge>
                      ) : (
                        <Badge variant="destructive" className="gap-0.5 text-[10px]">
                          <XCircle className="size-2.5" />
                          已过滤 {item.rejected_count} 框
                        </Badge>
                      )}
                    </div>
                  </div>

                  <div className="p-2.5 space-y-1.5 text-xs flex-1">
                    <div
                      className="truncate font-mono text-[11px] font-medium"
                      title={item.rel_path}
                    >
                      {item.file_name}
                    </div>
                    {item.classified_boxes.map((b, idx) => (
                      <div
                        key={idx}
                        className="rounded border bg-muted/30 px-2 py-1 space-y-0.5"
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="font-mono font-semibold">
                            {b.rejected ? (
                              <span className="line-through text-muted-foreground">
                                {b.label || "已剔除"}
                              </span>
                            ) : (
                              <span className="text-emerald-700 dark:text-emerald-400">
                                {b.label}
                              </span>
                            )}
                          </span>
                          <span className="text-[10px] text-muted-foreground">
                            置信{" "}
                            {(
                              (b.vlm ? b.vlm.confidence : b.score) * 100
                            ).toFixed(0)}
                            %
                          </span>
                        </div>
                        {b.vlm?.reason && (
                          <p className="text-[11px] leading-snug text-muted-foreground line-clamp-2">
                            {b.vlm.reason}
                          </p>
                        )}
                      </div>
                    ))}
                    {item.error && (
                      <p className="text-[11px] text-rose-600">{item.error}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {totalPages > 1 && (
          <div className="flex items-center justify-between border-t pt-3 text-xs">
            <span className="text-muted-foreground">
              第 {page + 1} / {totalPages} 页
            </span>
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={page <= 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
              >
                上一页
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={page + 1 >= totalPages}
                onClick={() => setPage((p) => p + 1)}
              >
                下一页
              </Button>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}
