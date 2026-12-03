import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Cloud,
  ExternalLink,
  HelpCircle,
  XCircle,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import {
  prelabelArtifactUrl,
  type PrelabelJobImage,
  type VLMBoxRecord,
} from "@/features/prelabel/api"
import { cn } from "@/lib/utils"

type Props = {
  jobId: number
  image: PrelabelJobImage | null
  open: boolean
  onOpenChange: (open: boolean) => void
}

function buildFallbackRecords(image: PrelabelJobImage): VLMBoxRecord[] {
  if (image.vlm_records && image.vlm_records.length > 0) {
    return image.vlm_records
  }
  return image.boxes
    .map((b, idx): VLMBoxRecord | null => {
      if (!b.vlm) return null
      const status =
        b.review_status ||
        b.vlm.review_status ||
        (b.rejected ? "vlm_dropped" : "vlm_labeled")
      return {
        box_id: idx + 1,
        bbox: [b.x1, b.y1, Math.max(0, b.x2 - b.x1), Math.max(0, b.y2 - b.y1)],
        is_defect: b.vlm.is_defect,
        status,
        type: b.vlm.type || b.label,
        confidence: b.vlm.confidence,
        reason: b.vlm.reason,
        pose: b.vlm.pose,
        complete: b.vlm.complete,
        panel: b.vlm.panel,
        used_cloud: b.vlm.used_cloud,
        votes: b.vlm.votes,
      }
    })
    .filter((r): r is VLMBoxRecord => r !== null)
}

export function VLMAuditDialog({ jobId, image, open, onOpenChange }: Props) {
  const records = image ? buildFallbackRecords(image) : []
  const flags = image?.image_flags ?? []

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[92vh] overflow-y-auto sm:max-w-5xl">
        {image && (
          <>
            <DialogHeader>
              <DialogTitle className="flex flex-wrap items-center gap-2 text-base">
                <Bot className="size-4 text-violet-600" />
                <span>逐框 VLM 审核详情 · {image.file_name}</span>
                <Badge variant="secondary" className="text-[11px]">
                  共 {records.length} 个候选框记录
                </Badge>
              </DialogTitle>
              <DialogDescription className="text-xs">
                展示每个候选框的严格三图对比图（IMAGE 1 正常 OK 参考图 · IMAGE 2 含框待检整图 · IMAGE 3 精确原框零外扩特写）、完整判定理由及原始提示词与模型回复。
              </DialogDescription>
            </DialogHeader>

            <div className="grid gap-4">
              {/* 醒目红色图级提醒 */}
              {flags.length > 0 && (
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
                  <AlertTriangle className="size-4 shrink-0 text-red-600 dark:text-red-400" />
                  <span className="font-semibold">位置/完整性红字提醒（绝不写入缺陷标签）：</span>
                  {flags.map((f, i) => (
                    <Badge
                      key={i}
                      variant="destructive"
                      className="bg-red-600 text-[11px] text-white hover:bg-red-600"
                    >
                      {f.text}
                    </Badge>
                  ))}
                </div>
              )}

              {records.length === 0 ? (
                <div className="rounded-lg border border-dashed py-10 text-center text-xs text-muted-foreground">
                  当前图片暂无逐框 VLM 审核轨迹记录。
                </div>
              ) : (
                <div className="grid gap-4">
                  {records.map((rec, idx) => {
                    const isDropped = rec.status === "vlm_dropped" || (!rec.is_defect && rec.status !== "needs_review")
                    const isNeedsReview = rec.status === "needs_review"
                    const panelUrl = rec.panel
                      ? prelabelArtifactUrl(jobId, "review_panels", rec.panel)
                      : null

                    return (
                      <div
                        key={`${rec.box_id}-${idx}`}
                        className={cn(
                          "grid gap-3 rounded-lg border p-3.5 text-xs",
                          isNeedsReview
                            ? "border-amber-500/40 bg-amber-500/5"
                            : isDropped
                              ? "border-rose-500/30 bg-rose-500/5"
                              : "border-emerald-500/30 bg-emerald-500/5"
                        )}
                      >
                        {/* 框头状态栏 */}
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant="outline" className="font-mono text-[11px]">
                              #{rec.box_id || idx + 1}
                            </Badge>
                            {isNeedsReview ? (
                              <Badge className="gap-1 bg-amber-600 text-white hover:bg-amber-600">
                                <HelpCircle className="size-3" />
                                待人工复核 · {rec.type || "未分类"}
                              </Badge>
                            ) : isDropped ? (
                              <Badge variant="destructive" className="gap-1">
                                <XCircle className="size-3" />
                                VLM 丢弃（非真缺陷）
                              </Badge>
                            ) : (
                              <Badge className="gap-1 bg-emerald-600 text-white hover:bg-emerald-600">
                                <CheckCircle2 className="size-3" />
                                保留 · {rec.type || "未分类"}
                              </Badge>
                            )}
                            <span className="font-mono text-[11px] text-muted-foreground">
                              bbox: [{rec.bbox.map((v) => Math.round(v)).join(", ")}]
                            </span>
                            <span className="text-muted-foreground tabular-nums">
                              置信度 {(rec.confidence * 100).toFixed(0)}%
                            </span>
                            {rec.used_cloud && (
                              <Badge
                                variant="outline"
                                className="gap-1 border-sky-500/40 bg-sky-500/10 text-[10px] text-sky-700 dark:text-sky-300"
                              >
                                <Cloud className="size-3" />
                                云端复核兜底
                              </Badge>
                            )}
                          </div>
                          {rec.ok_ref_file && (
                            <span className="text-[11px] text-muted-foreground">
                              对照 OK：{rec.ok_ref_file}
                            </span>
                          )}
                        </div>

                        {/* 三图独立审核对照拼板（仅供人工复核查看） */}
                        {panelUrl && (
                          <div className="grid gap-1">
                            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                              <span>
                                严格三图对比板（模型推理时 3 图独立发送，IMAGE 3 严格原框零外扩）
                              </span>
                              <a
                                href={panelUrl}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1 text-primary hover:underline"
                              >
                                新窗口查看原图
                                <ExternalLink className="size-3" />
                              </a>
                            </div>
                            <div className="overflow-hidden rounded-md border bg-zinc-950">
                              <img
                                src={panelUrl}
                                alt={`候选框 #${rec.box_id} 三图审核对照板`}
                                loading="lazy"
                                className="max-h-72 w-full object-contain"
                              />
                            </div>
                          </div>
                        )}

                        {/* 判定理由 + 位置/完整性明细 */}
                        <div className="grid gap-1.5 rounded-md border bg-background/80 p-2.5">
                          <div>
                            <strong className="text-foreground">判定理由：</strong>
                            <span className="text-muted-foreground">
                              {rec.reason || "—"}
                            </span>
                          </div>
                          {rec.error && (
                            <div className="text-amber-700 dark:text-amber-300">
                              <strong>调用/解析告警：</strong>
                              {rec.error}
                            </div>
                          )}
                          {(rec.pose || rec.complete) && (
                            <div className="flex flex-wrap gap-3 text-[11px] text-muted-foreground">
                              {rec.pose && (
                                <span>
                                  位置姿态：偏移 <code>{rec.pose.offset}</code>
                                  {rec.pose.rotation_deg
                                    ? ` · 旋转 ${rec.pose.rotation_deg}°`
                                    : ""}
                                  {rec.pose.shift && rec.pose.shift !== "无"
                                    ? ` · ${rec.pose.shift}`
                                    : ""}
                                </span>
                              )}
                              {rec.complete && (
                                <span>
                                  物品完整性：
                                  <strong
                                    className={
                                      rec.complete.complete
                                        ? "text-emerald-600 dark:text-emerald-400"
                                        : "text-red-600 dark:text-red-400"
                                    }
                                  >
                                    {rec.complete.complete ? "完整" : "残缺"}
                                  </strong>
                                  {rec.complete.missing_part
                                    ? `（${rec.complete.missing_part}）`
                                    : ""}
                                </span>
                              )}
                            </div>
                          )}
                        </div>

                        {/* 可折叠：System Prompt / User Prompt / 原始回复 */}
                        {(() => {
                          const sysPrompt = rec._sys || rec.system_prompt || ""
                          const usrPrompt = rec._usr || rec.user_prompt || ""
                          const rawReply = rec._text || rec.raw_reply || ""
                          if (!sysPrompt && !usrPrompt && !rawReply) return null
                          return (
                            <details className="rounded-md border bg-muted/30 px-2.5 py-1.5">
                              <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                                展开 Prompt 与 VLM 原始回复（审计溯源）
                              </summary>
                              <div className="mt-2 grid gap-2">
                                {sysPrompt && (
                                  <div>
                                    <div className="mb-0.5 text-[11px] font-medium text-muted-foreground">
                                      System Prompt（固定不可改）
                                    </div>
                                    <pre className="max-h-36 overflow-auto whitespace-pre-wrap rounded bg-background p-2 font-mono text-[11px]">
                                      {sysPrompt}
                                    </pre>
                                  </div>
                                )}
                                {usrPrompt && (
                                  <div>
                                    <div className="mb-0.5 text-[11px] font-medium text-muted-foreground">
                                      User Prompt
                                    </div>
                                    <pre className="max-h-28 overflow-auto whitespace-pre-wrap rounded bg-background p-2 font-mono text-[11px]">
                                      {usrPrompt}
                                    </pre>
                                  </div>
                                )}
                                {rawReply && (
                                  <div>
                                    <div className="mb-0.5 text-[11px] font-medium text-muted-foreground">
                                      VLM Raw Reply
                                    </div>
                                    <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-background p-2 font-mono text-[11px]">
                                      {rawReply}
                                    </pre>
                                  </div>
                                )}
                              </div>
                            </details>
                          )
                        })()}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
