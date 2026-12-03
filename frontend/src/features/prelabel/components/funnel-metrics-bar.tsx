import {
  AlertTriangle,
  CheckCircle2,
  Filter,
  Flame,
  Gauge,
  Layers,
  ShieldAlert,
  Sparkles,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import type {
  CalibrationInfo,
  DataCheckSummary,
  FunnelMetrics,
} from "@/features/prelabel/api"
import { formatNumber } from "@/lib/format"

type Props = {
  dataCheck?: DataCheckSummary | null
  calibration?: CalibrationInfo | null
  funnel?: FunnelMetrics | null
}

function fmtPct(rate: number): string {
  if (!Number.isFinite(rate)) return "0%"
  return `${(rate * 100).toFixed(1)}%`
}

function fmtFloat(val: number, digits = 3): string {
  if (!Number.isFinite(val)) return "—"
  return val.toFixed(digits)
}

export function FunnelMetricsBar({ dataCheck, calibration, funnel }: Props) {
  const hasDataCheck = Boolean(
    dataCheck &&
      (dataCheck.ok_total > 0 ||
        dataCheck.ng_total > 0 ||
        (dataCheck.warnings && dataCheck.warnings.length > 0))
  )
  const hasCalibration = Boolean(calibration && calibration.ok_count > 0)
  const hasFunnel = Boolean(funnel && (funnel.ng_total > 0 || funnel.ok_total > 0))

  if (!hasDataCheck && !hasCalibration && !hasFunnel) {
    return null
  }

  return (
    <div className="grid gap-3">
      {/* Stage ① 数据质检与去重告警 */}
      {hasDataCheck && dataCheck?.warnings && dataCheck.warnings.length > 0 && (
        <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-900 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <div className="grid gap-1">
            <div className="font-medium">
              Stage ① 数据质检提醒（OK 原图 {formatNumber(dataCheck.ok_total)} 张 · SHA-256 去重后{" "}
              {formatNumber(dataCheck.ok_unique)} 张
              {dataCheck.ok_duplicates_removed > 0
                ? `，已自动剔除 ${formatNumber(dataCheck.ok_duplicates_removed)} 张重复 OK`
                : ""}
              ）
            </div>
            <ul className="list-disc space-y-0.5 pl-4">
              {dataCheck.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* Stage ⑦ 全链路漏斗指标条 */}
      {hasFunnel && funnel && (
        <Card>
          <CardHeader className="pb-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="flex items-center gap-2 text-sm font-medium">
                <Filter className="size-4 text-primary" />
                工业缺陷预标注漏斗指标
              </CardTitle>
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                {dataCheck && dataCheck.ok_duplicates_removed > 0 && (
                  <Badge variant="outline" className="text-[10px]">
                    OK 去重 -{formatNumber(dataCheck.ok_duplicates_removed)}
                  </Badge>
                )}
                {funnel.ok_recheck_fp_images > 0 && (
                  <Badge
                    variant="outline"
                    className="border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-700 dark:text-amber-300"
                  >
                    OK 回检误报 {formatNumber(funnel.ok_recheck_fp_images)} 图 /{" "}
                    {formatNumber(funnel.ok_recheck_fp_boxes)} 框
                  </Badge>
                )}
                {funnel.flagged_images > 0 && (() => {
                  const detailParts: string[] = []
                  if (funnel.tilt_images > 0) detailParts.push(`倾斜 ${funnel.tilt_images}`)
                  if (funnel.incomplete_images > 0) detailParts.push(`残缺 ${funnel.incomplete_images}`)
                  return (
                    <Badge
                      variant="destructive"
                      className="gap-1 px-1.5 py-0 text-[10px]"
                    >
                      <ShieldAlert className="size-3" />
                      位置/残缺异常提醒 {formatNumber(funnel.flagged_images)} 图
                      {detailParts.length > 0 ? `（${detailParts.join(" · ")}）` : ""}
                    </Badge>
                  )
                })()}
              </div>
            </div>
          </CardHeader>
          <CardContent className="grid gap-3">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border bg-muted/20 p-2.5">
                <div className="text-[11px] text-muted-foreground">① 待检 NG / OK 库</div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums">
                    {formatNumber(funnel.ng_total)}
                  </span>
                  <span className="text-[11px] text-emerald-600 dark:text-emerald-400">
                    / {formatNumber(funnel.ok_unique || funnel.ok_total)} OK
                  </span>
                </div>
              </div>

              <div className="rounded-lg border bg-muted/20 p-2.5">
                <div className="flex items-center gap-1 text-[11px] text-muted-foreground">
                  <Flame className="size-3 text-orange-500" />
                  ② 异常检出图
                </div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums text-orange-600 dark:text-orange-400">
                    {formatNumber(funnel.detected_images)}
                  </span>
                  <span className="text-[11px] text-muted-foreground tabular-nums">
                    检出率 {fmtPct(funnel.detection_rate)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border bg-muted/20 p-2.5">
                <div className="text-[11px] text-muted-foreground">③ 精修候选框</div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums">
                    {formatNumber(funnel.candidate_boxes)}
                  </span>
                  <span className="text-[11px] text-muted-foreground tabular-nums">
                    图均 {funnel.avg_boxes_per_image.toFixed(2)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2.5">
                <div className="flex items-center gap-1 text-[11px] text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="size-3" />
                  ④ VLM 保留有效框
                </div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums text-emerald-700 dark:text-emerald-300">
                    {formatNumber(funnel.vlm_kept_boxes)}
                  </span>
                  <span className="text-[11px] text-muted-foreground tabular-nums">
                    通过率 {fmtPct(funnel.vlm_pass_rate)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border bg-muted/20 p-2.5">
                <div className="flex items-center gap-1 text-[11px] text-muted-foreground">
                  <Sparkles className="size-3 text-violet-500" />
                  ⑤ 剔除 / 待复核
                </div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums text-rose-600 dark:text-rose-400">
                    {formatNumber(funnel.vlm_dropped_boxes)}
                  </span>
                  <span className="text-[11px] text-amber-600 dark:text-amber-400 tabular-nums">
                    / 待人工 {formatNumber(funnel.needs_review_boxes)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border bg-muted/20 p-2.5">
                <div className="flex items-center gap-1 text-[11px] text-muted-foreground">
                  <Layers className="size-3 text-cyan-600" />
                  ⑥ 像素 Mask / 有框图
                </div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-semibold tabular-nums text-cyan-600 dark:text-cyan-400">
                    {formatNumber(funnel.masks_generated)}
                  </span>
                  <span className="text-[11px] text-muted-foreground tabular-nums">
                    / {formatNumber(funnel.images_with_labels)} 图
                  </span>
                </div>
              </div>
            </div>

            {/* OK 自校准统计条 */}
            {hasCalibration && calibration && (
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 rounded-md border bg-muted/30 px-3 py-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                  <Gauge className="size-3.5 text-primary" />
                  OK 自校准（{calibration.method || calibration.mode || "p99"}）
                </span>
                <span className="text-muted-foreground tabular-nums">
                  有效 OK：{formatNumber(calibration.ok_count)} 张
                </span>
                <span className="text-muted-foreground tabular-nums">
                  P50 / P95 / P99：
                  <strong className="text-foreground">
                    {fmtFloat(calibration.ok_peak_p50 ?? calibration.ok_p50 ?? Number.NaN)} /{" "}
                    {fmtFloat(calibration.ok_peak_p95 ?? calibration.ok_p95 ?? Number.NaN)} /{" "}
                    {fmtFloat(calibration.ok_peak_p99 ?? calibration.ok_p99 ?? Number.NaN)}
                  </strong>
                </span>
                <span className="text-muted-foreground tabular-nums">
                  生效阈值：
                  <strong className="text-orange-600 dark:text-orange-400">
                    {fmtFloat(calibration.effective_threshold)}
                  </strong>
                  （基准 {fmtFloat(calibration.threshold)} ×{" "}
                  {(calibration.multiplier || 1).toFixed(2)}×）
                </span>
                <span className="text-muted-foreground tabular-nums">
                  OK 回检误报：
                  <strong
                    className={
                      calibration.ok_recheck_fp_images > 0
                        ? "text-amber-600 dark:text-amber-400"
                        : "text-emerald-600 dark:text-emerald-400"
                    }
                  >
                    {formatNumber(calibration.ok_recheck_fp_images)} 图 /{" "}
                    {formatNumber(calibration.ok_recheck_fp_boxes)} 框
                  </strong>
                </span>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
