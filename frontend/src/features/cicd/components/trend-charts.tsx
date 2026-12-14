import { TrendingDown, TrendingUp } from "lucide-react"

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"

import type { CICDTrendPoint } from "../types"

type SeriesDef = {
  key: string
  label: string
  color: string
  dashed?: boolean
  getValue: (pt: CICDTrendPoint) => number | null | undefined
  formatValue: (v: number) => string
}

function MiniLineChart({
  points,
  series,
  yFormat,
  fixedMax,
  minMax,
}: {
  points: CICDTrendPoint[]
  series: SeriesDef[]
  yFormat: (v: number) => string
  fixedMax?: number
  minMax?: number
}) {
  const validValues: number[] = []
  for (const pt of points) {
    for (const s of series) {
      const v = s.getValue(pt)
      if (typeof v === "number" && Number.isFinite(v)) {
        validValues.push(v)
      }
    }
  }

  if (points.length === 0 || validValues.length === 0) {
    return (
      <div className="flex h-44 items-center justify-center rounded-lg border border-dashed text-xs text-muted-foreground">
        尚无多轮统计数据，启动第一轮后自动绘制趋势曲线
      </div>
    )
  }

  const width = 460
  const height = 185
  const padL = 44
  const padR = 18
  const padT = 16
  const padB = 30
  const plotW = width - padL - padR
  const plotH = height - padT - padB

  const rawMax = Math.max(...validValues, 0.001)
  const scaledMax =
    fixedMax !== undefined ? Math.max(fixedMax, rawMax) : rawMax * 1.15
  const yMax = minMax !== undefined ? Math.max(minMax, scaledMax) : scaledMax
  const yMin = 0

  const xOf = (idx: number) =>
    points.length === 1
      ? padL + plotW / 2
      : padL + (idx / (points.length - 1)) * plotW
  const yOf = (val: number) =>
    padT + plotH - ((val - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin))

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
        {series.map((s) => (
          <span key={s.key} className="flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: s.color }}
            />
            <span className="text-muted-foreground">{s.label}</span>
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-48 overflow-visible select-none"
      >
        {yTicks.map((val, idx) => {
          const y = yOf(val)
          return (
            <g key={idx}>
              <line
                x1={padL}
                x2={width - padR}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-border"
                strokeDasharray={idx === 0 ? undefined : "3 3"}
                strokeWidth={1}
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-muted-foreground text-[10px]"
              >
                {yFormat(val)}
              </text>
            </g>
          )
        })}

        {points.map((pt, idx) => (
          <text
            key={pt.round_no}
            x={xOf(idx)}
            y={height - 8}
            textAnchor="middle"
            className="fill-muted-foreground text-[10px]"
          >
            {pt.label}
          </text>
        ))}

        {series.map((s) => {
          const coords = points
            .map((pt, idx) => {
              const v = s.getValue(pt)
              if (typeof v !== "number" || !Number.isFinite(v)) return null
              return { x: xOf(idx), y: yOf(v), v, label: pt.label }
            })
            .filter((c): c is NonNullable<typeof c> => c !== null)

          if (coords.length === 0) return null
          const d = coords
            .map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
            .join(" ")

          return (
            <g key={s.key}>
              {coords.length > 1 && (
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={2}
                  strokeDasharray={s.dashed ? "5 4" : undefined}
                />
              )}
              {coords.map((c, i) => (
                <g key={i}>
                  <circle
                    cx={c.x}
                    cy={c.y}
                    r={3.5}
                    fill={s.color}
                    stroke="var(--background)"
                    strokeWidth={1.5}
                  >
                    <title>{`${c.label} · ${s.label}: ${s.formatValue(c.v)}`}</title>
                  </circle>
                  <text
                    x={c.x}
                    y={c.y - 7}
                    textAnchor="middle"
                    className="fill-foreground text-[9px] font-medium"
                  >
                    {s.formatValue(c.v)}
                  </text>
                </g>
              ))}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export function CICDTrendCharts({
  trend,
  hasGoldenEval,
}: {
  trend: CICDTrendPoint[]
  hasGoldenEval: boolean
}) {
  const triagePoints = trend.filter((t) => t.round_no > 0)
  const metricSeries: SeriesDef[] = hasGoldenEval
    ? [
        {
          key: "eval_map50",
          label: "固定集 mAP50",
          color: "#10b981",
          getValue: (p) => p.eval_map50,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
        {
          key: "eval_f1",
          label: "固定集 F1",
          color: "#3b82f6",
          getValue: (p) => p.eval_f1,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
        {
          key: "overkill",
          label: "过杀率",
          color: "#f59e0b",
          dashed: true,
          getValue: (p) => p.overkill_rate,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
        {
          key: "escape",
          label: "漏杀率",
          color: "#ef4444",
          dashed: true,
          getValue: (p) => p.escape_rate,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
      ]
    : [
        {
          key: "train_map50",
          label: "训练 Val mAP50",
          color: "#10b981",
          getValue: (p) => p.train_map50,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
        {
          key: "train_map50_95",
          label: "训练 Val mAP50-95",
          color: "#3b82f6",
          getValue: (p) => p.train_map50_95,
          formatValue: (v) => `${(v * 100).toFixed(1)}%`,
        },
      ]

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <TrendingDown className="size-4 text-rose-500" />
            漏检挖掘收敛趋势
          </CardTitle>
          <CardDescription>
            追踪每轮全量复跑 AI 流水线后 P0 漏检图、P1 存疑图与 VLM 确认入训框变化
          </CardDescription>
        </CardHeader>
        <CardContent>
          <MiniLineChart
            points={triagePoints}
            minMax={4}
            yFormat={(v) => String(Math.round(v))}
            series={[
              {
                key: "p0",
                label: "P0 漏检图",
                color: "#ef4444",
                getValue: (p) => p.p0_leak,
                formatValue: (v) => String(Math.round(v)),
              },
              {
                key: "p1",
                label: "P1 存疑图",
                color: "#f59e0b",
                dashed: true,
                getValue: (p) => p.p1_suspect,
                formatValue: (v) => String(Math.round(v)),
              },
              {
                key: "vlm_acc",
                label: "VLM 确认入训框",
                color: "#8b5cf6",
                getValue: (p) => p.vlm_accepted_boxes,
                formatValue: (v) => String(Math.round(v)),
              },
            ]}
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <TrendingUp className="size-4 text-emerald-500" />
            模型质量演进趋势
          </CardTitle>
          <CardDescription>
            {hasGoldenEval
              ? "基于同一固定评估集对比基线 M0 与各轮产出模型的 mAP、F1 及过杀/漏杀率"
              : "各轮 YOLO 自动训练最佳验证指标（mAP50 / mAP50-95）变化趋势"}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <MiniLineChart
            points={trend}
            fixedMax={1}
            yFormat={(v) => `${Math.round(v * 100)}%`}
            series={metricSeries}
          />
        </CardContent>
      </Card>
    </div>
  )
}
