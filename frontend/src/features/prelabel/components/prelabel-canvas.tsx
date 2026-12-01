import { useRef, useState } from "react"

import type { PrelabelBox } from "@/features/prelabel/api"
import {
  AnomalyScoreBadge,
  DEFAULT_HEATMAP_OPACITY,
  HeatmapLegendBar,
  type HeatmapViewMode,
} from "@/features/prelabel/components/heatmap-controls"
import { cn } from "@/lib/utils"

type Props = {
  imageUrl: string
  width?: number | null
  height?: number | null
  boxes: PrelabelBox[]
  points?: [number, number][]
  showRejected?: boolean
  heatmapUrl?: string | null
  /** 兼容旧开关：仅在未提供 heatmapMode 时生效。 */
  showHeatmap?: boolean
  /** 热力图显示模式：原图 / 叠加 / 纯热力图 / 左右并排对比。 */
  heatmapMode?: HeatmapViewMode
  /** 叠加模式下的热力图不透明度（0–1），默认 0.55。 */
  heatmapOpacity?: number
  /** 异常检测模型输出的最高异常分（可选展示在色标和分屏标题中）。 */
  maxScore?: number | null
  /** 产生热力图的模型标识（如 dinov2 / anomalib）。 */
  heatmapModel?: string
  /** 是否在热力图可见时在画布下方附带色标图例。 */
  showHeatmapLegend?: boolean
  maskOverlayUrl?: string | null
  showMaskOverlay?: boolean
  /** 允许交互式画框（单图试跑 SAM 3 / VLM 时用）。 */
  drawable?: boolean
  onAddBox?: (box: PrelabelBox) => void
  className?: string
}

const BOX_COLORS = [
  "#10b981",
  "#3b82f6",
  "#f59e0b",
  "#8b5cf6",
  "#ec4899",
  "#06b6d4",
]

function colorForLabel(label: string) {
  let hash = 0
  for (let i = 0; i < label.length; i++) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0
  }
  return BOX_COLORS[Math.abs(hash) % BOX_COLORS.length]
}

function BoxesSvgOverlay({
  imgW,
  imgH,
  boxes,
  points,
  draft,
  drawable,
  onPointerDown,
  onPointerMove,
  onPointerUp,
}: {
  imgW: number
  imgH: number
  boxes: PrelabelBox[]
  points: [number, number][]
  draft: { x1: number; y1: number; x2: number; y2: number } | null
  drawable: boolean
  onPointerDown?: (e: React.PointerEvent<SVGSVGElement>) => void
  onPointerMove?: (e: React.PointerEvent<SVGSVGElement>) => void
  onPointerUp?: () => void
}) {
  return (
    <svg
      viewBox={`0 0 ${imgW} ${imgH}`}
      preserveAspectRatio="none"
      className={cn(
        "absolute inset-0 h-full w-full",
        drawable ? "cursor-crosshair" : "pointer-events-none"
      )}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
    >
      {boxes.map((b, i) => {
        const stroke = b.rejected ? "#ef4444" : colorForLabel(b.label || "defect")
        const sw = Math.max(2, Math.round(Math.max(imgW, imgH) / 320))
        const fs = Math.max(12, Math.round(Math.max(imgW, imgH) / 48))
        const labelText = `${b.rejected ? "✕ " : ""}${b.label || "defect"}${
          b.score ? ` ${(b.score * 100).toFixed(0)}%` : ""
        }`
        const rectW = Math.max(1, b.x2 - b.x1)
        const rectH = Math.max(1, b.y2 - b.y1)
        const tagY = b.y1 > fs + 8 ? b.y1 - fs - 6 : b.y1 + 2
        return (
          <g key={i}>
            <rect
              x={b.x1}
              y={b.y1}
              width={rectW}
              height={rectH}
              fill={b.rejected ? "rgba(239,68,68,0.08)" : "rgba(16,185,129,0.10)"}
              stroke={stroke}
              strokeWidth={sw}
              strokeDasharray={b.rejected ? `${sw * 3} ${sw * 2}` : undefined}
            />
            <rect
              x={b.x1}
              y={tagY}
              width={Math.max(60, labelText.length * fs * 0.65 + 10)}
              height={fs + 6}
              fill={stroke}
              rx={3}
            />
            <text
              x={b.x1 + 5}
              y={tagY + fs}
              fill="#ffffff"
              fontSize={fs}
              fontWeight={600}
            >
              {labelText}
            </text>
          </g>
        )
      })}
      {points.map(([px, py], i) => (
        <circle
          key={`pt-${i}`}
          cx={px}
          cy={py}
          r={Math.max(5, Math.round(Math.max(imgW, imgH) / 140))}
          fill="#f59e0b"
          stroke="#ffffff"
          strokeWidth={2}
        />
      ))}
      {draft && (
        <rect
          x={Math.min(draft.x1, draft.x2)}
          y={Math.min(draft.y1, draft.y2)}
          width={Math.abs(draft.x2 - draft.x1)}
          height={Math.abs(draft.y2 - draft.y1)}
          fill="rgba(59,130,246,0.18)"
          stroke="#3b82f6"
          strokeWidth={Math.max(2, Math.round(Math.max(imgW, imgH) / 320))}
          strokeDasharray="6 4"
        />
      )}
    </svg>
  )
}

export function PrelabelCanvas({
  imageUrl,
  width,
  height,
  boxes,
  points = [],
  showRejected = true,
  heatmapUrl,
  showHeatmap = false,
  heatmapMode,
  heatmapOpacity = DEFAULT_HEATMAP_OPACITY,
  maxScore,
  heatmapModel,
  showHeatmapLegend = false,
  maskOverlayUrl,
  showMaskOverlay = false,
  drawable = false,
  onAddBox,
  className,
}: Props) {
  const [natural, setNatural] = useState<{ w: number; h: number }>({
    w: width || 640,
    h: height || 480,
  })
  const [draft, setDraft] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(
    null
  )
  const containerRef = useRef<HTMLDivElement>(null)

  const imgW = width || natural.w || 640
  const imgH = height || natural.h || 480

  const effectiveMode: HeatmapViewMode = heatmapUrl
    ? heatmapMode ?? (showHeatmap ? "overlay" : "original")
    : "original"
  const clampedOpacity = Math.min(1, Math.max(0, heatmapOpacity))

  const toImageCoords = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const rx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width))
    const ry = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height))
    return { x: Math.round(rx * imgW), y: Math.round(ry * imgH) }
  }

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drawable || !onAddBox) return
    e.currentTarget.setPointerCapture(e.pointerId)
    const pt = toImageCoords(e)
    setDraft({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y })
  }

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draft) return
    const pt = toImageCoords(e)
    setDraft((prev) => (prev ? { ...prev, x2: pt.x, y2: pt.y } : null))
  }

  const handlePointerUp = () => {
    if (!draft || !onAddBox) return
    const x1 = Math.min(draft.x1, draft.x2)
    const y1 = Math.min(draft.y1, draft.y2)
    const x2 = Math.max(draft.x1, draft.x2)
    const y2 = Math.max(draft.y1, draft.y2)
    setDraft(null)
    if (x2 - x1 >= 6 && y2 - y1 >= 6) {
      onAddBox({ x1, y1, x2, y2, label: "defect", score: 1.0, source_model: "manual" })
    }
  }

  const visibleBoxes = boxes.filter((b) => showRejected || !b.rejected)
  const heatmapVisible = Boolean(heatmapUrl && effectiveMode !== "original")

  if (effectiveMode === "split" && heatmapUrl) {
    return (
      <div className={cn("grid w-full gap-2.5 select-none", className)}>
        <div className="grid gap-3 md:grid-cols-2">
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between px-1 text-[11px] text-zinc-300">
              <span>原图 + 检测框</span>
              <span className="tabular-nums text-zinc-400">
                {visibleBoxes.length} 框
              </span>
            </div>
            <div className="flex items-center justify-center rounded-lg border border-zinc-800 bg-zinc-950 p-1">
              <div className="relative inline-block max-w-full overflow-hidden rounded">
                <img
                  src={imageUrl}
                  alt="原图预览"
                  className="block max-h-[420px] w-auto max-w-full object-contain"
                  draggable={false}
                  onLoad={(e) => {
                    const el = e.currentTarget
                    if (el.naturalWidth > 0 && el.naturalHeight > 0) {
                      setNatural({ w: el.naturalWidth, h: el.naturalHeight })
                    }
                  }}
                />
                {showMaskOverlay && maskOverlayUrl && (
                  <img
                    src={maskOverlayUrl}
                    alt="SAM 3 Mask"
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-65"
                  />
                )}
                <BoxesSvgOverlay
                  imgW={imgW}
                  imgH={imgH}
                  boxes={visibleBoxes}
                  points={points}
                  draft={draft}
                  drawable={drawable}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                />
              </div>
            </div>
          </div>

          <div className="grid gap-1.5">
            <div className="flex items-center justify-between px-1 text-[11px] text-zinc-300">
              <span>异常热力图（JET 色标）</span>
              {typeof maxScore === "number" && Number.isFinite(maxScore) && (
                <AnomalyScoreBadge
                  score={maxScore}
                  model={heatmapModel}
                  compact
                  surface="dark"
                />
              )}
            </div>
            <div className="flex items-center justify-center rounded-lg border border-zinc-800 bg-zinc-950 p-1">
              <div className="relative inline-block max-w-full overflow-hidden rounded">
                <img
                  src={heatmapUrl}
                  alt="异常热力图"
                  className="block max-h-[420px] w-auto max-w-full object-contain"
                  draggable={false}
                />
                <BoxesSvgOverlay
                  imgW={imgW}
                  imgH={imgH}
                  boxes={visibleBoxes}
                  points={points}
                  draft={null}
                  drawable={false}
                />
              </div>
            </div>
          </div>
        </div>
        {showHeatmapLegend && (
          <HeatmapLegendBar
            maxScore={maxScore}
            model={heatmapModel}
            surface="dark"
            showScore={false}
          />
        )}
      </div>
    )
  }

  return (
    <div className={cn("grid max-w-full justify-items-center gap-2 select-none", className)}>
      <div
        ref={containerRef}
        className="relative inline-block max-w-full overflow-hidden rounded-lg border bg-zinc-950"
      >
        <img
          src={effectiveMode === "heatmap" && heatmapUrl ? heatmapUrl : imageUrl}
          alt={effectiveMode === "heatmap" ? "异常热力图" : "预览"}
          className="block max-h-[480px] w-auto max-w-full object-contain"
          draggable={false}
          onLoad={(e) => {
            const el = e.currentTarget
            if (el.naturalWidth > 0 && el.naturalHeight > 0) {
              setNatural({ w: el.naturalWidth, h: el.naturalHeight })
            }
          }}
        />
        {effectiveMode === "overlay" && heatmapUrl && (
          <img
            src={heatmapUrl}
            alt="异常热力图叠加"
            className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            style={{ opacity: clampedOpacity }}
          />
        )}
        {showMaskOverlay && maskOverlayUrl && effectiveMode !== "heatmap" && (
          <img
            src={maskOverlayUrl}
            alt="SAM 3 Mask"
            className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-65"
          />
        )}
        <BoxesSvgOverlay
          imgW={imgW}
          imgH={imgH}
          boxes={visibleBoxes}
          points={points}
          draft={draft}
          drawable={drawable}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        />
      </div>
      {showHeatmapLegend && heatmapVisible && (
        <HeatmapLegendBar
          maxScore={maxScore}
          model={heatmapModel}
          surface="dark"
          showScore={false}
          className="w-full"
        />
      )}
    </div>
  )
}
