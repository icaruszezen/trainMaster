import { getNodeAccent, getNodeSpec } from "@/features/pipelines/catalog"
import type { NodeSpec, PipelineGraph } from "@/features/pipelines/types"
import { cn } from "@/lib/utils"

type Props = {
  graph: PipelineGraph
  catalog?: NodeSpec[]
  className?: string
}

const NODE_W = 128
const NODE_H = 34

/**
 * Compact vector preview of a pipeline DAG rendered inside template library cards.
 */
export function MiniTopology({ graph, catalog, className }: Props) {
  const nodes = graph.nodes ?? []
  const edges = graph.edges ?? []

  if (nodes.length === 0) {
    return (
      <div
        className={cn(
          "flex h-28 items-center justify-center rounded-lg border border-dashed bg-muted/30 text-xs text-muted-foreground",
          className
        )}
      >
        空白画布（尚无节点）
      </div>
    )
  }

  // Normalize coordinates into compact viewBox, gently expanding scale if a compact
  // legacy graph would otherwise cause mini-node boxes to overlap.
  const xs = nodes.map((n) => n.position.x)
  const ys = nodes.map((n) => n.position.y)
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)

  let scaleX = maxX > minX ? 0.48 : 1
  let scaleY = maxY > minY ? 0.46 : 1
  if (nodes.length > 1) {
    let minSameBandDx = Infinity
    let minSameColDy = Infinity
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = Math.abs(nodes[i].position.x - nodes[j].position.x)
        const dy = Math.abs(nodes[i].position.y - nodes[j].position.y)
        if (dx > 1 && dy < 160 && dx < minSameBandDx) {
          minSameBandDx = dx
        }
        if (dy > 1 && dx < 260 && dy < minSameColDy) {
          minSameColDy = dy
        }
      }
    }
    if (minSameBandDx < Infinity && minSameBandDx * scaleX < NODE_W + 24) {
      scaleX = Math.min(0.85, (NODE_W + 24) / minSameBandDx)
    }
    if (minSameColDy < Infinity && minSameColDy * scaleY < NODE_H + 14) {
      scaleY = Math.min(0.85, (NODE_H + 14) / minSameColDy)
    }
  }

  const mapped = new Map<string, { x: number; y: number }>()
  for (const n of nodes) {
    mapped.set(n.id, {
      x: (n.position.x - minX) * scaleX + 18,
      y: (n.position.y - minY) * scaleY + 18,
    })
  }

  let vbMaxX = 240
  let vbMaxY = 86
  for (const p of mapped.values()) {
    vbMaxX = Math.max(vbMaxX, p.x + NODE_W + 18)
    vbMaxY = Math.max(vbMaxY, p.y + NODE_H + 18)
  }

  return (
    <div
      className={cn(
        "relative h-32 w-full overflow-hidden rounded-lg border bg-muted/25",
        className
      )}
      style={{
        backgroundImage:
          "radial-gradient(circle, color-mix(in oklch, var(--foreground) 11%, transparent) 1px, transparent 1px)",
        backgroundSize: "14px 14px",
      }}
    >
      <svg
        viewBox={`0 0 ${vbMaxX} ${vbMaxY}`}
        preserveAspectRatio="xMidYMid meet"
        className="h-full w-full"
      >
        {/* Edges */}
        {edges.map((e) => {
          const s = mapped.get(e.source)
          const t = mapped.get(e.target)
          if (!s || !t) return null
          const srcNode = nodes.find((n) => n.id === e.source)
          const x1 = s.x + NODE_W
          const y1 =
            srcNode?.type === "if_else"
              ? s.y + (e.source_handle === "false" ? NODE_H * 0.72 : NODE_H * 0.32)
              : s.y + NODE_H / 2
          const x2 = t.x
          const y2 = t.y + NODE_H / 2
          const dx = Math.max(24, Math.abs(x2 - x1) * 0.45)
          const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`
          const strokeColor =
            srcNode?.type === "if_else"
              ? e.source_handle === "false"
                ? "#f43f5e"
                : "#10b981"
              : "#94a3b8"
          return (
            <path
              key={e.id}
              d={d}
              fill="none"
              stroke={strokeColor}
              strokeWidth={2}
              strokeLinecap="round"
              opacity={0.75}
            />
          )
        })}

        {/* Nodes */}
        {nodes.map((n) => {
          const p = mapped.get(n.id)
          if (!p) return null
          const spec = getNodeSpec(n.type, catalog)
          const accent = getNodeAccent(n.type, catalog)
          const rawLabel = n.title || spec.short_name
          const label =
            rawLabel.length > 9 ? `${rawLabel.slice(0, 8)}…` : rawLabel
          return (
            <g key={n.id} transform={`translate(${p.x}, ${p.y})`}>
              <rect
                width={NODE_W}
                height={NODE_H}
                rx={8}
                fill="var(--card)"
                stroke={accent.miniStroke}
                strokeWidth={1.5}
              />
              <rect
                x={0}
                y={0}
                width={7}
                height={NODE_H}
                rx={3}
                fill={accent.miniFill}
              />
              <text
                x={14}
                y={21}
                fontSize={10.5}
                fontWeight={600}
                fill="var(--foreground)"
              >
                {label}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
