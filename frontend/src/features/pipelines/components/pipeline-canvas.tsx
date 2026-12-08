import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
  type PointerEvent as ReactPointerEvent,
} from "react"
import {
  AlertCircle,
  AlertTriangle,
  Cpu,
  LayoutGrid,
  Maximize2,
  Minus,
  Plus,
  Radio,
  Trash2,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  compareMultiInputKeys,
  getNodeAccent,
  getNodeIcon,
  getNodeSpec,
  PORT_TYPE_DOT_CLASSES,
  PORT_TYPE_MAP,
} from "@/features/pipelines/catalog"
import {
  CANVAS_NODE_WIDTH,
  describeEdgeDataFlows,
  estimateCanvasNodeHeight,
  isNodeInputRequired,
} from "@/features/pipelines/graph-utils"
import type {
  NodePosition,
  NodeSpec,
  PipelineEdge,
  PipelineGraph,
  PipelineNode,
  PipelineNodeType,
  ValidationResult,
} from "@/features/pipelines/types"
import { cn } from "@/lib/utils"

export { CANVAS_NODE_WIDTH }
const INPUT_ANCHOR_Y = 44
const OUTPUT_ANCHOR_Y = 44
const IF_TRUE_ANCHOR_Y = 66
const IF_FALSE_ANCHOR_Y = 100

export type CanvasViewport = {
  x: number
  y: number
  zoom: number
}

export type CanvasPanState = {
  startClientX: number
  startClientY: number
  origX: number
  origY: number
}

type Viewport = CanvasViewport

/**
 * Builds a pure React state updater for canvas panning by snapshotting target
 * coordinates eagerly, so clearing `panStateRef.current` on pointerup/cancel
 * before React flushes batched updates can never dereference null.
 */
export function createPanViewportUpdater(
  pan: CanvasPanState,
  clientX: number,
  clientY: number
): (vp: CanvasViewport) => CanvasViewport {
  const nextX = pan.origX + (clientX - pan.startClientX)
  const nextY = pan.origY + (clientY - pan.startClientY)
  return (vp) =>
    vp.x === nextX && vp.y === nextY ? vp : { ...vp, x: nextX, y: nextY }
}

/**
 * Allows canvas panning only on middle-button press or primary-button press
 * directly on the canvas background (preventing right-click from sticking).
 */
export function shouldStartCanvasPan(
  button: number,
  isCanvasBackground: boolean
): boolean {
  return button === 1 || (button === 0 && isCanvasBackground)
}

type PendingConnection = {
  sourceId: string
  sourceHandle: string
  startX: number
  startY: number
  curX: number
  curY: number
}

type Props = {
  graph: PipelineGraph
  validation: ValidationResult
  catalog?: NodeSpec[]
  selectedNodeId: string | null
  selectedEdgeId: string | null
  readOnly?: boolean
  focusRequest?: { nodeId: string; nonce: number } | null
  fitRequestNonce?: number
  onSelectNode: (nodeId: string | null) => void
  onSelectEdge: (edgeId: string | null) => void
  onMoveNode: (nodeId: string, position: NodePosition, commit: boolean) => void
  onCancelMoveNode?: () => void
  onConnectNodes: (
    sourceId: string,
    sourceHandle: string,
    targetId: string
  ) => void
  onDeleteEdge: (edgeId: string) => void
  onDeleteNode: (nodeId: string) => void
  onDropNewNode: (type: PipelineNodeType, position: NodePosition) => void
  onAutoLayout: () => void
}

function getOutputAnchor(node: PipelineNode, handle: string): NodePosition {
  if (node.type === "if_else") {
    return {
      x: node.position.x + CANVAS_NODE_WIDTH,
      y:
        node.position.y +
        (handle === "false" ? IF_FALSE_ANCHOR_Y : IF_TRUE_ANCHOR_Y),
    }
  }
  return {
    x: node.position.x + CANVAS_NODE_WIDTH,
    y: node.position.y + OUTPUT_ANCHOR_Y,
  }
}

function getInputAnchor(node: PipelineNode): NodePosition {
  return {
    x: node.position.x,
    y: node.position.y + INPUT_ANCHOR_Y,
  }
}

function bezierPath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = Math.max(64, Math.min(220, Math.abs(x2 - x1) * 0.48))
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`
}

export function PipelineCanvas({
  graph,
  validation,
  catalog,
  selectedNodeId,
  selectedEdgeId,
  readOnly = false,
  focusRequest,
  fitRequestNonce = 0,
  onSelectNode,
  onSelectEdge,
  onMoveNode,
  onCancelMoveNode,
  onConnectNodes,
  onDeleteEdge,
  onDeleteNode,
  onDropNewNode,
  onAutoLayout,
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const [viewport, setViewport] = useState<Viewport>({ x: 48, y: 56, zoom: 0.92 })
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null)
  const [hoveredTargetNodeId, setHoveredTargetNodeId] = useState<string | null>(null)
  const [pendingConn, setPendingConn] = useState<PendingConnection | null>(null)
  const [isPanning, setIsPanning] = useState(false)

  // Stable refs so global pointer listeners don't re-attach every frame.
  const viewportRef = useRef<Viewport>(viewport)
  const pendingConnRef = useRef<PendingConnection | null>(pendingConn)
  const hoveredTargetNodeIdRef = useRef<string | null>(hoveredTargetNodeId)
  const onMoveNodeRef = useRef(onMoveNode)
  const onCancelMoveNodeRef = useRef(onCancelMoveNode)
  const onConnectNodesRef = useRef(onConnectNodes)

  const panStateRef = useRef<CanvasPanState | null>(null)

  const nodeDragRef = useRef<{
    nodeId: string
    startClientX: number
    startClientY: number
    origX: number
    origY: number
    moved: boolean
  } | null>(null)

  const nodeMap = useMemo(
    () => new Map(graph.nodes.map((n) => [n.id, n])),
    [graph.nodes]
  )
  const nodeMapRef = useRef(nodeMap)

  const issuesByNode = useMemo(() => {
    const map = new Map<string, { errors: number; warnings: number }>()
    for (const iss of validation.errors) {
      if (!iss.node_id) continue
      const cur = map.get(iss.node_id) ?? { errors: 0, warnings: 0 }
      cur.errors += 1
      map.set(iss.node_id, cur)
    }
    for (const iss of validation.warnings) {
      if (!iss.node_id) continue
      const cur = map.get(iss.node_id) ?? { errors: 0, warnings: 0 }
      cur.warnings += 1
      map.set(iss.node_id, cur)
    }
    return map
  }, [validation])

  // Convert screen client coordinates into canvas world coordinates.
  const clientToWorld = useCallback(
    (clientX: number, clientY: number): NodePosition => {
      const rect = containerRef.current?.getBoundingClientRect()
      if (!rect) return { x: 0, y: 0 }
      const vp = viewportRef.current
      return {
        x: (clientX - rect.left - vp.x) / vp.zoom,
        y: (clientY - rect.top - vp.y) / vp.zoom,
      }
    },
    []
  )

  // Fit all nodes comfortably inside the canvas viewport.
  const fitView = useCallback(() => {
    const rect = containerRef.current?.getBoundingClientRect()
    if (!rect || graph.nodes.length === 0) return
    const xs = graph.nodes.map((n) => n.position.x)
    const ys = graph.nodes.map((n) => n.position.y)
    const minX = Math.min(...xs)
    const maxX = Math.max(...xs) + CANVAS_NODE_WIDTH
    const minY = Math.min(...ys)
    const maxY = Math.max(
      ...graph.nodes.map((n) => n.position.y + estimateCanvasNodeHeight(n, catalog))
    )
    const contentW = Math.max(320, maxX - minX)
    const contentH = Math.max(220, maxY - minY)
    const pad = 48
    const zoom = Math.max(
      0.18,
      Math.min(
        1.05,
        Math.min((rect.width - pad * 2) / contentW, (rect.height - pad * 2) / contentH)
      )
    )
    const cx = (minX + maxX) / 2
    const cy = (minY + maxY) / 2
    setViewport({
      zoom,
      x: rect.width / 2 - cx * zoom,
      y: rect.height / 2 - cy * zoom,
    })
  }, [graph.nodes, catalog])

  const fitViewRef = useRef(fitView)

  useEffect(() => {
    viewportRef.current = viewport
    pendingConnRef.current = pendingConn
    hoveredTargetNodeIdRef.current = hoveredTargetNodeId
    onMoveNodeRef.current = onMoveNode
    onCancelMoveNodeRef.current = onCancelMoveNode
    onConnectNodesRef.current = onConnectNodes
    nodeMapRef.current = nodeMap
    fitViewRef.current = fitView
  })

  // Fit view once on initial mount when nodes are available.
  const initialFitDoneRef = useRef(false)
  useEffect(() => {
    if (!initialFitDoneRef.current && graph.nodes.length > 0) {
      initialFitDoneRef.current = true
      const timer = requestAnimationFrame(() => fitViewRef.current())
      return () => cancelAnimationFrame(timer)
    }
  }, [graph.nodes.length])

  // Fit view ONLY when fitRequestNonce actually increments (never on routine node edits/drags!).
  const lastFitNonceRef = useRef(0)
  useEffect(() => {
    if (fitRequestNonce > 0 && fitRequestNonce !== lastFitNonceRef.current) {
      lastFitNonceRef.current = fitRequestNonce
      const timer = requestAnimationFrame(() => fitViewRef.current())
      return () => cancelAnimationFrame(timer)
    }
  }, [fitRequestNonce])

  // Center viewport on a specific node (e.g. when user clicks a validation issue).
  useEffect(() => {
    if (!focusRequest) return
    const target = nodeMapRef.current.get(focusRequest.nodeId)
    const rect = containerRef.current?.getBoundingClientRect()
    if (!target || !rect) return
    const z = Math.max(viewportRef.current.zoom, 0.85)
    const targetHeight = estimateCanvasNodeHeight(target, catalog)
    setViewport({
      zoom: z,
      x: rect.width / 2 - (target.position.x + CANVAS_NODE_WIDTH / 2) * z,
      y: rect.height / 2 - (target.position.y + targetHeight / 2) * z,
    })
  }, [focusRequest, catalog])

  // Non-passive wheel listener so zoom prevents page scroll without browser console warnings.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const onWheel = (e: globalThis.WheelEvent) => {
      e.preventDefault()
      const rect = el.getBoundingClientRect()
      const factor = e.deltaY < 0 ? 1.09 : 0.92
      setViewport((vp) => {
        const nextZoom = Math.max(0.18, Math.min(1.65, vp.zoom * factor))
        const mx = e.clientX - rect.left
        const my = e.clientY - rect.top
        const ratio = nextZoom / vp.zoom
        return {
          zoom: nextZoom,
          x: mx - (mx - vp.x) * ratio,
          y: my - (my - vp.y) * ratio,
        }
      })
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [])

  // Keyboard delete for selected edge or node (ignoring inputs/textareas).
  useEffect(() => {
    if (readOnly) return
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return
      if ((e.target as HTMLElement | null)?.isContentEditable) return
      if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedEdgeId) {
          e.preventDefault()
          onDeleteEdge(selectedEdgeId)
        } else if (selectedNodeId) {
          const n = nodeMap.get(selectedNodeId)
          if (n && n.type !== "start") {
            e.preventDefault()
            onDeleteNode(selectedNodeId)
          }
        }
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [readOnly, selectedEdgeId, selectedNodeId, nodeMap, onDeleteEdge, onDeleteNode])

  // Window pointermove / pointerup / pointercancel / blur for panning, node dragging, and wire drawing.
  useEffect(() => {
    const resolveTargetNodeAt = (clientX: number, clientY: number): string | null => {
      if (hoveredTargetNodeIdRef.current) return hoveredTargetNodeIdRef.current
      if (typeof document.elementsFromPoint !== "function") return null
      const els = document.elementsFromPoint(clientX, clientY)
      for (const el of els) {
        const nodeEl = (el as HTMLElement).closest?.("[data-node-id]") as HTMLElement | null
        const nid = nodeEl?.dataset.nodeId
        if (nid) {
          const target = nodeMapRef.current.get(nid)
          if (target && target.type !== "start") return nid
        }
      }
      return null
    }

    const onPointerMove = (e: PointerEvent) => {
      const pan = panStateRef.current
      if (pan) {
        setViewport(createPanViewportUpdater(pan, e.clientX, e.clientY))
        return
      }
      if (nodeDragRef.current) {
        const drag = nodeDragRef.current
        const zoom = viewportRef.current.zoom
        const dx = (e.clientX - drag.startClientX) / zoom
        const dy = (e.clientY - drag.startClientY) / zoom
        if (!drag.moved && Math.abs(dx) <= 2 && Math.abs(dy) <= 2) {
          return
        }
        drag.moved = true
        onMoveNodeRef.current(
          drag.nodeId,
          {
            x: Math.round((drag.origX + dx) / 8) * 8,
            y: Math.round((drag.origY + dy) / 8) * 8,
          },
          false
        )
        return
      }
      if (pendingConnRef.current) {
        const world = clientToWorld(e.clientX, e.clientY)
        setPendingConn((prev) =>
          prev ? { ...prev, curX: world.x, curY: world.y } : null
        )
      }
    }

    const onPointerUp = (e: PointerEvent) => {
      if (panStateRef.current) {
        panStateRef.current = null
        setIsPanning(false)
      }
      if (nodeDragRef.current) {
        const drag = nodeDragRef.current
        nodeDragRef.current = null
        if (drag.moved) {
          const zoom = viewportRef.current.zoom
          const dx = (e.clientX - drag.startClientX) / zoom
          const dy = (e.clientY - drag.startClientY) / zoom
          onMoveNodeRef.current(
            drag.nodeId,
            {
              x: Math.round((drag.origX + dx) / 8) * 8,
              y: Math.round((drag.origY + dy) / 8) * 8,
            },
            true
          )
        }
      }
      const conn = pendingConnRef.current
      if (conn) {
        pendingConnRef.current = null
        const targetId = resolveTargetNodeAt(e.clientX, e.clientY)
        if (targetId && targetId !== conn.sourceId) {
          onConnectNodesRef.current(conn.sourceId, conn.sourceHandle, targetId)
        }
        hoveredTargetNodeIdRef.current = null
        setPendingConn(null)
        setHoveredTargetNodeId(null)
      }
    }

    const onCancel = () => {
      if (panStateRef.current) {
        panStateRef.current = null
        setIsPanning(false)
      }
      if (nodeDragRef.current) {
        const wasMoved = nodeDragRef.current.moved
        nodeDragRef.current = null
        if (wasMoved) {
          onCancelMoveNodeRef.current?.()
        }
      }
      if (pendingConnRef.current) {
        pendingConnRef.current = null
        hoveredTargetNodeIdRef.current = null
        setPendingConn(null)
        setHoveredTargetNodeId(null)
      }
    }

    window.addEventListener("pointermove", onPointerMove)
    window.addEventListener("pointerup", onPointerUp)
    window.addEventListener("pointercancel", onCancel)
    window.addEventListener("blur", onCancel)
    return () => {
      window.removeEventListener("pointermove", onPointerMove)
      window.removeEventListener("pointerup", onPointerUp)
      window.removeEventListener("pointercancel", onCancel)
      window.removeEventListener("blur", onCancel)
    }
  }, [clientToWorld])

  const handleCanvasPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const isCanvasBg =
      e.target === e.currentTarget ||
      (e.target as HTMLElement | null)?.dataset?.canvasBg === "true"
    // Only pan when pressing middle button or left button directly on the canvas background.
    if (shouldStartCanvasPan(e.button, isCanvasBg)) {
      if (e.button === 1) {
        e.preventDefault()
      }
      onSelectNode(null)
      onSelectEdge(null)
      panStateRef.current = {
        startClientX: e.clientX,
        startClientY: e.clientY,
        origX: viewport.x,
        origY: viewport.y,
      }
      setIsPanning(true)
    }
  }

  const handleNodePointerDown = (
    e: ReactPointerEvent<HTMLDivElement>,
    node: PipelineNode
  ) => {
    e.stopPropagation()
    onSelectEdge(null)
    onSelectNode(node.id)
    if (readOnly || e.button !== 0) return
    nodeDragRef.current = {
      nodeId: node.id,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: node.position.x,
      origY: node.position.y,
      moved: false,
    }
  }

  const handleStartConnect = (
    e: ReactPointerEvent<HTMLButtonElement>,
    node: PipelineNode,
    handle: string
  ) => {
    e.stopPropagation()
    e.preventDefault()
    if (readOnly || e.button !== 0) return
    const anchor = getOutputAnchor(node, handle)
    const nextConn: PendingConnection = {
      sourceId: node.id,
      sourceHandle: handle,
      startX: anchor.x,
      startY: anchor.y,
      curX: anchor.x + 20,
      curY: anchor.y,
    }
    pendingConnRef.current = nextConn
    setPendingConn(nextConn)
  }

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    if (readOnly) return
    e.preventDefault()
    e.dataTransfer.dropEffect = "copy"
  }

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    if (readOnly) return
    e.preventDefault()
    const nodeType = e.dataTransfer.getData("application/x-tm-pipeline-node") as
      | PipelineNodeType
      | ""
    if (!nodeType) return
    const world = clientToWorld(e.clientX, e.clientY)
    onDropNewNode(nodeType, {
      x: Math.round((world.x - CANVAS_NODE_WIDTH / 2) / 8) * 8,
      y: Math.round((world.y - 44) / 8) * 8,
    })
  }

  const zoomStep = (delta: number) => {
    const rect = containerRef.current?.getBoundingClientRect()
    setViewport((vp) => {
      const nextZoom = Math.max(0.2, Math.min(1.65, vp.zoom + delta))
      if (!rect) return { ...vp, zoom: nextZoom }
      const cx = rect.width / 2
      const cy = rect.height / 2
      const ratio = nextZoom / vp.zoom
      return {
        zoom: nextZoom,
        x: cx - (cx - vp.x) * ratio,
        y: cy - (cy - vp.y) * ratio,
      }
    })
  }

  // Highlight direct connected edges when a node is selected.
  const activeEdges = useMemo(() => {
    if (!selectedNodeId) return new Set<string>()
    return new Set(
      graph.edges
        .filter((e) => e.source === selectedNodeId || e.target === selectedNodeId)
        .map((e) => e.id)
    )
  }, [graph.edges, selectedNodeId])

  // Minimap bounds
  const minimapBounds = useMemo(() => {
    if (graph.nodes.length === 0) {
      return { minX: 0, minY: 0, width: 1000, height: 600 }
    }
    const xs = graph.nodes.map((n) => n.position.x)
    const ys = graph.nodes.map((n) => n.position.y)
    const minX = Math.min(...xs) - 100
    const minY = Math.min(...ys) - 100
    const maxX = Math.max(...xs) + CANVAS_NODE_WIDTH + 120
    const maxY =
      Math.max(
        ...graph.nodes.map((n) => n.position.y + estimateCanvasNodeHeight(n, catalog))
      ) + 120
    return {
      minX,
      minY,
      width: Math.max(600, maxX - minX),
      height: Math.max(360, maxY - minY),
    }
  }, [graph.nodes, catalog])

  // Render normal edges first so active/hovered/selected edges and their delete controls sit on top.
  const orderedEdges = useMemo(() => {
    const regular: PipelineEdge[] = []
    const emphasized: PipelineEdge[] = []
    for (const edge of graph.edges) {
      if (
        edge.id === selectedEdgeId ||
        edge.id === hoveredEdgeId ||
        activeEdges.has(edge.id)
      ) {
        emphasized.push(edge)
      } else {
        regular.push(edge)
      }
    }
    return [...regular, ...emphasized]
  }, [graph.edges, selectedEdgeId, hoveredEdgeId, activeEdges])

  const renderEdge = (edge: PipelineEdge) => {
    const src = nodeMap.get(edge.source)
    const dst = nodeMap.get(edge.target)
    if (!src || !dst) return null
    const p1 = getOutputAnchor(src, edge.source_handle)
    const p2 = getInputAnchor(dst)
    const pathD = bezierPath(p1.x, p1.y, p2.x, p2.y)
    const midX = (p1.x + p2.x) / 2
    const midY = (p1.y + p2.y) / 2
    const isSelected = selectedEdgeId === edge.id
    const isHovered = hoveredEdgeId === edge.id
    const isLinked = activeEdges.has(edge.id)
    const flow = describeEdgeDataFlows(graph, edge)

    const baseStroke =
      src.type === "if_else"
        ? edge.source_handle === "false"
          ? "#f43f5e"
          : "#10b981"
        : isSelected || isHovered
          ? "var(--primary)"
          : isLinked
            ? "#3b82f6"
            : "#94a3b8"

    const badgeText = [
      flow.branchLabel,
      flow.labels.length > 0 ? flow.labels.slice(0, 2).join(" · ") : null,
    ]
      .filter(Boolean)
      .join(" · ")

    return (
      <g
        key={edge.id}
        className="pointer-events-auto cursor-pointer"
        onMouseEnter={() => setHoveredEdgeId(edge.id)}
        onMouseLeave={() => setHoveredEdgeId((prev) => (prev === edge.id ? null : prev))}
        onClick={(e) => {
          e.stopPropagation()
          onSelectNode(null)
          onSelectEdge(edge.id)
        }}
      >
        {/* Invisible wide hit-area path */}
        <path d={pathD} fill="none" stroke="transparent" strokeWidth={18} />
        <path
          d={pathD}
          fill="none"
          stroke={baseStroke}
          strokeWidth={isSelected || isHovered || isLinked ? 2.6 : 2}
          strokeLinecap="round"
          markerEnd={
            src.type === "if_else"
              ? edge.source_handle === "false"
                ? "url(#arrow-rose)"
                : "url(#arrow-emerald)"
              : isSelected || isHovered || isLinked
                ? "url(#arrow-primary)"
                : "url(#arrow-muted)"
          }
        />

        {/* Midpoint data-flow pill or delete trigger */}
        {(badgeText || (isSelected && !readOnly)) && (
          <foreignObject
            x={midX - 74}
            y={midY - 14}
            width={148}
            height={28}
            className="overflow-visible"
          >
            <div className="flex items-center justify-center gap-1">
              {badgeText && (
                <span
                  title={badgeText}
                  className={cn(
                    "inline-flex max-w-[118px] items-center truncate rounded-full border px-2 py-0.5 text-[10px] font-medium shadow-xs backdrop-blur-xs",
                    isSelected || isHovered
                      ? "border-primary/50 bg-background text-primary"
                      : src.type === "if_else" && edge.source_handle === "true"
                        ? "border-emerald-500/40 bg-emerald-50 text-emerald-700 dark:bg-emerald-950/90 dark:text-emerald-300"
                        : src.type === "if_else" && edge.source_handle === "false"
                          ? "border-rose-500/40 bg-rose-50 text-rose-700 dark:bg-rose-950/90 dark:text-rose-300"
                          : "border-border bg-background/95 text-muted-foreground"
                  )}
                >
                  {badgeText}
                </span>
              )}
              {isSelected && !readOnly && (
                <button
                  type="button"
                  title="删除连线"
                  onClick={(ev) => {
                    ev.stopPropagation()
                    onDeleteEdge(edge.id)
                  }}
                  className="inline-flex size-5 items-center justify-center rounded-full border border-destructive/40 bg-background text-destructive shadow-xs hover:bg-destructive hover:text-destructive-foreground"
                >
                  <Trash2 className="size-3" />
                </button>
              )}
            </div>
          </foreignObject>
        )}
      </g>
    )
  }

  return (
    <div
      ref={containerRef}
      data-canvas-bg="true"
      onPointerDown={handleCanvasPointerDown}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
      className={cn(
        "relative h-full w-full flex-1 overflow-hidden bg-muted/20 select-none",
        isPanning ? "cursor-grabbing" : "cursor-grab"
      )}
      style={{
        backgroundImage:
          "radial-gradient(circle, color-mix(in oklch, var(--foreground) 13%, transparent) 1.15px, transparent 1.15px)",
        backgroundSize: `${22 * viewport.zoom}px ${22 * viewport.zoom}px`,
        backgroundPosition: `${viewport.x}px ${viewport.y}px`,
      }}
    >
      {/* Transformed world layer */}
      <div
        data-canvas-bg="true"
        className="absolute inset-0 origin-top-left"
        style={{
          transform: `translate(${viewport.x}px, ${viewport.y}px) scale(${viewport.zoom})`,
        }}
      >
        {/* SVG Edges Layer */}
        <svg className="pointer-events-none absolute top-0 left-0 h-[1px] w-[1px] overflow-visible">
          <defs>
            <marker
              id="arrow-muted"
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8" />
            </marker>
            <marker
              id="arrow-primary"
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#3b82f6" />
            </marker>
            <marker
              id="arrow-emerald"
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#10b981" />
            </marker>
            <marker
              id="arrow-rose"
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#f43f5e" />
            </marker>
          </defs>

          {orderedEdges.map(renderEdge)}

          {/* Active wire being drawn */}
          {pendingConn && (
            <path
              d={bezierPath(
                pendingConn.startX,
                pendingConn.startY,
                pendingConn.curX,
                pendingConn.curY
              )}
              fill="none"
              stroke={
                pendingConn.sourceHandle === "false"
                  ? "#f43f5e"
                  : pendingConn.sourceHandle === "true"
                    ? "#10b981"
                    : "#3b82f6"
              }
              strokeWidth={2.5}
              strokeDasharray="6 4"
            />
          )}
        </svg>

        {/* Nodes Layer */}
        {graph.nodes.map((node) => {
          const spec = getNodeSpec(node.type, catalog)
          const accent = getNodeAccent(node.type, catalog)
          const Icon = getNodeIcon(node.type)
          const isSelected = selectedNodeId === node.id
          const isDropTarget =
            pendingConn !== null &&
            hoveredTargetNodeId === node.id &&
            pendingConn.sourceId !== node.id &&
            node.type !== "start"
          const counts = issuesByNode.get(node.id)
          const enabledOutputs = (node.outputs ?? []).filter((o) => o.enabled)

          // Build compact input summary pills.
          const inputChips: {
            key: string
            label: string
            sourceText: string | null
            missingRequired: boolean
            disabled?: boolean
          }[] = []

          if (node.type === "end") {
            for (const o of enabledOutputs) {
              const b = node.inputs?.[o.key]
              const srcNode =
                b?.mode === "ref" && b.source_node_id && b.source_output
                  ? nodeMap.get(b.source_node_id)
                  : undefined
              inputChips.push({
                key: o.key,
                label: o.label || o.key,
                sourceText: srcNode
                  ? `${srcNode.title}.${b?.source_output}`
                  : null,
                missingRequired: !srcNode,
              })
            }
          } else if (node.type === "result_merge") {
            const keys = Object.keys(node.inputs ?? {})
              .filter((k) => k.startsWith("boxes_"))
              .sort((a, b) => compareMultiInputKeys(a, b, "boxes_"))
            const enabledMap =
              node.params?.enabled_inputs && typeof node.params.enabled_inputs === "object"
                ? (node.params.enabled_inputs as Record<string, unknown>)
                : {}
            const labelsMap =
              node.params?.branch_labels && typeof node.params.branch_labels === "object"
                ? (node.params.branch_labels as Record<string, unknown>)
                : {}
            const boundSlotsCount = keys.filter((k) => {
              const b = node.inputs[k]
              return Boolean(
                b?.mode === "ref" &&
                  b.source_node_id &&
                  b.source_output &&
                  nodeMap.has(b.source_node_id)
              )
            }).length
            keys.forEach((k, idx) => {
              const b = node.inputs[k]
              const srcNode =
                b?.mode === "ref" && b.source_node_id && b.source_output
                  ? nodeMap.get(b.source_node_id)
                  : undefined
              const branchDisabled = enabledMap[k] === false
              const customLabel = String(labelsMap[k] ?? "").trim()
              inputChips.push({
                key: k,
                label: customLabel || `检测框路 ${idx + 1}`,
                sourceText: srcNode
                  ? `${srcNode.title}.${b?.source_output}`
                  : null,
                missingRequired: boundSlotsCount < 2 && !srcNode,
                disabled: branchDisabled,
              })
            })
          } else if (node.type !== "start" && node.type !== "if_else") {
            for (const inp of spec.inputs) {
              const b = node.inputs?.[inp.key]
              const srcNode =
                b?.mode === "ref" && b.source_node_id && b.source_output
                  ? nodeMap.get(b.source_node_id)
                  : undefined
              const hasStatic =
                b?.mode === "static" &&
                b.static_value !== undefined &&
                String(b.static_value).trim() !== ""
              const required = isNodeInputRequired(node, inp)
              if (!required && !srcNode && !hasStatic) continue
              inputChips.push({
                key: inp.key,
                label: inp.label,
                sourceText: srcNode
                  ? `${srcNode.title}.${b?.source_output}`
                  : hasStatic
                    ? `静态值`
                    : null,
                missingRequired: required && !srcNode && !hasStatic,
              })
            }
          }

          return (
            <div
              key={node.id}
              data-node-id={node.id}
              onPointerDown={(e) => handleNodePointerDown(e, node)}
              onPointerEnter={() => {
                const conn = pendingConnRef.current ?? pendingConn
                if (conn && node.type !== "start" && conn.sourceId !== node.id) {
                  hoveredTargetNodeIdRef.current = node.id
                  setHoveredTargetNodeId(node.id)
                }
              }}
              onPointerLeave={() => {
                if (
                  hoveredTargetNodeIdRef.current === node.id ||
                  hoveredTargetNodeId === node.id
                ) {
                  hoveredTargetNodeIdRef.current = null
                  setHoveredTargetNodeId(null)
                }
              }}
              style={{
                left: node.position.x,
                top: node.position.y,
                width: CANVAS_NODE_WIDTH,
              }}
              className={cn(
                "group absolute rounded-xl border bg-card text-card-foreground shadow-sm transition-shadow",
                isSelected
                  ? cn("shadow-md ring-2", accent.ring)
                  : "border-border/90 hover:border-primary/40 hover:shadow-md",
                isDropTarget && "ring-2 ring-primary border-primary bg-primary/[0.03]",
                counts && counts.errors > 0 && !isSelected && "border-destructive/60"
              )}
            >
              {/* Left Input Handle */}
              {node.type !== "start" && (
                <div
                  style={{ top: INPUT_ANCHOR_Y - 8 }}
                  className={cn(
                    "absolute -left-2 z-20 flex size-4 items-center justify-center rounded-full border-2 border-background shadow-xs transition-transform",
                    isDropTarget
                      ? "scale-125 bg-primary"
                      : "bg-muted-foreground/60 group-hover:bg-primary"
                  )}
                  title="上游输入连接点"
                />
              )}

              {/* Right Output Handle(s) */}
              {node.type !== "end" && node.type !== "if_else" && (
                <button
                  type="button"
                  disabled={readOnly}
                  onPointerDown={(e) => handleStartConnect(e, node, "out")}
                  style={{ top: OUTPUT_ANCHOR_Y - 9 }}
                  title={readOnly ? "只读模板" : "拖出连线到下游节点"}
                  className={cn(
                    "absolute -right-2.5 z-20 flex size-[18px] items-center justify-center rounded-full border-2 border-background shadow-xs transition-transform",
                    accent.dot,
                    readOnly
                      ? "cursor-default opacity-75"
                      : "cursor-crosshair hover:scale-125"
                  )}
                >
                  <Plus className="size-2.5 text-white" />
                </button>
              )}

              {node.type === "if_else" && (
                <>
                  <button
                    type="button"
                    disabled={readOnly}
                    onPointerDown={(e) => handleStartConnect(e, node, "true")}
                    style={{ top: IF_TRUE_ANCHOR_Y - 10 }}
                    title="从 IF（条件成立）分支连线"
                    className={cn(
                      "absolute -right-2.5 z-20 flex h-5 items-center gap-0.5 rounded-full border-2 border-background bg-emerald-500 px-1.5 text-[9px] font-semibold text-white shadow-xs transition-transform",
                      readOnly
                        ? "cursor-default opacity-80"
                        : "cursor-crosshair hover:scale-110"
                    )}
                  >
                    IF
                  </button>
                  <button
                    type="button"
                    disabled={readOnly}
                    onPointerDown={(e) => handleStartConnect(e, node, "false")}
                    style={{ top: IF_FALSE_ANCHOR_Y - 10 }}
                    title="从 ELSE（条件不成立）分支连线"
                    className={cn(
                      "absolute -right-2.5 z-20 flex h-5 items-center gap-0.5 rounded-full border-2 border-background bg-rose-500 px-1.5 text-[9px] font-semibold text-white shadow-xs transition-transform",
                      readOnly
                        ? "cursor-default opacity-80"
                        : "cursor-crosshair hover:scale-110"
                    )}
                  >
                    ELSE
                  </button>
                </>
              )}

              {/* Clipped card interior so long titles/input chips never bleed outside card borders */}
              <div className="w-full min-w-0 overflow-hidden rounded-[inherit]">
                {/* Header */}
                <div
                  className={cn(
                    "flex min-w-0 items-center gap-2.5 px-3 py-2.5",
                    accent.headerBg
                  )}
                >
                  <div
                    className={cn(
                      "flex size-7 shrink-0 items-center justify-center rounded-lg shadow-xs",
                      accent.iconBox
                    )}
                  >
                    <Icon className="size-3.5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div
                      title={node.title || spec.short_name}
                      className="truncate text-xs font-semibold leading-tight"
                    >
                      {node.title || spec.short_name}
                    </div>
                    <div
                      title={
                        node.type === "yolo" &&
                        node.binding?.mode === "warehouse_model" &&
                        node.binding?.warehouse_model_name
                          ? `${spec.short_name} · ${node.binding.warehouse_model_name}`
                          : spec.short_name
                      }
                      className="truncate text-[10px] text-muted-foreground"
                    >
                      {spec.short_name}
                      {node.type === "yolo" &&
                      node.binding?.mode === "warehouse_model" &&
                      node.binding?.warehouse_model_name
                        ? ` · ${node.binding.warehouse_model_name}`
                        : ""}
                    </div>
                  </div>

                  {/* Validation / Runtime badges */}
                  <div className="flex shrink-0 items-center gap-1">
                    {node.binding?.mode === "service" && node.binding?.service_id && (
                      <span
                        title="已绑定在线服务"
                        className="inline-flex size-5 items-center justify-center rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-300"
                      >
                        <Radio className="size-3" />
                      </span>
                    )}
                    {node.binding?.mode === "node" &&
                      (node.binding?.node_id || node.binding?.device) && (
                        <span
                          title="已指定算力节点 / 设备"
                          className="inline-flex size-5 items-center justify-center rounded bg-blue-500/15 text-blue-600 dark:text-blue-300"
                        >
                          <Cpu className="size-3" />
                        </span>
                      )}
                    {counts && counts.errors > 0 && (
                      <span
                        title={`${counts.errors} 项配置错误`}
                        className="inline-flex items-center gap-0.5 rounded-full bg-destructive/15 px-1.5 py-0.5 text-[10px] font-medium text-destructive"
                      >
                        <AlertCircle className="size-3" />
                        {counts.errors}
                      </span>
                    )}
                    {(!counts || counts.errors === 0) &&
                      counts &&
                      counts.warnings > 0 && (
                        <span
                          title={`${counts.warnings} 项提示`}
                          className="inline-flex items-center gap-0.5 rounded-full bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300"
                        >
                          <AlertTriangle className="size-3" />
                          {counts.warnings}
                        </span>
                      )}
                  </div>
                </div>

                {/* Body: Inputs & Outputs */}
                <div className="flex min-w-0 flex-col gap-2 px-3 py-2.5 text-[11px]">
                  {/* IF/ELSE condition summary */}
                  {node.type === "if_else" && (
                    <div className="flex min-w-0 flex-col gap-1.5 pr-8">
                      <div className="flex min-w-0 items-center justify-between text-[10px] text-muted-foreground">
                        <span className="truncate">条件路由</span>
                        <Badge variant="outline" className="h-4 shrink-0 px-1 text-[9px]">
                          {String(node.params?.logical_operator ?? "and").toUpperCase()}
                        </Badge>
                      </div>
                      <div className="truncate rounded-md bg-muted/50 px-2 py-1 text-[10px] text-muted-foreground">
                        {Array.isArray(node.params?.conditions) &&
                        node.params.conditions.length > 0
                          ? `已配置 ${node.params.conditions.length} 条分支判断规则`
                          : "点击右侧配置判断规则"}
                      </div>
                    </div>
                  )}

                  {/* Result Merge strategy summary */}
                  {node.type === "result_merge" && (() => {
                    const strat = String(node.params?.strategy ?? "mask_union")
                    const stratLabel =
                      strat === "mask_union"
                        ? "像素掩码并集"
                        : strat === "mask_intersection"
                          ? "像素掩码交集"
                          : strat === "wbf"
                            ? "WBF 框融合"
                            : strat === "concat"
                              ? "直接拼接"
                              : strat === "triage_merge"
                                ? "漏检分级汇总"
                                : strat === "prefer_consensus"
                                  ? "共识优先融合"
                                  : "NMS 去重"
                    const activeCnt = inputChips.filter((c) => !c.disabled).length
                    return (
                      <div className="flex min-w-0 items-center justify-between gap-1.5 rounded-md border border-sky-500/25 bg-sky-500/10 px-2 py-1 text-[10px] text-sky-800 dark:text-sky-200">
                        <span className="min-w-0 truncate font-medium">
                          {stratLabel}
                        </span>
                        <span className="shrink-0 tabular-nums opacity-85">
                          {activeCnt}/{inputChips.length} 路启用
                        </span>
                      </div>
                    )
                  })()}

                  {/* Inputs section */}
                  {inputChips.length > 0 && (
                    <div className="flex min-w-0 flex-col gap-1">
                      <div className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">
                        {node.type === "end" ? "产出映射" : "输入来源"}
                      </div>
                      {inputChips.map((chip) => {
                        const labelText = `${chip.label}${chip.disabled ? "（停用）" : ""}`
                        const sourceDisplay = chip.sourceText
                          ? `← ${chip.sourceText}`
                          : "未绑定"
                        return (
                          <div
                            key={chip.key}
                            title={`${labelText} ${sourceDisplay}`}
                            className={cn(
                              "flex w-full min-w-0 items-center justify-between gap-2 overflow-hidden rounded-md border px-2 py-1 text-[10px]",
                              chip.missingRequired
                                ? "border-destructive/40 bg-destructive/5 text-destructive"
                                : chip.disabled
                                  ? "border-dashed border-border/60 bg-muted/20 text-muted-foreground opacity-70"
                                  : "border-border/60 bg-muted/35"
                            )}
                          >
                            <span
                              title={labelText}
                              className="max-w-[46%] shrink-0 truncate font-medium"
                            >
                              {labelText}
                            </span>
                            <span
                              title={sourceDisplay}
                              className={cn(
                                "min-w-0 flex-1 truncate text-right font-mono text-[10px]",
                                chip.disabled
                                  ? "text-muted-foreground line-through"
                                  : chip.sourceText
                                    ? "text-primary"
                                    : chip.missingRequired
                                      ? "text-destructive"
                                      : "text-muted-foreground"
                              )}
                            >
                              {sourceDisplay}
                            </span>
                          </div>
                        )
                      })}
                    </div>
                  )}

                  {/* Outputs section */}
                  {node.type !== "end" && (
                    <div className="flex min-w-0 flex-col gap-1">
                      <div className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">
                        {node.type === "start" ? "流水线入参" : "启用输出"}
                      </div>
                      <div className="flex min-w-0 flex-wrap gap-1">
                        {enabledOutputs.length === 0 ? (
                          <span className="text-[10px] text-muted-foreground">
                            未开启输出字段
                          </span>
                        ) : (
                          enabledOutputs.map((o) => (
                            <span
                              key={o.key}
                              className="inline-flex max-w-full min-w-0 items-center gap-1 rounded-md border border-border/70 bg-background px-1.5 py-0.5 text-[10px] font-medium"
                              title={`${o.label} (${PORT_TYPE_MAP[o.type]?.label ?? o.type})`}
                            >
                              <span
                                className={cn(
                                  "size-1.5 shrink-0 rounded-full",
                                  PORT_TYPE_DOT_CLASSES[o.type]
                                )}
                              />
                              <span className="truncate">{o.label}</span>
                            </span>
                          ))
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* Bottom-left Minimap */}
      <div
        onPointerDown={(e) => e.stopPropagation()}
        className="pointer-events-auto absolute bottom-3 left-3 hidden w-44 overflow-hidden rounded-lg border bg-card/90 p-1.5 shadow-sm backdrop-blur-xs md:block"
      >
        <div className="mb-1 flex items-center justify-between px-1 text-[10px] text-muted-foreground">
          <span>缩略导览</span>
          <span className="tabular-nums">{graph.nodes.length} 节点</span>
        </div>
        <svg
          viewBox={`${minimapBounds.minX} ${minimapBounds.minY} ${minimapBounds.width} ${minimapBounds.height}`}
          className="h-24 w-full rounded bg-muted/40"
        >
          {graph.edges.map((e) => {
            const s = nodeMap.get(e.source)
            const t = nodeMap.get(e.target)
            if (!s || !t) return null
            return (
              <line
                key={e.id}
                x1={s.position.x + CANVAS_NODE_WIDTH}
                y1={s.position.y + 44}
                x2={t.position.x}
                y2={t.position.y + 44}
                stroke="#94a3b8"
                strokeWidth={10}
                opacity={0.7}
              />
            )
          })}
          {graph.nodes.map((n) => {
            const accent = getNodeAccent(n.type, catalog)
            const isSel = selectedNodeId === n.id
            const h = estimateCanvasNodeHeight(n, catalog)
            return (
              <rect
                key={n.id}
                x={n.position.x}
                y={n.position.y}
                width={CANVAS_NODE_WIDTH}
                height={h}
                rx={24}
                fill={accent.miniFill}
                stroke={isSel ? "#0f172a" : "none"}
                strokeWidth={isSel ? 18 : 0}
                opacity={isSel ? 1 : 0.85}
              />
            )
          })}
        </svg>
      </div>

      {/* Bottom-center Floating Canvas Controls (Dify-style) */}
      <div
        onPointerDown={(e) => e.stopPropagation()}
        className="pointer-events-auto absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1 rounded-xl border bg-card/95 px-2 py-1 shadow-md backdrop-blur-xs"
      >
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="size-7"
          title="缩小"
          onClick={() => zoomStep(-0.12)}
        >
          <Minus className="size-3.5" />
        </Button>
        <span className="w-11 text-center text-xs font-medium tabular-nums">
          {Math.round(viewport.zoom * 100)}%
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="size-7"
          title="放大"
          onClick={() => zoomStep(0.12)}
        >
          <Plus className="size-3.5" />
        </Button>
        <div className="mx-1 h-4 w-px bg-border" />
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 gap-1 px-2 text-xs"
          onClick={fitView}
        >
          <Maximize2 className="size-3.5" />
          适应视图
        </Button>
        {!readOnly && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 gap-1 px-2 text-xs"
            onClick={onAutoLayout}
          >
            <LayoutGrid className="size-3.5" />
            整理布局
          </Button>
        )}
      </div>
    </div>
  )
}
