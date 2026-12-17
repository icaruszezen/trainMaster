/**
 * 在线推理测试交互式高清画布：
 * - 滚轮缩放（围绕光标）、鼠标拖拽平移、适应窗口 / 1:1 切换
 * - 统一渲染 detect 检测框、segment 多边形轮廓、obb 旋转框、pose 关键点骨架与 classify 分类卡片
 * - 支持长按 Space 或点击按钮对比原图、图层显隐开关与右侧检测列表双向悬停/选中高亮
 */
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DragEvent as ReactDragEvent,
  type MouseEvent as ReactMouseEvent,
} from "react"
import {
  AlertCircle,
  ClipboardPaste,
  Eye,
  EyeOff,
  ImagePlus,
  Maximize2,
  RotateCcw,
  Shapes,
  Square,
  Tag,
  ZoomIn,
  ZoomOut,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { Spinner } from "@/components/ui/spinner"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import type {
  Classification,
  Detection,
  PredictResponse,
} from "@/features/inference/api"
import {
  COCO_SKELETON,
  colorForClass,
  estimateSvgLabelWidth,
  getDetectionLabelAnchor,
  hexToRgba,
  type OverlayVisibility,
  type TestImageItem,
} from "@/features/inference/utils"
import { cn } from "@/lib/utils"

type Props = {
  item: TestImageItem | null
  detections: readonly Detection[]
  classifications: readonly Classification[]
  visibility: OverlayVisibility
  onChangeVisibility: (next: OverlayVisibility) => void
  compareOriginal: boolean
  onToggleCompareOriginal: () => void
  highlightedIndex: number | null
  onHoverDetection: (index: number | null) => void
  onSelectDetection: (index: number | null) => void
  onPickFiles: () => void
  onDropFiles: (files: FileList | File[]) => void
  onRetryCurrent?: () => void
  hasModel: boolean
}

const MIN_SCALE = 0.1
const MAX_SCALE = 12

export function InferenceCanvas({
  item,
  detections,
  classifications,
  visibility,
  onChangeVisibility,
  compareOriginal,
  onToggleCompareOriginal,
  highlightedIndex,
  onHoverDetection,
  onSelectDetection,
  onPickFiles,
  onDropFiles,
  onRetryCurrent,
  hasModel,
}: Props) {
  const viewportRef = useRef<HTMLDivElement | null>(null)
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: 0,
    h: 0,
  })
  const [imageError, setImageError] = useState(false)
  const [view, setView] = useState<{ zoom: number; panX: number; panY: number }>({
    zoom: 1,
    panX: 0,
    panY: 0,
  })
  const [dragging, setDragging] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const dragOriginRef = useRef<{ x: number; y: number; px: number; py: number } | null>(
    null
  )
  const dragMovedRef = useRef(false)

  const result: PredictResponse | null =
    item?.status === "done" ? item.result : null
  const imgW = result?.width || naturalSize.w
  const imgH = result?.height || naturalSize.h

  const fitToViewport = useCallback((w: number, h: number) => {
    const vp = viewportRef.current
    if (!vp || w <= 0 || h <= 0) {
      setView({ zoom: 1, panX: 0, panY: 0 })
      return
    }
    const rect = vp.getBoundingClientRect()
    const pad = 40
    const availW = Math.max(120, rect.width - pad)
    const availH = Math.max(120, rect.height - pad)
    const fit = Math.min(availW / w, availH / h, 1)
    setView({ zoom: Math.max(MIN_SCALE, fit), panX: 0, panY: 0 })
  }, [])

  // Reset natural size & fit when switching images without triggering an effect cascade.
  const currentItemId = item?.id ?? null
  const [prevItemId, setPrevItemId] = useState<string | null>(currentItemId)
  if (prevItemId !== currentItemId) {
    setPrevItemId(currentItemId)
    setNaturalSize({ w: 0, h: 0 })
    setImageError(false)
    setView({ zoom: 1, panX: 0, panY: 0 })
  }

  // Attach native non-passive wheel listener for cursor-anchored zoom without passive preventDefault warnings.
  useEffect(() => {
    const vp = viewportRef.current
    if (!vp || !currentItemId) return

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = vp.getBoundingClientRect()
      const cx = rect.left + rect.width / 2
      const cy = rect.top + rect.height / 2
      const mx = e.clientX - cx
      const my = e.clientY - cy
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15
      setView((prev) => {
        const nextZoom = Math.max(
          MIN_SCALE,
          Math.min(MAX_SCALE, Number((prev.zoom * factor).toFixed(4)))
        )
        if (nextZoom === prev.zoom) return prev
        const ratio = nextZoom / prev.zoom
        return {
          zoom: nextZoom,
          panX: mx - (mx - prev.panX) * ratio,
          panY: my - (my - prev.panY) * ratio,
        }
      })
    }

    vp.addEventListener("wheel", onWheel, { passive: false })
    return () => {
      vp.removeEventListener("wheel", onWheel)
    }
  }, [currentItemId])

  const handleImageLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const el = e.currentTarget
    const w = el.naturalWidth
    const h = el.naturalHeight
    setImageError(false)
    setNaturalSize({ w, h })
    fitToViewport(w, h)
  }

  const handleMouseDown = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!item || e.button !== 0) return
    setDragging(true)
    dragMovedRef.current = false
    dragOriginRef.current = {
      x: e.clientX,
      y: e.clientY,
      px: view.panX,
      py: view.panY,
    }
  }

  const handleMouseMove = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!dragging || !dragOriginRef.current) return
    const dx = e.clientX - dragOriginRef.current.x
    const dy = e.clientY - dragOriginRef.current.y
    if (Math.hypot(dx, dy) > 4) {
      dragMovedRef.current = true
    }
    const nextX = dragOriginRef.current.px + dx
    const nextY = dragOriginRef.current.py + dy
    setView((prev) => ({
      ...prev,
      panX: nextX,
      panY: nextY,
    }))
  }

  const endDrag = () => {
    setDragging(false)
    dragOriginRef.current = null
  }

  const handleDragOver = (e: ReactDragEvent<HTMLDivElement>) => {
    if (!e.dataTransfer.types.includes("Files")) return
    e.preventDefault()
    setDragOver(true)
  }

  const handleDragLeave = (e: ReactDragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return
    setDragOver(false)
  }

  const handleDrop = (e: ReactDragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragOver(false)
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onDropFiles(e.dataTransfer.files)
    }
  }

  const isClassify = result?.task === "classify"
  const hasShapes =
    result?.task === "segment" ||
    result?.task === "pose" ||
    detections.some(
      (d) =>
        (d.polygons && d.polygons.length > 0) ||
        (d.keypoints && d.keypoints.length > 0)
    )

  const strokeBase = Math.max(2, Math.round(Math.max(imgW, imgH) / 340))
  const fontSizeBase = Math.max(12, Math.round(Math.max(imgW, imgH) / 56))

  return (
    <div
      className="relative flex min-h-0 flex-1 flex-col bg-muted/25"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {/* 顶部工具栏 */}
      <div className="flex h-11 shrink-0 items-center justify-between gap-2 border-b bg-card/90 px-3 backdrop-blur-xs">
        <div className="flex min-w-0 items-center gap-2">
          {item ? (
            <>
              <span
                className="truncate text-xs font-medium"
                title={item.name}
              >
                {item.name}
              </span>
              {imgW > 0 && imgH > 0 && (
                <Badge
                  variant="outline"
                  className="shrink-0 font-mono text-[11px] font-normal tabular-nums"
                >
                  {imgW}×{imgH}
                </Badge>
              )}
              {item.status === "running" && (
                <Badge variant="secondary" className="shrink-0 gap-1 text-[11px]">
                  <Spinner className="size-3" />
                  推理中…
                </Badge>
              )}
              {item.status === "queued" && (
                <Badge variant="outline" className="shrink-0 text-[11px]">
                  排队等待中
                </Badge>
              )}
              {item.status === "done" && result && !isClassify && (
                <Badge
                  variant={detections.length > 0 ? "default" : "secondary"}
                  className={cn(
                    "shrink-0 text-[11px] tabular-nums",
                    detections.length > 0
                      ? "bg-amber-500/15 text-amber-700 hover:bg-amber-500/20 dark:text-amber-300"
                      : "bg-emerald-500/15 text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
                  )}
                >
                  {detections.length > 0
                    ? `检出 ${detections.length} 处`
                    : "无检出"}
                </Badge>
              )}
              {item.status === "done" &&
                isClassify &&
                classifications.length > 0 && (
                  <Badge variant="secondary" className="shrink-0 text-[11px]">
                    Top-1：{classifications[0].label} (
                    {(classifications[0].confidence * 100).toFixed(1)}%)
                  </Badge>
                )}
            </>
          ) : (
            <span className="text-xs text-muted-foreground">
              上传或粘贴图片后立即在此预览检测结果
            </span>
          )}
        </div>

        {/* 右侧画布控制按钮 */}
        <div className="flex shrink-0 items-center gap-1">
          {item && (
            <>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={compareOriginal ? "secondary" : "ghost"}
                    size="sm"
                    className="h-7 gap-1 px-2 text-xs"
                    onClick={onToggleCompareOriginal}
                  >
                    {compareOriginal ? (
                      <EyeOff className="size-3.5" />
                    ) : (
                      <Eye className="size-3.5" />
                    )}
                    <span className="hidden sm:inline">原图</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  点击切换或长按 Space 键对比原图
                </TooltipContent>
              </Tooltip>

              {!isClassify && (
                <>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <Button
                        variant={visibility.showBoxes ? "secondary" : "ghost"}
                        size="icon-sm"
                        className="size-7"
                        onClick={() =>
                          onChangeVisibility({
                            ...visibility,
                            showBoxes: !visibility.showBoxes,
                          })
                        }
                        aria-label="切换检测框显示"
                      >
                        <Square className="size-3.5" />
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent>显示/隐藏检测框</TooltipContent>
                  </Tooltip>

                  {hasShapes && (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Button
                          variant={
                            visibility.showShapes ? "secondary" : "ghost"
                          }
                          size="icon-sm"
                          className="size-7"
                          onClick={() =>
                            onChangeVisibility({
                              ...visibility,
                              showShapes: !visibility.showShapes,
                            })
                          }
                          aria-label="切换掩码与关键点显示"
                        >
                          <Shapes className="size-3.5" />
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>显示/隐藏掩码轮廓或关键点</TooltipContent>
                    </Tooltip>
                  )}
                </>
              )}

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={visibility.showLabels ? "secondary" : "ghost"}
                    size="icon-sm"
                    className="size-7"
                    onClick={() =>
                      onChangeVisibility({
                        ...visibility,
                        showLabels: !visibility.showLabels,
                      })
                    }
                    aria-label="切换标签与置信度显示"
                  >
                    <Tag className="size-3.5" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>显示/隐藏类别标签与置信度</TooltipContent>
              </Tooltip>

              <div className="mx-1 h-4 w-px bg-border" />

              <Button
                variant="ghost"
                size="icon-sm"
                className="size-7"
                onClick={() =>
                  setView((prev) => ({
                    ...prev,
                    zoom: Math.max(MIN_SCALE, Number((prev.zoom / 1.25).toFixed(4))),
                  }))
                }
                aria-label="缩小"
              >
                <ZoomOut className="size-3.5" />
              </Button>
              <button
                type="button"
                onClick={() => setView({ zoom: 1, panX: 0, panY: 0 })}
                className="min-w-11 rounded px-1 py-0.5 text-center font-mono text-[11px] tabular-nums text-muted-foreground hover:bg-accent hover:text-foreground"
                title="点击恢复 100% 原始比例"
              >
                {Math.round(view.zoom * 100)}%
              </button>
              <Button
                variant="ghost"
                size="icon-sm"
                className="size-7"
                onClick={() =>
                  setView((prev) => ({
                    ...prev,
                    zoom: Math.min(MAX_SCALE, Number((prev.zoom * 1.25).toFixed(4))),
                  }))
                }
                aria-label="放大"
              >
                <ZoomIn className="size-3.5" />
              </Button>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    className="size-7"
                    onClick={() => fitToViewport(imgW, imgH)}
                    aria-label="适应窗口"
                  >
                    <Maximize2 className="size-3.5" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>适应窗口（或双击画布）</TooltipContent>
              </Tooltip>
            </>
          )}
        </div>
      </div>

      {/* 主视口区域 */}
      <div
        ref={viewportRef}
        className={cn(
          "relative flex min-h-0 flex-1 items-center justify-center overflow-hidden select-none",
          item && !imageError && (dragging ? "cursor-grabbing" : "cursor-grab")
        )}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={endDrag}
        onMouseLeave={endDrag}
        onClick={() => {
          if (!dragMovedRef.current && item && highlightedIndex !== null) {
            onSelectDetection(null)
          }
        }}
        onDoubleClick={() => {
          if (item && !imageError && imgW > 0 && imgH > 0) {
            fitToViewport(imgW, imgH)
          }
        }}
      >
        {!item ? (
          <div
            onClick={onPickFiles}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault()
                onPickFiles()
              }
            }}
            className={cn(
              "mx-6 flex max-w-md cursor-pointer flex-col items-center gap-4 rounded-2xl border-2 border-dashed p-10 text-center transition-colors",
              dragOver
                ? "border-primary bg-primary/5"
                : "border-border/80 bg-card/70 hover:border-primary/50 hover:bg-card"
            )}
          >
            <div className="flex size-14 items-center justify-center rounded-2xl bg-primary/10 text-primary">
              <ImagePlus className="size-7" />
            </div>
            <div className="grid gap-1.5">
              <p className="text-base font-medium">
                拖拽图片到此处，或点击选择文件
              </p>
              <p className="text-xs leading-relaxed text-muted-foreground">
                支持单张或多张批量上传（JPG / PNG / BMP / WebP / TIFF），也可直接{" "}
                <span className="inline-flex items-center gap-0.5 font-medium text-foreground">
                  <ClipboardPaste className="size-3" />
                  Ctrl+V
                </span>{" "}
                粘贴剪贴板截图
              </p>
              {!hasModel && (
                <p className="mt-1 text-xs text-amber-600 dark:text-amber-400">
                  请先在右侧选择一个模型权重，上传后即可自动开始推理
                </p>
              )}
            </div>
            <Button size="sm" variant="secondary" type="button">
              <ImagePlus className="size-4" />
              选择本地图片
            </Button>
          </div>
        ) : imageError ? (
          <div className="mx-6 flex max-w-md flex-col items-center gap-3 rounded-xl border bg-card/90 p-6 text-center shadow-xs">
            <AlertCircle className="size-8 text-amber-500" />
            <div className="grid gap-1">
              <p className="text-sm font-medium">浏览器无法直接预览此图片格式</p>
              <p className="text-xs text-muted-foreground">
                例如 TIFF 等非浏览器原生解码格式仍会正常送往训练节点推理，您可在右侧查看检出明细并导出 JSON / CSV 结果。
              </p>
            </div>
          </div>
        ) : (
          <div
            className="relative origin-center"
            style={{
              transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.zoom})`,
              willChange: "transform",
            }}
          >
            <img
              src={item.previewUrl}
              alt={item.name}
              draggable={false}
              onLoad={handleImageLoad}
              onError={() => setImageError(true)}
              className="block max-w-none rounded-xs shadow-lg"
            />

            {/* 检测框 / 分割掩码 / 旋转框 / 姿态关键点 SVG 叠加层 */}
            {!compareOriginal &&
              result &&
              !isClassify &&
              imgW > 0 &&
              imgH > 0 && (
                <svg
                  viewBox={`0 0 ${imgW} ${imgH}`}
                  preserveAspectRatio="none"
                  className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
                >
                  {detections.map((det, idx) => {
                    const color = colorForClass(det.class_id, det.label)
                    const active = highlightedIndex === idx
                    const dimmed =
                      highlightedIndex !== null && highlightedIndex !== idx
                    const sw = active ? strokeBase * 1.75 : strokeBase
                    const [x1, y1, x2, y2] = det.bbox
                    const boxW = Math.max(1, x2 - x1)
                    const boxH = Math.max(1, y2 - y1)
                    const labelText = `${det.label} ${(det.confidence * 100).toFixed(1)}%`
                    const [anchorX, anchorY] = getDetectionLabelAnchor(det)
                    const tagH = fontSizeBase * 1.45
                    const tagW = estimateSvgLabelWidth(labelText, fontSizeBase)
                    const tagX = Math.max(0, Math.min(imgW - tagW, anchorX))
                    const tagY =
                      anchorY >= tagH + 2 ? anchorY - tagH : anchorY + 2

                    return (
                      <g
                        key={`${idx}-${det.class_id}-${x1}-${y1}`}
                        opacity={dimmed ? 0.28 : 1}
                        className="pointer-events-auto cursor-pointer transition-opacity"
                        onMouseEnter={() => onHoverDetection(idx)}
                        onMouseLeave={() => onHoverDetection(null)}
                        onClick={(e) => {
                          e.stopPropagation()
                          if (dragMovedRef.current) return
                          onSelectDetection(active ? null : idx)
                        }}
                      >
                        {/* Segment polygons */}
                        {visibility.showShapes &&
                          det.polygons?.map((poly, pi) => (
                            <polygon
                              key={pi}
                              points={poly.map((p) => `${p[0]},${p[1]}`).join(" ")}
                              fill={hexToRgba(color, active ? 0.42 : 0.25)}
                              stroke={color}
                              strokeWidth={Math.max(1.5, sw * 0.75)}
                              strokeLinejoin="round"
                            />
                          ))}

                        {/* OBB or axis-aligned box */}
                        {visibility.showBoxes &&
                          (det.obb && det.obb.length === 4 ? (
                            <polygon
                              points={det.obb
                                .map((p) => `${p[0]},${p[1]}`)
                                .join(" ")}
                              fill={hexToRgba(color, active ? 0.22 : 0.1)}
                              stroke={color}
                              strokeWidth={sw}
                              strokeLinejoin="round"
                            />
                          ) : (
                            <rect
                              x={x1}
                              y={y1}
                              width={boxW}
                              height={boxH}
                              fill={
                                active
                                  ? hexToRgba(color, 0.18)
                                  : "transparent"
                              }
                              stroke={color}
                              strokeWidth={sw}
                            />
                          ))}

                        {/* Pose skeleton & keypoints */}
                        {visibility.showShapes &&
                          det.keypoints &&
                          det.keypoints.length > 0 && (
                            <g>
                              {det.keypoints.length === 17 &&
                                COCO_SKELETON.map(([a, b], si) => {
                                  const pa = det.keypoints![a]
                                  const pb = det.keypoints![b]
                                  if (!pa || !pb || pa[2] < 0.3 || pb[2] < 0.3) {
                                    return null
                                  }
                                  return (
                                    <line
                                      key={si}
                                      x1={pa[0]}
                                      y1={pa[1]}
                                      x2={pb[0]}
                                      y2={pb[1]}
                                      stroke={color}
                                      strokeWidth={Math.max(1.5, sw * 0.75)}
                                    />
                                  )
                                })}
                              {det.keypoints.map(([kx, ky, kc], ki) =>
                                kc >= 0.3 ? (
                                  <circle
                                    key={ki}
                                    cx={kx}
                                    cy={ky}
                                    r={Math.max(3, strokeBase * 1.4)}
                                    fill={color}
                                    stroke="#ffffff"
                                    strokeWidth={Math.max(1, strokeBase * 0.5)}
                                  />
                                ) : null
                              )}
                            </g>
                          )}

                        {/* Label tag */}
                        {visibility.showLabels && (
                          <g>
                            <rect
                              x={tagX}
                              y={tagY}
                              width={tagW}
                              height={tagH}
                              rx={Math.max(2, strokeBase)}
                              fill={color}
                            />
                            <text
                              x={tagX + fontSizeBase * 0.35}
                              y={tagY + fontSizeBase * 1.08}
                              fill="#ffffff"
                              fontSize={fontSizeBase}
                              fontWeight={600}
                              fontFamily="ui-sans-serif, system-ui, sans-serif"
                            >
                              {labelText}
                            </text>
                          </g>
                        )}
                      </g>
                    )
                  })}
                </svg>
              )}
          </div>
        )}

        {/* Classify 任务画布浮层 */}
        {!compareOriginal &&
          item &&
          isClassify &&
          visibility.showLabels &&
          classifications.length > 0 && (
            <div className="pointer-events-none absolute top-4 left-4 z-10 rounded-xl border bg-background/90 px-3.5 py-2.5 shadow-md backdrop-blur-sm">
              <div className="mb-1 text-[11px] font-medium text-muted-foreground">
                分类预测 Top-{Math.min(3, classifications.length)}
              </div>
              <div className="grid gap-1">
                {classifications.slice(0, 3).map((c, idx) => (
                  <div
                    key={c.class_id}
                    className="flex items-center justify-between gap-4 text-xs"
                  >
                    <span
                      className={cn(
                        "font-medium",
                        idx === 0 && "text-primary"
                      )}
                    >
                      #{idx + 1} {c.label}
                    </span>
                    <span className="font-mono tabular-nums text-muted-foreground">
                      {(c.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

        {/* 原图对比状态提示 */}
        {compareOriginal && item && (
          <div className="pointer-events-none absolute top-4 left-1/2 z-10 -translate-x-1/2 rounded-full bg-background/90 px-3 py-1 text-xs font-medium shadow-sm ring-1 ring-border backdrop-blur-sm">
            正在查看原图（隐藏检测叠加层）
          </div>
        )}

        {/* 单图失败浮层 */}
        {item?.status === "error" && item.error && (
          <div className="absolute right-4 bottom-4 left-4 z-10 mx-auto flex max-w-lg items-center justify-between gap-3 rounded-xl border border-destructive/40 bg-background/95 px-4 py-3 text-xs shadow-lg backdrop-blur-sm">
            <div className="flex min-w-0 items-center gap-2 text-destructive">
              <AlertCircle className="size-4 shrink-0" />
              <span className="truncate" title={item.error}>
                {item.error}
              </span>
            </div>
            {onRetryCurrent && (
              <Button
                size="sm"
                variant="outline"
                className="h-7 shrink-0 text-xs"
                onClick={onRetryCurrent}
              >
                <RotateCcw className="size-3" />
                重试
              </Button>
            )}
          </div>
        )}

        {/* 拖拽上传覆盖高亮 */}
        {dragOver && item && (
          <div className="pointer-events-none absolute inset-3 z-20 flex items-center justify-center rounded-xl border-2 border-dashed border-primary bg-primary/10 backdrop-blur-[1px]">
            <div className="rounded-lg bg-background/95 px-4 py-2 text-sm font-medium shadow-md">
              松开即可添加到推理队列并自动识别
            </div>
          </div>
        )}
      </div>

      {/* 底部快捷键提示条 */}
      <div className="flex h-8 shrink-0 items-center justify-between border-t bg-card/80 px-3 text-[11px] text-muted-foreground">
        <div className="flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-1">
            <Kbd>↑</Kbd>
            <Kbd>↓</Kbd> 或 <Kbd>A</Kbd>
            <Kbd>D</Kbd> 切图
          </span>
          <span className="hidden items-center gap-1 sm:flex">
            按住 <Kbd>Space</Kbd> 对比原图
          </span>
          <span className="hidden items-center gap-1 md:flex">
            <Kbd>Ctrl</Kbd>+<Kbd>V</Kbd> 粘贴图片
          </span>
          <span className="hidden lg:inline">滚轮缩放 · 拖拽平移 · 双击适应窗口</span>
        </div>
        {result && (
          <span className="font-mono tabular-nums">
            {result.node_name} · {result.device}
            {result.cold_start
              ? ` · 首次预热 ${Math.round(result.speed.model_load_ms)}ms`
              : " · 热驻留"}
          </span>
        )}
      </div>
    </div>
  )
}
