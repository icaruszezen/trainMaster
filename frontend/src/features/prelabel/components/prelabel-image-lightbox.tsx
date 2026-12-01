import {
  useEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
} from "react"
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  ImageOff,
  RotateCcw,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react"
import { toast } from "sonner"

import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog"
import { Kbd } from "@/components/ui/kbd"
import { Spinner } from "@/components/ui/spinner"
import {
  fileUrl,
  thumbnailUrl,
  type DatasetImage,
} from "@/features/datasets/api"
import { isBrowserNativeImage } from "@/features/datasets/files"
import { formatBytes, formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

const MIN_ZOOM = 0.5
const MAX_ZOOM = 8
const ZOOM_STEP = 1.35

export const FULLSCREEN_DIALOG_CLASS =
  "fixed inset-0 top-0 left-0 flex h-[100dvh] max-h-none w-screen max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none border-0 bg-zinc-950 p-0 text-zinc-100 shadow-none sm:max-w-none"

function clampZoom(value: number) {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round(value * 100) / 100))
}

export type PrelabelImageLightboxProps = {
  datasetId: number
  images: DatasetImage[]
  index: number | null
  onIndexChange: (index: number | null) => void
  total?: number
  hasMore?: boolean
  onLoadMore?: () => Promise<number>
  /** 标题旁的状态徽标（例如 OK 正样本、VLM 参考图、当前测试图）。 */
  renderBadges?: (image: DatasetImage) => ReactNode
  /** 顶栏右侧的操作按钮（例如勾选 OK、设为参考图、选为测试图）。 */
  renderActions?: (image: DatasetImage) => ReactNode
}

/**
 * 智能预标注选图时的全屏高清看图灯箱：
 * - 占满整个视口（100vw × 100dvh），便于排查细微表面缺陷；
 * - 支持滚轮 / 按钮 / 键盘（+ / - / 0）缩放、缩放后拖拽平移、双击切换放大；
 * - 支持 ← / → 切换相邻图片（到末尾自动续加载分页），以及一键切换高清原图。
 */
export function PrelabelImageLightbox({
  datasetId,
  images,
  index,
  onIndexChange,
  total,
  hasMore = false,
  onLoadMore,
  renderBadges,
  renderActions,
}: PrelabelImageLightboxProps) {
  const [loadingMore, setLoadingMore] = useState(false)
  const [useOriginal, setUseOriginal] = useState(false)
  const image = index === null ? undefined : images[index]
  const displayTotal = Math.max(total ?? images.length, images.length)

  const indexRef = useRef(index)
  useEffect(() => {
    indexRef.current = index
  }, [index])

  const canPrev = index !== null && index > 0
  const canNext =
    index !== null && (index < images.length - 1 || (hasMore && Boolean(onLoadMore)))

  const goPrev = () => {
    if (index !== null && index > 0) {
      onIndexChange(index - 1)
    }
  }

  const goNext = async () => {
    if (index === null || loadingMore) return
    if (index < images.length - 1) {
      onIndexChange(index + 1)
      return
    }
    if (hasMore && onLoadMore) {
      setLoadingMore(true)
      try {
        const loaded = await onLoadMore()
        if (indexRef.current === index && index + 1 < loaded) {
          onIndexChange(index + 1)
        }
      } catch (error) {
        toast.error("无法加载下一张图片", {
          description: error instanceof Error ? error.message : undefined,
        })
      } finally {
        setLoadingMore(false)
      }
    }
  }

  // 预加载前后两张大图缩略图，翻图时更顺滑。
  useEffect(() => {
    if (index === null) return
    for (const neighbour of [images[index - 1], images[index + 1]]) {
      if (neighbour) {
        new Image().src = thumbnailUrl(datasetId, neighbour, "lg")
      }
    }
  }, [datasetId, images, index])

  return (
    <Dialog
      open={image !== undefined}
      onOpenChange={(open) => {
        if (!open) {
          onIndexChange(null)
        }
      }}
    >
      <DialogContent
        showCloseButton={false}
        className={FULLSCREEN_DIALOG_CLASS}
      >
        {image && index !== null && (
          <LightboxInner
            key={image.id}
            datasetId={datasetId}
            image={image}
            index={index}
            total={displayTotal}
            canPrev={canPrev}
            canNext={canNext}
            loadingNext={loadingMore}
            useOriginal={useOriginal}
            onToggleOriginal={() => setUseOriginal((prev) => !prev)}
            onPrev={goPrev}
            onNext={() => void goNext()}
            renderBadges={renderBadges}
            renderActions={renderActions}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

type LightboxInnerProps = {
  datasetId: number
  image: DatasetImage
  index: number
  total: number
  canPrev: boolean
  canNext: boolean
  loadingNext: boolean
  useOriginal: boolean
  onToggleOriginal: () => void
  onPrev: () => void
  onNext: () => void
  renderBadges?: (image: DatasetImage) => ReactNode
  renderActions?: (image: DatasetImage) => ReactNode
}

function LightboxInner({
  datasetId,
  image,
  index,
  total,
  canPrev,
  canNext,
  loadingNext,
  useOriginal,
  onToggleOriginal,
  onPrev,
  onNext,
  renderBadges,
  renderActions,
}: LightboxInnerProps) {
  const nativeOriginal = isBrowserNativeImage(image.path)
  const initialSource: "thumbnail" | "original" =
    useOriginal && nativeOriginal ? "original" : "thumbnail"

  const [source, setSource] = useState<"thumbnail" | "original" | "failed">(
    initialSource
  )
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null)
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [dragging, setDragging] = useState(false)
  const stageRef = useRef<HTMLDivElement>(null)
  const dragOriginRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    panX: number
    panY: number
  } | null>(null)

  const effectiveSource =
    source === "failed"
      ? "failed"
      : useOriginal && nativeOriginal
        ? "original"
        : source

  const src =
    effectiveSource === "original"
      ? fileUrl(datasetId, image)
      : thumbnailUrl(datasetId, image, "lg")

  const loaded = loadedSrc === src
  const displayWidth = image.width ?? natural?.w ?? null
  const displayHeight = image.height ?? natural?.h ?? null

  const applyZoom = (nextZoom: number) => {
    const clamped = clampZoom(nextZoom)
    setZoom(clamped)
    if (clamped <= 1) {
      setPan({ x: 0, y: 0 })
    }
  }

  const resetView = () => {
    setZoom(1)
    setPan({ x: 0, y: 0 })
  }

  const callbacksRef = useRef({ onPrev, onNext })
  useEffect(() => {
    callbacksRef.current = { onPrev, onNext }
  })

  // 在弹窗打开期间监听方向键与缩放快捷键，避免刚打开焦点位于 DialogContent 时漏响应。
  useEffect(() => {
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return
      }
      if (event.key === "ArrowLeft") {
        event.preventDefault()
        callbacksRef.current.onPrev()
      } else if (event.key === "ArrowRight") {
        event.preventDefault()
        callbacksRef.current.onNext()
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault()
        setZoom((prev) => clampZoom(prev * ZOOM_STEP))
      } else if (event.key === "-") {
        event.preventDefault()
        setZoom((prev) => {
          const next = clampZoom(prev / ZOOM_STEP)
          if (next <= 1) setPan({ x: 0, y: 0 })
          return next
        })
      } else if (event.key === "0") {
        event.preventDefault()
        setZoom(1)
        setPan({ x: 0, y: 0 })
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [])

  // 使用非 passive 的原生 wheel 监听以阻止背景滚动并平滑缩放。
  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const onWheel = (event: globalThis.WheelEvent) => {
      event.preventDefault()
      const factor = event.deltaY < 0 ? 1.18 : 1 / 1.18
      setZoom((prev) => {
        const next = clampZoom(prev * factor)
        if (next <= 1) setPan({ x: 0, y: 0 })
        return next
      })
    }
    stage.addEventListener("wheel", onWheel, { passive: false })
    return () => stage.removeEventListener("wheel", onWheel)
  }, [])

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (zoom <= 1 || event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    dragOriginRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      panX: pan.x,
      panY: pan.y,
    }
    setDragging(true)
  }

  const handlePointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const origin = dragOriginRef.current
    if (!origin || origin.pointerId !== event.pointerId) return
    setPan({
      x: origin.panX + (event.clientX - origin.startX),
      y: origin.panY + (event.clientY - origin.startY),
    })
  }

  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    const origin = dragOriginRef.current
    if (!origin || origin.pointerId !== event.pointerId) return
    dragOriginRef.current = null
    setDragging(false)
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col outline-none">
      {/* 顶栏 */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-zinc-950/90 px-4 py-2.5">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <DialogTitle
              className="truncate text-sm font-medium text-zinc-50"
              title={image.path}
            >
              {image.file_name}
            </DialogTitle>
            {renderBadges?.(image)}
          </div>
          <DialogDescription className="mt-0.5 flex flex-wrap items-center gap-x-2.5 text-xs text-zinc-400 tabular-nums">
            <span>
              第 {formatNumber(index + 1)} / {formatNumber(total)} 张
            </span>
            {displayWidth && displayHeight ? (
              <span>
                {formatNumber(displayWidth)} × {formatNumber(displayHeight)}
              </span>
            ) : null}
            <span>{formatBytes(image.size_bytes)}</span>
          </DialogDescription>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {renderActions?.(image)}

          <div className="mx-1 hidden h-5 w-px bg-white/15 sm:block" aria-hidden />

          <div className="flex items-center rounded-md border border-white/15 bg-white/5 p-0.5">
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              className="text-zinc-200 hover:bg-white/10 hover:text-white"
              onClick={() => applyZoom(zoom / ZOOM_STEP)}
              disabled={zoom <= MIN_ZOOM}
              aria-label="缩小"
              title="缩小 (-)"
            >
              <ZoomOut className="size-3.5" />
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              className="h-6 min-w-14 px-1.5 text-xs text-zinc-200 tabular-nums hover:bg-white/10 hover:text-white"
              onClick={resetView}
              title="重置为适应屏幕 (0)"
            >
              {zoom === 1 && pan.x === 0 && pan.y === 0
                ? "适应"
                : `${Math.round(zoom * 100)}%`}
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              className="text-zinc-200 hover:bg-white/10 hover:text-white"
              onClick={() => applyZoom(zoom * ZOOM_STEP)}
              disabled={zoom >= MAX_ZOOM}
              aria-label="放大"
              title="放大 (+)"
            >
              <ZoomIn className="size-3.5" />
            </Button>
            {(zoom !== 1 || pan.x !== 0 || pan.y !== 0) && (
              <Button
                type="button"
                variant="ghost"
                size="icon-xs"
                className="text-zinc-200 hover:bg-white/10 hover:text-white"
                onClick={resetView}
                aria-label="复位缩放"
                title="复位 (0)"
              >
                <RotateCcw className="size-3.5" />
              </Button>
            )}
          </div>

          {nativeOriginal && (
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={onToggleOriginal}
              className={cn(
                "border border-white/15 text-xs hover:bg-white/15 hover:text-white",
                useOriginal
                  ? "border-primary/60 bg-primary/25 text-white"
                  : "bg-white/5 text-zinc-200"
              )}
              title="切换查看无损原图或快速大图缩略图"
            >
              {useOriginal ? "原图高清" : "加载原图"}
            </Button>
          )}

          <Button
            variant="ghost"
            size="xs"
            asChild
            className="hidden border border-white/15 bg-white/5 text-xs text-zinc-200 hover:bg-white/15 hover:text-white md:inline-flex"
          >
            <a
              href={fileUrl(datasetId, image)}
              target="_blank"
              rel="noopener noreferrer"
            >
              <ExternalLink className="size-3.5" />
              新窗口
            </a>
          </Button>

          <DialogClose asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              className="text-zinc-200 hover:bg-white/15 hover:text-white"
              aria-label="关闭全屏查看"
              title="关闭 (Esc)"
            >
              <X className="size-4" />
            </Button>
          </DialogClose>
        </div>
      </header>

      {/* 全屏图片舞台 */}
      <div
        ref={stageRef}
        className={cn(
          "relative flex min-h-0 flex-1 items-center justify-center overflow-hidden p-4 select-none sm:p-6",
          zoom > 1
            ? dragging
              ? "cursor-grabbing"
              : "cursor-grab"
            : "cursor-zoom-in"
        )}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={() => {
          if (zoom > 1) {
            resetView()
          } else {
            applyZoom(2.5)
          }
        }}
      >
        {effectiveSource === "failed" ? (
          <div className="flex flex-col items-center gap-2 text-sm text-zinc-400">
            <ImageOff className="size-9" />
            <span>无法在浏览器中显示该图片</span>
          </div>
        ) : (
          <>
            {!loaded && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <Spinner className="size-6 text-zinc-300" />
              </div>
            )}
            <img
              src={src}
              alt={image.file_name}
              decoding="async"
              draggable={false}
              style={{
                transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
                imageOrientation: "none",
              }}
              onLoad={(event) => {
                const el = event.currentTarget
                if (el.naturalWidth > 0 && el.naturalHeight > 0) {
                  setNatural({ w: el.naturalWidth, h: el.naturalHeight })
                }
                setLoadedSrc(src)
              }}
              onError={() => {
                if (effectiveSource === "thumbnail" && nativeOriginal) {
                  setSource("original")
                } else {
                  setSource("failed")
                }
              }}
              className={cn(
                "size-full object-contain transition-opacity duration-150",
                loaded ? "opacity-100" : "opacity-0"
              )}
            />
          </>
        )}

        <Button
          type="button"
          variant="outline"
          size="icon"
          className="absolute top-1/2 left-3 z-10 -translate-y-1/2 rounded-full border-white/15 bg-zinc-900/80 text-zinc-100 shadow-lg backdrop-blur hover:bg-zinc-800 hover:text-white disabled:opacity-30"
          onClick={(e) => {
            e.stopPropagation()
            onPrev()
          }}
          onDoubleClick={(e) => e.stopPropagation()}
          disabled={!canPrev}
          aria-label="上一张"
        >
          <ChevronLeft className="size-5" />
        </Button>

        <Button
          type="button"
          variant="outline"
          size="icon"
          className="absolute top-1/2 right-3 z-10 -translate-y-1/2 rounded-full border-white/15 bg-zinc-900/80 text-zinc-100 shadow-lg backdrop-blur hover:bg-zinc-800 hover:text-white disabled:opacity-30"
          onClick={(e) => {
            e.stopPropagation()
            onNext()
          }}
          onDoubleClick={(e) => e.stopPropagation()}
          disabled={!canNext || loadingNext}
          aria-label="下一张"
        >
          {loadingNext ? <Spinner /> : <ChevronRight className="size-5" />}
        </Button>
      </div>

      {/* 底栏路径与快捷键提示 */}
      <footer className="flex h-9 shrink-0 items-center justify-between gap-4 border-t border-white/10 bg-zinc-950/90 px-4 text-xs text-zinc-400">
        <span className="min-w-0 truncate font-mono" title={image.path}>
          {image.path}
        </span>
        <div className="hidden shrink-0 items-center gap-3 sm:flex">
          <span className="inline-flex items-center gap-1">
            <Kbd className="border-white/15 bg-white/10 text-zinc-200">←</Kbd>
            <Kbd className="border-white/15 bg-white/10 text-zinc-200">→</Kbd>
            切换
          </span>
          <span>滚轮 / 双击缩放</span>
          <span className="inline-flex items-center gap-1">
            <Kbd className="border-white/15 bg-white/10 text-zinc-200">0</Kbd>
            适应
          </span>
          <span className="inline-flex items-center gap-1">
            <Kbd className="border-white/15 bg-white/10 text-zinc-200">Esc</Kbd>
            关闭
          </span>
        </div>
      </footer>
    </div>
  )
}
