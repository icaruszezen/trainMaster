import {
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type Ref,
} from "react"
import { ImageOff } from "lucide-react"

import { Spinner } from "@/components/ui/spinner"
import {
  finishPanDrag,
  resolveCanvasHover,
  resolvePrimaryPointerAction,
  resolveSecondaryPointerAction,
  stepPanDrag,
  type PanDrag,
} from "@/features/annotation/canvas-interaction"
import type { EditorObject } from "@/features/annotation/document"
import {
  boxFromPoints,
  boxHeight,
  boxToScreen,
  boxWidth,
  cancelsPointerDown,
  clamp,
  fitBox,
  fitViewport,
  handlePoint,
  hitCandidates,
  moveBox,
  pinchState,
  resizeBox,
  resizeGrabOffset,
  revealBox,
  sameBox,
  scaleLimits,
  screenAnchor,
  squarePoint,
  toImage,
  visibleHandles,
  wheelZoomFactor,
  zoomAt,
  zoomTo,
  type Box,
  type Handle,
  type OverlayAnchor,
  type Point,
  type Size,
  type Viewport,
} from "@/features/annotation/geometry"
import { isTypingTarget, type Tool } from "@/features/annotation/shortcuts"
import { isBrowserNativeImage } from "@/features/datasets/files"
import { readableTextColor } from "@/features/datasets/label-colors"
import { useElementSize } from "@/hooks/use-element-size"
import { cn } from "@/lib/utils"

/** 拖动超过这个距离（屏幕像素）才算拖动，否则是单击（两次单击画框）。 */
const DRAG_THRESHOLD = 4
/** 点中框的容差（屏幕像素），方便点中很细的框。 */
const HIT_TOLERANCE = 4
/** 目标太多时不画类别名称，避免遮挡图片、拖慢页面。 */
const MAX_LABELED_OBJECTS = 300
/** 放大到这个倍数以上时按像素显示（不做平滑），便于对齐缺陷边缘。 */
const PIXELATED_SCALE = 4
const ZOOM_STEP = 1.25

const sameViewport = (a: Viewport, b: Viewport) =>
  a.x === b.x && a.y === b.y && a.scale === b.scale

/** 事件是否发生在叠加的浮层（`data-canvas-overlay`）里：其中的滚轮、手势不缩放画布。 */
const inOverlay = (target: EventTarget | null) =>
  target instanceof Element && target.closest("[data-canvas-overlay]") !== null

/**
 * Safari 的触控板捏合事件（`gesturestart` / `gesturechange` / `gestureend`），
 * TypeScript 的 DOM 类型中没有，这里只声明用到的字段。
 */
type SafariGestureEvent = UIEvent & {
  /** 相对手势开始时的缩放倍数。 */
  scale: number
  clientX: number
  clientY: number
}

export type ImageAdjustments = { brightness: number; contrast: number }

/** 画布显示的图片：路径决定能否在浏览器中直接显示原图，文件名用于说明。 */
export type CanvasImage = { path: string; file_name: string }

/**
 * 只用于对照、不能编辑的框（如审图时模型原始的识别框）：细虚线，点不中；
 * `label` 只在突出显示时显示。
 */
export type ReferenceBox = Box & { key: string; name: string; label: string }

export type CanvasHandle = {
  zoom: (direction: 1 | -1) => void
  fit: () => void
  actualSize: () => void
  zoomToBox: (box: Box) => void
  /** 框不在视口内时平移过去（Tab 选中时）。 */
  reveal: (box: Box) => void
  /** 取消正在画的框；没有在画时返回 false。 */
  cancelDrawing: () => boolean
}

type Drag =
  | PanDrag
  | {
      kind: "pinch"
      ids: [number, number]
      startDistance: number
      startCenter: Point
      origin: Viewport
    }
  | {
      kind: "draw"
      /**
       * 按下的指针；两次单击模式中第一次单击松开后为 null，第二次按下时又是
       * 这个指针（松开时完成）。
       */
      pointerId: number | null
      anchor: Point
      current: Point
      startScreen: Point
      /** 两次单击模式：第一次单击定下一个角，第二次单击完成。 */
      click: boolean
    }
  | {
      kind: "move"
      pointerId: number
      uid: string
      start: Point
      startScreen: Point
      original: Box
      box: Box
      moved: boolean
      /** 按下前它就是选中的框：没有拖动时再次单击依次选中重叠的框。 */
      wasSelected: boolean
      candidates: string[]
    }
  | {
      kind: "resize"
      pointerId: number
      uid: string
      handle: Handle
      /** 按下时手柄控制的边与指针的偏移（屏幕像素），见 `resizeGrabOffset`。 */
      offset: Point
      original: Box
      box: Box
    }

export type CanvasHeatmapLayer = {
  url: string
  mode: "overlay" | "heatmap"
  opacity: number
}

type AnnotationCanvasProps = {
  ref?: Ref<CanvasHandle>
  image: CanvasImage
  /** 原图的地址（浏览器能直接显示的格式才加载）。 */
  fileUrl: string
  /** 大缩略图（`lg`）的地址：先显示它，原图载入后换成原图。 */
  thumbnailUrl: string
  /** 原图尺寸（来自索引）；未知时加载原图读取。 */
  size: Size | null
  objects: EditorObject[]
  selected: string | null
  tool: Tool
  readOnly: boolean
  colorFor: (name: string) => string
  /** 显示框；隐藏（H）时框也不能点中、拖动。 */
  showBoxes: boolean
  showLabels: boolean
  /** 正在悬停的框（如在目标列表中），突出显示。 */
  highlight: string | null
  /** 框的类别名称后面附加的文字（按 uid，如审图时模型给出的置信度）。 */
  labelDetails?: ReadonlyMap<string, string>
  /** 对照框（见 {@link ReferenceBox}），画在标注框下面。 */
  references?: readonly ReferenceBox[]
  /** 突出显示的对照框（`key`），显示它的 `label`。 */
  highlightReference?: string | null
  /** 异常检测模型生成的像素级热力图叠层，与原图保持同一视口缩放与平移。 */
  heatmapLayer?: CanvasHeatmapLayer | null
  /**
   * 刚画好、正在选择类别的框（选好后才加入，见类别选择框）：与正在画的框一样
   * 用虚线显示，选择时看得到框住了什么。
   */
  pendingBox?: Box | null
  adjustments: ImageAdjustments
  /** 切换图片时沿用的视口（同尺寸的图片保持缩放与位置）。 */
  initialViewport: Viewport | null
  onViewportChange: (viewport: Viewport) => void
  onSizeKnown: (size: Size) => void
  onSelect: (uid: string | null) => void
  onCreate: (box: Box) => void
  /** 画的框太小（宽或高不足 1 像素）被丢弃。 */
  onRejectBox: () => void
  onCommitBox: (uid: string, box: Box) => void
  /**
   * 叠加在画布上的内容（如类别选择框），相对画布定位；`anchor` 给出框在画布上
   * 的位置与画布尺寸。浮层内的滚轮、手势不缩放画布。
   */
  overlay?: (anchor: (box: Box) => OverlayAnchor | null) => ReactNode
}

type ImageLoad = "loading" | "ok" | "error"

/**
 * 标注画布：显示图片与标注框，画框、选中、拖动、缩放框，滚轮 / 双指缩放，
 * 拖动平移。坐标换算见 `geometry.ts`；框列表的修改通过回调交给页面（记入
 * 撤销历史）。按图片 id 挂载（`key`），切换图片时状态重置。
 */
export function AnnotationCanvas({
  ref,
  image,
  fileUrl,
  thumbnailUrl,
  size,
  objects,
  selected,
  tool,
  readOnly,
  colorFor,
  showBoxes,
  showLabels,
  highlight,
  labelDetails,
  references,
  highlightReference = null,
  heatmapLayer = null,
  pendingBox,
  adjustments,
  initialViewport,
  onViewportChange,
  onSizeKnown,
  onSelect,
  onCreate,
  onRejectBox,
  onCommitBox,
  overlay,
}: AnnotationCanvasProps) {
  const [containerRef, container] = useElementSize<HTMLDivElement>()
  const native = isBrowserNativeImage(image.path)
  const [thumb, setThumb] = useState<ImageLoad>("loading")
  const [original, setOriginal] = useState<ImageLoad>(
    native ? "loading" : "error"
  )
  const [natural, setNatural] = useState<Size | null>(null)
  const imageSize = size ?? natural
  const imageWidth = imageSize?.width ?? 0
  const imageHeight = imageSize?.height ?? 0

  // 用户缩放 / 平移之前跟随容器尺寸自动适应窗口。
  const [userViewport, setUserViewport] = useState<Viewport | null>(
    initialViewport
  )
  const ready = imageSize !== null && container.width > 0
  const fitted = useMemo(
    () =>
      imageWidth > 0 && container.width > 0
        ? fitViewport({ width: imageWidth, height: imageHeight }, container)
        : null,
    [imageWidth, imageHeight, container]
  )
  const viewport: Viewport | null = ready ? (userViewport ?? fitted) : null
  const limits = useMemo(
    () =>
      imageWidth > 0 && container.width > 0
        ? scaleLimits({ width: imageWidth, height: imageHeight }, container)
        : { min: 0.01, max: 32 },
    [imageWidth, imageHeight, container]
  )

  const [drag, setDrag] = useState<Drag | null>(null)
  const [hover, setHover] = useState<Point | null>(null)
  const [spaceHeld, setSpaceHeld] = useState(false)
  const [altHeld, setAltHeld] = useState(false)
  const pointers = useRef(new Map<number, Point>())

  // 换成其它工具或变为只读时取消正在画的框（包括两次单击画框中等待第二次
  // 单击的框，以及中途被右键平移暂停的画框），否则之后的单击会把它画完。
  const canDraw = tool === "rect" && !readOnly
  const [couldDraw, setCouldDraw] = useState(canDraw)
  if (couldDraw !== canDraw) {
    setCouldDraw(canDraw)
    if (!canDraw) {
      if (drag?.kind === "draw") {
        setDrag(null)
      } else if (drag?.kind === "pan" && drag.resumeDraw !== null) {
        setDrag({ ...drag, resumeDraw: null })
      }
    }
  }

  // 右键拖动平移期间若指针移出画布外再松开，Windows Chrome / Edge WebView2 会在
  // 画布外元素上触发 contextmenu；在拖动期间及松手后短暂拦截一次窗口级 contextmenu，
  // 避免工具栏或侧边栏意外弹出原生右键菜单。
  const contextMenuGuard = useRef<{
    active: boolean
    armedUntilRelease: boolean
    timer: number | null
    handler: ((event: MouseEvent) => void) | null
  }>({
    active: false,
    armedUntilRelease: false,
    timer: null,
    handler: null,
  })

  const clearContextMenuGuard = useCallback(() => {
    const guard = contextMenuGuard.current
    if (guard.timer !== null) {
      window.clearTimeout(guard.timer)
      guard.timer = null
    }
    if (guard.handler) {
      window.removeEventListener("contextmenu", guard.handler, true)
      guard.handler = null
    }
    guard.active = false
    guard.armedUntilRelease = false
  }, [])

  const armContextMenuGuard = useCallback(() => {
    const guard = contextMenuGuard.current
    if (guard.timer !== null) {
      window.clearTimeout(guard.timer)
      guard.timer = null
    }
    guard.active = true
    guard.armedUntilRelease = false
    if (!guard.handler) {
      const handler = (event: MouseEvent) => {
        event.preventDefault()
        if (guard.armedUntilRelease) {
          clearContextMenuGuard()
        }
      }
      guard.handler = handler
      window.addEventListener("contextmenu", handler, true)
    }
  }, [clearContextMenuGuard])

  const releaseContextMenuGuard = useCallback(() => {
    const guard = contextMenuGuard.current
    if (!guard.active) {
      return
    }
    guard.armedUntilRelease = true
    if (guard.timer !== null) {
      window.clearTimeout(guard.timer)
    }
    guard.timer = window.setTimeout(clearContextMenuGuard, 150)
  }, [clearContextMenuGuard])

  useEffect(() => clearContextMenuGuard, [clearContextMenuGuard])

  // 给非 React 事件（滚轮）读取的最新值。
  const latest = useRef({ viewport, limits })
  useEffect(() => {
    latest.current = { viewport, limits }
  })

  useEffect(() => {
    if (viewport) {
      onViewportChange(viewport)
    }
  }, [viewport, onViewportChange])

  // 打开图片时（刚进入编辑器、用快捷键切换图片后）焦点不在任何元素上就让画布
  // 获得焦点，Tab 随即可以依次选中框。焦点在输入框、对话框、图片列表等处时不
  // 抢走它。画布不是输入控件，获得焦点不会弹出屏幕键盘，也不滚动页面。
  useEffect(() => {
    const focused = document.activeElement
    if (focused === null || focused === document.body) {
      containerRef.current?.focus({ preventScroll: true })
    }
  }, [containerRef])

  // 滚轮缩放：需要非被动监听才能阻止浏览器缩放整个页面。
  useEffect(() => {
    const element = containerRef.current
    if (!element) {
      return
    }
    const onWheel = (event: WheelEvent) => {
      if (inOverlay(event.target)) {
        // 浮层（如类别选择框）照常滚动；捏合（Ctrl+滚轮）仍不缩放整个页面。
        if (event.ctrlKey) {
          event.preventDefault()
        }
        return
      }
      event.preventDefault()
      const { viewport: current, limits: currentLimits } = latest.current
      if (!current) {
        return
      }
      const rect = element.getBoundingClientRect()
      const anchor = {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top,
      }
      if (event.shiftKey && !event.ctrlKey) {
        // Shift+滚轮：横向平移。
        const delta = event.deltaY || event.deltaX
        setUserViewport({ ...current, x: current.x - delta })
        return
      }
      setUserViewport(
        zoomAt(
          current,
          wheelZoomFactor(event.deltaY, event.deltaMode),
          anchor,
          currentLimits
        )
      )
    }

    // Safari（macOS）的触控板捏合不产生 Ctrl+滚轮，而是 gesture* 事件：阻止
    // 页面缩放，以手势开始的位置为中心按手势的倍数缩放图片。触屏上的双指缩放
    // 由指针事件处理（此时已有两个按下的指针），这里不重复处理。
    let gesture: { origin: Viewport; anchor: Point } | null = null
    const onGestureStart = (event: Event) => {
      event.preventDefault()
      gesture = null
      const current = latest.current.viewport
      if (!current || inOverlay(event.target) || pointers.current.size >= 2) {
        return
      }
      const { clientX, clientY } = event as SafariGestureEvent
      const rect = element.getBoundingClientRect()
      gesture = {
        origin: current,
        anchor: { x: clientX - rect.left, y: clientY - rect.top },
      }
    }
    const onGestureChange = (event: Event) => {
      event.preventDefault()
      const { scale } = event as SafariGestureEvent
      if (gesture && Number.isFinite(scale) && scale > 0) {
        setUserViewport(
          zoomAt(gesture.origin, scale, gesture.anchor, latest.current.limits)
        )
      }
    }
    const onGestureEnd = (event: Event) => {
      event.preventDefault()
      gesture = null
    }
    const gestures = "ongesturestart" in window
    const options = { passive: false }
    element.addEventListener("wheel", onWheel, options)
    if (gestures) {
      element.addEventListener("gesturestart", onGestureStart, options)
      element.addEventListener("gesturechange", onGestureChange, options)
      element.addEventListener("gestureend", onGestureEnd, options)
    }
    return () => {
      element.removeEventListener("wheel", onWheel)
      if (gestures) {
        element.removeEventListener("gesturestart", onGestureStart)
        element.removeEventListener("gesturechange", onGestureChange)
        element.removeEventListener("gestureend", onGestureEnd)
      }
    }
  }, [containerRef])

  // 按住空格平移；画框模式下按住 Alt 忽略已有框与手柄，强制画嵌套/重叠框。
  useEffect(() => {
    const isAltKey = (event: KeyboardEvent) =>
      event.key === "Alt" ||
      event.code === "AltLeft" ||
      event.code === "AltRight"
    const onKeyDown = (event: KeyboardEvent) => {
      if (isAltKey(event)) {
        if (!isTypingTarget(event.target) && !event.repeat) {
          setAltHeld(true)
        }
        return
      }
      if (
        event.code !== "Space" ||
        isTypingTarget(event.target) ||
        // 焦点在按钮等控件上时空格是“按下”它。
        (event.target instanceof Element &&
          event.target.closest(
            'button, a, [role="button"], [role="checkbox"], [role="switch"], [role="tab"], [role="radio"]'
          ))
      ) {
        return
      }
      event.preventDefault() // 不滚动页面、不触发焦点所在的按钮
      if (!event.repeat) {
        setSpaceHeld(true)
      }
    }
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === "Space") {
        setSpaceHeld(false)
      } else if (isAltKey(event)) {
        setAltHeld(false)
      }
    }
    const onBlur = () => {
      setSpaceHeld(false)
      setAltHeld(false)
      pointers.current.clear()
      releaseContextMenuGuard()
      setDrag((current) => {
        if (current?.kind !== "pan") {
          return current
        }
        if (current.pending || !current.resumeDraw) {
          return null
        }
        return {
          kind: "draw",
          pointerId: null,
          click: true,
          ...current.resumeDraw,
        }
      })
    }
    window.addEventListener("keydown", onKeyDown)
    window.addEventListener("keyup", onKeyUp)
    window.addEventListener("blur", onBlur)
    return () => {
      window.removeEventListener("keydown", onKeyDown)
      window.removeEventListener("keyup", onKeyUp)
      window.removeEventListener("blur", onBlur)
    }
  }, [releaseContextMenuGuard])

  const center = () => ({ x: container.width / 2, y: container.height / 2 })

  useImperativeHandle(ref, () => ({
    zoom: (direction) => {
      if (viewport) {
        setUserViewport(
          zoomAt(
            viewport,
            direction === 1 ? ZOOM_STEP : 1 / ZOOM_STEP,
            center(),
            limits
          )
        )
      }
    },
    fit: () => setUserViewport(null),
    actualSize: () => {
      if (viewport) {
        setUserViewport(zoomTo(viewport, 1, center(), limits))
      }
    },
    zoomToBox: (box) => {
      if (ready) {
        setUserViewport(fitBox(box, container, limits))
      }
    },
    reveal: (box) => {
      if (viewport) {
        const next = revealBox(viewport, box, container, limits)
        if (next !== viewport) {
          setUserViewport(next)
        }
      }
    },
    cancelDrawing: () => {
      if (drag?.kind === "draw") {
        setDrag(null)
        return true
      }
      if (drag?.kind === "pan" && drag.resumeDraw !== null) {
        setDrag({ ...drag, resumeDraw: null })
        return true
      }
      return false
    },
  }))

  // 可以点中的框：隐藏所有框时没有。
  const hittable = (list: EditorObject[]) => (showBoxes ? list : [])

  const selectedObject =
    selected === null
      ? undefined
      : objects.find((object) => object.uid === selected)
  const editableSelection =
    !readOnly && showBoxes && selectedObject ? selectedObject : undefined

  const local = (event: { clientX: number; clientY: number }) => {
    const rect = containerRef.current?.getBoundingClientRect()
    return rect
      ? { x: event.clientX - rect.left, y: event.clientY - rect.top }
      : { x: event.clientX, y: event.clientY }
  }

  const finishDraw = (anchor: Point, current: Point) => {
    if (!imageSize) {
      return
    }
    const box = boxFromPoints(anchor, current, imageSize)
    setDrag(null)
    if (box) {
      onCreate(box)
    } else {
      onRejectBox()
    }
  }

  const drawPoint = (anchor: Point, point: Point, square: boolean) =>
    square ? squarePoint(anchor, point) : point

  const endPan = (pan: PanDrag, screen: Point | null, shiftKey: boolean) => {
    if (pan.rightButton) {
      releaseContextMenuGuard()
    }
    const currentViewport = viewport ?? pan.origin
    const result = finishPanDrag(pan, screen, currentViewport, shiftKey)
    switch (result.kind) {
      case "cancelDraw":
        setDrag(null)
        return
      case "resumeDraw":
        if (!sameViewport(result.viewport, currentViewport)) {
          setUserViewport(result.viewport)
        }
        setDrag({
          kind: "draw",
          pointerId: null,
          click: true,
          ...result.draw,
        })
        return
      case "end":
        if (
          result.viewport &&
          !sameViewport(result.viewport, currentViewport)
        ) {
          setUserViewport(result.viewport)
        }
        setDrag(null)
        return
    }
  }

  const onMouseDown = (event: ReactMouseEvent<HTMLDivElement>) => {
    // 类别选择浮层正打开时，在画布上按右键拖动不抢走浮层输入框焦点，避免触发
    // onBlur 关闭浮层、丢弃刚画好的框。
    if (
      event.button === 2 &&
      !inOverlay(event.target) &&
      inOverlay(document.activeElement)
    ) {
      event.preventDefault()
    }
  }

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!viewport || !imageSize || inOverlay(event.target)) {
      return
    }
    const element = event.currentTarget
    const preserveOverlayFocus =
      event.button === 2 && inOverlay(document.activeElement)
    if (preserveOverlayFocus) {
      event.preventDefault()
    } else {
      // 让输入框等失去焦点，快捷键随即生效。
      element.focus({ preventScroll: true })
    }
    // 触屏与触控笔：不再产生松开之后才派发的兼容鼠标事件，否则短拖动画好框后
    // 弹出的类别选择框会被随后的 mousedown 关掉（画布已在上面获得焦点）。
    if (cancelsPointerDown(event.pointerType)) {
      event.preventDefault()
    }
    const screen = local(event)
    pointers.current.set(event.pointerId, screen)

    if (event.pointerType === "touch" && pointers.current.size === 2) {
      // 第二根手指：改为双指缩放，放弃第一根手指开始的操作。
      const [a, b] = [...pointers.current.entries()]
      const pinch = pinchState(a[1], b[1])
      element.setPointerCapture(event.pointerId)
      setDrag({
        kind: "pinch",
        ids: [a[0], b[0]],
        startDistance: Math.max(1, pinch.distance),
        startCenter: pinch.center,
        origin: viewport,
      })
      return
    }
    if (event.pointerType === "touch" && pointers.current.size > 2) {
      return
    }

    const startPan = (
      options: {
        rightButton?: boolean
        pending?: boolean
        resumeDraw?: PanDrag["resumeDraw"]
      } = {}
    ) => {
      const rightButton = options.rightButton ?? false
      if (rightButton) {
        armContextMenuGuard()
      }
      element.setPointerCapture(event.pointerId)
      setDrag({
        kind: "pan",
        pointerId: event.pointerId,
        start: screen,
        origin: viewport,
        rightButton,
        pending: options.pending ?? false,
        resumeDraw: options.resumeDraw ?? null,
      })
    }

    if (event.button === 2) {
      // 右键：全模式平移画布；两次单击画框中途按 4px 阈值区分轻点取消与拖动平移后继续画框。
      const secondary = resolveSecondaryPointerAction(drag)
      if (secondary.kind === "pan") {
        event.preventDefault()
        startPan({
          rightButton: true,
          pending: secondary.pending,
          resumeDraw: secondary.resumeDraw,
        })
      }
      return
    }
    if (event.button === 1 || spaceHeld || tool === "pan") {
      event.preventDefault()
      startPan()
      return
    }
    if (event.button !== 0) {
      return
    }

    const point = toImage(viewport, screen)
    const action = resolvePrimaryPointerAction({
      viewport,
      screen,
      point,
      objects: hittable(objects),
      selected,
      editableSelection,
      canDraw,
      awaitingSecondClick: drag?.kind === "draw" && drag.click,
      altKey: event.altKey,
      hitTolerance: HIT_TOLERANCE,
    })

    switch (action.kind) {
      case "finishClickDraw":
        // 两次单击画框的第二次单击：松开时完成（见 onPointerUp）。按下时就完成的话，
        // 画好框后弹出的类别选择框刚获得焦点，随后的 mousedown 就把焦点移回画布、
        // 关掉了它，框也随之丢弃。按下同样取消（触屏与触控笔在上面已经取消，见
        // cancelsPointerDown）。
        if (drag?.kind === "draw") {
          event.preventDefault()
          element.setPointerCapture(event.pointerId)
          setDrag({
            ...drag,
            pointerId: event.pointerId,
            current: drawPoint(drag.anchor, point, event.shiftKey),
          })
        }
        return
      case "resize":
        if (editableSelection) {
          element.setPointerCapture(event.pointerId)
          setDrag({
            kind: "resize",
            pointerId: event.pointerId,
            uid: action.uid,
            handle: action.handle,
            offset: resizeGrabOffset(
              viewport,
              editableSelection,
              action.handle,
              screen
            ),
            original: editableSelection,
            box: editableSelection,
          })
        }
        return
      case "draw":
        element.setPointerCapture(event.pointerId)
        setDrag({
          kind: "draw",
          pointerId: event.pointerId,
          anchor: point,
          current: point,
          startScreen: screen,
          click: false,
        })
        return
      case "pan":
        onSelect(null)
        startPan()
        return
      case "move": {
        if (action.uid !== selected) {
          onSelect(action.uid)
        }
        const object = objects.find((o) => o.uid === action.uid)
        if (!object) {
          return
        }
        element.setPointerCapture(event.pointerId)
        setDrag({
          kind: "move",
          pointerId: event.pointerId,
          uid: action.uid,
          start: point,
          startScreen: screen,
          original: object,
          box: object,
          moved: false,
          wasSelected: action.wasSelected,
          candidates: action.candidates,
        })
        return
      }
    }
  }

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const screen = local(event)
    if (pointers.current.has(event.pointerId)) {
      pointers.current.set(event.pointerId, screen)
    }
    if (event.pointerType !== "touch") {
      setHover(screen)
      if (event.altKey !== altHeld) {
        setAltHeld(event.altKey)
      }
    }
    if (!drag || !viewport || !imageSize) {
      return
    }
    const point = toImage(viewport, screen)
    switch (drag.kind) {
      case "pan":
        if (drag.pointerId === event.pointerId) {
          if (
            drag.rightButton &&
            event.pointerType === "mouse" &&
            (event.buttons & 2) === 0
          ) {
            pointers.current.delete(event.pointerId)
            endPan(drag, null, event.shiftKey)
            return
          }
          const step = stepPanDrag(drag, screen, DRAG_THRESHOLD)
          if (step.drag !== drag) {
            setDrag(step.drag)
          }
          if (step.viewport && !sameViewport(step.viewport, viewport)) {
            setUserViewport(step.viewport)
          }
        }
        return
      case "pinch": {
        const a = pointers.current.get(drag.ids[0])
        const b = pointers.current.get(drag.ids[1])
        if (!a || !b) {
          return
        }
        const pinch = pinchState(a, b)
        const scale = clamp(
          drag.origin.scale * (pinch.distance / drag.startDistance),
          limits.min,
          limits.max
        )
        const anchor = toImage(drag.origin, drag.startCenter)
        setUserViewport({
          scale,
          x: pinch.center.x - anchor.x * scale,
          y: pinch.center.y - anchor.y * scale,
        })
        return
      }
      case "draw":
        if (drag.pointerId === null || drag.pointerId === event.pointerId) {
          setDrag({
            ...drag,
            current: drawPoint(drag.anchor, point, event.shiftKey),
          })
        }
        return
      case "move": {
        if (drag.pointerId !== event.pointerId) {
          return
        }
        const moved =
          drag.moved ||
          Math.hypot(
            screen.x - drag.startScreen.x,
            screen.y - drag.startScreen.y
          ) > 2
        if (!moved) {
          return
        }
        setDrag({
          ...drag,
          moved,
          box: readOnly
            ? drag.original
            : moveBox(
                drag.original,
                point.x - drag.start.x,
                point.y - drag.start.y,
                imageSize
              ),
        })
        return
      }
      case "resize":
        if (drag.pointerId === event.pointerId) {
          // 边随指针移动的距离移动（不跳到指针处）。
          const grabbed = toImage(viewport, {
            x: screen.x + drag.offset.x,
            y: screen.y + drag.offset.y,
          })
          setDrag({
            ...drag,
            box: resizeBox(drag.original, drag.handle, grabbed, imageSize),
          })
        }
        return
    }
  }

  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    pointers.current.delete(event.pointerId)
    if (!drag) {
      return
    }
    switch (drag.kind) {
      case "pan":
        if (drag.pointerId === event.pointerId) {
          endPan(drag, local(event), event.shiftKey)
        }
        return
      case "pinch":
        if (drag.ids.includes(event.pointerId)) {
          setDrag(null)
        }
        return
      case "draw": {
        if (drag.pointerId !== event.pointerId) {
          return
        }
        if (drag.click) {
          finishDraw(drag.anchor, drag.current) // 两次单击画框的第二次单击
          return
        }
        const screen = local(event)
        const dragged =
          Math.hypot(
            screen.x - drag.startScreen.x,
            screen.y - drag.startScreen.y
          ) > DRAG_THRESHOLD
        if (dragged) {
          finishDraw(drag.anchor, drag.current)
        } else if (event.pointerType === "touch") {
          setDrag(null) // 触屏上轻点不开始画框，避免误触
        } else {
          setDrag({ ...drag, pointerId: null, click: true })
        }
        return
      }
      case "move":
        if (drag.pointerId !== event.pointerId) {
          return
        }
        setDrag(null)
        if (drag.moved) {
          if (!sameBox(drag.box, drag.original)) {
            onCommitBox(drag.uid, drag.box)
          }
        } else if (drag.wasSelected && drag.candidates.length > 1) {
          // 再次单击同一处：依次选中下面重叠的框。
          const index = drag.candidates.indexOf(drag.uid)
          onSelect(drag.candidates[(index + 1) % drag.candidates.length])
        }
        return
      case "resize":
        if (drag.pointerId !== event.pointerId) {
          return
        }
        setDrag(null)
        if (!sameBox(drag.box, drag.original)) {
          onCommitBox(drag.uid, drag.box)
        }
        return
    }
  }

  const onPointerCancel = (event: ReactPointerEvent<HTMLDivElement>) => {
    pointers.current.delete(event.pointerId)
    if (drag?.kind === "pan" && drag.pointerId === event.pointerId) {
      endPan(drag, null, false)
      return
    }
    if (drag && drag.kind !== "draw") {
      setDrag(null)
    } else if (drag?.kind === "draw" && drag.pointerId === event.pointerId) {
      setDrag(null)
    }
  }

  const onLostPointerCapture = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag?.kind === "pan" && drag.pointerId === event.pointerId) {
      pointers.current.delete(event.pointerId)
      endPan(drag, null, event.shiftKey)
    }
  }

  const onDoubleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (!viewport || !ready || tool === "rect") {
      return
    }
    const point = toImage(viewport, local(event))
    const [index] = hitCandidates(
      hittable(objects),
      point,
      HIT_TOLERANCE / viewport.scale
    )
    if (index === undefined) {
      setUserViewport(null)
    } else {
      setUserViewport(fitBox(objects[index], container, limits))
    }
  }

  // 画面中显示的框：拖动中的框显示拖动后的位置。
  const draftBox =
    drag?.kind === "move" || drag?.kind === "resize" ? drag : null
  const shownObjects = useMemo(
    () =>
      draftBox
        ? objects.map((object) =>
            draftBox.uid === object.uid
              ? { ...object, ...draftBox.box }
              : object
          )
        : objects,
    [objects, draftBox]
  )
  const activeDraw =
    drag?.kind === "draw" ? drag : drag?.kind === "pan" ? drag.resumeDraw : null
  const drawBox =
    activeDraw && imageSize
      ? boxFromPoints(activeDraw.anchor, activeDraw.current, imageSize)
      : null
  // 虚线框：正在画的框，或画好后正在选择类别的框（开始画下一个框时选择框已关闭）。
  const outlineBox = drawBox ?? pendingBox ?? null

  const hoverImage = viewport && hover ? toImage(viewport, hover) : null
  const { hoverUid, cursor, showCrosshair } = resolveCanvasHover({
    viewport,
    hover,
    hoverImage,
    objects: hittable(shownObjects),
    editableSelection,
    tool,
    readOnly,
    drag,
    spaceHeld,
    altHeld,
    hitTolerance: HIT_TOLERANCE,
  })

  const anchor = (box: Box) =>
    viewport ? screenAnchor(viewport, box, container) : null

  // 尺寸未知时不加载缩略图，只看原图。
  const failed = original === "error" && (thumb === "error" || !imageSize)
  const loaded = thumb === "ok" || original === "ok"
  const filter =
    adjustments.brightness !== 1 || adjustments.contrast !== 1
      ? `brightness(${adjustments.brightness}) contrast(${adjustments.contrast})`
      : undefined
  // 按文件中存储的像素方向显示（不按 EXIF 方向旋转）：原图尺寸、缩略图和 VOC
  // 坐标都以它为准。
  const imageStyle = (s: Size, v: Viewport) => ({
    imageOrientation: "none" as const,
    width: s.width,
    height: s.height,
    transform: `translate(${v.x}px, ${v.y}px) scale(${v.scale})`,
    transformOrigin: "0 0",
    imageRendering:
      v.scale >= PIXELATED_SCALE ? ("pixelated" as const) : undefined,
    filter,
  })

  const readout = (() => {
    if (outlineBox) {
      return `${boxWidth(outlineBox)} × ${boxHeight(outlineBox)}`
    }
    if (draftBox) {
      return `${boxWidth(draftBox.box)} × ${boxHeight(draftBox.box)}`
    }
    if (hoverImage && imageSize) {
      const x = Math.floor(hoverImage.x)
      const y = Math.floor(hoverImage.y)
      if (x >= 0 && y >= 0 && x < imageSize.width && y < imageSize.height) {
        return `${x}, ${y}`
      }
    }
    return null
  })()

  return (
    <div
      ref={containerRef}
      tabIndex={-1}
      role="application"
      aria-label={`标注画布：${image.file_name}`}
      // overflow-clip：不是滚动容器，浮层里的输入框获得焦点时不会把画布滚开
      // （那样指针位置与图片的对应关系就错了）。
      className="relative min-h-0 min-w-0 flex-1 touch-none overflow-clip bg-muted/60 outline-none select-none"
      style={{ cursor }}
      onMouseDown={onMouseDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerCancel}
      onLostPointerCapture={onLostPointerCapture}
      onPointerLeave={() => setHover(null)}
      onDoubleClick={onDoubleClick}
      onContextMenu={(event) => event.preventDefault()}
    >
      {/* 原图尺寸未知时先加载原图读出尺寸（不显示）：按存储的像素方向、原尺寸
          排版后读排版尺寸，naturalWidth / naturalHeight 总是按 EXIF 方向旋转后的尺寸。 */}
      {!imageSize && native && (
        <img
          src={fileUrl}
          alt=""
          className="invisible absolute top-0 left-0 max-w-none"
          style={{ imageOrientation: "none" }}
          onLoad={(event) => {
            const { offsetWidth, offsetHeight } = event.currentTarget
            if (offsetWidth > 0 && offsetHeight > 0) {
              const known = { width: offsetWidth, height: offsetHeight }
              setNatural(known)
              onSizeKnown(known)
            }
          }}
          onError={() => setOriginal("error")}
        />
      )}
      {imageSize && viewport && (
        <>
          <img
            src={thumbnailUrl}
            alt=""
            draggable={false}
            decoding="async"
            onLoad={() => setThumb("ok")}
            onError={() => setThumb("error")}
            className={cn(
              "pointer-events-none absolute top-0 left-0 max-w-none",
              (thumb !== "ok" || original === "ok") && "invisible"
            )}
            style={imageStyle(imageSize, viewport)}
          />
          {native && original !== "error" && (
            <img
              src={fileUrl}
              alt={image.file_name}
              draggable={false}
              decoding="async"
              onLoad={() => setOriginal("ok")}
              onError={() => setOriginal("error")}
              className={cn(
                "pointer-events-none absolute top-0 left-0 max-w-none",
                original !== "ok" && "invisible"
              )}
              style={imageStyle(imageSize, viewport)}
            />
          )}
          {heatmapLayer && loaded && (
            <img
              src={heatmapLayer.url}
              alt="异常热力图"
              draggable={false}
              decoding="async"
              className="pointer-events-none absolute top-0 left-0 max-w-none"
              style={{
                imageOrientation: "none",
                width: imageSize.width,
                height: imageSize.height,
                transform: `translate(${viewport.x}px, ${viewport.y}px) scale(${viewport.scale})`,
                transformOrigin: "0 0",
                opacity:
                  heatmapLayer.mode === "heatmap"
                    ? 1
                    : Math.min(1, Math.max(0, heatmapLayer.opacity)),
              }}
            />
          )}
        </>
      )}

      {viewport && imageSize && loaded && (
        <svg
          className="pointer-events-none absolute inset-0 size-full overflow-visible"
          aria-hidden
        >
          <ImageFrame viewport={viewport} size={imageSize} />
          {references && references.length > 0 && (
            <ReferenceLayer
              references={references}
              viewport={viewport}
              colorFor={colorFor}
              highlight={highlightReference}
            />
          )}
          <BoxLayer
            objects={shownObjects}
            viewport={viewport}
            colorFor={colorFor}
            showBoxes={showBoxes}
            selected={selected}
            emphasized={highlight ?? hoverUid}
          />
          {editableSelection && (
            <Handles
              viewport={viewport}
              box={
                draftBox?.uid === editableSelection.uid
                  ? draftBox.box
                  : editableSelection
              }
              color={colorFor(editableSelection.name)}
            />
          )}
          {outlineBox && (
            <rect
              {...screenRect(viewport, outlineBox)}
              fill="none"
              stroke="white"
              strokeWidth={1.5}
              strokeDasharray="5 3"
              className="mix-blend-difference"
            />
          )}
          {showCrosshair && hover && (
            <g className="mix-blend-difference" stroke="white" strokeWidth={1}>
              <line x1={0} x2={container.width} y1={hover.y} y2={hover.y} />
              <line x1={hover.x} x2={hover.x} y1={0} y2={container.height} />
            </g>
          )}
        </svg>
      )}

      {viewport && loaded && showLabels && showBoxes && (
        <LabelLayer
          objects={shownObjects}
          viewport={viewport}
          colorFor={colorFor}
          selected={selected}
          details={labelDetails}
        />
      )}
      {viewport && loaded && highlightReference !== null && (
        <ReferenceLabel
          reference={references?.find((r) => r.key === highlightReference)}
          viewport={viewport}
          height={container.height}
          colorFor={colorFor}
        />
      )}

      {!loaded && !failed && (
        <div className="absolute inset-0 flex items-center justify-center">
          <Spinner className="size-6 text-muted-foreground" />
        </div>
      )}
      {(failed || (!imageSize && !native)) && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-6 text-center text-sm text-muted-foreground">
          <ImageOff className="size-8" />
          {imageSize
            ? "无法在浏览器中显示这张图片"
            : "无法读取图片尺寸，不能在线标注这张图片"}
        </div>
      )}

      {readout && (
        <div className="pointer-events-none absolute bottom-2 left-2 rounded-md bg-background/85 px-2 py-0.5 font-mono text-xs text-foreground tabular-nums shadow-sm backdrop-blur">
          {readout}
        </div>
      )}

      {overlay && (
        <div data-canvas-overlay="" className="contents">
          {overlay(anchor)}
        </div>
      )}
    </div>
  )
}

function screenRect(viewport: Viewport, box: Box) {
  const rect = boxToScreen(viewport, box)
  return { x: rect.x, y: rect.y, width: rect.width, height: rect.height }
}

function ImageFrame({ viewport, size }: { viewport: Viewport; size: Size }) {
  return (
    <rect
      {...screenRect(viewport, {
        xmin: 0,
        ymin: 0,
        xmax: size.width,
        ymax: size.height,
      })}
      fill="none"
      className="stroke-border"
      strokeWidth={1}
    />
  )
}

type BoxLayerProps = {
  objects: EditorObject[]
  viewport: Viewport
  colorFor: (name: string) => string
  showBoxes: boolean
  selected: string | null
  emphasized: string | null
}

const BoxLayer = memo(function BoxLayer({
  objects,
  viewport,
  colorFor,
  showBoxes,
  selected,
  emphasized,
}: BoxLayerProps) {
  if (!showBoxes) {
    return null
  }
  return (
    <g>
      {objects.map((object) => {
        const color = colorFor(object.name)
        const isSelected = object.uid === selected
        const isEmphasized = object.uid === emphasized
        return (
          <rect
            key={object.uid}
            {...screenRect(viewport, object)}
            fill={color}
            fillOpacity={isSelected ? 0.2 : isEmphasized ? 0.16 : 0.06}
            stroke={color}
            strokeWidth={isSelected || isEmphasized ? 2.5 : 1.75}
            strokeDasharray={object.difficult ? "6 4" : undefined}
          />
        )
      })}
    </g>
  )
})

type ReferenceLayerProps = {
  references: readonly ReferenceBox[]
  viewport: Viewport
  colorFor: (name: string) => string
  highlight: string | null
}

const ReferenceLayer = memo(function ReferenceLayer({
  references,
  viewport,
  colorFor,
  highlight,
}: ReferenceLayerProps) {
  return (
    <g>
      {references.map((reference) => {
        const color = colorFor(reference.name)
        const emphasized = reference.key === highlight
        return (
          <rect
            key={reference.key}
            {...screenRect(viewport, reference)}
            fill={color}
            fillOpacity={emphasized ? 0.14 : 0}
            stroke={color}
            strokeOpacity={emphasized ? 1 : 0.85}
            strokeWidth={emphasized ? 2.25 : 1.25}
            strokeDasharray="3 3"
          />
        )
      })}
    </g>
  )
})

/**
 * 突出显示的对照框的名称：放在框的左下角外侧，避开标注框的名称（在框的上方）；
 * 框贴着画布底部时放到框内。
 */
function ReferenceLabel({
  reference,
  viewport,
  height,
  colorFor,
}: {
  reference: ReferenceBox | undefined
  viewport: Viewport
  /** 画布的高度。 */
  height: number
  colorFor: (name: string) => string
}) {
  if (!reference) {
    return null
  }
  const color = colorFor(reference.name)
  const rect = boxToScreen(viewport, reference)
  const bottom = rect.y + rect.height
  const top = bottom + 20 > height ? bottom - 20 : bottom + 2
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      <span
        className="absolute max-w-56 truncate rounded-sm border border-dashed bg-background/90 px-1 text-[11px] leading-4 font-medium whitespace-nowrap text-foreground"
        style={{ left: rect.x, top, borderColor: color }}
      >
        {reference.label}
      </span>
    </div>
  )
}

function Handles({
  viewport,
  box,
  color,
}: {
  viewport: Viewport
  box: Box
  color: string
}) {
  return (
    <g>
      {visibleHandles(viewport, box).map((handle) => {
        const p = handlePoint(viewport, box, handle)
        return (
          <rect
            key={handle}
            x={p.x - 4}
            y={p.y - 4}
            width={8}
            height={8}
            rx={1.5}
            fill="white"
            stroke={color}
            strokeWidth={1.5}
          />
        )
      })}
    </g>
  )
}

type LabelLayerProps = {
  objects: EditorObject[]
  viewport: Viewport
  colorFor: (name: string) => string
  selected: string | null
  details?: ReadonlyMap<string, string>
}

const LabelLayer = memo(function LabelLayer({
  objects,
  viewport,
  colorFor,
  selected,
  details,
}: LabelLayerProps) {
  if (objects.length > MAX_LABELED_OBJECTS) {
    return null
  }
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      {objects.map((object) => {
        const color = colorFor(object.name)
        const rect = boxToScreen(viewport, object)
        // 框贴着画布顶部时，名称放到框内。
        const inside = rect.y < 18
        return (
          <span
            key={object.uid}
            className={cn(
              "absolute max-w-48 truncate rounded-sm px-1 text-[11px] leading-4 font-medium whitespace-nowrap",
              object.uid === selected && "ring-1 ring-white/80"
            )}
            style={{
              left: rect.x,
              top: inside ? rect.y + 2 : rect.y - 17,
              backgroundColor: color,
              color: readableTextColor(color),
            }}
          >
            {object.name}
            {object.difficult && " · 难例"}
            {details?.has(object.uid) && (
              <span className="ml-1 font-normal tabular-nums opacity-85">
                {details.get(object.uid)}
              </span>
            )}
          </span>
        )
      })}
    </div>
  )
})
