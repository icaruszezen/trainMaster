/**
 * 标注画布的指针交互与悬停状态判定（纯函数，便于测试）：
 * 左键按下时决定完成两次单击画框、按住 Alt 强制画框、拖动手柄缩放、选中/拖动
 * 已有框、空白处画框还是平移；右键按下/拖动/松开时支持全模式平移画布，并在
 * 两次单击画框中途按拖动阈值区分轻点取消与拖动平移后继续画框；以及悬停时的
 * 命中、光标与十字辅助线显示。
 */
import {
  HANDLE_CURSORS,
  handleAt,
  hitCandidates,
  squarePoint,
  toImage,
  type Box,
  type Handle,
  type Point,
  type Viewport,
} from "@/features/annotation/geometry"
import type { Tool } from "@/features/annotation/shortcuts"

export type CanvasBox = Box & { uid: string }

export type PrimaryPointerAction =
  | { kind: "finishClickDraw" }
  | { kind: "resize"; uid: string; handle: Handle }
  | {
      kind: "move"
      uid: string
      wasSelected: boolean
      candidates: string[]
    }
  | { kind: "draw" }
  | { kind: "pan" }

export type PrimaryPointerInput = {
  viewport: Viewport
  screen: Point
  point: Point
  objects: readonly CanvasBox[]
  selected: string | null
  editableSelection: CanvasBox | undefined
  canDraw: boolean
  /** 两次单击画框中，正在等待第二次点击完成。 */
  awaitingSecondClick: boolean
  /** 画框模式下按住 Alt：忽略已有框与手柄，强制在当前位置起笔画新框。 */
  altKey: boolean
  hitTolerance: number
}

export function resolvePrimaryPointerAction(
  input: PrimaryPointerInput
): PrimaryPointerAction {
  const {
    viewport,
    screen,
    point,
    objects,
    selected,
    editableSelection,
    canDraw,
    awaitingSecondClick,
    altKey,
    hitTolerance,
  } = input

  // 两次单击画框的第二次单击：无论光标是否在已有框或手柄上，都完成当前画框。
  if (awaitingSecondClick && canDraw) {
    return { kind: "finishClickDraw" }
  }

  // 画框模式下按住 Alt：忽略已有框与手柄，便于在已有框内部起笔画嵌套/重叠框。
  if (canDraw && altKey) {
    return { kind: "draw" }
  }

  // 选中框的手柄优先（选择与画框模式都可以直接缩放已选中的框）。
  if (editableSelection) {
    const handle = handleAt(viewport, editableSelection, screen)
    if (handle) {
      return { kind: "resize", uid: editableSelection.uid, handle }
    }
  }

  // 未开始画框时，指针落在已有框上：选中该框（按住拖动移动，重叠处再点轮选）。
  const candidates = hitCandidates(
    objects,
    point,
    hitTolerance / viewport.scale
  ).map((index) => objects[index].uid)

  if (candidates.length > 0) {
    // 选中的框在光标下时继续拖动它（大框里套着小框时也能拖动大框）。
    const uid =
      selected !== null && candidates.includes(selected)
        ? selected
        : candidates[0]
    return {
      kind: "move",
      uid,
      wasSelected: uid === selected,
      candidates,
    }
  }

  if (canDraw) {
    return { kind: "draw" }
  }

  return { kind: "pan" }
}

export type PendingClickDraw = {
  anchor: Point
  current: Point
  startScreen: Point
}

export type PanDrag = {
  kind: "pan"
  pointerId: number
  start: Point
  origin: Viewport
  /** 是否由右键触发平移（用于兜底拦截移出画布外松手时产生的原生右键菜单）。 */
  rightButton: boolean
  /**
   * 仅在两次单击画框中途按右键时为 true：位移不超过阈值松开视为轻点取消画框，
   * 超过阈值后进入真正平移并在松开时恢复未完成的画框。
   */
  pending: boolean
  /** 两次单击画框中途被右键平移暂停的画框状态；平移结束后恢复。 */
  resumeDraw: PendingClickDraw | null
}

export type SecondaryPointerDrag =
  | {
      kind: "draw"
      pointerId: number | null
      anchor: Point
      current: Point
      startScreen: Point
      click: boolean
    }
  | { kind: "pan" | "pinch" | "move" | "resize" }
  | null

export type SecondaryPointerAction =
  | { kind: "pan"; pending: boolean; resumeDraw: PendingClickDraw | null }
  | { kind: "ignore" }

/**
 * 右键按下时的交互决策：
 * - 空闲时（任意工具/只读模式、空白处或已有框上）立即进入平移（零延迟）；
 * - 两次单击画框等待第二点时进入待判定平移（超过拖动阈值才平移，轻点松开则取消画框）；
 * - 其它进行中的指针拖动（左键拖动画框/移动/缩放、双指捏合等）忽略右键，避免状态冲突。
 */
export function resolveSecondaryPointerAction(
  drag: SecondaryPointerDrag
): SecondaryPointerAction {
  if (drag === null) {
    return { kind: "pan", pending: false, resumeDraw: null }
  }
  if (drag.kind === "draw" && drag.click && drag.pointerId === null) {
    return {
      kind: "pan",
      pending: true,
      resumeDraw: {
        anchor: drag.anchor,
        current: drag.current,
        startScreen: drag.startScreen,
      },
    }
  }
  return { kind: "ignore" }
}

export function panViewport(
  origin: Viewport,
  start: Point,
  screen: Point
): Viewport {
  return {
    ...origin,
    x: origin.x + screen.x - start.x,
    y: origin.y + screen.y - start.y,
  }
}

export type PanStepResult = {
  drag: PanDrag
  viewport: Viewport | null
}

/** 推进平移拖动；处于待判定态时只有位移超过 `threshold` 才开始平移视口。 */
export function stepPanDrag(
  drag: PanDrag,
  screen: Point,
  threshold: number
): PanStepResult {
  if (drag.pending) {
    const distance = Math.hypot(
      screen.x - drag.start.x,
      screen.y - drag.start.y
    )
    if (distance <= threshold) {
      return { drag, viewport: null }
    }
    return {
      drag: { ...drag, pending: false },
      viewport: panViewport(drag.origin, drag.start, screen),
    }
  }
  return {
    drag,
    viewport: panViewport(drag.origin, drag.start, screen),
  }
}

export type PanFinishResult =
  | { kind: "end"; viewport: Viewport | null }
  | { kind: "cancelDraw" }
  | {
      kind: "resumeDraw"
      viewport: Viewport
      draw: PendingClickDraw
    }

/**
 * 结束平移拖动：
 * - 未超过阈值松开（仅两次单击画框中途的右键轻点）：取消画框；
 * - 已发生平移且暂停了两次单击画框：按最终视口恢复未完成的画框，并将预览角点更新到松手位置；
 * - 普通平移：直接结束。
 */
export function finishPanDrag(
  drag: PanDrag,
  screen: Point | null,
  viewport: Viewport,
  shiftKey: boolean
): PanFinishResult {
  if (drag.pending) {
    return { kind: "cancelDraw" }
  }
  const finalViewport = screen
    ? panViewport(drag.origin, drag.start, screen)
    : viewport
  if (drag.resumeDraw) {
    const nextPoint = screen
      ? toImage(finalViewport, screen)
      : drag.resumeDraw.current
    return {
      kind: "resumeDraw",
      viewport: finalViewport,
      draw: {
        ...drag.resumeDraw,
        current: shiftKey
          ? squarePoint(drag.resumeDraw.anchor, nextPoint)
          : nextPoint,
      },
    }
  }
  return {
    kind: "end",
    viewport: screen ? finalViewport : null,
  }
}

export type DragVisual =
  | { kind: "pan"; pending?: boolean }
  | { kind: "pinch" | "draw" | "move" }
  | { kind: "resize"; handle: Handle }
  | null

export type CanvasHoverInput = {
  viewport: Viewport | null
  hover: Point | null
  hoverImage: Point | null
  objects: readonly CanvasBox[]
  editableSelection: CanvasBox | undefined
  tool: Tool
  readOnly: boolean
  drag: DragVisual
  spaceHeld: boolean
  altHeld: boolean
  hitTolerance: number
}

export type CanvasHoverState = {
  hoverHandle: Handle | null
  hoverUid: string | null
  cursor: string
  showCrosshair: boolean
}

export function resolveCanvasHover(input: CanvasHoverInput): CanvasHoverState {
  const {
    viewport,
    hover,
    hoverImage,
    objects,
    editableSelection,
    tool,
    readOnly,
    drag,
    spaceHeld,
    altHeld,
    hitTolerance,
  } = input

  const canDraw = tool === "rect" && !readOnly
  const forceDraw = canDraw && altHeld
  const interactiveHover =
    viewport !== null &&
    hover !== null &&
    !drag &&
    !spaceHeld &&
    tool !== "pan" &&
    !forceDraw

  const hoverHandle =
    interactiveHover && editableSelection
      ? handleAt(viewport, editableSelection, hover)
      : null

  const hoverUid =
    interactiveHover && !hoverHandle && hoverImage
      ? (() => {
          const [index] = hitCandidates(
            objects,
            hoverImage,
            hitTolerance / viewport.scale
          )
          return index === undefined ? null : objects[index].uid
        })()
      : null

  const isPendingRightPan = drag?.kind === "pan" && drag.pending === true
  const isActivePan = drag?.kind === "pan" && !drag.pending

  const cursor =
    isActivePan || drag?.kind === "pinch"
      ? "grabbing"
      : spaceHeld || tool === "pan"
        ? "grab"
        : drag?.kind === "resize"
          ? HANDLE_CURSORS[drag.handle]
          : drag?.kind === "move"
            ? readOnly
              ? "default"
              : "move"
            : hoverHandle
              ? HANDLE_CURSORS[hoverHandle]
              : hoverUid
                ? readOnly
                  ? "pointer"
                  : "move"
                : canDraw
                  ? "crosshair"
                  : "default"

  const showCrosshair =
    canDraw &&
    hover !== null &&
    !spaceHeld &&
    !isActivePan &&
    drag?.kind !== "pinch" &&
    drag?.kind !== "move" &&
    drag?.kind !== "resize" &&
    (drag?.kind === "draw" ||
      isPendingRightPan ||
      (hoverHandle === null && hoverUid === null))

  return { hoverHandle, hoverUid, cursor, showCrosshair }
}
