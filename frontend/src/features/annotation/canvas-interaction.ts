/**
 * 标注画布的指针交互与悬停状态判定（纯函数，便于测试）：
 * 左键按下时决定完成两次单击画框、按住 Alt 强制画框、拖动手柄缩放、选中/拖动
 * 已有框、空白处画框还是平移；以及悬停时的命中、光标与十字辅助线显示。
 */
import {
  HANDLE_CURSORS,
  handleAt,
  hitCandidates,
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

export type DragVisual =
  | { kind: "pan" | "pinch" | "draw" | "move" }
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

  const cursor =
    drag?.kind === "pan" || drag?.kind === "pinch"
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
    drag?.kind !== "pan" &&
    drag?.kind !== "pinch" &&
    drag?.kind !== "move" &&
    drag?.kind !== "resize" &&
    (drag?.kind === "draw" || (hoverHandle === null && hoverUid === null))

  return { hoverHandle, hoverUid, cursor, showCrosshair }
}
