import { describe, expect, it } from "vitest"

import {
  resolveCanvasHover,
  resolvePrimaryPointerAction,
  type CanvasBox,
} from "@/features/annotation/canvas-interaction"
import type { Viewport } from "@/features/annotation/geometry"

const viewport: Viewport = { scale: 1, x: 0, y: 0 }
const outer: CanvasBox = {
  uid: "outer",
  xmin: 10,
  ymin: 10,
  xmax: 110,
  ymax: 110,
}
const inner: CanvasBox = {
  uid: "inner",
  xmin: 30,
  ymin: 30,
  xmax: 60,
  ymax: 60,
}
const objects: CanvasBox[] = [outer, inner]

describe("resolvePrimaryPointerAction", () => {
  it("starts drawing on empty space in rect mode, and pans in select mode", () => {
    const point = { x: 200, y: 200 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: point,
        point,
        objects,
        selected: null,
        editableSelection: undefined,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "draw" })

    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: point,
        point,
        objects,
        selected: null,
        editableSelection: undefined,
        canDraw: false,
        awaitingSecondClick: false,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "pan" })
  })

  it("selects and moves an existing box instead of drawing when idle in rect mode", () => {
    const point = { x: 45, y: 45 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: point,
        point,
        objects,
        selected: null,
        editableSelection: undefined,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({
      kind: "move",
      uid: "inner",
      wasSelected: false,
      candidates: ["inner", "outer"],
    })
  })

  it("keeps the currently selected overlapping box so dragging moves it and clicking cycles", () => {
    const point = { x: 45, y: 45 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: point,
        point,
        objects,
        selected: "outer",
        editableSelection: outer,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({
      kind: "move",
      uid: "outer",
      wasSelected: true,
      candidates: ["inner", "outer"],
    })
  })

  it("prioritizes resize handles of the selected box over moving", () => {
    const corner = { x: 10, y: 10 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: corner,
        point: corner,
        objects,
        selected: "outer",
        editableSelection: outer,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "resize", uid: "outer", handle: "nw" })
  })

  it("forces drawing over existing boxes and handles when Alt is held in rect mode", () => {
    const inside = { x: 45, y: 45 }
    const corner = { x: 10, y: 10 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: inside,
        point: inside,
        objects,
        selected: "outer",
        editableSelection: outer,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: true,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "draw" })
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: corner,
        point: corner,
        objects,
        selected: "outer",
        editableSelection: outer,
        canDraw: true,
        awaitingSecondClick: false,
        altKey: true,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "draw" })
    // Alt does not draw when canDraw is false (select mode or readOnly).
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: inside,
        point: inside,
        objects,
        selected: null,
        editableSelection: undefined,
        canDraw: false,
        awaitingSecondClick: false,
        altKey: true,
        hitTolerance: 4,
      })
    ).toEqual({
      kind: "move",
      uid: "inner",
      wasSelected: false,
      candidates: ["inner", "outer"],
    })
  })

  it("finishes two-click drawing even when the second click lands on an existing box or handle", () => {
    const corner = { x: 10, y: 10 }
    expect(
      resolvePrimaryPointerAction({
        viewport,
        screen: corner,
        point: corner,
        objects,
        selected: "outer",
        editableSelection: outer,
        canDraw: true,
        awaitingSecondClick: true,
        altKey: false,
        hitTolerance: 4,
      })
    ).toEqual({ kind: "finishClickDraw" })
  })
})

describe("resolveCanvasHover", () => {
  it("shows crosshair on empty space and switches to move highlight over a box in rect mode", () => {
    const empty = { x: 200, y: 200 }
    expect(
      resolveCanvasHover({
        viewport,
        hover: empty,
        hoverImage: empty,
        objects,
        editableSelection: undefined,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "crosshair",
      showCrosshair: true,
    })

    const inside = { x: 45, y: 45 }
    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: undefined,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: "inner",
      cursor: "move",
      showCrosshair: false,
    })
  })

  it("hides crosshair when hovering a selected box handle in rect mode", () => {
    const corner = { x: 10, y: 10 }
    expect(
      resolveCanvasHover({
        viewport,
        hover: corner,
        hoverImage: corner,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: "nw",
      hoverUid: null,
      cursor: "nwse-resize",
      showCrosshair: false,
    })
  })

  it("restores crosshair over boxes and handles when Alt is held or while drawing", () => {
    const inside = { x: 45, y: 45 }
    const corner = { x: 10, y: 10 }

    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: false,
        altHeld: true,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "crosshair",
      showCrosshair: true,
    })

    expect(
      resolveCanvasHover({
        viewport,
        hover: corner,
        hoverImage: corner,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: false,
        altHeld: true,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "crosshair",
      showCrosshair: true,
    })

    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: { kind: "draw" },
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "crosshair",
      showCrosshair: true,
    })
  })

  it("hides crosshair while moving or resizing a box in rect mode", () => {
    const inside = { x: 45, y: 45 }
    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: { kind: "move" },
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "move",
      showCrosshair: false,
    })

    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: { kind: "resize", handle: "se" },
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "nwse-resize",
      showCrosshair: false,
    })
  })

  it("uses pointer cursor in readOnly mode and suppresses box hover while panning", () => {
    const inside = { x: 45, y: 45 }
    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: undefined,
        tool: "rect",
        readOnly: true,
        drag: null,
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: "inner",
      cursor: "pointer",
      showCrosshair: false,
    })

    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: null,
        spaceHeld: true,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "grab",
      showCrosshair: false,
    })
  })
})
