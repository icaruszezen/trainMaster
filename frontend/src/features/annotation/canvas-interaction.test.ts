import { describe, expect, it } from "vitest"

import {
  finishPanDrag,
  resolveCanvasHover,
  resolvePrimaryPointerAction,
  resolveSecondaryPointerAction,
  stepPanDrag,
  type CanvasBox,
  type PanDrag,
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

  it("keeps crosshair while right-click pan is pending during two-click draw, and shows grabbing once active", () => {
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
        drag: { kind: "pan", pending: true },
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

    expect(
      resolveCanvasHover({
        viewport,
        hover: inside,
        hoverImage: inside,
        objects,
        editableSelection: outer,
        tool: "rect",
        readOnly: false,
        drag: { kind: "pan", pending: false },
        spaceHeld: false,
        altHeld: false,
        hitTolerance: 4,
      })
    ).toEqual({
      hoverHandle: null,
      hoverUid: null,
      cursor: "grabbing",
      showCrosshair: false,
    })
  })
})

describe("right-click panning", () => {
  const resumeDraw = {
    anchor: { x: 100, y: 100 },
    current: { x: 150, y: 120 },
    startScreen: { x: 200, y: 200 },
  }

  it("starts immediate pan when idle and pending pan during two-click drawing", () => {
    expect(resolveSecondaryPointerAction(null)).toEqual({
      kind: "pan",
      pending: false,
      resumeDraw: null,
    })

    expect(
      resolveSecondaryPointerAction({
        kind: "draw",
        pointerId: null,
        click: true,
        ...resumeDraw,
      })
    ).toEqual({
      kind: "pan",
      pending: true,
      resumeDraw,
    })
  })

  it("ignores right-click while another pointer drag is already active", () => {
    expect(
      resolveSecondaryPointerAction({
        kind: "draw",
        pointerId: 1,
        click: false,
        ...resumeDraw,
      })
    ).toEqual({ kind: "ignore" })
    expect(
      resolveSecondaryPointerAction({
        kind: "draw",
        pointerId: 1,
        click: true,
        ...resumeDraw,
      })
    ).toEqual({ kind: "ignore" })
    expect(resolveSecondaryPointerAction({ kind: "move" })).toEqual({
      kind: "ignore",
    })
    expect(resolveSecondaryPointerAction({ kind: "resize" })).toEqual({
      kind: "ignore",
    })
    expect(resolveSecondaryPointerAction({ kind: "pan" })).toEqual({
      kind: "ignore",
    })
    expect(resolveSecondaryPointerAction({ kind: "pinch" })).toEqual({
      kind: "ignore",
    })
  })

  it("pans immediately with zero lag when idle and waits for threshold when pending", () => {
    const origin: Viewport = { scale: 2, x: 10, y: 20 }
    const idlePan: PanDrag = {
      kind: "pan",
      pointerId: 1,
      start: { x: 50, y: 60 },
      origin,
      rightButton: true,
      pending: false,
      resumeDraw: null,
    }
    const immediate = stepPanDrag(idlePan, { x: 51, y: 60 }, 4)
    expect(immediate.drag).toBe(idlePan)
    expect(immediate.viewport).toEqual({ scale: 2, x: 11, y: 20 })

    const pendingPan: PanDrag = {
      ...idlePan,
      pending: true,
      resumeDraw,
    }
    // Distance == 4 does not exceed threshold yet.
    const within = stepPanDrag(pendingPan, { x: 54, y: 60 }, 4)
    expect(within.drag).toBe(pendingPan)
    expect(within.viewport).toBeNull()

    // Distance > 4 promotes pending pan to active pan and preserves resumeDraw.
    const active = stepPanDrag(pendingPan, { x: 55, y: 60 }, 4)
    expect(active.drag).toEqual({
      ...pendingPan,
      pending: false,
    })
    expect(active.viewport).toEqual({ scale: 2, x: 15, y: 20 })
  })

  it("cancels two-click draw on short right-click and resumes draw after right-drag pan", () => {
    const origin: Viewport = { scale: 2, x: 0, y: 0 }
    const pendingPan: PanDrag = {
      kind: "pan",
      pointerId: 1,
      start: { x: 200, y: 200 },
      origin,
      rightButton: true,
      pending: true,
      resumeDraw,
    }
    expect(
      finishPanDrag(pendingPan, { x: 202, y: 201 }, origin, false)
    ).toEqual({
      kind: "cancelDraw",
    })

    const panned: PanDrag = {
      ...pendingPan,
      pending: false,
    }
    const releaseScreen = { x: 100, y: 150 }
    const expectedViewport: Viewport = { scale: 2, x: -100, y: -50 }
    expect(
      finishPanDrag(panned, releaseScreen, expectedViewport, false)
    ).toEqual({
      kind: "resumeDraw",
      viewport: expectedViewport,
      draw: {
        ...resumeDraw,
        // (100 - (-100)) / 2 = 100, (150 - (-50)) / 2 = 100
        current: { x: 100, y: 100 },
      },
    })

    // Shift constrains resumed current corner to a square relative to anchor.
    // nextPoint = toImage(shiftedViewport, shiftedRelease) = (100, 100);
    // relative to anchor (50, 80), dx=50 > dy=20 => squarePoint => (100, 130).
    const shiftedRelease = { x: 240, y: 210 }
    const shiftedViewport: Viewport = { scale: 2, x: 40, y: 10 }
    expect(
      finishPanDrag(
        {
          ...panned,
          start: { x: 200, y: 200 },
          resumeDraw: {
            ...resumeDraw,
            anchor: { x: 50, y: 80 },
          },
        },
        shiftedRelease,
        shiftedViewport,
        true
      )
    ).toEqual({
      kind: "resumeDraw",
      viewport: shiftedViewport,
      draw: {
        ...resumeDraw,
        anchor: { x: 50, y: 80 },
        current: { x: 100, y: 130 },
      },
    })

    // Missing coordinates (e.g. lostpointercapture / blur) still restore anchor safely.
    expect(finishPanDrag(panned, null, expectedViewport, false)).toEqual({
      kind: "resumeDraw",
      viewport: expectedViewport,
      draw: resumeDraw,
    })
  })

  it("ends regular right-drag pan cleanly with or without release coordinates", () => {
    const origin: Viewport = { scale: 1, x: 0, y: 0 }
    const regularPan: PanDrag = {
      kind: "pan",
      pointerId: 1,
      start: { x: 10, y: 10 },
      origin,
      rightButton: true,
      pending: false,
      resumeDraw: null,
    }
    expect(finishPanDrag(regularPan, { x: 40, y: 25 }, origin, false)).toEqual({
      kind: "end",
      viewport: { scale: 1, x: 30, y: 15 },
    })
    expect(finishPanDrag(regularPan, null, origin, false)).toEqual({
      kind: "end",
      viewport: null,
    })
  })
})
