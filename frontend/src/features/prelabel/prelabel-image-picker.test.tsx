import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { DatasetImage } from "@/features/datasets/api"
import {
  createClickDisambiguator,
  DOUBLE_CLICK_DELAY_MS,
} from "@/features/prelabel/components/click-disambiguator"
import { FULLSCREEN_DIALOG_CLASS } from "@/features/prelabel/components/prelabel-image-lightbox"
import { PrelabelImagePickerGrid } from "@/features/prelabel/components/prelabel-image-picker-grid"

function sampleImage(id: number, overrides: Partial<DatasetImage> = {}): DatasetImage {
  return {
    id,
    dataset_id: 7,
    path: `batch_a/Image_14-18-${id}.jpg`,
    file_name: `Image_14-18-${id}.jpg`,
    size_bytes: 512_000,
    width: 480,
    height: 2400,
    mod_time: "2026-12-01T08:00:00Z",
    version: `v${id}`,
    annotation_state: "none",
    annotation_path: null,
    annotation: null,
    ...overrides,
  }
}

function classListForSlot(html: string, slot: string): string[] {
  const re = new RegExp(`data-slot="${slot}"[^>]*class="([^"]*)"`)
  const match = re.exec(html)
  expect(match, `expected data-slot="${slot}" in markup`).not.toBeNull()
  return (match?.[1] ?? "").split(/\s+/).filter(Boolean)
}

describe("createClickDisambiguator", () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it("fires single click after delay when no double click follows", () => {
    vi.useFakeTimers()
    const disambiguator = createClickDisambiguator<number>()
    const single = vi.fn()

    disambiguator.handleClick(10, 1, single)
    expect(single).not.toHaveBeenCalled()

    vi.advanceTimersByTime(DOUBLE_CLICK_DELAY_MS)
    expect(single).toHaveBeenCalledTimes(1)
  })

  it("cancels pending single click on double click so selection does not flicker or flip", () => {
    vi.useFakeTimers()
    const disambiguator = createClickDisambiguator<number>()
    const single = vi.fn()
    const dbl = vi.fn()

    disambiguator.handleClick(10, 1, single)
    vi.advanceTimersByTime(80)
    disambiguator.handleClick(10, 2, single)
    disambiguator.handleDoubleClick(10, dbl)

    vi.advanceTimersByTime(DOUBLE_CLICK_DELAY_MS * 2)
    expect(single).not.toHaveBeenCalled()
    expect(dbl).toHaveBeenCalledTimes(1)
  })

  it("flushes previous item immediately when rapidly clicking across different thumbnails", () => {
    vi.useFakeTimers()
    const disambiguator = createClickDisambiguator<number>()
    const picked: number[] = []

    disambiguator.handleClick(1, 1, () => picked.push(1))
    vi.advanceTimersByTime(50)
    disambiguator.handleClick(2, 1, () => picked.push(2))
    expect(picked).toEqual([1])

    vi.advanceTimersByTime(50)
    disambiguator.handleClick(3, 1, () => picked.push(3))
    expect(picked).toEqual([1, 2])

    vi.advanceTimersByTime(DOUBLE_CLICK_DELAY_MS)
    expect(picked).toEqual([1, 2, 3])
  })

  it("runs keyboard clicks (detail === 0) immediately without delay", () => {
    vi.useFakeTimers()
    const disambiguator = createClickDisambiguator<number>()
    const single = vi.fn()

    disambiguator.handleClick(10, 0, single)
    expect(single).toHaveBeenCalledTimes(1)
  })

  it("aborts pending single click on cancel()", () => {
    vi.useFakeTimers()
    const disambiguator = createClickDisambiguator<number>()
    const single = vi.fn()

    disambiguator.handleClick(10, 1, single)
    disambiguator.cancel()
    vi.advanceTimersByTime(DOUBLE_CLICK_DELAY_MS * 2)
    expect(single).not.toHaveBeenCalled()
  })
})

describe("PrelabelImagePickerGrid layout invariants", () => {
  it("separates scroll container from CSS Grid so aspect-square tiles never overlap vertically", () => {
    const images = Array.from({ length: 16 }, (_, idx) => sampleImage(idx + 1))
    const html = renderToStaticMarkup(
      <PrelabelImagePickerGrid
        images={images}
        maxHeightClassName="max-h-96"
        gridClassName="grid-cols-4 gap-2 sm:grid-cols-6 md:grid-cols-8"
        onSelect={() => {}}
        onPreview={() => {}}
      />
    )

    // 外层只负责限高滚动，绝不能是 display: grid。
    const scrollClasses = classListForSlot(html, "prelabel-picker-scroll")
    expect(scrollClasses).toEqual(
      expect.arrayContaining(["overflow-y-auto", "max-h-96"])
    )
    expect(scrollClasses).not.toContain("grid")

    // 内层只负责网格排布，绝不能带 max-h-* 或 overflow-y-auto。
    const gridClasses = classListForSlot(html, "prelabel-picker-grid")
    expect(gridClasses).toEqual(
      expect.arrayContaining(["grid", "grid-cols-4", "md:grid-cols-8", "gap-2"])
    )
    expect(gridClasses).not.toContain("overflow-y-auto")
    expect(gridClasses.some((c) => c.startsWith("max-h-"))).toBe(false)

    // 每个格子必须保持 1:1 正方形且内部按钮绝对定位填满，避免超高线扫图破坏行高。
    const tileClasses = classListForSlot(html, "prelabel-picker-tile")
    expect(tileClasses).toEqual(
      expect.arrayContaining(["relative", "aspect-square", "w-full", "overflow-hidden"])
    )
    expect(html).toContain('class="absolute inset-0 block size-full')
  })

  it("configures fullscreen lightbox DialogContent to span the full viewport", () => {
    const classes = FULLSCREEN_DIALOG_CLASS.split(/\s+/)
    expect(classes).toEqual(
      expect.arrayContaining([
        "h-[100dvh]",
        "w-screen",
        "max-w-none",
        "sm:max-w-none",
        "rounded-none",
      ])
    )
  })
})
