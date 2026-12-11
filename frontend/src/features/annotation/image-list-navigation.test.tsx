import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"

import {
  activePageOf,
  clampImageListPageState,
  clearManualPage,
  computeTargetScrollTop,
  createImageListPageState,
  followPageOf,
  isRowOutOfView,
  parsePageJump,
  selectManualPage,
  syncImageListPageState,
} from "@/features/annotation/image-list-navigation"
import {
  ImageListPagination,
  ReturnToCurrentButton,
} from "@/features/annotation/image-list-pagination"

describe("image-list pagination state machine", () => {
  it("computes followPageOf across page boundaries and clamps unmatched tail position", () => {
    expect(followPageOf(0, 50)).toBe(0)
    expect(followPageOf(49, 50)).toBe(0)
    expect(followPageOf(50, 50)).toBe(1)
    expect(followPageOf(35193, 50, 35194)).toBe(703)
    // 当前图不满足筛选条件且排在最后（position === total）时，收敛到最后一页。
    expect(followPageOf(50, 50, 50)).toBe(0)
    expect(followPageOf(100, 50, 100)).toBe(1)
    expect(followPageOf(null, 50)).toBeNull()
    expect(followPageOf(-1, 50)).toBeNull()
  })

  it("clears manual page when switching to another image on the same follow page", () => {
    // 复现旧 Bug：在第 1 页（图 #1）时手动翻到末页（第 704 页），随后按 D 切到同页的图 #2，
    // 列表必须立刻退出手动页回到第 1 页。
    let state = createImageListPageState(1, "all", 0)
    state = selectManualPage(state, 703, 704, 0)
    expect(activePageOf(state)).toBe(703)
    expect(state.manualPage).toBe(703)

    // 切到图 #2，neighbors 尚在加载（placeholderData）
    state = syncImageListPageState(state, {
      currentId: 2,
      filtersKey: "all",
      followPage: 0,
      positionPending: true,
    })
    expect(state.manualPage).toBeNull()

    // neighbors 返回图 #2 位于第 1 页（0）
    state = syncImageListPageState(state, {
      currentId: 2,
      filtersKey: "all",
      followPage: 0,
      positionPending: false,
    })
    expect(state.manualPage).toBeNull()
    expect(activePageOf(state)).toBe(0)
  })

  it("never resurrects a stale manual page when returning to an earlier follow page", () => {
    // 复现旧 Bug：在图 #1（页 0）手动翻到页 4 -> 点开页 4 的图 #205 -> 再跳回图 #1（页 0），
    // 不能因为旧 manual 没清空又被拉回页 4。
    let state = createImageListPageState(1, "all", 0)
    state = selectManualPage(state, 4, 704, 0)
    expect(activePageOf(state)).toBe(4)

    // 在手动翻到的页 4 上点开图 #205：neighbors 请求期间稳住在页 4（不闪回页 0）
    state = syncImageListPageState(state, {
      currentId: 205,
      filtersKey: "all",
      followPage: 0, // 旧图 placeholder
      positionPending: true,
    })
    expect(state.manualPage).toBeNull()
    expect(activePageOf(state)).toBe(4)

    // neighbors 解析出图 #205 就在页 4
    state = syncImageListPageState(state, {
      currentId: 205,
      filtersKey: "all",
      followPage: 4,
      positionPending: false,
    })
    expect(activePageOf(state)).toBe(4)

    // 之后切回图 #1（页 0）
    state = syncImageListPageState(state, {
      currentId: 1,
      filtersKey: "all",
      followPage: 0,
      positionPending: false,
    })
    expect(state.manualPage).toBeNull()
    expect(activePageOf(state)).toBe(0)
  })

  it("resets page to 0 when filters change while neighbors is pending", () => {
    let state = createImageListPageState(1, "all", 0)
    state = selectManualPage(state, 703, 704, 0)

    state = syncImageListPageState(state, {
      currentId: 1,
      filtersKey: "p0_leak",
      followPage: 703,
      positionPending: true,
    })
    expect(state.manualPage).toBeNull()
    expect(activePageOf(state)).toBe(0)

    // 新筛选条件解析出当前图位于第 3 页（索引 2）
    state = syncImageListPageState(state, {
      currentId: 1,
      filtersKey: "p0_leak",
      followPage: 2,
      positionPending: false,
    })
    expect(activePageOf(state)).toBe(2)
  })

  it("clamps shrunk totalPages without entering manual mode or oscillating", () => {
    let state = createImageListPageState(51, "pending", 1)
    expect(activePageOf(state)).toBe(1)

    // 列表总数缩小到 1 页，但 neighbors 尚未重新拉取（仍传 followPage = 1）
    state = clampImageListPageState(state, 1)
    expect(state.manualPage).toBeNull()
    expect(activePageOf(state)).toBe(0)

    // 下一次渲染以相同的旧 followPage = 1 同步时，不能再顶回页 1（防止渲染死循环）
    const next = syncImageListPageState(state, {
      currentId: 51,
      filtersKey: "pending",
      followPage: 1,
      positionPending: false,
    })
    expect(next).toBe(state)
    expect(activePageOf(next)).toBe(0)
  })

  it("clears manualPage when manually paging back to followPage or clicking returnToCurrent", () => {
    let state = createImageListPageState(60, "all", 1)
    state = selectManualPage(state, 10, 704, 1)
    expect(state.manualPage).toBe(10)

    const backByPaging = selectManualPage(state, 1, 704, 1)
    expect(backByPaging.manualPage).toBeNull()
    expect(activePageOf(backByPaging)).toBe(1)

    const backByButton = clearManualPage(state, 1)
    expect(backByButton.manualPage).toBeNull()
    expect(activePageOf(backByButton)).toBe(1)
  })
})

describe("parsePageJump", () => {
  it("parses valid 1-based page numbers and clamps out-of-range inputs", () => {
    expect(parsePageJump("1", 704)).toBe(0)
    expect(parsePageJump("704", 704)).toBe(703)
    expect(parsePageJump(" 12 ", 704)).toBe(11)
    expect(parsePageJump("0", 704)).toBe(0)
    expect(parsePageJump("9999", 704)).toBe(703)
    expect(parsePageJump("", 704)).toBeNull()
    expect(parsePageJump("abc", 704)).toBeNull()
    expect(parsePageJump("1", 0)).toBeNull()
  })
})

describe("scroll target and out-of-view calculations", () => {
  it("centers rows accurately and clamps to container bounds", () => {
    // 顶部第 1 项：居中计算为负，应钳位到 0
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 120,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 0,
          itemHeight: 56,
        },
        "center"
      )
    ).toBe(0)

    // 中间项：1500 - (400 - 56) / 2 = 1328
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 0,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 1500,
          itemHeight: 56,
        },
        "center"
      )
    ).toBe(1328)

    // 已在居中位置：返回 null 不重复写 scrollTop
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 1328,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 1500,
          itemHeight: 56,
        },
        "center"
      )
    ).toBeNull()

    // 底部最后一项：钳位到 maxScroll = 2400
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 0,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 2744,
          itemHeight: 56,
        },
        "center"
      )
    ).toBe(2400)
  })

  it("keeps completely visible rows stationary in nearest mode (direct mouse click)", () => {
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 100,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 220,
          itemHeight: 56,
        },
        "nearest"
      )
    ).toBeNull()

    // 上边缘被裁切：最小向上滚到 itemTop
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 120,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 100,
          itemHeight: 56,
        },
        "nearest"
      )
    ).toBe(100)

    // 下边缘被裁切：最小向下滚到 itemBottom - clientHeight
    expect(
      computeTargetScrollTop(
        {
          scrollTop: 100,
          clientHeight: 400,
          scrollHeight: 2800,
          itemTop: 480,
          itemHeight: 56,
        },
        "nearest"
      )
    ).toBe(136)
  })

  it("detects when the active row is scrolled out of view", () => {
    const base = {
      scrollTop: 200,
      clientHeight: 400,
      scrollHeight: 2800,
      itemHeight: 56,
    }
    expect(isRowOutOfView({ ...base, itemTop: 0 })).toBe(true)
    expect(isRowOutOfView({ ...base, itemTop: 650 })).toBe(true)
    expect(isRowOutOfView({ ...base, itemTop: 250 })).toBe(false)
  })
})

describe("ImageListPagination and ReturnToCurrentButton rendering", () => {
  it("hides pagination when there is only 1 page", () => {
    expect(
      renderToStaticMarkup(
        <ImageListPagination page={0} pages={1} onPageChange={() => {}} />
      )
    ).toBe("")
  })

  it("renders first/prev/input/next/last controls with proper disabled states", () => {
    const firstHtml = renderToStaticMarkup(
      <ImageListPagination page={0} pages={704} onPageChange={() => {}} />
    )
    expect(firstHtml).toContain('aria-label="首页"')
    expect(firstHtml).toContain('aria-label="上一页"')
    expect(firstHtml).toContain('aria-label="下一页"')
    expect(firstHtml).toContain('aria-label="末页"')
    expect(firstHtml).toContain('value="1"')
    expect(firstHtml).toContain("/ 704 页")

    const lastHtml = renderToStaticMarkup(
      <ImageListPagination page={703} pages={704} onPageChange={() => {}} />
    )
    expect(lastHtml).toContain('value="704"')
    expect(lastHtml).toMatch(
      /disabled=""[^>]*aria-label="末页"|aria-label="末页"[^>]*disabled=""/
    )
  })

  it("renders ReturnToCurrentButton with context-aware tooltip", () => {
    const crossPage = renderToStaticMarkup(
      <ReturnToCurrentButton
        followPage={0}
        awayFromCurrentPage
        onClick={() => {}}
      />
    )
    expect(crossPage).toContain("回到当前图")
    expect(crossPage).toContain("定位到当前选中图片（第 1 页）")

    const samePage = renderToStaticMarkup(
      <ReturnToCurrentButton
        followPage={0}
        awayFromCurrentPage={false}
        onClick={() => {}}
      />
    )
    expect(samePage).toContain("滚动到当前选中图片")
  })
})
