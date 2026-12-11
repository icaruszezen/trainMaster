import {
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
  type RefObject,
} from "react"

export type ImageListPageState = {
  currentId: number
  filtersKey: string
  /** 非 null 仅表示用户在当前 (currentId, filtersKey) 下手动翻页浏览中。 */
  manualPage: number | null
  /** 最近一次确定的跟随页码，用于在 neighbors 处于占位数据期间稳住当前页。 */
  lastPage: number
  /**
   * 上一次已同步到 `lastPage` 的 `followPage`：`undefined` 表示当前上下文尚未拿到
   * 非占位的位置结果，`null` 表示已确认无位置。用于防止总页数缩小钳位后被尚未刷新
   * 的旧 `followPage` 反复顶回造成渲染振荡。
   */
  syncedFollowPage: number | null | undefined
}

export type ScrollAlignMode = "center" | "nearest"

export type ScrollMetrics = {
  scrollTop: number
  clientHeight: number
  scrollHeight: number
  /** 目标行顶部相对于滚动容器内容顶部的偏移量（px）。 */
  itemTop: number
  itemHeight: number
}

/** 计算当前图片所在的 0-based 页码；未知或负数时返回 null。 */
export function followPageOf(
  position: number | null,
  pageSize: number,
  total: number | null = null
): number | null {
  if (
    position === null ||
    !Number.isFinite(position) ||
    position < 0 ||
    pageSize <= 0
  ) {
    return null
  }
  const effectivePos =
    total !== null && Number.isFinite(total) && total > 0
      ? Math.min(position, total - 1)
      : position
  return Math.floor(effectivePos / pageSize)
}

export function createImageListPageState(
  currentId: number,
  filtersKey: string,
  followPage: number | null,
  positionPending = false
): ImageListPageState {
  return {
    currentId,
    filtersKey,
    manualPage: null,
    lastPage: positionPending ? 0 : (followPage ?? 0),
    syncedFollowPage: positionPending ? undefined : followPage,
  }
}

export function activePageOf(state: ImageListPageState): number {
  return state.manualPage ?? state.lastPage
}

/**
 * 按最新的 currentId / filtersKey / followPage 同步列表页码状态（纯函数）。
 *
 * - 切换图片或切换筛选条件时永久清除 `manualPage`，避免同页切图锁死或切回原页时旧手动页“复活”。
 * - 仅切换图片且新图 `neighbors` 仍在加载/占位时，暂留刚才展示的页码，避免点击手动页中的图片时闪回旧页。
 * - 切换筛选条件且 `neighbors` 仍在加载/占位时回到第 0 页，避免在新筛选下请求越界旧页。
 */
export function syncImageListPageState(
  prev: ImageListPageState,
  {
    currentId,
    filtersKey,
    followPage,
    positionPending,
  }: {
    currentId: number
    filtersKey: string
    followPage: number | null
    positionPending: boolean
  }
): ImageListPageState {
  const filtersChanged = prev.filtersKey !== filtersKey
  const imageChanged = prev.currentId !== currentId

  let manualPage = prev.manualPage
  let lastPage = prev.lastPage
  let syncedFollowPage = prev.syncedFollowPage

  if (filtersChanged || imageChanged) {
    manualPage = null
    if (!positionPending) {
      lastPage = followPage ?? 0
      syncedFollowPage = followPage
    } else if (filtersChanged) {
      lastPage = 0
      syncedFollowPage = undefined
    } else {
      lastPage = prev.manualPage ?? prev.lastPage
      syncedFollowPage = undefined
    }
  } else if (!positionPending && prev.syncedFollowPage !== followPage) {
    const resolved = followPage ?? 0
    lastPage = resolved
    syncedFollowPage = followPage
    if (manualPage !== null && manualPage === resolved) {
      manualPage = null
    }
  }

  if (
    prev.currentId === currentId &&
    prev.filtersKey === filtersKey &&
    prev.manualPage === manualPage &&
    prev.lastPage === lastPage &&
    prev.syncedFollowPage === syncedFollowPage
  ) {
    return prev
  }
  return { currentId, filtersKey, manualPage, lastPage, syncedFollowPage }
}

/** 总页数缩小时将页码钳位到有效范围内，不误将跟随模式改成手动翻页。 */
export function clampImageListPageState(
  prev: ImageListPageState,
  totalPages: number
): ImageListPageState {
  const maxPage = Math.max(0, totalPages - 1)
  const lastPage = Math.min(Math.max(0, prev.lastPage), maxPage)
  const manualPage =
    prev.manualPage === null
      ? null
      : Math.min(Math.max(0, prev.manualPage), maxPage)
  if (prev.lastPage === lastPage && prev.manualPage === manualPage) {
    return prev
  }
  return { ...prev, lastPage, manualPage }
}

/** 手动翻页到目标页（0-based）；若正好回到当前图所在页，则清除手动翻页状态。 */
export function selectManualPage(
  prev: ImageListPageState,
  targetPage: number,
  totalPages: number,
  followPage: number | null
): ImageListPageState {
  const maxPage = Math.max(0, totalPages - 1)
  const clamped = Math.min(maxPage, Math.max(0, Math.trunc(targetPage)))
  const resolvedFollow =
    followPage === null ? null : Math.min(maxPage, Math.max(0, followPage))
  const manualPage =
    resolvedFollow !== null && clamped === resolvedFollow ? null : clamped
  const lastPage = resolvedFollow ?? prev.lastPage
  if (prev.manualPage === manualPage && prev.lastPage === lastPage) {
    return prev
  }
  return { ...prev, manualPage, lastPage }
}

/** 退出手动翻页，回到当前图片所在页。 */
export function clearManualPage(
  prev: ImageListPageState,
  followPage: number | null
): ImageListPageState {
  const lastPage = followPage ?? prev.lastPage
  const syncedFollowPage = followPage ?? prev.syncedFollowPage
  if (
    prev.manualPage === null &&
    prev.lastPage === lastPage &&
    prev.syncedFollowPage === syncedFollowPage
  ) {
    return prev
  }
  return { ...prev, manualPage: null, lastPage, syncedFollowPage }
}

/**
 * 解析页码输入（1-based 文本）为 0-based 目标页码：
 * - 空字符串或非数字返回 null（取消跳转）。
 * - 超出范围时自动钳位到首页或末页，方便快速直达首尾。
 */
export function parsePageJump(raw: string, totalPages: number): number | null {
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed) || totalPages < 1) {
    return null
  }
  const value = Number(trimmed)
  if (!Number.isSafeInteger(value)) {
    return totalPages - 1
  }
  if (value <= 1) {
    return 0
  }
  if (value >= totalPages) {
    return totalPages - 1
  }
  return value - 1
}

/**
 * 计算把目标行滚动到可视区所需的目标 `scrollTop`；若已满足对齐条件则无需滚动（返回 null）。
 */
export function computeTargetScrollTop(
  metrics: ScrollMetrics,
  mode: ScrollAlignMode
): number | null {
  const { scrollTop, clientHeight, scrollHeight, itemTop, itemHeight } = metrics
  if (clientHeight <= 0 || itemHeight <= 0) {
    return null
  }
  const maxScroll = Math.max(0, scrollHeight - clientHeight)
  const clamp = (value: number) =>
    Math.min(maxScroll, Math.max(0, Math.round(value)))

  if (mode === "center") {
    const target = clamp(itemTop - (clientHeight - itemHeight) / 2)
    return Math.abs(target - scrollTop) < 1 ? null : target
  }

  const itemBottom = itemTop + itemHeight
  const viewTop = scrollTop
  const viewBottom = scrollTop + clientHeight
  if (itemTop >= viewTop && itemBottom <= viewBottom) {
    return null
  }
  if (itemTop < viewTop) {
    return clamp(itemTop)
  }
  return clamp(itemBottom - clientHeight)
}

/** 判断目标行是否已基本滚出列表可视区域（用于决定是否展示“回到当前图”按钮）。 */
export function isRowOutOfView(metrics: ScrollMetrics, margin = 8): boolean {
  const { scrollTop, clientHeight, itemTop, itemHeight } = metrics
  if (clientHeight <= 0 || itemHeight <= 0) {
    return false
  }
  const itemBottom = itemTop + itemHeight
  const viewTop = scrollTop
  const viewBottom = scrollTop + clientHeight
  return itemBottom <= viewTop + margin || itemTop >= viewBottom - margin
}

function measureRowMetrics(list: HTMLElement, row: HTMLElement): ScrollMetrics {
  const listRect = list.getBoundingClientRect()
  const rowRect = row.getBoundingClientRect()
  return {
    scrollTop: list.scrollTop,
    clientHeight: list.clientHeight,
    scrollHeight: list.scrollHeight,
    itemTop: rowRect.top - listRect.top + list.scrollTop,
    itemHeight: rowRect.height,
  }
}

export type UseImageListPageOptions = {
  currentId: number
  filtersKey: string
  /** 当前图片在筛选结果中的 0-based 位置；未知或未命中时为 null。 */
  position: number | null
  /** 筛选结果总数（来自 neighbors），用于将末尾不命中时的位置收敛到最后一页。 */
  neighborsTotal?: number | null
  /** `neighbors` 查询是否仍在首次加载或处于旧图/旧筛选的占位数据。 */
  positionPending: boolean
  pageSize: number
}

/**
 * 管理左侧图片列表的分页状态：自动跟随当前图片所在页，支持手动翻页浏览与一键回到当前图。
 */
export function useImageListPage({
  currentId,
  filtersKey,
  position,
  neighborsTotal = null,
  positionPending,
  pageSize,
}: UseImageListPageOptions) {
  const followPage = followPageOf(position, pageSize, neighborsTotal)
  const [state, setState] = useState<ImageListPageState>(() =>
    createImageListPageState(currentId, filtersKey, followPage, positionPending)
  )
  const [locateToken, setLocateToken] = useState(0)
  const [manualPageToken, setManualPageToken] = useState(0)

  const synced = syncImageListPageState(state, {
    currentId,
    filtersKey,
    followPage,
    positionPending,
  })
  if (synced !== state) {
    setState(synced)
  }

  const page = activePageOf(synced)

  const clampTotalPages = (totalPages: number | null) => {
    if (totalPages === null) {
      return
    }
    const clamped = clampImageListPageState(synced, totalPages)
    if (clamped !== synced) {
      setState(clamped)
    }
  }

  const goPage = useCallback(
    (targetPage: number, totalPages: number) => {
      setState((prev) =>
        selectManualPage(prev, targetPage, totalPages, followPage)
      )
      setManualPageToken((token) => token + 1)
    },
    [followPage]
  )

  const returnToCurrent = useCallback(() => {
    setState((prev) => clearManualPage(prev, followPage))
    setLocateToken((token) => token + 1)
  }, [followPage])

  return {
    page,
    followPage,
    isManualPage: synced.manualPage !== null,
    locateToken,
    manualPageToken,
    clampTotalPages,
    goPage,
    returnToCurrent,
  }
}

type PendingScroll = {
  targetId: number
  mode: ScrollAlignMode
}

type TriggerSnapshot = {
  currentId: number
  filtersKey: string
  locateToken: number
  manualPageToken: number
}

const DIRECT_CLICK_WINDOW_MS = 2_000

export type UseImageListScrollOptions = {
  listRef: RefObject<HTMLElement | null>
  currentId: number
  page: number
  followPage: number | null
  /** 当前图片是否确实在当前筛选结果中（为 false 时不显示“回到当前图”）。 */
  positionMatches: boolean
  positionPending: boolean
  filtersKey: string
  items: readonly { id: number }[] | undefined
  itemsPlaceholder: boolean
  locateToken: number
  manualPageToken: number
}

/**
 * 负责左侧图片列表容器的精确滚动同步：
 * - 切图、改筛选或点击“回到当前图”时，将选中项居中滚动到可视区（不触发外层容器误滚）；
 * - 鼠标直接点击列表内已可见行时保持列表静止（仅在边缘被裁切时做最小露出滚动）；
 * - 手动翻页加载完成后自动滚回新页顶部；
 * - 检测当前图是否不在当前页或已滚出可视区，驱动“回到当前图”快捷按钮。
 */
export function useImageListScroll({
  listRef,
  currentId,
  page,
  followPage,
  positionMatches,
  positionPending,
  filtersKey,
  items,
  itemsPlaceholder,
  locateToken,
  manualPageToken,
}: UseImageListScrollOptions) {
  const currentRowRef = useRef<HTMLElement | null>(null)
  const directClickRef = useRef<{ id: number; at: number } | null>(null)
  const pendingScrollRef = useRef<PendingScroll | null>(null)
  const pendingResetTopRef = useRef<number | null>(null)
  const prevTriggerRef = useRef<TriggerSnapshot | null>(null)

  const viewKey = `${currentId}:${page}:${filtersKey}:${locateToken}`
  const [scrolledAway, setScrolledAway] = useState<{
    key: string
    away: boolean
  }>({ key: viewKey, away: false })
  const currentOutOfView = scrolledAway.key === viewKey && scrolledAway.away

  // 占位数据展示的是上一页的 items：保留上一页页码，避免列表序号短暂错乱。
  const [renderedPage, setRenderedPage] = useState(page)
  if (items !== undefined && !itemsPlaceholder && renderedPage !== page) {
    setRenderedPage(page)
  }
  const displayPage = itemsPlaceholder ? renderedPage : page

  const setCurrentRow = useCallback((element: HTMLElement | null) => {
    currentRowRef.current = element
  }, [])

  const markDirectClick = useCallback(
    (id: number) => {
      if (id !== currentId) {
        directClickRef.current = { id, at: Date.now() }
      }
    },
    [currentId]
  )

  const onListScroll = useCallback(() => {
    const list = listRef.current
    const row = currentRowRef.current
    if (!list || !row) {
      return
    }
    const away = isRowOutOfView(measureRowMetrics(list, row))
    setScrolledAway((prev) =>
      prev.key === viewKey && prev.away === away ? prev : { key: viewKey, away }
    )
  }, [listRef, viewKey])

  useLayoutEffect(() => {
    const prev = prevTriggerRef.current
    const manualPaged =
      prev !== null && prev.manualPageToken !== manualPageToken
    const located = prev !== null && prev.locateToken !== locateToken
    const imageChanged = prev === null || prev.currentId !== currentId
    const filtersChanged = prev !== null && prev.filtersKey !== filtersKey

    if (located) {
      pendingResetTopRef.current = null
      pendingScrollRef.current = { targetId: currentId, mode: "center" }
    } else if (imageChanged || filtersChanged) {
      pendingResetTopRef.current = null
      const click = directClickRef.current
      const isDirectClick =
        !filtersChanged &&
        prev !== null &&
        click !== null &&
        click.id === currentId &&
        Date.now() - click.at < DIRECT_CLICK_WINDOW_MS
      if (click !== null && (click.id === currentId || filtersChanged)) {
        directClickRef.current = null
      }
      pendingScrollRef.current = {
        targetId: currentId,
        mode: isDirectClick ? "nearest" : "center",
      }
    } else if (manualPaged) {
      pendingScrollRef.current = null
      pendingResetTopRef.current = page
    }

    prevTriggerRef.current = {
      currentId,
      filtersKey,
      locateToken,
      manualPageToken,
    }

    const list = listRef.current
    if (!list || list.clientHeight <= 0) {
      return
    }

    if (
      pendingResetTopRef.current === page &&
      items !== undefined &&
      !itemsPlaceholder
    ) {
      list.scrollTop = 0
      pendingResetTopRef.current = null
      return
    }

    const pending = pendingScrollRef.current
    if (!pending || pending.targetId !== currentId) {
      return
    }
    if (items === undefined || itemsPlaceholder) {
      return
    }
    const hasCurrentInPage = items.some((item) => item.id === currentId)
    if (!hasCurrentInPage) {
      if (!positionPending && !positionMatches) {
        pendingScrollRef.current = null
      }
      return
    }
    const row = currentRowRef.current
    if (!row) {
      return
    }
    const targetTop = computeTargetScrollTop(
      measureRowMetrics(list, row),
      pending.mode
    )
    if (targetTop !== null) {
      list.scrollTop = targetTop
    }
    pendingScrollRef.current = null
  }, [
    currentId,
    filtersKey,
    items,
    itemsPlaceholder,
    listRef,
    locateToken,
    manualPageToken,
    page,
    positionMatches,
    positionPending,
  ])

  const awayFromCurrentPage =
    !positionPending &&
    positionMatches &&
    followPage !== null &&
    page !== followPage

  return {
    displayPage,
    setCurrentRow,
    markDirectClick,
    onListScroll,
    canReturnToCurrent:
      awayFromCurrentPage || (positionMatches && currentOutOfView),
    awayFromCurrentPage,
  }
}
