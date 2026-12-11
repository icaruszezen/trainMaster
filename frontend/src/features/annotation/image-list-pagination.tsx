import { useState, type MouseEvent } from "react"
import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  LocateFixed,
} from "lucide-react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { parsePageJump } from "@/features/annotation/image-list-navigation"
import { focusCanvas } from "@/features/annotation/shortcuts"
import { formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

/** 左侧图片列表当前选中行的高亮样式（浅色与深色主题下都与悬停底色清晰区分）。 */
export const ACTIVE_IMAGE_ROW_CLASS =
  "bg-primary/10 text-foreground ring-1 ring-inset ring-primary/40 shadow-xs dark:bg-primary/15 dark:ring-primary/50"

export const IDLE_IMAGE_ROW_CLASS = "hover:bg-muted"

type ImageListPaginationProps = {
  /** 当前展示的 0-based 页码。 */
  page: number
  /** 总页数（>= 1）。 */
  pages: number
  onPageChange: (nextPage: number) => void
}

/**
 * 左侧图片列表分页栏：首页 / 上一页 / 可输入页码跳转 / 下一页 / 末页。
 * 适配 256px（标注工作台）与 288px（审图工作台）窄侧栏，操作后归还画布焦点以便
 * 继续使用快捷键。
 */
export function ImageListPagination({
  page,
  pages,
  onPageChange,
}: ImageListPaginationProps) {
  const [draft, setDraft] = useState<string | null>(null)
  if (pages <= 1) {
    return null
  }

  const shown = String(page + 1)
  const atFirst = page <= 0
  const atLast = page >= pages - 1
  const inputWidth = pages >= 1000 ? "w-12" : "w-10"

  const go = (event: MouseEvent<HTMLButtonElement>, next: number) => {
    setDraft(null)
    if (next !== page) {
      onPageChange(next)
    }
    focusCanvas(event.currentTarget)
  }

  const commit = (input: HTMLInputElement) => {
    if (draft === null) {
      return
    }
    const target = parsePageJump(draft, pages)
    setDraft(null)
    if (target !== null && target !== page) {
      onPageChange(target)
    }
    input.blur()
    focusCanvas(input)
  }

  return (
    <div
      className="flex items-center justify-between gap-0.5 border-t px-1.5 py-1.5 text-xs text-muted-foreground tabular-nums"
      role="navigation"
      aria-label="图片列表分页"
    >
      <div className="flex items-center">
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="size-7"
          onClick={(event) => go(event, 0)}
          disabled={atFirst}
          aria-label="首页"
          title="首页（第 1 页）"
        >
          <ChevronsLeft className="size-4" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="size-7"
          onClick={(event) => go(event, page - 1)}
          disabled={atFirst}
          aria-label="上一页"
          title="上一页"
        >
          <ChevronLeft className="size-4" />
        </Button>
      </div>

      <span className="flex min-w-0 items-center gap-1">
        <Input
          value={draft ?? shown}
          inputMode="numeric"
          onFocus={(event) => {
            setDraft(shown)
            event.currentTarget.select()
          }}
          onChange={(event) => setDraft(event.target.value.replace(/\D/g, ""))}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault()
              commit(event.currentTarget)
            } else if (event.key === "Escape") {
              event.preventDefault()
              setDraft(null)
              event.currentTarget.blur()
              focusCanvas(event.currentTarget)
            }
          }}
          onBlur={() => setDraft(null)}
          aria-label={`跳到第几页（共 ${formatNumber(pages)} 页）`}
          title={`输入页码按回车跳转（1–${formatNumber(pages)}）`}
          className={cn(
            "h-6 rounded-sm px-1 text-center text-xs text-foreground md:text-xs",
            inputWidth
          )}
        />
        <span className="shrink-0 whitespace-nowrap">
          / {formatNumber(pages)} 页
        </span>
      </span>

      <div className="flex items-center">
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="size-7"
          onClick={(event) => go(event, page + 1)}
          disabled={atLast}
          aria-label="下一页"
          title="下一页"
        >
          <ChevronRight className="size-4" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="size-7"
          onClick={(event) => go(event, pages - 1)}
          disabled={atLast}
          aria-label="末页"
          title={`末页（第 ${formatNumber(pages)} 页）`}
        >
          <ChevronsRight className="size-4" />
        </Button>
      </div>
    </div>
  )
}

type ReturnToCurrentButtonProps = {
  /** 当前图片所在的 0-based 页码（用于在跨页时给出提示）。 */
  followPage: number | null
  /** 当前是否处于与当前图片不同的页码。 */
  awayFromCurrentPage: boolean
  onClick: () => void
}

/** 列表浏览离开当前图时显示的轻量定位按钮，点击回到当前图并居中显示。 */
export function ReturnToCurrentButton({
  followPage,
  awayFromCurrentPage,
  onClick,
}: ReturnToCurrentButtonProps) {
  const hint =
    awayFromCurrentPage && followPage !== null
      ? `定位到当前选中图片（第 ${formatNumber(followPage + 1)} 页）`
      : "滚动到当前选中图片"
  return (
    <button
      type="button"
      onClick={(event) => {
        onClick()
        focusCanvas(event.currentTarget)
      }}
      title={hint}
      className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-primary transition hover:bg-primary/10 focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none"
    >
      <LocateFixed className="size-3" aria-hidden />
      回到当前图
    </button>
  )
}
