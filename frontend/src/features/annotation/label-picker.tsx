import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
} from "react"
import { Plus, ShieldCheck } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { Kbd } from "@/components/ui/kbd"
import { Spinner } from "@/components/ui/spinner"
import {
  classNameError,
  filterClasses,
  matchedAliasOf,
  optionByHotkey,
  type ClassOption,
} from "@/features/annotation/classes"
import {
  nearestScrollTop,
  placeOverlay,
  pointerMoved,
  type OverlayAnchor,
} from "@/features/annotation/geometry"
import {
  closesOnBlur,
  formatClassHotkey,
  leaveOverlay,
  pickerHotkey,
} from "@/features/annotation/shortcuts"
import { cn } from "@/lib/utils"

/**
 * 候选类别的读取状态（只是提示：读取中、读取失败时照样可以选择已有的候选、
 * 输入新的名称）。
 */
export type CandidateStatus =
  | { state: "loading" }
  | { state: "error"; message: string; retrying: boolean; onRetry: () => void }

type LabelPickerProps = {
  /** 候选类别（见 `buildClassOptions`），含自定义快捷键、中文名、层级与别名。 */
  options: readonly ClassOption[]
  /**
   * 数据集所属的项目有类别列表：标出不在列表中的候选（只是数据集中已有的
   * 标签，训练时导出 YOLO 不包含它们的框）。没有类别列表时所有候选都是这样，
   * 不再逐个标出。
   */
  flagUnlisted: boolean
  /** 严格标注模式：隐藏新建列表外类别的入口，仅允许选择已有标准类别。 */
  strictMode?: boolean
  /** 当前的类别：标为“当前”，没有输入时高亮它（Enter 直接确定）。 */
  current: string | null
  title: string
  status?: CandidateStatus | null
  /** 选中一个类别；`created` 表示输入的是候选中没有的新名称。 */
  onPick: (name: string, created: boolean) => void
  onClose: () => void
  /**
   * 框在画布上的位置：选择框放在框下方，放不下时放到上方，超出右边时左移，
   * 上下都放不下时限制在画布内（可能盖住框）；没有时放在画布顶部居中。
   */
  anchor?: OverlayAnchor | null
  className?: string
}

type Option =
  | { kind: "class"; option: ClassOption; matchedAlias: string | null }
  | { kind: "create"; name: string }

const optionKey = (option: Option) =>
  option.kind === "class" ? `c:${option.option.name}` : "create"

/** 把列表中的一项滚动到可见（只滚动列表本身）。 */
function scrollToOption(list: HTMLElement | null, item: HTMLElement | null) {
  if (list && item) {
    list.scrollTop = nearestScrollTop(
      list.scrollTop,
      list.clientHeight,
      item.offsetTop,
      item.offsetHeight
    )
  }
}

/**
 * 类别选择框（相对画布绝对定位）：支持按规范名、中文显示名与别名搜索，↑ / ↓ 选择，
 * Enter 确定，Esc 关闭；还没有输入时数字键（1–9、0 及 Shift+1–0）直接选择对应快捷键的类别。
 */
export function LabelPicker({
  options: candidates,
  flagUnlisted,
  strictMode = false,
  current,
  title,
  status,
  onPick,
  onClose,
  anchor,
  className,
}: LabelPickerProps) {
  const [query, setQuery] = useState("")
  const [activeKey, setActiveKey] = useState<string | null>(null)
  const listId = useId()
  const rootRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLUListElement>(null)
  const lastPointer = useRef<{ x: number; y: number } | null>(null)

  useLayoutEffect(() => {
    const element = rootRef.current
    if (!element) {
      return
    }
    const position = anchor
      ? placeOverlay(anchor, {
          width: element.offsetWidth,
          height: element.offsetHeight,
        })
      : null
    const left = position ? `${Math.round(position.x)}px` : ""
    const top = position ? `${Math.round(position.y)}px` : ""
    if (element.style.left !== left || element.style.top !== top) {
      element.style.left = left
      element.style.top = top
    }
  })

  useLayoutEffect(() => {
    inputRef.current?.focus({ preventScroll: true })
    const root = rootRef.current
    return () => leaveOverlay(root)
  }, [])

  const name = query.trim()
  // 未输入关键词时默认隐藏已停用的类别（除非是当前选中类别）；输入搜索时可被搜出。
  const searchable =
    name === ""
      ? candidates.filter((c) => !c.archived || c.name === current)
      : candidates
  const matches = filterClasses(searchable, query)
  const names = candidates.map((option) => option.name)
  // 若输入恰好等于某个类别的别名，则直接引导选用该标准类别，不显示“新建”。
  const exactAliasHit =
    name !== "" &&
    candidates.some((c) =>
      (c.aliases ?? []).some((a) => a.toLowerCase() === name.toLowerCase())
    )
  const canCreate =
    !strictMode &&
    !exactAliasHit &&
    name !== "" &&
    classNameError(name, names) === null

  const options: Option[] = [
    ...matches.map(
      (option): Option => ({
        kind: "class",
        option,
        matchedAlias: matchedAliasOf(option, query),
      })
    ),
    ...(canCreate ? [{ kind: "create", name } as Option] : []),
  ]

  const exactCurrentIndex =
    name === ""
      ? options.findIndex(
          (option) => option.kind === "class" && option.option.name === current
        )
      : -1
  const currentIndex =
    name === ""
      ? exactCurrentIndex !== -1
        ? exactCurrentIndex
        : current
          ? options.findIndex(
              (option) =>
                option.kind === "class" &&
                (option.option.aliases ?? []).some(
                  (a) => a.toLowerCase() === current.toLowerCase()
                )
            )
          : -1
      : -1
  const chosenIndex =
    activeKey === null
      ? -1
      : options.findIndex((option) => optionKey(option) === activeKey)
  const activeIndex =
    chosenIndex !== -1 ? chosenIndex : Math.max(0, currentIndex)
  const activeOption = options[activeIndex]

  useLayoutEffect(() => {
    if (activeKey === null) {
      scrollToOption(
        listRef.current,
        document.getElementById(`${listId}-${activeIndex}`)
      )
    }
  }, [activeKey, activeIndex, listId])

  const pick = (option: Option | undefined) => {
    if (!option) {
      return
    }
    if (option.kind === "class") {
      onPick(option.option.name, false)
    } else {
      onPick(option.name, true)
    }
  }

  const moveActive = (index: number) => {
    const option = options[index]
    if (!option) {
      return
    }
    setActiveKey(optionKey(option))
    scrollToOption(
      listRef.current,
      document.getElementById(`${listId}-${index}`)
    )
  }

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) {
      return
    }
    if (query === "") {
      const hk = pickerHotkey(event)
      const option = hk ? optionByHotkey(candidates, hk) : undefined
      if (option) {
        event.preventDefault()
        onPick(option.name, false)
        return
      }
    }
    switch (event.key) {
      case "ArrowDown":
        event.preventDefault()
        moveActive((activeIndex + 1) % Math.max(1, options.length))
        return
      case "ArrowUp":
        event.preventDefault()
        moveActive(
          (activeIndex - 1 + options.length) % Math.max(1, options.length)
        )
        return
      case "Enter":
        event.preventDefault()
        pick(options[activeIndex])
        return
      case "Escape":
        event.preventDefault()
        event.stopPropagation()
        onClose()
        return
      case "Tab":
        event.preventDefault()
        return
    }
  }

  const error = name !== "" && !canCreate && matches.length === 0
  const activeDesc =
    activeOption?.kind === "class"
      ? activeOption.option.description ||
        activeOption.option.distinguishingTips
      : null

  return (
    <div
      ref={rootRef}
      className={cn(
        "absolute z-20 flex max-h-[calc(100%-1rem)] w-80 max-w-[calc(100%-1rem)] flex-col gap-2 rounded-lg border bg-popover p-2 text-popover-foreground shadow-lg",
        !anchor && "top-4 left-1/2 max-h-[calc(100%-2rem)] -translate-x-1/2",
        className
      )}
      onPointerDown={(event) => event.stopPropagation()}
      onMouseDown={(event) => {
        if (event.target !== inputRef.current) {
          event.preventDefault()
        }
      }}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      <div className="flex shrink-0 items-center justify-between gap-2 px-1">
        <p className="text-xs font-medium text-muted-foreground">{title}</p>
        {strictMode && (
          <Badge
            variant="secondary"
            className="h-4 gap-1 px-1.5 text-[10px] font-normal"
            title="当前标签体系启用了严格模式，仅允许选择已定义的标准类别"
          >
            <ShieldCheck className="size-2.5" />
            严格模式
          </Badge>
        )}
      </div>
      <Input
        ref={inputRef}
        value={query}
        onChange={(event) => {
          setQuery(event.target.value)
          setActiveKey(null)
          listRef.current?.scrollTo({ top: 0 })
        }}
        onKeyDown={onKeyDown}
        onBlur={(event) => {
          const root = rootRef.current
          if (root && closesOnBlur(root, event.relatedTarget)) {
            onClose()
          }
        }}
        placeholder={
          strictMode ? "搜索规范名、中文名或别名" : "搜索类别、别名或输入新名称"
        }
        aria-label="类别"
        role="combobox"
        aria-expanded
        aria-controls={listId}
        aria-activedescendant={
          options.length > 0 ? `${listId}-${activeIndex}` : undefined
        }
        className="h-8 shrink-0"
      />
      <ul
        ref={listRef}
        id={listId}
        role="listbox"
        aria-label="类别"
        className="relative max-h-60 min-h-0 overflow-y-auto"
      >
        {options.map((option, index) => {
          const hotkey =
            option.kind === "class" ? option.option.hotkey : null
          return (
            <li
              key={optionKey(option)}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={index === activeIndex}
              tabIndex={-1}
              onPointerMove={(event) => {
                const point = { x: event.clientX, y: event.clientY }
                const moved = pointerMoved(lastPointer.current, point, {
                  x: event.movementX,
                  y: event.movementY,
                })
                lastPointer.current = point
                if (moved) {
                  setActiveKey(optionKey(option))
                }
              }}
              onClick={() => pick(option)}
              className={cn(
                "flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-sm",
                index === activeIndex && "bg-accent text-accent-foreground"
              )}
            >
              {option.kind === "class" ? (
                <>
                  <span
                    className="size-2.5 shrink-0 rounded-sm"
                    style={{ backgroundColor: option.option.color }}
                    aria-hidden
                  />
                  <div className="flex min-w-0 flex-1 flex-col">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={cn(
                          "truncate",
                          option.option.archived &&
                            "text-muted-foreground line-through"
                        )}
                      >
                        {option.option.name}
                      </span>
                      {option.option.displayName && (
                        <span className="truncate text-xs text-muted-foreground">
                          {option.option.displayName}
                        </span>
                      )}
                    </div>
                    {(option.matchedAlias ||
                      (option.option.groupPath &&
                        option.option.groupPath.length > 0)) && (
                      <span className="truncate text-[10px] text-muted-foreground">
                        {option.matchedAlias
                          ? `别名命中：${option.matchedAlias}`
                          : option.option.groupPath?.join(" / ")}
                      </span>
                    )}
                  </div>
                  {option.option.archived && (
                    <Badge
                      variant="outline"
                      className="h-4 shrink-0 px-1 text-[10px] font-normal text-muted-foreground"
                    >
                      已停用
                    </Badge>
                  )}
                  {flagUnlisted && option.option.source === "dataset" && (
                    <Badge
                      variant="outline"
                      className="h-5 shrink-0 border-amber-500/50 px-1.5 text-[10px] font-normal text-amber-700 dark:text-amber-500"
                      title="不在数据集所属项目的类别列表中：训练时导出 YOLO 不包含这个类别的框"
                    >
                      不在类别列表
                    </Badge>
                  )}
                  {option.option.name === current && (
                    <span className="shrink-0 text-xs text-muted-foreground">
                      当前
                    </span>
                  )}
                  {hotkey && <Kbd>{formatClassHotkey(hotkey)}</Kbd>}
                </>
              ) : (
                <>
                  <Plus className="size-3.5 shrink-0 text-muted-foreground" />
                  <span className="min-w-0 flex-1 truncate">
                    新类别“{option.name}”
                  </span>
                </>
              )}
            </li>
          )
        })}
        {options.length === 0 && (
          <li className="px-2 py-1.5 text-sm text-muted-foreground">
            {error
              ? strictMode
                ? "严格模式：未匹配到标准类别（不可新建自由标签）"
                : (classNameError(name, names) ?? "没有匹配的类别")
              : "输入类别名称"}
          </li>
        )}
      </ul>
      {activeDesc && (
        <div className="shrink-0 rounded-md border bg-muted/40 px-2 py-1.5 text-[11px] leading-relaxed text-muted-foreground">
          {activeOption?.kind === "class" && activeOption.option.description && (
            <p className="line-clamp-2">{activeOption.option.description}</p>
          )}
          {activeOption?.kind === "class" &&
            activeOption.option.distinguishingTips && (
              <p className="line-clamp-2 text-[10px] opacity-85">
                区分要点：{activeOption.option.distinguishingTips}
              </p>
            )}
        </div>
      )}
      {status && <StatusLine status={status} />}
    </div>
  )
}

function StatusLine({ status }: { status: CandidateStatus }) {
  return (
    <div className="flex shrink-0 items-center gap-1.5 px-1 text-xs text-muted-foreground">
      {status.state === "loading" ? (
        <>
          <Spinner className="size-3" />
          正在读取候选类别…
        </>
      ) : (
        <>
          <span className="min-w-0 flex-1 truncate" title={status.message}>
            部分候选类别读取失败
          </span>
          <button
            type="button"
            tabIndex={-1}
            onClick={() => {
              if (!status.retrying) {
                status.onRetry()
              }
            }}
            className="flex shrink-0 items-center gap-1 rounded-sm px-1 text-foreground underline-offset-2 hover:underline"
          >
            {status.retrying && <Spinner className="size-3" />}
            重试
          </button>
        </>
      )}
    </div>
  )
}
