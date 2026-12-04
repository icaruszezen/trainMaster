import { useMemo, useRef } from "react"
import { CheckCircle2, Code2, Maximize2, TriangleAlert } from "lucide-react"

import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

type Props = {
  value: string
  onChange: (next: string) => void
  disabled?: boolean
  minHeight?: number
  maxHeight?: number
  className?: string
  onOpenStudio?: () => void
  studioButtonLabel?: string
}

export function OpenCVCodeEditor({
  value,
  onChange,
  disabled = false,
  minHeight = 200,
  maxHeight = 360,
  className,
  onOpenStudio,
  studioButtonLabel = "展开编辑与试跑",
}: Props) {
  const gutterRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const lines = useMemo(() => {
    const arr = (value || "").split("\n")
    return Math.max(1, arr.length)
  }, [value])

  const hasRunFn = useMemo(
    () => /^\s*def\s+run\s*\(/m.test(value || ""),
    [value]
  )
  const hasSetupFn = useMemo(
    () => /^\s*def\s+setup\s*\(/m.test(value || ""),
    [value]
  )

  const handleScroll = () => {
    if (gutterRef.current && textareaRef.current) {
      gutterRef.current.scrollTop = textareaRef.current.scrollTop
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (disabled) return
    if (e.key === "Tab") {
      e.preventDefault()
      const el = e.currentTarget
      const start = el.selectionStart
      const end = el.selectionEnd
      const hasMultiLine = start !== end && value.slice(start, end).includes("\n")

      if (!e.shiftKey && !hasMultiLine) {
        const next = `${value.slice(0, start)}    ${value.slice(end)}`
        onChange(next)
        requestAnimationFrame(() => {
          el.selectionStart = el.selectionEnd = start + 4
        })
        return
      }

      // Block indent/dedent across all selected lines (or current line on Shift+Tab).
      const blockStart = value.lastIndexOf("\n", Math.max(0, start - 1)) + 1
      const effectiveEnd =
        end > start && value[end - 1] === "\n" ? end - 1 : end
      const nextNl = value.indexOf("\n", effectiveEnd)
      const blockEnd = nextNl === -1 ? value.length : nextNl
      const block = value.slice(blockStart, blockEnd)
      const linesArr = block.split("\n")

      if (!e.shiftKey) {
        const indented = linesArr.map((l) => `    ${l}`).join("\n")
        const next = `${value.slice(0, blockStart)}${indented}${value.slice(blockEnd)}`
        onChange(next)
        requestAnimationFrame(() => {
          el.selectionStart = start + 4
          el.selectionEnd = end + 4 * linesArr.length
        })
      } else {
        let firstRemoved = 0
        let totalRemoved = 0
        const dedented = linesArr
          .map((l, i) => {
            const remove = Math.min(4, l.match(/^ */)?.[0].length ?? 0)
            if (i === 0) firstRemoved = remove
            totalRemoved += remove
            return l.slice(remove)
          })
          .join("\n")
        if (totalRemoved > 0) {
          const next = `${value.slice(0, blockStart)}${dedented}${value.slice(blockEnd)}`
          onChange(next)
          requestAnimationFrame(() => {
            el.selectionStart = Math.max(blockStart, start - firstRemoved)
            el.selectionEnd = Math.max(blockStart, end - totalRemoved)
          })
        }
      }
    }
  }

  return (
    <div
      className={cn(
        "flex flex-col overflow-hidden rounded-lg border border-slate-700/70 bg-slate-950 text-slate-100 shadow-xs",
        className
      )}
    >
      {/* Top toolbar */}
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/90 px-2.5 py-1.5 text-[11px]">
        <div className="flex min-w-0 items-center gap-1.5 text-slate-300">
          <Code2 className="size-3.5 shrink-0 text-cyan-400" />
          <span className="truncate font-mono font-medium">opencv_node.py</span>
          <span className="text-slate-500">·</span>
          <span className="shrink-0 whitespace-nowrap tabular-nums text-slate-400">
            {lines} 行
          </span>
          {hasRunFn ? (
            <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
              <CheckCircle2 className="size-3" />
              run()
            </span>
          ) : (
            <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
              <TriangleAlert className="size-3" />
              缺少 def run()
            </span>
          )}
          {hasSetupFn && (
            <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] text-cyan-300">
              setup()
            </span>
          )}
        </div>
        {onOpenStudio && (
          <Button
            type="button"
            variant="ghost"
            size="xs"
            className="h-6 shrink-0 gap-1 whitespace-nowrap px-2 text-[11px] text-cyan-300 hover:bg-slate-800 hover:text-cyan-200"
            onClick={onOpenStudio}
          >
            <Maximize2 className="size-3" />
            {studioButtonLabel}
          </Button>
        )}
      </div>

      {/* Line-numbered code editor */}
      <div
        className="relative flex min-h-0 flex-1 font-mono text-xs leading-5"
        style={{
          minHeight: `${minHeight}px`,
          maxHeight: maxHeight > 0 ? `${maxHeight}px` : undefined,
        }}
      >
        <div
          ref={gutterRef}
          aria-hidden="true"
          className="w-10 shrink-0 select-none overflow-hidden border-r border-slate-800 bg-slate-900/60 py-2.5 pr-2 text-right font-mono text-[11px] leading-5 text-slate-500"
        >
          {Array.from({ length: lines }, (_, idx) => (
            <div key={idx}>{idx + 1}</div>
          ))}
        </div>
        <textarea
          ref={textareaRef}
          disabled={disabled}
          wrap="off"
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          autoCorrect="off"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onScroll={handleScroll}
          onKeyDown={handleKeyDown}
          placeholder="# 定义 def run(inputs, params, ctx) -> dict:"
          className="h-full w-full flex-1 resize-none overflow-auto whitespace-pre bg-transparent px-3 py-2.5 font-mono text-xs leading-5 text-slate-100 outline-none placeholder:text-slate-600 disabled:cursor-not-allowed disabled:opacity-75"
          style={{ tabSize: 4 }}
        />
      </div>
    </div>
  )
}
