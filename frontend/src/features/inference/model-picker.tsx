/**
 * 按项目分组且支持实时搜索的模型选择器（用于在线推理测试右侧配置栏）。
 */
import { useMemo, useState } from "react"
import {
  Boxes,
  Check,
  ChevronsUpDown,
  FileWarning,
  Search,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover"
import type { Model } from "@/features/models/api"
import { modelArchLabel, taskLabel } from "@/features/models/yolo-versions"
import { cn } from "@/lib/utils"

type Props = {
  models: readonly Model[]
  loading?: boolean
  value: number | null
  onChange: (modelId: number) => void
  warmModelIds?: ReadonlySet<number>
}

export function ModelPicker({
  models,
  loading,
  value,
  onChange,
  warmModelIds,
}: Props) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState("")

  const selected = useMemo(
    () => models.find((m) => m.id === value) ?? null,
    [models, value]
  )

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase()
    const filtered = q
      ? models.filter((m) => {
          const hay = [
            m.project.name,
            `v${m.version}`,
            m.yolo_version,
            modelArchLabel(m),
            taskLabel(m.task),
            m.description,
            m.file_name,
          ]
            .join(" ")
            .toLowerCase()
          return hay.includes(q)
        })
      : models

    const byProject = new Map<
      number,
      { projectId: number; projectName: string; items: Model[] }
    >()
    for (const m of filtered) {
      let group = byProject.get(m.project.id)
      if (!group) {
        group = {
          projectId: m.project.id,
          projectName: m.project.name,
          items: [],
        }
        byProject.set(m.project.id, group)
      }
      group.items.push(m)
    }
    const list = Array.from(byProject.values())
    for (const g of list) {
      g.items.sort((a, b) => b.version - a.version)
    }
    list.sort((a, b) => a.projectName.localeCompare(b.projectName, "zh-CN"))
    return list
  }, [models, query])

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (!next) setQuery("")
      }}
    >
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          role="combobox"
          aria-expanded={open}
          className="h-auto min-h-10 w-full justify-between gap-2 px-3 py-2 text-left font-normal"
        >
          {selected ? (
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <Boxes className="size-4 shrink-0 text-primary" />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="truncate font-medium">
                    {selected.project.name}
                  </span>
                  <Badge
                    variant="secondary"
                    className="h-5 shrink-0 px-1.5 font-mono text-[11px]"
                  >
                    v{selected.version}
                  </Badge>
                </div>
                <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted-foreground">
                  <span className="truncate">{modelArchLabel(selected)}</span>
                  <span>·</span>
                  <span className="shrink-0">{taskLabel(selected.task)}</span>
                  {selected.info.class_names.length > 0 && (
                    <>
                      <span>·</span>
                      <span className="shrink-0">
                        {selected.info.class_names.length} 类
                      </span>
                    </>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <span className="truncate text-muted-foreground">
              {loading ? "加载模型仓库中…" : "选择要测试的模型权重"}
            </span>
          )}
          <ChevronsUpDown className="size-4 shrink-0 opacity-50" />
        </Button>
      </PopoverTrigger>

      <PopoverContent
        align="end"
        className="w-[340px] p-0"
        onOpenAutoFocus={(e) => e.preventDefault()}
      >
        <div className="flex items-center border-b px-2.5 py-2">
          <Search className="mr-2 size-4 shrink-0 text-muted-foreground" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索项目名、版本、架构或备注…"
            className="h-7 border-0 bg-transparent px-0 text-sm shadow-none focus-visible:ring-0"
          />
        </div>

        <div className="max-h-80 overflow-y-auto p-1.5">
          {groups.length === 0 ? (
            <div className="py-8 text-center text-xs text-muted-foreground">
              {models.length === 0
                ? "模型仓库暂无模型，请先上传或训练模型"
                : "没有匹配的模型"}
            </div>
          ) : (
            groups.map((group) => (
              <div key={group.projectId} className="mb-2 last:mb-0">
                <div className="px-2 py-1 text-[11px] font-medium text-muted-foreground">
                  {group.projectName}
                </div>
                <div className="grid gap-0.5">
                  {group.items.map((m) => {
                    const isSelected = m.id === value
                    const isWarm = warmModelIds?.has(m.id) ?? false
                    return (
                      <button
                        key={m.id}
                        type="button"
                        disabled={m.file_missing}
                        onClick={() => {
                          onChange(m.id)
                          setOpen(false)
                        }}
                        className={cn(
                          "flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors",
                          m.file_missing
                            ? "cursor-not-allowed opacity-50"
                            : "hover:bg-accent hover:text-accent-foreground",
                          isSelected && "bg-accent/80"
                        )}
                      >
                        <Check
                          className={cn(
                            "mt-0.5 size-3.5 shrink-0",
                            isSelected ? "opacity-100 text-primary" : "opacity-0"
                          )}
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono font-medium">
                              v{m.version}
                            </span>
                            <span className="truncate text-muted-foreground">
                              {modelArchLabel(m)}
                            </span>
                            <Badge
                              variant="outline"
                              className="h-4 px-1 text-[10px] font-normal"
                            >
                              {taskLabel(m.task)}
                            </Badge>
                            {isWarm && (
                              <Badge
                                variant="secondary"
                                className="h-4 bg-emerald-500/15 px-1 text-[10px] font-normal text-emerald-700 dark:text-emerald-400"
                              >
                                热驻留
                              </Badge>
                            )}
                            {m.file_missing && (
                              <Badge
                                variant="destructive"
                                className="h-4 gap-0.5 px-1 text-[10px] font-normal"
                              >
                                <FileWarning className="size-2.5" />
                                缺失
                              </Badge>
                            )}
                          </div>
                          {(m.description || m.info.class_names.length > 0) && (
                            <div className="mt-0.5 truncate text-[11px] text-muted-foreground">
                              {m.info.class_names.length > 0
                                ? `${m.info.class_names.length} 类`
                                : ""}
                              {m.info.class_names.length > 0 && m.description
                                ? " · "
                                : ""}
                              {m.description}
                            </div>
                          )}
                        </div>
                      </button>
                    )
                  })}
                </div>
              </div>
            ))
          )}
        </div>
      </PopoverContent>
    </Popover>
  )
}
