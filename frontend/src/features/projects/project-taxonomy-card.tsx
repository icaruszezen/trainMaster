import { useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import {
  ArrowUpRight,
  Link2,
  Link2Off,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Tags,
} from "lucide-react"
import { Link } from "react-router"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { labelColor } from "@/features/datasets/label-colors"
import { labelTaxonomiesQuery } from "@/features/labels/api"
import { ExtractFromProjectDialog } from "@/features/labels/taxonomy-dialogs"
import {
  bindProjectLabelTaxonomy,
  projectTaxonomyDiffQuery,
  syncProjectLabelTaxonomy,
  type ProjectTaxonomyDiff,
  type ProjectTaxonomyRef,
} from "@/features/projects/api"

type ProjectTaxonomyCardProps = {
  projectId: number
  taxonomy: ProjectTaxonomyRef | null | undefined
  hasClasses: boolean
}

/**
 * 项目「类别」页顶部的标签体系软绑定卡片：
 * - 未绑定时支持选择已有标签体系绑定，或一键将当前项目类别提取为新体系；
 * - 已绑定时展示体系名称、严格模式标记，并自动检测结构差异（新增/停用/缺失/颜色覆盖），支持勾选增量同步。
 */
export function ProjectTaxonomyCard({
  projectId,
  taxonomy,
  hasClasses,
}: ProjectTaxonomyCardProps) {
  const [bindOpen, setBindOpen] = useState(false)
  const [syncOpen, setSyncOpen] = useState(false)
  const [extractOpen, setExtractOpen] = useState(false)

  const diffQuery = useQuery({
    ...projectTaxonomyDiffQuery(projectId),
    enabled: Boolean(taxonomy),
  })
  const diff = diffQuery.data

  const unbind = useMutation({
    mutationFn: () => bindProjectLabelTaxonomy(projectId, null, false),
    onSuccess: () => {
      toast.success("已解除标签体系关联", {
        description: "项目现有的类别列表与 YOLO 编号保持不变。",
      })
    },
    onError: (err) => toast.error("解除关联失败", { description: err.message }),
  })

  return (
    <>
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Tags className="size-4 text-primary" />
            关联标签体系
            {taxonomy && (
              <Link
                to={`/annotation/labels?id=${taxonomy.id}`}
                className="inline-flex items-center gap-1 text-sm font-medium text-primary underline-offset-4 hover:underline"
              >
                {taxonomy.name}
                <ArrowUpRight className="size-3.5" />
              </Link>
            )}
            {taxonomy?.strict_mode && (
              <Badge variant="secondary" className="gap-1 text-[11px]">
                <ShieldCheck className="size-3" />
                严格模式
              </Badge>
            )}
          </CardTitle>
          <CardDescription>
            {taxonomy
              ? "类别的颜色（未覆盖时）、中文显示名、20 键位快捷键、别名映射、层级路径与缺陷定义自动实时继承自该体系；本项目的类别子集与 YOLO 编号顺序保持独立。"
              : "软绑定一套标签体系后，项目可自动继承统一的缺陷颜色、快捷键、别名归一化与视觉档案定义，同时保护现有 YOLO 类别编号不被打乱。"}
          </CardDescription>
          <CardAction className="flex flex-wrap items-center gap-1.5">
            {taxonomy ? (
              <>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => setBindOpen(true)}
                >
                  <Link2 className="size-3.5" />
                  切换体系
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  disabled={unbind.isPending}
                  onClick={() => unbind.mutate()}
                >
                  {unbind.isPending ? (
                    <Spinner />
                  ) : (
                    <Link2Off className="size-3.5" />
                  )}
                  解绑
                </Button>
              </>
            ) : (
              <>
                {hasClasses && (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => setExtractOpen(true)}
                  >
                    <Sparkles className="size-3.5" />
                    提取为标签体系
                  </Button>
                )}
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => setBindOpen(true)}
                >
                  <Link2 className="size-3.5" />
                  关联标签体系
                </Button>
              </>
            )}
          </CardAction>
        </CardHeader>

        {taxonomy && diff?.has_changes && (
          <CardContent className="pt-0">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/5 px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-amber-800 dark:text-amber-300">
                <span className="font-medium">关联的标签体系有变更差异：</span>
                {diff.new_in_taxonomy.length > 0 && (
                  <span>新增 {diff.new_in_taxonomy.length} 个活跃类别未加入</span>
                )}
                {diff.archived_in_taxonomy.length > 0 && (
                  <span>{diff.archived_in_taxonomy.length} 个类别已在体系中停用</span>
                )}
                {diff.missing_in_taxonomy.length > 0 && (
                  <span>{diff.missing_in_taxonomy.length} 个项目类别不在体系中</span>
                )}
                {diff.color_overrides.length > 0 && (
                  <span>{diff.color_overrides.length} 个类别使用项目覆盖色</span>
                )}
              </div>
              {(diff.new_in_taxonomy.length > 0 ||
                diff.color_overrides.length > 0) && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setSyncOpen(true)}
                >
                  <RefreshCw className="size-3" />
                  查看差异并增量同步
                </Button>
              )}
            </div>
          </CardContent>
        )}
      </Card>

      <BindTaxonomyDialog
        projectId={projectId}
        currentTaxonomyId={taxonomy?.id ?? null}
        open={bindOpen}
        onOpenChange={setBindOpen}
      />

      {diff && (
        <SyncTaxonomyDialog
          projectId={projectId}
          diff={diff}
          open={syncOpen}
          onOpenChange={setSyncOpen}
        />
      )}

      <ExtractFromProjectDialog
        open={extractOpen}
        onOpenChange={setExtractOpen}
        defaultProjectId={projectId}
        onExtracted={() => {}}
      />
    </>
  )
}

function BindTaxonomyDialog({
  projectId,
  currentTaxonomyId,
  open,
  onOpenChange,
}: {
  projectId: number
  currentTaxonomyId: number | null
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <BindTaxonomyForm
            projectId={projectId}
            currentTaxonomyId={currentTaxonomyId}
            onClose={() => onOpenChange(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function BindTaxonomyForm({
  projectId,
  currentTaxonomyId,
  onClose,
}: {
  projectId: number
  currentTaxonomyId: number | null
  onClose: () => void
}) {
  const listQuery = useQuery(labelTaxonomiesQuery(""))
  const items = listQuery.data?.items ?? []
  const [selectedId, setSelectedId] = useState<string>(
    currentTaxonomyId ? String(currentTaxonomyId) : ""
  )
  const [syncNewClasses, setSyncNewClasses] = useState(true)
  const effectiveSelectedId =
    listQuery.isPending || items.some((t) => String(t.id) === selectedId)
      ? selectedId
      : ""

  const bind = useMutation({
    mutationFn: () =>
      bindProjectLabelTaxonomy(
        projectId,
        effectiveSelectedId ? Number(effectiveSelectedId) : null,
        syncNewClasses
      ),
    onSuccess: (p) => {
      toast.success(`已关联标签体系“${p.label_taxonomy_name}”`)
      onClose()
    },
    onError: (err) => toast.error("关联失败", { description: err.message }),
  })

  return (
    <>
      <DialogHeader>
        <DialogTitle>关联标签体系</DialogTitle>
        <DialogDescription>
          选择一套标签体系为当前项目提供统一颜色、快捷键、别名映射与缺陷定义。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3 py-1">
        {items.length === 0 && !listQuery.isPending ? (
          <div className="rounded-lg border border-dashed p-4 text-center text-sm text-muted-foreground">
            还没有可用的标签体系，请先前往{" "}
            <Link
              to="/annotation/labels"
              className="font-medium text-primary underline underline-offset-2"
              onClick={onClose}
            >
              标签体系
            </Link>{" "}
            新建或提取一套。
          </div>
        ) : (
          <>
            <div className="grid gap-1.5">
              <Label>选择标签体系</Label>
              <Select value={effectiveSelectedId} onValueChange={setSelectedId}>
                <SelectTrigger className="w-full">
                  <SelectValue placeholder="请选择一套标签体系" />
                </SelectTrigger>
                <SelectContent>
                  {items.map((t) => (
                    <SelectItem key={t.id} value={String(t.id)}>
                      {t.name}（{t.active_class_count} 类）
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-sm">
              <Checkbox
                checked={syncNewClasses}
                onCheckedChange={(v) => setSyncNewClasses(v === true)}
                className="mt-0.5"
              />
              <span className="grid gap-0.5">
                <span className="font-medium">
                  将体系中尚未加入的活跃类别追加到项目末尾
                </span>
                <span className="text-xs text-muted-foreground">
                  不会调整项目已有类别的顺序，完全保留原有 YOLO 类别编号。
                </span>
              </span>
            </label>
          </>
        )}
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button
          type="button"
          disabled={bind.isPending || !effectiveSelectedId}
          onClick={() => bind.mutate()}
        >
          {bind.isPending && <Spinner />}
          确认关联
        </Button>
      </DialogFooter>
    </>
  )
}

function SyncTaxonomyDialog({
  projectId,
  diff,
  open,
  onOpenChange,
}: {
  projectId: number
  diff: ProjectTaxonomyDiff
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[min(88dvh,720px)] flex-col gap-4 sm:max-w-lg">
        {open && (
          <SyncTaxonomyForm
            projectId={projectId}
            diff={diff}
            onClose={() => onOpenChange(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function SyncTaxonomyForm({
  projectId,
  diff,
  onClose,
}: {
  projectId: number
  diff: ProjectTaxonomyDiff
  onClose: () => void
}) {
  const [selectedAdds, setSelectedAdds] = useState<Set<string>>(
    () => new Set(diff.new_in_taxonomy.map((c) => c.name))
  )
  const [selectedColorResets, setSelectedColorResets] = useState<Set<string>>(
    () => new Set()
  )

  const sync = useMutation({
    mutationFn: () =>
      syncProjectLabelTaxonomy(projectId, {
        add_classes: [...selectedAdds],
        reset_colors: [...selectedColorResets],
        base_version: diff.version,
      }),
    onSuccess: () => {
      toast.success("已按所选项完成增量同步")
      onClose()
    },
    onError: (err) => toast.error("同步失败", { description: err.message }),
  })

  const toggleSet = (
    setter: React.Dispatch<React.SetStateAction<Set<string>>>,
    name: string
  ) => {
    setter((prev) => {
      const next = new Set(prev)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>从标签体系增量同步</DialogTitle>
        <DialogDescription>
          勾选要追加到项目类别列表末尾的新类别，或恢复使用体系颜色；已有类别的 YOLO 编号顺序不会改变。
        </DialogDescription>
      </DialogHeader>

      <div className="-mx-1 flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-1">
        {diff.new_in_taxonomy.length > 0 && (
          <div className="grid gap-2">
            <div className="flex items-center justify-between text-xs font-medium">
              <span>体系中新增的活跃类别（{diff.new_in_taxonomy.length}）</span>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() =>
                  setSelectedAdds(
                    selectedAdds.size === diff.new_in_taxonomy.length
                      ? new Set()
                      : new Set(diff.new_in_taxonomy.map((c) => c.name))
                  )
                }
              >
                {selectedAdds.size === diff.new_in_taxonomy.length
                  ? "取消全选"
                  : "全选"}
              </Button>
            </div>
            <ul className="divide-y rounded-lg border">
              {diff.new_in_taxonomy.map((c) => (
                <li key={c.name}>
                  <label className="flex cursor-pointer items-center gap-2.5 px-3 py-2 text-sm hover:bg-muted/40">
                    <Checkbox
                      checked={selectedAdds.has(c.name)}
                      onCheckedChange={() => toggleSet(setSelectedAdds, c.name)}
                    />
                    <span
                      className="size-2.5 shrink-0 rounded-full"
                      style={{
                        backgroundColor: c.color || labelColor(c.name),
                      }}
                    />
                    <span className="font-mono text-xs font-medium">
                      {c.name}
                    </span>
                    {c.display_name && (
                      <span className="text-xs text-muted-foreground">
                        {c.display_name}
                      </span>
                    )}
                    {c.group_path.length > 0 && (
                      <span className="ml-auto text-[11px] text-muted-foreground">
                        {c.group_path.join(" / ")}
                      </span>
                    )}
                  </label>
                </li>
              ))}
            </ul>
          </div>
        )}

        {diff.color_overrides.length > 0 && (
          <div className="grid gap-2">
            <span className="text-xs font-medium">
              使用项目自定义颜色的类别（勾选后清除覆盖，改为跟随体系颜色）
            </span>
            <ul className="divide-y rounded-lg border">
              {diff.color_overrides.map((cd) => (
                <li key={cd.class_name}>
                  <label className="flex cursor-pointer items-center gap-2.5 px-3 py-2 text-xs hover:bg-muted/40">
                    <Checkbox
                      checked={selectedColorResets.has(cd.class_name)}
                      onCheckedChange={() =>
                        toggleSet(setSelectedColorResets, cd.class_name)
                      }
                    />
                    <span className="font-mono font-medium">
                      {cd.class_name}
                    </span>
                    <span className="ml-auto flex items-center gap-1.5 text-muted-foreground">
                      <span
                        className="size-3 rounded-sm border"
                        style={{ backgroundColor: cd.project_color }}
                        title={`当前项目色 ${cd.project_color}`}
                      />
                      →
                      <span
                        className="size-3 rounded-sm border"
                        style={{ backgroundColor: cd.taxonomy_color }}
                        title={`体系色 ${cd.taxonomy_color}`}
                      />
                    </span>
                  </label>
                </li>
              ))}
            </ul>
          </div>
        )}

        {(diff.archived_in_taxonomy.length > 0 ||
          diff.missing_in_taxonomy.length > 0) && (
          <div className="rounded-lg border bg-muted/30 p-3 text-xs text-muted-foreground space-y-1">
            {diff.archived_in_taxonomy.length > 0 && (
              <p>
                已在体系中停用的项目类别：{diff.archived_in_taxonomy.join("、")}（仅提示，不自动移除以保护已有模型 ID）
              </p>
            )}
            {diff.missing_in_taxonomy.length > 0 && (
              <p>
                不在当前体系中的项目类别：{diff.missing_in_taxonomy.join("、")}
              </p>
            )}
          </div>
        )}
      </div>

      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button
          type="button"
          disabled={
            sync.isPending ||
            (selectedAdds.size === 0 && selectedColorResets.size === 0)
          }
          onClick={() => sync.mutate()}
        >
          {sync.isPending && <Spinner />}
          执行增量同步
        </Button>
      </DialogFooter>
    </>
  )
}
