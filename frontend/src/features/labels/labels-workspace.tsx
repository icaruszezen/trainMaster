import { useMemo, useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import {
  Archive,
  ArchiveRestore,
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileJson,
  FileText,
  Folder,
  FolderKanban,
  FolderPlus,
  MoreHorizontal,
  Pencil,
  Plus,
  Search,
  ShieldCheck,
  Tag,
  Tags,
  Trash2,
  Upload,
} from "lucide-react"
import { Link, useSearchParams } from "react-router"
import { toast } from "sonner"

import { PageHeader } from "@/components/page-header"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { Kbd } from "@/components/ui/kbd"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import { labelColor } from "@/features/datasets/label-colors"
import { LoadError } from "@/features/datasets/load-error"
import {
  exportLabelTaxonomyURL,
  labelTaxonomiesQuery,
  labelTaxonomyQuery,
  replaceLabelTaxonomyNodes,
  updateLabelTaxonomy,
  updateLabelTaxonomyNode,
  type LabelTaxonomyDetail,
  type LabelTaxonomyNode,
  type TaxonomyNodeKind,
} from "@/features/labels/api"
import { DeleteNodeDialog } from "@/features/labels/delete-node-dialog"
import { NodeEditorDialog } from "@/features/labels/node-editor-dialog"
import {
  CreateTaxonomyDialog,
  DeleteTaxonomyDialog,
  DuplicateTaxonomyDialog,
  EditTaxonomyDialog,
  ExtractFromProjectDialog,
  ImportClassesTxtDialog,
  ImportTaxonomyJsonDialog,
} from "@/features/labels/taxonomy-dialogs"
import {
  filterTreeNodes,
  reorderSiblingMove,
  TAXONOMY_MAX_DEPTH,
} from "@/features/labels/tree"
import { useDebouncedValue } from "@/hooks/use-debounced-value"
import { startDownload } from "@/lib/download"
import { formatNumber } from "@/lib/format"
import { cn } from "@/lib/utils"

export function LabelsWorkspace() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [listSearch, setListSearch] = useState("")
  const debouncedListSearch = useDebouncedValue(listSearch, 200)

  const listQuery = useQuery(labelTaxonomiesQuery(debouncedListSearch))
  const taxonomies = useMemo(
    () => listQuery.data?.items ?? [],
    [listQuery.data]
  )

  const paramId = Number(searchParams.get("id") ?? "0")
  const selectedId = useMemo(() => {
    if (paramId > 0 && taxonomies.some((t) => t.id === paramId)) {
      return paramId
    }
    return taxonomies[0]?.id ?? null
  }, [paramId, taxonomies])

  const selectTaxonomy = (id: number | null) => {
    const next = new URLSearchParams(searchParams)
    if (id !== null) {
      next.set("id", String(id))
    } else {
      next.delete("id")
    }
    setSearchParams(next, { replace: true })
  }

  const detailQuery = useQuery({
    ...labelTaxonomyQuery(selectedId ?? 0),
    enabled: selectedId !== null,
  })

  const [createOpen, setCreateOpen] = useState(false)
  const [extractOpen, setExtractOpen] = useState(false)
  const [importJsonOpen, setImportJsonOpen] = useState(false)

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        title="标签体系"
        description="按产线、工艺或客户统一维护多套缺陷/目标类别树、颜色、快捷键、别名与判定口径，供项目与独立数据集跨处复用。"
        actions={
          <>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setExtractOpen(true)}
            >
              <FolderKanban className="size-4" />
              从项目提取
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setImportJsonOpen(true)}
            >
              <Upload className="size-4" />
              导入 JSON
            </Button>
            <Button size="sm" onClick={() => setCreateOpen(true)}>
              <Plus className="size-4" />
              新建体系
            </Button>
          </>
        }
      />

      {listQuery.error && listQuery.data === undefined ? (
        <LoadError
          title="无法获取标签体系列表"
          error={listQuery.error}
          retrying={listQuery.isFetching}
          onRetry={() => listQuery.refetch()}
        />
      ) : listQuery.isPending ? (
        <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)]">
          <Skeleton className="h-96 rounded-xl" />
          <Skeleton className="h-96 rounded-xl" />
        </div>
      ) : taxonomies.length === 0 && !debouncedListSearch ? (
        <Empty className="border py-14">
          <EmptyHeader className="max-w-lg">
            <EmptyMedia variant="icon">
              <Tags />
            </EmptyMedia>
            <EmptyTitle>还没有标签体系</EmptyTitle>
            <EmptyDescription>
              建立可复用的缺陷标签体系后，多个项目可按需软绑定并继承统一的颜色、20 键位快捷键、别名映射与缺陷定义，同时各自保留独立的 YOLO 类别顺序。
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent className="flex-row flex-wrap justify-center gap-2">
            <Button size="sm" onClick={() => setCreateOpen(true)}>
              <Plus />
              新建标签体系
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => setExtractOpen(true)}
            >
              <FolderKanban />
              从现有项目一键提取
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => setImportJsonOpen(true)}
            >
              <FileJson />
              导入 JSON
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <div className="grid items-start gap-4 lg:grid-cols-[290px_minmax(0,1fr)]">
          {/* Left: Taxonomy list */}
          <Card className="gap-3 py-4">
            <CardHeader className="px-4 pb-0">
              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  value={listSearch}
                  onChange={(e) => setListSearch(e.target.value)}
                  placeholder="搜索体系、类别或别名…"
                  className="h-8 pl-8 text-sm"
                />
              </div>
            </CardHeader>
            <CardContent className="px-2">
              {taxonomies.length === 0 ? (
                <p className="px-2 py-8 text-center text-xs text-muted-foreground">
                  没有匹配的标签体系
                </p>
              ) : (
                <ul className="grid gap-1" role="listbox" aria-label="标签体系列表">
                  {taxonomies.map((item) => {
                    const active = item.id === selectedId
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          role="option"
                          aria-selected={active}
                          onClick={() => selectTaxonomy(item.id)}
                          className={cn(
                            "flex w-full flex-col gap-1 rounded-lg px-3 py-2.5 text-left transition-colors",
                            active
                              ? "bg-accent text-accent-foreground"
                              : "hover:bg-muted/60"
                          )}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="min-w-0 flex-1 truncate text-sm font-medium">
                              {item.name}
                            </span>
                            {item.strict_mode && (
                              <Badge
                                variant="outline"
                                className="h-4 shrink-0 px-1 text-[10px] font-normal"
                              >
                                严格
                              </Badge>
                            )}
                          </div>
                          {item.description && (
                            <p className="line-clamp-1 text-xs text-muted-foreground">
                              {item.description}
                            </p>
                          )}
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] text-muted-foreground tabular-nums">
                            <span>{formatNumber(item.active_class_count)} 类</span>
                            {item.alias_count > 0 && (
                              <span>{formatNumber(item.alias_count)} 别名</span>
                            )}
                            <span>
                              {formatNumber(item.bound_project_count)} 个项目
                            </span>
                          </div>
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </CardContent>
          </Card>

          {/* Right: Active taxonomy detail & tree editor */}
          <div className="min-w-0">
            {selectedId === null ? (
              <Card>
                <CardContent className="py-12 text-center text-sm text-muted-foreground">
                  请选择左侧的标签体系查看和编辑
                </CardContent>
              </Card>
            ) : detailQuery.isPending ? (
              <Skeleton className="h-[460px] rounded-xl" />
            ) : detailQuery.error && !detailQuery.data ? (
              <LoadError
                title="无法读取标签体系详情"
                error={detailQuery.error}
                retrying={detailQuery.isFetching}
                onRetry={() => detailQuery.refetch()}
              />
            ) : detailQuery.data ? (
              <TaxonomyDetailPanel
                key={detailQuery.data.id}
                taxonomy={detailQuery.data}
                onSelectTaxonomy={selectTaxonomy}
              />
            ) : null}
          </div>
        </div>
      )}

      <CreateTaxonomyDialog
        open={createOpen}
        onOpenChange={setCreateOpen}
        onCreated={(detail) => selectTaxonomy(detail.id)}
      />
      <ExtractFromProjectDialog
        open={extractOpen}
        onOpenChange={setExtractOpen}
        onExtracted={(detail) => selectTaxonomy(detail.id)}
      />
      <ImportTaxonomyJsonDialog
        open={importJsonOpen}
        onOpenChange={setImportJsonOpen}
        onImported={(detail) => selectTaxonomy(detail.id)}
      />
    </div>
  )
}

function TaxonomyDetailPanel({
  taxonomy,
  onSelectTaxonomy,
}: {
  taxonomy: LabelTaxonomyDetail
  onSelectTaxonomy: (id: number | null) => void
}) {
  const [treeSearch, setTreeSearch] = useState("")
  const [showArchived, setShowArchived] = useState(false)
  const [collapsedIds, setCollapsedIds] = useState<Set<number>>(new Set())

  const [editMetaOpen, setEditMetaOpen] = useState(false)
  const [dupOpen, setDupOpen] = useState(false)
  const [deleteTaxOpen, setDeleteTaxOpen] = useState(false)
  const [importTxtOpen, setImportTxtOpen] = useState(false)

  const [nodeEditorState, setNodeEditorState] = useState<{
    open: boolean
    editing: LabelTaxonomyNode | null
    defaultParentId: number | null
    defaultKind: TaxonomyNodeKind
  }>({
    open: false,
    editing: null,
    defaultParentId: null,
    defaultKind: "class",
  })
  const [deletingNode, setDeletingNode] = useState<LabelTaxonomyNode | null>(
    null
  )

  const toggleStrict = useMutation({
    mutationFn: (strict_mode: boolean) =>
      updateLabelTaxonomy(taxonomy.id, {
        strict_mode,
        base_version: taxonomy.version,
      }),
    onSuccess: (updated) => {
      toast.success(
        updated.strict_mode ? "已开启严格标注模式" : "已关闭严格标注模式"
      )
    },
    onError: (err) => toast.error("切换失败", { description: err.message }),
  })

  const toggleArchive = useMutation({
    mutationFn: (node: LabelTaxonomyNode) =>
      updateLabelTaxonomyNode(taxonomy.id, node.id, {
        archived: !node.archived,
        base_version: taxonomy.version,
      }),
    onSuccess: (_, node) => {
      toast.success(
        node.archived ? `已恢复“${node.name}”` : `已停用归档“${node.name}”`
      )
    },
    onError: (err) => toast.error("操作失败", { description: err.message }),
  })

  const moveNode = useMutation({
    mutationFn: ({
      nodeId,
      direction,
    }: {
      nodeId: number
      direction: -1 | 1
    }) => {
      const payload = reorderSiblingMove(taxonomy.nodes, nodeId, direction)
      if (!payload) {
        throw new Error("已经处于边界位置")
      }
      return replaceLabelTaxonomyNodes(taxonomy.id, payload, taxonomy.version)
    },
    onError: (err) => toast.error("排序失败", { description: err.message }),
  })

  // Map parent_id -> child list for collapse & move-button enablement.
  const childrenByParent = useMemo(() => {
    const map = new Map<number | null, LabelTaxonomyNode[]>()
    for (const n of taxonomy.nodes) {
      const arr = map.get(n.parent_id) ?? []
      arr.push(n)
      map.set(n.parent_id, arr)
    }
    return map
  }, [taxonomy.nodes])

  const { visible, matchedIds } = useMemo(
    () => filterTreeNodes(taxonomy.nodes, treeSearch, showArchived),
    [taxonomy.nodes, treeSearch, showArchived]
  )

  // Respect collapsed parents only when not actively searching.
  const displayedNodes = useMemo(() => {
    if (treeSearch.trim() !== "") return visible
    const hiddenByCollapse = new Set<number>()
    const out: LabelTaxonomyNode[] = []
    for (const n of visible) {
      if (n.parent_id !== null && hiddenByCollapse.has(n.parent_id)) {
        hiddenByCollapse.add(n.id)
        continue
      }
      out.push(n)
      if (collapsedIds.has(n.id)) {
        hiddenByCollapse.add(n.id)
      }
    }
    return out
  }, [visible, collapsedIds, treeSearch])

  const toggleCollapse = (id: number) => {
    setCollapsedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  return (
    <div className="grid gap-4">
      {/* Header & Summary Card */}
      <Card>
        <CardHeader className="gap-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <CardTitle className="text-lg">{taxonomy.name}</CardTitle>
                {taxonomy.strict_mode && (
                  <Badge variant="secondary" className="gap-1">
                    <ShieldCheck className="size-3" />
                    严格标注模式
                  </Badge>
                )}
              </div>
              <CardDescription>
                {taxonomy.description || "暂无描述说明，可点击“编辑信息”补充适用产线与标注口径。"}
              </CardDescription>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setEditMetaOpen(true)}
              >
                <Pencil className="size-3.5" />
                编辑信息
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => setImportTxtOpen(true)}
              >
                <FileText className="size-3.5" />
                导入 classes.txt
              </Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" size="icon-sm" aria-label="更多操作">
                    <MoreHorizontal className="size-4" />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  <DropdownMenuItem
                    onClick={() =>
                      startDownload(
                        exportLabelTaxonomyURL(taxonomy.id, "json"),
                        `${taxonomy.name}.json`
                      )
                    }
                  >
                    <Download className="size-4" />
                    导出完整 JSON
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    onClick={() =>
                      startDownload(
                        exportLabelTaxonomyURL(taxonomy.id, "classes_txt", false),
                        `${taxonomy.name}-classes.txt`
                      )
                    }
                  >
                    <FileText className="size-4" />
                    导出 classes.txt（仅启用）
                  </DropdownMenuItem>
                  {taxonomy.archived_class_count > 0 && (
                    <DropdownMenuItem
                      onClick={() =>
                        startDownload(
                          exportLabelTaxonomyURL(taxonomy.id, "classes_txt", true),
                          `${taxonomy.name}-classes-all.txt`
                        )
                      }
                    >
                      <FileText className="size-4" />
                      导出 classes.txt（含已停用）
                    </DropdownMenuItem>
                  )}
                  <DropdownMenuItem onClick={() => setDupOpen(true)}>
                    <Copy className="size-4" />
                    复制体系
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    variant="destructive"
                    onClick={() => setDeleteTaxOpen(true)}
                  >
                    <Trash2 className="size-4" />
                    删除体系
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          </div>

          {/* Stats & strict mode quick toggle */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-3">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums">
              <span>
                启用类别{" "}
                <strong className="font-medium text-foreground">
                  {formatNumber(taxonomy.active_class_count)}
                </strong>
              </span>
              {taxonomy.archived_class_count > 0 && (
                <span>
                  已停用{" "}
                  <strong className="font-medium text-foreground">
                    {formatNumber(taxonomy.archived_class_count)}
                  </strong>
                </span>
              )}
              <span>
                分组{" "}
                <strong className="font-medium text-foreground">
                  {formatNumber(taxonomy.group_count)}
                </strong>
              </span>
              <span>
                快捷键{" "}
                <strong className="font-medium text-foreground">
                  {formatNumber(taxonomy.hotkey_count)} / 20
                </strong>
              </span>
              <span>
                别名{" "}
                <strong className="font-medium text-foreground">
                  {formatNumber(taxonomy.alias_count)}
                </strong>
              </span>
            </div>

            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <span className="text-muted-foreground">严格标注模式</span>
              <Switch
                checked={taxonomy.strict_mode}
                disabled={toggleStrict.isPending}
                onCheckedChange={(checked) => toggleStrict.mutate(checked)}
              />
            </label>
          </div>

          {/* Bound projects */}
          {taxonomy.bound_projects.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-muted-foreground">已绑定项目：</span>
              {taxonomy.bound_projects.map((p) => (
                <Link key={p.id} to={`/projects/${p.id}?tab=classes`}>
                  <Badge
                    variant="outline"
                    className="gap-1 font-normal hover:bg-accent"
                  >
                    <FolderKanban className="size-3 text-muted-foreground" />
                    {p.name}
                    <span className="text-muted-foreground">
                      ({p.class_count})
                    </span>
                  </Badge>
                </Link>
              ))}
            </div>
          )}
        </CardHeader>
      </Card>

      {/* Tree Editor Card */}
      <Card>
        <CardHeader className="gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <div className="relative max-w-xs flex-1">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  value={treeSearch}
                  onChange={(e) => setTreeSearch(e.target.value)}
                  placeholder="筛选规范名、中文名、别名或描述…"
                  className="h-8 pl-8 text-sm"
                />
              </div>
              {taxonomy.archived_class_count > 0 && (
                <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
                  <Switch
                    checked={showArchived}
                    onCheckedChange={setShowArchived}
                  />
                  显示已停用 ({taxonomy.archived_class_count})
                </label>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  setNodeEditorState({
                    open: true,
                    editing: null,
                    defaultParentId: null,
                    defaultKind: "group",
                  })
                }
              >
                <FolderPlus className="size-3.5" />
                新建分组
              </Button>
              <Button
                size="sm"
                onClick={() =>
                  setNodeEditorState({
                    open: true,
                    editing: null,
                    defaultParentId: null,
                    defaultKind: "class",
                  })
                }
              >
                <Plus className="size-3.5" />
                新建类别
              </Button>
            </div>
          </div>
        </CardHeader>

        <CardContent className="px-3 sm:px-4">
          {taxonomy.nodes.length === 0 ? (
            <Empty className="border border-dashed py-10">
              <EmptyHeader className="max-w-md">
                <EmptyMedia variant="icon">
                  <Tag />
                </EmptyMedia>
                <EmptyTitle className="text-base">体系内还没有类别</EmptyTitle>
                <EmptyDescription>
                  可以手动添加分组与缺陷类别，或直接点击右上角“导入 classes.txt”快速建立初始列表。
                </EmptyDescription>
              </EmptyHeader>
              <EmptyContent className="flex-row gap-2">
                <Button
                  size="sm"
                  onClick={() =>
                    setNodeEditorState({
                      open: true,
                      editing: null,
                      defaultParentId: null,
                      defaultKind: "class",
                    })
                  }
                >
                  <Plus />
                  新建类别
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => setImportTxtOpen(true)}
                >
                  <FileText />
                  导入 classes.txt
                </Button>
              </EmptyContent>
            </Empty>
          ) : displayedNodes.length === 0 ? (
            <p className="py-10 text-center text-sm text-muted-foreground">
              当前筛选条件下没有匹配的节点
            </p>
          ) : (
            <ul className="divide-y rounded-lg border" role="tree" aria-label="标签体系树">
              {displayedNodes.map((node) => {
                const siblings = childrenByParent.get(node.parent_id) ?? []
                const siblingIdx = siblings.findIndex((s) => s.id === node.id)
                const kids = childrenByParent.get(node.id) ?? []
                const hasKids = kids.length > 0
                const isCollapsed = collapsedIds.has(node.id)
                const dotColor = node.color || labelColor(node.name)
                const isMatch = matchedIds.has(node.id)

                return (
                  <li
                    key={node.id}
                    role="treeitem"
                    aria-expanded={hasKids ? !isCollapsed : undefined}
                    className={cn(
                      "group flex flex-col gap-1 px-2.5 py-2 transition-colors hover:bg-muted/40",
                      node.archived && "opacity-60",
                      isMatch && "bg-accent/40"
                    )}
                    style={{ paddingLeft: `${(node.depth - 1) * 22 + 10}px` }}
                  >
                    <div className="flex items-center gap-2">
                      {/* Collapse button */}
                      <button
                        type="button"
                        onClick={() => hasKids && toggleCollapse(node.id)}
                        disabled={!hasKids}
                        className={cn(
                          "flex size-5 shrink-0 items-center justify-center rounded-sm text-muted-foreground",
                          hasKids ? "hover:bg-accent hover:text-foreground" : "invisible"
                        )}
                        aria-label={isCollapsed ? "展开子节点" : "折叠子节点"}
                      >
                        {isCollapsed ? (
                          <ChevronRight className="size-3.5" />
                        ) : (
                          <ChevronDown className="size-3.5" />
                        )}
                      </button>

                      {/* Kind icon / color dot */}
                      {node.kind === "group" ? (
                        <Folder className="size-4 shrink-0 text-amber-500" />
                      ) : (
                        <span
                          className="size-3 shrink-0 rounded-full ring-1 ring-black/10 dark:ring-white/15"
                          style={{ backgroundColor: dotColor }}
                          title={node.color ? `指定颜色 ${node.color}` : `自动配色 ${dotColor}`}
                        />
                      )}

                      {/* Names & badges */}
                      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-1">
                        <span
                          className={cn(
                            "text-sm font-medium",
                            node.kind === "class" && "font-mono",
                            node.archived && "line-through"
                          )}
                        >
                          {node.name}
                        </span>
                        {node.display_name && (
                          <span className="text-sm text-muted-foreground">
                            {node.display_name}
                          </span>
                        )}
                        {node.kind === "group" && (
                          <Badge
                            variant="outline"
                            className="h-4 px-1.5 text-[10px] font-normal text-muted-foreground"
                          >
                            分组
                          </Badge>
                        )}
                        {node.archived && (
                          <Badge
                            variant="secondary"
                            className="h-4 px-1.5 text-[10px] font-normal"
                          >
                            已停用
                          </Badge>
                        )}
                        {node.hotkey && (
                          <Kbd className="text-[11px]">
                            {node.hotkey.replace("Shift+", "⇧")}
                          </Kbd>
                        )}
                        {node.aliases.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1">
                            {node.aliases.slice(0, 4).map((alias) => (
                              <Badge
                                key={alias}
                                variant="secondary"
                                className="h-4 px-1.5 text-[10px] font-normal text-muted-foreground"
                              >
                                别名: {alias}
                              </Badge>
                            ))}
                            {node.aliases.length > 4 && (
                              <span className="text-[10px] text-muted-foreground">
                                +{node.aliases.length - 4}
                              </span>
                            )}
                          </div>
                        )}
                      </div>

                      {/* Row actions */}
                      <div className="flex shrink-0 items-center gap-0.5 opacity-85 group-hover:opacity-100">
                        {node.depth < TAXONOMY_MAX_DEPTH && (
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon-sm"
                            title="在此节点下新增子节点"
                            aria-label={`在“${node.name}”下新增子节点`}
                            onClick={() =>
                              setNodeEditorState({
                                open: true,
                                editing: null,
                                defaultParentId: node.id,
                                defaultKind: "class",
                              })
                            }
                          >
                            <Plus className="size-3.5" />
                          </Button>
                        )}
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          title="上移"
                          aria-label="上移"
                          disabled={siblingIdx <= 0 || moveNode.isPending}
                          onClick={() =>
                            moveNode.mutate({ nodeId: node.id, direction: -1 })
                          }
                        >
                          <ArrowUp className="size-3.5" />
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          title="下移"
                          aria-label="下移"
                          disabled={
                            siblingIdx < 0 ||
                            siblingIdx >= siblings.length - 1 ||
                            moveNode.isPending
                          }
                          onClick={() =>
                            moveNode.mutate({ nodeId: node.id, direction: 1 })
                          }
                        >
                          <ArrowDown className="size-3.5" />
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          title="编辑"
                          aria-label={`编辑“${node.name}”`}
                          onClick={() =>
                            setNodeEditorState({
                              open: true,
                              editing: node,
                              defaultParentId: node.parent_id,
                              defaultKind: node.kind,
                            })
                          }
                        >
                          <Pencil className="size-3.5" />
                        </Button>
                        {node.kind === "class" && (
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon-sm"
                            title={node.archived ? "恢复启用" : "停用归档"}
                            aria-label={node.archived ? "恢复启用" : "停用归档"}
                            disabled={toggleArchive.isPending}
                            onClick={() => toggleArchive.mutate(node)}
                          >
                            {node.archived ? (
                              <ArchiveRestore className="size-3.5" />
                            ) : (
                              <Archive className="size-3.5" />
                            )}
                          </Button>
                        )}
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          title="删除"
                          aria-label={`删除“${node.name}”`}
                          className="text-muted-foreground hover:text-destructive"
                          onClick={() => setDeletingNode(node)}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>

                    {(node.description || node.distinguishing_tips) && (
                      <div className="pl-10 text-xs text-muted-foreground">
                        {node.description && (
                          <p className="line-clamp-1">{node.description}</p>
                        )}
                        {node.distinguishing_tips && (
                          <p className="line-clamp-1 text-[11px] opacity-80">
                            区分要点：{node.distinguishing_tips}
                          </p>
                        )}
                      </div>
                    )}
                  </li>
                )
              })}
            </ul>
          )}
        </CardContent>
      </Card>

      {/* Dialogs */}
      <EditTaxonomyDialog
        taxonomy={taxonomy}
        open={editMetaOpen}
        onOpenChange={setEditMetaOpen}
      />
      <DuplicateTaxonomyDialog
        taxonomy={taxonomy}
        open={dupOpen}
        onOpenChange={setDupOpen}
        onDuplicated={(detail) => onSelectTaxonomy(detail.id)}
      />
      <DeleteTaxonomyDialog
        taxonomy={taxonomy}
        open={deleteTaxOpen}
        onOpenChange={setDeleteTaxOpen}
        onDeleted={() => onSelectTaxonomy(null)}
      />
      <ImportClassesTxtDialog
        taxonomyId={taxonomy.id}
        nodes={taxonomy.nodes}
        open={importTxtOpen}
        onOpenChange={setImportTxtOpen}
      />
      <NodeEditorDialog
        taxonomy={taxonomy}
        editing={nodeEditorState.editing}
        defaultParentId={nodeEditorState.defaultParentId}
        defaultKind={nodeEditorState.defaultKind}
        open={nodeEditorState.open}
        onOpenChange={(open) =>
          setNodeEditorState((prev) => ({ ...prev, open }))
        }
      />
      <DeleteNodeDialog
        taxonomy={taxonomy}
        node={deletingNode}
        open={deletingNode !== null}
        onOpenChange={(open) => {
          if (!open) setDeletingNode(null)
        }}
      />
    </div>
  )
}
