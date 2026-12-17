import { useState, type FormEvent } from "react"
import { useMutation } from "@tanstack/react-query"
import { Folder, Plus, RotateCcw, Tag, X } from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { classNameError } from "@/features/annotation/classes"
import { LABEL_PALETTE, labelColor } from "@/features/datasets/label-colors"
import {
  createLabelTaxonomyNode,
  updateLabelTaxonomyNode,
  VALID_HOTKEYS,
  type LabelTaxonomyDetail,
  type LabelTaxonomyNode,
  type TaxonomyNodeKind,
} from "@/features/labels/api"
import { validParentOptions } from "@/features/labels/tree"
import { cn } from "@/lib/utils"

type NodeEditorDialogProps = {
  taxonomy: LabelTaxonomyDetail
  /** 非空表示编辑已有节点；null 表示新建节点。 */
  editing: LabelTaxonomyNode | null
  /** 新建时预填的父节点 ID 与节点类型。 */
  defaultParentId?: number | null
  defaultKind?: TaxonomyNodeKind
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function NodeEditorDialog({
  taxonomy,
  editing,
  defaultParentId = null,
  defaultKind = "class",
  open,
  onOpenChange,
}: NodeEditorDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[min(92dvh,820px)] flex-col gap-4 sm:max-w-xl">
        {open && (
          <NodeEditorForm
            taxonomy={taxonomy}
            editing={editing}
            defaultParentId={defaultParentId}
            defaultKind={defaultKind}
            onClose={() => onOpenChange(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function NodeEditorForm({
  taxonomy,
  editing,
  defaultParentId,
  defaultKind,
  onClose,
}: {
  taxonomy: LabelTaxonomyDetail
  editing: LabelTaxonomyNode | null
  defaultParentId: number | null
  defaultKind: TaxonomyNodeKind
  onClose: () => void
}) {
  const [kind, setKind] = useState<TaxonomyNodeKind>(
    editing?.kind ?? defaultKind
  )
  const [parentId, setParentId] = useState<string>(
    (editing ? editing.parent_id : defaultParentId) !== null
      ? String(editing ? editing.parent_id : defaultParentId)
      : "__root__"
  )
  const [name, setName] = useState(editing?.name ?? "")
  const [displayName, setDisplayName] = useState(editing?.display_name ?? "")
  const [color, setColor] = useState(editing?.color ?? "")
  const [hotkey, setHotkey] = useState(editing?.hotkey ?? "")
  const [aliases, setAliases] = useState<string[]>(editing?.aliases ?? [])
  const [aliasDraft, setAliasDraft] = useState("")
  const [aliasError, setAliasError] = useState<string | null>(null)
  const [description, setDescription] = useState(editing?.description ?? "")
  const [tips, setTips] = useState(editing?.distinguishing_tips ?? "")
  const [archived, setArchived] = useState(editing?.archived ?? false)

  const otherNodes = taxonomy.nodes.filter((n) => n.id !== editing?.id)
  const otherClassNames = otherNodes
    .filter((n) => n.kind === "class")
    .map((n) => n.name)
  const hotkeyOwners = new Map<string, string>()
  const otherAliasOwners = new Map<string, string>()
  for (const n of otherNodes) {
    if (n.kind === "class") {
      if (n.hotkey) hotkeyOwners.set(n.hotkey, n.name)
      for (const a of n.aliases) {
        otherAliasOwners.set(a, n.name)
      }
    }
  }

  const parentCandidates = validParentOptions(
    taxonomy.nodes,
    editing?.id ?? null
  )

  const resolvedParentId = parentId === "__root__" ? null : Number(parentId)
  const trimmedName = name.trim()
  const duplicateSiblingGroup =
    kind === "group" &&
    trimmedName !== "" &&
    otherNodes.some(
      (n) =>
        n.kind === "group" &&
        n.parent_id === resolvedParentId &&
        n.name === trimmedName
    )
  const nameErr =
    kind === "class"
      ? (classNameError(trimmedName, otherClassNames) ??
        (otherAliasOwners.has(trimmedName)
          ? `规范名与“${otherAliasOwners.get(trimmedName)}”的别名冲突`
          : aliases.includes(trimmedName)
            ? "规范名不能与已添加的别名相同"
            : null))
      : trimmedName === ""
        ? "请输入分组名称"
        : [...trimmedName].length > 100
          ? "分组名称不能超过 100 个字符"
          : duplicateSiblingGroup
            ? "同一层级下已存在同名分组"
            : null

  const effectiveColor = color || (trimmedName ? labelColor(trimmedName) : "#3b82f6")

  const mergeAliasDraft = (
    currentAliases: string[],
    rawDraft: string
  ): { aliases: string[]; error: string | null } => {
    const parts = rawDraft
      .split(/[,，\n]/)
      .map((s) => s.trim())
      .filter(Boolean)
    if (parts.length === 0) {
      return { aliases: currentAliases, error: null }
    }
    const next = [...currentAliases]
    for (const part of parts) {
      const formatErr = classNameError(part, [])
      if (formatErr) {
        return { aliases: currentAliases, error: `别名“${part}”无效：${formatErr}` }
      }
      if (part === trimmedName) {
        return {
          aliases: currentAliases,
          error: `别名“${part}”不能与自身规范名相同`,
        }
      }
      if (otherClassNames.includes(part)) {
        return {
          aliases: currentAliases,
          error: `别名“${part}”与体系内已有类别规范名冲突`,
        }
      }
      if (otherAliasOwners.has(part)) {
        return {
          aliases: currentAliases,
          error: `别名“${part}”已被类别“${otherAliasOwners.get(part)}”占用`,
        }
      }
      if (!next.includes(part)) {
        next.push(part)
      }
    }
    if (next.length > 50) {
      return { aliases: currentAliases, error: "单个类别的别名数量不能超过 50 个" }
    }
    return { aliases: next, error: null }
  }

  const addAliasFromDraft = () => {
    const { aliases: merged, error } = mergeAliasDraft(aliases, aliasDraft)
    if (error !== null) {
      setAliasError(error)
      return
    }
    setAliases(merged)
    setAliasDraft("")
    setAliasError(null)
  }

  const save = useMutation({
    mutationFn: (finalAliases: string[]) => {
      if (editing) {
        return updateLabelTaxonomyNode(taxonomy.id, editing.id, {
          parent_id: resolvedParentId,
          kind,
          name: trimmedName,
          display_name: displayName.trim(),
          color,
          hotkey: kind === "class" ? hotkey : "",
          aliases: kind === "class" ? finalAliases : [],
          description: description.trim(),
          distinguishing_tips: tips.trim(),
          archived,
          base_version: taxonomy.version,
        })
      }
      return createLabelTaxonomyNode(taxonomy.id, {
        parent_id: resolvedParentId,
        kind,
        name: trimmedName,
        display_name: displayName.trim(),
        color,
        hotkey: kind === "class" ? hotkey : "",
        aliases: kind === "class" ? finalAliases : [],
        description: description.trim(),
        distinguishing_tips: tips.trim(),
        archived,
        base_version: taxonomy.version,
      })
    },
    onSuccess: () => {
      toast.success(
        editing
          ? `已保存“${trimmedName}”`
          : `已添加${kind === "group" ? "分组" : "类别"}“${trimmedName}”`
      )
      onClose()
    },
    onError: (err) => toast.error("保存失败", { description: err.message }),
  })

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (nameErr) return
    let finalAliases = aliases
    if (kind === "class" && aliasDraft.trim() !== "") {
      const { aliases: merged, error } = mergeAliasDraft(aliases, aliasDraft)
      if (error !== null) {
        setAliasError(error)
        return
      }
      finalAliases = merged
      setAliases(merged)
      setAliasDraft("")
      setAliasError(null)
    }
    save.mutate(finalAliases)
  }

  return (
    <form onSubmit={onSubmit} className="flex min-h-0 flex-1 flex-col gap-4">
      <DialogHeader>
        <DialogTitle>
          {editing ? `编辑${kind === "group" ? "分组" : "类别"}` : "新建标签节点"}
        </DialogTitle>
        <DialogDescription>
          支持 1~4 级树形层级：纯分组目录仅用于归类整理，可标注类别既可画框标注也可下挂子类别。
        </DialogDescription>
      </DialogHeader>

      <div className="-mx-1 flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-1">
        {/* Kind & Parent */}
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label>节点类型</Label>
            <div className="grid grid-cols-2 gap-1.5">
              <Button
                type="button"
                variant={kind === "class" ? "default" : "outline"}
                size="sm"
                onClick={() => setKind("class")}
              >
                <Tag className="size-3.5" />
                可标注类别
              </Button>
              <Button
                type="button"
                variant={kind === "group" ? "default" : "outline"}
                size="sm"
                onClick={() => {
                  setKind("group")
                  setHotkey("")
                  setAliases([])
                }}
              >
                <Folder className="size-3.5" />
                纯分组目录
              </Button>
            </div>
          </div>

          <div className="grid gap-1.5">
            <Label>上级节点（最多 4 级）</Label>
            <Select value={parentId} onValueChange={setParentId}>
              <SelectTrigger className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__root__">无（顶层根级）</SelectItem>
                {parentCandidates.map((n) => (
                  <SelectItem key={n.id} value={String(n.id)}>
                    {"　".repeat(n.depth - 1)}
                    {n.kind === "group" ? "📁 " : "🏷️ "}
                    {n.name}
                    {n.display_name ? ` · ${n.display_name}` : ""}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {/* Name & Display Name */}
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label htmlFor="node-name">
              {kind === "class" ? "规范名（写入 VOC / YOLO）" : "分组名称"}
            </Label>
            <Input
              id="node-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={kind === "class" ? "如 KeShang 或 磕伤" : "如 表面机械损伤"}
              aria-invalid={nameErr !== null && name !== ""}
              autoFocus
            />
            {name !== "" && nameErr && (
              <p className="text-xs text-destructive">{nameErr}</p>
            )}
          </div>

          <div className="grid gap-1.5">
            <Label htmlFor="node-display-name">中文显示名（可选）</Label>
            <Input
              id="node-display-name"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder={kind === "class" ? "如 磕伤（界面与标注提示显示）" : "可选补充展示名"}
              maxLength={80}
            />
          </div>
        </div>

        {/* Color */}
        {kind === "class" && (
          <div className="grid gap-2">
            <div className="flex items-center justify-between">
              <Label>显示颜色</Label>
              {color && (
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => setColor("")}
                >
                  <RotateCcw className="size-3" />
                  恢复按名自动配色
                </Button>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <label
                className="relative size-7 shrink-0 cursor-pointer overflow-hidden rounded-md border shadow-xs"
                style={{ backgroundColor: effectiveColor }}
                title="自定义取色"
              >
                <input
                  type="color"
                  value={effectiveColor}
                  onChange={(e) => setColor(e.target.value.toLowerCase())}
                  className="absolute inset-0 cursor-pointer opacity-0"
                  aria-label="选择自定义颜色"
                />
              </label>
              {LABEL_PALETTE.map((hex) => (
                <button
                  key={hex}
                  type="button"
                  onClick={() => setColor(hex)}
                  style={{ backgroundColor: hex }}
                  aria-label={`选择颜色 ${hex}`}
                  className={cn(
                    "size-6 rounded-md border transition-transform hover:scale-110",
                    color === hex && "ring-2 ring-foreground ring-offset-1"
                  )}
                />
              ))}
              <span className="ml-1 font-mono text-xs text-muted-foreground">
                {color ? color : `自动 (${effectiveColor})`}
              </span>
            </div>
          </div>
        )}

        {/* 20-Slot Hotkey Picker */}
        {kind === "class" && (
          <div className="grid gap-2">
            <div className="flex items-center justify-between">
              <Label>标注快捷键（可选，20 个零冲突键位）</Label>
              {hotkey && (
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => setHotkey("")}
                >
                  清除快捷键
                </Button>
              )}
            </div>
            <div className="grid grid-cols-5 gap-1.5 sm:grid-cols-10">
              {VALID_HOTKEYS.map((slot) => {
                const owner = hotkeyOwners.get(slot)
                const selected = hotkey === slot
                return (
                  <button
                    key={slot}
                    type="button"
                    disabled={Boolean(owner)}
                    onClick={() => setHotkey(selected ? "" : slot)}
                    title={
                      owner
                        ? `已被类别“${owner}”占用`
                        : selected
                          ? "点击取消绑定"
                          : `绑定快捷键 ${slot}`
                    }
                    className={cn(
                      "flex h-7 items-center justify-center rounded-md border px-1 font-mono text-[11px] transition-colors",
                      selected
                        ? "border-primary bg-primary text-primary-foreground font-semibold"
                        : owner
                          ? "cursor-not-allowed bg-muted/60 text-muted-foreground/50 line-through"
                          : "hover:bg-accent"
                    )}
                  >
                    {slot.replace("Shift+", "⇧")}
                  </button>
                )
              })}
            </div>
            <p className="text-xs text-muted-foreground">
              未显式绑定的类别在标注工作台中仍会自动按序补齐剩余未占用的数字键 1–9、0。
            </p>
          </div>
        )}

        {/* Aliases */}
        {kind === "class" && (
          <div className="grid gap-1.5">
            <Label htmlFor="node-alias-input">
              别名（输入回车或逗号添加，支持标注检索归一化与数据版本自动归并）
            </Label>
            <div className="flex gap-2">
              <Input
                id="node-alias-input"
                value={aliasDraft}
                onChange={(e) => {
                  setAliasDraft(e.target.value)
                  setAliasError(null)
                }}
                onKeyDown={(e) => {
                  if (
                    (e.key === "Enter" || e.key === ",") &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault()
                    addAliasFromDraft()
                  }
                }}
                placeholder="例如：磕伤、keshang、KS"
              />
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={addAliasFromDraft}
                disabled={!aliasDraft.trim()}
              >
                <Plus className="size-3.5" />
                添加
              </Button>
            </div>
            {aliasError && (
              <p className="text-xs text-destructive">{aliasError}</p>
            )}
            {aliases.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {aliases.map((a) => (
                  <Badge
                    key={a}
                    variant="secondary"
                    className="gap-1 pr-1 font-normal"
                  >
                    <span>{a}</span>
                    <button
                      type="button"
                      onClick={() => setAliases(aliases.filter((x) => x !== a))}
                      className="rounded-sm p-0.5 hover:bg-muted-foreground/20"
                      aria-label={`移除别名 ${a}`}
                    >
                      <X className="size-3" />
                    </button>
                  </Badge>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Definition & Tips */}
        <div className="grid gap-3">
          <div className="grid gap-1.5">
            <Label htmlFor="node-desc">
              {kind === "class" ? "缺陷定义 / 外观视觉特征（可选）" : "分组说明（可选）"}
            </Label>
            <Textarea
              id="node-desc"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder={
                kind === "class"
                  ? "描述缺陷典型形状、颜色、位置特征（同步作为标注提示及项目 VLM 视觉档案默认值）"
                  : "说明该大类包含的缺陷范围"
              }
              rows={2}
              maxLength={800}
            />
          </div>
          {kind === "class" && (
            <div className="grid gap-1.5">
              <Label htmlFor="node-tips">判定与区分要点（可选）</Label>
              <Textarea
                id="node-tips"
                value={tips}
                onChange={(e) => setTips(e.target.value)}
                placeholder="容易混淆的类别区分标准、放行/检出边界说明"
                rows={2}
                maxLength={800}
              />
            </div>
          )}
        </div>

        {/* Archived */}
        {kind === "class" && (
          <div className="flex items-center justify-between gap-3 rounded-lg border px-3 py-2.5">
            <div className="space-y-0.5">
              <Label htmlFor="node-archived" className="text-sm font-medium">
                停用归档
              </Label>
              <p className="text-xs text-muted-foreground">
                停用后标注选择框默认隐藏且不再推荐同步到新项目，但保留历史数据别名与展示兼容。
              </p>
            </div>
            <Switch
              id="node-archived"
              checked={archived}
              onCheckedChange={setArchived}
            />
          </div>
        )}
      </div>

      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={save.isPending || nameErr !== null}>
          {save.isPending && <Spinner />}
          {editing ? "保存修改" : "添加"}
        </Button>
      </DialogFooter>
    </form>
  )
}
