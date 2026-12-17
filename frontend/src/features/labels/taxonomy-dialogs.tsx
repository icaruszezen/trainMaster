import { useRef, useState, type FormEvent } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import {
  FileJson,
  FileText,
  FolderKanban,
  TriangleAlert,
  Upload,
} from "lucide-react"
import { Link } from "react-router"
import { toast } from "sonner"

import { Alert, AlertDescription } from "@/components/ui/alert"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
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
import {
  createLabelTaxonomy,
  deleteLabelTaxonomy,
  duplicateLabelTaxonomy,
  extractLabelTaxonomyFromProject,
  importLabelTaxonomyClassesTxt,
  importLabelTaxonomyJSON,
  updateLabelTaxonomy,
  type LabelTaxonomyDetail,
  type LabelTaxonomyNode,
} from "@/features/labels/api"
import { validParentOptions } from "@/features/labels/tree"
import { projectsQuery } from "@/features/projects/api"

// ---- Create Taxonomy ----

export function CreateTaxonomyDialog({
  open,
  onOpenChange,
  onCreated,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  onCreated: (detail: LabelTaxonomyDetail) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <CreateTaxonomyForm
            onClose={() => onOpenChange(false)}
            onCreated={onCreated}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function CreateTaxonomyForm({
  onClose,
  onCreated,
}: {
  onClose: () => void
  onCreated: (detail: LabelTaxonomyDetail) => void
}) {
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [strictMode, setStrictMode] = useState(false)

  const create = useMutation({
    mutationFn: () =>
      createLabelTaxonomy({
        name: name.trim(),
        description: description.trim(),
        strict_mode: strictMode,
      }),
    onSuccess: (detail) => {
      toast.success(`已创建标签体系“${detail.name}”`)
      onClose()
      onCreated(detail)
    },
    onError: (err) => toast.error("创建失败", { description: err.message }),
  })

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim()) {
      toast.error("请输入标签体系名称")
      return
    }
    create.mutate()
  }

  return (
    <form onSubmit={onSubmit} className="grid gap-4">
      <DialogHeader>
        <DialogTitle>新建标签体系</DialogTitle>
        <DialogDescription>
          按产品线、工艺或客户建立独立的缺陷/目标标签体系，供多个项目复用。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3">
        <div className="grid gap-1.5">
          <Label htmlFor="tax-create-name">体系名称</Label>
          <Input
            id="tax-create-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="例如：镀锌磁材外观缺陷体系"
            maxLength={64}
            autoFocus
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="tax-create-desc">描述（可选）</Label>
          <Textarea
            id="tax-create-desc"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="适用产线、工件面别与通用标注口径说明…"
            rows={3}
            maxLength={500}
          />
        </div>
        <div className="flex items-center justify-between gap-3 rounded-lg border px-3 py-2.5">
          <div className="space-y-0.5">
            <Label htmlFor="tax-create-strict" className="text-sm font-medium">
              严格标注模式
            </Label>
            <p className="text-xs text-muted-foreground">
              开启后，标注与审图选择框仅允许选择已定义标准类别，隐藏自由输入新类别。
            </p>
          </div>
          <Switch
            id="tax-create-strict"
            checked={strictMode}
            onCheckedChange={setStrictMode}
          />
        </div>
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={create.isPending || !name.trim()}>
          {create.isPending && <Spinner />}
          创建
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Edit Taxonomy Metadata ----

export function EditTaxonomyDialog({
  taxonomy,
  open,
  onOpenChange,
}: {
  taxonomy: LabelTaxonomyDetail
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <EditTaxonomyForm
            taxonomy={taxonomy}
            onClose={() => onOpenChange(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function EditTaxonomyForm({
  taxonomy,
  onClose,
}: {
  taxonomy: LabelTaxonomyDetail
  onClose: () => void
}) {
  const [name, setName] = useState(taxonomy.name)
  const [description, setDescription] = useState(taxonomy.description)
  const [strictMode, setStrictMode] = useState(taxonomy.strict_mode)

  const update = useMutation({
    mutationFn: () =>
      updateLabelTaxonomy(taxonomy.id, {
        name: name.trim(),
        description: description.trim(),
        strict_mode: strictMode,
        base_version: taxonomy.version,
      }),
    onSuccess: () => {
      toast.success("标签体系信息已更新")
      onClose()
    },
    onError: (err) => toast.error("保存失败", { description: err.message }),
  })

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim()) {
      toast.error("请输入标签体系名称")
      return
    }
    update.mutate()
  }

  return (
    <form onSubmit={onSubmit} className="grid gap-4">
      <DialogHeader>
        <DialogTitle>编辑体系信息</DialogTitle>
        <DialogDescription>
          修改名称、说明或严格模式开关，关联项目会即时生效。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3">
        <div className="grid gap-1.5">
          <Label htmlFor="tax-edit-name">体系名称</Label>
          <Input
            id="tax-edit-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={64}
            autoFocus
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="tax-edit-desc">描述</Label>
          <Textarea
            id="tax-edit-desc"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            rows={3}
            maxLength={500}
          />
        </div>
        <div className="flex items-center justify-between gap-3 rounded-lg border px-3 py-2.5">
          <div className="space-y-0.5">
            <Label htmlFor="tax-edit-strict" className="text-sm font-medium">
              严格标注模式
            </Label>
            <p className="text-xs text-muted-foreground">
              开启后，关联项目的标注/审图选择框仅允许选用标准类别，禁止自由新建野标签。
            </p>
          </div>
          <Switch
            id="tax-edit-strict"
            checked={strictMode}
            onCheckedChange={setStrictMode}
          />
        </div>
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={update.isPending || !name.trim()}>
          {update.isPending && <Spinner />}
          保存
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Extract From Existing Project ----

export function ExtractFromProjectDialog({
  open,
  onOpenChange,
  defaultProjectId,
  onExtracted,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  defaultProjectId?: number
  onExtracted: (detail: LabelTaxonomyDetail) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <ExtractFromProjectForm
            defaultProjectId={defaultProjectId}
            onClose={() => onOpenChange(false)}
            onExtracted={onExtracted}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function ExtractFromProjectForm({
  defaultProjectId,
  onClose,
  onExtracted,
}: {
  defaultProjectId?: number
  onClose: () => void
  onExtracted: (detail: LabelTaxonomyDetail) => void
}) {
  const projects = useQuery(projectsQuery(""))
  const [projectId, setProjectId] = useState<string>(
    defaultProjectId ? String(defaultProjectId) : ""
  )
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [bindProject, setBindProject] = useState(true)

  const selectedProject = (projects.data?.items ?? []).find(
    (p) => String(p.id) === projectId
  )

  const extract = useMutation({
    mutationFn: () =>
      extractLabelTaxonomyFromProject({
        project_id: Number(projectId),
        name: name.trim() || undefined,
        description: description.trim() || undefined,
        bind_project: bindProject,
      }),
    onSuccess: (detail) => {
      toast.success(`已从项目提取标签体系“${detail.name}”`, {
        description: bindProject
          ? `共提取 ${detail.class_count} 个类别，并已自动绑定到该项目。`
          : `共提取 ${detail.class_count} 个类别。`,
      })
      onClose()
      onExtracted(detail)
    },
    onError: (err) => toast.error("提取失败", { description: err.message }),
  })

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!projectId) {
      toast.error("请选择来源项目")
      return
    }
    extract.mutate()
  }

  return (
    <form onSubmit={onSubmit} className="grid gap-4">
      <DialogHeader>
        <DialogTitle>从现有项目提取标签体系</DialogTitle>
        <DialogDescription>
          自动带出项目的类别列表、自定义颜色以及已有的 VLM 类别视觉档案（中文显示名、外观描述与区分要点）。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3">
        <div className="grid gap-1.5">
          <Label>来源项目</Label>
          <Select
            value={projectId}
            onValueChange={(v) => {
              setProjectId(v)
              const p = projects.data?.items.find((x) => String(x.id) === v)
              if (p && !name.trim()) {
                setName(`${p.name} 标签体系`)
              }
            }}
            disabled={defaultProjectId !== undefined}
          >
            <SelectTrigger className="w-full">
              <SelectValue placeholder="选择一个已有类别的项目" />
            </SelectTrigger>
            <SelectContent>
              {(projects.data?.items ?? []).map((p) => (
                <SelectItem key={p.id} value={String(p.id)}>
                  <span className="flex items-center gap-2">
                    <FolderKanban className="size-3.5 text-muted-foreground" />
                    <span>{p.name}</span>
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {selectedProject?.label_taxonomy_name && (
            <p className="text-xs text-amber-600 dark:text-amber-400">
              该项目当前已关联“{selectedProject.label_taxonomy_name}”，若勾选自动绑定将切换为新体系。
            </p>
          )}
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="extract-tax-name">新体系名称</Label>
          <Input
            id="extract-tax-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="留空默认使用“项目名 标签体系”"
            maxLength={64}
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="extract-tax-desc">描述（可选）</Label>
          <Textarea
            id="extract-tax-desc"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            rows={2}
            maxLength={500}
          />
        </div>
        <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-sm">
          <Checkbox
            checked={bindProject}
            onCheckedChange={(v) => setBindProject(v === true)}
            className="mt-0.5"
          />
          <span className="grid gap-0.5">
            <span className="font-medium">提取后立即绑定到来源项目</span>
            <span className="text-xs text-muted-foreground">
              不会修改该项目现有的 YOLO 类别编号与历史数据版本。
            </span>
          </span>
        </label>
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={extract.isPending || !projectId}>
          {extract.isPending && <Spinner />}
          一键提取
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Import JSON ----

export function ImportTaxonomyJsonDialog({
  open,
  onOpenChange,
  onImported,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  onImported: (detail: LabelTaxonomyDetail) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        {open && (
          <ImportTaxonomyJsonForm
            onClose={() => onOpenChange(false)}
            onImported={onImported}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function ImportTaxonomyJsonForm({
  onClose,
  onImported,
}: {
  onClose: () => void
  onImported: (detail: LabelTaxonomyDetail) => void
}) {
  const [nameOverride, setNameOverride] = useState("")
  const [rawJson, setRawJson] = useState("")
  const fileRef = useRef<HTMLInputElement>(null)

  const imp = useMutation({
    mutationFn: () => {
      let parsed: unknown
      try {
        parsed = JSON.parse(rawJson)
      } catch {
        throw new Error("JSON 语法有误，请检查文件内容")
      }
      return importLabelTaxonomyJSON(parsed, nameOverride.trim() || undefined)
    },
    onSuccess: (detail) => {
      toast.success(`已导入标签体系“${detail.name}”`, {
        description: `共 ${detail.group_count} 个分组、${detail.class_count} 个类别。`,
      })
      onClose()
      onImported(detail)
    },
    onError: (err) => toast.error("导入失败", { description: err.message }),
  })

  const onFile = async (file: File) => {
    try {
      const text = await file.text()
      setRawJson(text)
    } catch {
      toast.error(`无法读取文件 ${file.name}`)
    }
  }

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        imp.mutate()
      }}
      className="grid gap-4"
    >
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <FileJson className="size-4" />
          导入标签体系 JSON
        </DialogTitle>
        <DialogDescription>
          导入由本平台导出的完整标签体系 JSON（包含层级树、颜色、快捷键、别名与缺陷定义）。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3">
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor="import-json-name">自定义名称（可选，留空沿用文件内名称）</Label>
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={() => fileRef.current?.click()}
          >
            <Upload className="size-3.5" />
            选择 .json 文件
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ""
              if (file) void onFile(file)
            }}
          />
        </div>
        <Input
          id="import-json-name"
          value={nameOverride}
          onChange={(e) => setNameOverride(e.target.value)}
          placeholder="留空使用 JSON 中的 name"
          maxLength={64}
        />
        <div className="grid gap-1.5">
          <Label htmlFor="import-json-body">JSON 内容</Label>
          <Textarea
            id="import-json-body"
            value={rawJson}
            onChange={(e) => setRawJson(e.target.value)}
            placeholder='{"schema_version": 1, "name": "...", "nodes": [...]}'
            rows={9}
            className="font-mono text-xs"
          />
        </div>
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={imp.isPending || !rawJson.trim()}>
          {imp.isPending && <Spinner />}
          导入
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Import classes.txt into an existing taxonomy ----

export function ImportClassesTxtDialog({
  taxonomyId,
  nodes,
  open,
  onOpenChange,
}: {
  taxonomyId: number
  nodes: readonly LabelTaxonomyNode[]
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <ImportClassesTxtForm
            taxonomyId={taxonomyId}
            nodes={nodes}
            onClose={() => onOpenChange(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function ImportClassesTxtForm({
  taxonomyId,
  nodes,
  onClose,
}: {
  taxonomyId: number
  nodes: readonly LabelTaxonomyNode[]
  onClose: () => void
}) {
  const [text, setText] = useState("")
  const [parentId, setParentId] = useState<string>("__root__")
  const fileRef = useRef<HTMLInputElement>(null)
  const parentCandidates = validParentOptions(nodes, null)
  const effectiveParentId =
    parentId === "__root__" ||
    parentCandidates.some((n) => String(n.id) === parentId)
      ? parentId
      : "__root__"

  const imp = useMutation({
    mutationFn: () =>
      importLabelTaxonomyClassesTxt(
        taxonomyId,
        text,
        effectiveParentId === "__root__" ? null : Number(effectiveParentId)
      ),
    onSuccess: (res) => {
      toast.success(`已追加 ${res.added} 个类别`, {
        description:
          res.skipped > 0
            ? `已跳过 ${res.skipped} 个与现有规范名或别名重复的条目。`
            : undefined,
      })
      onClose()
    },
    onError: (err) => toast.error("导入失败", { description: err.message }),
  })

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        imp.mutate()
      }}
      className="grid gap-4"
    >
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <FileText className="size-4" />
          批量导入 classes.txt
        </DialogTitle>
        <DialogDescription>
          每行一个类别规范名，将自动跳过与现有规范名或别名冲突的条目。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-3">
        <div className="grid gap-1.5">
          <Label>导入到目标父节点</Label>
          <Select value={effectiveParentId} onValueChange={setParentId}>
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="__root__">根节点（顶层）</SelectItem>
              {parentCandidates.map((n) => (
                <SelectItem key={n.id} value={String(n.id)}>
                  {"　".repeat(n.depth - 1)}
                  {n.kind === "group" ? "📁 " : "🏷️ "}
                  {n.name}
                  {n.display_name ? ` (${n.display_name})` : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor="import-txt-body">类别清单</Label>
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={() => fileRef.current?.click()}
          >
            <Upload className="size-3.5" />
            读取文件
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept=".txt,.names,text/plain"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ""
              if (file) {
                void file.text().then(setText)
              }
            }}
          />
        </div>
        <Textarea
          id="import-txt-body"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={"KeShang\nZang\nMaDian\nLieWen"}
          rows={7}
          className="font-mono text-xs"
        />
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={imp.isPending || !text.trim()}>
          {imp.isPending && <Spinner />}
          追加导入
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Duplicate Taxonomy ----

export function DuplicateTaxonomyDialog({
  taxonomy,
  open,
  onOpenChange,
  onDuplicated,
}: {
  taxonomy: LabelTaxonomyDetail
  open: boolean
  onOpenChange: (open: boolean) => void
  onDuplicated: (detail: LabelTaxonomyDetail) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        {open && (
          <DuplicateTaxonomyForm
            taxonomy={taxonomy}
            onClose={() => onOpenChange(false)}
            onDuplicated={onDuplicated}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}

function DuplicateTaxonomyForm({
  taxonomy,
  onClose,
  onDuplicated,
}: {
  taxonomy: LabelTaxonomyDetail
  onClose: () => void
  onDuplicated: (detail: LabelTaxonomyDetail) => void
}) {
  const [name, setName] = useState("")

  const dup = useMutation({
    mutationFn: () =>
      duplicateLabelTaxonomy(taxonomy.id, name.trim() || undefined),
    onSuccess: (detail) => {
      toast.success(`已复制为“${detail.name}”`)
      onClose()
      onDuplicated(detail)
    },
    onError: (err) => toast.error("复制失败", { description: err.message }),
  })

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        dup.mutate()
      }}
      className="grid gap-4"
    >
      <DialogHeader>
        <DialogTitle>复制标签体系</DialogTitle>
        <DialogDescription>
          完整克隆“{taxonomy.name}”的树形层级、颜色、快捷键、别名与缺陷定义。
        </DialogDescription>
      </DialogHeader>
      <div className="grid gap-1.5">
        <Label htmlFor="dup-tax-name">新体系名称（留空自动命名为“{taxonomy.name} 副本”）</Label>
        <Input
          id="dup-tax-name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder={`${taxonomy.name} 副本`}
          maxLength={64}
          autoFocus
        />
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>
          取消
        </Button>
        <Button type="submit" disabled={dup.isPending}>
          {dup.isPending && <Spinner />}
          复制
        </Button>
      </DialogFooter>
    </form>
  )
}

// ---- Delete Taxonomy (with bound projects safety list) ----

export function DeleteTaxonomyDialog({
  taxonomy,
  open,
  onOpenChange,
  onDeleted,
}: {
  taxonomy: LabelTaxonomyDetail
  open: boolean
  onOpenChange: (open: boolean) => void
  onDeleted: () => void
}) {
  const del = useMutation({
    mutationFn: () => deleteLabelTaxonomy(taxonomy.id),
    onSuccess: () => {
      toast.success(`已删除标签体系“${taxonomy.name}”`)
      onOpenChange(false)
      onDeleted()
    },
    onError: (err) => toast.error("删除失败", { description: err.message }),
  })

  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>删除标签体系“{taxonomy.name}”？</AlertDialogTitle>
          <AlertDialogDescription>
            此操作不可撤销，该体系下的全部层级与类别定义将被永久移除。
          </AlertDialogDescription>
        </AlertDialogHeader>

        {taxonomy.bound_projects.length > 0 && (
          <Alert variant="destructive">
            <TriangleAlert className="size-4" />
            <AlertDescription className="grid gap-2">
              <p>
                以下 {taxonomy.bound_projects.length} 个项目正关联此体系，确认删除后将自动解除绑定：
              </p>
              <ul className="list-disc space-y-1 pl-4 text-xs">
                {taxonomy.bound_projects.map((p) => (
                  <li key={p.id}>
                    <Link
                      to={`/projects/${p.id}`}
                      className="font-medium underline underline-offset-2"
                      onClick={() => onOpenChange(false)}
                    >
                      {p.name}
                    </Link>{" "}
                    （{p.class_count} 个类别）
                  </li>
                ))}
              </ul>
              <p className="text-xs opacity-90">
                安全说明：各项目原有的类别列表、YOLO 编号、数据版本与模型均完整保留，仅不再继承此体系的别名/快捷键/颜色联动。
              </p>
            </AlertDescription>
          </Alert>
        )}

        <AlertDialogFooter>
          <AlertDialogCancel disabled={del.isPending}>取消</AlertDialogCancel>
          <AlertDialogAction
            onClick={(e) => {
              e.preventDefault()
              del.mutate()
            }}
            disabled={del.isPending}
            className="bg-destructive text-white hover:bg-destructive/90"
          >
            {del.isPending && <Spinner />}
            确认删除
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
