import { useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { Archive, TriangleAlert } from "lucide-react"
import { toast } from "sonner"

import { Alert, AlertDescription } from "@/components/ui/alert"
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Spinner } from "@/components/ui/spinner"
import {
  deleteLabelTaxonomyNode,
  updateLabelTaxonomyNode,
  type LabelTaxonomyDetail,
  type LabelTaxonomyNode,
} from "@/features/labels/api"
import { boundProjectsUsingNodes, subtreeIds } from "@/features/labels/tree"

export function DeleteNodeDialog({
  taxonomy,
  node,
  open,
  onOpenChange,
}: {
  taxonomy: LabelTaxonomyDetail
  node: LabelTaxonomyNode | null
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  return (
    <AlertDialog open={open && node !== null} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        {open && node && (
          <DeleteNodeDialogBody
            key={node.id}
            taxonomy={taxonomy}
            node={node}
            onClose={() => onOpenChange(false)}
          />
        )}
      </AlertDialogContent>
    </AlertDialog>
  )
}

function DeleteNodeDialogBody({
  taxonomy,
  node,
  onClose,
}: {
  taxonomy: LabelTaxonomyDetail
  node: LabelTaxonomyNode
  onClose: () => void
}) {
  const [promoteChildren, setPromoteChildren] = useState(true)

  const archiveInstead = useMutation({
    mutationFn: () =>
      updateLabelTaxonomyNode(taxonomy.id, node.id, {
        archived: true,
        base_version: taxonomy.version,
      }),
    onSuccess: () => {
      toast.success(`已将“${node.name}”停用归档`, {
        description: "历史数据与已绑定项目仍保留其元数据和别名映射。",
      })
      onClose()
    },
    onError: (err) => toast.error("停用失败", { description: err.message }),
  })

  const remove = useMutation({
    mutationFn: () =>
      deleteLabelTaxonomyNode(taxonomy.id, node.id, {
        promoteChildren,
        baseVersion: taxonomy.version,
      }),
    onSuccess: () => {
      toast.success(`已删除“${node.name}”`)
      onClose()
    },
    onError: (err) => toast.error("删除失败", { description: err.message }),
  })

  const childCount = subtreeIds(taxonomy.nodes, node.id).size - 1
  const usage = boundProjectsUsingNodes(
    taxonomy.nodes,
    node.id,
    !promoteChildren,
    taxonomy.bound_projects
  )
  const canArchiveInstead = node.kind === "class" && !node.archived
  const busy = archiveInstead.isPending || remove.isPending

  return (
    <>
      <AlertDialogHeader>
        <AlertDialogTitle>
          删除{node.kind === "group" ? "分组" : "类别"}“{node.name}”？
        </AlertDialogTitle>
        <AlertDialogDescription>
          删除不会改写任何已绑定项目的类别列表或磁盘上的标注文件，但这些项目将不再从此节点继承颜色、快捷键与别名。
        </AlertDialogDescription>
      </AlertDialogHeader>

      {childCount > 0 && (
        <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-sm">
          <Checkbox
            checked={promoteChildren}
            onCheckedChange={(v) => setPromoteChildren(v === true)}
            className="mt-0.5"
          />
          <span className="grid gap-0.5">
            <span className="font-medium">
              保留下级 {childCount} 个子节点（将其上移至上一级）
            </span>
            <span className="text-xs text-muted-foreground">
              取消勾选将连同全部下级子节点一并删除。
            </span>
          </span>
        </label>
      )}

      {usage.length > 0 && (
        <Alert>
          <TriangleAlert className="size-4" />
          <AlertDescription className="grid gap-1.5">
            <p>以下 {usage.length} 个已绑定项目正在使用此类别：</p>
            <ul className="list-disc pl-4 text-xs">
              {usage.map(({ project, matchedClasses }) => (
                <li key={project.id}>
                  <span className="font-medium">{project.name}</span>：
                  {matchedClasses.join("、")}
                </li>
              ))}
            </ul>
            {canArchiveInstead && (
              <p className="text-xs text-muted-foreground">
                建议优先使用「改为停用归档」，既可从新建标注推荐中隐藏，又不丢失历史别名映射与颜色。
              </p>
            )}
          </AlertDescription>
        </Alert>
      )}

      <AlertDialogFooter className="flex-wrap gap-2">
        <AlertDialogCancel disabled={busy}>取消</AlertDialogCancel>
        {canArchiveInstead && usage.length > 0 && (
          <Button
            type="button"
            variant="secondary"
            disabled={busy}
            onClick={() => archiveInstead.mutate()}
          >
            {archiveInstead.isPending ? <Spinner /> : <Archive className="size-3.5" />}
            改为停用归档
          </Button>
        )}
        <Button
          type="button"
          variant="destructive"
          disabled={busy}
          onClick={() => remove.mutate()}
        >
          {remove.isPending && <Spinner />}
          确认删除
        </Button>
      </AlertDialogFooter>
    </>
  )
}
