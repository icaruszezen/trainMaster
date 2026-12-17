/**
 * 标签体系树的纯函数工具：层级校验、兄弟排序、节点搜索与子树统计。
 */
import type {
  LabelTaxonomyNode,
  ReplaceNodeInput,
  TaxonomyProjectRef,
} from "@/features/labels/api"

export const TAXONOMY_MAX_DEPTH = 4

/** 收集节点 `nodeId` 的全部后代节点 ID（含自身）。 */
export function subtreeIds(
  nodes: readonly LabelTaxonomyNode[],
  rootId: number
): Set<number> {
  const childrenByParent = new Map<number | null, number[]>()
  for (const n of nodes) {
    const list = childrenByParent.get(n.parent_id) ?? []
    list.push(n.id)
    childrenByParent.set(n.parent_id, list)
  }
  const out = new Set<number>()
  const stack = [rootId]
  while (stack.length > 0) {
    const cur = stack.pop()!
    if (out.has(cur)) continue
    out.add(cur)
    for (const childId of childrenByParent.get(cur) ?? []) {
      stack.push(childId)
    }
  }
  return out
}

/** 计算以 `rootId` 为根的子树高度（叶子节点高度为 1）。 */
export function subtreeHeight(
  nodes: readonly LabelTaxonomyNode[],
  rootId: number
): number {
  const childrenByParent = new Map<number | null, number[]>()
  for (const n of nodes) {
    const list = childrenByParent.get(n.parent_id) ?? []
    list.push(n.id)
    childrenByParent.set(n.parent_id, list)
  }
  const heightOf = (id: number, seen = new Set<number>()): number => {
    if (seen.has(id)) return 1
    seen.add(id)
    const kids = childrenByParent.get(id) ?? []
    if (kids.length === 0) return 1
    return 1 + Math.max(...kids.map((k) => heightOf(k, new Set(seen))))
  }
  return heightOf(rootId)
}

/**
 * 列出节点可选的父节点（排除自身及后代，并确保移动后整棵子树深度不超过 4 级）。
 */
export function validParentOptions(
  nodes: readonly LabelTaxonomyNode[],
  editingNodeId: number | null
): LabelTaxonomyNode[] {
  const forbidden =
    editingNodeId !== null ? subtreeIds(nodes, editingNodeId) : new Set<number>()
  const height =
    editingNodeId !== null ? subtreeHeight(nodes, editingNodeId) : 1
  const maxAllowedParentDepth = TAXONOMY_MAX_DEPTH - height
  return nodes.filter(
    (n) => !forbidden.has(n.id) && n.depth <= maxAllowedParentDepth
  )
}

/** 将现有节点列表转为可提交给 `PUT /nodes` 的全量节点载荷。 */
export function toReplaceInputs(
  nodes: readonly LabelTaxonomyNode[]
): ReplaceNodeInput[] {
  return nodes.map((n) => ({
    id: n.id,
    key: `id:${n.id}`,
    parent_id: n.parent_id,
    parent_key: n.parent_id !== null ? `id:${n.parent_id}` : "",
    kind: n.kind,
    name: n.name,
    display_name: n.display_name,
    color: n.color,
    hotkey: n.hotkey,
    aliases: [...n.aliases],
    description: n.description,
    distinguishing_tips: n.distinguishing_tips,
    archived: n.archived,
    sort_order: n.sort_order,
  }))
}

/** 在同级兄弟中上移或下移指定节点，返回新的全量替换载荷；无法移动时返回 null。 */
export function reorderSiblingMove(
  nodes: readonly LabelTaxonomyNode[],
  nodeId: number,
  direction: -1 | 1
): ReplaceNodeInput[] | null {
  const target = nodes.find((n) => n.id === nodeId)
  if (!target) return null
  const siblings = nodes.filter((n) => n.parent_id === target.parent_id)
  const index = siblings.findIndex((n) => n.id === nodeId)
  const nextIndex = index + direction
  if (index < 0 || nextIndex < 0 || nextIndex >= siblings.length) {
    return null
  }
  const reordered = [...siblings]
  const [moved] = reordered.splice(index, 1)
  reordered.splice(nextIndex, 0, moved)
  const orderById = new Map<number, number>()
  reordered.forEach((n, idx) => orderById.set(n.id, idx))

  return toReplaceInputs(nodes).map((item) => {
    const newOrder = item.id != null ? orderById.get(item.id) : undefined
    return newOrder !== undefined ? { ...item, sort_order: newOrder } : item
  })
}

/**
 * 按关键词（匹配规范名、中文显示名、别名、定义）和停用过滤树节点。
 * 为保持树形上下文，命中的节点会连同其全部祖先一起保留。
 */
export function filterTreeNodes(
  nodes: readonly LabelTaxonomyNode[],
  query: string,
  showArchived: boolean
): { visible: LabelTaxonomyNode[]; matchedIds: Set<number> } {
  const q = query.trim().toLowerCase()
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const keep = new Set<number>()
  const matchedIds = new Set<number>()

  const addAncestors = (node: LabelTaxonomyNode) => {
    let cur: LabelTaxonomyNode | undefined = node
    while (cur) {
      keep.add(cur.id)
      cur = cur.parent_id !== null ? byId.get(cur.parent_id) : undefined
    }
  }

  for (const node of nodes) {
    if (!showArchived && node.archived) {
      continue
    }
    if (q === "") {
      keep.add(node.id)
      continue
    }
    const hits =
      node.name.toLowerCase().includes(q) ||
      node.display_name.toLowerCase().includes(q) ||
      node.description.toLowerCase().includes(q) ||
      node.aliases.some((a) => a.toLowerCase().includes(q))
    if (hits) {
      matchedIds.add(node.id)
      addAncestors(node)
    }
  }

  // 如果某纯分组在隐藏停用后完全没有任何可见子项（且当前未搜索），仍然显示该分组以便继续向其添加子节点。
  return {
    visible: nodes.filter((n) => keep.has(n.id)),
    matchedIds,
  }
}

/** 找出哪些已绑定项目的类别列表中正在使用指定节点（或整棵子树中的类别）。 */
export function boundProjectsUsingNodes(
  nodes: readonly LabelTaxonomyNode[],
  rootId: number,
  includeSubtree: boolean,
  boundProjects: readonly TaxonomyProjectRef[]
): { project: TaxonomyProjectRef; matchedClasses: string[] }[] {
  const ids = includeSubtree ? subtreeIds(nodes, rootId) : new Set([rootId])
  const classNames = new Set(
    nodes
      .filter((n) => ids.has(n.id) && n.kind === "class")
      .map((n) => n.name)
  )
  if (classNames.size === 0) return []
  const result: { project: TaxonomyProjectRef; matchedClasses: string[] }[] = []
  for (const project of boundProjects) {
    const matchedClasses = (project.class_names ?? []).filter((name) =>
      classNames.has(name)
    )
    if (matchedClasses.length > 0) {
      result.push({ project, matchedClasses })
    }
  }
  return result
}
