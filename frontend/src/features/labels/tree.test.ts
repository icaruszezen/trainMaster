import { describe, expect, it } from "vitest"

import type { LabelTaxonomyNode } from "@/features/labels/api"
import {
  boundProjectsUsingNodes,
  filterTreeNodes,
  reorderSiblingMove,
  subtreeHeight,
  validParentOptions,
} from "@/features/labels/tree"

function makeNode(
  partial: Partial<LabelTaxonomyNode> & Pick<LabelTaxonomyNode, "id" | "name">
): LabelTaxonomyNode {
  return {
    taxonomy_id: 1,
    parent_id: null,
    kind: "class",
    display_name: "",
    color: "",
    hotkey: "",
    aliases: [],
    description: "",
    distinguishing_tips: "",
    archived: false,
    sort_order: 0,
    depth: 1,
    group_path: [],
    created_at: "",
    updated_at: "",
    ...partial,
  }
}

describe("label taxonomy tree helpers", () => {
  const tree: LabelTaxonomyNode[] = [
    makeNode({ id: 1, kind: "group", name: "表面缺陷", depth: 1, sort_order: 0 }),
    makeNode({
      id: 2,
      parent_id: 1,
      kind: "class",
      name: "KeShang",
      display_name: "磕伤",
      aliases: ["keshang", "撞伤"],
      depth: 2,
      sort_order: 0,
      group_path: ["表面缺陷"],
    }),
    makeNode({
      id: 3,
      parent_id: 2,
      kind: "class",
      name: "KeShangDeep",
      display_name: "深磕伤",
      depth: 3,
      sort_order: 0,
      group_path: ["表面缺陷", "磕伤"],
    }),
    makeNode({
      id: 4,
      parent_id: 1,
      kind: "class",
      name: "OldLabel",
      archived: true,
      depth: 2,
      sort_order: 1,
      group_path: ["表面缺陷"],
    }),
  ]

  it("computes subtree height and enforces max depth 4 for validParentOptions", () => {
    expect(subtreeHeight(tree, 1)).toBe(3)
    expect(subtreeHeight(tree, 2)).toBe(2)
    expect(subtreeHeight(tree, 3)).toBe(1)

    // Node 2 has height 2, so valid parents can only have depth <= 2 (excluding 2 and 3).
    const parentsFor2 = validParentOptions(tree, 2).map((n) => n.id)
    expect(parentsFor2).toEqual([1, 4])

    // Adding a brand-new node (height 1) can attach up to depth 3.
    const parentsForNew = validParentOptions(tree, null).map((n) => n.id)
    expect(parentsForNew).toEqual([1, 2, 3, 4])
  })

  it("filters by alias and keeps ancestor groups visible", () => {
    const res = filterTreeNodes(tree, "撞伤", false)
    expect(res.visible.map((n) => n.id)).toEqual([1, 2])
    expect(res.matchedIds.has(2)).toBe(true)

    const withoutArchived = filterTreeNodes(tree, "", false)
    expect(withoutArchived.visible.map((n) => n.id)).toEqual([1, 2, 3])
  })

  it("reorders sibling nodes cleanly", () => {
    const moved = reorderSiblingMove(tree, 4, -1)
    expect(moved).not.toBeNull()
    const order4 = moved!.find((n) => n.id === 4)?.sort_order
    const order2 = moved!.find((n) => n.id === 2)?.sort_order
    expect(order4).toBe(0)
    expect(order2).toBe(1)
    expect(reorderSiblingMove(tree, 2, -1)).toBeNull()
  })

  it("finds bound projects referencing classes in a deleted subtree", () => {
    const usage = boundProjectsUsingNodes(tree, 1, true, [
      { id: 10, name: "平面项目", class_count: 2, class_names: ["KeShang", "Zang"] },
      { id: 11, name: "无关项目", class_count: 1, class_names: ["Zang"] },
    ])
    expect(usage).toHaveLength(1)
    expect(usage[0].project.name).toBe("平面项目")
    expect(usage[0].matchedClasses).toEqual(["KeShang"])
  })
})
