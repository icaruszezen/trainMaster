/**
 * 标签体系模块的 API 类型、查询与写操作。
 * 契约与后端 `internal/labeltaxonomy` + `internal/httpapi/labels.go` 严格对应。
 */
import { queryOptions } from "@tanstack/react-query"

import { datasetKeys } from "@/features/datasets/api"
import { projectKeys } from "@/features/projects/api"
import { apiGet, apiSend, type ListResponse } from "@/lib/api"
import { queryClient } from "@/lib/query-client"

export const VALID_HOTKEYS = [
  "1",
  "2",
  "3",
  "4",
  "5",
  "6",
  "7",
  "8",
  "9",
  "0",
  "Shift+1",
  "Shift+2",
  "Shift+3",
  "Shift+4",
  "Shift+5",
  "Shift+6",
  "Shift+7",
  "Shift+8",
  "Shift+9",
  "Shift+0",
] as const

export type HotkeySlot = (typeof VALID_HOTKEYS)[number]
export type TaxonomyNodeKind = "group" | "class"

export type LabelTaxonomy = {
  id: number
  name: string
  description: string
  strict_mode: boolean
  class_count: number
  active_class_count: number
  archived_class_count: number
  group_count: number
  alias_count: number
  hotkey_count: number
  bound_project_count: number
  created_at: string
  updated_at: string
}

export type TaxonomyProjectRef = {
  id: number
  name: string
  class_count: number
  class_names: string[]
}

export type LabelTaxonomyNode = {
  id: number
  taxonomy_id: number
  parent_id: number | null
  kind: TaxonomyNodeKind
  name: string
  display_name: string
  color: string
  hotkey: string
  aliases: string[]
  description: string
  distinguishing_tips: string
  archived: boolean
  sort_order: number
  depth: number
  group_path: string[]
  created_at: string
  updated_at: string
}

export type LabelTaxonomyDetail = LabelTaxonomy & {
  version: string
  nodes: LabelTaxonomyNode[]
  bound_projects: TaxonomyProjectRef[]
}

export type ReplaceNodeInput = {
  id?: number | null
  key?: string
  parent_id?: number | null
  parent_key?: string
  kind: TaxonomyNodeKind
  name: string
  display_name?: string
  color?: string
  hotkey?: string
  aliases?: string[]
  description?: string
  distinguishing_tips?: string
  archived?: boolean
  sort_order?: number
}

export type CreateTaxonomyInput = {
  name: string
  description?: string
  strict_mode?: boolean
  nodes?: ReplaceNodeInput[]
}

export type UpdateTaxonomyInput = {
  name?: string
  description?: string
  strict_mode?: boolean
  base_version?: string
}

export type CreateNodeInput = {
  parent_id?: number | null
  kind: TaxonomyNodeKind
  name: string
  display_name?: string
  color?: string
  hotkey?: string
  aliases?: string[]
  description?: string
  distinguishing_tips?: string
  archived?: boolean
  sort_order?: number
  base_version?: string
}

export type UpdateNodeInput = {
  parent_id?: number | null
  kind?: TaxonomyNodeKind
  name?: string
  display_name?: string
  color?: string
  hotkey?: string
  aliases?: string[]
  description?: string
  distinguishing_tips?: string
  archived?: boolean
  sort_order?: number
  base_version?: string
}

export type ExtractFromProjectInput = {
  project_id: number
  name?: string
  description?: string
  strict_mode?: boolean
  bind_project?: boolean
}

export type ImportClassesTxtResult = {
  taxonomy: LabelTaxonomyDetail
  added: number
  skipped: number
}

const BASE = "/api/v1/annotation/labels"

export const labelTaxonomyKeys = {
  all: ["label-taxonomies"] as const,
  lists: () => [...labelTaxonomyKeys.all, "list"] as const,
  list: (q: string) => [...labelTaxonomyKeys.lists(), { q }] as const,
  detail: (id: number) => [...labelTaxonomyKeys.all, "detail", id] as const,
}

export function labelTaxonomiesQuery(q = "") {
  const path = q ? `${BASE}?${new URLSearchParams({ q })}` : BASE
  return queryOptions({
    queryKey: labelTaxonomyKeys.list(q),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<LabelTaxonomy>>(path, { signal }),
  })
}

export function labelTaxonomyQuery(id: number) {
  return queryOptions({
    queryKey: labelTaxonomyKeys.detail(id),
    queryFn: ({ signal }) =>
      apiGet<LabelTaxonomyDetail>(`${BASE}/${id}`, { signal }),
  })
}

export function exportLabelTaxonomyURL(
  id: number,
  format: "json" | "classes_txt",
  includeArchived = false
) {
  const params = new URLSearchParams({ format })
  if (format === "classes_txt" && includeArchived) {
    params.set("include_archived", "true")
  }
  return `${BASE}/${id}/export?${params.toString()}`
}

export function invalidateLabelTaxonomyCaches(taxonomyId?: number) {
  void queryClient.invalidateQueries({ queryKey: labelTaxonomyKeys.lists() })
  if (taxonomyId !== undefined) {
    void queryClient.invalidateQueries({
      queryKey: labelTaxonomyKeys.detail(taxonomyId),
    })
  }
  // 体系元数据变动会实时反映到项目类别、VLM 视觉档案、数据集与审图候选类别中。
  void queryClient.invalidateQueries({ queryKey: projectKeys.all })
  void queryClient.invalidateQueries({ queryKey: datasetKeys.all })
  void queryClient.invalidateQueries({ queryKey: ["reviews"] })
}

export async function createLabelTaxonomy(input: CreateTaxonomyInput) {
  const detail = await apiSend<LabelTaxonomyDetail>("POST", BASE, input)
  queryClient.setQueryData(labelTaxonomyKeys.detail(detail.id), detail)
  invalidateLabelTaxonomyCaches(detail.id)
  return detail
}

export async function updateLabelTaxonomy(
  id: number,
  input: UpdateTaxonomyInput
) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "PATCH",
    `${BASE}/${id}`,
    input
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), detail)
  invalidateLabelTaxonomyCaches(id)
  return detail
}

export async function deleteLabelTaxonomy(id: number) {
  await apiSend<void>("DELETE", `${BASE}/${id}`)
  queryClient.removeQueries({ queryKey: labelTaxonomyKeys.detail(id) })
  invalidateLabelTaxonomyCaches()
}

export async function duplicateLabelTaxonomy(id: number, name?: string) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "POST",
    `${BASE}/${id}/duplicate`,
    name ? { name } : {}
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(detail.id), detail)
  invalidateLabelTaxonomyCaches(detail.id)
  return detail
}

export async function importLabelTaxonomyJSON(
  payload: unknown,
  name?: string
) {
  const body = name?.trim()
    ? { name: name.trim(), payload }
    : payload
  const detail = await apiSend<LabelTaxonomyDetail>(
    "POST",
    `${BASE}/import`,
    body
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(detail.id), detail)
  invalidateLabelTaxonomyCaches(detail.id)
  return detail
}

export async function extractLabelTaxonomyFromProject(
  input: ExtractFromProjectInput
) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "POST",
    `${BASE}/from-project`,
    input
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(detail.id), detail)
  invalidateLabelTaxonomyCaches(detail.id)
  return detail
}

export async function importLabelTaxonomyClassesTxt(
  id: number,
  text: string,
  parentId?: number | null
) {
  const res = await apiSend<ImportClassesTxtResult>(
    "POST",
    `${BASE}/${id}/import-classes`,
    { text, parent_id: parentId ?? null }
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), res.taxonomy)
  invalidateLabelTaxonomyCaches(id)
  return res
}

export async function createLabelTaxonomyNode(
  id: number,
  input: CreateNodeInput
) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "POST",
    `${BASE}/${id}/nodes`,
    input
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), detail)
  invalidateLabelTaxonomyCaches(id)
  return detail
}

export async function updateLabelTaxonomyNode(
  id: number,
  nodeId: number,
  input: UpdateNodeInput
) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "PATCH",
    `${BASE}/${id}/nodes/${nodeId}`,
    input
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), detail)
  invalidateLabelTaxonomyCaches(id)
  return detail
}

export async function deleteLabelTaxonomyNode(
  id: number,
  nodeId: number,
  options?: { promoteChildren?: boolean; baseVersion?: string }
) {
  const params = new URLSearchParams()
  if (options?.promoteChildren) {
    params.set("promote_children", "true")
  }
  if (options?.baseVersion) {
    params.set("base_version", options.baseVersion)
  }
  const qs = params.toString()
  const detail = await apiSend<LabelTaxonomyDetail>(
    "DELETE",
    `${BASE}/${id}/nodes/${nodeId}${qs ? `?${qs}` : ""}`
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), detail)
  invalidateLabelTaxonomyCaches(id)
  return detail
}

export async function replaceLabelTaxonomyNodes(
  id: number,
  nodes: ReplaceNodeInput[],
  baseVersion?: string
) {
  const detail = await apiSend<LabelTaxonomyDetail>(
    "PUT",
    `${BASE}/${id}/nodes`,
    { nodes, base_version: baseVersion }
  )
  queryClient.setQueryData(labelTaxonomyKeys.detail(id), detail)
  invalidateLabelTaxonomyCaches(id)
  return detail
}
