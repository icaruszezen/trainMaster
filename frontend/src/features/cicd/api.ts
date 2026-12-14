import { queryOptions } from "@tanstack/react-query"

import { apiGet, apiSend, type ListResponse } from "@/lib/api"

import type {
  CICDPipeline,
  CICDPipelineDetail,
  CICDRoundVLMItem,
  CreateCICDPipelineInput,
  StartCICDInput,
} from "./types"

const BASE = "/api/v1/cicd"

export const cicdKeys = {
  all: ["cicd"] as const,
  lists: () => [...cicdKeys.all, "list"] as const,
  list: (filters?: { projectId?: number | null; status?: string; search?: string }) =>
    [...cicdKeys.lists(), filters ?? {}] as const,
  details: () => [...cicdKeys.all, "detail"] as const,
  detail: (id: number) => [...cicdKeys.details(), id] as const,
  vlmItems: (
    id: number,
    roundNo: number,
    params?: { acceptedOnly?: boolean; search?: string; offset?: number; limit?: number }
  ) => [...cicdKeys.detail(id), "round", roundNo, "vlm-items", params ?? {}] as const,
}

export function isActiveCICDStatus(status: string) {
  return status === "running"
}

export function cicdPipelinesQuery(filters?: {
  projectId?: number | null
  status?: string
  search?: string
}) {
  const sp = new URLSearchParams()
  if (filters?.projectId && filters.projectId > 0) {
    sp.set("project_id", String(filters.projectId))
  }
  if (filters?.status) sp.set("status", filters.status)
  if (filters?.search?.trim()) sp.set("q", filters.search.trim())
  const qs = sp.toString()
  return queryOptions({
    queryKey: cicdKeys.list(filters),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<CICDPipeline>>(qs ? `${BASE}?${qs}` : BASE, { signal }),
    refetchInterval: (query) => {
      const items = query.state.data?.items ?? []
      return items.some((p) => isActiveCICDStatus(p.status)) ? 4_000 : false
    },
  })
}

export function cicdPipelineQuery(id: number) {
  return queryOptions({
    queryKey: cicdKeys.detail(id),
    queryFn: ({ signal }) =>
      apiGet<CICDPipelineDetail>(`${BASE}/${id}`, { signal }),
    refetchInterval: (query) => {
      const st = query.state.data?.status
      return st && isActiveCICDStatus(st) ? 3_000 : false
    },
  })
}

export function cicdRoundVLMItemsQuery(
  id: number,
  roundNo: number,
  params?: {
    acceptedOnly?: boolean
    search?: string
    offset?: number
    limit?: number
  }
) {
  const sp = new URLSearchParams()
  if (params?.acceptedOnly) sp.set("accepted_only", "true")
  if (params?.search?.trim()) sp.set("search", params.search.trim())
  if (params?.offset !== undefined) sp.set("offset", String(params.offset))
  if (params?.limit !== undefined) sp.set("limit", String(params.limit))
  const qs = sp.toString()
  return queryOptions({
    queryKey: cicdKeys.vlmItems(id, roundNo, params),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<CICDRoundVLMItem>>(
        `${BASE}/${id}/rounds/${roundNo}/vlm-items${qs ? `?${qs}` : ""}`,
        { signal }
      ),
  })
}

export function createCICDPipeline(input: CreateCICDPipelineInput) {
  return apiSend<CICDPipelineDetail>("POST", BASE, input)
}

export function updateCICDPipeline(
  id: number,
  input: {
    name?: string
    description?: string
    append_dataset_ids?: number[]
    mining_dataset_ids?: number[]
  }
) {
  return apiSend<CICDPipelineDetail>("PATCH", `${BASE}/${id}`, input)
}

export function deleteCICDPipeline(id: number) {
  return apiSend("DELETE", `${BASE}/${id}`)
}

export function startCICDPipeline(id: number, input?: StartCICDInput) {
  return apiSend<CICDPipelineDetail>("POST", `${BASE}/${id}/start`, input)
}

export function pauseCICDPipeline(id: number) {
  return apiSend<CICDPipelineDetail>("POST", `${BASE}/${id}/pause`)
}

export function resumeCICDPipeline(id: number) {
  return apiSend<CICDPipelineDetail>("POST", `${BASE}/${id}/resume`)
}

export function stopCICDPipeline(id: number) {
  return apiSend<CICDPipelineDetail>("POST", `${BASE}/${id}/stop`)
}

export function approveCICDRound(id: number, roundNo: number) {
  return apiSend<CICDPipelineDetail>(
    "POST",
    `${BASE}/${id}/rounds/${roundNo}/approve`
  )
}

export function retryCICDRound(id: number, roundNo: number) {
  return apiSend<CICDPipelineDetail>(
    "POST",
    `${BASE}/${id}/rounds/${roundNo}/retry`
  )
}

export function promoteCICDRound(id: number, roundNo: number) {
  return apiSend<CICDPipelineDetail>(
    "POST",
    `${BASE}/${id}/rounds/${roundNo}/promote`
  )
}
