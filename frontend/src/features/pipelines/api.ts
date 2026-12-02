import { queryOptions } from "@tanstack/react-query"

import { apiGet, apiSend, type ListResponse } from "@/lib/api"
import type {
  CreatePipelineTemplateInput,
  ImportPipelineTemplateInput,
  NodeCatalogResponse,
  PipelineExportPayload,
  PipelineGraph,
  PipelineTemplate,
  UpdatePipelineTemplateInput,
  ValidationResult,
} from "@/features/pipelines/types"

export const pipelineKeys = {
  all: ["pipelines"] as const,
  catalog: () => [...pipelineKeys.all, "node-catalog"] as const,
  list: (params?: {
    q?: string
    category?: string
    compatible_only?: boolean
    valid_only?: boolean
  }) => [...pipelineKeys.all, "list", params ?? {}] as const,
  detail: (id: number) => [...pipelineKeys.all, "detail", id] as const,
}

export function pipelineNodeCatalogQuery() {
  return queryOptions({
    queryKey: pipelineKeys.catalog(),
    queryFn: ({ signal }) =>
      apiGet<NodeCatalogResponse>("/api/v1/pipelines/node-catalog", { signal }),
    staleTime: 5 * 60_000,
  })
}

export function pipelineTemplatesQuery(params?: {
  q?: string
  category?: string
  compatible_only?: boolean
  valid_only?: boolean
}) {
  const qs = new URLSearchParams()
  if (params?.q) qs.set("q", params.q)
  if (params?.category && params.category !== "all") {
    qs.set("category", params.category)
  }
  if (params?.compatible_only) qs.set("compatible_only", "1")
  if (params?.valid_only) qs.set("valid_only", "1")
  const suffix = qs.toString() ? `?${qs.toString()}` : ""
  return queryOptions({
    queryKey: pipelineKeys.list(params),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<PipelineTemplate>>(`/api/v1/pipelines${suffix}`, {
        signal,
      }),
  })
}

export function pipelineTemplateQuery(id: number) {
  return queryOptions({
    queryKey: pipelineKeys.detail(id),
    queryFn: ({ signal }) =>
      apiGet<PipelineTemplate>(`/api/v1/pipelines/${id}`, { signal }),
    enabled: Number.isFinite(id) && id > 0,
  })
}

export function createPipelineTemplate(input: CreatePipelineTemplateInput) {
  return apiSend<PipelineTemplate>("POST", "/api/v1/pipelines", input)
}

export function updatePipelineTemplate(
  id: number,
  input: UpdatePipelineTemplateInput
) {
  return apiSend<PipelineTemplate>("PATCH", `/api/v1/pipelines/${id}`, input)
}

export function deletePipelineTemplate(id: number) {
  return apiSend<void>("DELETE", `/api/v1/pipelines/${id}`)
}

export function clonePipelineTemplate(
  id: number,
  input?: { name?: string; description?: string }
) {
  return apiSend<PipelineTemplate>(
    "POST",
    `/api/v1/pipelines/${id}/clone`,
    input ?? {}
  )
}

export function validatePipelineGraphRemote(graph: PipelineGraph) {
  return apiSend<{ graph: PipelineGraph; validation: ValidationResult }>(
    "POST",
    "/api/v1/pipelines/validate",
    { graph }
  )
}

export function exportPipelineTemplate(id: number) {
  return apiGet<PipelineExportPayload>(`/api/v1/pipelines/${id}/export`)
}

export function importPipelineTemplate(input: ImportPipelineTemplateInput) {
  return apiSend<PipelineTemplate>("POST", "/api/v1/pipelines/import", input)
}
