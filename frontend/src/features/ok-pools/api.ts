/**
 * 项目级 OK 样本库（ok-pools）API 类型、查询与写操作。
 * 对应后端 `internal/okpool` 与 `internal/httpapi/okpools.go`。
 */
import { keepPreviousData, queryOptions } from "@tanstack/react-query"

import {
  commitImport,
  createImport,
  importPath,
  type DatasetImport,
} from "@/features/datasets/api"
import { apiGet, apiSend, apiUpload, type ListResponse } from "@/lib/api"

export type OKPoolItemStatus = "staging" | "verified" | "rejected"

export type OKSourceKind =
  | "manual_upload"
  | "dataset_empty"
  | "dataset_subfolder"
  | "review_p3_ok"
  | "review_p2_fp"
  | "review_manual_ok"
  | "unlabeled_screen"
  | "other"

export type OKDomainMode = "leaf_folder" | "regex" | "manual" | "flat"

export type OKDomainRule = {
  mode: OKDomainMode
  regex?: string
  default_domain?: string
}

export type OKDomainStat = {
  domain_key: string
  staging_count: number
  verified_count: number
  verified_kept_count: number
  rejected_count: number
  dedup_dropped_count: number
  below_minimum: boolean
}

export type OKAuditStatus =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "canceled"

export type OKAudit = {
  id: number
  pool_id: number
  scope: "staging" | "verified" | "all"
  domain_keys: string[]
  options: Record<string, unknown>
  status: OKAuditStatus
  stage: string
  progress_done: number
  progress_total: number
  target_node_id?: number | null
  target_device: string
  node_id?: number | null
  node_name?: string
  attempts: number
  summary: Record<string, unknown>
  error: string
  error_detail?: string
  created_at: string
  updated_at: string
  started_at?: string | null
  finished_at?: string | null
}

export type OKSnapshot = {
  id: number
  pool_id: number
  project_id: number
  version: number
  description: string
  image_count: number
  domain_counts: Record<string, number>
  manifest_hash: string
  created_at: string
}

export type OKDomainDiff = {
  added: number
  removed: number
  unchanged: number
}

export type OKSnapshotDiff = {
  base_snapshot_id: number
  base_version: number
  target_snapshot_id: number
  target_version: number
  added_count: number
  removed_count: number
  unchanged_count: number
  per_domain: Record<string, OKDomainDiff>
}

export type OKPool = {
  id: number
  project_id: number
  name: string
  description: string
  domain_rule: OKDomainRule
  min_domain_samples: number
  snapshot_seq: number
  staging_count: number
  verified_count: number
  rejected_count: number
  domain_count: number
  below_min_domains: number
  domains: OKDomainStat[]
  latest_audit?: OKAudit | null
  latest_snapshot?: OKSnapshot | null
  created_at: string
  updated_at: string
}

export type OKPoolItem = {
  id: number
  pool_id: number
  dataset_id: number
  dataset_name: string
  image_id: number
  rel_path: string
  file_name: string
  width: number | null
  height: number | null
  domain_key: string
  status: OKPoolItemStatus
  source_kind: OKSourceKind
  source_meta: Record<string, unknown>
  loo_score: number | null
  loo_rank_pct: number | null
  dedup_cluster_id: string
  is_dedup_kept: boolean
  has_heatmap: boolean
  audit_heatmap?: string
  note: string
  verified_at?: string | null
  created_at: string
  updated_at: string
}

export type OKPoolItemsPage = {
  items: OKPoolItem[]
  total: number
  page: number
  page_size: number
}

export type OKImportFolderInfo = {
  name: string
  total: number
  empty_count: number
}

export type OKImportSourceDataset = {
  id: number
  name: string
  image_count: number
  empty_count: number
  annotated_count: number
  none_count: number
  leaf_folders: OKImportFolderInfo[]
}

export type OKImportSourceReview = {
  id: number
  name: string
  source_kind: string
  total_count: number
  manual_ok_count: number
  p3_ok_count: number
  p2_yolo_fp_count: number
  created_at: string
}

export type OKImportSources = {
  datasets: OKImportSourceDataset[]
  reviews: OKImportSourceReview[]
}

export type OKImportResult = {
  imported: number
  promoted_existing?: number
  skipped_existing: number
  matched: number
  target_status: OKPoolItemStatus
  domain_counts: Record<string, number>
}

export type UploadDatasetRef = {
  dataset_id: number
  dataset_name: string
  created: boolean
}

const poolBase = (projectId: number) => `/api/v1/projects/${projectId}/ok-pools`

export const okPoolKeys = {
  all: (projectId: number) => ["projects", projectId, "ok-pools"] as const,
  detail: (projectId: number, poolId: number) =>
    ["projects", projectId, "ok-pools", poolId] as const,
  items: (
    projectId: number,
    poolId: number,
    params: Record<string, unknown>
  ) => ["projects", projectId, "ok-pools", poolId, "items", params] as const,
  audits: (projectId: number, poolId: number) =>
    ["projects", projectId, "ok-pools", poolId, "audits"] as const,
  snapshots: (projectId: number, poolId: number) =>
    ["projects", projectId, "ok-pools", poolId, "snapshots"] as const,
  snapshotDiff: (
    projectId: number,
    poolId: number,
    baseId: number,
    targetId: number
  ) =>
    [
      "projects",
      projectId,
      "ok-pools",
      poolId,
      "snapshots",
      "diff",
      baseId,
      targetId,
    ] as const,
  importSources: (projectId: number) =>
    ["projects", projectId, "ok-pools", "import-sources"] as const,
}

export function isAuditActive(audit?: Pick<OKAudit, "status"> | null) {
  return audit?.status === "queued" || audit?.status === "running"
}

export function okPoolsQuery(projectId: number) {
  return queryOptions({
    queryKey: okPoolKeys.all(projectId),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<OKPool>>(poolBase(projectId), { signal }),
    refetchInterval: (q) =>
      q.state.data?.items.some((p) => isAuditActive(p.latest_audit))
        ? 3000
        : false,
  })
}

export type OKItemsParams = {
  status: OKPoolItemStatus | "all"
  domain_key?: string
  search?: string
  sort?: "loo_desc" | "loo_asc" | "newest"
  only_dedup_kept?: boolean
  page?: number
  page_size?: number
}

export function okPoolItemsQuery(
  projectId: number,
  poolId: number,
  params: OKItemsParams
) {
  const sp = new URLSearchParams()
  if (params.status) sp.set("status", params.status)
  if (params.domain_key) sp.set("domain_key", params.domain_key)
  if (params.search?.trim()) sp.set("q", params.search.trim())
  if (params.sort) sp.set("sort", params.sort)
  if (params.only_dedup_kept) sp.set("only_dedup_kept", "true")
  sp.set("page", String(params.page ?? 1))
  sp.set("page_size", String(params.page_size ?? 48))

  return queryOptions({
    queryKey: okPoolKeys.items(projectId, poolId, params),
    queryFn: ({ signal }) =>
      apiGet<OKPoolItemsPage>(
        `${poolBase(projectId)}/${poolId}/items?${sp.toString()}`,
        { signal }
      ),
    placeholderData: keepPreviousData,
  })
}

export function okPoolAuditsQuery(projectId: number, poolId: number) {
  return queryOptions({
    queryKey: okPoolKeys.audits(projectId, poolId),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<OKAudit>>(
        `${poolBase(projectId)}/${poolId}/audits`,
        { signal }
      ),
    refetchInterval: (q) =>
      q.state.data?.items.some((a) => isAuditActive(a)) ? 2500 : false,
  })
}

export function okPoolSnapshotsQuery(projectId: number, poolId: number) {
  return queryOptions({
    queryKey: okPoolKeys.snapshots(projectId, poolId),
    queryFn: ({ signal }) =>
      apiGet<ListResponse<OKSnapshot>>(
        `${poolBase(projectId)}/${poolId}/snapshots`,
        { signal }
      ),
  })
}

export function okPoolSnapshotDiffQuery(
  projectId: number,
  poolId: number,
  baseId: number,
  targetId: number
) {
  return queryOptions({
    queryKey: okPoolKeys.snapshotDiff(projectId, poolId, baseId, targetId),
    queryFn: ({ signal }) =>
      apiGet<OKSnapshotDiff>(
        `${poolBase(projectId)}/${poolId}/snapshots/diff?base_id=${baseId}&target_id=${targetId}`,
        { signal }
      ),
    enabled: baseId > 0 && targetId > 0 && baseId !== targetId,
  })
}

export function okPoolImportSourcesQuery(projectId: number) {
  return queryOptions({
    queryKey: okPoolKeys.importSources(projectId),
    queryFn: ({ signal }) =>
      apiGet<OKImportSources>(`${poolBase(projectId)}/import-sources`, {
        signal,
      }),
  })
}

// ---- URL Helpers ----

export function okItemThumbnailUrl(datasetId: number, imageId: number) {
  return `/api/v1/datasets/${datasetId}/images/${imageId}/thumbnail?w=360`
}

export function okItemFileUrl(datasetId: number, imageId: number) {
  return `/api/v1/datasets/${datasetId}/images/${imageId}/file`
}

export function okItemHeatmapUrl(
  projectId: number,
  poolId: number,
  itemId: number,
  cacheVersion?: string
) {
  const base = `${poolBase(projectId)}/${poolId}/items/${itemId}/heatmap`
  if (cacheVersion) {
    return `${base}?v=${encodeURIComponent(cacheVersion)}`
  }
  return base
}

// ---- Mutations ----

export function createOKPool(
  projectId: number,
  body: {
    name: string
    description?: string
    domain_rule?: OKDomainRule
    min_domain_samples?: number
  }
) {
  return apiSend<OKPool>("POST", poolBase(projectId), body)
}

export function updateOKPool(
  projectId: number,
  poolId: number,
  body: {
    name?: string
    description?: string
    domain_rule?: OKDomainRule
    min_domain_samples?: number
    recompute_domains?: boolean
  }
) {
  return apiSend<OKPool>("PATCH", `${poolBase(projectId)}/${poolId}`, body)
}

export function importOKFromDataset(
  projectId: number,
  poolId: number,
  body: {
    dataset_id: number
    annotation_state?: "empty" | "none" | "all"
    path_prefix?: string
    leaf_folder?: string
    target_status?: "verified" | "staging"
    source_kind_override?: OKSourceKind
    domain_override?: string
    max_per_domain?: number
  }
) {
  return apiSend<OKImportResult>(
    "POST",
    `${poolBase(projectId)}/${poolId}/import/dataset`,
    body
  )
}

export function importOKFromReviews(
  projectId: number,
  poolId: number,
  body: {
    review_ids: number[]
    include_manual_ok?: boolean
    consensus?: "intersection" | "union"
    triage_buckets?: string[]
    target_status?: "staging" | "verified"
    domain_override?: string
    max_per_domain?: number
  }
) {
  return apiSend<OKImportResult>(
    "POST",
    `${poolBase(projectId)}/${poolId}/import/reviews`,
    body
  )
}

export function batchOKPoolItems(
  projectId: number,
  poolId: number,
  body: {
    item_ids: number[]
    action: "promote" | "reject" | "stage" | "delete" | "set_domain"
    domain_key?: string
    note?: string
  }
) {
  return apiSend<{ affected: number }>(
    "POST",
    `${poolBase(projectId)}/${poolId}/items/batch`,
    body
  )
}

export function promoteSafeOKPoolItems(
  projectId: number,
  poolId: number,
  body: {
    domain_key?: string
    max_loo_score?: number
    max_loo_rank_pct?: number
    exclude_duplicates?: boolean
  }
) {
  return apiSend<{ promoted: number }>(
    "POST",
    `${poolBase(projectId)}/${poolId}/items/promote-safe`,
    body
  )
}

export function createOKPoolAudit(
  projectId: number,
  poolId: number,
  body: {
    scope: "staging" | "verified" | "all"
    domain_keys?: string[]
    backbone: string
    resize_mode: "letterbox" | "stretch"
    dedup_sim_threshold?: number
    top_k_heatmaps?: number
    target_node_id?: number | null
    target_device?: string
  }
) {
  return apiSend<OKAudit>(
    "POST",
    `${poolBase(projectId)}/${poolId}/audits`,
    body
  )
}

export function cancelOKPoolAudit(
  projectId: number,
  poolId: number,
  auditId: number
) {
  return apiSend<OKAudit>(
    "POST",
    `${poolBase(projectId)}/${poolId}/audits/${auditId}/cancel`
  )
}

export function createOKPoolSnapshot(
  projectId: number,
  poolId: number,
  body: {
    description?: string
    include_duplicates?: boolean
    domain_keys?: string[]
  }
) {
  return apiSend<OKSnapshot>(
    "POST",
    `${poolBase(projectId)}/${poolId}/snapshots`,
    body
  )
}

export function ensureOKUploadDataset(projectId: number, poolId: number) {
  return apiSend<UploadDatasetRef>(
    "POST",
    `${poolBase(projectId)}/${poolId}/ensure-upload-dataset`
  )
}

/**
 * 将本地挑选的纯 OK 图片直传至项目专属 OK 数据集（落盘在活跃存储节点如 NAS 上），
 * 等待扫描入库后自动零拷贝注册到 OK 样本库的正式池（verified）。
 */
export async function uploadPureOKImages(params: {
  projectId: number
  poolId: number
  files: File[]
  domainKey: string
  targetStatus: "verified" | "staging"
  onProgress?: (msg: string) => void
}): Promise<OKImportResult> {
  const { projectId, poolId, files, domainKey, targetStatus, onProgress } =
    params
  if (files.length === 0) {
    throw new Error("请先选择至少一张 OK 图片")
  }
  const cleanDomain = domainKey.trim().replace(/[\\/]+/g, "_")

  onProgress?.("正在准备项目 OK 存储数据集...")
  const dsRef = await ensureOKUploadDataset(projectId, poolId)

  onProgress?.(`正在创建导入批次（${files.length} 张）...`)
  const imp = await createImport(dsRef.dataset_id, {
    source: "folder",
    file_name: cleanDomain || "ok-samples",
    file_size: files.reduce((sum, f) => sum + f.size, 0),
    file_count: files.length,
    on_conflict: "skip",
  })

  // 分批上传（每批最多 40 张，保持在单次 256 MiB 上限内）
  const batchSize = 40
  const uploadPath = `${importPath(dsRef.dataset_id, imp.id)}/files`
  const stamp = new Date().toISOString().slice(0, 10)
  const batchId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`
  const batchPrefix = `${stamp}/${batchId}`
  let hasSubfolderRel = false
  for (let i = 0; i < files.length; i += batchSize) {
    const chunk = files.slice(i, i + batchSize)
    onProgress?.(
      `正在上传图片 ${Math.min(i + chunk.length, files.length)} / ${files.length}...`
    )
    const form = new FormData()
    for (const file of chunk) {
      const webkitRel = (
        file as File & { webkitRelativePath?: string }
      ).webkitRelativePath?.replace(/\\/g, "/")
      let relPath: string
      if (cleanDomain) {
        relPath = `${batchPrefix}/${cleanDomain}/${file.name}`
      } else if (webkitRel && webkitRel.includes("/")) {
        // 保留用户上传文件夹的原始相机子目录层级
        hasSubfolderRel = true
        relPath = `${batchPrefix}/${webkitRel}`
      } else {
        relPath = `${batchPrefix}/${file.name}`
      }
      form.append("path", relPath)
      form.append("file", file, file.name)
    }
    await apiUpload<DatasetImport>("POST", uploadPath, form)
  }

  onProgress?.("正在提交并扫描入库...")
  await commitImport(dsRef.dataset_id, imp.id)

  // 轮询直到数据集导入扫描完成（最长 120 秒）
  const pollUrl = importPath(dsRef.dataset_id, imp.id)
  const deadline = Date.now() + 120_000
  let scanSucceeded = false
  while (Date.now() < deadline) {
    const cur = await apiGet<DatasetImport>(pollUrl)
    if (cur.status === "succeeded") {
      scanSucceeded = true
      break
    }
    if (cur.status === "failed" || cur.status === "canceled") {
      throw new Error(cur.error || "OK 图片上传入库失败")
    }
    await new Promise((r) => setTimeout(r, 800))
  }
  if (!scanSucceeded) {
    throw new Error("OK 图片上传扫描入库超时，请稍后在数据集中确认扫描完成后再从数据集导入")
  }

  onProgress?.("正在将新上传图片登记到 OK 样本库...")
  return importOKFromDataset(projectId, poolId, {
    dataset_id: dsRef.dataset_id,
    annotation_state: "all",
    path_prefix: cleanDomain ? `${batchPrefix}/${cleanDomain}` : batchPrefix,
    target_status: targetStatus,
    source_kind_override: "manual_upload",
    // 平铺上传且未指定域时显式归入 default，避免按上传日期/批次目录误分域
    domain_override: cleanDomain || (hasSubfolderRel ? undefined : "default"),
  })
}
