import { Navigate, useLocation, useParams, useSearchParams } from "react-router"

import {
  NEW_PRELABEL_JOB_PATH,
  PRELABEL_PATH,
  resolveLegacyPrelabelRedirect,
} from "@/features/prelabel/paths"

/**
 * 兼容旧版 `/annotation/prelabel` 书签或外链：
 * - `?tab=services|models|vlm|llm` 自动跳转至「AI配置中心」对应页签；
 * - 其余跳转至新版「智能预标注」`/ai/prelabel`。
 */
export function LegacyPrelabelRedirect() {
  const [searchParams] = useSearchParams()
  return <Navigate to={resolveLegacyPrelabelRedirect(searchParams)} replace />
}

/** 兼容旧版 `/annotation/prelabel/new`。 */
export function LegacyNewPrelabelRedirect() {
  const location = useLocation()
  return (
    <Navigate
      to={{ pathname: NEW_PRELABEL_JOB_PATH, search: location.search }}
      state={location.state}
      replace
    />
  )
}

/** 兼容旧版 `/annotation/prelabel/:jobId`。 */
export function LegacyPrelabelJobRedirect() {
  const { jobId } = useParams()
  return (
    <Navigate
      to={jobId ? `${PRELABEL_PATH}/${jobId}` : PRELABEL_PATH}
      replace
    />
  )
}
