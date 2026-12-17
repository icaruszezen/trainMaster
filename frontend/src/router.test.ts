import { matchRoutes } from "react-router"
import { describe, expect, it } from "vitest"

import { navItems } from "@/config/navigation"
import { DataVersionDetailPage } from "@/features/data-versions/data-version-detail-page"
import { CICDDetailPage } from "@/features/cicd/cicd-detail-page"
import { CICDPage } from "@/features/cicd/cicd-page"
import { NewCICDPage } from "@/features/cicd/new-cicd-page"
import { DataVersionsPage } from "@/features/data-versions/data-versions-page"
import { NewDataVersionPage } from "@/features/data-versions/new-data-version-page"
import { DatasetDetailPage } from "@/features/datasets/dataset-detail-page"
import { EvaluationComparePage } from "@/features/evaluation/evaluation-compare-page"
import { EvaluationDetailPage } from "@/features/evaluation/evaluation-detail-page"
import { EvaluationsPage } from "@/features/evaluation/evaluations-page"
import { NewEvaluationPage } from "@/features/evaluation/new-evaluation-page"
import { GuidePage } from "@/features/guide/guide-page"
import { InferencePage } from "@/features/models/inference-page"
import { ModelDetailPage } from "@/features/models/model-detail-page"
import { ModelsPage } from "@/features/models/models-page"
import { PipelineEditorPage } from "@/features/pipelines/pipeline-editor-page"
import { PipelinesPage } from "@/features/pipelines/pipelines-page"
import { AiConfigPage } from "@/features/prelabel/ai-config-page"
import {
  LegacyNewPrelabelRedirect,
  LegacyPrelabelJobRedirect,
  LegacyPrelabelRedirect,
} from "@/features/prelabel/legacy-redirects"
import { NewPrelabelJobPage } from "@/features/prelabel/new-prelabel-job-page"
import { PrelabelJobDetailPage } from "@/features/prelabel/prelabel-job-detail-page"
import { PrelabelPage } from "@/features/prelabel/prelabel-page"
import { ProjectDetailPage } from "@/features/projects/project-detail-page"
import { ReviewDetailPage } from "@/features/reviews/review-detail-page"
import { ReviewWorkspacePage } from "@/features/reviews/review-workspace-page"
import { ReviewsPage } from "@/features/reviews/reviews-page"
import { ComputePage } from "@/features/training/compute-page"
import { NewTrainingJobPage } from "@/features/training/new-training-job-page"
import { TrainingJobDetailPage } from "@/features/training/training-job-detail-page"
import { TrainingJobsPage } from "@/features/training/training-jobs-page"
import { TrainingTemplateFormPage } from "@/features/training/training-template-form-page"
import { TrainingTemplatesPage } from "@/features/training/training-templates-page"
import { NotFoundPage } from "@/pages/not-found-page"
import { pages, routes } from "@/router"

function leaf(pathname: string) {
  return matchRoutes(routes, pathname)?.at(-1)?.route
}

function leafComponent(pathname: string) {
  return leaf(pathname)?.Component
}

describe("routes", () => {
  it("renders the registered page for every navigation item", () => {
    for (const item of navItems) {
      expect(pages[item.id], item.id).toBeTypeOf("function")
      expect(leafComponent(item.path), item.path).toBe(pages[item.id])
    }
  })

  it("does not reuse a page component across modules", () => {
    const components = Object.values(pages)
    expect(new Set(components).size).toBe(components.length)
  })

  it("falls back to the 404 page for unknown paths", () => {
    expect(leafComponent("/nope")).toBe(NotFoundPage)
    expect(leafComponent("/datasets/123/extra")).toBe(NotFoundPage)
  })

  it("routes dataset ids to the detail page without shadowing versions", () => {
    expect(leafComponent("/datasets/123")).toBe(DatasetDetailPage)
    expect(leafComponent("/datasets/versions")).toBe(DataVersionsPage)
    expect(leaf("/datasets/123")?.handle).toBeUndefined()
  })

  it("routes data versions under the datasets", () => {
    expect(leafComponent("/datasets/versions")).toBe(DataVersionsPage)
    expect(leafComponent("/datasets/versions/new")).toBe(NewDataVersionPage)
    expect(leafComponent("/datasets/versions/12")).toBe(DataVersionDetailPage)
    // 不是数字的 id 由详情页显示“不存在”，与其它详情页一样。
    expect(leafComponent("/datasets/versions/abc")).toBe(DataVersionDetailPage)
    expect(leafComponent("/datasets/versions/12/extra")).toBe(NotFoundPage)
    expect(leafComponent("/datasets/versions/new/extra")).toBe(NotFoundPage)
    for (const path of ["/datasets/versions/new", "/datasets/versions/12"]) {
      expect(leaf(path)?.handle, path).toBeUndefined()
    }
    // 数据集详情与模型审图不受影响。
    expect(leafComponent("/datasets/12")).toBe(DatasetDetailPage)
    expect(leafComponent("/datasets/reviews")).toBe(ReviewsPage)
  })

  it("routes project ids to the project detail page", () => {
    expect(leafComponent("/projects/7")).toBe(ProjectDetailPage)
    expect(leafComponent("/projects/7/extra")).toBe(NotFoundPage)
    expect(leaf("/projects/7")?.handle).toBeUndefined()
  })

  it("routes model ids to the model detail page without shadowing inference", () => {
    expect(leafComponent("/models")).toBe(ModelsPage)
    expect(leafComponent("/models/5")).toBe(ModelDetailPage)
    expect(leafComponent("/models/inference")).toBe(InferencePage)
    expect(leaf("/models/inference")?.handle).toEqual({ fullBleed: true })
    expect(leafComponent("/models/5/extra")).toBe(NotFoundPage)
    expect(leaf("/models/5")?.handle).toBeUndefined()
  })

  it("routes training jobs and parameter templates without shadowing compute", () => {
    expect(leafComponent("/training/jobs")).toBe(TrainingJobsPage)
    expect(leafComponent("/training/jobs/new")).toBe(NewTrainingJobPage)
    expect(leafComponent("/training/jobs/9")).toBe(TrainingJobDetailPage)
    expect(leafComponent("/training/jobs/9/extra")).toBe(NotFoundPage)
    expect(leafComponent("/training/templates")).toBe(TrainingTemplatesPage)
    expect(leafComponent("/training/templates/new")).toBe(
      TrainingTemplateFormPage
    )
    expect(leafComponent("/training/templates/4/edit")).toBe(
      TrainingTemplateFormPage
    )
    expect(leafComponent("/training/templates/4")).toBe(NotFoundPage)
    expect(leafComponent("/training/templates/4/extra")).toBe(NotFoundPage)
    expect(leafComponent("/training/compute")).toBe(ComputePage)
    for (const path of [
      "/training/jobs/new",
      "/training/jobs/9",
      "/training/templates/new",
      "/training/templates/4/edit",
    ]) {
      expect(leaf(path)?.handle, path).toBeUndefined()
    }
  })

  it("routes reviews under the datasets", () => {
    expect(leafComponent("/datasets/reviews")).toBe(ReviewsPage)
    expect(leafComponent("/datasets/reviews/3")).toBe(ReviewDetailPage)
    expect(leaf("/datasets/reviews/3")?.handle).toBeUndefined()
    expect(leafComponent("/datasets/reviews/3/workspace")).toBe(
      ReviewWorkspacePage
    )
    expect(leaf("/datasets/reviews/3/workspace")?.handle).toEqual({
      fullBleed: true,
    })
    expect(leafComponent("/datasets/reviews/3/extra")).toBe(NotFoundPage)
    // 数据集详情不受影响。
    expect(leafComponent("/datasets/12")).toBe(DatasetDetailPage)
  })

  it("routes AI prelabel hub, wizard, job detail, AI config center, and legacy redirects", () => {
    expect(leafComponent("/ai/prelabel")).toBe(PrelabelPage)
    expect(leafComponent("/ai/prelabel/new")).toBe(NewPrelabelJobPage)
    expect(leafComponent("/ai/prelabel/18")).toBe(PrelabelJobDetailPage)
    expect(leafComponent("/ai/prelabel/18/extra")).toBe(NotFoundPage)
    expect(leafComponent("/ai/config")).toBe(AiConfigPage)
    expect(leafComponent("/ai/config/extra")).toBe(NotFoundPage)
    expect(leafComponent("/ai/pipelines")).toBe(PipelinesPage)
    expect(leafComponent("/ai/pipelines/new")).toBe(PipelineEditorPage)
    expect(leafComponent("/ai/pipelines/7")).toBe(PipelineEditorPage)
    expect(leafComponent("/ai/pipelines/7/extra")).toBe(NotFoundPage)
    expect(leafComponent("/ai/cicd")).toBe(CICDPage)
    expect(leafComponent("/ai/cicd/new")).toBe(NewCICDPage)
    expect(leafComponent("/ai/cicd/12")).toBe(CICDDetailPage)
    expect(leafComponent("/ai/cicd/12/extra")).toBe(NotFoundPage)
    expect(leaf("/ai/pipelines/new")?.handle).toEqual({ fullBleed: true })
    expect(leaf("/ai/pipelines/7")?.handle).toEqual({ fullBleed: true })
    expect(leafComponent("/annotation/prelabel")).toBe(LegacyPrelabelRedirect)
    expect(leafComponent("/annotation/prelabel/new")).toBe(
      LegacyNewPrelabelRedirect
    )
    expect(leafComponent("/annotation/prelabel/18")).toBe(
      LegacyPrelabelJobRedirect
    )
    expect(leafComponent("/annotation/prelabel/18/extra")).toBe(NotFoundPage)
    for (const path of [
      "/ai/prelabel",
      "/ai/prelabel/new",
      "/ai/prelabel/18",
      "/ai/pipelines",
      "/ai/config",
    ]) {
      expect(leaf(path)?.handle, path).toBeUndefined()
    }
  })

  it("routes model evaluations and their subpages", () => {
    expect(leafComponent("/evaluation")).toBe(EvaluationsPage)
    expect(leafComponent("/evaluation/new")).toBe(NewEvaluationPage)
    expect(leafComponent("/evaluation/compare")).toBe(EvaluationComparePage)
    expect(leafComponent("/evaluation/42")).toBe(EvaluationDetailPage)
    expect(leafComponent("/evaluation/42/extra")).toBe(NotFoundPage)
    for (const path of [
      "/evaluation",
      "/evaluation/new",
      "/evaluation/compare",
      "/evaluation/42",
    ]) {
      expect(leaf(path)?.handle, path).toBeUndefined()
    }
  })

  it("routes the user guide and chapter subpages", () => {
    expect(leafComponent("/system/guide")).toBe(GuidePage)
    expect(leafComponent("/system/guide/datasets")).toBe(GuidePage)
    expect(leafComponent("/system/guide/datasets/extra")).toBe(NotFoundPage)
    expect(leaf("/system/guide/datasets")?.handle).toBeUndefined()
  })

  it("marks only the 404 route as not found", () => {
    expect(leaf("/models/5/extra")?.handle).toEqual({ notFound: true })
    expect(leaf("/annotation/labelz")?.handle).toEqual({ notFound: true })
    for (const item of navItems) {
      const handle = leaf(item.path)?.handle as
        | { notFound?: boolean; fullBleed?: boolean }
        | undefined
      expect(handle?.notFound, item.path).toBeUndefined()
    }
  })
})
