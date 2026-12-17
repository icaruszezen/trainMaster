import type { ComponentType } from "react"
import type { RouteObject } from "react-router"

import { navItems, type ModuleId } from "@/config/navigation"
import { AnnotationEditorPage } from "@/features/annotation/annotation-editor-page"
import { AnnotationTasksPage } from "@/features/annotation/annotation-tasks-page"
import { AnnotationWorkspacePage } from "@/features/annotation/annotation-workspace-page"
import { LabelsPage } from "@/features/annotation/labels-page"
import { CICDDetailPage } from "@/features/cicd/cicd-detail-page"
import { CICDPage } from "@/features/cicd/cicd-page"
import { NewCICDPage } from "@/features/cicd/new-cicd-page"
import { DashboardPage } from "@/features/dashboard/dashboard-page"
import { DataVersionDetailPage } from "@/features/data-versions/data-version-detail-page"
import { DataVersionsPage } from "@/features/data-versions/data-versions-page"
import { NewDataVersionPage } from "@/features/data-versions/new-data-version-page"
import { DatasetDetailPage } from "@/features/datasets/dataset-detail-page"
import { DatasetsPage } from "@/features/datasets/datasets-page"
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
import { ProjectsPage } from "@/features/projects/projects-page"
import { RecycleBinPage } from "@/features/recycle-bin/recycle-bin-page"
import { MembersPage } from "@/features/system/members-page"
import { SettingsPage } from "@/features/system/settings-page"
import { StoragePage } from "@/features/system/storage-page"
import { ComputePage } from "@/features/training/compute-page"
import { NewTrainingJobPage } from "@/features/training/new-training-job-page"
import { TrainingJobDetailPage } from "@/features/training/training-job-detail-page"
import { TrainingJobsPage } from "@/features/training/training-jobs-page"
import { TrainingTemplateFormPage } from "@/features/training/training-template-form-page"
import { TrainingTemplatesPage } from "@/features/training/training-templates-page"
import { AppLayout } from "@/layouts/app-layout"
import { NotFoundPage } from "@/pages/not-found-page"
import { RouteErrorPage } from "@/pages/route-error-page"

/**
 * 路由的 handle：404 路由带 notFound，标题与面包屑据此显示“页面不存在”；
 * fullBleed 的页面（标注工作台、网页审图、AI 流水线画布）占满顶栏以下的区域，没有内边距、不滚动。
 */
export type RouteHandle = { notFound?: boolean; fullBleed?: boolean }

/** 每个导航模块对应的页面组件；类型保证不会漏登记。 */
export const pages: Record<ModuleId, ComponentType> = {
  dashboard: DashboardPage,
  projects: ProjectsPage,
  datasets: DatasetsPage,
  "dataset-versions": DataVersionsPage,
  "annotation-tasks": AnnotationTasksPage,
  "annotation-workspace": AnnotationWorkspacePage,
  labels: LabelsPage,
  prelabel: PrelabelPage,
  "ai-pipelines": PipelinesPage,
  "model-cicd": CICDPage,
  "ai-config": AiConfigPage,
  "training-jobs": TrainingJobsPage,
  "training-templates": TrainingTemplatesPage,
  compute: ComputePage,
  evaluations: EvaluationsPage,
  models: ModelsPage,
  reviews: ReviewsPage,
  inference: InferencePage,
  members: MembersPage,
  storage: StoragePage,
  "recycle-bin": RecycleBinPage,
  settings: SettingsPage,
  guide: GuidePage,
}

/** 路由表：由导航配置生成，外加 404 与错误边界。 */
export const routes: RouteObject[] = [
  {
    path: "/",
    Component: AppLayout,
    // 布局本身出错时整页兜底。
    ErrorBoundary: RouteErrorPage,
    children: [
      {
        // 页面出错时保留侧边栏与顶栏。
        ErrorBoundary: RouteErrorPage,
        children: [
          ...navItems.map((item): RouteObject => ({
            path: item.path,
            Component: pages[item.id],
            ...(item.id === "inference"
              ? { handle: { fullBleed: true } satisfies RouteHandle }
              : {}),
          })),
          // 模块的子页面。静态路径优先于动态参数，/datasets/versions 仍是数据版本页，
          // /datasets/versions/new 仍是生成数据版本页，/datasets/reviews 仍是模型审图，
          // /models/inference 仍是推理测试页。
          { path: "/projects/:projectId", Component: ProjectDetailPage },
          { path: "/datasets/:datasetId", Component: DatasetDetailPage },
          { path: "/models/:modelId", Component: ModelDetailPage },
          { path: "/training/jobs/new", Component: NewTrainingJobPage },
          {
            path: "/training/jobs/:jobId",
            Component: TrainingJobDetailPage,
          },
          {
            path: "/training/templates/new",
            Component: TrainingTemplateFormPage,
          },
          {
            path: "/training/templates/:templateId/edit",
            Component: TrainingTemplateFormPage,
          },
          { path: "/datasets/versions/new", Component: NewDataVersionPage },
          {
            path: "/datasets/versions/:versionId",
            Component: DataVersionDetailPage,
          },
          { path: "/datasets/reviews/:reviewId", Component: ReviewDetailPage },
          {
            path: "/datasets/reviews/:reviewId/workspace",
            Component: ReviewWorkspacePage,
            handle: { fullBleed: true } satisfies RouteHandle,
          },
          {
            path: "/annotation/workspace/:datasetId",
            Component: AnnotationEditorPage,
            handle: { fullBleed: true } satisfies RouteHandle,
          },
          { path: "/ai/prelabel/new", Component: NewPrelabelJobPage },
          {
            path: "/ai/prelabel/:jobId",
            Component: PrelabelJobDetailPage,
          },
          {
            path: "/ai/pipelines/new",
            Component: PipelineEditorPage,
            handle: { fullBleed: true } satisfies RouteHandle,
          },
          {
            path: "/ai/pipelines/:templateId",
            Component: PipelineEditorPage,
            handle: { fullBleed: true } satisfies RouteHandle,
          },
          { path: "/ai/cicd/new", Component: NewCICDPage },
          { path: "/ai/cicd/:cicdId", Component: CICDDetailPage },
          // 兼容历史 /annotation/prelabel* 地址，自动跳转至新版 /ai/* 路径。
          { path: "/annotation/prelabel", Component: LegacyPrelabelRedirect },
          {
            path: "/annotation/prelabel/new",
            Component: LegacyNewPrelabelRedirect,
          },
          {
            path: "/annotation/prelabel/:jobId",
            Component: LegacyPrelabelJobRedirect,
          },
          { path: "/evaluation/new", Component: NewEvaluationPage },
          { path: "/evaluation/compare", Component: EvaluationComparePage },
          {
            path: "/evaluation/:evaluationId",
            Component: EvaluationDetailPage,
          },
          { path: "/system/guide/:chapterId", Component: GuidePage },
          {
            path: "*",
            Component: NotFoundPage,
            handle: { notFound: true } satisfies RouteHandle,
          },
        ],
      },
    ],
  },
]
