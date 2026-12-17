import { describe, expect, it } from "vitest"

import {
  findActiveNavItem,
  getNavItem,
  navGroups,
  navItems,
  type ModuleId,
} from "@/config/navigation"

describe("navigation config", () => {
  it("has unique ids and paths", () => {
    const ids = navItems.map((item) => item.id)
    const paths = navItems.map((item) => item.path)
    expect(new Set(ids).size).toBe(ids.length)
    expect(new Set(paths).size).toBe(paths.length)
    expect(new Set(navGroups.map((group) => group.id)).size).toBe(
      navGroups.length
    )
  })

  it("uses absolute paths without trailing slashes", () => {
    for (const item of navItems) {
      expect(item.path).toMatch(/^\/([a-z0-9-]+(\/[a-z0-9-]+)*)?$/)
    }
  })

  it("gives every group at least one item", () => {
    for (const group of navGroups) {
      expect(group.items.length).toBeGreaterThan(0)
    }
  })

  it("describes 3–5 planned features for every placeholder module", () => {
    for (const item of navItems.filter((i) => i.status === "planned")) {
      expect(item.features.length, item.id).toBeGreaterThanOrEqual(3)
      expect(item.features.length, item.id).toBeLessThanOrEqual(5)
    }
  })

  it("only reserves API paths under /api/v1/", () => {
    for (const item of navItems) {
      if (item.apiPath) {
        expect(item.apiPath).toMatch(/^\/api\/v1\//)
      }
    }
  })

  it("lists the available features of every implemented module", () => {
    for (const item of navItems.filter((i) => i.status === "ready")) {
      if (item.id !== "dashboard") {
        expect(item.features.length, item.id).toBeGreaterThan(0)
      }
    }
  })

  it("marks training jobs, parameter templates, and compute modules as implemented with their APIs", () => {
    expect(getNavItem("training-jobs")).toMatchObject({
      status: "ready",
      path: "/training/jobs",
      apiPath: "/api/v1/training/jobs",
    })
    expect(getNavItem("training-templates")).toMatchObject({
      status: "ready",
      title: "参数模板",
      path: "/training/templates",
      apiPath: "/api/v1/training/templates",
    })
    expect(getNavItem("compute")).toMatchObject({
      status: "ready",
      path: "/training/compute",
      apiPath: "/api/v1/compute",
    })
    expect(findActiveNavItem("/training/templates/new")).toMatchObject({
      group: { id: "training" },
      item: { id: "training-templates" },
      exact: false,
    })
    expect(findActiveNavItem("/training/templates/5/edit")).toMatchObject({
      group: { id: "training" },
      item: { id: "training-templates" },
      exact: false,
    })
    expect(getNavItem("evaluations")).toMatchObject({
      status: "ready",
      path: "/evaluation",
      apiPath: "/api/v1/evaluations",
    })
    expect(getNavItem("prelabel")).toMatchObject({
      status: "ready",
      title: "智能预标注",
      path: "/ai/prelabel",
      apiPath: "/api/v1/prelabel",
    })
    expect(getNavItem("ai-pipelines")).toMatchObject({
      status: "ready",
      title: "AI流水线",
      path: "/ai/pipelines",
      apiPath: "/api/v1/pipelines",
    })
    expect(getNavItem("model-cicd")).toMatchObject({
      status: "ready",
      title: "模型 CI/CD",
      path: "/ai/cicd",
      apiPath: "/api/v1/cicd",
    })
    expect(getNavItem("ai-config")).toMatchObject({
      status: "ready",
      title: "AI配置中心",
      path: "/ai/config",
      apiPath: "/api/v1/prelabel",
    })
    const annotationGroup = navGroups.find((g) => g.id === "annotation")
    expect(annotationGroup?.items.map((item) => item.id)).toEqual([
      "annotation-tasks",
      "annotation-workspace",
      "labels",
    ])
    const aiGroup = navGroups.find((g) => g.id === "ai")
    expect(aiGroup?.title).toBe("AI")
    expect(aiGroup?.items.map((item) => item.id)).toEqual([
      "prelabel",
      "ai-pipelines",
      "model-cicd",
      "ai-config",
    ])
    expect(findActiveNavItem("/ai/prelabel")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "prelabel" },
      exact: true,
    })
    expect(findActiveNavItem("/ai/prelabel/new")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "prelabel" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/prelabel/42")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "prelabel" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/pipelines")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "ai-pipelines" },
      exact: true,
    })
    expect(findActiveNavItem("/ai/pipelines/new")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "ai-pipelines" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/pipelines/7")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "ai-pipelines" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/cicd")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "model-cicd" },
      exact: true,
    })
    expect(findActiveNavItem("/ai/cicd/new")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "model-cicd" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/cicd/9")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "model-cicd" },
      exact: false,
    })
    expect(findActiveNavItem("/ai/config")).toMatchObject({
      group: { id: "ai", title: "AI" },
      item: { id: "ai-config" },
      exact: true,
    })
  })

  it("marks the model repository as implemented with its API", () => {
    expect(getNavItem("models")).toMatchObject({
      status: "ready",
      path: "/models",
      apiPath: "/api/v1/models",
    })
    expect(getNavItem("inference")).toMatchObject({
      status: "ready",
      path: "/models/inference",
      apiPath: "/api/v1/inference",
    })
  })

  it("marks data versions as implemented with its API", () => {
    expect(getNavItem("dataset-versions")).toMatchObject({
      status: "ready",
      title: "数据版本",
      path: "/datasets/versions",
      apiPath: "/api/v1/data-versions",
    })
    // 审图版本（数据集详情与回收站）用 GitBranch，数据版本用另一个图标。
    const icon = getNavItem("dataset-versions").icon
    expect(
      navItems.filter((item) => item.icon === icon).map((item) => item.id)
    ).toEqual(["dataset-versions"])
  })

  it("lists model review under the data management group", () => {
    expect(getNavItem("reviews")).toMatchObject({
      status: "ready",
      title: "模型审图",
      path: "/datasets/reviews",
      apiPath: "/api/v1/reviews",
    })
    const data = navGroups.find((g) => g.id === "data")
    expect(data?.items.map((item) => item.id)).toEqual([
      "datasets",
      "reviews",
      "dataset-versions",
    ])
    const models = navGroups.find((g) => g.id === "models")
    expect(models?.items.map((item) => item.id)).toEqual([
      "models",
      "inference",
    ])
  })

  it("lists storage and recycle bin as implemented under system management", () => {
    expect(getNavItem("storage")).toMatchObject({
      status: "ready",
      title: "存储管理",
      path: "/system/storage",
      apiPath: "/api/v1/storage",
    })
    expect(getNavItem("recycle-bin")).toMatchObject({
      status: "ready",
      title: "回收站",
      path: "/system/recycle-bin",
      apiPath: "/api/v1/recycle-bin",
    })
    expect(findActiveNavItem("/system/storage")).toMatchObject({
      group: { id: "system" },
      item: { id: "storage" },
      exact: true,
    })
    expect(findActiveNavItem("/system/recycle-bin")).toMatchObject({
      group: { id: "system" },
      item: { id: "recycle-bin" },
      exact: true,
    })
    expect(getNavItem("guide")).toMatchObject({
      status: "ready",
      title: "操作指南",
      path: "/system/guide",
    })
    const systemGroup = navGroups.find((g) => g.id === "system")
    expect(systemGroup?.items.at(-1)?.id).toBe("guide")
    expect(findActiveNavItem("/system/guide")).toMatchObject({
      group: { id: "system" },
      item: { id: "guide" },
      exact: true,
    })
    expect(findActiveNavItem("/system/guide/datasets")).toMatchObject({
      group: { id: "system" },
      item: { id: "guide" },
      exact: false,
    })
  })

  it("looks up items by id", () => {
    expect(getNavItem("datasets").path).toBe("/datasets")
    expect(() => getNavItem("nope" as ModuleId)).toThrow()
  })
})

describe("findActiveNavItem", () => {
  const activeId = (pathname: string) => findActiveNavItem(pathname)?.item.id

  it("matches the dashboard only on the root path", () => {
    expect(activeId("/")).toBe("dashboard")
    expect(activeId("/nope")).toBeUndefined()
  })

  it("prefers the longest matching prefix", () => {
    expect(activeId("/datasets")).toBe("datasets")
    expect(activeId("/datasets/versions")).toBe("dataset-versions")
    expect(activeId("/datasets/versions/42")).toBe("dataset-versions")
    expect(activeId("/datasets/123")).toBe("datasets")
    expect(activeId("/projects/7")).toBe("projects")
    expect(activeId("/models/inference")).toBe("inference")
    expect(activeId("/models/abc")).toBe("models")
    expect(activeId("/models/12")).toBe("models")
    expect(activeId("/datasets/reviews")).toBe("reviews")
    expect(activeId("/datasets/reviews/3/workspace")).toBe("reviews")
  })

  it("matches whole path segments only", () => {
    expect(activeId("/datasets-archive")).toBeUndefined()
    expect(activeId("/evaluations")).toBeUndefined()
  })

  it("ignores trailing slashes and reports exact matches", () => {
    expect(findActiveNavItem("/datasets/")).toMatchObject({
      item: { id: "datasets" },
      exact: true,
    })
    expect(findActiveNavItem("/datasets/123")?.exact).toBe(false)
  })

  it("returns the group of the active item", () => {
    expect(findActiveNavItem("/annotation/labels")?.group.title).toBe("标注")
    expect(getNavItem("labels")).toMatchObject({
      status: "ready",
      title: "标签体系",
      path: "/annotation/labels",
      apiPath: "/api/v1/annotation/labels",
    })
  })
})
