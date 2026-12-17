import { useMemo, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { RefreshCw, Save, Sparkles, Upload } from "lucide-react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { Textarea } from "@/components/ui/textarea"
import { classColor } from "@/features/annotation/classes"
import { prelabelVLMPresetsQuery } from "@/features/prelabel/api"
import {
  autoGenerateProjectClassProfiles,
  projectClassProfilesQuery,
  projectKeys,
  pushProjectClassProfilesToTaxonomy,
  upsertProjectClassProfiles,
  type ProjectClassProfile,
  type UpsertClassProfileInput,
} from "@/features/projects/api"
import { formatNumber } from "@/lib/format"

type DraftProfile = {
  display_name: string
  visual_description: string
  distinguishing_tips: string
}

type ProjectClassProfilesCardProps = {
  projectId: number
  /** 可选：限制只展示/编辑已勾选的类别（用于新建 CI/CD 页）。 */
  filterClassNames?: string[]
  /** 可选：外部已选择的 VLM 预设 ID（留空时允许组件内挑选或用默认预设）。 */
  vlmPresetId?: number | null
  /** 可选：外部已输入的工件场景描述，传给 VLM 总结更精准。 */
  objectContext?: string
  /** 可选：项目当前绑定的标签体系名称（设置后开启“回写沉淀到标签体系”按钮）。 */
  boundTaxonomyName?: string
  compact?: boolean
}

export function ProjectClassProfilesCard({
  projectId,
  filterClassNames,
  vlmPresetId,
  objectContext,
  boundTaxonomyName,
  compact = false,
}: ProjectClassProfilesCardProps) {
  const qc = useQueryClient()
  const profilesQuery = useQuery({
    ...projectClassProfilesQuery(projectId),
    enabled: projectId > 0,
  })
  const vlmPresetsQuery = useQuery(prelabelVLMPresetsQuery())

  const [selectedPresetId, setSelectedPresetId] = useState<string>("default")
  const [samplesPerClass, setSamplesPerClass] = useState<string>("4")
  const [draftState, setDraftState] = useState<{
    projectId: number
    overrides: Record<string, DraftProfile>
  }>({ projectId, overrides: {} })
  const [singleBusyClass, setSingleBusyClass] = useState<string | null>(null)
  const [pushDialogOpen, setPushDialogOpen] = useState(false)
  const [pushOverwrite, setPushOverwrite] = useState(false)

  const profiles = useMemo(
    () => profilesQuery.data?.items ?? [],
    [profilesQuery.data]
  )
  const visibleProfiles = useMemo(
    () =>
      filterClassNames && filterClassNames.length > 0
        ? profiles.filter((p) => filterClassNames.includes(p.class_name))
        : profiles,
    [profiles, filterClassNames]
  )

  const pushMutation = useMutation({
    mutationFn: () =>
      pushProjectClassProfilesToTaxonomy(projectId, {
        class_names: visibleProfiles
          .filter((p) => p.has_profile && p.source !== "taxonomy")
          .map((p) => p.class_name),
        overwrite: pushOverwrite,
      }),
    onSuccess: (res) => {
      toast.success(`已回写 ${res.updated} 个类别的视觉档案到标签体系`, {
        description:
          res.skipped > 0
            ? `另有 ${res.skipped} 个类别无需更新或未在体系中匹配。`
            : undefined,
      })
      setPushDialogOpen(false)
    },
    onError: (err) => {
      toast.error("回写标签体系失败", {
        description: err instanceof Error ? err.message : String(err),
      })
    },
  })

  const activeOverrides = useMemo(
    () => (draftState.projectId === projectId ? draftState.overrides : {}),
    [draftState, projectId]
  )

  const dirtyItems = useMemo<UpsertClassProfileInput[]>(() => {
    const out: UpsertClassProfileInput[] = []
    for (const p of visibleProfiles) {
      const ov = activeOverrides[p.class_name]
      if (!ov) continue
      if (
        ov.display_name.trim() !== p.display_name.trim() ||
        ov.visual_description.trim() !== p.visual_description.trim() ||
        ov.distinguishing_tips.trim() !== p.distinguishing_tips.trim()
      ) {
        out.push({
          class_name: p.class_name,
          display_name: ov.display_name,
          visual_description: ov.visual_description,
          distinguishing_tips: ov.distinguishing_tips,
        })
      }
    }
    return out
  }, [visibleProfiles, activeOverrides])

  const dirty = dirtyItems.length > 0

  const effectivePresetId =
    vlmPresetId !== undefined
      ? vlmPresetId
      : selectedPresetId === "default"
        ? null
        : Number(selectedPresetId) || null

  const saveMutation = useMutation({
    mutationFn: (items: UpsertClassProfileInput[]) =>
      upsertProjectClassProfiles(projectId, items),
    onSuccess: (res, savedItems) => {
      qc.setQueryData(projectKeys.classProfiles(projectId), res)
      setDraftState((prev) => {
        if (prev.projectId !== projectId) return prev
        const next = { ...prev.overrides }
        for (const it of savedItems) {
          delete next[it.class_name]
        }
        return { projectId, overrides: next }
      })
      toast.success("类别视觉档案已保存")
    },
    onError: (err) => {
      toast.error("保存类别视觉档案失败", {
        description: err instanceof Error ? err.message : String(err),
      })
    },
  })

  const autoGenMutation = useMutation({
    mutationFn: (opts: { classNames?: string[]; onlyMissing?: boolean }) =>
      autoGenerateProjectClassProfiles(projectId, {
        class_names: opts.classNames,
        vlm_preset_id: effectivePresetId,
        samples_per_class: Number(samplesPerClass) || 4,
        object_context: objectContext,
        only_missing: opts.onlyMissing,
        disable_thinking: true,
      }),
    onSuccess: (res) => {
      qc.setQueryData(projectKeys.classProfiles(projectId), {
        items: res.profiles,
        total: res.profiles.length,
      })
      if (res.generated_classes.length > 0) {
        setDraftState((prev) => {
          if (prev.projectId !== projectId) return prev
          const next = { ...prev.overrides }
          for (const cls of res.generated_classes) {
            delete next[cls]
          }
          return { projectId, overrides: next }
        })
      }
      const parts: string[] = []
      if (res.generated_classes.length > 0) {
        parts.push(`成功总结 ${res.generated_classes.length} 类`)
      }
      if (res.skipped_no_samples.length > 0) {
        parts.push(
          `${res.skipped_no_samples.length} 类本地暂无标注样本（已保留手填回退）`
        )
      }
      const failedEntries = Object.entries(res.failed_classes ?? {})
      const failedCount = failedEntries.length
      if (failedCount > 0) {
        parts.push(`${failedCount} 类调用失败`)
      }
      if (res.generated_classes.length === 0 && failedCount > 0) {
        toast.error("VLM 类别特征总结失败", {
          description: failedEntries[0]?.[1] || parts.join("；"),
        })
      } else if (failedCount > 0) {
        toast.warning("VLM 类别特征部分完成", {
          description: parts.join("；"),
        })
      } else {
        toast.success("VLM 类别特征总结完成", {
          description: parts.join("；") || "所有选中类别均已有视觉档案。",
        })
      }
    },
    onError: (err) => {
      toast.error("VLM 自动总结失败", {
        description: err instanceof Error ? err.message : String(err),
      })
    },
    onSettled: () => setSingleBusyClass(null),
  })

  const updateDraft = (
    p: ProjectClassProfile,
    field: keyof DraftProfile,
    value: string
  ) => {
    setDraftState((prev) => {
      const baseOverrides = prev.projectId === projectId ? prev.overrides : {}
      const cur = baseOverrides[p.class_name] ?? {
        display_name: p.display_name,
        visual_description: p.visual_description,
        distinguishing_tips: p.distinguishing_tips,
      }
      return {
        projectId,
        overrides: {
          ...baseOverrides,
          [p.class_name]: {
            ...cur,
            [field]: value,
          },
        },
      }
    })
  }

  const handleSave = () => {
    if (dirtyItems.length === 0) return
    saveMutation.mutate(dirtyItems)
  }

  if (profilesQuery.isPending) {
    return (
      <Card>
        <CardContent className="flex items-center gap-2 py-6 text-sm text-muted-foreground">
          <Spinner />
          正在加载项目类别视觉档案…
        </CardContent>
      </Card>
    )
  }

  if (visibleProfiles.length === 0) {
    return null
  }

  const labeledCount = visibleProfiles.filter(
    (p) => p.labeled_object_count > 0
  ).length
  const pushableCount = visibleProfiles.filter(
    (p) => p.has_profile && p.source !== "taxonomy"
  ).length
  const vlmPresets = vlmPresetsQuery.data?.items ?? []

  return (
    <Card className={compact ? "border-dashed bg-muted/20" : undefined}>
      <CardHeader className={compact ? "pb-3" : undefined}>
        <CardTitle className="flex items-center gap-2 text-base">
          <Sparkles className="size-4 text-amber-500" />
          类别视觉档案（VLM 真实标签识别提示）
        </CardTitle>
        <CardDescription>
          自动从项目已标注数据集中按类别抽样真实缺陷裁剪图，交由 VLM
          总结中文定义、外观特征与区分要点；本地暂无标注样本的类别可直接手填中文说明作为回退。
        </CardDescription>
        <CardAction className="flex flex-wrap items-center gap-2">
          {vlmPresetId === undefined && vlmPresets.length > 0 && (
            <Select
              value={selectedPresetId}
              onValueChange={setSelectedPresetId}
            >
              <SelectTrigger className="h-8 w-44 text-xs">
                <SelectValue placeholder="默认 VLM 预设" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="default">默认 VLM 预设</SelectItem>
                {vlmPresets.map((pr) => (
                  <SelectItem key={pr.id} value={String(pr.id)}>
                    {pr.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
          <Select value={samplesPerClass} onValueChange={setSamplesPerClass}>
            <SelectTrigger className="h-8 w-28 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="3">每类 3 图</SelectItem>
              <SelectItem value="4">每类 4 图</SelectItem>
              <SelectItem value="6">每类 6 图</SelectItem>
            </SelectContent>
          </Select>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={autoGenMutation.isPending || labeledCount === 0}
            onClick={() =>
              autoGenMutation.mutate({
                classNames: visibleProfiles.map((p) => p.class_name),
                onlyMissing: false,
              })
            }
          >
            {autoGenMutation.isPending && !singleBusyClass ? (
              <Spinner />
            ) : (
              <Sparkles className="size-3.5" />
            )}
            AI 总结全部有标注类别
          </Button>
          {boundTaxonomyName && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={pushMutation.isPending || pushableCount === 0 || dirty}
              title={
                dirty
                  ? "请先保存当前未保存的修改再回写"
                  : pushableCount === 0
                    ? "当前暂无项目级手动或 VLM 总结档案可回写"
                    : `将本项目的视觉档案回写沉淀到“${boundTaxonomyName}”`
              }
              onClick={() => setPushDialogOpen(true)}
            >
              <Upload className="size-3.5" />
              回写沉淀到标签体系
            </Button>
          )}
          <Button
            type="button"
            size="sm"
            variant={dirty ? "default" : "outline"}
            disabled={saveMutation.isPending || !dirty}
            onClick={handleSave}
          >
            {saveMutation.isPending ? (
              <Spinner />
            ) : (
              <Save className="size-3.5" />
            )}
            保存档案
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent className="space-y-3">
        {visibleProfiles.map((p: ProjectClassProfile) => {
          const d = activeOverrides[p.class_name] ?? {
            display_name: p.display_name,
            visual_description: p.visual_description,
            distinguishing_tips: p.distinguishing_tips,
          }
          const isSingleBusy =
            autoGenMutation.isPending && singleBusyClass === p.class_name
          return (
            <div
              key={p.class_name}
              className="rounded-lg border bg-background p-3 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className="size-2.5 rounded-full shrink-0"
                    style={{
                      backgroundColor: classColor({
                        name: p.class_name,
                        color: p.color,
                      }),
                    }}
                  />
                  <span className="font-mono text-sm font-semibold">
                    {p.class_name}
                  </span>
                  {p.has_profile ? (
                    <Badge
                      variant={
                        p.source === "vlm_auto"
                          ? "secondary"
                          : p.source === "taxonomy"
                            ? "secondary"
                            : "outline"
                      }
                      className="text-[11px]"
                    >
                      {p.source === "vlm_auto"
                        ? `VLM 自动总结（${p.sample_count} 样本）`
                        : p.source === "taxonomy"
                          ? "继承自标签体系"
                          : "手动定义"}
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="text-[11px] text-amber-600 border-amber-300">
                      待补充特征
                    </Badge>
                  )}
                  <span className="text-xs text-muted-foreground">
                    {p.labeled_object_count > 0
                      ? `本地已标 ${formatNumber(p.labeled_object_count)} 框 / ${formatNumber(p.labeled_image_count)} 图`
                      : "本地暂无标注样本（手填中文定义回退）"}
                  </span>
                </div>
                {p.labeled_object_count > 0 && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="xs"
                    disabled={autoGenMutation.isPending}
                    onClick={() => {
                      setSingleBusyClass(p.class_name)
                      autoGenMutation.mutate({
                        classNames: [p.class_name],
                        onlyMissing: false,
                      })
                    }}
                  >
                    {isSingleBusy ? (
                      <Spinner className="size-3" />
                    ) : (
                      <RefreshCw className="size-3" />
                    )}
                    重新 AI 总结
                  </Button>
                )}
              </div>

              <div className="grid grid-cols-1 gap-2 md:grid-cols-12">
                <div className="md:col-span-3">
                  <Input
                    value={d.display_name}
                    onChange={(e) =>
                      updateDraft(p, "display_name", e.target.value)
                    }
                    placeholder="中文名称（如 磕伤/边缘崩缺）"
                    className="h-8 text-xs"
                  />
                </div>
                <div className="md:col-span-5">
                  <Textarea
                    rows={compact ? 1 : 2}
                    value={d.visual_description}
                    onChange={(e) =>
                      updateDraft(p, "visual_description", e.target.value)
                    }
                    placeholder="外观形态、颜色明暗、位置等视觉特征描述…"
                    className="min-h-8 resize-y text-xs"
                  />
                </div>
                <div className="md:col-span-4">
                  <Textarea
                    rows={compact ? 1 : 2}
                    value={d.distinguishing_tips}
                    onChange={(e) =>
                      updateDraft(p, "distinguishing_tips", e.target.value)
                    }
                    placeholder="与反光、正常纹理或其他易混淆缺陷的区分要点…"
                    className="min-h-8 resize-y text-xs"
                  />
                </div>
              </div>
            </div>
          )
        })}
      </CardContent>
      {boundTaxonomyName && (
        <Dialog open={pushDialogOpen} onOpenChange={setPushDialogOpen}>
          <DialogContent className="sm:max-w-md">
            <DialogHeader>
              <DialogTitle>回写视觉档案到标签体系</DialogTitle>
              <DialogDescription>
                将本项目中已保存的 {pushableCount} 个手动 / VLM
                自动总结视觉档案（中文显示名、外观描述与区分要点）沉淀回标签体系“
                {boundTaxonomyName}”，供其它关联项目直接复用。
              </DialogDescription>
            </DialogHeader>
            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-sm">
              <Checkbox
                checked={pushOverwrite}
                onCheckedChange={(v) => setPushOverwrite(v === true)}
                className="mt-0.5"
              />
              <span className="grid gap-0.5">
                <span className="font-medium">覆盖体系中已有文案</span>
                <span className="text-xs text-muted-foreground">
                  不勾选时仅填充标签体系里留空的字段，避免覆盖已有标准规范。
                </span>
              </span>
            </label>
            <DialogFooter>
              <Button
                type="button"
                variant="outline"
                onClick={() => setPushDialogOpen(false)}
              >
                取消
              </Button>
              <Button
                type="button"
                disabled={pushMutation.isPending}
                onClick={() => pushMutation.mutate()}
              >
                {pushMutation.isPending && <Spinner />}
                确认回写
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
    </Card>
  )
}
