/**
 * “生成数据版本”表单的纯逻辑（见 form-logic.test.ts）：数据集与标注来源的默认
 * 选择、每个数据集参与训练的图片、以已有版本为模板时的预填、不在类别列表中的标签的处理方式、把表单
 * 转换成预览 / 创建的请求，以及预览中的警告。
 */
import type { Dataset, DatasetVersion } from "@/features/datasets/api"
import type {
  AugmentMethod,
  Augmentation,
  DataVersion,
  DataVersionPreview,
  DataVersionPreviewInput,
  GroupBy,
  SourceInput,
  TrainingScope,
} from "@/features/data-versions/api"
import { validateVersionNote } from "@/features/reviews/review-format"
import { formatNumber } from "@/lib/format"
import {
  AUGMENT_COPIES_LIMIT,
  copiesLimit,
  normalizeMethods,
} from "@/features/data-versions/augmentations"
import {
  classSplitWarnings,
  findRatioPreset,
  parseCustomRatio,
  parseSeed,
  RATIO_PRESETS,
  type RatioResult,
} from "@/features/data-versions/format"

/** 增强图片的总数上限（后端返回 422）。 */
export const MAX_AUGMENTED_IMAGES = 100_000

/** UI 的默认值（与 docs 中 CreateInput 的说明一致）。 */
export const DEFAULT_SEED = 42

// ---- 数据集与标注来源 ----

/** 一个数据集的标注来源：基础标注与审图版本（新的在前）。 */
export type SourceSelection = { include_base: boolean; version_ids: number[] }

export const NO_SOURCE: SourceSelection = {
  include_base: false,
  version_ids: [],
}

export function isSelected(selection: SourceSelection) {
  return selection.include_base || selection.version_ids.length > 0
}

type DatasetForSource = Pick<
  Dataset,
  "id" | "directory_missing" | "image_count" | "annotated_count"
>

/** 不能作为来源的原因（文件夹不存在、没有图片），否则为 null。 */
export function sourceDisabledReason(
  dataset: Pick<Dataset, "directory_missing" | "image_count">
) {
  if (dataset.directory_missing) {
    return "数据集文件夹不存在，恢复文件夹并重新扫描后才能使用"
  }
  if (dataset.image_count === 0) {
    return "数据集中还没有图片"
  }
  return null
}

/** 已生成的审图版本，新的在前（列表已按此排序）。 */
export function readyReviewVersions(versions: readonly DatasetVersion[]) {
  return versions.filter((version) => version.status === "ready")
}

/**
 * 没有模板时的默认来源：选中全部已生成的审图版本（只审图、基础没有标注的
 * 数据集也能纳入需加样的图片）；基础标注在数据集有标注（至少一个目标）时
 * 选中，参与训练的图片不是“仅有标注的图片”时有图片就选中（背景图来自数据集
 * 自己的文件）。
 */
export function defaultSelection(
  dataset: Pick<Dataset, "annotated_count" | "image_count">,
  versions: readonly Pick<DatasetVersion, "id">[],
  scope: TrainingScope = "annotated"
): SourceSelection {
  return {
    include_base:
      scope === "annotated"
        ? dataset.annotated_count > 0
        : dataset.image_count > 0,
    version_ids: versions.map((version) => version.id),
  }
}

/** 模板中这个数据集的来源（只保留现在还在的审图版本）；不在模板中时为 null。 */
export function templateSelection(
  template: Pick<DataVersion, "sources">,
  datasetId: number,
  versions: readonly Pick<DatasetVersion, "id">[]
): SourceSelection | null {
  const source = template.sources.find((s) => s.dataset_id === datasetId)
  if (!source) {
    return null
  }
  const available = new Set(versions.map((version) => version.id))
  return {
    include_base: source.include_base,
    version_ids: source.versions
      .map((version) => version.id)
      .filter((id) => available.has(id)),
  }
}

/**
 * 用户改过的来源（按数据集保存，见 sourceOverride）。没有 `include_base` 时基础
 * 标注照模板 / 默认得出：只改审图版本时不保存自动补选的基础标注，参与训练的
 * 图片改回去时随之恢复。
 */
export type SourceOverride = { include_base?: boolean; version_ids: number[] }

type SelectionArgs = {
  dataset: DatasetForSource
  /** 这个数据集已生成的审图版本。 */
  versions: readonly Pick<DatasetVersion, "id">[]
  template: Pick<DataVersion, "sources"> | null
  override: SourceOverride | undefined
  /** 这个数据集参与训练的图片。 */
  scope?: TrainingScope
}

/**
 * 用户没有选择时的基础标注（`versionIds` 是选中的审图版本，`overridden` 表示
 * 用户改过这个数据集的来源）。没有模板、或数据集不在模板中而用户选中了它时按
 * 默认（defaultSelection）；不在模板中、用户也没有选中时不选。有模板时用模板
 * 的。背景图来自数据集自己的图片：取背景图（`background` / `all`）时，选了审图
 * 版本、模板中（按“仅有标注的图片”）没有选基础标注的数据集补选基础标注；模板
 * 本来就取背景图时照原样。
 */
function inferredBase(
  { dataset, template, scope = "annotated" }: SelectionArgs,
  versionIds: readonly number[],
  overridden: boolean
) {
  const source = template?.sources.find((s) => s.dataset_id === dataset.id)
  if (!template || (!source && overridden)) {
    return defaultSelection(dataset, [], scope).include_base
  }
  if (!source) {
    return false
  }
  if (source.include_base) {
    return true
  }
  if (source.scope !== "annotated") {
    return false
  }
  return scope !== "annotated" && versionIds.length > 0
}

/**
 * 数据集当前的来源：用户改过的（`override`）> 模板 > 默认。不能使用的数据集
 * 总是不选；不存在的审图版本不选。基础标注没有保存时在读取时得出（见
 * inferredBase），参与训练的图片改回去时随之恢复。
 */
export function effectiveSelection(args: SelectionArgs): SourceSelection {
  const { dataset, versions, template, override } = args
  if (sourceDisabledReason(dataset)) {
    return NO_SOURCE
  }
  const available = new Set(versions.map((version) => version.id))
  const version_ids = override
    ? override.version_ids.filter((id) => available.has(id))
    : template
      ? (templateSelection(template, dataset.id, versions)?.version_ids ?? [])
      : versions.map((version) => version.id)
  return {
    include_base:
      override?.include_base ??
      inferredBase(args, version_ids, override !== undefined),
    version_ids,
  }
}

/** 用户怎样改动了一个数据集的来源。 */
export type SourceChange = "dataset" | "base" | "versions"

/**
 * 用户改动来源后要保存的 override（`next` 是改动后显示的来源，`args` 是改动前
 * 的）。
 *
 * - 勾选 / 取消基础标注，或取消数据集：照原样保存（改参与训练的图片时不会再
 *   改变）。
 * - 只改审图版本：保存过的基础标注照旧；否则基础标注照样得出、不保存，例如
 *   模板中只选了审图版本的数据集取背景图时补选的基础标注，参与训练的图片改
 *   回去时随之取消。得出的与显示的不同时照显示的保存；取消最后一个审图版本、
 *   补选的基础标注随之取消时保存为不选。
 * - 勾选数据集：基础标注与得出的相同时不保存。
 */
export function sourceOverride(
  args: SelectionArgs,
  next: SourceSelection,
  change: SourceChange
): SourceOverride {
  const saved = {
    include_base: next.include_base,
    version_ids: next.version_ids,
  }
  if (change === "base" || !isSelected(next)) {
    return saved
  }
  if (change === "versions") {
    if (args.override?.include_base !== undefined) {
      return saved
    }
    const derived = { version_ids: next.version_ids }
    const shown = effectiveSelection({ ...args, override: derived })
    if (!isSelected(shown)) {
      return { include_base: false, version_ids: next.version_ids }
    }
    return shown.include_base === next.include_base ? derived : saved
  }
  return inferredBase(args, next.version_ids, true) === next.include_base
    ? { version_ids: next.version_ids }
    : saved
}

/** 选中一个数据集时的来源：默认的，默认什么都不选时只选基础标注。 */
export function selectionToInclude(
  dataset: Pick<Dataset, "annotated_count" | "image_count">,
  versions: readonly Pick<DatasetVersion, "id">[],
  scope: TrainingScope
): SourceSelection {
  const defaults = defaultSelection(dataset, versions, scope)
  return isSelected(defaults)
    ? defaults
    : { include_base: true, version_ids: [] }
}

/**
 * 为单个数据集选择取背景图（`background` / `all`）时，没有选中的数据集一并
 * 选中：返回要使用的来源，不需要时为 null。`selection` 是按新的设置得出的
 * 来源。
 */
export function selectionOnScopeChange({
  dataset,
  versions,
  selection,
  scope,
}: {
  dataset: Pick<Dataset, "annotated_count" | "image_count">
  versions: readonly Pick<DatasetVersion, "id">[]
  selection: SourceSelection
  scope: TrainingScope
}): SourceSelection | null {
  if (
    scope === "annotated" ||
    dataset.image_count === 0 ||
    isSelected(selection)
  ) {
    return null
  }
  return selectionToInclude(dataset, versions, scope)
}

/** 勾选 / 取消一个审图版本，结果保持新的在前（与 versions 的顺序一致）。 */
export function toggleVersion(
  selection: SourceSelection,
  versionId: number,
  checked: boolean,
  versions: readonly Pick<DatasetVersion, "id">[]
): SourceSelection {
  const ids = new Set(selection.version_ids)
  if (checked) {
    ids.add(versionId)
  } else {
    ids.delete(versionId)
  }
  return {
    include_base: selection.include_base,
    version_ids: versions.map((v) => v.id).filter((id) => ids.has(id)),
  }
}

/** 请求中的来源：选中的数据集，按项目中的顺序。 */
export function sourceInputs(
  entries: readonly {
    datasetId: number
    selection: SourceSelection
    /** 单独设置的参与训练的图片，`""` 使用默认的。 */
    scope?: ScopeOverride
  }[]
): SourceInput[] {
  return entries
    .filter((entry) => isSelected(entry.selection))
    .map((entry) => ({
      dataset_id: entry.datasetId,
      include_base: entry.selection.include_base,
      version_ids: entry.selection.version_ids,
      scope: entry.scope ?? "",
    }))
}

// ---- 参与训练的图片 ----

/** 数据集单独设置的参与训练的图片；`""` 使用默认的（表单的 `scope`）。 */
export type ScopeOverride = TrainingScope | ""

/**
 * 模板中这个数据集单独设置的参与训练的图片：与模板的默认设置不同时为它，
 * 否则（或不在模板中）为 `""`。
 */
export function templateScope(
  template: Pick<DataVersion, "config" | "sources"> | null,
  datasetId: number
): ScopeOverride {
  const source = template?.sources.find((s) => s.dataset_id === datasetId)
  return template && source && source.scope !== template.config.scope
    ? source.scope
    : ""
}

/** 数据集的单独设置：用户改过的 > 模板中的 > 使用默认（`""`）。 */
export function scopeOverride(
  draft: Pick<FormDraft, "scopes">,
  template: Pick<DataVersion, "config" | "sources"> | null,
  datasetId: number
): ScopeOverride {
  return draft.scopes[datasetId] ?? templateScope(template, datasetId)
}

/** 数据集实际使用的参与训练的图片。 */
export function effectiveScope(
  draft: Pick<FormDraft, "scope" | "scopes">,
  template: Pick<DataVersion, "config" | "sources"> | null,
  datasetId: number
): TrainingScope {
  return scopeOverride(draft, template, datasetId) || draft.scope
}

const timeOf = (value: string | null | undefined) =>
  value ? Date.parse(value) : Number.NaN

/**
 * 相对模板是新的审图版本：模板中没有选它，且它是在模板创建之后生成的（之前
 * 就有、模板没有选的版本是有意不选的，不算新的）。
 */
export function isNewReviewVersion(
  version: Pick<DatasetVersion, "id" | "created_at" | "finished_at">,
  datasetId: number,
  template: Pick<DataVersion, "sources" | "created_at"> | null
) {
  if (!template) {
    return false
  }
  const source = template.sources.find((s) => s.dataset_id === datasetId)
  if (source?.versions.some((v) => v.id === version.id)) {
    return false
  }
  return (
    timeOf(version.finished_at ?? version.created_at) >
    timeOf(template.created_at)
  )
}

/** 数据集不在模板的来源中。 */
export function notInTemplate(
  datasetId: number,
  template: Pick<DataVersion, "sources"> | null
) {
  return (
    template !== null &&
    !template.sources.some((s) => s.dataset_id === datasetId)
  )
}

/** 模板中已不在项目中（或已不能使用）的数据集名称。 */
export function missingTemplateSources(
  template: Pick<DataVersion, "sources"> | null,
  datasets: readonly DatasetForSource[]
) {
  if (!template) {
    return []
  }
  const usable = new Set(
    datasets
      .filter((dataset) => sourceDisabledReason(dataset) === null)
      .map((dataset) => dataset.id)
  )
  return template.sources
    .filter((source) => !usable.has(source.dataset_id))
    .map((source) => source.dataset_name)
}

/**
 * 模板为这个数据集选择、现在已不能选择的审图版本（在回收站中或已永久删除）
 * 的名称。`versions` 是这个数据集现在已生成的审图版本。
 */
export function missingTemplateReviewVersions(
  template: Pick<DataVersion, "sources"> | null,
  datasetId: number,
  versions: readonly Pick<DatasetVersion, "id">[]
) {
  const source = template?.sources.find((s) => s.dataset_id === datasetId)
  if (!source) {
    return []
  }
  const available = new Set(versions.map((version) => version.id))
  return source.versions
    .filter((version) => !available.has(version.id))
    .map((version) => version.name)
}

// ---- 不在类别列表中的标签 ----

/** 忽略这些框（保留图片），或跳过含有它的图片。 */
export type UnlistedChoice = "ignore" | "skip"

/**
 * 默认的处理方式：模板忽略的标签继续忽略；属于共用数据集的另一个项目的标签
 * 通常是那个项目的类别，忽略它们的框；其它的可能是真实缺陷，跳过图片。
 */
export function defaultUnlistedChoice(
  label: { name: string; other_project: boolean },
  templateIgnore: readonly string[] | null
): UnlistedChoice {
  if (templateIgnore?.includes(label.name)) {
    return "ignore"
  }
  return label.other_project ? "ignore" : "skip"
}

export type KnownUnlisted = Record<
  string,
  { name: string; other_project: boolean }
>

/** 合并预览中新出现的标签（标签在预览之间可能消失，选择要保留）。 */
export function mergeKnownUnlisted(
  known: KnownUnlisted,
  labels: readonly { name: string; other_project: boolean }[]
): KnownUnlisted {
  let changed = false
  const next: KnownUnlisted = { ...known }
  for (const label of labels) {
    const previous = known[label.name]
    if (!previous || previous.other_project !== label.other_project) {
      next[label.name] = {
        name: label.name,
        other_project: label.other_project,
      }
      changed = true
    }
  }
  return changed ? next : known
}

/**
 * 请求中的 ignore_labels：选择忽略的标签（含模板忽略的），去掉现在已在类别
 * 列表中的以及当前开启别名归并时由关联标签体系接管的别名，排序。
 */
export function ignoreLabels({
  known,
  choices,
  templateIgnore,
  classNames,
  aliasNames,
}: {
  known: KnownUnlisted
  choices: Readonly<Record<string, UnlistedChoice>>
  templateIgnore: readonly string[] | null
  classNames: ReadonlySet<string>
  aliasNames?: ReadonlySet<string>
}) {
  const names = new Set([...Object.keys(known), ...(templateIgnore ?? [])])
  const result: string[] = []
  for (const name of names) {
    const label = known[name] ?? { name, other_project: false }
    const choice = choices[name] ?? defaultUnlistedChoice(label, templateIgnore)
    if (choice === "ignore" && !classNames.has(name) && !aliasNames?.has(name)) {
      result.push(name)
    }
  }
  return result.sort()
}

// ---- 划分与增强 ----

/** 划分比例的表单：预设的 id 或 custom（训练与验证可编辑，测试由此得出）。 */
export type RatioDraft = { preset: string; train: string; val: string }

export const CUSTOM_RATIO = "custom"

export function ratioDraftOf(split: {
  train: number
  val: number
  test: number
}): RatioDraft {
  const preset = findRatioPreset(split)
  return {
    preset: preset?.id ?? CUSTOM_RATIO,
    train: String(split.train),
    val: String(split.val),
  }
}

export function parseRatio(draft: RatioDraft): RatioResult {
  const preset = RATIO_PRESETS.find((p) => p.id === draft.preset)
  if (preset) {
    return { ok: true, train: preset.train, val: preset.val, test: preset.test }
  }
  return parseCustomRatio(draft.train, draft.val)
}

export type AugmentDraft = {
  enabled: boolean
  methods: AugmentMethod[]
  copies: number
  only_with_objects: boolean
}

export const DEFAULT_AUGMENT: AugmentDraft = {
  enabled: false,
  methods: ["hflip"],
  copies: 1,
  only_with_objects: true,
}

/** 实际的份数：不超过所选方法能生成的份数。 */
export function effectiveCopies(
  draft: Pick<AugmentDraft, "methods" | "copies">
) {
  const limit = copiesLimit(draft.methods)
  return Math.max(1, Math.min(draft.copies, limit || 1))
}

export function parseAugmentation(
  draft: AugmentDraft
): { ok: true; value: Augmentation | null } | { ok: false; error: string } {
  if (!draft.enabled) {
    return { ok: true, value: null }
  }
  const methods = normalizeMethods(draft.methods)
  if (methods.length === 0) {
    return { ok: false, error: "请至少选择一种增强方式，或关闭增强" }
  }
  return {
    ok: true,
    value: {
      methods,
      copies: effectiveCopies({ methods, copies: draft.copies }),
      only_with_objects: draft.only_with_objects,
    },
  }
}

// ---- 整个表单 ----

export type FormDraft = {
  /** 用户改过的数据集来源（按数据集 ID）；没有改过的用模板或默认值。 */
  overrides: Record<number, SourceOverride>
  /** 数据集默认的参与训练的图片。 */
  scope: TrainingScope
  /**
   * 用户改过的数据集参与训练的图片（按数据集 ID，`""` 为使用默认）；没有改过
   * 的用模板中的设置，见 scopeOverride。
   */
  scopes: Record<number, ScopeOverride>
  ratio: RatioDraft
  seed: string
  use_folders: boolean
  group_by: GroupBy
  include_empty: boolean
  /** 是否按关联标签体系的别名自动归并（默认开启）。 */
  apply_aliases: boolean
  /** 用户选择的不在类别列表中的标签的处理方式；没有选择的用默认值。 */
  choices: Record<string, UnlistedChoice>
  augment: AugmentDraft
  note: string
}

/** 表单的初始值：有模板时沿用它的划分、过滤与增强设置（备注总是新写）。 */
export function initialDraft(template: DataVersion | null): FormDraft {
  if (!template) {
    return {
      overrides: {},
      scope: "annotated",
      scopes: {},
      ratio: ratioDraftOf(RATIO_PRESETS[0]),
      seed: String(DEFAULT_SEED),
      use_folders: true,
      group_by: "stem",
      include_empty: true,
      apply_aliases: true,
      choices: {},
      augment: DEFAULT_AUGMENT,
      note: "",
    }
  }
  const { split, augmentation } = template.config
  return {
    overrides: {},
    scope: template.config.scope,
    scopes: {},
    ratio: ratioDraftOf(split),
    seed: String(split.seed),
    use_folders: split.use_folders,
    group_by: split.group_by,
    include_empty: template.config.include_empty,
    apply_aliases: template.config.apply_aliases ?? true,
    choices: {},
    augment: augmentation
      ? {
          enabled: true,
          methods: normalizeMethods(augmentation.methods),
          copies: Math.min(augmentation.copies, AUGMENT_COPIES_LIMIT),
          only_with_objects: augmentation.only_with_objects,
        }
      : DEFAULT_AUGMENT,
    note: "",
  }
}

export type FormErrors = {
  sources?: string
  ratio?: string
  seed?: string
  augment?: string
}

/**
 * 预览（与创建）的请求；表单无效时 `input` 为 null，`errors` 说明原因（备注
 * 另外检查，见 noteError）。
 */
export function buildPreviewInput({
  projectId,
  draft,
  sources,
  ignore,
}: {
  projectId: number
  draft: FormDraft
  sources: SourceInput[]
  ignore: string[]
}): { input: DataVersionPreviewInput | null; errors: FormErrors } {
  const errors: FormErrors = {}
  if (sources.length === 0) {
    errors.sources = "请至少选择一个数据集的标注来源"
  }
  const ratio = parseRatio(draft.ratio)
  if (!ratio.ok) {
    errors.ratio = ratio.error
  }
  const seed = parseSeed(draft.seed)
  if (seed === null) {
    errors.seed = "随机种子是 0–2147483647 的整数"
  }
  const augmentation = parseAugmentation(draft.augment)
  if (!augmentation.ok) {
    errors.augment = augmentation.error
  }
  if (!ratio.ok || seed === null || !augmentation.ok || sources.length === 0) {
    return { input: null, errors }
  }
  return {
    input: {
      project_id: projectId,
      sources,
      split: {
        train: ratio.train,
        val: ratio.val,
        test: ratio.test,
        seed,
        use_folders: draft.use_folders,
        group_by: draft.group_by,
      },
      scope: draft.scope,
      include_empty: draft.include_empty,
      ignore_labels: ignore,
      apply_aliases: draft.apply_aliases,
      augmentation: augmentation.value,
    },
    errors,
  }
}

export function noteError(note: string) {
  return validateVersionNote(note)
}

// ---- 预览中的警告 ----

export type PreviewWarning = {
  key: string
  text: string
  /** error：服务端会拒绝创建；warning：可以创建，但最好先处理。 */
  tone: "error" | "warning"
}

/** 预览的问题，严重的在前。 */
export function previewWarnings(
  preview: DataVersionPreview,
  testPercent: number
): PreviewWarning[] {
  const warnings: PreviewWarning[] = []
  const error = (key: string, text: string) =>
    warnings.push({ key, text, tone: "error" })
  const warn = (key: string, text: string) =>
    warnings.push({ key, text, tone: "warning" })

  if (preview.image_count === 0) {
    error("empty", "没有可以放进数据版本的图片，请检查所选的标注来源与过滤设置")
  } else {
    if (preview.splits.train.images === 0) {
      error("train", "划分后训练集没有图片，请调整划分比例")
    }
    if (preview.splits.val.images === 0) {
      error("val", "划分后验证集没有图片，请调整划分比例或换一种划分")
    }
    if (testPercent > 0 && preview.splits.test.images === 0) {
      warn("test", "划分后测试集没有图片")
    }
  }
  if (preview.augmented_count > MAX_AUGMENTED_IMAGES) {
    error(
      "augment",
      `增强图片约 ${formatNumber(preview.augmented_count)} 张，超过上限 ${formatNumber(MAX_AUGMENTED_IMAGES)} 张，请减少份数或方法`
    )
  }
  for (const source of preview.sources) {
    if (source.selected_count > 0 && source.image_count === 0) {
      warn(
        `source:${source.dataset_id}`,
        `数据集“${source.dataset_name}”选中的 ${formatNumber(source.selected_count)} 张图片都不会纳入，请检查它参与训练的图片与过滤设置`
      )
    }
  }
  if (preview.skipped.unlisted > 0) {
    warn(
      "unlisted",
      `${formatNumber(preview.skipped.unlisted)} 张图片含有不在类别列表中的标签，不会纳入`
    )
  }
  if (preview.image_count > 0) {
    for (const item of classSplitWarnings(preview.labels, testPercent)) {
      warn(`class:${item.split}:${item.name}`, item.text)
    }
  }
  return warnings
}

/** 服务端会拒绝创建的问题（第一个），没有时为 null。 */
export function blockingWarning(warnings: readonly PreviewWarning[]) {
  return warnings.find((warning) => warning.tone === "error") ?? null
}

/** 创建失败的 409 是类别列表在预览之后被修改了。 */
export function isClassListConflict(message: string) {
  return message.includes("类别列表已经修改") || message.includes("还没有类别")
}

/**
 * 422 的错误属于哪个字段（按消息内容），用于显示在字段旁边。引号中的名称
 * （数据集、审图版本、标签）是用户起的，不参与判断：“产线A 副本”不是增强。
 */
export function fieldOfServerError(
  raw: string
): "note" | "sources" | "ratio" | "seed" | "augment" | "labels" | null {
  const message = raw.replace(/“[^”]*”/g, "“”")
  if (message.includes("备注")) {
    return "note"
  }
  if (message.includes("参与训练的图片")) {
    return "sources"
  }
  if (message.includes("增强") || message.includes("副本")) {
    return "augment"
  }
  if (message.includes("随机种子") || message.includes("seed")) {
    return "seed"
  }
  if (message.includes("比例") || message.includes("划分")) {
    return "ratio"
  }
  if (message.includes("忽略的标签")) {
    return "labels"
  }
  if (message.includes("数据集") || message.includes("审图版本")) {
    return "sources"
  }
  return null
}
