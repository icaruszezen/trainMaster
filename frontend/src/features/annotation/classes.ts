/**
 * 类别名称的校验、配色、20 键位快捷键分配与别名感知筛选（标注时的类别选择与
 * 项目的类别列表共用）。校验规则与后端一致：名称去掉首尾空白后非空、不超过 255
 * 个字符、不含控制字符、不重复；颜色优先级为：项目自定义覆盖色 > 标签体系配色 >
 * 按名称自动配色。服务端的校验仍是最终结果。
 */
import type { DatasetLabel } from "@/features/datasets/api"
import { CLASS_NAME_MAX_LENGTH } from "@/features/datasets/class-list"
import { labelColor } from "@/features/datasets/label-colors"
import { characterCount } from "@/features/datasets/naming"
import type { ProjectClass } from "@/features/projects/api"

// eslint-disable-next-line no-control-regex -- 控制字符正是要拒绝的内容
const CONTROL_CHARS = /[\u0000-\u001f\u007f-\u009f]/
const HEX_COLOR = /^#[0-9a-f]{6}$/i

const AUTO_HOTKEY_SLOTS = [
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
] as const

const ALL_HOTKEY_SET = new Set<string>([
  ...AUTO_HOTKEY_SLOTS,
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
])

/** 校验类别名称（已去掉首尾空白）；`others` 是其它类别的名称。 */
export function classNameError(
  name: string,
  others: readonly string[]
): string | null {
  if (name === "") {
    return "请输入类别名称"
  }
  if (characterCount(name) > CLASS_NAME_MAX_LENGTH) {
    return `类别名称不能超过 ${CLASS_NAME_MAX_LENGTH} 个字符`
  }
  if (CONTROL_CHARS.test(name)) {
    return "类别名称不能包含换行、制表符等控制字符"
  }
  if (others.includes(name)) {
    return `类别“${name}”已存在`
  }
  return null
}

export function isHexColor(value: string) {
  return HEX_COLOR.test(value)
}

/**
 * 类别的显示颜色：优先使用项目覆盖色，其次使用关联标签体系的颜色，
 * 均未设置时按名称自动配色（与数据集页面一致）。
 */
export function classColor(
  cls: Pick<ProjectClass, "name" | "color" | "taxonomy_color">
) {
  if (cls.color && isHexColor(cls.color)) {
    return cls.color.toLowerCase()
  }
  if (cls.taxonomy_color && isHexColor(cls.taxonomy_color)) {
    return cls.taxonomy_color.toLowerCase()
  }
  return labelColor(cls.name)
}

/**
 * 类别名称 → 颜色。不在列表中的类别（如其它工具标注的）按名称自动配色。
 */
export function colorResolver(classes: readonly ProjectClass[]) {
  const colors = new Map(classes.map((cls) => [cls.name, classColor(cls)]))
  return (name: string) => colors.get(name) ?? labelColor(name)
}

/** 按输入筛选类别（不区分大小写的包含匹配），完全相同的排在最前。 */
export function filterClasses<
  T extends { name: string; displayName?: string; aliases?: readonly string[] },
>(classes: readonly T[], query: string): T[] {
  const q = query.trim().toLowerCase()
  if (q === "") {
    return [...classes]
  }
  const exactName: T[] = []
  const exactOther: T[] = []
  const partial: T[] = []
  for (const cls of classes) {
    const nameLower = cls.name.toLowerCase()
    const displayLower = cls.displayName?.toLowerCase() ?? ""
    const aliasesLower = (cls.aliases ?? []).map((a) => a.toLowerCase())
    if (nameLower === q) {
      exactName.push(cls)
    } else if (displayLower === q || aliasesLower.includes(q)) {
      exactOther.push(cls)
    } else if (
      nameLower.includes(q) ||
      displayLower.includes(q) ||
      aliasesLower.some((a) => a.includes(q))
    ) {
      partial.push(cls)
    }
  }
  return [...exactName, ...exactOther, ...partial]
}

/**
 * 标注时可选的一个类别。`source` 为 `project`：在数据集所属项目的类别列表
 * （或独立数据集工作台选用的标签体系）中；`dataset`：只是数据集中已有（或这次
 * 标注中用过）的标签。`hotkey` 为分配后的有效快捷键（1–9、0 或 Shift+1–9、0）。
 */
export type ClassOption = {
  name: string
  color: string
  source: "project" | "dataset"
  hotkey: string | null
  displayName?: string
  aliases?: string[]
  groupPath?: string[]
  description?: string
  distinguishingTips?: string
  archived?: boolean
}

/** 返回命中的具体别名（仅当输入未命中规范名、而是通过别名命中时返回），用于 UI 提示。 */
export function matchedAliasOf(
  option: Pick<ClassOption, "name" | "aliases">,
  query: string
): string | null {
  const q = query.trim().toLowerCase()
  if (q === "" || !option.aliases || option.aliases.length === 0) {
    return null
  }
  if (option.name.toLowerCase().includes(q)) {
    return null
  }
  const exact = option.aliases.find((a) => a.toLowerCase() === q)
  if (exact) return exact
  return option.aliases.find((a) => a.toLowerCase().includes(q)) ?? null
}

/** 按快捷键查找对应的候选类别（支持 1–9、0 与 Shift+1–9、Shift+0）。 */
export function optionByHotkey(
  options: readonly ClassOption[],
  hotkey: string
): ClassOption | undefined {
  return options.find((o) => o.hotkey === hotkey)
}

/**
 * 标注时的候选类别，类别选择框、类别快捷键、框的类别下拉框都按这个顺序：
 *
 * 1. `projectClasses`：数据集所属项目的类别列表（或独立数据集选用的标签体系），按顺序；
 * 2. `shown`：这次标注中已经给出过的其它候选，按当时的顺序；
 * 3. `datasetLabels`：数据集中已有、但不在类别列表中的标签，按目标数降序、名称升序；
 * 4. `extraNames`：标签统计里还没有的名称（如这次标注中新输入的、本图上的）。
 *
 * 快捷键分配规则：
 * - 第一轮：标签体系中显式配置的合法快捷键（1–9、0、Shift+1–0）优先占用对应键位（先出现者胜出，已停用类别不占用）；
 * - 第二轮：其余未显式绑定且未停用的候选按顺序自动补齐剩余未占用的数字键 1–9、0，完全兼容原有习惯。
 */
export function buildClassOptions({
  projectClasses,
  datasetLabels,
  extraNames = [],
  shown = [],
  strictMode = false,
}: {
  projectClasses: readonly ProjectClass[]
  datasetLabels: readonly Pick<DatasetLabel, "name" | "object_count">[]
  extraNames?: readonly string[]
  shown?: readonly string[]
  strictMode?: boolean
}): ClassOption[] {
  const options: ClassOption[] = []
  const seen = new Set<string>()
  const add = (
    name: string,
    color: string,
    source: ClassOption["source"],
    extra?: Omit<ClassOption, "name" | "color" | "source" | "hotkey"> & {
      explicitHotkey?: string
    }
  ) => {
    if (name !== "" && !seen.has(name)) {
      seen.add(name)
      const explicit =
        !extra?.archived &&
        extra?.explicitHotkey &&
        ALL_HOTKEY_SET.has(extra.explicitHotkey)
          ? extra.explicitHotkey
          : null
      options.push({
        name,
        color,
        source,
        hotkey: explicit,
        displayName: extra?.displayName || undefined,
        aliases:
          extra?.aliases && extra.aliases.length > 0
            ? [...extra.aliases]
            : undefined,
        groupPath:
          extra?.groupPath && extra.groupPath.length > 0
            ? [...extra.groupPath]
            : undefined,
        description: extra?.description || undefined,
        distinguishingTips: extra?.distinguishingTips || undefined,
        archived: extra?.archived || undefined,
      })
    }
  }
  for (const cls of projectClasses) {
    add(cls.name, classColor(cls), "project", {
      explicitHotkey: cls.hotkey,
      displayName: cls.display_name,
      aliases: cls.aliases,
      groupPath: cls.group_path,
      description: cls.description,
      distinguishingTips: cls.distinguishing_tips,
      archived: cls.archived,
    })
  }
  if (!strictMode || projectClasses.length === 0) {
    // 已知规范类别的别名不再作为独立的“数据集野标签”出现，避免抢占快捷键或在检索时排在规范类别前面。
    const projectAliasesLower = new Set<string>()
    for (const cls of projectClasses) {
      for (const alias of cls.aliases ?? []) {
        const lower = alias.trim().toLowerCase()
        if (lower !== "" && !seen.has(alias)) {
          projectAliasesLower.add(lower)
        }
      }
    }
    const labels = [...datasetLabels]
      .sort(
        (a, b) =>
          b.object_count - a.object_count ||
          (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)
      )
      .map((label) => label.name)
    for (const name of [...shown, ...labels, ...extraNames]) {
      if (projectAliasesLower.has(name.toLowerCase())) {
        continue
      }
      add(name, labelColor(name), "dataset")
    }
  }

  // 第一轮：去重显式快捷键（先出现者胜出）。
  const taken = new Set<string>()
  for (const opt of options) {
    if (opt.hotkey) {
      if (taken.has(opt.hotkey)) {
        opt.hotkey = null
      } else {
        taken.add(opt.hotkey)
      }
    }
  }
  // 第二轮：未显式绑定且未停用的候选按顺序自动补齐剩余的数字键 1–9、0。
  let autoCursor = 0
  for (const opt of options) {
    if (opt.hotkey !== null || opt.archived) {
      continue
    }
    while (
      autoCursor < AUTO_HOTKEY_SLOTS.length &&
      taken.has(AUTO_HOTKEY_SLOTS[autoCursor])
    ) {
      autoCursor += 1
    }
    if (autoCursor >= AUTO_HOTKEY_SLOTS.length) {
      break
    }
    const slot = AUTO_HOTKEY_SLOTS[autoCursor]
    opt.hotkey = slot
    taken.add(slot)
    autoCursor += 1
  }

  return options
}

/** 候选中不在类别列表里的名称（按顺序），作为下一次的 `shown` 传给 {@link buildClassOptions}。 */
export function unlistedNames(options: readonly ClassOption[]) {
  return options
    .filter((option) => option.source === "dataset")
    .map((option) => option.name)
}
