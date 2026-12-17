import { describe, expect, it } from "vitest"

import {
  buildClassOptions,
  classColor,
  classNameError,
  colorResolver,
  filterClasses,
  matchedAliasOf,
  optionByHotkey,
  unlistedNames,
} from "@/features/annotation/classes"
import { labelColor } from "@/features/datasets/label-colors"

const classes = [
  { name: "划痕", color: "#ef4444" },
  { name: "dent", color: "" },
]

describe("classNameError", () => {
  it("accepts valid names and rejects the rest", () => {
    expect(classNameError("凹坑", ["dent"])).toBeNull()
    expect(classNameError("", [])).toBe("请输入类别名称")
    expect(classNameError("a\tb", [])).toContain("控制字符")
    expect(classNameError("x".repeat(256), [])).toContain("255")
    expect(classNameError("dent", ["dent"])).toBe("类别“dent”已存在")
    // Names are case-sensitive, like the labels in VOC files.
    expect(classNameError("Dent", ["dent"])).toBeNull()
  })
})

describe("colors", () => {
  it("uses project color > taxonomy color > auto hash color", () => {
    expect(classColor({ name: "x", color: "#ABCDEF" })).toBe("#abcdef")
    expect(
      classColor({ name: "x", color: "#112233", taxonomy_color: "#445566" })
    ).toBe("#112233")
    expect(
      classColor({ name: "x", color: "", taxonomy_color: "#445566" })
    ).toBe("#445566")
    expect(classColor({ name: "x", color: "" })).toBe(labelColor("x"))
    expect(classColor({ name: "x", color: "red" })).toBe(labelColor("x"))
    const color = colorResolver(classes)
    expect(color("划痕")).toBe("#ef4444")
    expect(color("other")).toBe(labelColor("other"))
  })
})

describe("filterClasses", () => {
  it("matches case-insensitively, exact matches first", () => {
    const items = [{ name: "dent-big" }, { name: "Dent" }, { name: "scratch" }]
    expect(filterClasses(items, " dent ").map((c) => c.name)).toEqual([
      "Dent",
      "dent-big",
    ])
    expect(filterClasses(items, "")).toEqual(items)
    expect(filterClasses(items, "x")).toEqual([])
  })

  it("matches displayName and aliases case-insensitively", () => {
    const items = [
      { name: "KeShang", displayName: "磕伤", aliases: ["撞伤", "KS"] },
      { name: "Zang", displayName: "脏污", aliases: ["污渍"] },
    ]
    expect(filterClasses(items, "ks").map((c) => c.name)).toEqual(["KeShang"])
    expect(filterClasses(items, "污渍").map((c) => c.name)).toEqual(["Zang"])
    expect(matchedAliasOf(items[0], "撞伤")).toBe("撞伤")
    expect(matchedAliasOf(items[0], "KeShang")).toBeNull()
  })
})

describe("buildClassOptions", () => {
  const label = (name: string, object_count: number) => ({
    name,
    object_count,
  })

  it("puts the project classes first, then the labels by count, then the extra names", () => {
    const options = buildClassOptions({
      projectClasses: classes,
      datasetLabels: [
        label("hole", 3),
        label("dent", 50), // 在类别列表中：保持列表中的位置
        label("Crack", 7),
        label("burr", 7),
        label("划痕", 1),
      ],
      extraNames: ["新类别", "hole", "凹坑", "新类别"],
    })
    expect(options.map((option) => [option.name, option.source])).toEqual([
      ["划痕", "project"],
      ["dent", "project"],
      ["Crack", "dataset"], // 目标数相同时按名称（码点：大写字母在前）
      ["burr", "dataset"],
      ["hole", "dataset"],
      ["新类别", "dataset"],
      ["凹坑", "dataset"],
    ])
  })

  it("colors the project classes by the list, the rest by name", () => {
    const options = buildClassOptions({
      projectClasses: classes,
      datasetLabels: [label("hole", 1)],
      extraNames: ["凹坑"],
    })
    const color = colorResolver(classes)
    for (const option of options) {
      expect(option.color).toBe(color(option.name))
    }
    expect(options[0].color).toBe("#ef4444")
    expect(options[1].color).toBe(labelColor("dent"))
  })

  it("works with nothing loaded yet and skips empty names", () => {
    expect(
      buildClassOptions({ projectClasses: [], datasetLabels: [] })
    ).toEqual([])
    expect(
      buildClassOptions({
        projectClasses: [],
        datasetLabels: [label("", 2)],
        extraNames: ["", "dent"],
      }).map((option) => option.name)
    ).toEqual(["dent"])
  })

  it("keeps the order of the candidates shown before", () => {
    const first = buildClassOptions({
      projectClasses: [{ name: "划痕", color: "" }],
      datasetLabels: [label("hole", 2), label("burr", 1)],
    })
    expect(first.map((option) => option.name)).toEqual(["划痕", "hole", "burr"])
    // 保存后 burr 的目标数超过了 hole，又多了 dent，hole 不再有目标；有人把
    // burr 加入了类别列表。
    const next = buildClassOptions({
      projectClasses: [
        { name: "划痕", color: "" },
        { name: "burr", color: "" },
      ],
      datasetLabels: [label("burr", 5), label("dent", 1)],
      extraNames: ["新类别"],
      shown: [...unlistedNames(first), "凹坑"],
    })
    expect(next.map((option) => [option.name, option.source])).toEqual([
      ["划痕", "project"],
      ["burr", "project"],
      ["hole", "dataset"],
      ["凹坑", "dataset"],
      ["dent", "dataset"],
      ["新类别", "dataset"],
    ])
    expect(unlistedNames(next)).toEqual(["hole", "凹坑", "dent", "新类别"])
  })

  it("does not reorder its inputs", () => {
    const labels = [label("a", 1), label("b", 2)]
    buildClassOptions({ projectClasses: [], datasetLabels: labels })
    expect(labels.map((l) => l.name)).toEqual(["a", "b"])
  })

  it("allocates explicit taxonomy hotkeys first and auto-fills remaining 1-9/0 slots", () => {
    const options = buildClassOptions({
      projectClasses: [
        { name: "A", color: "" },
        { name: "B", color: "", hotkey: "1" },
        { name: "C", color: "", hotkey: "Shift+2" },
        { name: "D", color: "", archived: true, hotkey: "3" },
        { name: "E", color: "" },
      ],
      datasetLabels: [],
    })
    expect(options.map((o) => [o.name, o.hotkey])).toEqual([
      ["A", "2"], // 1 was claimed by explicit B
      ["B", "1"],
      ["C", "Shift+2"],
      ["D", null], // archived does not claim a hotkey
      ["E", "3"],
    ])
    expect(optionByHotkey(options, "Shift+2")?.name).toBe("C")
    expect(optionByHotkey(options, "1")?.name).toBe("B")
  })

  it("excludes dataset labels matching project class aliases so aliases normalize to canonical names", () => {
    const options = buildClassOptions({
      projectClasses: [
        { name: "KeShang", color: "", aliases: ["磕伤", "KS"] },
        { name: "Zang", color: "" },
      ],
      datasetLabels: [label("磕伤", 50), label("ks", 10), label("WildLabel", 3)],
      shown: ["磕伤"],
      extraNames: ["KS"],
    })
    expect(options.map((o) => [o.name, o.source, o.hotkey])).toEqual([
      ["KeShang", "project", "1"],
      ["Zang", "project", "2"],
      ["WildLabel", "dataset", "3"],
    ])
    // Searching by alias resolves directly to KeShang first.
    expect(filterClasses(options, "磕伤").map((o) => o.name)).toEqual([
      "KeShang",
    ])
  })

  it("omits unlisted dataset labels when strictMode is enabled with project classes", () => {
    const strict = buildClassOptions({
      projectClasses: [{ name: "KeShang", color: "" }],
      datasetLabels: [label("WildLabel", 10)],
      shown: ["OldShown"],
      extraNames: ["TypedExtra"],
      strictMode: true,
    })
    expect(strict.map((o) => o.name)).toEqual(["KeShang"])

    // When no project classes exist, strictMode does not hide existing dataset labels.
    const emptyProj = buildClassOptions({
      projectClasses: [],
      datasetLabels: [label("WildLabel", 10)],
      strictMode: true,
    })
    expect(emptyProj.map((o) => o.name)).toEqual(["WildLabel"])
  })
})
