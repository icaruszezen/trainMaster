/**
 * 在线推理测试纯函数工具：类别调色板、实时阈值过滤、批量统计、
 * Canvas 标注图渲染与零依赖浏览器端 ZIP / JSON / CSV 导出。
 */
import type {
  Classification,
  Detection,
  PredictResponse,
} from "@/features/inference/api"

export const CLASS_PALETTE = [
  "#10b981", // emerald
  "#3b82f6", // blue
  "#f59e0b", // amber
  "#ef4444", // red
  "#8b5cf6", // violet
  "#06b6d4", // cyan
  "#ec4899", // pink
  "#84cc16", // lime
  "#f97316", // orange
  "#14b8a6", // teal
  "#6366f1", // indigo
  "#eab308", // yellow
] as const

/** COCO 17 关键点骨架连接（0-indexed）。 */
export const COCO_SKELETON: readonly [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]

export function colorForClass(classId: number, label = ""): string {
  if (Number.isInteger(classId) && classId >= 0) {
    return CLASS_PALETTE[classId % CLASS_PALETTE.length]
  }
  let hash = 0
  for (let i = 0; i < label.length; i++) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0
  }
  return CLASS_PALETTE[Math.abs(hash) % CLASS_PALETTE.length]
}

export type FilteredInference = {
  /** 经过置信度与 maxDet 过滤、尚未按类别隐藏的检出列表（用于类别计数器）。 */
  thresholdDetections: Detection[]
  /** 最终可见检出列表（再叠加类别开关）。 */
  visibleDetections: Detection[]
  /** 分类任务按阈值可见的 Top-K 列表（classify 默认不过滤 conf，返回全量 Top-K）。 */
  classifications: Classification[]
  /** 阈值内各类别的检出数量（key 为类别名称）。 */
  classCounts: Map<string, number>
}

export function filterInferenceResult(
  result: PredictResponse | null,
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>
): FilteredInference {
  const classCounts = new Map<string, number>()
  if (!result) {
    return {
      thresholdDetections: [],
      visibleDetections: [],
      classifications: [],
      classCounts,
    }
  }
  const thresholdDetections: Detection[] = []
  for (const det of result.detections) {
    if (det.confidence < conf) continue
    thresholdDetections.push(det)
    if (thresholdDetections.length >= maxDet) break
  }
  const visibleDetections: Detection[] = []
  for (const det of thresholdDetections) {
    classCounts.set(det.label, (classCounts.get(det.label) ?? 0) + 1)
    if (!hiddenClasses.has(det.label)) {
      visibleDetections.push(det)
    }
  }
  return {
    thresholdDetections,
    visibleDetections,
    classifications: result.classifications ?? [],
    classCounts,
  }
}

export type TestImageStatus = "queued" | "running" | "done" | "error"

export type TestImageItem = {
  id: string
  file: File
  name: string
  size: number
  previewUrl: string
  status: TestImageStatus
  result: PredictResponse | null
  error: string | null
  /** 该结果所使用的参数指纹，用于判断是否与当前参数不一致。 */
  paramSignature: string | null
}

export type BatchSummary = {
  total: number
  done: number
  pending: number
  failed: number
  detectedCount: number
  cleanCount: number
  totalBoxes: number
  avgInferenceMs: number | null
  classCounts: { label: string; classId: number; count: number }[]
}

export function itemHasDetections(
  item: TestImageItem,
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>
): boolean {
  if (!item.result) return false
  if (item.result.task === "classify") {
    return item.result.classifications.length > 0
  }
  return (
    filterInferenceResult(item.result, conf, maxDet, hiddenClasses)
      .visibleDetections.length > 0
  )
}

export function computeBatchSummary(
  items: readonly TestImageItem[],
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>
): BatchSummary {
  let done = 0
  let pending = 0
  let failed = 0
  let detectedCount = 0
  let cleanCount = 0
  let totalBoxes = 0
  let infMsSum = 0
  let infMsCount = 0
  const classAgg = new Map<string, { classId: number; count: number }>()

  for (const item of items) {
    if (item.status === "queued" || item.status === "running") {
      pending++
      continue
    }
    if (item.status === "error") {
      failed++
      continue
    }
    if (item.status === "done" && item.result) {
      done++
      if (item.result.speed.inference_ms > 0) {
        infMsSum += item.result.speed.inference_ms
        infMsCount++
      }
      if (item.result.task === "classify") {
        const top = item.result.classifications[0]
        if (top) {
          detectedCount++
          const prev = classAgg.get(top.label)
          classAgg.set(top.label, {
            classId: top.class_id,
            count: (prev?.count ?? 0) + 1,
          })
        } else {
          cleanCount++
        }
      } else {
        const f = filterInferenceResult(item.result, conf, maxDet, hiddenClasses)
        const n = f.visibleDetections.length
        totalBoxes += n
        if (n > 0) {
          detectedCount++
          for (const d of f.visibleDetections) {
            const prev = classAgg.get(d.label)
            classAgg.set(d.label, {
              classId: d.class_id,
              count: (prev?.count ?? 0) + 1,
            })
          }
        } else {
          cleanCount++
        }
      }
    }
  }

  const classCounts = Array.from(classAgg.entries())
    .map(([label, v]) => ({ label, classId: v.classId, count: v.count }))
    .sort((a, b) => b.count - a.count || a.classId - b.classId)

  return {
    total: items.length,
    done,
    pending,
    failed,
    detectedCount,
    cleanCount,
    totalBoxes,
    avgInferenceMs: infMsCount > 0 ? infMsSum / infMsCount : null,
    classCounts,
  }
}

/**
 * 计算标签徽章的锚点坐标：OBB 旋转框取最上方顶点（y 最小、x 次之），普通框取左上角。
 */
export function getDetectionLabelAnchor(det: Detection): [number, number] {
  if (det.obb && det.obb.length === 4) {
    let top = det.obb[0]
    for (let i = 1; i < det.obb.length; i++) {
      const pt = det.obb[i]
      if (pt[1] < top[1] || (pt[1] === top[1] && pt[0] < top[0])) {
        top = pt
      }
    }
    return [top[0], top[1]]
  }
  return [det.bbox[0], det.bbox[1]]
}

/**
 * 估算 SVG 标签徽章宽度，兼容中英文混排避免 CJK 字符溢出背景框。
 */
export function estimateSvgLabelWidth(text: string, fontSize: number): number {
  let units = 0
  for (let i = 0; i < text.length; i++) {
    units += text.charCodeAt(i) <= 0x7f ? 0.62 : 1.05
  }
  return Math.max(fontSize * 3.5, units * fontSize + fontSize * 0.75)
}

export type OverlayVisibility = {
  showBoxes: boolean
  showLabels: boolean
  showShapes: boolean
}

/**
 * 将图片与当前阈值/图层设置下的推理结果渲染到离屏 Canvas 并导出 PNG Blob。
 */
export async function renderAnnotatedPngBlob(
  imageUrl: string,
  result: PredictResponse,
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>,
  visibility: OverlayVisibility
): Promise<Blob> {
  const img = await loadHtmlImage(imageUrl)
  const width = result.width > 0 ? result.width : img.naturalWidth
  const height = result.height > 0 ? result.height : img.naturalHeight

  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext("2d")
  if (!ctx) {
    throw new Error("浏览器无法创建 Canvas 渲染上下文")
  }
  ctx.drawImage(img, 0, 0, width, height)

  const filtered = filterInferenceResult(result, conf, maxDet, hiddenClasses)
  const scaleBase = Math.max(width, height)
  const strokeWidth = Math.max(2, Math.round(scaleBase / 320))
  const fontSize = Math.max(13, Math.round(scaleBase / 54))
  ctx.font = `600 ${fontSize}px ui-sans-serif, system-ui, -apple-system, sans-serif`
  ctx.textBaseline = "top"

  if (result.task === "classify") {
    const top = filtered.classifications.slice(0, 3)
    if (visibility.showLabels && top.length > 0) {
      const pad = Math.round(fontSize * 0.65)
      const lineH = Math.round(fontSize * 1.4)
      const lines = top.map(
        (c, i) => `#${i + 1} ${c.label}  ${(c.confidence * 100).toFixed(1)}%`
      )
      const boxW =
        Math.max(...lines.map((t) => ctx.measureText(t).width)) + pad * 2
      const boxH = lines.length * lineH + pad * 2 - Math.round(fontSize * 0.2)
      ctx.fillStyle = "rgba(15, 23, 42, 0.82)"
      ctx.fillRect(pad, pad, boxW, boxH)
      lines.forEach((text, i) => {
        ctx.fillStyle = i === 0 ? "#34d399" : "#f8fafc"
        ctx.fillText(text, pad * 2, pad * 1.8 + i * lineH)
      })
    }
  } else {
    for (const det of filtered.visibleDetections) {
      const color = colorForClass(det.class_id, det.label)

      // 1. Segment polygons
      if (visibility.showShapes && det.polygons && det.polygons.length > 0) {
        ctx.save()
        for (const poly of det.polygons) {
          if (poly.length < 3) continue
          ctx.beginPath()
          ctx.moveTo(poly[0][0], poly[0][1])
          for (let i = 1; i < poly.length; i++) {
            ctx.lineTo(poly[i][0], poly[i][1])
          }
          ctx.closePath()
          ctx.fillStyle = hexToRgba(color, 0.28)
          ctx.fill()
          ctx.strokeStyle = color
          ctx.lineWidth = Math.max(1.5, strokeWidth * 0.75)
          ctx.stroke()
        }
        ctx.restore()
      }

      // 2. OBB rotated box or standard bbox
      if (visibility.showBoxes) {
        ctx.save()
        ctx.strokeStyle = color
        ctx.lineWidth = strokeWidth
        if (det.obb && det.obb.length === 4) {
          ctx.beginPath()
          ctx.moveTo(det.obb[0][0], det.obb[0][1])
          for (let i = 1; i < 4; i++) {
            ctx.lineTo(det.obb[i][0], det.obb[i][1])
          }
          ctx.closePath()
          ctx.fillStyle = hexToRgba(color, 0.14)
          ctx.fill()
          ctx.stroke()
        } else {
          const [x1, y1, x2, y2] = det.bbox
          ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1))
        }
        ctx.restore()
      }

      // 3. Pose keypoints & skeleton
      if (visibility.showShapes && det.keypoints && det.keypoints.length > 0) {
        ctx.save()
        if (det.keypoints.length === 17) {
          ctx.strokeStyle = color
          ctx.lineWidth = Math.max(1.5, strokeWidth * 0.75)
          for (const [a, b] of COCO_SKELETON) {
            const pa = det.keypoints[a]
            const pb = det.keypoints[b]
            if (pa && pb && pa[2] >= 0.3 && pb[2] >= 0.3) {
              ctx.beginPath()
              ctx.moveTo(pa[0], pa[1])
              ctx.lineTo(pb[0], pb[1])
              ctx.stroke()
            }
          }
        }
        const radius = Math.max(3, strokeWidth * 1.4)
        for (const [kx, ky, kc] of det.keypoints) {
          if (kc < 0.3) continue
          ctx.beginPath()
          ctx.arc(kx, ky, radius, 0, Math.PI * 2)
          ctx.fillStyle = color
          ctx.fill()
          ctx.strokeStyle = "#ffffff"
          ctx.lineWidth = 1.5
          ctx.stroke()
        }
        ctx.restore()
      }

      // 4. Label tag
      if (visibility.showLabels) {
        const text = `${det.label} ${(det.confidence * 100).toFixed(1)}%`
        const padX = Math.round(fontSize * 0.42)
        const padY = Math.round(fontSize * 0.22)
        const textW = ctx.measureText(text).width
        const tagW = textW + padX * 2
        const tagH = fontSize + padY * 2
        const [anchorX, anchorY] = getDetectionLabelAnchor(det)
        const x = Math.max(0, Math.min(width - tagW, anchorX))
        const y = anchorY >= tagH + 2 ? anchorY - tagH : anchorY + 2
        ctx.fillStyle = color
        ctx.fillRect(x, y, tagW, tagH)
        ctx.fillStyle = "#ffffff"
        ctx.fillText(text, x + padX, y + padY)
      }
    }
  }

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("导出 PNG 失败"))
        return
      }
      resolve(blob)
    }, "image/png")
  })
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = "anonymous"
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error("加载图片失败"))
    img.src = src
  })
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "")
  const r = Number.parseInt(clean.slice(0, 2), 16)
  const g = Number.parseInt(clean.slice(2, 4), 16)
  const b = Number.parseInt(clean.slice(4, 6), 16)
  if ([r, g, b].some(Number.isNaN)) {
    return `rgba(16, 185, 129, ${alpha})`
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

export function buildExportRecord(
  item: TestImageItem,
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>
) {
  const r = item.result
  if (item.status !== "done" || !r) {
    return {
      file_name: item.name,
      status: item.status,
      error: item.error,
    }
  }
  const f = filterInferenceResult(r, conf, maxDet, hiddenClasses)
  return {
    file_name: item.name,
    model_id: r.model_id,
    task: r.task,
    node_name: r.node_name,
    device: r.device,
    imgsz: r.imgsz,
    conf_threshold: conf,
    iou_threshold: r.iou,
    max_det: maxDet,
    width: r.width,
    height: r.height,
    speed: r.speed,
    detection_count: f.visibleDetections.length,
    detections: f.visibleDetections,
    classifications: f.classifications,
  }
}

export function buildBatchCsv(
  items: readonly TestImageItem[],
  conf: number,
  maxDet: number,
  hiddenClasses: ReadonlySet<string>
): string {
  const header = [
    "file_name",
    "status",
    "task",
    "detection_count",
    "label",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "inference_ms",
    "total_ms",
    "device",
    "error",
  ]
  const rows: string[][] = [header]

  for (const item of items) {
    if (item.status !== "done" || !item.result) {
      rows.push([
        item.name,
        item.status,
        "",
        "0",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        item.error ?? "",
      ])
      continue
    }
    const r = item.result
    const f = filterInferenceResult(r, conf, maxDet, hiddenClasses)
    if (r.task === "classify") {
      const top = f.classifications[0]
      rows.push([
        item.name,
        "done",
        r.task,
        top ? "1" : "0",
        top?.label ?? "",
        top ? top.confidence.toFixed(4) : "",
        "",
        "",
        "",
        "",
        r.speed.inference_ms.toFixed(2),
        r.speed.total_ms.toFixed(2),
        r.device,
        "",
      ])
    } else if (f.visibleDetections.length === 0) {
      rows.push([
        item.name,
        "done",
        r.task,
        "0",
        "",
        "",
        "",
        "",
        "",
        "",
        r.speed.inference_ms.toFixed(2),
        r.speed.total_ms.toFixed(2),
        r.device,
        "",
      ])
    } else {
      for (const det of f.visibleDetections) {
        rows.push([
          item.name,
          "done",
          r.task,
          String(f.visibleDetections.length),
          det.label,
          det.confidence.toFixed(4),
          det.bbox[0].toFixed(2),
          det.bbox[1].toFixed(2),
          det.bbox[2].toFixed(2),
          det.bbox[3].toFixed(2),
          r.speed.inference_ms.toFixed(2),
          r.speed.total_ms.toFixed(2),
          r.device,
          "",
        ])
      }
    }
  }

  const escapeCsv = (cell: string) => {
    if (/[",\r\n]/.test(cell)) {
      return `"${cell.replaceAll('"', '""')}"`
    }
    return cell
  }

  // UTF-8 BOM ensures Excel on Windows displays Chinese class labels cleanly.
  return "\uFEFF" + rows.map((row) => row.map(escapeCsv).join(",")).join("\r\n")
}

// ---------------------------------------------------------------------------
// Zero-dependency ZIP (STORE mode, UTF-8 filenames, standard IEEE CRC-32)

const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let i = 0; i < 256; i++) {
    let c = i
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    }
    table[i] = c >>> 0
  }
  return table
})()

export function crc32(data: Uint8Array): number {
  let crc = 0xffffffff
  for (let i = 0; i < data.length; i++) {
    crc = CRC_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8)
  }
  return (crc ^ 0xffffffff) >>> 0
}

export type ZipEntryInput = {
  name: string
  data: Uint8Array
}

/**
 * 在浏览器端构建标准未压缩（STORE）ZIP 归档（支持 UTF-8 文件名），无需第三方依赖。
 */
export function buildStoredZip(entries: readonly ZipEntryInput[]): Uint8Array {
  const encoder = new TextEncoder()
  const now = new Date()
  const dosTime =
    ((now.getHours() & 0x1f) << 11) |
    ((now.getMinutes() & 0x3f) << 5) |
    ((now.getSeconds() >> 1) & 0x1f)
  const dosDate =
    (((Math.max(1980, now.getFullYear()) - 1980) & 0x7f) << 9) |
    (((now.getMonth() + 1) & 0x0f) << 5) |
    (now.getDate() & 0x1f)

  const localParts: Uint8Array[] = []
  const centralParts: Uint8Array[] = []
  let offset = 0

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name)
    const checksum = crc32(entry.data)
    const size = entry.data.length

    // Local file header (30 bytes + name)
    const lh = new Uint8Array(30 + nameBytes.length)
    const lv = new DataView(lh.buffer)
    lv.setUint32(0, 0x04034b50, true)
    lv.setUint16(4, 20, true) // version needed 2.0
    lv.setUint16(6, 0x0800, true) // UTF-8 filename flag
    lv.setUint16(8, 0, true) // method: STORE
    lv.setUint16(10, dosTime, true)
    lv.setUint16(12, dosDate, true)
    lv.setUint32(14, checksum, true)
    lv.setUint32(18, size, true)
    lv.setUint32(22, size, true)
    lv.setUint16(26, nameBytes.length, true)
    lv.setUint16(28, 0, true)
    lh.set(nameBytes, 30)

    localParts.push(lh, entry.data)

    // Central directory header (46 bytes + name)
    const ch = new Uint8Array(46 + nameBytes.length)
    const cv = new DataView(ch.buffer)
    cv.setUint32(0, 0x02014b50, true)
    cv.setUint16(4, 20, true)
    cv.setUint16(6, 20, true)
    cv.setUint16(8, 0x0800, true)
    cv.setUint16(10, 0, true)
    cv.setUint16(12, dosTime, true)
    cv.setUint16(14, dosDate, true)
    cv.setUint32(16, checksum, true)
    cv.setUint32(20, size, true)
    cv.setUint32(24, size, true)
    cv.setUint16(28, nameBytes.length, true)
    cv.setUint16(30, 0, true)
    cv.setUint16(32, 0, true)
    cv.setUint16(34, 0, true)
    cv.setUint16(36, 0, true)
    cv.setUint32(38, 0, true)
    cv.setUint32(42, offset, true)
    ch.set(nameBytes, 46)
    centralParts.push(ch)

    offset += lh.length + size
  }

  let centralSize = 0
  for (const part of centralParts) {
    centralSize += part.length
  }

  // End of central directory record (22 bytes)
  const eocd = new Uint8Array(22)
  const ev = new DataView(eocd.buffer)
  ev.setUint32(0, 0x06054b50, true)
  ev.setUint16(4, 0, true)
  ev.setUint16(6, 0, true)
  ev.setUint16(8, entries.length, true)
  ev.setUint16(10, entries.length, true)
  ev.setUint32(12, centralSize, true)
  ev.setUint32(16, offset, true)
  ev.setUint16(20, 0, true)

  const totalSize = offset + centralSize + eocd.length
  const out = new Uint8Array(totalSize)
  let pos = 0
  for (const part of localParts) {
    out.set(part, pos)
    pos += part.length
  }
  for (const part of centralParts) {
    out.set(part, pos)
    pos += part.length
  }
  out.set(eocd, pos)
  return out
}

export function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  link.style.display = "none"
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function stripExtension(filename: string): string {
  const idx = filename.lastIndexOf(".")
  return idx > 0 ? filename.slice(0, idx) : filename
}
