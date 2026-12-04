import type {
  CoordTransform,
  InvokeResult,
  PrelabelBox,
} from "@/features/prelabel/api"

type Matrix3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
]

/** Reports whether a CoordTransform is absent or equivalent to identity. */
export function isIdentityCoordTransform(
  tf?: CoordTransform | null
): boolean {
  if (!tf || !Array.isArray(tf.matrix) || tf.matrix.length !== 3) return true
  const scale = tf.matrix[2]?.[2]
  if (typeof scale !== "number" || !Number.isFinite(scale) || Math.abs(scale) < 1e-12) {
    return false
  }
  const id: Matrix3x3 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const v = tf.matrix[r]?.[c]
      if (typeof v !== "number" || !Number.isFinite(v)) return false
      if (Math.abs(v / scale - id[r][c]) > 1e-9) return false
    }
  }
  if (
    tf.src_size &&
    tf.dst_size &&
    tf.src_size[0] > 0 &&
    tf.dst_size[0] > 0 &&
    (tf.src_size[0] !== tf.dst_size[0] || tf.src_size[1] !== tf.dst_size[1])
  ) {
    return false
  }
  return true
}

/** Computes the exact inverse of a 3x3 matrix, or null if singular. */
export function invertMatrix3x3(m: Matrix3x3): Matrix3x3 | null {
  const [[a, b, c], [d, e, f], [g, h, i]] = m
  const c00 = e * i - f * h
  const c01 = -(d * i - f * g)
  const c02 = d * h - e * g
  const c10 = -(b * i - c * h)
  const c11 = a * i - c * g
  const c12 = -(a * h - b * g)
  const c20 = b * f - c * e
  const c21 = -(a * f - c * d)
  const c22 = a * e - b * d
  const det = a * c00 + b * c01 + c * c02
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null
  const invDet = 1 / det
  return [
    [c00 * invDet, c10 * invDet, c20 * invDet],
    [c01 * invDet, c11 * invDet, c21 * invDet],
    [c02 * invDet, c12 * invDet, c22 * invDet],
  ]
}

function applyHomographyPoint(
  m: Matrix3x3,
  x: number,
  y: number
): [number, number] | null {
  const w = m[2][0] * x + m[2][1] * y + m[2][2]
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) return null
  const nx = (m[0][0] * x + m[0][1] * y + m[0][2]) / w
  const ny = (m[1][0] * x + m[1][1] * y + m[1][2]) / w
  if (!Number.isFinite(nx) || !Number.isFinite(ny)) return null
  return [nx, ny]
}

/** Inverse-maps boxes from OpenCV output space back to original image coordinates. */
export function inverseMapBoxesWithTransform(
  boxes: readonly PrelabelBox[],
  tf?: CoordTransform | null
): PrelabelBox[] | null {
  if (!boxes.length || isIdentityCoordTransform(tf)) return [...boxes]
  const inv = invertMatrix3x3(tf!.matrix)
  if (!inv) return null
  const clampW = tf!.src_size?.[0] ?? 0
  const clampH = tf!.src_size?.[1] ?? 0

  const mapped: PrelabelBox[] = []
  for (const b of boxes) {
    const corners: [number, number][] = [
      [b.x1, b.y1],
      [b.x2, b.y1],
      [b.x2, b.y2],
      [b.x1, b.y2],
    ]
    let minX = Number.POSITIVE_INFINITY
    let minY = Number.POSITIVE_INFINITY
    let maxX = Number.NEGATIVE_INFINITY
    let maxY = Number.NEGATIVE_INFINITY
    let valid = true
    for (const [cx, cy] of corners) {
      const pt = applyHomographyPoint(inv, cx, cy)
      if (!pt) {
        valid = false
        break
      }
      if (pt[0] < minX) minX = pt[0]
      if (pt[0] > maxX) maxX = pt[0]
      if (pt[1] < minY) minY = pt[1]
      if (pt[1] > maxY) maxY = pt[1]
    }
    if (!valid) continue
    if (clampW > 0) {
      minX = Math.max(0, Math.min(clampW, minX))
      maxX = Math.max(0, Math.min(clampW, maxX))
    }
    if (clampH > 0) {
      minY = Math.max(0, Math.min(clampH, minY))
      maxY = Math.max(0, Math.min(clampH, maxY))
    }
    const x1 = Math.round(minX * 100) / 100
    const y1 = Math.round(minY * 100) / 100
    const x2 = Math.round(maxX * 100) / 100
    const y2 = Math.round(maxY * 100) / 100
    if (x2 > x1 && y2 > y1) {
      mapped.push({ ...b, x1, y1, x2, y2 })
    }
  }
  return mapped
}

/** Inverse-maps points from OpenCV output space back to original image coordinates. */
export function inverseMapPointsWithTransform(
  points: readonly [number, number][] | undefined,
  tf?: CoordTransform | null
): [number, number][] {
  if (!points?.length || isIdentityCoordTransform(tf)) return [...(points ?? [])]
  const inv = invertMatrix3x3(tf!.matrix)
  if (!inv) return []
  const clampW = tf!.src_size?.[0] ?? 0
  const clampH = tf!.src_size?.[1] ?? 0

  const mapped: [number, number][] = []
  for (const [px, py] of points) {
    const pt = applyHomographyPoint(inv, px, py)
    if (!pt) continue
    let [nx, ny] = pt
    if (clampW > 0) nx = Math.max(0, Math.min(clampW, nx))
    if (clampH > 0) ny = Math.max(0, Math.min(clampH, ny))
    mapped.push([Math.round(nx * 100) / 100, Math.round(ny * 100) / 100])
  }
  return mapped
}

export type OriginalSpaceProjection = {
  boxes: PrelabelBox[]
  points: [number, number][] | undefined
  maskOverlayCompatible: boolean
  heatmapCompatible: boolean
  inverseMapped: boolean
  unmappedGeometryWarning: boolean
}

/**
 * Projects a single-image invoke result onto the original input image frame so viewing "原图"
 * never draws transformed-frame ROI boxes, masks, or heatmaps in the wrong coordinate system.
 */
export function projectResultToOriginalSpace(
  result: InvokeResult | null | undefined,
  originalSize?: { width?: number | null; height?: number | null }
): OriginalSpaceProjection {
  if (!result) {
    return {
      boxes: [],
      points: undefined,
      maskOverlayCompatible: true,
      heatmapCompatible: true,
      inverseMapped: false,
      unmappedGeometryWarning: false,
    }
  }
  const tf = result.coord_transform
  if (tf && !isIdentityCoordTransform(tf)) {
    const mappedBoxes = inverseMapBoxesWithTransform(result.boxes ?? [], tf)
    const mappedPoints = result.points?.length
      ? inverseMapPointsWithTransform(result.points, tf)
      : undefined
    return {
      boxes: mappedBoxes ?? [],
      points: mappedPoints,
      maskOverlayCompatible: false,
      heatmapCompatible: false,
      inverseMapped: mappedBoxes !== null,
      unmappedGeometryWarning: mappedBoxes === null,
    }
  }

  // Output dimensions differ from original image without a coord_transform (e.g., manual crop/resize without tm_cv):
  // suppress mismatched overlays on the original image instead of misaligning them.
  const origW = originalSize?.width ?? 0
  const origH = originalSize?.height ?? 0
  const outW = result.width ?? 0
  const outH = result.height ?? 0
  const sizeMismatch =
    Boolean(result.output_image_b64) &&
    origW > 0 &&
    origH > 0 &&
    outW > 0 &&
    outH > 0 &&
    (origW !== outW || origH !== outH)
  if (sizeMismatch) {
    return {
      boxes: [],
      points: undefined,
      maskOverlayCompatible: false,
      heatmapCompatible: false,
      inverseMapped: false,
      unmappedGeometryWarning: true,
    }
  }

  return {
    boxes: result.boxes ?? [],
    points: result.points,
    maskOverlayCompatible: true,
    heatmapCompatible: true,
    inverseMapped: false,
    unmappedGeometryWarning: false,
  }
}
