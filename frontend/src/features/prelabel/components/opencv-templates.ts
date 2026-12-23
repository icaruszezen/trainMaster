export type OpenCVTemplateCategory =
  | "starter"
  | "preprocess"
  | "detect"
  | "postprocess"

export type OpenCVCodeTemplate = {
  key: string
  name: string
  category: OpenCVTemplateCategory
  badge: string
  description: string
  recommendedOutputs: string[]
  defaultUserParams: Record<string, unknown>
  code: string
}

export const OPENCV_TEMPLATE_CATEGORY_LABELS: Record<
  OpenCVTemplateCategory,
  string
> = {
  starter: "标准起点",
  preprocess: "图像前处理",
  detect: "传统视觉检出",
  postprocess: "框与掩码后处理",
}

export const DEFAULT_OPENCV_STARTER_CODE = `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """标准化 OpenCV 节点入口：
    inputs: image (BGR uint8), ok_reference, ok_samples, boxes, masks, heatmap, points, prompt
    params: 节点自定义参数字典 (user_params)
    ctx:    image_id, width, height, role, ok_paths, state
    """
    img = inputs["image"]
    # 示例：直接返回原图与上游检测框（可在上方一键切换内置 OpenCV 算法模板）
    return {
        "image": img,
        "boxes": inputs["boxes"],
        "scalars": {
            "mean_luma": round(float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))), 2),
        },
    }
`

export const OPENCV_CODE_TEMPLATES: OpenCVCodeTemplate[] = [
  {
    key: "passthrough",
    name: "标准模板（直通起点）",
    category: "starter",
    badge: "入门",
    description:
      "最小可运行标准模板，展示 inputs / params / ctx 契约与自定义标量输出。",
    recommendedOutputs: ["image", "boxes", "max_score", "box_count"],
    defaultUserParams: {},
    code: DEFAULT_OPENCV_STARTER_CODE,
  },
  {
    key: "denoise_clahe",
    name: "双边去噪 + LAB CLAHE 光照均衡",
    category: "preprocess",
    badge: "前处理",
    description:
      "保边去噪并对亮度通道执行 CLAHE 局部对比度增强，适合反光/弱对比度表面送入下游 DINOv2 / Anomalib / SAM 前的预处理。",
    recommendedOutputs: ["image", "ok_samples", "boxes"],
    defaultUserParams: {
      bilateral_d: 5,
      sigma_color: 40,
      sigma_space: 40,
      clahe_clip: 2.0,
      tile_grid: 8,
    },
    code: `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    d = int(params.get("bilateral_d", 5))
    sc = float(params.get("sigma_color", 40))
    ss = float(params.get("sigma_space", 40))
    clip = float(params.get("clahe_clip", 2.0))
    grid = max(2, int(params.get("tile_grid", 8)))

    denoised = cv2.bilateralFilter(img, d, sc, ss) if d > 0 else img
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return {
        "image": out,
        "scalars": {
            "contrast_std": round(float(np.std(l_eq)), 2),
        },
    }
`,
  },
  {
    key: "roi_crop",
    name: "比例 ROI 裁剪（自动坐标还原）",
    category: "preprocess",
    badge: "前处理 · ROI",
    description:
      "按相对比例裁剪目标 ROI 区域并输出标准 coord_transform，下游 AI 模型产出的框/掩码/热图将自动逆映射回原图坐标系。",
    recommendedOutputs: ["image", "ok_samples", "boxes"],
    defaultUserParams: {
      x1_frac: 0.1,
      y1_frac: 0.1,
      x2_frac: 0.9,
      y2_frac: 0.9,
    },
    code: `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    h, w = img.shape[:2]
    x1 = int(round(w * float(params.get("x1_frac", 0.1))))
    y1 = int(round(h * float(params.get("y1_frac", 0.1))))
    x2 = int(round(w * float(params.get("x2_frac", 0.9))))
    y2 = int(round(h * float(params.get("y2_frac", 0.9))))

    cropped, tf = tm_cv.roi_crop(img, x1, y1, x2, y2)
    print(f"ROI cropped: ({w}x{h}) -> ({cropped.shape[1]}x{cropped.shape[0]})")
    return {
        "image": cropped,
        "coord_transform": tf,
        "scalars": {
            "roi_width": int(cropped.shape[1]),
            "roi_height": int(cropped.shape[0]),
        },
    }
`,
  },
  {
    key: "contour_align",
    name: "工件主轮廓自动旋转对齐（自动坐标还原）",
    category: "preprocess",
    badge: "前处理 · 对齐",
    description:
      "基于最大外接轮廓角度将待检工件对齐至 OK 参考图（或水平基准）并输出标准仿射 coord_transform，下游标注自动逆映射回原图。",
    recommendedOutputs: ["image", "ok_samples", "boxes"],
    defaultUserParams: {
      blur_kernel: 5,
      invert_binary: false,
      max_angle_deg: 45.0,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _main_rect(bgr: np.ndarray, k: int, invert: bool):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, th = cv2.threshold(blur, 0, 255, flag + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.02 * bgr.shape[0] * bgr.shape[1]:
        return None
    return cv2.minAreaRect(largest)


def _norm_angle(rect):
    (cx, cy), (rw, rh), ang = rect
    if rw < rh:
        ang += 90.0
    return cx, cy, ang


def setup(params: dict, ctx: tm_cv.Context) -> None:
    if ctx.ok_reference_path:
        k = max(3, int(params.get("blur_kernel", 5)) | 1)
        invert = bool(params.get("invert_binary", False))
        ref_img = ctx.read_image(ctx.ok_reference_path)
        rect = _main_rect(ref_img, k, invert)
        if rect is not None:
            ctx.state["ref_pose"] = _norm_angle(rect)


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    k = max(3, int(params.get("blur_kernel", 5)) | 1)
    invert = bool(params.get("invert_binary", False))
    max_deg = float(params.get("max_angle_deg", 45.0))

    rect = _main_rect(img, k, invert)
    if rect is None:
        return {"image": img, "scalars": {"aligned": False, "delta_deg": 0.0}}

    cx, cy, ang = _norm_angle(rect)
    ref_pose = ctx.state.get("ref_pose")
    if ref_pose is None and inputs.get("ok_reference") is not None:
        r_ref = _main_rect(inputs["ok_reference"], k, invert)
        if r_ref is not None:
            ref_pose = _norm_angle(r_ref)
    target_cx, target_cy, target_ang = ref_pose if ref_pose is not None else (cx, cy, 0.0)

    d_ang = target_ang - ang
    while d_ang > 90.0:
        d_ang -= 180.0
    while d_ang < -90.0:
        d_ang += 180.0

    if abs(d_ang) > max_deg:
        return {"image": img, "scalars": {"aligned": False, "delta_deg": round(d_ang, 2)}}

    m = cv2.getRotationMatrix2D((cx, cy), -d_ang, 1.0)
    m[0, 2] += target_cx - cx
    m[1, 2] += target_cy - cy
    aligned, tf = tm_cv.warp_affine(img, m)
    return {
        "image": aligned,
        "coord_transform": tf,
        "scalars": {"aligned": True, "delta_deg": round(d_ang, 2)},
    }
`,
  },
  {
    key: "threshold_contours",
    name: "自适应阈值 + 形态学轮廓缺陷检出",
    category: "detect",
    badge: "传统检出",
    description:
      "通过高斯平滑、自适应/Otsu 阈值分割与形态学开闭运算提取异常连通域，直接输出标准 boxes、masks 与 max_score。",
    recommendedOutputs: ["image", "boxes", "masks", "max_score", "box_count"],
    defaultUserParams: {
      blur_kernel: 5,
      block_size: 31,
      c_offset: 12,
      morph_kernel: 3,
      min_area: 120,
      max_boxes: 20,
      label: "defect",
    },
    code: `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    blur_k = max(3, int(params.get("blur_kernel", 5)) | 1)
    block = max(3, int(params.get("block_size", 31)) | 1)
    c_off = float(params.get("c_offset", 12))
    morph_k = max(1, int(params.get("morph_kernel", 3)) | 1)
    min_area = int(params.get("min_area", 120))
    max_boxes = int(params.get("max_boxes", 20))
    label = str(params.get("label", "defect") or "defect")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    mask = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c_off
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    boxes, masks = tm_cv.boxes_from_mask(
        mask, label=label, min_area=min_area, max_boxes=max_boxes
    )
    defect_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return {
        "image": img,
        "boxes": boxes,
        "masks": masks,
        "max_score": round(min(1.0, defect_ratio * 20.0), 4) if boxes else 0.0,
        "scalars": {
            "defect_area_ratio": round(defect_ratio, 6),
        },
    }
`,
  },
  {
    key: "ref_diff",
    name: "OK 参考图模板差分 + 热图检出",
    category: "detect",
    badge: "模板比对 · 热图",
    description:
      "在 setup() 中对 OK 正样本求均值模板（或使用 ok_reference），与待检图计算像素差分热力图并自动提取异常框与 Mask。",
    recommendedOutputs: ["boxes", "masks", "heatmap", "max_score", "box_count"],
    defaultUserParams: {
      blur_kernel: 5,
      diff_threshold: 28,
      min_area: 100,
      max_boxes: 15,
      label: "diff_defect",
    },
    code: `import cv2
import numpy as np
import tm_cv


def setup(params: dict, ctx: tm_cv.Context) -> None:
    if not ctx.ok_paths:
        return
    acc = None
    count = 0
    for p in ctx.ok_paths[:50]:
        im = ctx.read_image(p).astype(np.float32)
        if acc is None:
            acc = im
        else:
            if im.shape != acc.shape:
                im = cv2.resize(im, (acc.shape[1], acc.shape[0]))
            acc += im
        count += 1
    if acc is not None and count > 0:
        ctx.state["ok_mean"] = (acc / float(count)).astype(np.uint8)
        print(f"Built mean OK template from {count} samples")


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    h, w = img.shape[:2]
    ref = ctx.state.get("ok_mean")
    if ref is None:
        ref = inputs.get("ok_reference")
    if ref is None:
        raise ValueError("模板差分需要绑定「正常参考图 (ok_reference)」或「OK 正样本图集 (ok_samples)」")
    if ref.shape[:2] != (h, w):
        ref = cv2.resize(ref, (w, h))

    k = max(3, int(params.get("blur_kernel", 5)) | 1)
    thr = float(params.get("diff_threshold", 28))
    min_area = int(params.get("min_area", 100))
    max_boxes = int(params.get("max_boxes", 15))
    label = str(params.get("label", "diff_defect") or "diff_defect")

    g_cur = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (k, k), 0)
    g_ref = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (k, k), 0)
    diff = cv2.absdiff(g_cur, g_ref)
    score_map = (diff.astype(np.float32) / 255.0)

    bin_mask = (diff >= thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

    boxes, masks = tm_cv.boxes_from_mask(
        bin_mask, label=label, min_area=min_area, score_map=score_map, max_boxes=max_boxes
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "heatmap": score_map,
        "max_score": round(float(np.max(score_map)), 4),
        "scalars": {
            "mean_diff": round(float(np.mean(diff)), 2),
        },
    }
`,
  },
  {
    key: "canny_edges",
    name: "Canny 边缘划痕 / 裂纹检出",
    category: "detect",
    badge: "边缘特征",
    description:
      "提取 Canny 边缘并按形态学闭合与长宽比/面积过滤细长划痕或裂纹，输出标准框、掩码与边缘密度指标。",
    recommendedOutputs: ["boxes", "masks", "max_score", "box_count"],
    defaultUserParams: {
      low_threshold: 60,
      high_threshold: 160,
      dilate_kernel: 5,
      min_area: 80,
      max_boxes: 20,
      label: "scratch",
    },
    code: `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    lo = float(params.get("low_threshold", 60))
    hi = float(params.get("high_threshold", 160))
    dk = max(1, int(params.get("dilate_kernel", 5)) | 1)
    min_area = int(params.get("min_area", 80))
    max_boxes = int(params.get("max_boxes", 20))
    label = str(params.get("label", "scratch") or "scratch")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dk, dk))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    boxes, masks = tm_cv.boxes_from_mask(
        closed, label=label, min_area=min_area, max_boxes=max_boxes
    )
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(min(1.0, edge_density * 10.0), 4) if boxes else 0.0,
        "scalars": {
            "edge_density": round(edge_density, 6),
        },
    }
`,
  },
  {
    key: "mask_postprocess",
    name: "上游检测框与掩码形态学精修（后处理）",
    category: "postprocess",
    badge: "后处理",
    description:
      "接收上游 AI 节点产出的 boxes / masks，执行形态学平滑、最小面积与长宽比过滤并收紧边界框。",
    recommendedOutputs: ["boxes", "masks", "box_count"],
    defaultUserParams: {
      morph_kernel: 3,
      min_area: 100,
      min_aspect: 0.1,
      max_aspect: 10.0,
      border_margin_px: 0,
    },
    code: `import cv2
import numpy as np
import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    h, w = img.shape[:2]
    in_boxes = inputs.get("boxes") or []
    in_masks = inputs.get("masks") or []

    mk = max(1, int(params.get("morph_kernel", 3)) | 1)
    min_area = float(params.get("min_area", 100))
    min_ar = float(params.get("min_aspect", 0.1))
    max_ar = float(params.get("max_aspect", 10.0))
    margin = float(params.get("border_margin_px", 0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))

    kept_boxes = []
    kept_masks = []
    for idx, b in enumerate(in_boxes):
        x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        if margin > 0 and (x1 < margin or y1 < margin or x2 > w - margin or y2 > h - margin):
            continue
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        ar = bw / bh
        if bw * bh < min_area or ar < min_ar or ar > max_ar:
            continue

        nb = dict(b)
        if idx < len(in_masks) and in_masks[idx] is not None:
            m = cv2.morphologyEx(in_masks[idx], cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
            if int(np.count_nonzero(m)) < max(1, int(min_area)):
                continue
            ys, xs = np.where(m > 0)
            nb["x1"], nb["y1"] = float(xs.min()), float(ys.min())
            nb["x2"], nb["y2"] = float(xs.max() + 1), float(ys.max() + 1)
            kept_masks.append(m)
        else:
            kept_masks.append(None)
        kept_boxes.append(nb)

    out = {
        "boxes": kept_boxes,
        "scalars": {
            "filtered_out": len(in_boxes) - len(kept_boxes),
        },
    }
    if any(m is not None for m in kept_masks):
        out["masks"] = kept_masks
    return out
`,
  },
  {
    key: "industrial_preprocess",
    name: "工业前处理（可选去噪滤波 + 轮廓 / SIFT 对齐）",
    category: "preprocess",
    badge: "工业规范 · 前处理",
    description:
      "支持均值/高斯/双边滤波与轮廓矩形/SIFT 自动工件对齐，失败自动回退原图，并自动同步预处理 OK 图集与输出 coord_transform 逆映射坐标。",
    recommendedOutputs: ["image", "ok_samples", "boxes"],
    defaultUserParams: {
      filter_mode: "none",
      filter_kernel: 3,
      align_mode: "none",
      max_angle_deg: 45.0,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _apply_filter(bgr: np.ndarray, mode: str, k: int) -> np.ndarray:
    m = str(mode or "none").strip().lower()
    if m in ("", "none", "off"):
        return bgr
    k = max(3, int(k or 3) | 1)
    k = min(k, 15)
    if m == "mean":
        return cv2.blur(bgr, (k, k))
    if m == "gaussian":
        return cv2.GaussianBlur(bgr, (k, k), 0)
    if m == "bilateral":
        return cv2.bilateralFilter(bgr, k, 50.0, 50.0)
    return bgr


def _main_contour_rect(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_mean = float(np.mean(np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]])))
    if border_mean > 127.0:
        th = 255 - th
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    img_area = float(bgr.shape[0] * bgr.shape[1])
    if area < 0.02 * img_area or area > 0.96 * img_area:
        return None
    return cv2.minAreaRect(largest)


def _align_contour(img: np.ndarray, ref: np.ndarray, max_deg: float):
    r_cur = _main_contour_rect(img)
    r_ref = _main_contour_rect(ref)
    if r_cur is None or r_ref is None:
        return None
    (cx, cy), (w1, h1), ang1 = r_cur
    (rcx, rcy), (w2, h2), ang2 = r_ref
    if min(w1, h1, w2, h2) < 8.0:
        return None
    if w1 < h1:
        ang1 += 90.0
    if w2 < h2:
        ang2 += 90.0
    d_ang = ang2 - ang1
    while d_ang > 90.0:
        d_ang -= 180.0
    while d_ang < -90.0:
        d_ang += 180.0
    if abs(d_ang) > max_deg:
        return None
    m = cv2.getRotationMatrix2D((cx, cy), -d_ang, 1.0)
    m[0, 2] += rcx - cx
    m[1, 2] += rcy - cy
    return m.astype(np.float32)


def _align_sift(img: np.ndarray, ref: np.ndarray):
    if not hasattr(cv2, "SIFT_create"):
        return None
    g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1200)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    m, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if m is None or inliers is None or int(np.sum(inliers)) < 8:
        return None
    return m.astype(np.float32)


def setup(params: dict, ctx: tm_cv.Context) -> None:
    if ctx.ok_reference_path:
        try:
            ctx.state["ref_img"] = ctx.read_image(ctx.ok_reference_path)
        except Exception:
            pass


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    filter_mode = str(params.get("filter_mode", "none") or "none").strip().lower()
    filter_kernel = int(params.get("filter_kernel", 3) or 3)
    align_mode = str(params.get("align_mode", "none") or "none").strip().lower()
    max_deg = float(params.get("max_angle_deg", 45.0) or 45.0)

    out_img = _apply_filter(img, filter_mode, filter_kernel)
    coord_tf = None
    aligned = False

    if align_mode in ("contour", "sift") and ctx.role != "ok_sample":
        ref = ctx.state.get("ref_img")
        if ref is None:
            ref = inputs.get("ok_reference")
        if ref is not None:
            if ref.shape[:2] != out_img.shape[:2]:
                ref = cv2.resize(ref, (out_img.shape[1], out_img.shape[0]))
            m = _align_contour(out_img, ref, max_deg) if align_mode == "contour" else _align_sift(out_img, ref)
            if m is not None:
                sx = float(np.hypot(m[0, 0], m[1, 0]))
                sy = float(np.hypot(m[0, 1], m[1, 1]))
                if 0.7 <= sx <= 1.4 and 0.7 <= sy <= 1.4:
                    out_img, coord_tf = tm_cv.warp_affine(out_img, m)
                    aligned = True

    res = {
        "image": out_img,
        "scalars": {"filter_mode": filter_mode, "align_mode": align_mode, "aligned": aligned},
    }
    if coord_tf is not None:
        res["coord_transform"] = coord_tf
    return res
`,
  },
  {
    key: "heatmap_sam_prompt",
    name: "热图热核 SAM 提示框提取（sam_ratio + 热核兜底掩码）",
    category: "detect",
    badge: "工业规范 · 路 1 mask",
    description:
      "读取上游原始 float32 异常热图与 OK 校准阈值，按 sam_ratio / min_core_ratio 生成 SAM 提示框与热核兜底掩码，供下游 SAM 3 / SAM 2.1 分割使用。",
    recommendedOutputs: ["boxes", "masks", "max_score", "box_count"],
    defaultUserParams: {
      sam_ratio: 0.8,
      min_core_ratio: 0.2,
      peak_window: 3,
      min_area: 120,
      max_boxes: 2,
      threshold_multiplier: 1.0,
      label: "defect",
    },
    code: `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    thr = tm_cv.get_calibrated_threshold(params, ctx, default=0.50)
    boxes, masks, max_score = tm_cv.extract_heat_cores(
        hm,
        w,
        h,
        threshold=thr,
        ratio=float(params.get("sam_ratio", 0.80)),
        min_core_ratio=float(params.get("min_core_ratio", 0.20)),
        peak_window=int(params.get("peak_window", 3)),
        min_area=int(params.get("min_area", 120)),
        max_boxes=int(params.get("max_boxes", 2)),
        label=str(params.get("label", "defect") or "defect"),
        source_model="sam_prompt",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {"effective_threshold": round(thr, 6), "sam_prompt_count": len(boxes)},
    }
`,
  },
  {
    key: "heatmap_heat_core",
    name: "heat 热核收缩直接出框与掩码（免分割）",
    category: "detect",
    badge: "工业规范 · 路 2 heat",
    description:
      "基于原始异常热图与 OK 校准阈值执行局部峰值检测与热核收缩（heat_ratio 越小框越大，min_core_ratio 过滤过小热核），快速产出紧致框与热核像素掩码。",
    recommendedOutputs: ["boxes", "masks", "max_score", "box_count"],
    defaultUserParams: {
      heat_ratio: 0.8,
      min_core_ratio: 0.2,
      peak_window: 3,
      min_area: 120,
      max_boxes: 2,
      threshold_multiplier: 1.0,
      label: "defect",
    },
    code: `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    thr = tm_cv.get_calibrated_threshold(params, ctx, default=0.50)
    boxes, masks, max_score = tm_cv.extract_heat_cores(
        hm,
        w,
        h,
        threshold=thr,
        ratio=float(params.get("heat_ratio", 0.80)),
        min_core_ratio=float(params.get("min_core_ratio", 0.20)),
        peak_window=int(params.get("peak_window", 3)),
        min_area=int(params.get("min_area", 120)),
        max_boxes=int(params.get("max_boxes", 2)),
        label=str(params.get("label", "defect") or "defect"),
        source_model="heat",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {"effective_threshold": round(thr, 6), "heat_box_count": len(boxes)},
    }
`,
  },
  {
    key: "heatmap_vis_threshold",
    name: "vis 整图 0~255 阈值二值化粗定位",
    category: "detect",
    badge: "工业规范 · 路 3 vis",
    description:
      "将原始异常热图整图 min-max 归一化至 0~255，按 vis_thr（默认 200）二值化并提取连通域外接框与掩码，适合快速粗定位调试或并集兜底。",
    recommendedOutputs: ["boxes", "masks", "max_score", "box_count"],
    defaultUserParams: {
      vis_thr: 200,
      min_area: 120,
      max_boxes: 2,
      label: "defect",
    },
    code: `import tm_cv


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    img = inputs["image"]
    hm = inputs.get("heatmap")
    if hm is None:
        return {"boxes": [], "masks": [], "max_score": 0.0, "scalars": {"missing_heatmap": True}}

    h, w = img.shape[:2]
    vis_thr = int(params.get("vis_thr", 200))
    boxes, masks, max_score = tm_cv.extract_vis_mask(
        hm,
        w,
        h,
        vis_thr=vis_thr,
        min_area=int(params.get("min_area", 120)),
        max_boxes=int(params.get("max_boxes", 2)),
        label=str(params.get("label", "defect") or "defect"),
        source_model="vis",
    )
    return {
        "boxes": boxes,
        "masks": masks,
        "max_score": round(max_score, 6),
        "scalars": {"vis_thr": vis_thr, "vis_box_count": len(boxes)},
    }
`,
  },
  {
    key: "side_edge_blackhat",
    name: "侧面边缘崩缺 + 表面黑帽缺陷检出",
    category: "detect",
    badge: "漏检挖掘 · 侧面 CV",
    description:
      "针对侧面工业工件（如镀锌件/磁材）并行检测轮廓凸包边缘凹缺（崩缺/磕伤）与工件表面形态学黑帽暗斑（裂纹/麻点/脏污），自动过滤水平倒角沟与底部暗边伪影。",
    recommendedOutputs: ["boxes", "max_score", "box_count"],
    defaultUserParams: {
      blackhat_kernel: 15,
      blackhat_thresh: 34,
      min_area: 28,
      max_aspect_ratio: 6.0,
      bottom_chamfer_exclude_frac: 0.08,
      max_boxes: 5,
      label: "Other",
    },
    code: `import cv2
import numpy as np
import tm_cv


def _nms_boxes(boxes: list[dict], iou_thr: float = 0.45) -> list[dict]:
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: float(b.get("score", 0.0)), reverse=True)
    kept: list[dict] = []
    for b in ordered:
        bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        dup = False
        for k in kept:
            ix1, iy1 = max(bx1, k["x1"]), max(by1, k["y1"])
            ix2, iy2 = min(bx2, k["x2"]), min(by2, k["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ka = max(0.0, k["x2"] - k["x1"]) * max(0.0, k["y2"] - k["y1"])
            if inter / max(ba + ka - inter, 1e-6) >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """侧面工件边缘崩缺 + 表面黑帽缺陷检出（自动过滤超宽水平倒角沟与底部暗边伪影）。"""
    img = inputs["image"]
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    bh_kernel = max(5, int(params.get("blackhat_kernel", 15) or 15) | 1)
    bh_thresh = int(params.get("blackhat_thresh", 34) or 34)
    min_area = max(8, int(params.get("min_area", 28) or 28))
    max_aspect = float(params.get("max_aspect_ratio", 6.0) or 6.0)
    bottom_exclude = float(params.get("bottom_chamfer_exclude_frac", 0.08) or 0.08)
    max_boxes = max(1, int(params.get("max_boxes", 5) or 5))
    label = str(params.get("label", "Other") or "Other")

    # 1. Foreground workpiece mask (suppresses dark glass table reflection below part).
    _, fg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_mean = float(np.mean(np.concatenate([fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1]])))
    if border_mean > 127.0:
        fg = 255 - fg
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    part_mask = np.zeros((h, w), dtype=np.uint8)
    main_cnt = None
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        if float(cv2.contourArea(main_cnt)) >= 0.05 * float(h * w):
            cv2.drawContours(part_mask, [main_cnt], -1, 255, thickness=-1)
    if int(np.count_nonzero(part_mask)) == 0:
        part_mask[:, :] = 255

    candidates: list[dict] = []

    # 2. Edge concavity / chipping detection (difference between convex hull and workpiece mask).
    if main_cnt is not None and int(np.count_nonzero(part_mask)) < int(h * w * 0.98):
        hull = cv2.convexHull(main_cnt)
        hull_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
        concavity = cv2.subtract(hull_mask, part_mask)
        concavity = cv2.morphologyEx(
            concavity, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        num_c, _, stats_c, _ = cv2.connectedComponentsWithStats(concavity, connectivity=8)
        for cid in range(1, num_c):
            x, y, bw, bh, area = [int(v) for v in stats_c[cid]]
            if area < min_area or bw < 4 or bh < 4:
                continue
            aspect = float(bw) / float(max(1, bh))
            if aspect > max_aspect:
                continue
            yc = (y + 0.5 * bh) / float(max(1, h))
            if yc > (1.0 - bottom_exclude) and aspect > 3.0:
                continue
            score = min(0.95, 0.45 + min(0.50, float(area) / 400.0))
            pad = 4
            candidates.append(
                {
                    "x1": max(0.0, float(x - pad)),
                    "y1": max(0.0, float(y - pad)),
                    "x2": min(float(w), float(x + bw + pad)),
                    "y2": min(float(h), float(y + bh + pad)),
                    "label": label,
                    "score": round(score, 4),
                    "source_model": "opencv",
                }
            )

    # 3. Surface black-hat detection (dark cracks, pits, stains, chips inside part ROI).
    eroded = cv2.erode(part_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    roi_mask = eroded if int(np.count_nonzero(eroded)) > 100 else part_mask
    bh_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_kernel, bh_kernel))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, bh_se)
    blackhat = cv2.bitwise_and(blackhat, blackhat, mask=roi_mask)
    _, bh_bin = cv2.threshold(blackhat, bh_thresh, 255, cv2.THRESH_BINARY)
    bh_bin = cv2.morphologyEx(
        bh_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    bh_bin = cv2.dilate(bh_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num_b, _, stats_b, _ = cv2.connectedComponentsWithStats(bh_bin, connectivity=8)
    for cid in range(1, num_b):
        x, y, bw, bh, area = [int(v) for v in stats_b[cid]]
        if area < min_area or bw < 4 or bh < 4:
            continue
        if bw * bh > int(0.35 * h * w):
            continue
        aspect = float(bw) / float(max(1, bh))
        if aspect > max_aspect:
            continue
        yc = (y + 0.5 * bh) / float(max(1, h))
        if yc > (1.0 - bottom_exclude) and aspect > 3.0:
            continue
        peak_val = float(np.max(blackhat[y : y + bh, x : x + bw]))
        score = min(0.95, 0.40 + min(0.55, peak_val / 140.0))
        pad = 4
        candidates.append(
            {
                "x1": max(0.0, float(x - pad)),
                "y1": max(0.0, float(y - pad)),
                "x2": min(float(w), float(x + bw + pad)),
                "y2": min(float(h), float(y + bh + pad)),
                "label": label,
                "score": round(score, 4),
                "source_model": "opencv",
            }
        )

    final_boxes = _nms_boxes(candidates, iou_thr=0.45)[:max_boxes]
    max_sc = max((float(b["score"]) for b in final_boxes), default=0.0)
    return {
        "boxes": final_boxes,
        "max_score": round(max_sc, 4),
        "scalars": {
            "box_count": len(final_boxes),
            "edge_blackhat_candidates": len(candidates),
        },
    }
`,
  },
  {
    key: "plane_cam8_roi_preprocess",
    name: "平面/多模态黑帧拦截 + camera_8 紧致 ROI 前处理",
    category: "preprocess",
    badge: "平面多模态 · ROI",
    description:
      "拦截纯黑触发失败帧（输出标量 is_black_frame=True），并自动识别上方大面积纯白背景的长侧视角（如 camera_8）通过 tm_cv.roi_crop 裁出下方工件条（自动排除倾斜底座与侧边阴影并逆映射回原图），其余正常视角零拷贝透传。",
    recommendedOutputs: ["image", "boxes", "max_score", "box_count"],
    defaultUserParams: {
      black_frame_luma_thresh: 15.0,
      white_luma_thresh: 235,
      white_row_frac: 0.98,
      min_top_white_frac: 0.55,
      min_roi_trigger_height: 200,
      edge_dark_frac: 0.15,
      pad_x: 24,
      pad_top: 18,
      pad_bottom: 28,
      min_roi_w: 64,
      min_roi_h: 32,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """平面/多模态前处理：拦截纯黑触发失败帧 + 自动裁出大白背景长侧（如 camera_8）紧致 ROI。"""
    img = inputs["image"]
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    black_thr = _p_float(params, "black_frame_luma_thresh", 15.0)
    if mean_luma < black_thr:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {
                "is_black_frame": True,
                "roi_applied": False,
                "mean_luma": round(mean_luma, 2),
                "top_white_frac": 0.0,
            },
        }

    white_luma = _p_int(params, "white_luma_thresh", 235)
    white_row_frac = _p_float(params, "white_row_frac", 0.98)
    min_top_white = _p_float(params, "min_top_white_frac", 0.55)
    min_trigger_h = _p_int(params, "min_roi_trigger_height", 200)
    edge_dark_frac = _p_float(params, "edge_dark_frac", 0.15)
    pad_x = max(0, _p_int(params, "pad_x", 24))
    pad_top = max(0, _p_int(params, "pad_top", 18))
    pad_bottom = max(0, _p_int(params, "pad_bottom", 28))
    min_roi_w = max(16, _p_int(params, "min_roi_w", 64))
    min_roi_h = max(16, _p_int(params, "min_roi_h", 32))

    row_white = np.mean(gray >= white_luma, axis=1) >= white_row_frac
    top_non_white = h
    consec = 0
    for y in range(h):
        if not bool(row_white[y]):
            consec += 1
            if consec >= 3:
                top_non_white = y - 2
                break
        else:
            consec = 0
    top_white_ratio = float(top_non_white) / float(max(1, h))

    if h >= min_trigger_h and top_white_ratio >= min_top_white and top_non_white < h - 8:
        non_white = gray < white_luma
        sub = non_white[top_non_white:h, :]
        row_dark_frac = np.mean(sub, axis=1)
        edge_w = min(w, max(4, min(16, w // 20)))
        left_edge_frac = np.mean(sub[:, :edge_w], axis=1)
        right_edge_frac = np.mean(sub[:, w - edge_w :], axis=1)
        full_base = (row_dark_frac > 0.90) | (
            (left_edge_frac > 0.50) & (right_edge_frac > 0.50) & (row_dark_frac > 0.78)
        )
        base_start = sub.shape[0]
        base_consec = 0
        for r_i in range(sub.shape[0]):
            if bool(full_base[r_i]):
                base_consec += 1
                if base_consec >= 2:
                    base_start = r_i - 1
                    break
            else:
                base_consec = 0

        if base_start > 0:
            rdf_above = row_dark_frac[:base_start]
            fb_above = full_base[:base_start]
            edge_touch = (left_edge_frac[:base_start] > edge_dark_frac) | (
                right_edge_frac[:base_start] > edge_dark_frac
            )
            non_base_rows = np.where((rdf_above >= 0.02) & (~fb_above))[0]
            clean_rows = np.where((rdf_above >= 0.02) & (~fb_above) & (~edge_touch))[0]
        else:
            non_base_rows = np.where(row_dark_frac < 0.0)[0]
            clean_rows = non_base_rows

        min_clean = max(3, min(10, non_base_rows.size // 3))
        if clean_rows.size >= min_clean:
            part_rows = clean_rows
        else:
            part_rows = non_base_rows

        if part_rows.size >= 3:
            last_part_y = top_non_white + int(non_base_rows[-1])
            col_counts = np.sum(sub[part_rows, :], axis=0)
            col_thr = max(2, int(part_rows.size * 0.25))
            active_cols = np.where(col_counts >= col_thr)[0]
            if active_cols.size >= 8:
                gap_merge = max(4, min(8, w // 128))
                border_margin = min(w // 4, edge_w + 4)
                segs: list[tuple[int, int]] = []
                seg_start = int(active_cols[0])
                prev_c = seg_start
                for c_idx in range(1, active_cols.size):
                    cur_c = int(active_cols[c_idx])
                    if cur_c > prev_c + gap_merge:
                        segs.append((seg_start, prev_c))
                        seg_start = cur_c
                    prev_c = cur_c
                segs.append((seg_start, prev_c))
                interior = [
                    s for s in segs if s[0] >= border_margin and s[1] < (w - border_margin)
                ]
                border_segs = [
                    s for s in segs if s[0] < border_margin or s[1] >= (w - border_margin)
                ]
                int_w = sum(s[1] - s[0] + 1 for s in interior)
                max_border_w = max(
                    (s[1] - s[0] + 1 for s in border_segs), default=0
                )
                min_int_vs_border = max(24, w // 32)
                use_interior = bool(interior) and int_w >= 8 and (
                    not border_segs
                    or int_w >= min_int_vs_border
                    or int_w * 4 >= max_border_w
                )
                if use_interior:
                    x1 = max(0, interior[0][0] - pad_x)
                    x2 = min(w, interior[-1][1] + 1 + pad_x)
                else:
                    x1 = max(0, int(active_cols[0]) - pad_x)
                    x2 = min(w, int(active_cols[-1]) + 1 + pad_x)
            else:
                x1, x2 = 0, w
            y1 = max(0, top_non_white - pad_top)
            y2 = min(h, last_part_y + 1 + pad_bottom)
        else:
            x1, x2 = 0, w
            y1 = max(0, top_non_white - pad_top)
            y2 = h

        if (x2 - x1) < min_roi_w and w >= min_roi_w:
            cx = (x1 + x2) // 2
            x1 = max(0, min(w - min_roi_w, cx - min_roi_w // 2))
            x2 = x1 + min_roi_w
        if (y2 - y1) < min_roi_h and h >= min_roi_h:
            cy = (y1 + y2) // 2
            y1 = max(0, min(h - min_roi_h, cy - min_roi_h // 2))
            y2 = y1 + min_roi_h

        rw, rh = x2 - x1, y2 - y1
        if rw >= min_roi_w and rh >= min_roi_h and (rw * rh) < int(0.85 * w * h):
            cropped, coord_tf = tm_cv.roi_crop(img, x1, y1, x2, y2)
            return {
                "image": cropped,
                "coord_transform": coord_tf,
                "boxes": [],
                "max_score": 0.0,
                "scalars": {
                    "is_black_frame": False,
                    "roi_applied": True,
                    "mean_luma": round(mean_luma, 2),
                    "top_white_frac": round(top_white_ratio, 4),
                    "roi_w": int(cropped.shape[1]),
                    "roi_h": int(cropped.shape[0]),
                },
            }

    return {
        "boxes": [],
        "max_score": 0.0,
        "scalars": {
            "is_black_frame": False,
            "roi_applied": False,
            "mean_luma": round(mean_luma, 2),
            "top_white_frac": round(top_white_ratio, 4),
        },
    }
`,
  },
  {
    key: "white_bg_box_filter",
    name: "纯白背景偏移框后滤（亮度方差 + 工件前景轮廓保护）",
    category: "postprocess",
    badge: "后处理 · 去白边误报",
    description:
      "滤除上游异常检测（如 DINOv2）落在纯白背光空背景上的边缘偏移框（同时满足：框内 >88% 像素灰度 >235、标准差 <18 且工件填充前景掩码重叠 <15%），保护明场过曝工件内部（如 camera_2/3）候选框不被误删。",
    recommendedOutputs: ["boxes", "max_score", "box_count"],
    defaultUserParams: {
      white_luma_thresh: 235.0,
      white_frac_thresh: 0.88,
      std_thresh: 18.0,
      fg_luma_thresh: 220.0,
      max_fg_overlap: 0.15,
      close_ksize: 9,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def _box_float(box: dict, key: str, default: float = 0.0) -> float:
    val = box.get(key)
    if val is None or val == "":
        return default
    return float(val)


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """纯白背景偏移框后滤：仅丢弃同时满足纯白低方差且落在工件外轮廓前景掩码之外的空背景误报框。"""
    img = inputs["image"]
    boxes = list(inputs.get("boxes") or [])
    if not boxes:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {"kept_count": 0, "dropped_white_bg": 0},
        }

    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    luma_thr = _p_float(params, "white_luma_thresh", 235.0)
    frac_thr = _p_float(params, "white_frac_thresh", 0.88)
    std_thr = _p_float(params, "std_thresh", 18.0)
    fg_luma_thr = _p_float(params, "fg_luma_thresh", 220.0)
    max_fg_overlap = _p_float(params, "max_fg_overlap", 0.15)
    close_ksize = _p_int(params, "close_ksize", 9)

    part_mask = None
    kept: list[dict] = []
    dropped = 0
    for b in boxes:
        bx1 = _box_float(b, "x1", 0.0)
        by1 = _box_float(b, "y1", 0.0)
        bx2 = _box_float(b, "x2", 0.0)
        by2 = _box_float(b, "y2", 0.0)
        if bx1 > bx2:
            bx1, bx2 = bx2, bx1
        if by1 > by2:
            by1, by2 = by2, by1
        x1 = max(0, min(w - 1, int(round(bx1))))
        y1 = max(0, min(h - 1, int(round(by1))))
        x2 = max(x1 + 1, min(w, int(round(bx2))))
        y2 = max(y1 + 1, min(h, int(round(by2))))
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            dropped += 1
            continue
        white_frac = float(np.mean(patch > luma_thr))
        luma_std = float(np.std(patch))
        if white_frac > frac_thr and luma_std < std_thr:
            if part_mask is None:
                fg_bin = (gray < fg_luma_thr).astype(np.uint8) * 255
                if close_ksize >= 3:
                    k = close_ksize | 1
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
                    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, kernel)
                found = cv2.findContours(
                    fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                contours = found[0] if len(found) == 2 else found[1]
                part_mask = np.zeros((h, w), dtype=np.uint8)
                min_area = max(16, int(0.0005 * h * w))
                valid = [c for c in contours if cv2.contourArea(c) >= min_area]
                if valid:
                    cv2.drawContours(part_mask, valid, -1, 255, thickness=cv2.FILLED)
            fg_overlap = float(np.mean(part_mask[y1:y2, x1:x2] > 0))
            if fg_overlap < max_fg_overlap:
                dropped += 1
                continue
        kept.append(dict(b))

    max_sc = max((_box_float(b, "score", 0.0) for b in kept), default=0.0)
    return {
        "boxes": kept,
        "max_score": round(max_sc, 4),
        "scalars": {
            "kept_count": len(kept),
            "dropped_white_bg": dropped,
        },
    }
`,
  },
  {
    key: "blued_plane_uncrop_preprocess",
    name: "发蓝正面分文件夹黑帧拦截 + 未裁剪大图紧致 ROI",
    category: "preprocess",
    badge: "发蓝正面 · ROI",
    description:
      "按相机文件夹（camera_11/12 暗场蓝边黑底 vs camera_13/14 明场纯白背光，支持边框亮度自动兜底）拦截纯黑触发失败帧，仅对未裁剪大图（如 camera_12 2448×800）执行去玻璃盘划痕的紧致 ROI 裁剪并输出 coord_transform，已裁剪与多件叠片图零拷贝透传。",
    recommendedOutputs: ["image", "boxes", "max_score", "box_count"],
    defaultUserParams: {
      black_frame_luma_thresh: 10.0,
      black_frame_p99_thresh: 35.0,
      bright_bg_thresh: 180.0,
      min_trigger_height: 420,
      min_trigger_width: 1150,
      max_fg_area_frac: 0.55,
      max_crop_area_frac: 0.82,
      pad_x: 28,
      pad_y: 24,
      min_roi_w: 64,
      min_roi_h: 32,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def _detect_camera_mode(img: np.ndarray, rel_path: str, bright_bg_thr: float) -> tuple[str, str, float]:
    rp = str(rel_path or "").lower()
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bp50 = float(np.median(border))
    if "camera_13" in rp:
        return "bright_white", "camera_13", bp50
    if "camera_14" in rp:
        return "bright_white", "camera_14", bp50
    if "camera_11" in rp:
        return "dark_blue_rim", "camera_11", bp50
    if "camera_12" in rp:
        return "dark_blue_rim", "camera_12", bp50
    if bp50 >= bright_bg_thr:
        return "bright_white", "auto_bright", bp50
    return "dark_blue_rim", "auto_dark", bp50


def _score_dark_candidates(mask: np.ndarray, blue_rim: np.ndarray, w: int, h: int, img_area: float):
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if len(found) == 2 else found[1]
    valid = []
    best_c = None
    best_sc = -1.0
    is_tall_frame = h >= 500
    is_real_scale = max(w, h) >= 600
    min_area = max(min(15000.0, 0.02 * img_area), 0.015 * img_area)
    min_short = min(100.0, max(16.0, 0.12 * float(min(w, h))))

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_s = max(float(rw), float(rh))
        short_s = max(1.0, min(float(rw), float(rh)))
        aspect = long_s / short_s
        if short_s < min_short or aspect > 6.5:
            continue
        rect_fill = area / max(1.0, float(rw) * float(rh))
        if rect_fill < 0.62:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if (w >= 1300 or is_tall_frame) and area > 0.65 * img_area:
            continue
        if is_tall_frame and bh >= int(0.88 * h) and (bx <= 5 or (bx + bw) >= w - 5):
            continue
        x1 = max(0, bx - 10)
        y1 = max(0, by - 10)
        x2 = min(w, bx + bw + 10)
        y2 = min(h, by + bh + 10)
        rim_support = float(np.count_nonzero(blue_rim[y1:y2, x1:x2])) / max(1.0, 2.0 * float(bw + bh))
        if bx <= 2 and by <= 2 and bw < 260 and rim_support < 1.2:
            continue
        if is_tall_frame and (bx <= 5 or (bx + bw) >= w - 5) and rim_support < 1.5 and rect_fill < 0.78:
            continue
        size_bonus = 1.0
        if is_real_scale:
            size_bonus = 1.5 if (170.0 <= short_s <= 380.0 and 220.0 <= long_s <= 1150.0) else 0.7
        valid.append((c, area, rect_fill, rim_support))
        sc = area * (rect_fill ** 2) * (0.4 + min(3.0, rim_support)) * size_bonus
        if sc > best_sc:
            best_sc = sc
            best_c = c
    return best_c, valid


def _extract_workpiece_contour(img: np.ndarray, mode: str):
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_area = float(h * w)
    is_real_scale = max(w, h) >= 600

    if mode == "bright_white":
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        thr = min(225, max(180, int(float(np.median(border)) - 30.0)))
        mask = (gray < thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = found[0] if len(found) == 2 else found[1]
        min_area = max(min(4000.0, 0.03 * img_area), 0.02 * img_area)
        valid = [c for c in cnts if float(cv2.contourArea(c)) >= min_area]
        if not valid:
            return None, False
        main = max(valid, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(main)
        long_s = max(float(rw), float(rh))
        short_s = max(1.0, min(float(rw), float(rh)))
        rect_fill = float(cv2.contourArea(main)) / max(1.0, float(rw) * float(rh))
        areas = sorted((float(cv2.contourArea(c)) for c in valid), reverse=True)
        is_multi = (len(areas) >= 2 and areas[1] > 0.25 * areas[0]) or (
            is_real_scale and long_s > 1100.0 and ((long_s / short_s) > 4.0 or rect_fill < 0.72)
        )
        return main, is_multi

    if len(img.shape) == 3 and img.shape[2] >= 3:
        b_ch, _, r_ch = cv2.split(img[:, :, :3])
    else:
        b_ch, r_ch = gray, gray

    med_g = cv2.medianBlur(gray, 11)
    med_b = cv2.medianBlur(b_ch, 11)
    border_g = np.concatenate([med_g[0, :], med_g[-1, :], med_g[:, 0], med_g[:, -1]])
    border_b = np.concatenate([med_b[0, :], med_b[-1, :], med_b[:, 0], med_b[:, -1]])
    bg_gray = min(float(np.percentile(border_g, 25)), float(np.percentile(med_g, 20)))
    bg_blue = min(float(np.percentile(border_b, 25)), float(np.percentile(med_b, 20)))

    blue_diff = b_ch.astype(np.int16) - r_ch.astype(np.int16)
    blue_rim = ((blue_diff >= 8) & (gray > (bg_gray + 12.0))).astype(np.uint8) * 255
    blue_rim = cv2.morphologyEx(blue_rim, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

    rim_closed = cv2.morphologyEx(blue_rim, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    found_r = cv2.findContours(rim_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rcnts = found_r[0] if len(found_r) == 2 else found_r[1]
    rim_filled = np.zeros((h, w), dtype=np.uint8)
    rim_min_area = max(min(12000.0, 0.02 * img_area), 0.012 * img_area)
    for rc in rcnts:
        if float(cv2.contourArea(rc)) >= rim_min_area:
            cv2.drawContours(rim_filled, [rc], -1, 255, thickness=cv2.FILLED)
    rim_filled = cv2.morphologyEx(rim_filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    best_c, valid_meta = _score_dark_candidates(rim_filled, blue_rim, w, h, img_area)

    if best_c is None:
        delta = 10.0 if bg_gray < 16.0 else 9.0
        body = ((med_g > (bg_gray + delta)) | (med_b > (bg_blue + delta))).astype(np.uint8) * 255
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        best_c, valid_meta = _score_dark_candidates(body, blue_rim, w, h, img_area)

    if best_c is None:
        return None, False

    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(body_mask, [best_c], -1, 255, thickness=cv2.FILLED)
    near_body = cv2.dilate(body_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    bright_rim = ((gray > (bg_gray + 26.0)) | (blue_diff >= 10)).astype(np.uint8) * 255
    bright_rim_clean = cv2.morphologyEx(bright_rim, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    refined = cv2.bitwise_or(body_mask, cv2.bitwise_and(bright_rim_clean, near_body))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    found_2 = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rcnts2 = found_2[0] if len(found_2) == 2 else found_2[1]
    main = max(rcnts2, key=cv2.contourArea) if rcnts2 else best_c

    (_, _), (rw, rh), _ = cv2.minAreaRect(main)
    long_s = max(float(rw), float(rh))
    short_s = max(1.0, min(float(rw), float(rh)))
    rect_fill = float(cv2.contourArea(main)) / max(1.0, float(rw) * float(rh))
    strong_parts = [m for m in valid_meta if m[2] >= 0.72 and m[3] >= 1.5]
    best_area = float(cv2.contourArea(best_c))
    second_strong = sorted((m[1] for m in strong_parts), reverse=True)[1] if len(strong_parts) >= 2 else 0.0
    is_multi = (
        is_real_scale and long_s > 1060.0 and ((long_s / short_s) > 3.6 or rect_fill < 0.80)
    ) or (second_strong > 0.30 * best_area)
    return main, is_multi


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """发蓝正面分文件夹前处理：拦截纯黑异常帧 + 仅对未裁剪大图执行紧致 ROI 裁剪（已裁剪与多件图零拷贝透传）。"""
    img = inputs["image"]
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    p99_luma = float(np.percentile(gray, 99))

    black_thr = _p_float(params, "black_frame_luma_thresh", 10.0)
    black_p99_thr = _p_float(params, "black_frame_p99_thresh", 35.0)
    if mean_luma < black_thr and p99_luma < black_p99_thr:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {
                "is_black_frame": True,
                "roi_applied": False,
                "mean_luma": round(mean_luma, 2),
                "p99_luma": round(p99_luma, 2),
            },
        }

    bright_bg_thr = _p_float(params, "bright_bg_thresh", 180.0)
    min_trigger_h = _p_int(params, "min_trigger_height", 420)
    min_trigger_w = _p_int(params, "min_trigger_width", 1150)
    max_fg_frac = _p_float(params, "max_fg_area_frac", 0.55)
    max_crop_frac = _p_float(params, "max_crop_area_frac", 0.82)
    pad_x = max(0, _p_int(params, "pad_x", 28))
    pad_y = max(0, _p_int(params, "pad_y", 24))
    min_roi_w = max(16, _p_int(params, "min_roi_w", 64))
    min_roi_h = max(16, _p_int(params, "min_roi_h", 32))

    rel_path = getattr(ctx, "rel_path", "") or ""
    mode, cam_hint, bp50 = _detect_camera_mode(img, rel_path, bright_bg_thr)
    cnt, is_multi = _extract_workpiece_contour(img, mode)

    if cnt is not None and not is_multi:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        fg_area_frac = float(bw * bh) / float(max(1, w * h))
        x1 = max(0, bx - pad_x)
        y1 = max(0, by - pad_y)
        x2 = min(w, bx + bw + pad_x)
        y2 = min(h, by + bh + pad_y)
        rw, rh = x2 - x1, y2 - y1
        crop_area_frac = float(rw * rh) / float(max(1, w * h))
        needs_crop = (
            h >= min_trigger_h or w >= min_trigger_w or fg_area_frac < max_fg_frac
        ) and crop_area_frac < max_crop_frac
        if needs_crop and rw >= min_roi_w and rh >= min_roi_h:
            cropped, coord_tf = tm_cv.roi_crop(img, x1, y1, x2, y2)
            return {
                "image": cropped,
                "coord_transform": coord_tf,
                "boxes": [],
                "max_score": 0.0,
                "scalars": {
                    "is_black_frame": False,
                    "roi_applied": True,
                    "is_multipart": False,
                    "camera_mode": mode,
                    "camera_hint": cam_hint,
                    "mean_luma": round(mean_luma, 2),
                    "border_p50": round(bp50, 1),
                    "roi_w": int(cropped.shape[1]),
                    "roi_h": int(cropped.shape[0]),
                },
            }

    return {
        "boxes": [],
        "max_score": 0.0,
        "scalars": {
            "is_black_frame": False,
            "roi_applied": False,
            "is_multipart": bool(is_multi),
            "camera_mode": mode,
            "camera_hint": cam_hint,
            "mean_luma": round(mean_luma, 2),
            "border_p50": round(bp50, 1),
        },
    }
`,
  },
  {
    key: "blued_plane_rectify",
    name: "发蓝正面分文件夹仿射旋转摆正 + 紧致外接裁剪",
    category: "preprocess",
    badge: "发蓝正面 · 仿射矫正",
    description:
      "在图片进入 DINOv2 前按文件夹成像特性提取磁条外轮廓（暗场去玻璃盘划痕取蓝白发光边框、明场反阈值取主体，多件图安全保护），执行 2D 仿射旋正 + 留 10px 边距紧致裁剪并输出标准 3×3 coord_transform，下游 DINOv2 框与热力图自动逆矩阵还原回原图。",
    recommendedOutputs: ["image", "max_score", "box_count"],
    defaultUserParams: {
      bright_bg_thresh: 180.0,
      pad_px: 10,
      max_angle_deg: 15.0,
      min_angle_deg: 0.15,
    },
    code: `import math

import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def _detect_camera_mode(img: np.ndarray, rel_path: str, bright_bg_thr: float) -> tuple[str, str, float]:
    rp = str(rel_path or "").lower()
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bp50 = float(np.median(border))
    if "camera_13" in rp:
        return "bright_white", "camera_13", bp50
    if "camera_14" in rp:
        return "bright_white", "camera_14", bp50
    if "camera_11" in rp:
        return "dark_blue_rim", "camera_11", bp50
    if "camera_12" in rp:
        return "dark_blue_rim", "camera_12", bp50
    if bp50 >= bright_bg_thr:
        return "bright_white", "auto_bright", bp50
    return "dark_blue_rim", "auto_dark", bp50


def _score_dark_candidates(mask: np.ndarray, blue_rim: np.ndarray, w: int, h: int, img_area: float):
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if len(found) == 2 else found[1]
    valid = []
    best_c = None
    best_sc = -1.0
    is_tall_frame = h >= 500
    is_real_scale = max(w, h) >= 600
    min_area = max(min(15000.0, 0.02 * img_area), 0.015 * img_area)
    min_short = min(100.0, max(16.0, 0.12 * float(min(w, h))))

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_s = max(float(rw), float(rh))
        short_s = max(1.0, min(float(rw), float(rh)))
        aspect = long_s / short_s
        if short_s < min_short or aspect > 6.5:
            continue
        rect_fill = area / max(1.0, float(rw) * float(rh))
        if rect_fill < 0.62:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if (w >= 1300 or is_tall_frame) and area > 0.65 * img_area:
            continue
        if is_tall_frame and bh >= int(0.88 * h) and (bx <= 5 or (bx + bw) >= w - 5):
            continue
        x1 = max(0, bx - 10)
        y1 = max(0, by - 10)
        x2 = min(w, bx + bw + 10)
        y2 = min(h, by + bh + 10)
        rim_support = float(np.count_nonzero(blue_rim[y1:y2, x1:x2])) / max(1.0, 2.0 * float(bw + bh))
        if bx <= 2 and by <= 2 and bw < 260 and rim_support < 1.2:
            continue
        if is_tall_frame and (bx <= 5 or (bx + bw) >= w - 5) and rim_support < 1.5 and rect_fill < 0.78:
            continue
        size_bonus = 1.0
        if is_real_scale:
            size_bonus = 1.5 if (170.0 <= short_s <= 380.0 and 220.0 <= long_s <= 1150.0) else 0.7
        valid.append((c, area, rect_fill, rim_support))
        sc = area * (rect_fill ** 2) * (0.4 + min(3.0, rim_support)) * size_bonus
        if sc > best_sc:
            best_sc = sc
            best_c = c
    return best_c, valid


def _extract_workpiece(img: np.ndarray, mode: str):
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_area = float(h * w)
    is_real_scale = max(w, h) >= 600

    if mode == "bright_white":
        bg_bgr = (255, 255, 255)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        thr = min(225, max(180, int(float(np.median(border)) - 30.0)))
        mask = (gray < thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = found[0] if len(found) == 2 else found[1]
        min_area = max(min(4000.0, 0.03 * img_area), 0.02 * img_area)
        valid = [c for c in cnts if float(cv2.contourArea(c)) >= min_area]
        if not valid:
            return None, bg_bgr, False
        main = max(valid, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(main)
        long_s = max(float(rw), float(rh))
        short_s = max(1.0, min(float(rw), float(rh)))
        rect_fill = float(cv2.contourArea(main)) / max(1.0, float(rw) * float(rh))
        areas = sorted((float(cv2.contourArea(c)) for c in valid), reverse=True)
        is_multi = (len(areas) >= 2 and areas[1] > 0.25 * areas[0]) or (
            is_real_scale and long_s > 1100.0 and ((long_s / short_s) > 4.0 or rect_fill < 0.72)
        )
        return main, bg_bgr, is_multi

    if len(img.shape) == 3 and img.shape[2] >= 3:
        b_ch, _, r_ch = cv2.split(img[:, :, :3])
        border_bgr = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]], axis=0)
        bg_bgr = (
            int(round(float(np.percentile(border_bgr[:, 0], 25)))),
            int(round(float(np.percentile(border_bgr[:, 1], 25)))),
            int(round(float(np.percentile(border_bgr[:, 2], 25)))),
        )
    else:
        b_ch, r_ch = gray, gray
        b_val = int(round(float(np.percentile(gray, 20))))
        bg_bgr = (b_val, b_val, b_val)

    med_g = cv2.medianBlur(gray, 11)
    med_b = cv2.medianBlur(b_ch, 11)
    border_g = np.concatenate([med_g[0, :], med_g[-1, :], med_g[:, 0], med_g[:, -1]])
    border_b = np.concatenate([med_b[0, :], med_b[-1, :], med_b[:, 0], med_b[:, -1]])
    bg_gray = min(float(np.percentile(border_g, 25)), float(np.percentile(med_g, 20)))
    bg_blue = min(float(np.percentile(border_b, 25)), float(np.percentile(med_b, 20)))

    blue_diff = b_ch.astype(np.int16) - r_ch.astype(np.int16)
    blue_rim = ((blue_diff >= 8) & (gray > (bg_gray + 12.0))).astype(np.uint8) * 255
    blue_rim = cv2.morphologyEx(blue_rim, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

    rim_closed = cv2.morphologyEx(blue_rim, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    found_r = cv2.findContours(rim_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rcnts = found_r[0] if len(found_r) == 2 else found_r[1]
    rim_filled = np.zeros((h, w), dtype=np.uint8)
    rim_min_area = max(min(12000.0, 0.02 * img_area), 0.012 * img_area)
    for rc in rcnts:
        if float(cv2.contourArea(rc)) >= rim_min_area:
            cv2.drawContours(rim_filled, [rc], -1, 255, thickness=cv2.FILLED)
    rim_filled = cv2.morphologyEx(rim_filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    best_c, valid_meta = _score_dark_candidates(rim_filled, blue_rim, w, h, img_area)

    if best_c is None:
        delta = 10.0 if bg_gray < 16.0 else 9.0
        body = ((med_g > (bg_gray + delta)) | (med_b > (bg_blue + delta))).astype(np.uint8) * 255
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        best_c, valid_meta = _score_dark_candidates(body, blue_rim, w, h, img_area)

    if best_c is None:
        return None, bg_bgr, False

    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(body_mask, [best_c], -1, 255, thickness=cv2.FILLED)
    near_body = cv2.dilate(body_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    bright_rim = ((gray > (bg_gray + 26.0)) | (blue_diff >= 10)).astype(np.uint8) * 255
    bright_rim_clean = cv2.morphologyEx(bright_rim, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    refined = cv2.bitwise_or(body_mask, cv2.bitwise_and(bright_rim_clean, near_body))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    found_2 = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rcnts2 = found_2[0] if len(found_2) == 2 else found_2[1]
    main = max(rcnts2, key=cv2.contourArea) if rcnts2 else best_c

    (_, _), (rw, rh), _ = cv2.minAreaRect(main)
    long_s = max(float(rw), float(rh))
    short_s = max(1.0, min(float(rw), float(rh)))
    rect_fill = float(cv2.contourArea(main)) / max(1.0, float(rw) * float(rh))
    strong_parts = [m for m in valid_meta if m[2] >= 0.72 and m[3] >= 1.5]
    best_area = float(cv2.contourArea(best_c))
    second_strong = sorted((m[1] for m in strong_parts), reverse=True)[1] if len(strong_parts) >= 2 else 0.0
    is_multi = (
        is_real_scale and long_s > 1060.0 and ((long_s / short_s) > 3.6 or rect_fill < 0.80)
    ) or (second_strong > 0.30 * best_area)
    return main, bg_bgr, is_multi


def _estimate_robust_angle(cnt: np.ndarray, max_angle_deg: float) -> tuple[tuple[float, float], float]:
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
    if rw < rh:
        long_s, short_s = float(rh), float(rw)
        tilt_deg = float(ang) - 90.0
    else:
        long_s, short_s = float(rw), float(rh)
        tilt_deg = float(ang)
    while tilt_deg > 45.0:
        tilt_deg -= 90.0
    while tilt_deg < -45.0:
        tilt_deg += 90.0

    # Short/broken shards may have a slanted fracture edge; use weighted median of hull edges within max_angle_deg.
    if long_s / max(1.0, short_s) < 1.8:
        hull = cv2.convexHull(cnt).reshape(-1, 2)
        cand_angles = []
        cand_weights = []
        n = len(hull)
        for i in range(n):
            p1 = hull[i]
            p2 = hull[(i + 1) % n]
            dx = float(p2[0] - p1[0])
            dy = float(p2[1] - p1[1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 30.0:
                continue
            a = math.degrees(math.atan2(dy, dx))
            while a > 45.0:
                a -= 90.0
            while a < -45.0:
                a += 90.0
            if abs(a) <= max_angle_deg:
                cand_angles.append(a)
                cand_weights.append(seg_len)
        if cand_angles:
            order = np.argsort(cand_angles)
            cw = np.cumsum([cand_weights[i] for i in order])
            mid_idx = int(np.searchsorted(cw, 0.5 * float(cw[-1])))
            tilt_deg = float(cand_angles[order[min(mid_idx, len(order) - 1)]])
        elif abs(tilt_deg) > max_angle_deg:
            tilt_deg = 0.0

    if abs(tilt_deg) > max_angle_deg:
        tilt_deg = 0.0
    return (float(cx), float(cy)), float(tilt_deg)


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """发蓝正面目标对象矫正（进 DINOv2 前）：按文件夹成像特性提取工件轮廓，做 2D 仿射旋转摆正 + 紧致外接裁剪并输出可逆 3×3 变换矩阵。"""
    img = inputs["image"]
    bright_bg_thr = _p_float(params, "bright_bg_thresh", 180.0)
    pad_px = max(0, _p_int(params, "pad_px", 10))
    max_angle_deg = max(1.0, _p_float(params, "max_angle_deg", 15.0))
    min_angle_deg = max(0.0, _p_float(params, "min_angle_deg", 0.15))

    rel_path = getattr(ctx, "rel_path", "") or ""
    mode, cam_hint, bp50 = _detect_camera_mode(img, rel_path, bright_bg_thr)
    cnt, bg_bgr, is_multi = _extract_workpiece(img, mode)

    if cnt is None or is_multi:
        # Emit input image verbatim without extra coord_transform so upstream ROI transform (if any) is preserved cleanly.
        return {
            "image": img,
            "boxes": [],
            "max_score": 0.0,
            "scalars": {
                "rectified": False,
                "is_multipart": bool(is_multi),
                "domain_subgroup": "multipart" if is_multi else "",
                "camera_mode": mode,
                "camera_hint": cam_hint,
                "border_p50": round(bp50, 1),
                "tilt_deg": 0.0,
            },
        }

    (cx, cy), tilt_deg = _estimate_robust_angle(cnt, max_angle_deg=max_angle_deg)
    applied_angle = 0.0 if abs(tilt_deg) < min_angle_deg else tilt_deg

    m = cv2.getRotationMatrix2D((cx, cy), applied_angle, 1.0)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    rot_pts = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)]) @ m.T
    min_x = float(np.min(rot_pts[:, 0])) - float(pad_px)
    max_x = float(np.max(rot_pts[:, 0])) + float(pad_px)
    min_y = float(np.min(rot_pts[:, 1])) - float(pad_px)
    max_y = float(np.max(rot_pts[:, 1])) + float(pad_px)

    out_w = max(32, int(math.ceil(max_x - min_x)))
    out_h = max(32, int(math.ceil(max_y - min_y)))
    m[0, 2] -= min_x
    m[1, 2] -= min_y

    rect_img, coord_tf = tm_cv.warp_affine(
        img,
        m,
        dsize=(out_w, out_h),
        border_mode=cv2.BORDER_CONSTANT,
        border_value=bg_bgr,
    )
    return {
        "image": rect_img,
        "coord_transform": coord_tf,
        "boxes": [],
        "max_score": 0.0,
        "scalars": {
            "rectified": True,
            "is_multipart": False,
            "camera_mode": mode,
            "camera_hint": cam_hint,
            "border_p50": round(bp50, 1),
            "tilt_deg": round(tilt_deg, 2),
            "applied_angle_deg": round(applied_angle, 2),
            "rect_w": int(rect_img.shape[1]),
            "rect_h": int(rect_img.shape[0]),
        },
    }
`,
  },
  {
    key: "blued_plane_bg_box_filter",
    name: "发蓝正面双模态空背景偏移框后滤（明场白底 + 暗场玻璃盘）",
    category: "postprocess",
    badge: "发蓝正面 · 背景后滤",
    description:
      "按相机文件夹/边框亮度自动区分明场白底与暗场黑底玻璃盘：明场滤除纯白低方差空背景偏移框，暗场基于去划痕膨胀工件前景掩码滤除玻璃盘划痕及纯黑背景偏移框，并保护边缘倒角崩缺候选框不被误删。",
    recommendedOutputs: ["boxes", "max_score", "box_count"],
    defaultUserParams: {
      bright_bg_thresh: 180.0,
      white_luma_thresh: 235.0,
      white_frac_thresh: 0.88,
      std_thresh: 18.0,
      fg_luma_thresh: 220.0,
      max_fg_overlap: 0.15,
      edge_protect_pad: 6,
      close_ksize: 9,
    },
    code: `import cv2
import numpy as np
import tm_cv


def _p_float(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _p_int(params: dict, key: str, default: int) -> int:
    val = params.get(key)
    if val is None or val == "":
        return default
    return int(round(float(val)))


def _box_float(box: dict, key: str, default: float = 0.0) -> float:
    val = box.get(key)
    if val is None or val == "":
        return default
    return float(val)


def _detect_camera_mode(img: np.ndarray, rel_path: str, bright_bg_thr: float) -> tuple[str, float]:
    rp = str(rel_path or "").lower()
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bp50 = float(np.median(border))
    if "camera_13" in rp or "camera_14" in rp:
        return "bright_white", bp50
    if "camera_11" in rp or "camera_12" in rp:
        return "dark_blue_rim", bp50
    return ("bright_white" if bp50 >= bright_bg_thr else "dark_blue_rim"), bp50


def _build_dark_part_mask(img: np.ndarray, edge_pad: int) -> np.ndarray | None:
    h, w = img.shape[:2]
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_area = float(h * w)
    if len(img.shape) == 3 and img.shape[2] >= 3:
        b_ch, _, r_ch = cv2.split(img[:, :, :3])
    else:
        b_ch, r_ch = gray, gray

    med_g = cv2.medianBlur(gray, 11)
    med_b = cv2.medianBlur(b_ch, 11)
    border_g = np.concatenate([med_g[0, :], med_g[-1, :], med_g[:, 0], med_g[:, -1]])
    border_b = np.concatenate([med_b[0, :], med_b[-1, :], med_b[:, 0], med_b[:, -1]])
    bg_gray = min(float(np.percentile(border_g, 25)), float(np.percentile(med_g, 20)))
    bg_blue = min(float(np.percentile(border_b, 25)), float(np.percentile(med_b, 20)))
    blue_diff = b_ch.astype(np.int16) - r_ch.astype(np.int16)
    blue_rim = ((blue_diff >= 8) & (gray > (bg_gray + 12.0))).astype(np.uint8) * 255
    blue_rim = cv2.morphologyEx(blue_rim, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

    rim_closed = cv2.morphologyEx(blue_rim, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    found_r = cv2.findContours(rim_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rcnts = found_r[0] if len(found_r) == 2 else found_r[1]
    rim_filled = np.zeros((h, w), dtype=np.uint8)
    rim_min_area = max(min(12000.0, 0.02 * img_area), 0.012 * img_area)
    for rc in rcnts:
        if float(cv2.contourArea(rc)) >= rim_min_area:
            cv2.drawContours(rim_filled, [rc], -1, 255, thickness=cv2.FILLED)
    rim_filled = cv2.morphologyEx(rim_filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    delta = 10.0 if bg_gray < 16.0 else 9.0
    body = ((med_g > (bg_gray + delta)) | (med_b > (bg_blue + delta))).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))

    is_tall_frame = h >= 500
    min_area = max(min(15000.0, 0.02 * img_area), 0.015 * img_area)
    min_short = min(100.0, max(16.0, 0.12 * float(min(w, h))))

    def collect_valid(m: np.ndarray) -> list:
        found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = found[0] if len(found) == 2 else found[1]
        out = []
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < min_area:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            short_s = max(1.0, min(float(rw), float(rh)))
            if short_s < min_short:
                continue
            rect_fill = area / max(1.0, float(rw) * float(rh))
            if rect_fill < 0.55:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if (w >= 1300 or is_tall_frame) and area > 0.65 * img_area:
                continue
            if is_tall_frame and bh >= int(0.88 * h) and (bx <= 5 or (bx + bw) >= w - 5):
                continue
            x1 = max(0, bx - 10)
            y1 = max(0, by - 10)
            x2 = min(w, bx + bw + 10)
            y2 = min(h, by + bh + 10)
            rim_support = float(np.count_nonzero(blue_rim[y1:y2, x1:x2])) / max(1.0, 2.0 * float(bw + bh))
            if bx <= 2 and by <= 2 and bw < 260 and rim_support < 1.2:
                continue
            if is_tall_frame and (bx <= 5 or (bx + bw) >= w - 5) and rim_support < 1.5 and rect_fill < 0.78:
                continue
            out.append(c)
        return out

    valid = collect_valid(rim_filled)
    if not valid:
        valid = collect_valid(body)
    if not valid:
        return None
    part_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(part_mask, valid, -1, 255, thickness=cv2.FILLED)
    if edge_pad > 0:
        k = (edge_pad * 2) | 1
        part_mask = cv2.dilate(part_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return part_mask


def run(inputs: dict, params: dict, ctx: tm_cv.Context) -> dict:
    """发蓝正面双模态空背景偏移框后滤：明场滤纯白空背景偏移框，暗场滤纯黑/玻璃盘划痕区空背景偏移框。"""
    img = inputs["image"]
    boxes = list(inputs.get("boxes") or [])
    if not boxes:
        return {
            "boxes": [],
            "max_score": 0.0,
            "scalars": {"kept_count": 0, "dropped_bg": 0},
        }

    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    bright_bg_thr = _p_float(params, "bright_bg_thresh", 180.0)
    luma_thr = _p_float(params, "white_luma_thresh", 235.0)
    frac_thr = _p_float(params, "white_frac_thresh", 0.88)
    std_thr = _p_float(params, "std_thresh", 18.0)
    fg_luma_thr = _p_float(params, "fg_luma_thresh", 220.0)
    max_fg_overlap = _p_float(params, "max_fg_overlap", 0.15)
    edge_pad = max(0, _p_int(params, "edge_protect_pad", 6))
    close_ksize = _p_int(params, "close_ksize", 9)

    rel_path = getattr(ctx, "rel_path", "") or ""
    mode, _ = _detect_camera_mode(img, rel_path, bright_bg_thr)

    part_mask = None
    dark_mask_computed = False
    kept: list[dict] = []
    dropped = 0
    for b in boxes:
        bx1 = _box_float(b, "x1", 0.0)
        by1 = _box_float(b, "y1", 0.0)
        bx2 = _box_float(b, "x2", 0.0)
        by2 = _box_float(b, "y2", 0.0)
        if bx1 > bx2:
            bx1, bx2 = bx2, bx1
        if by1 > by2:
            by1, by2 = by2, by1
        x1 = max(0, min(w - 1, int(round(bx1))))
        y1 = max(0, min(h - 1, int(round(by1))))
        x2 = max(x1 + 1, min(w, int(round(bx2))))
        y2 = max(y1 + 1, min(h, int(round(by2))))
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            dropped += 1
            continue

        if mode == "bright_white":
            white_frac = float(np.mean(patch > luma_thr))
            luma_std = float(np.std(patch))
            if white_frac > frac_thr and luma_std < std_thr:
                if part_mask is None:
                    fg_bin = (gray < fg_luma_thr).astype(np.uint8) * 255
                    if close_ksize >= 3:
                        k = close_ksize | 1
                        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
                    found = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contours = found[0] if len(found) == 2 else found[1]
                    part_mask = np.zeros((h, w), dtype=np.uint8)
                    min_area = max(16, int(0.0005 * h * w))
                    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
                    if valid:
                        cv2.drawContours(part_mask, valid, -1, 255, thickness=cv2.FILLED)
                    if edge_pad > 0:
                        kp = (edge_pad * 2) | 1
                        part_mask = cv2.dilate(part_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kp, kp)))
                fg_overlap = float(np.mean(part_mask[y1:y2, x1:x2] > 0))
                if fg_overlap < max_fg_overlap:
                    dropped += 1
                    continue
        else:
            if not dark_mask_computed:
                part_mask = _build_dark_part_mask(img, edge_pad)
                dark_mask_computed = True
            if part_mask is not None:
                fg_overlap = float(np.mean(part_mask[y1:y2, x1:x2] > 0))
                if fg_overlap < max_fg_overlap:
                    dropped += 1
                    continue

        kept.append(dict(b))

    max_sc = max((_box_float(b, "score", 0.0) for b in kept), default=0.0)
    return {
        "boxes": kept,
        "max_score": round(max_sc, 4),
        "scalars": {
            "kept_count": len(kept),
            "dropped_bg": dropped,
            "camera_mode": mode,
        },
    }
`,
  },
]

export function findOpenCVTemplate(key: string): OpenCVCodeTemplate | undefined {
  return OPENCV_CODE_TEMPLATES.find((t) => t.key === key)
}

export const DEFAULT_OPENCV_PARAMS: Record<string, unknown> = {
  template_key: "passthrough",
  code: DEFAULT_OPENCV_STARTER_CODE,
  user_params: {},
  timeout_seconds: 30,
  default_label: "defect",
}
