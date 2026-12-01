import type { ReactNode } from "react"

import type { DatasetImage } from "@/features/datasets/api"
import { DatasetThumbnail } from "@/features/datasets/dataset-thumbnail"
import { useSingleDoubleClick } from "@/features/prelabel/components/click-disambiguator"
import { cn } from "@/lib/utils"

export type PrelabelImagePickerGridProps = {
  images: DatasetImage[]
  /** 单击缩略图触发（例如勾选 OK 正样本或切换当前测试图）。 */
  onSelect: (image: DatasetImage, index: number) => void
  /** 双击缩略图或点击放大按钮触发（全屏查看大图）。 */
  onPreview: (image: DatasetImage, index: number) => void
  /** 外层滚动容器的高度限制类名，例如 `max-h-96`、`max-h-52`。 */
  maxHeightClassName?: string
  /** 滚动容器额外样式（圆角、内边距等）。 */
  scrollClassName?: string
  /** 内层 CSS Grid 的列数与间距类名，例如 `grid-cols-4 gap-2 sm:grid-cols-6 md:grid-cols-8`。 */
  gridClassName: string
  /** 每个缩略图格子的状态边框等额外样式。 */
  tileClassName?: (image: DatasetImage, index: number) => string
  /** 主点击按钮的无障碍标签。 */
  getSelectLabel?: (image: DatasetImage) => string
  /** 覆盖在缩略图上的角标、星标、文件名条或全屏按钮。 */
  renderOverlay?: (
    image: DatasetImage,
    index: number,
    openPreview: () => void
  ) => ReactNode
  /** 网格底部的附加内容（例如“加载更多”按钮）。 */
  footer?: ReactNode
}

/**
 * 智能预标注专用的可滚动缩略图选择网格。
 *
 * 布局要点：
 * 1. `max-h-*` 与 `overflow-y-auto` 只放在外层普通块级滚动容器上，绝不与
 *    `display: grid` 放在同一个元素上，避免 Chromium 在有 `max-height` 的网格上
 *    压缩行高导致 `aspect-square` 缩略图纵向互相重叠；
 * 2. 图片按钮使用 `absolute inset-0 size-full` 脱离网格项固有高度计算，即使遇到
 *    超高/超宽工业线扫图也能保证每一格严格呈 1:1 正方形且零重叠。
 */
export function PrelabelImagePickerGrid({
  images,
  onSelect,
  onPreview,
  maxHeightClassName = "max-h-96",
  scrollClassName,
  gridClassName,
  tileClassName,
  getSelectLabel,
  renderOverlay,
  footer,
}: PrelabelImagePickerGridProps) {
  const { handleClick, handleDoubleClick } = useSingleDoubleClick<number>()

  return (
    <div className="grid gap-2">
      <div
        data-slot="prelabel-picker-scroll"
        className={cn(
          "overflow-y-auto rounded-lg border p-2",
          maxHeightClassName,
          scrollClassName
        )}
      >
        <div
          data-slot="prelabel-picker-grid"
          className={cn("grid", gridClassName)}
        >
          {images.map((img, index) => {
            const openPreview = () => onPreview(img, index)
            return (
              <div
                key={img.id}
                data-slot="prelabel-picker-tile"
                className={cn(
                  "group relative aspect-square w-full overflow-hidden rounded-md border-2 bg-muted transition",
                  tileClassName?.(img, index)
                )}
              >
                <button
                  type="button"
                  onClick={(event) =>
                    handleClick(img.id, event.detail, () => onSelect(img, index))
                  }
                  onDoubleClick={() => handleDoubleClick(img.id, openPreview)}
                  title={`${img.file_name}（单击选择，双击全屏查看）`}
                  aria-label={getSelectLabel?.(img) ?? img.file_name}
                  className="absolute inset-0 block size-full cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
                >
                  <DatasetThumbnail
                    datasetId={img.dataset_id}
                    image={img}
                    fileName={img.file_name}
                    alt={img.file_name}
                    className="size-full object-cover"
                  />
                </button>
                {renderOverlay?.(img, index, openPreview)}
              </div>
            )
          })}
        </div>
      </div>
      {footer}
    </div>
  )
}
