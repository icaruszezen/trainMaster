import { useEffect, useState } from "react"

export const DOUBLE_CLICK_DELAY_MS = 220

export type ClickDisambiguator<T> = {
  handleClick: (key: T, detail: number, onSingle: () => void) => void
  handleDoubleClick: (key: T, onDouble: () => void) => void
  cancel: () => void
}

/**
 * 区分缩略图单击（勾选 / 切换）与双击（全屏查看），避免双击时误触发两次单击或状态闪烁：
 * - 键盘触发（detail === 0）立即执行单击回调；
 * - 鼠标连续点击不同图片时，立即结算前一张的待执行单击，批量勾选 OK 正样本无延迟；
 * - 鼠标在阈值内双击同一张图片时，取消待执行的单击回调并触发全屏查看。
 */
export function createClickDisambiguator<T>(
  delayMs = DOUBLE_CLICK_DELAY_MS
): ClickDisambiguator<T> {
  let pending: {
    key: T
    timer: ReturnType<typeof setTimeout>
    run: () => void
  } | null = null

  const clearPending = () => {
    if (!pending) return
    clearTimeout(pending.timer)
    pending = null
  }

  const flushPending = () => {
    if (!pending) return
    const { timer, run } = pending
    clearTimeout(timer)
    pending = null
    run()
  }

  return {
    handleClick(key, detail, onSingle) {
      // 键盘 Enter / Space 触发的 click 事件 detail 为 0，直接执行。
      if (detail === 0) {
        if (pending && pending.key !== key) {
          flushPending()
        } else {
          clearPending()
        }
        onSingle()
        return
      }

      // 第二次及以上点击：属于双击序列，取消待执行的单击。
      if (detail >= 2) {
        if (pending && pending.key === key) {
          clearPending()
        }
        return
      }

      if (pending) {
        if (pending.key === key) {
          clearPending()
          return
        }
        flushPending()
      }

      const timer = setTimeout(() => {
        if (pending && pending.key === key) {
          pending = null
          onSingle()
        }
      }, delayMs)

      pending = { key, timer, run: onSingle }
    },

    handleDoubleClick(key, onDouble) {
      if (pending) {
        if (pending.key === key) {
          clearPending()
        } else {
          flushPending()
        }
      }
      onDouble()
    },

    cancel: clearPending,
  }
}

export function useSingleDoubleClick<T>(
  delayMs = DOUBLE_CLICK_DELAY_MS
): ClickDisambiguator<T> {
  const [disambiguator] = useState(() => createClickDisambiguator<T>(delayMs))

  useEffect(() => () => disambiguator.cancel(), [disambiguator])

  return disambiguator
}
