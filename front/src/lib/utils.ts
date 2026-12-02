import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"
import type { Card } from "../types"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/**
 * 同点数的牌上下交错摆放，重复牌一眼能数清。
 * 返回每张牌相对基准线的纵向像素偏移（第一张不动，后面依次向下、向上错开）。
 */
export function duplicateOffsets(cards: readonly Card[], step = 16): number[] {
  const seen = new Map<number, number>()

  return cards.map((card) => {
    const n = seen.get(card.rank) ?? 0
    seen.set(card.rank, n + 1)

    if (n === 0) return 0
    const layer = Math.ceil(n / 2)
    return (n % 2 === 1 ? 1 : -1) * layer * step
  })
}
