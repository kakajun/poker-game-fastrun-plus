import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"
import type { Card } from "../types"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** 一张牌在它所属「同点数分组」里的位置 */
export interface CardStack {
  /** 组内序号，0 = 同点数里的第一张 */
  layer: number
  /** 同点数的总张数 */
  groupSize: number
  /** 要向上抬几层：组内最后一张为 0，其余依次多抬一层，整组底边不越过基准线 */
  lift: number
  /** 是否本组第一张（决定横向是否再错开一格） */
  isFirst: boolean
  /** 本组第一张在整个数组里的下标：同组牌都对齐到这一列 */
  firstIndex: number
}

/**
 * 同点数的牌归为一组。
 * 调用方据此把同组牌横向收到同一列，再按 lift 纵向叠起来，
 * 于是「4 个 8」就是四张牌上下叠在一列里。
 */
export function stackGroups(cards: readonly Card[]): CardStack[] {
  const size = new Map<number, number>()
  for (const card of cards) size.set(card.rank, (size.get(card.rank) ?? 0) + 1)

  const seen = new Map<number, number>()
  const firstIndex = new Map<number, number>()

  return cards.map((card, index) => {
    const layer = seen.get(card.rank) ?? 0
    seen.set(card.rank, layer + 1)
    const groupSize = size.get(card.rank) ?? 1

    if (!firstIndex.has(card.rank)) firstIndex.set(card.rank, index)

    return {
      layer,
      groupSize,
      lift: groupSize - 1 - layer,
      isFirst: layer === 0,
      firstIndex: firstIndex.get(card.rank) ?? index,
    }
  })
}

/** 手牌横向占用的列数：同点数共用一列 */
export function slotCount(cards: readonly Card[]): number {
  return new Set(cards.map((card) => card.rank)).size
}
