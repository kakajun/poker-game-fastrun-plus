<script setup lang="ts">
import { computed } from 'vue';

// 跑得快 48 张：3~Q 各 4 张、K 4 张、A 3 张、2 1 张（没有大小王）
const RANKS: { rank: number; label: string }[] = [
  { rank: 3, label: '3' },
  { rank: 4, label: '4' },
  { rank: 5, label: '5' },
  { rank: 6, label: '6' },
  { rank: 7, label: '7' },
  { rank: 8, label: '8' },
  { rank: 9, label: '9' },
  { rank: 10, label: '10' },
  { rank: 11, label: 'J' },
  { rank: 12, label: 'Q' },
  { rank: 13, label: 'K' },
  { rank: 14, label: 'A' },
  { rank: 15, label: '2' },
];

const props = defineProps<{
  // 每个点数还没打出去的张数（三家手牌合计）
  counts: Record<number, number>;
  compact?: boolean;
}>();

const cells = computed(() =>
  RANKS.map((r) => ({ ...r, count: props.counts[r.rank] ?? 0 })),
);
</script>

<template>
  <div class="w-full flex justify-center">
    <div
      class="flex w-fit max-w-full overflow-hidden rounded-md bg-white/95 shadow-md ring-1 ring-black/15"
    >
      <div
        v-for="(cell, i) in cells"
        :key="cell.rank"
        class="flex flex-col items-center"
        :class="[i > 0 ? 'border-l border-gray-200' : '', compact ? 'w-[25px]' : 'w-[33px]']"
      >
        <div
          class="w-full text-center font-black text-gray-800 leading-none whitespace-nowrap"
          :class="compact ? 'text-[10px] py-[2px]' : 'text-[13px] py-[3px]'"
        >
          {{ cell.label }}
        </div>
        <div
          class="w-full text-center border-t border-gray-100 font-bold leading-none tabular-nums"
          :class="[
            compact ? 'text-[10px] py-[2px]' : 'text-[13px] py-[3px]',
            cell.count > 0 ? 'text-orange-500' : 'text-gray-300',
          ]"
        >
          {{ cell.count }}
        </div>
      </div>
    </div>
  </div>
</template>
