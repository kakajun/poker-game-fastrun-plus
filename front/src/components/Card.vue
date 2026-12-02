<script setup lang="ts">
import { computed } from 'vue';
import type { Card } from '../types';
import cardSprite from '../assets/cards-sprite.jpg';

const props = defineProps<{
  card: Card;
  isSelected?: boolean;
  size?: 'small' | 'normal' | 'large' | 'played';
  isHidden?: boolean; // For opponent cards (back of card)
}>();

// 牌高由 CSS 变量控制（横屏时按舞台高度缩放），宽度由雪碧图比例自动推出
const sizeHeight = computed(() => {
  switch (props.size) {
    case 'small': return 'var(--card-h-small)';
    case 'played': return 'var(--card-h-played)';
    case 'large': return 'var(--card-h-large)';
    default: return 'var(--card-h-normal)'; // normal
  }
});

const emit = defineEmits<{
  (e: 'click'): void;
}>();

// 雪碧图为 13 列 × 5 行，格子编号从左上角 1 开始。
// 单格 116×159 px，横向步长 118 px、纵向步长 161 px（含 2 px 间隔）。
const SPRITE_WIDTH = 1550;
const SPRITE_HEIGHT = 809;
const CELL_WIDTH = 116;
const CELL_HEIGHT = 159;
const STEP_X = 118;
const STEP_Y = 161;
// 雪碧图最外圈有 2px 留白，格子实际从 (2,2) 开始
const PAD_X = 2;
const PAD_Y = 2;
const BACK_CELL = 5;
// 雪碧图每张牌自带圆角，圆角外侧那圈是图的白色底，直接贴上去四角会有白点。
// 四角的白块落在格子左上 [0,3]² 这一小块（圆弧在 (3,3) 处相切），
// 所以四周各裁 4px 就够，既能切掉白边又几乎不碰牌面内容。
const TRIM = 3;
const SCALE_X = CELL_WIDTH / (CELL_WIDTH - TRIM * 2);
const SCALE_Y = CELL_HEIGHT / (CELL_HEIGHT - TRIM * 2);

// 每个点数对应的四张牌在雪碧图中的格子编号，顺序对应后端 id % 4（♠ / ♥ / ♣ / ♦）。
// 后端只有点数概念，同一数值的 4 个 ID 用不同花色区分显示。
const CELL_BY_RANK: Record<number, readonly [number, number, number, number]> = {
  3:  [19, 34, 48, 33],
  4:  [18, 32, 47, 22],
  5:  [17, 31, 46, 11],
  6:  [16, 30, 45, 4],
  7:  [15, 29, 43, 3],
  8:  [14, 28, 42, 2],
  9:  [13, 27, 41, 1],
  10: [12, 26, 40, 54],
  11: [10, 25, 39, 53],
  12: [9, 24, 38, 52],
  13: [8, 23, 37, 51],
  14: [21, 36, 50, 55],
  15: [20, 35, 49, 44],
};

const cell = computed(() => {
  if (props.isHidden) return BACK_CELL;

  const id = Number(props.card.id);
  // 后端 ID = (点数序号) * 4 + 同点数序号；点数序号 0 对应 3。
  const rank = Math.floor(id / 4) + 3;
  const variant = ((id % 4) + 4) % 4;
  return CELL_BY_RANK[rank]?.[variant] ?? CELL_BY_RANK[3][0];
});

const spriteStyle = computed(() => {
  const index = cell.value - 1;
  const col = index % 13;
  const row = Math.floor(index / 13);

  // 背景放大到「整张图 / 单格」的倍数，再按百分比定位到对应格子。
  // 注意要算上雪碧图的 2px 外边距，否则会带出相邻行的内容。
  const posX = (PAD_X + col * STEP_X) / (SPRITE_WIDTH - CELL_WIDTH) * 100;
  const posY = (PAD_Y + row * STEP_Y) / (SPRITE_HEIGHT - CELL_HEIGHT) * 100;

  return {
    backgroundImage: `url("${cardSprite}")`,
    backgroundSize: `${SPRITE_WIDTH / CELL_WIDTH * 100}% ${SPRITE_HEIGHT / CELL_HEIGHT * 100}%`,
    backgroundPosition: `${posX}% ${posY}%`,
  };
});

const handleClick = () => {
  if (!props.isHidden) {
    emit('click');
  }
};
</script>

<template>
  <div
    class="relative overflow-hidden transition-transform duration-200 select-none cursor-pointer hover:-translate-y-2"
    :class="isSelected ? '-translate-y-6' : ''"
    :style="{ height: sizeHeight, aspectRatio: `${CELL_WIDTH} / ${CELL_HEIGHT}` }"
    @click="handleClick"
  >
    <div
      class="absolute bg-no-repeat"
      :style="{
        ...spriteStyle,
        width: `${SCALE_X * 100}%`,
        height: `${SCALE_Y * 100}%`,
        left: `${-(SCALE_X - 1) * 50}%`,
        top: `${-(SCALE_Y - 1) * 50}%`,
      }"
      role="img"
      :aria-label="isHidden ? 'Card back' : `Card ${card.rank}`"
      draggable="false"
    />
    <!-- 裁边时连雪碧图自带的描边一起裁掉了，这里补一圈细边，叠牌时能分清每张 -->
    <div class="absolute inset-0 pointer-events-none rounded-[1px]" :style="{ boxShadow: 'inset 0 0 0 1px rgba(15, 23, 42, 0.45)' }" />
  </div>
</template>
