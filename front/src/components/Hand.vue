
<script setup lang="ts">
import { ref, computed, watch, onBeforeUnmount } from 'vue';
import type { Card as CardType } from '../types';
import Card from './Card.vue';
import { stackGroups, slotCount } from '../lib/utils';
import { useStage } from '../composables/useStage';
import { sfx } from '../lib/sfx';

const props = defineProps<{
  cards: CardType[];
  isHuman?: boolean;
  isTurn?: boolean;
  /** 推荐出牌要自动选中的牌 id */
  pickIds?: string[];
  /** 当前推荐序号（1 起，0 表示还没推荐） */
  suggestCount?: number;
  /** 本轮推荐方案总数 */
  suggestTotal?: number;
}>();

const emit = defineEmits<{
  (e: 'play', cards: CardType[]): void;
  (e: 'pass'): void;
  (e: 'suggest'): void;
}>();

const selectedCards = ref<Set<string>>(new Set());

// 点「推荐」后由父组件把推荐的牌传进来，这里直接选中；
// 手动点牌不经过这里，不会把用户的选择冲掉。
watch(() => props.pickIds, (ids) => {
  if (!ids || ids.length === 0) return;
  selectedCards.value = new Set(ids);
});

// Use cards directly as provided by props (assuming backend handles sorting)
const sortedCards = computed(() => {
  if (!props.cards) return [];
  return props.cards;
});

// 同点数的牌归为一组：共用一列，纵向叠起来（4 张 8 就是一列四张）
const stacks = computed(() => stackGroups(sortedCards.value));

// 手机横屏（舞台矮）时收窄间距与按钮
const { stage, compact } = useStage();

// 牌高必须与 style.css 的 --card-h-large 保持一致（桌面 153px，紧凑 0.252 × 舞台高），
// 否则横向步长与叠放间距会按错误的牌宽算，列位置会错乱。
const CARD_ASPECT = 116 / 159;
const cardHeight = computed(() => (compact.value ? stage.h * 0.252 : 153));
const cardWidth = computed(() => cardHeight.value * CARD_ASPECT);

// 同点数叠放的纵向步长：露出每张牌的顶边，够看清点数和花色
// 只要把左上角的点数与花色露全即可，不必露出整张牌
const dupStep = computed(() => cardHeight.value * (compact.value ? 0.24 : 0.22));

// 手牌横向重叠：按「列数」（不同点数的个数）和可用宽度算，尽量铺满又不溢出。
const overlapOffset = computed(() => {
  const n = slotCount(sortedCards.value);
  if (n <= 1) return 0;

  const available = (stage.w || 1280) - (compact.value ? 40 : 64);
  // 一列就是一组同点数的牌，横向只按「列数」重叠，所以每列可以露得比扇形手牌宽得多。
  // 收紧到 0.40/0.31 牌宽：能露出每列左上角的点数（含两位数 10），再紧就会盖住数字。
  const maxStep = cardWidth.value * (compact.value ? 0.31 : 0.4);
  const fitStep = (available - cardWidth.value) / (n - 1);
  const step = Math.max(Math.min(fitStep, maxStep), cardWidth.value * 0.3);

  return step - cardWidth.value; // 负数，作为 marginLeft
});

// 手牌整行的实际宽度：列数 × 步长（含最后一张整张牌宽）。
// 子元素用负 margin 交错排布时，容器内容宽度会被「最后一张牌」决定而偏小，
// 导致整行看起来偏右；这里显式给宽度，居中才准。
const stripWidth = computed(() => {
  const n = slotCount(sortedCards.value);
  if (n <= 0) return 0;
  const step = cardWidth.value + overlapOffset.value;
  return (n - 1) * step + cardWidth.value;
});

// 按「列」布局：同点数的牌共用一个列号，落在同一个横坐标上纵向叠起来。
// 这里顺序算出每张牌的目标 x，再换算成相对前一张的 marginLeft，
// 这样即便后端没把同点数的牌排在一起，也照样对齐。
const cardStyles = computed(() => {
  const list = sortedCards.value;
  const width = cardWidth.value;
  const step = width + overlapOffset.value; // 每张牌横向推进量

  const slotOfRank = new Map<number, number>();
  let nextSlot = 0;
  const slots = list.map((card) => {
    if (!slotOfRank.has(card.rank)) slotOfRank.set(card.rank, nextSlot++);
    return slotOfRank.get(card.rank)!;
  });

  let prevX = 0;

  return list.map((_, index) => {
    const x = slots[index] * step;
    const marginLeft = index === 0 ? 0 : x - (prevX + width);
    prevX = x;

    const stack = stacks.value[index];
    return {
      marginLeft: `${marginLeft}px`,
      marginBottom: `${(stack?.lift ?? 0) * dupStep.value}px`,
      // 层序按列走：右边的列压住左边的列，同列内后一张压住前一张
      zIndex: slots[index] * 10 + (stack?.layer ?? 0),
    };
  });
});

// 按住一张牌滑到另一张，连续的一段牌跟着起点切换选中状态；
// 从已选中的牌开始滑就是取消这一段，从未选中的牌开始滑就是选中这一段。单击仍可点选/取消。
const dragStartIndex = ref<number | null>(null);
const dragCurrentIndex = ref<number | null>(null);
const dragMoved = ref(false);
let dragStartSelected = false;

const applyRange = (from: number, to: number) => {
  const lo = Math.min(from, to);
  const hi = Math.max(from, to);
  const next = new Set(selectedCards.value);

  for (let i = lo; i <= hi; i++) {
    const card = sortedCards.value[i];
    if (!card) continue;
    if (dragStartSelected) next.delete(card.id);
    else next.add(card.id);
  }

  selectedCards.value = next;
};

const indexAtPoint = (x: number, y: number): number | null => {
  const el = document.elementFromPoint(x, y);
  const target = el?.closest<HTMLElement>('[data-card-index]');
  const raw = target?.dataset.cardIndex;
  return raw === undefined ? null : Number(raw);
};

const removeDragListeners = () => {
  window.removeEventListener('pointermove', onPointerMove);
  window.removeEventListener('pointerup', onPointerUp);
  window.removeEventListener('pointercancel', onPointerUp);
};

const onPointerDown = (event: PointerEvent, index: number) => {
  if (!props.isHuman) return;
  if (event.pointerType === 'mouse' && event.button !== 0) return;

  event.preventDefault();
  dragStartIndex.value = index;
  dragCurrentIndex.value = index;
  dragMoved.value = false;
  dragStartSelected = selectedCards.value.has(sortedCards.value[index].id);

  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerUp);
};

const onPointerMove = (event: PointerEvent) => {
  const start = dragStartIndex.value;
  if (start === null) return;

  const index = indexAtPoint(event.clientX, event.clientY);
  if (index === null) return;

  if (index !== dragCurrentIndex.value) {
    dragCurrentIndex.value = index;
    dragMoved.value = true;
  }

  if (dragMoved.value) applyRange(start, index);
};

const onPointerUp = () => {
  const start = dragStartIndex.value;
  if (start === null) return;

  // 没滑动就是单击：保持原来的点选/取消行为
  if (!dragMoved.value) {
    const card = sortedCards.value[start];
    if (card) {
      const next = new Set(selectedCards.value);
      if (dragStartSelected) next.delete(card.id);
      else next.add(card.id);
      selectedCards.value = next;
    }
  }

  dragStartIndex.value = null;
  dragCurrentIndex.value = null;
  removeDragListeners();
};

onBeforeUnmount(removeDragListeners);

const playSelected = () => {
  sfx.play('click');
  const cardsToPlay = props.cards.filter(c => selectedCards.value.has(c.id));
  emit('play', cardsToPlay);
  selectedCards.value.clear();
};

const pass = () => {
  sfx.play('click');
  emit('pass');
  selectedCards.value.clear();
};

const cancelSelection = () => {
  sfx.play('click');
  selectedCards.value.clear();
};

const askSuggest = () => {
  sfx.play('suggest');
  emit('suggest');
};

const canPlay = computed(() => {
  return selectedCards.value.size > 0 && props.isTurn;
});
</script>

<template>
  <div class="flex flex-col items-center w-full" :class="compact ? 'gap-1' : 'gap-6'">
    <!-- Controls (Only for Human) -->
    <div v-if="isHuman && isTurn" class="flex z-50" :class="compact ? 'gap-2' : 'gap-4'">
      <button
        @click="pass"
        class="bg-gray-500 hover:bg-gray-600 text-white rounded-full font-bold shadow-lg transition-colors"
        :class="compact ? 'px-4 py-1 text-sm' : 'px-6 py-2'"
      >
        Pass
      </button>

      <!-- 用 invisible 占位而不是 v-if：Cancel 出现/消失时按钮不位移，
           最右边的「推荐」位置固定，连点才不会点空 -->
      <button
        @click="cancelSelection"
        class="bg-red-500 hover:bg-red-600 text-white rounded-full font-bold shadow-lg transition-colors"
        :class="[compact ? 'px-4 py-1 text-sm' : 'px-6 py-2', selectedCards.size === 0 ? 'invisible' : '']"
        :disabled="selectedCards.size === 0"
      >
        Cancel
      </button>

      <button
        @click="playSelected"
        :disabled="!canPlay"
        class="bg-green-500 hover:bg-green-600 disabled:bg-gray-400 text-white rounded-full font-bold shadow-lg transition-colors disabled:cursor-not-allowed"
        :class="compact ? 'px-4 py-1 text-sm' : 'px-6 py-2'"
      >
        Play
      </button>

      <button
        @click="askSuggest"
        class="bg-amber-500 hover:bg-amber-600 text-white rounded-full font-bold shadow-lg transition-colors"
        :class="compact ? 'px-3 py-1 text-sm' : 'px-5 py-2'"
      >
        <template v-if="compact">推荐{{ suggestTotal ? ` ${suggestCount}/${suggestTotal}` : '' }}</template>
        <template v-else>推荐出牌{{ suggestTotal ? ` ${suggestCount}/${suggestTotal}` : '' }}</template>
      </button>
    </div>

    <!-- Cards Display (Standard Fan Layout) -->
    <!-- 窄屏允许横向滚动，避免整手牌被挤出屏幕 -->
    <div class="w-full overflow-x-auto overflow-y-hidden hand-strip">
      <div
        class="flex items-end justify-start shrink-0 mx-auto"
        :class="compact ? 'px-2 pt-1 pb-1' : 'px-6 pt-8 pb-2'"
        :style="{ width: `${stripWidth + (compact ? 16 : 48)}px` }"
      >
        <div
          v-for="(card, index) in sortedCards"
          :key="card.id"
          :data-card-index="index"
          class="transition-all duration-300 touch-none select-none"
          :style="cardStyles[index]"
          @pointerdown="onPointerDown($event, index)"
        >
          <Card
            :card="card"
            :isSelected="selectedCards.has(card.id)"
            :size="isHuman ? 'large' : 'small'"
          />
        </div>
      </div>
    </div>
  </div>
</template>
