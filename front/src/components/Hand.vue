
<script setup lang="ts">
import { ref, computed, onBeforeUnmount } from 'vue';
import type { Card as CardType } from '../types';
import Card from './Card.vue';
import { duplicateOffsets } from '../lib/utils';

const props = defineProps<{
  cards: CardType[];
  isHuman?: boolean;
  isTurn?: boolean;
}>();

const emit = defineEmits<{
  (e: 'play', cards: CardType[]): void;
  (e: 'pass'): void;
}>();

const selectedCards = ref<Set<string>>(new Set());

// Use cards directly as provided by props (assuming backend handles sorting)
const sortedCards = computed(() => {
  if (!props.cards) return [];
  return props.cards;
});

// 同点数的牌上下交错，避免重复牌完全叠在一起看不出数量
const verticalOffsets = computed(() => duplicateOffsets(sortedCards.value, 18));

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
  const cardsToPlay = props.cards.filter(c => selectedCards.value.has(c.id));
  emit('play', cardsToPlay);
  selectedCards.value.clear();
};

const pass = () => {
  emit('pass');
  selectedCards.value.clear();
};

const cancelSelection = () => {
  selectedCards.value.clear();
};

const canPlay = computed(() => {
  return selectedCards.value.size > 0 && props.isTurn;
});
</script>

<template>
  <div class="flex flex-col items-center gap-6 w-full">
    <!-- Controls (Only for Human) -->
    <div v-if="isHuman && isTurn" class="flex gap-4 z-50">
      <button
        @click="pass"
        class="px-6 py-2 bg-gray-500 hover:bg-gray-600 text-white rounded-full font-bold shadow-lg transition-colors"
      >
        Pass
      </button>

      <button
        @click="cancelSelection"
        v-if="selectedCards.size > 0"
        class="px-6 py-2 bg-red-500 hover:bg-red-600 text-white rounded-full font-bold shadow-lg transition-colors"
      >
        Cancel
      </button>

      <button
        @click="playSelected"
        :disabled="!canPlay"
        class="px-6 py-2 bg-green-500 hover:bg-green-600 disabled:bg-gray-400 text-white rounded-full font-bold shadow-lg transition-colors disabled:cursor-not-allowed"
      >
        Play
      </button>
    </div>

    <!-- Cards Display (Standard Fan Layout) -->
    <div class="flex justify-center items-end h-62 relative">
      <div
        v-for="(card, index) in sortedCards"
        :key="card.id"
        :data-card-index="index"
        class="transition-all duration-300 touch-none select-none"
        :style="{
          marginLeft: index === 0 ? '0' : '-145px', // More compact overlap for larger cards
          transform: `translateY(${verticalOffsets[index]}px)`,
          zIndex: index
        }"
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
</template>
