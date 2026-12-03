<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue';
import { useRoute } from 'vue-router';
import { useGameStore } from '../store/game';
import Hand from '../components/Hand.vue';
import Card from '../components/Card.vue';
import RankCounter from '../components/RankCounter.vue';
import BotAvatar from '../components/BotAvatar.vue';
import bot1Avatar from '../assets/bots/bot1.webp';
import bot2Avatar from '../assets/bots/bot2.webp';
import type { Card as CardType } from '../types';
import { canBeat, analyzeHand, HandType } from '../lib/rules';
import { stackGroups } from '../lib/utils';
import { useStage } from '../composables/useStage';
import { sfx } from '../lib/sfx';

const route = useRoute();
const gameStore = useGameStore();
const { compact } = useStage();
const showThinking = ref(!compact.value);

// 对手立绘：LivLiv 2.5D 角色（资源在 public/chars，许可见同目录 LICENSE.md）
// max / stella 是个人可商用（需署名）；kujiraq 是 CC BY-NC-SA 4.0，禁止商用
const CHARACTERS = {
  max: { name: 'Max', src: '/chars/max.livliv', poster: '/chars/max.cover.webp' },
  stella: { name: 'Stella', src: '/chars/stella.livliv', poster: '/chars/stella.cover.webp' },
  kujiraq: { name: 'Kujira Q', src: '/chars/kujiraq.livliv', poster: '/chars/kujiraq.cover.webp' },
} as const;

/** 换人只改这两行 */
const AVATAR = {
  bot1: { ...CHARACTERS.max, fallback: bot1Avatar },
  bot2: { ...CHARACTERS.stella, fallback: bot2Avatar },
};

/** 结算时赢的人才笑 */
const moodFor = (id: string): 'neutral' | 'smile' | 'sad' => {
  if (gameStore.status !== 'settlement' || !gameStore.winnerId) return 'neutral';
  return gameStore.winnerId === id ? 'smile' : 'sad';
};
const bot1Mood = computed(() => moodFor('ai-1'));
const bot2Mood = computed(() => moodFor('ai-2'));

// 音效开关（状态存 localStorage，刷新也记得）
const muted = ref(sfx.muted);
const toggleMute = () => {
  sfx.toggleMute();
  muted.value = sfx.muted;
};
// 语音包音色：女声 / 男声（同样记在 localStorage，切换会试听一句）
const voice = ref(sfx.voice);
const toggleVoice = () => {
  sfx.toggleVoice();
  voice.value = sfx.voice;
};
const handleAutoPlay = () => {
  sfx.play('toggle');
  gameStore.toggleAutoPlay();
};

// 出炸弹时整桌抖一下，配合音效才有「炸」的感觉
const shaking = ref(false);
watch(
  () => gameStore.shakeAt,
  () => {
    shaking.value = false;
    requestAnimationFrame(() => {
      shaking.value = true;
      window.setTimeout(() => (shaking.value = false), 480);
    });
  },
);

// 出牌区：同点数的牌共用一列、纵向叠起来，其余照常横向错开
const CARD_ASPECT = 116 / 159;

const playedLayout = computed(() => {
  // 出牌区统一用更小一号的牌（等比缩小）：4 张同点数叠起来也不会太高
  const cardVar = 'var(--card-h-played)';

  const build = (cards: CardType[] | null | undefined, overlapFactor: number) => {
    if (!cards) return [];
    const stacks = stackGroups(cards);
    // 下面的系数都以「牌高」为单位（区间变量是牌高），每列推进量 = 牌宽 - 重叠量
    const advance = CARD_ASPECT - overlapFactor;

    // 同点数共用一个列号
    const slotOfRank = new Map<number, number>();
    let nextSlot = 0;
    const slots = cards.map((card) => {
      if (!slotOfRank.has(card.rank)) slotOfRank.set(card.rank, nextSlot++);
      return slotOfRank.get(card.rank)!;
    });

    return cards.map((_, index) => {
      const stack = stacks[index];
      // 相对前一张的 marginLeft：跨了几列就推进几格，同一列则退掉整整一张牌宽
      const factor =
        index === 0 ? 0 : (slots[index] - slots[index - 1]) * advance - CARD_ASPECT;

      return {
        marginLeft: index === 0 ? '0px' : `calc(${cardVar} * ${factor})`,
        transform:
          stack.lift === 0
            ? 'none'
            : `translateY(calc(var(--card-step-played) * ${-stack.lift}))`,
        // 层序按列走，避免同点数的牌盖住右边的列
        zIndex: slots[index] * 10 + stack.layer,
      };
    });
  };

  return {
    0: build(gameStore.lastPlayedCardsByPlayer[0], 0.5),
    1: build(gameStore.lastPlayedCardsByPlayer[1], 0.5),
    2: build(gameStore.lastPlayedCardsByPlayer[2], 0.5),
  };
});

// 对手的牌背竖列：像实体牌堆一样一层压一层，只露出上沿
// 2026-12-03：整块放大到 2 倍（牌面 30×42 → 60×84），露边收紧一点，15 张也不至于顶到出牌区
const backSize = computed(() =>
  compact.value ? { w: 40, h: 54, step: 7 } : { w: 60, h: 84, step: 11 },
);

const backStackStyle = (count: number) => {
  const s = backSize.value;
  const n = Math.max(count, 1);
  return { width: `${s.w}px`, height: `${s.h + (n - 1) * s.step}px` };
};

const backCardStyle = (index: number) => {
  const s = backSize.value;
  return { top: `${(index - 1) * s.step}px`, width: `${s.w}px`, height: `${s.h}px` };
};

onMounted(() => {
  const modelName = route.query.model as string | undefined;
  gameStore.initGame(modelName);
});

const handlePlay = (cards: CardType[]) => {
  // Logic to validate and play cards
  if (!gameStore.humanPlayer) return;

  // Directly call store action (Backend will validate)
  gameStore.playCards(gameStore.humanPlayer.id, cards);
};

const handlePass = () => {
  gameStore.passTurn();
};
</script>

<template>
  <div
    class="bg-green-800 flex flex-col justify-between overflow-hidden relative"
    :class="[compact ? 'px-2 py-1' : 'p-4', shaking ? 'table-shake' : '']"
    :style="{ height: 'var(--app-h, 100dvh)' }"
  >
    <!-- AI Thinking Side Panel -->
    <!-- 桌面端挪到右下角（手牌居中、右侧留白），避免盖住 Bot 2 的立绘与牌堆 -->
    <div 
      v-if="gameStore.thinking"
      class="fixed bg-black/60 backdrop-blur-md text-white rounded-xl shadow-2xl border border-white/20 z-40 transition-all duration-300"
      :class="[showThinking ? 'translate-x-0' : 'translate-x-72', compact ? 'w-64 right-2 top-40' : 'w-80 right-4 bottom-20']"
    >
      <div class="p-4 flex justify-between items-center border-b border-white/10">
        <h3 class="font-bold flex items-center gap-2">
          <span class="w-2 h-2 bg-blue-400 rounded-full animate-pulse"></span>
          AI Thinking Process
        </h3>
        <button @click="showThinking = !showThinking" class="text-white/50 hover:text-white">
          {{ showThinking ? '→' : '←' }}
        </button>
      </div>
      
      <!-- 面板高度必须收敛在 Bot 2 立绘下方，否则会盖住人物 -->
      <div v-if="showThinking" class="p-4 max-h-[34vh] overflow-y-auto custom-scrollbar">
        <div class="mb-4">
          <div class="text-xs text-white/50 uppercase mb-1">Target Player</div>
          <div class="font-bold text-yellow-400">Player {{ gameStore.thinking.player_idx }}</div>
        </div>
        
        <div class="space-y-3">
          <div class="text-xs text-white/50 uppercase">Evaluated Actions</div>
          <div v-for="action in gameStore.thinking.top_actions" :key="action.play" 
            class="p-2 rounded bg-white/5 border border-white/5 hover:bg-white/10 transition"
            :class="{'border-blue-400/50 bg-blue-400/10': action.play === gameStore.thinking?.chosen_play}"
          >
            <div class="flex justify-between items-start mb-1">
              <div class="font-medium text-sm truncate max-w-[160px]">{{ action.play }}</div>
              <div class="text-[10px] px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300">
                {{ (action.prob * 100).toFixed(1) }}%
              </div>
            </div>
            <div class="flex items-center gap-2 h-1 bg-white/10 rounded overflow-hidden">
              <div class="h-full bg-blue-400" :style="{ width: (action.prob * 100) + '%' }"></div>
            </div>
            <div class="flex justify-between mt-1 text-[10px] text-white/40">
              <span>权重: {{ (action.prob * 100).toFixed(0) }}%</span>
              <span v-if="action.play === gameStore.thinking?.chosen_play" class="text-blue-400 font-bold">CHOSEN</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    <!-- 记牌器：顶部一行，显示每个点数还没打出去的张数 -->
    <RankCounter
      :counts="gameStore.remainingByRank"
      :compact="compact"
      class="shrink-0 z-20"
    />

    <!-- Top Area: Opponents -->
    <!-- 布局参照 QQ 大厅：立绘在外侧、牌背竖列在靠中一侧，右侧镜像 -->
    <!-- 手机横屏：立绘/牌背放大后高度吃紧，改绝对定位浮在上层，不再挤压中间出牌区和底部手牌 -->
    <div
      class="flex justify-between items-start"
      :class="compact ? 'absolute top-[38px] left-0 right-0 px-1 pt-0.5 z-20' : 'relative px-8 pt-4'"
    >

      <!-- Opponent 1 (Left) -->
      <div class="relative shrink-0">
        <div class="flex items-start" :class="compact ? 'gap-1.5' : 'gap-3'">
          <!-- 立绘 -->
          <div class="flex flex-col items-center shrink-0">
            <BotAvatar
              :name="AVATAR.bot1.name"
              :src="AVATAR.bot1.src"
              :poster="AVATAR.bot1.poster"
              :fallback="AVATAR.bot1.fallback"
              :height="compact ? 140 : 336"
              :is-turn="!!gameStore.opponent1?.isTurn"
              :mood="bot1Mood"
              :startle="gameStore.shakeAt"
            />
            <div
              class="rounded-full bg-black/45 text-white font-bold whitespace-nowrap"
              :class="compact ? 'px-2 text-[13px] leading-5 -mt-1' : 'px-3.5 text-lg leading-7 mt-1'"
            >
              Bot 1
            </div>
          </div>

          <!-- 牌背竖列 -->
          <div class="flex flex-col items-center">
            <div class="relative" :style="backStackStyle(gameStore.opponent1?.cardsCount || 0)">
              <div
                v-for="i in (gameStore.opponent1?.cardsCount || 0)"
                :key="i"
                class="absolute left-0 rounded-[4px] border border-white/80 bg-gradient-to-br from-[#33639f] to-[#17335f] shadow-[0_1px_2px_rgba(0,0,0,0.4)] overflow-hidden"
                :style="backCardStyle(i)"
              >
                <div
                  class="absolute inset-[2px] rounded-[2px] border border-white/35"
                  style="background-image: repeating-linear-gradient(45deg, rgba(255,255,255,0.22) 0 2px, transparent 2px 6px);"
                ></div>
              </div>
            </div>
            <div class="text-white/85 whitespace-nowrap" :class="compact ? 'text-[13px] leading-5 mt-1' : 'text-lg mt-2'">
              剩 {{ gameStore.opponent1?.cardsCount || 0 }} 张
            </div>
            <div v-if="gameStore.opponent1?.isTurn" class="text-yellow-300 font-bold animate-pulse whitespace-nowrap" :class="compact ? 'text-[13px] leading-5' : 'text-lg mt-1'">
              思考中…
            </div>
          </div>
        </div>

        <!-- Opponent 1's Played Cards Area -->
        <div
          v-if="gameStore.lastPlayedCardsByPlayer[1]"
          class="absolute flex"
          :class="compact ? 'top-[58px] left-[205px]' : 'top-[60px] left-[322px]'"
        >
          <div
            v-for="(card, index) in gameStore.lastPlayedCardsByPlayer[1]"
            :key="card.id"
            :style="playedLayout[1][index]"
          >
            <Card :card="card" size="played" />
          </div>
        </div>
      </div>

      <!-- Center Area -->
      <!-- 桌面端紧凑贴住记牌器下方：手牌叠牌较高时 "Your Turn!" 会上移，
           原先 mt-24 会跟它撞在一起 -->
      <div class="flex flex-col items-center justify-center" :class="compact ? 'mt-6' : 'mt-2'">
         <div v-if="gameStore.lastPlayedCards.length === 0" class="text-white/50 font-bold border-2 border-white/20 rounded-lg" :class="compact ? 'text-xs p-2' : 'text-xl p-4'">
            Waiting for play...
         </div>
      </div>

      <!-- Opponent 2 (Right) -->
      <div class="relative shrink-0">
        <div class="flex items-start" :class="compact ? 'gap-1.5' : 'gap-3'">
          <!-- 牌背竖列（靠中一侧） -->
          <div class="flex flex-col items-center">
            <div class="relative" :style="backStackStyle(gameStore.opponent2?.cardsCount || 0)">
              <div
                v-for="i in (gameStore.opponent2?.cardsCount || 0)"
                :key="i"
                class="absolute left-0 rounded-[4px] border border-white/80 bg-gradient-to-br from-[#33639f] to-[#17335f] shadow-[0_1px_2px_rgba(0,0,0,0.4)] overflow-hidden"
                :style="backCardStyle(i)"
              >
                <div
                  class="absolute inset-[2px] rounded-[2px] border border-white/35"
                  style="background-image: repeating-linear-gradient(45deg, rgba(255,255,255,0.22) 0 2px, transparent 2px 6px);"
                ></div>
              </div>
            </div>
            <div class="text-white/85 whitespace-nowrap" :class="compact ? 'text-[13px] leading-5 mt-1' : 'text-lg mt-2'">
              剩 {{ gameStore.opponent2?.cardsCount || 0 }} 张
            </div>
            <div v-if="gameStore.opponent2?.isTurn" class="text-yellow-300 font-bold animate-pulse whitespace-nowrap" :class="compact ? 'text-[13px] leading-5' : 'text-lg mt-1'">
              思考中…
            </div>
          </div>

          <!-- 立绘（外侧） -->
          <div class="flex flex-col items-center shrink-0">
            <BotAvatar
              :name="AVATAR.bot2.name"
              :src="AVATAR.bot2.src"
              :poster="AVATAR.bot2.poster"
              :fallback="AVATAR.bot2.fallback"
              :height="compact ? 140 : 336"
              :is-turn="!!gameStore.opponent2?.isTurn"
              :mood="bot2Mood"
              :startle="gameStore.shakeAt"
            />
            <div
              class="rounded-full bg-black/45 text-white font-bold whitespace-nowrap"
              :class="compact ? 'px-2 text-[13px] leading-5 -mt-1' : 'px-3.5 text-lg leading-7 mt-1'"
            >
              Bot 2
            </div>
          </div>
        </div>

        <!-- Opponent 2's Played Cards Area -->
        <div
          v-if="gameStore.lastPlayedCardsByPlayer[2]"
          class="absolute flex justify-end"
          :class="compact ? 'top-[58px] -left-[138px] w-[138px]' : 'top-[60px] -left-[315px] w-[315px]'"
        >
          <div
            v-for="(card, index) in gameStore.lastPlayedCardsByPlayer[2]"
            :key="card.id"
            :style="playedLayout[2][index]"
          >
            <Card :card="card" size="played" />
          </div>
        </div>
      </div>
    </div>

    <!-- Bottom Area: Player -->
    <!-- 手机横屏：把出牌区抬起，避开底部手牌 -->
    <div
      class="flex flex-col items-center relative"
      :class="compact ? 'flex-1 justify-center pb-[calc(var(--card-h-large)+96px)]' : 'pb-8 min-h-[400px]'"
    >
       <!-- Player's Played Cards Area -->
       <!-- 桌面端：抬高到桌面中部，但必须落在左右对手出牌区下方。
            原来 -mt-[268px] 会和两侧的牌撞在同一条横带上（五张顺子时左右各 237px，
            中间只剩 258px，1280 宽根本放不下），下移一档后三者互不重叠 -->
       <div v-if="gameStore.lastPlayedCardsByPlayer[0]" class="flex justify-center" :class="compact ? 'mt-0' : '-mt-[172px]'">
          <div
            v-for="(card, index) in gameStore.lastPlayedCardsByPlayer[0]"
            :key="card.id"
            :style="playedLayout[0][index]"
          >
            <Card :card="card" size="played" />
          </div>
       </div>

       <!-- Absolute Positioned Hand and Indicator -->
       <!-- z-30：手牌容器有 transform（会新建层叠上下文），必须显式提层，
            否则出牌区的牌会盖住 Play/Pass 按钮 -->
       <div class="absolute bottom-0 left-1/2 -translate-x-1/2 w-full flex flex-col items-center z-30" :class="compact ? 'pb-0' : 'pb-4'">
          <!-- 紧凑模式不出这行：按钮出现即代表轮到你，省下的高度留给出牌区 -->
          <div v-if="gameStore.humanPlayer?.isTurn && !compact" class="text-yellow-300 font-bold animate-bounce whitespace-nowrap z-20" :class="compact ? 'mb-0.5 text-sm' : 'mb-6 text-2xl'">
             Your Turn!
          </div>
          <Hand
            v-if="gameStore.humanPlayer"
            :cards="gameStore.humanPlayer.hand"
            :isHuman="true"
            :isTurn="gameStore.humanPlayer.isTurn"
            :pick-ids="gameStore.suggestedIds"
            :suggest-count="gameStore.suggestIndex + 1"
            :suggest-total="gameStore.suggestions.length"
            @play="handlePlay"
            @pass="handlePass"
            @suggest="gameStore.cycleSuggestion()"
          />
       </div>
    </div>

    <!-- 右下角操作条：音效开关 + 托管（原来托管单独占一块，现在并排） -->
    <div
      class="absolute z-40 flex items-center"
      :class="compact ? 'right-1.5 bottom-1.5 gap-1' : 'right-6 bottom-6 gap-2'"
    >
      <button
        @click="toggleVoice"
        :title="`切换语音音色（当前${voice === 'male' ? '男声' : '女声'}）`"
        class="rounded-full shadow-lg transition-all border font-bold bg-black/50 text-white border-white/30 hover:bg-black/65"
        :class="compact ? 'px-2 py-1 text-[10px]' : 'px-3 py-2 text-sm'"
      >
        {{ voice === 'male' ? '男声' : '女声' }}
      </button>

      <button
        @click="toggleMute"
        :title="muted ? '打开音效' : '关闭音效'"
        class="rounded-full shadow-lg transition-all border"
        :class="[
          compact ? 'w-7 h-7 flex items-center justify-center' : 'w-10 h-10 flex items-center justify-center',
          muted
            ? 'bg-black/40 text-white/50 border-white/20 hover:bg-black/55'
            : 'bg-black/50 text-white border-white/30 hover:bg-black/65',
        ]"
      >
        <svg
          :width="compact ? 15 : 20"
          :height="compact ? 15 : 20"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
        >
          <path d="M4 9.5v5h3.2L12 18.5v-13L7.2 9.5H4z" />
          <template v-if="!muted">
            <path d="M15.5 8.5a5 5 0 0 1 0 7" />
            <path d="M18 6a8.5 8.5 0 0 1 0 12" />
          </template>
          <template v-else>
            <path d="M16 9.5l5 5" />
            <path d="M21 9.5l-5 5" />
          </template>
        </svg>
      </button>

      <button
        @click="handleAutoPlay"
        class="rounded-full font-bold shadow-lg transition-all whitespace-nowrap"
        :class="[
          compact ? 'px-2.5 py-1 text-[10px]' : 'px-4 py-2 text-sm',
          gameStore.isAutoPlay ? 'bg-red-500 text-white hover:bg-red-600' : 'bg-blue-500 text-white hover:bg-blue-600',
        ]"
      >
        <template v-if="compact">{{ gameStore.isAutoPlay ? '取消托管' : '托管' }}</template>
        <template v-else>{{ gameStore.isAutoPlay ? '取消托管 (Active)' : '开启托管 (Auto-play)' }}</template>
      </button>
    </div>

    <!-- Settlement Overlay -->
    <div v-if="gameStore.status === 'settlement'" class="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
        <div class="bg-white rounded-xl shadow-2xl text-center" :class="compact ? 'p-4' : 'p-8'">
            <h2 class="font-bold" :class="[compact ? 'text-2xl mb-2' : 'text-4xl mb-4', gameStore.winnerId === 'human' ? 'text-green-600' : 'text-red-600']">
                {{ gameStore.winnerId === 'human' ? 'You Win!' : 'Game Over' }}
            </h2>
            <p class="mb-6" :class="compact ? 'text-base mb-3' : 'text-xl'">Winner: {{ gameStore.players.find(p => p.id === gameStore.winnerId)?.name }}</p>
            <button
                @click="gameStore.initGame()"
                class="bg-blue-600 text-white rounded-full font-bold hover:bg-blue-700 transition"
                :class="compact ? 'px-6 py-2' : 'px-8 py-3'"
            >
                Play Again
            </button>
        </div>
    </div>
  </div>
</template>
