import { defineStore } from 'pinia';
import { Rank } from '../types';
import type { GameState, Player, Card, GameStatus } from '../types';
import { gameApi, type GameStateModel, type CardModel, type ThinkingActionModel } from '../api/game';
import { sfx, RANK_KEY } from '../lib/sfx';
import { analyzeHand, HandType } from '../lib/rules';

/** 把牌型翻成语音文件名，没有对应人声的返回 null */
function voiceForPlay(cards: Card[]): { sfxName: string | null; voice: string | null } {
  if (cards.length === 0) return { sfxName: null, voice: null };
  const p = analyzeHand(cards);
  const key = RANK_KEY[cards[0].rank];
  switch (p.type) {
    case HandType.Single: return { sfxName: 'play', voice: `single_${key}` };
    case HandType.Pair: return { sfxName: 'play', voice: `pair_${key}` };
    case HandType.Triple: return { sfxName: 'play', voice: `trio_${key}` };
    case HandType.TripleWithSingle: return { sfxName: 'play', voice: 'type_trio_single' };
    case HandType.Bomb: return { sfxName: 'bomb', voice: 'type_bomb' };
    case HandType.Straight: return { sfxName: 'play', voice: 'type_straight' };
    case HandType.StraightPairs: return { sfxName: 'play', voice: 'type_pairstraight' };
    case HandType.Plane:
    case HandType.PlaneWithWings: return { sfxName: 'play', voice: 'type_plane' };
    default:
      // 认不出的牌型就只放甩牌音
      return { sfxName: 'play', voice: null };
  }
}

function mapCard(c: CardModel): Card {
  return {
    rank: c.rank as Rank,
    id: c.id.toString() // Convert int ID to string for frontend key
  };
}

export const useGameStore = defineStore('game', {
  state: (): GameState & {
    gameId: string | null,
    isAutoPlay: boolean,
    // 推荐出牌：本轮拉到的候选方案、当前索引、要选中的手牌 id
    suggestions: ThinkingActionModel[],
    suggestIndex: number,
    suggestedIds: string[],
    suggesting: boolean,
    /** 每次状态同步自增，用来丢弃过期的手牌推荐请求 */
    stateToken: number,
    /** 首次同步只用来铺数据，不播音效（否则一进页面就是一堆叮当） */
    hasSynced: boolean,
    /** 每次出炸弹自增，界面据此抖一下 */
    shakeAt: number,
  } => ({
    gameId: null,
    isAutoPlay: false,
    status: 'lobby',
    players: [],
    currentPlayerIndex: -1,
    lastPlayedCards: [],
    lastPlayedCardsByPlayer: [null, null, null],
    lastPlayerIndex: null,
    deck: [],
    winnerId: null,
    thinking: undefined,
    suggestions: [],
    suggestIndex: -1,
    suggestedIds: [],
    suggesting: false,
    stateToken: 0,
    hasSynced: false,
    shakeAt: 0,
  }),

  getters: {
    currentPlayer: (state) => state.players[state.currentPlayerIndex],
    humanPlayer: (state) => state.players.find(p => p.isHuman),
    opponent1: (state) => state.players.find(p => !p.isHuman && p.id === 'ai-1'),
    opponent2: (state) => state.players.find(p => !p.isHuman && p.id === 'ai-2'),
    // 记牌器：外面还没打出的牌 = 48 张 - 已出的牌 - 自己手里的牌，
    // 也就是另外两家手上还剩多少。自己出牌不会让数字变化，只有别人出牌才减。
    remainingByRank: (state) => {
      const counts: Record<number, number> = {};
      for (let r = 3; r <= 15; r++) counts[r] = 0;
      for (const player of state.players) {
        if (player.isHuman) continue;
        for (const card of player.hand) {
          counts[card.rank] = (counts[card.rank] ?? 0) + 1;
        }
      }
      return counts;
    },
  },

  actions: {
    async initGame(modelName?: string) {
      try {
        const state = await gameApi.startGame(modelName);
        this.gameId = state.game_id;
        this.syncState(state);
        // 开局发牌
        sfx.clip('deal');

        // If first player is AI, trigger AI
        if (!this.players[this.currentPlayerIndex].isHuman) {
          this.processAiTurn();
        }
      } catch (e) {
        console.error("Failed to start game", e);
      }
    },

    syncState(backendState: GameStateModel) {
      // 音效要靠「前后两帧」的差异判断发生了什么，先抓快照再更新
      const prev = {
        playSig: this.lastPlayedCards.map((c) => c.id).join(','),
        current: this.currentPlayerIndex,
        status: this.status,
        oppCounts: this.players.filter((p) => !p.isHuman).map((p) => p.cardsCount),
      };
      const isFirst = !this.hasSynced;

      // 手牌/轮次一变，上一轮的推荐就失效了
      this.stateToken++;
      this.suggestions = [];
      this.suggestIndex = -1;
      this.suggestedIds = [];

      // 1. Status
      this.status = backendState.is_over ? 'settlement' : 'playing';
      this.winnerId = backendState.winner !== -1 ? (backendState.winner === 0 ? 'human' : `ai-${backendState.winner}`) : null;
      this.currentPlayerIndex = backendState.current_player;
      this.lastPlayerIndex = backendState.last_play_player; // If -1 means no one played yet?
      this.thinking = backendState.thinking;

      // 2. Last Played Cards
      if (backendState.last_play) {
        const cards = backendState.last_play.cards.map(mapCard);
        this.lastPlayedCards = cards;

        // 更新对应玩家的出牌记录
        if (backendState.last_play_player !== -1) {
          // 如果是新的一轮（上家出的牌被清空，或上家就是自己），则可能需要清除其他人的显示
          // 但后端逻辑中，如果当前玩家是自由出牌，last_play 会是 null。
          // 这里我们简单处理：只更新最后一次出牌人的显示。
          this.lastPlayedCardsByPlayer[backendState.last_play_player] = cards;
        }
      } else {
        this.lastPlayedCards = [];
        // 如果后端 last_play 为空，说明是新的一轮，清除所有人的显示
        this.lastPlayedCardsByPlayer = [null, null, null];
      }

      // 3. Players
      // Map 0 -> human, 1 -> ai-1, 2 -> ai-2
      const playerIds = ['human', 'ai-1', 'ai-2'];
      const playerNames = ['You', 'Bot 1', 'Bot 2'];

      this.players = backendState.hands.map((hand, index) => {
        const isHuman = index === 0;
        const id = playerIds[index];
        const mappedHand = hand.map(mapCard);

        return {
          id,
          name: playerNames[index],
          hand: mappedHand,
          isHuman,
          score: backendState.scores[index],
          cardsCount: hand.length,
          isTurn: index === backendState.current_player
        };
      });

    // 4. Auto-pass logic
    // If it's human turn and the only legal action is PASS, then pass automatically
    if (!backendState.is_over && backendState.current_player === 0) {
      const isOnlyPass = backendState.legal_actions.length === 1 &&
                         backendState.legal_actions[0].type === 'PASS';

      if (isOnlyPass) {
        console.log("No legal moves available. Auto-passing...");
        // Delay a bit for visual clarity
        setTimeout(() => {
          this.passTurn();
        }, 1000);
      } else if (this.isAutoPlay) {
        // Human is in AutoPlay mode
        console.log("Auto-play mode active. AI deciding for human in 3s...");
        setTimeout(async () => {
          // Re-check if it's still my turn and auto-play is still on
          if (this.currentPlayerIndex === 0 && this.isAutoPlay && !this.winnerId) {
            try {
              const newState = await gameApi.triggerAi(this.gameId!);
              this.syncState(newState);

              // If next is AI (bot), it will be handled by processAiTurn triggered inside syncState?
              // No, syncState doesn't trigger bot AI automatically except in initGame.
              // We need to ensure bots move after human auto-play.
              if (this.currentPlayerIndex !== 0 && !this.winnerId) {
                this.processAiTurn();
              }
            } catch (e) {
              console.error("Auto-play AI failed", e);
            }
          }
        }, 3000); // 3s delay as requested
      }
    }

    this.playEventSounds(prev, isFirst);
  },

  /**
   * 按前后两帧的状态差异放音效。
   * 只对「已经发生」的事发声，不预判，所以界面和声音永远对得上。
   */
  playEventSounds(
    prev: { playSig: string; current: number; status: GameStatus; oppCounts: number[] },
    isFirst: boolean,
  ) {
    this.hasSynced = true;
    if (isFirst) return;

    const sig = this.lastPlayedCards.map((c) => c.id).join(',');

    if (sig && sig !== prev.playSig) {
      // 出牌：先甩牌/爆炸，再播牌型语音（延迟一点点，别抢在音效前面）
      const cards = this.lastPlayedCards;
      const { sfxName, voice } = voiceForPlay(cards);
      if (sfxName === 'bomb') {
        sfx.clip('bomb', { gain: 0.85 });
        this.shakeAt++;
      } else if (sfxName) {
        sfx.clip(sfxName, { gain: 0.9 });
      }
      if (voice) sfx.clip(voice, { delay: 0.16 });
    } else if (sig && sig === prev.playSig && this.currentPlayerIndex !== prev.current) {
      // 牌没变但换了人 —— 有人要不起。自己过牌说「过」，对手过牌说「要不起」
      sfx.clip(this.currentPlayerIndex === 0 ? 'pass_guo' : 'pass_buyao');
    }

    // 轮到自己
    if (this.currentPlayerIndex === 0 && prev.current !== 0 && this.status === 'playing') {
      sfx.clip('turn');
    }

    // 对手报单（剩 1 张）
    const oppNow = this.players.filter((p) => !p.isHuman).map((p) => p.cardsCount);
    if (oppNow.some((n, i) => n === 1 && (prev.oppCounts[i] ?? 0) > 1)) {
      window.setTimeout(() => sfx.clip('last1'), 200);
    }

    // 结算：先让最后一张牌的声音落下来，再放输赢
    if (this.status === 'settlement' && prev.status !== 'settlement') {
      window.setTimeout(() => sfx.clip(this.winnerId === 'human' ? 'win' : 'lose'), 240);
    }
  },

  toggleAutoPlay() {
    this.isAutoPlay = !this.isAutoPlay;
    // If we just turned it on and it's our turn, trigger it
    if (this.isAutoPlay && this.currentPlayerIndex === 0 && !this.winnerId) {
      // Triggering syncState again to hit the logic above
      // Or just call triggerAi directly?
      // Re-running logic is safer.
      const human = this.players[0];
      if (human && human.isTurn) {
          // We can't easily re-run syncState without data,
          // so let's just wait for the next turn or trigger once here if needed.
          // Actually, if we just turned it on, we should probably trigger the 3s timer.
          console.log("Auto-play enabled during turn. Starting 3s timer...");
          setTimeout(async () => {
            if (this.currentPlayerIndex === 0 && this.isAutoPlay && !this.winnerId) {
                const newState = await gameApi.triggerAi(this.gameId!);
                this.syncState(newState);
                if (this.currentPlayerIndex !== 0 && !this.winnerId) {
                    this.processAiTurn();
                }
            }
          }, 3000);
      }
    }
  },

    // 推荐出牌：第一次点击拉一组方案，之后每次点击换下一个；
    // 循环到末尾再点回到第一个（同一轮手牌没变，方案不会变）。
    async cycleSuggestion() {
      if (!this.gameId || this.winnerId || this.status !== 'playing') return;
      if (this.currentPlayerIndex !== 0 || this.suggesting) return;

      if (this.suggestions.length === 0) {
        this.suggesting = true;
        const token = this.stateToken;
        try {
          const res = await gameApi.suggest(this.gameId);
          // 请求期间出过牌/换过人，丢弃这次结果
          if (token !== this.stateToken) return;
          // 要不起（只有 PASS）时没有可推荐的牌
          this.suggestions = (res.top_actions || []).filter(a => a.cards.length > 0);
          this.suggestIndex = 0;
        } catch (e) {
          console.error('Suggest failed', e);
          return;
        } finally {
          this.suggesting = false;
        }
      } else {
        this.suggestIndex = (this.suggestIndex + 1) % this.suggestions.length;
      }

      // 请求期间可能已经出牌/换人
      if (this.currentPlayerIndex !== 0) {
        this.suggestions = [];
        this.suggestIndex = -1;
        this.suggestedIds = [];
        return;
      }

      const current = this.suggestions[this.suggestIndex];
      this.suggestedIds = current ? current.cards.map(id => id.toString()) : [];
    },

    // 推荐索引在界面上的展示（1/5）由组件根据 suggestIndex 计算
    async playCards(playerId: string, cards: Card[]) {
      if (!this.gameId) return;

      // Human action
      // Convert cards to IDs
      const cardIds = cards.map(c => parseInt(c.id));

      try {
        const newState = await gameApi.playerAction(this.gameId, cardIds);
        this.syncState(newState);

        // Check if next is AI
        if (!this.players[this.currentPlayerIndex].isHuman && !this.winnerId) {
          this.processAiTurn();
        }
      } catch (e) {
        console.error("Play failed", e);
        // TODO: Show error toast
        alert("Illegal move or server error");
      }
    },

    async passTurn() {
      if (!this.gameId) return;
      // Pass = empty cards
      try {
        const newState = await gameApi.playerAction(this.gameId, []);
        this.syncState(newState);

        if (!this.players[this.currentPlayerIndex].isHuman && !this.winnerId) {
          this.processAiTurn();
        }
      } catch (e) {
        console.error("Pass failed", e);
        alert("Cannot pass (Must beat if possible)");
      }
    },

    async processAiTurn() {
      if (!this.gameId || this.winnerId) return;

      // Delay for visual effect
      setTimeout(async () => {
        try {
          const newState = await gameApi.triggerAi(this.gameId);
          this.syncState(newState);

          // If still AI turn (next player is AI), trigger again
          if (!this.players[this.currentPlayerIndex].isHuman && !this.winnerId) {
            this.processAiTurn();
          }
        } catch (e) {
          console.error("AI failed", e);
        }
      }, 800); // 800ms delay
    }
  }
});
