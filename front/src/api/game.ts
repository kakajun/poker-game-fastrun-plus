import axios from 'axios';

const API_BASE_URL = '/api'; // 使用 Vite 代理前缀

// 后端数据模型定义 (参考后端 src/api/models.py)
export interface CardModel {
  rank: number;
  id: number;
}

export interface PlayModel {
  type: string;
  cards: CardModel[];
  length: number;
  max_rank: number;
}

export interface ThinkingActionModel {
  play: string;
  regret: number;
  prob: number;
  cards: number[];
}

export interface ThinkingModel {
  player_idx: number;
  top_actions: ThinkingActionModel[];
  chosen_play: string;
}

export interface GameStateModel {
  game_id: string;
  current_player: number;
  hands: CardModel[][];
  last_play: PlayModel | null;
  last_play_player: number;
  winner: number;
  is_over: boolean;
  scores: number[];
  cards_played_count: number[];
  bomb_scores: number[];
  legal_actions: PlayModel[];
  thinking?: ThinkingModel;
}

export const gameApi = {
  async getModels(): Promise<string[]> {
    const response = await axios.get(`${API_BASE_URL}/models`);
    return response.data;
  },

  async startGame(modelName?: string): Promise<GameStateModel> {
    const response = await axios.post(`${API_BASE_URL}/game/start`, {
      model_name: modelName
    });
    return response.data;
  },

  async getState(gameId: string): Promise<GameStateModel> {
    const response = await axios.get(`${API_BASE_URL}/game/${gameId}/state`);
    return response.data;
  },

  async playerAction(gameId: string, cardIds: number[]): Promise<GameStateModel> {
    const response = await axios.post(`${API_BASE_URL}/game/${gameId}/action`, {
      card_ids: cardIds
    });
    return response.data;
  },

  async triggerAi(gameId: string): Promise<GameStateModel> {
    const response = await axios.post(`${API_BASE_URL}/game/${gameId}/ai`);
    return response.data;
  },

  // 人类回合的出牌建议：只计算不落子，多次调用可拿不同方案
  async suggest(gameId: string): Promise<ThinkingModel> {
    const response = await axios.get(`${API_BASE_URL}/game/${gameId}/suggest`);
    return response.data;
  }
};
