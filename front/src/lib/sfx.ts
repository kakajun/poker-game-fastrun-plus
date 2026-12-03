/**
 * 游戏音效引擎。
 *
 * 两条腿走路：
 * 1) 素材音（/sfx/*.mp3）：中文真人语音「对 A」「要不起」「炸弹」+ 甩牌/爆炸/输赢音乐，
 *    来自开源斗地主项目 palemoky/fight-the-landlord（GPL-3.0）的语音包。
 *    语音分女声（/sfx/*.mp3）与男声（/sfx/male/*.mp3）两套，甩牌/爆炸这类效果音两套共用。
 * 2) 合成音（WebAudio 现场生成）：按钮点击、托管开关、推荐这类不需要配音的 UI 反馈。
 *
 * 素材走 WebAudio 解码 + AudioBufferSource，延迟比 <audio> 低，且能叠着播。
 */

type SfxName = 'click' | 'toggle' | 'suggest' | 'turn' | 'warn' | 'win' | 'lose' | 'bomb' | 'play' | 'pass';

/** 需要预热的素材（首屏就会用到的） */
const CORE_CLIPS = [
  'play',
  'bomb',
  'deal',
  'turn',
  'win',
  'lose',
  'pass_guo',
  'pass_buyao',
  'last1',
  'type_bomb',
  'type_straight',
  'type_plane',
  'type_pairstraight',
];

const MUTE_KEY = 'poker.sfx.muted';
const VOICE_KEY = 'poker.sfx.voice';
const BASE = '/sfx/';

/** 不分音色的效果音：甩牌、炸弹、发牌、输赢、轮次提示 */
const EFFECT_CLIPS = new Set([
  'bomb',
  'deal',
  'lose',
  'plane',
  'play',
  'straight',
  'turn',
  'warning',
  'win',
]);

export type Voice = 'female' | 'male';

class SfxEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private wave: Uint8Array | null = null;
  private noise: AudioBuffer | null = null;
  private unlocked = false;
  private mutedState = false;
  private voiceState: Voice = 'female';
  private volume = 0.9;

  private clips = new Map<string, AudioBuffer | null>();
  private pending = new Map<string, Promise<AudioBuffer | null>>();
  private warmed = false;

  constructor() {
    try {
      this.mutedState = localStorage.getItem(MUTE_KEY) === '1';
    } catch {
      this.mutedState = false;
    }
    try {
      this.voiceState = localStorage.getItem(VOICE_KEY) === 'male' ? 'male' : 'female';
    } catch {
      this.voiceState = 'female';
    }
    if (typeof document !== 'undefined') {
      const wake = () => this.unlock();
      document.addEventListener('pointerdown', wake, { once: true, passive: true });
      document.addEventListener('keydown', wake, { once: true });
    }
  }

  get muted() {
    return this.mutedState;
  }

  setMuted(v: boolean) {
    this.mutedState = v;
    try {
      localStorage.setItem(MUTE_KEY, v ? '1' : '0');
    } catch {
      /* 隐私模式忽略 */
    }
    if (!v) this.unlock();
  }

  toggleMute() {
    this.setMuted(!this.mutedState);
    if (!this.mutedState) this.play('toggle');
  }

  /** 当前语音包音色 */
  get voice(): Voice {
    return this.voiceState;
  }

  /**
   * 切换女声 / 男声。缓存按「音色/文件名」分键，切换后旧缓存直接丢掉重拉，
   * 免得男声点出来还是女声。
   */
  setVoice(v: Voice) {
    if (v === this.voiceState) return;
    this.voiceState = v;
    try {
      localStorage.setItem(VOICE_KEY, v);
    } catch {
      /* 隐私模式忽略 */
    }
    this.clips.clear();
    this.pending.clear();
    this.warmed = false;
    if (!this.mutedState) {
      this.unlock();
      this.warmUp();
      // 立刻报一句，让玩家听到换成了哪一版
      void this.loadClip('pass_buyao').then((buf) => {
        if (buf) this.clip('pass_buyao');
      });
    }
  }

  toggleVoice() {
    this.setVoice(this.voiceState === 'female' ? 'male' : 'female');
  }

  /** 素材的缓存键 / 请求路径：效果音共用，语音按音色分目录 */
  private clipKey(name: string) {
    return EFFECT_CLIPS.has(name) ? name : `${this.voiceState}/${name}`;
  }

  setVolume(v: number) {
    this.volume = Math.min(Math.max(v, 0), 1);
    if (this.master) this.master.gain.value = this.volume;
  }

  /**
   * 当前输出的响度（0~1），给立绘做口型用。
   * 语音素材的 RMS 大多落在 0.02~0.2，乘个系数拉到口型可用的范围。
   */
  level(): number {
    const analyser = this.analyser;
    const wave = this.wave;
    if (!analyser || !wave || !this.ctx || this.ctx.state !== 'running') return 0;
    analyser.getByteTimeDomainData(wave);
    let sum = 0;
    for (let i = 0; i < wave.length; i++) {
      const v = (wave[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / wave.length);
    return Math.min(1, rms * 4.5);
  }

  /** 首次交互时创建 AudioContext（此时浏览器才允许出声） */
  unlock() {
    if (this.unlocked) {
      if (this.ctx?.state === 'suspended') void this.ctx.resume();
      return;
    }
    const Ctor = window.AudioContext || (window as any).webkitAudioContext;
    if (!Ctor) return;
    try {
      const ctx: AudioContext = new Ctor();
      const master = ctx.createGain();
      master.gain.value = this.volume;
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.knee.value = 20;
      comp.ratio.value = 5;
      comp.attack.value = 0.004;
      comp.release.value = 0.22;
      // 分析器串在 master 与压缩器之间：既不改变音色，又能实时拿到响度给立绘做口型
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.55;
      master.connect(analyser);
      analyser.connect(comp);
      comp.connect(ctx.destination);
      this.ctx = ctx;
      this.master = master;
      this.analyser = analyser;
      this.wave = new Uint8Array(analyser.fftSize);
      this.noise = this.makeNoise(1);
      this.unlocked = true;
      void ctx.resume();
      this.warmUp();
    } catch {
      /* 不支持就静默降级 */
    }
  }

  // ---------- 素材音 ----------

  private async loadClip(name: string): Promise<AudioBuffer | null> {
    const key = this.clipKey(name);
    if (this.clips.has(key)) return this.clips.get(key) ?? null;
    const running = this.pending.get(key);
    if (running) return running;

    const p = (async () => {
      try {
        const res = await fetch(`${BASE}${key}.mp3`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const raw = await res.arrayBuffer();
        const buf = await this.ctx!.decodeAudioData(raw);
        this.clips.set(key, buf);
        return buf;
      } catch {
        // 缺文件就当没有，不要影响游戏
        this.clips.set(key, null);
        return null;
      } finally {
        this.pending.delete(key);
      }
    })();
    this.pending.set(key, p);
    return p;
  }

  /** 空闲时把剩下的语音也拉下来，免得第一次报牌卡一下 */
  private warmUp() {
    if (this.warmed) return;
    this.warmed = true;
    const rest = ['type_trio_single', 'type_trio_pair', 'beat', 'beat_bigger', 'last2'];
    for (let r = 3; r <= 15; r++) {
      const k = RANK_KEY[r];
      rest.push(`single_${k}`, `pair_${k}`, `trio_${k}`);
    }
    const idle = (fn: () => void) =>
      'requestIdleCallback' in window ? (window as any).requestIdleCallback(fn, { timeout: 3000 }) : setTimeout(fn, 600);

    CORE_CLIPS.forEach((name) => void this.loadClip(name));
    idle(() => {
      rest.forEach((name, i) => setTimeout(() => void this.loadClip(name), i * 60));
    });
  }

  /**
   * 播一段素材。
   * gain 默认 1；delay 用于把语音压在甩牌音之后，听起来像「啪」+「对 A」。
   */
  clip(name: string, opts: { gain?: number; delay?: number } = {}) {
    if (this.mutedState || !name) return;
    if (import.meta.env.DEV) console.debug('[sfx]', name);
    if (!this.ctx || !this.master) {
      this.unlock();
      if (!this.ctx || !this.master) return;
    }
    const ctx = this.ctx;
    if (ctx.state === 'suspended') void ctx.resume();
    const start = () => {
      const buf = this.clips.get(this.clipKey(name));
      if (!buf) {
        void this.loadClip(name);
        return;
      }
      try {
        const src = ctx.createBufferSource();
        src.buffer = buf;
        const g = ctx.createGain();
        g.gain.value = opts.gain ?? 1;
        src.connect(g);
        g.connect(this.master!);
        src.start();
      } catch {
        /* 单次失败不影响游戏 */
      }
    };
    if (opts.delay) setTimeout(start, opts.delay * 1000);
    else start();
  }

  // ---------- 合成音（UI 反馈） ----------

  play(name: SfxName) {
    if (this.mutedState) return;
    if (!this.ctx || !this.master) {
      this.unlock();
      if (!this.ctx || !this.master) return;
    }
    const ctx = this.ctx;
    if (ctx.state === 'suspended') void ctx.resume();
    const t = ctx.currentTime + 0.01;
    try {
      switch (name) {
        case 'click': this.click(t); break;
        case 'toggle': this.toggle(t); break;
        case 'suggest': this.suggest(t); break;
        case 'turn': this.clip('turn'); break;
        case 'warn': this.clip('warning'); break;
        case 'win': this.clip('win'); break;
        case 'lose': this.clip('lose'); break;
        case 'bomb': this.clip('bomb'); break;
        case 'play': this.clip('play'); break;
        case 'pass': this.clip('pass_guo'); break;
      }
    } catch {
      /* 单次播放失败不影响游戏 */
    }
  }

  private makeNoise(seconds: number) {
    const ctx = this.ctx!;
    const len = Math.max(1, Math.floor(ctx.sampleRate * seconds));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  /** 一段噪声，走过带通/高通，做出「嗒」「唰」的质感 */
  private noiseHit(
    t: number,
    opts: { dur: number; gain: number; type?: BiquadFilterType; from: number; to?: number; q?: number; attack?: number },
  ) {
    const ctx = this.ctx!;
    const src = ctx.createBufferSource();
    src.buffer = this.noise;

    const filter = ctx.createBiquadFilter();
    filter.type = opts.type ?? 'bandpass';
    filter.Q.value = opts.q ?? 1;
    filter.frequency.setValueAtTime(opts.from, t);
    if (opts.to && opts.to !== opts.from) {
      filter.frequency.exponentialRampToValueAtTime(Math.max(40, opts.to), t + opts.dur);
    }

    const g = ctx.createGain();
    const attack = opts.attack ?? 0.004;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(opts.gain, t + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t + opts.dur);

    src.connect(filter);
    filter.connect(g);
    g.connect(this.master!);
    src.start(t);
    src.stop(t + opts.dur + 0.02);
  }

  private tone(
    t: number,
    opts: {
      type?: OscillatorType;
      from: number;
      to?: number;
      dur: number;
      gain: number;
      attack?: number;
      vibrato?: { rate: number; depth: number };
    },
  ) {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    osc.type = opts.type ?? 'sine';
    osc.frequency.setValueAtTime(opts.from, t);
    if (opts.to && opts.to !== opts.from) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, opts.to), t + opts.dur);
    }
    if (opts.vibrato) {
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfo.frequency.value = opts.vibrato.rate;
      lfoGain.gain.value = opts.vibrato.depth;
      lfo.connect(lfoGain);
      lfoGain.connect(osc.frequency);
      lfo.start(t);
      lfo.stop(t + opts.dur + 0.05);
    }
    const g = ctx.createGain();
    const attack = opts.attack ?? 0.008;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(opts.gain, t + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t + opts.dur);
    osc.connect(g);
    g.connect(this.master!);
    osc.start(t);
    osc.stop(t + opts.dur + 0.05);
  }

  /** UI 点击：极短的「嗒」 */
  private click(t: number) {
    this.noiseHit(t, { dur: 0.035, gain: 0.32, type: 'highpass', from: 1800, q: 0.7 });
    this.tone(t, { type: 'square', from: 1200, to: 900, dur: 0.03, gain: 0.12 });
  }

  /** 托管开关：机械「咔哒」 */
  private toggle(t: number) {
    this.noiseHit(t, { dur: 0.05, gain: 0.3, type: 'bandpass', from: 2400, q: 1.4 });
    this.tone(t + 0.01, { type: 'square', from: 660, to: 440, dur: 0.07, gain: 0.14 });
  }

  /** 推荐出牌：两音上滑 */
  private suggest(t: number) {
    this.tone(t, { type: 'triangle', from: 880, to: 1174, dur: 0.1, gain: 0.22 });
    this.tone(t + 0.09, { type: 'triangle', from: 1318, dur: 0.14, gain: 0.18 });
  }
}

/** 点数 3~15 对应的语音文件后缀 */
export const RANK_KEY: Record<number, string> = {
  3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: '10',
  11: 'J', 12: 'Q', 13: 'K', 14: 'A', 15: '2',
};

export const sfx = new SfxEngine();
