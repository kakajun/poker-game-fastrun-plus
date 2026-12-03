# Poker Game FastRun AI（跑得快 AI）

![桌面端对局界面](docs/images/screenshot-desktop.jpg)

三人跑得快 AI 工程：规则引擎、合法信息集编码、全动作策略网、numpy 推理服务与前端页面。

规则口径见 `plan/mainRule.md`：48 张无花色牌（3-K 各 4 张、A 3 张、2 1 张），每人 16 张，**必压 + 顶大 + 无下注**。计分含基础分、炸弹（+20/-10）与春天（±30）。

> 历史文档 `plan/VAD_CFR_Architecture.md`、`plan/MCCFR_TRANSFORMATION_PLAN.md` 记录的是早期探索，不代表当前线上策略。当前部署的是 `policy_v4` 策略网。

## 界面

前端是 Vue 3 + Vite 单页应用，主打**手机横屏对局**，桌面端同时展示 AI 思考面板。

| 区域 | 说明 |
|---|---|
| 顶部记牌器 | 13 个点数（3~2）各自**外面还剩几张**：`48 − 已出 − 自己手牌`。自己出牌数字不动，只有对手出牌才递减 |
| 手牌区 | 同点数的牌按列叠放，只露出点数与花色；整行宽度按列数计算后居中，不遮盖左侧点数 |
| 出牌区 | 当前轮次场上最大的牌，尺寸随舞台高度缩放 |
| 推荐出牌 | 轮到自己时点一下，AI 给出一个出牌方案并自动选中对应手牌；再点切换下一个（最多 6 个），确认后按 Play 打出 |
| 托管按钮 | 右下角；托管中变红显示「取消托管」 |
| 音效开关 | 托管左边的小喇叭，静音状态存 localStorage；关掉后所有语音与音效都停 |
| 音色切换 | 小喇叭左边的「女声 / 男声」，点一下换整套报牌语音（会试听一句），选择同样存 localStorage |
| AI 思考面板 | 桌面端右侧常显；手机紧凑模式默认收起，避免挡牌 |
| 横屏适配 | 手机竖屏打开会整体旋转成横屏；矮屏（如 `844×390`）进入紧凑模式，按舞台高度等比缩放牌面与字号 |
| 对手立绘 | WebGL2 渲染的 2.5D 角色（呼吸 / 眨眼 / 视线跟随鼠标 / 头发摆动 / 说话口型），模型不是图片 |

牌面用一张 1550×809 的雪碧图（`front/src/assets/cards-sprite.webp`，透明底 + 细描边），所有尺寸都由 `front/src/style.css` 的 `--card-h-*` 变量驱动；`Hand.vue` 里的牌高常量必须与 CSS 保持一致。

## 对手立绘（2.5D 角色）

两个对手不是静态图，而是 [livliv-dev/player](https://github.com/livliv-dev/player) 渲染的骨骼角色：单文件 `.livliv` 包（约 0.5 MB），WebGL2 绘制，自带呼吸、眨眼、视线跟随、头发物理摆动；轮到某人时点一次头，出炸弹时「变脸」一下，结算时赢的笑、输的垮。

- 组件 `front/src/components/BotAvatar.vue`；模型放 `front/public/chars/`，`GamePage.vue` 顶部的 `CHARACTERS` 表里登记，Bot 1 = `max`（男）、Bot 2 = `stella`（女），另备一个 `kujiraq` 可随时换。
- 播放器是**动态 import**，不进主包；WebGL2 不可用、模型加载失败或 WebGL 上下文被回收时，自动退回 `front/src/assets/bots/` 里的静态立绘。
- 口型跟语音走：`sfx.ts` 把 `AnalyserNode` 串在输出链上，`level()` 给出实时响度，`BotAvatar` 用 `player.use()` 驱动 `mouthOpen`，报牌语音一响嘴就动。
- 这两个模型的表情只有 `smile` / `shy` / `angry` / `sad`，**没有 `surprised`**，传不存在的 id 会被静默忽略；炸弹受惊因此用 `angry`。
- **资源许可另算，不适用本仓库 MIT**：`max` / `stella` 走 LivLiv Featured Characters License（个人可商用、需署名 `Characters: LivLiv (livliv.ai)`）；`kujiraq` 是 **CC BY-NC-SA 4.0，禁止商业使用**。详见 `front/public/chars/LICENSE.md`。

## 音效与语音

出牌/过牌/报单/输赢都有声音，走联机棋牌那套：**真人中文语音 + 拟音**，UI 反馈用 WebAudio 现场合成（不占体积）。

| 时机 | 声音 |
|---|---|
| 开局 | 发牌声 |
| 出牌 | 甩牌「唰啪」+ 报牌语音（单张报点数、对子「对 A」、三张、顺子、连对、飞机、三带一/二） |
| 四张同点数 | 爆炸声 + 「炸弹」+ 整桌震一下 |
| 要不起 | 「要不起」（自己过牌是「过」） |
| 轮到玩家 | 轮到你提示音 |
| 对手只剩 1 张 | 「我就剩一张牌啦」 |
| 结算 | 胜利 / 失败音乐 |

- 播放器在 `front/src/lib/sfx.ts`：素材走 `fetch → decodeAudioData → AudioBufferSource`，延迟比 `<audio>` 低且能叠播；点击、托管这类 UI 音是现场合成的方波/噪声，不需要文件。
- 素材放在 `front/public/sfx/`（127 个 mp3，共 738 KB）：`sfx/*.mp3` 是**女声**语音 + 9 个共用效果音，`sfx/male/*.mp3` 是同一套台词的**男声**版本。首屏只预热 13 个核心音，其余在 `requestIdleCallback` 里按需拉取。
- 右下角喇叭左边的「女声 / 男声」按钮可切换音色，选择存 `localStorage`（`poker.sfx.voice`），切换时会试听一句「要不起」；缓存按「音色/文件名」分键，切过去不会串音。
- 浏览器要求音频必须由用户手势启动：第一次点屏幕/按键时会自动 `unlock()`，在此之前的声音会被丢弃（不影响游戏）。
- 单独试听：打开 `/sfx-preview.html`（本地 dev 或线上均可），页面顶部可切女声 / 男声。
- **素材来源**：[palemoky/fight-the-landlord](https://github.com/palemoky/fight-the-landlord) 的中文语音包（男女两套，原仓库 GPL-3.0）；如果要把本项目用于闭源分发，需要自行替换这批语音文件。男声比女声少 1 条「看牌」台词，`pass_kan` / `pass_yaobuqi` 用同一份「不要 / 要不起」补齐。

## 当前线上策略

| 项 | 值 |
|---|---|
| 模型 | `models/policy_v4.pt` → 运行期用 `models/policy_v4.npz` |
| 网络 | `PolicyNetV3`（flatten 历史，**纯 MLP**） |
| 输入 | state 97 维 + 有序历史 128×8 + 每个合法动作 28 维 |
| 决策 | 全部合法动作打分；净分优先 + 胜率守卫 `win_guard=0.005`；残局用精确解（`endgame_cards=16`, `k=3`） |
| 推理 | **numpy 前向，运行镜像不含 torch** |
| gate 实测 | 对 greedy 胜率 61.2%（+4.58pt，CI [0.029, 0.062]）；对 m2 净分 +0.50（CI [0.121, 0.882]） |
| 残局阈值复核 | 2026-12-03 冻结分片 1034 deals：16/k3 vs 14/k6 净分 +0.093（CI [0.059, 0.131]，greedy）/ +0.055（[0.023, 0.087]，m2）均显著；胜率 +0.29pp / +0.19pp，CI 覆盖 0 |

完整评测与阈值见 `models/policy_v4.pt.json` 的 `gate` 字段。

## 快速开始

### 方式 A：直接用镜像包

仓库不含预构建镜像。先在能构建的机器上导出，再拷到目标机：

```bash
./scripts/build-image.sh -t latest --save      # 产出 poker-fastrun-latest.tar.gz
scp poker-fastrun-latest.tar.gz root@<host>:/root/
```

目标机上加载并启动，单容器同时提供前端页面和 API：

```bash
docker load -i poker-fastrun-latest.tar.gz
docker run -d -p 9551:80 --restart unless-stopped --name poker-fastrun poker-fastrun:latest
```

浏览器打开 `http://localhost:9551`。后端 API 见下表；FastAPI 文档仅在容器内 `http://127.0.0.1:8000/docs`，未对外映射。

### 方式 B：从源码构建镜像

一体化镜像：前端构建、后端、nginx 三层打进同一个镜像，一个容器对外只开 80。

```bash
# 在 WSL / Linux 里（Windows 也可用 scripts\build-image.cmd 转进去）
./scripts/build-image.sh                 # tag 用 git 短哈希，同时打 :latest
./scripts/build-image.sh -t v1.2.0       # 指定 tag
./scripts/build-image.sh -p docker.m.daocloud.io/library/   # 走国内基础镜像源
./scripts/build-image.sh --save          # 顺带导出 tar.gz，便于 scp 到服务器
./scripts/build-image.sh --run           # 构建完直接替换同名容器并做健康检查
```

脚本等价于下面这条命令，CI 里也可以直接这么调：

```bash
docker build -t poker-fastrun:latest .
# 国内网络加：--build-arg BASE_PREFIX=docker.m.daocloud.io/library/
```

多阶段构建：前端 `vite build` → `dist/`，运行时 Python 3.11-slim + nginx，nginx 托管静态页并把 `/api/` 反代到本地 uvicorn（8000）。history 路由刷新由 `try_files ... /index.html` 兜住。

### 方式 C：本地开发（前后端分离）

后端需要 Python 与 numpy/fastapi/uvicorn/pydantic；**只有重新导出权重或训练时才需要 torch**：

```bash
pip install fastapi uvicorn pydantic numpy
PYTHONPATH=. python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

前端（Node 18+）：

```bash
cd front
npm install
npm run dev          # http://localhost:5173，/api 代理到 8000
```

## API

| 端点 | 说明 |
|---|---|
| `GET /models` | 可用模型：`policy-v4`、`m2-rule`、`m2-search` |
| `POST /game/start` | 开局，body `{"model_name":"policy-v4"}` |
| `GET /game/{id}/state` | 当前状态 |
| `POST /game/{id}/action` | 人类出牌，body `{"card_ids":[...]}` |
| `GET /game/{id}/suggest` | 人类回合的出牌建议，按 AI 排序返回最多 6 个候选动作（只算不落子） |
| `POST /game/{id}/ai` | AI 走一步，返回状态与 `thinking.top_actions` |

## 重新导出模型权重

训练产出 `.pt` 后，必须重新导出 npz，运行镜像才能用上新权重：

```bash
# 开发机（需 torch）
PYTHONPATH=. python tools/export_npz.py models/policy_v4.pt

# 校验 numpy 前向与 torch 一致
PYTHONPATH=. python tools/verify_numpy_net.py models/policy_v4.pt
```

导出脚本只支持 `history_mode="flatten"`。`.pt` 不会被打进运行镜像。

## 目录

```text
src/
├── fastrun/          # 不可变状态机、规则、动作生成
├── core/             # 旧引擎（可变形，不用于 CFR/搜索）
├── eval/             # 拆牌手数、控制权、计分目标、M1 规则策略
├── net/              # encode_v3 (97/28)、PolicyNetV3、numpy_model
├── arena/            # Agent：规则/搜索/策略网/NumpyPolicyAgent
├── search/           # PIMC、残局 max-n 精确解
├── api/              # FastAPI 服务
└── train_*.py        # 训练入口
tools/                # 竞技场、数据生成、权重导出与校验
front/                # Vue 3 + Vite 单页前端
├── src/pages/        # HomePage（选模型开局）、GamePage（对局主界面）
├── src/components/   # Card / Hand / BotAvatar / RankCounter / LandscapeFrame
├── src/store/        # Pinia 状态，含记牌器 remainingByRank 口径
├── src/lib/          # rules 牌型判定、sfx 音效引擎（含口型响度）
├── src/composables/  # useStage（舞台尺寸）、useTheme
├── public/chars/     # 对手 2.5D 角色包（.livliv + 许可）
├── public/sfx/       # 语音与音效素材（mp3，女声在根目录、男声在 male/）
└── src/style.css     # 牌面尺寸与紧凑模式缩放变量
deploy/               # nginx.conf、start.sh
models/               # policy_v4.pt / .npz / 元数据
plan/                 # 规则口径、v2 计划、历史架构与设计笔记
docs/images/          # README 截图
```

## 评测与 CI

- 竞技场：`tools/arena_m1.py`、`tools/arena_m3.py`，按 deal 聚类做 paired bootstrap。
- 模型评测：`src/evaluate/evaluator.py`，报表输出到 `src/evaluate/reports/`。
- CI：push 到 `main` 或打 `v*.*.*` 标签时，GitHub Actions 构建 amd64/arm64 镜像并推送到 `ghcr.io`。

## 注意事项

- 规则是 3 人且「保本」使计分非严格零和，因此**不能声称收敛到纳什均衡**；当前指标是净分与胜率。
- 容器默认没有鉴权。公网部署时请限制安全组来源 IP，或在前面加带认证的反向代理。
- `plan/PLAN.md` 是 v2 迭代计划，含验收门槛与消融矩阵；改动策略请先读它。

## 许可证

代码采用 [MIT 许可证](LICENSE)：可自由使用、修改、分发，保留版权声明即可。

`front/public/sfx/` 下的语音/音效素材来自 [palemoky/fight-the-landlord](https://github.com/palemoky/fight-the-landlord)，其上架的是男女两套中文语音包，按该项目 **GPL-3.0** 许可使用——这部分素材不适用 MIT，闭源分发前请自行替换。

`front/public/chars/` 下的角色模型来自 [livliv-dev/player](https://github.com/livliv-dev/player)，同样不适用 MIT，条款见 `front/public/chars/LICENSE.md`：

- `max`、`stella`：LivLiv Featured Characters License 1.1——个人可商用，但**必须署名** `Characters: LivLiv (livliv.ai)`，公司/组织商用需先取得授权。
- `kujiraq`：**CC BY-NC-SA 4.0，禁止任何商业使用**，且需署名 `Kujira: 上善無形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv`。以公司名义或商业化发布时，请先替换掉这个角色（当前对局默认不使用它）。

模型包自带 LivLiv 的角标水印（免费导出的标记），播放器不提供关闭开关。

**贴图已压缩**：三个包原始共 2.0 MB，用 `python tools/optimize_chars.py --scale 0.5 --quality 90` 把大于 400×400 的贴图等比缩到一半（`model.json` 里的目标矩形不动，只降采样精度），现在 `kujiraq` 0.47 MB、`stella` 0.46 MB、`max` 0.35 MB，合计 1.27 MB；封面占位图另缩到 520px 高、共 0.09 MB。桌面立绘是 224×336 CSS px、dpr 2 需要 448×672 设备像素，缩一半后仍有 512×768，肉眼无差别。

注意脚本会处理 `public/chars/` 下**所有** `.livliv`，对已经压过的包再跑一次会再缩一半，所以不要顺手重复执行。**改的是模型贴图，属于对原角色的修改**，仍按各自条款使用。
