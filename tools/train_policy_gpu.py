"""GPU 常驻训练 v4 策略网（对标 `tools/train_policy.py`）。

慢的根源不在算子，而在数据搬运：CPU 版每个 batch 都要用 Python 循环
把变长的候选动作拼成 `(batch, kmax, 28)`，再把 12 个张量逐个拷到显存。
本脚本改成：

  * `state` / `history` 只从 CPU 拷到 GPU 一次；
  * 候选动作按 K 分桶、预先 pad 成定长张量并常驻显存；
  * 训练与评估全程只做显存内索引，不再有逐行拼 batch 和 H2D 拷贝。

损失、选模规则、checkpoint meta 与 `tools/train_policy.py` 完全一致，
产物可直接被 `PolicyAgent` / `NumpyPolicyAgent` 加载。

运行（GPU 环境，例如 ComfyUI 自带的 python_embeded）:
  python tools/train_policy_gpu.py \
      --data "data/cf_v4_r6.train.w*.npz,data/cf_v4_r6.val.w*.npz" \
      --out models/policy_v4.pt --epochs 30 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tools")):
    if path not in sys.path:
        sys.path.insert(0, path)

from train_policy import (load_dataset, masked_listwise_loss,  # noqa: E402
                          pairwise_loss)

from src.eval.objective import OBJECTIVE_VERSION, ObjectiveConfig  # noqa: E402
from src.fastrun.config import DEFAULT_RULES  # noqa: E402
from src.net.encode_v3 import (ACTION_VERSION, EVENT_DIM,  # noqa: E402
                               FEATURE_VERSION, HISTORY_STEPS, MOVE_DIM,
                               STATE_DIM)
from src.net.model import ENGINE_VERSION, PolicyNetV3, save  # noqa: E402

# 候选动作数的分桶上界：每个样本进第一个 >= K 的桶，桶内 pad 到该上界。
BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)


class Bucket:
    """一个分桶：定长 pad 后的候选张量，全部常驻显存。"""

    def __init__(self, kmax: int, device: torch.device):
        self.kmax = kmax
        self.device = device
        self.rows = torch.empty(0, dtype=torch.long, device=device)
        self.actions = torch.empty(0)
        self.win = torch.empty(0)
        self.score = torch.empty(0)
        self.win_se = torch.empty(0)
        self.score_se = torch.empty(0)
        self.base_score = torch.empty(0)
        self.spring_score = torch.empty(0)
        self.bomb_score = torch.empty(0)
        self.spring_opponents = torch.empty(0)
        self.full_spring = torch.empty(0)
        self.mask = torch.empty(0)

    def __len__(self) -> int:
        return int(self.rows.numel())

    def fill(self, data: dict, rows: np.ndarray) -> None:
        n = len(rows)
        move_dim = data["actions"].shape[1]
        acts = np.zeros((n, self.kmax, move_dim), dtype=np.float32)
        win = np.zeros((n, self.kmax), dtype=np.float32)
        score = np.zeros((n, self.kmax), dtype=np.float32)
        wse = np.zeros((n, self.kmax), dtype=np.float32)
        sse = np.zeros((n, self.kmax), dtype=np.float32)
        base_s = np.zeros((n, self.kmax), dtype=np.float32)
        spring_s = np.zeros((n, self.kmax), dtype=np.float32)
        bomb_s = np.zeros((n, self.kmax), dtype=np.float32)
        spring_opp = np.zeros((n, self.kmax), dtype=np.float32)
        full_spring = np.zeros((n, self.kmax), dtype=np.float32)
        mask = np.zeros((n, self.kmax), dtype=np.float32)
        for j, row in enumerate(rows):
            a, b = int(data["offsets"][row]), int(data["offsets"][row + 1])
            k = b - a
            acts[j, :k] = data["actions"][a:b]
            win[j, :k] = data["win"][a:b]
            score[j, :k] = data["score"][a:b]
            wse[j, :k] = data["win_se"][a:b]
            sse[j, :k] = data["score_se"][a:b]
            base_s[j, :k] = data["base_score"][a:b]
            spring_s[j, :k] = data["spring_score"][a:b]
            bomb_s[j, :k] = data["bomb_score"][a:b]
            spring_opp[j, :k] = data["spring_opponents"][a:b]
            full_spring[j, :k] = data["full_spring"][a:b]
            mask[j, :k] = 1.0

        def gpu(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)

        self.rows = torch.from_numpy(rows.astype(np.int64)).to(self.device)
        self.actions = gpu(acts)
        self.win = gpu(win)
        self.score = gpu(score)
        self.win_se = gpu(wse)
        self.score_se = gpu(sse)
        self.base_score = gpu(base_s)
        self.spring_score = gpu(spring_s)
        self.bomb_score = gpu(bomb_s)
        self.spring_opponents = gpu(spring_opp)
        self.full_spring = gpu(full_spring)
        self.mask = gpu(mask)

    def batch(self, sel: torch.Tensor, state: torch.Tensor,
              history: torch.Tensor) -> dict:
        """`sel` 是本桶内的**局部位置**；状态用全局行号去取。"""
        return {
            "state": state[self.rows[sel]],
            "history": history[self.rows[sel]],
            "actions": self.actions[sel],
            "win": self.win[sel],
            "score": self.score[sel],
            "win_se": self.win_se[sel],
            "score_se": self.score_se[sel],
            "base_score": self.base_score[sel],
            "spring_score": self.spring_score[sel],
            "bomb_score": self.bomb_score[sel],
            "spring_opponents": self.spring_opponents[sel],
            "full_spring": self.full_spring[sel],
            "mask": self.mask[sel],
        }


class GpuStore:
    """train/val 的显存驻留数据集：状态全局一份，候选按桶定长。

    注意：`rows` 存的是**全局行号**（指向 `data` 的全量样本），
    train/val 共用同一份全量 `state` / `history` 张量。
    """

    def __init__(self, data: dict, indices: np.ndarray,
                 state: torch.Tensor, history: torch.Tensor,
                 device: torch.device, tag: str):
        self.device = device
        self.state = state
        self.history = history
        k = (data["offsets"][indices + 1] - data["offsets"][indices])
        self.buckets = []
        assigned = np.zeros(len(indices), dtype=bool)
        for limit in BUCKETS:
            take = (~assigned) & (k <= limit)
            if not take.any():
                continue
            assigned[take] = True
            bucket = Bucket(limit, device)
            bucket.fill({"actions": data["actions"],
                         "offsets": data["offsets"],
                         **{key: data[key] for key in (
                             "win", "score", "win_se", "score_se",
                             "base_score", "spring_score", "bomb_score",
                             "spring_opponents", "full_spring")}},
                        indices[take])
            self.buckets.append(bucket)
        if not assigned.all():
            raise SystemExit("bucket table too small for candidate count")
        self.n = int(assigned.sum())
        sizes = [len(b) for b in self.buckets]
        print(f"  {tag}: {self.n} states in {len(self.buckets)} buckets "
              f"(sizes {sizes[:6]}{'...' if len(sizes) > 6 else ''})")


def compute_loss(model, b: dict, args) -> torch.Tensor:
    win, score = model(b["state"], b["history"], b["actions"])
    mask = b["mask"]
    if args.loss == "pairwise":
        main_w = pairwise_loss(win, b["win"], mask, args.pairs, None)
        main_s = pairwise_loss(score, b["score"], mask, args.pairs, None)
    else:
        main_w = masked_listwise_loss(win, b["win"], mask, args.win_temp)
        main_s = masked_listwise_loss(score, b["score"], mask, args.score_temp)
    m = mask > 0.5
    # 绝对标签只作弱辅助，且按标签标准误降权（与 CPU 版一致）。
    sample_w = 1.0 / (1.0 + 2.0 * (b["win_se"] + b["score_se"]) / 2.0)
    bce = F.binary_cross_entropy_with_logits(
        win[m], b["win"][m], reduction="none")
    mse = F.mse_loss(score[m], b["score"][m], reduction="none")
    aux = ((0.25 * bce + mse) * sample_w[m]).mean()
    return main_s + args.win_weight * main_w + args.aux_weight * aux


@torch.no_grad()
def evaluate(model, store: GpuStore, args,
             objective: ObjectiveConfig) -> dict:
    model.eval()
    total = 0.0
    count = 0
    regret_w = regret_s = 0.0
    picked_spring = picked_bomb = picked_full = 0.0
    pair_hits = pair_total = 0
    for bucket in store.buckets:
        if len(bucket) == 0:
            continue
        for start in range(0, len(bucket), args.eval_batch):
            stop = min(start + args.eval_batch, len(bucket))
            sel = torch.arange(start, stop, device=bucket.device)
            b = bucket.batch(sel, store.state, store.history)
            win, score = model(b["state"], b["history"], b["actions"])
            mask = b["mask"]
            loss = masked_listwise_loss(score, b["score"], mask,
                                        args.score_temp)
            loss = loss + args.win_weight * masked_listwise_loss(
                win, b["win"], mask, args.win_temp)
            total += float(loss) * len(mask)
            count += len(mask)

            masked_win = win.masked_fill(mask < 0.5, -1e9)
            if objective.score_primary:
                best_w = masked_win.max(-1, keepdim=True).values
                eligible = mask.bool() & (win >= best_w - objective.win_guard)
                masked_score = score.masked_fill(~eligible, -1e9)
                pick = masked_score.argmax(-1, keepdim=True)
            else:
                pick = masked_win.argmax(-1, keepdim=True)
            sw = b["win"].gather(1, pick).squeeze(1)
            ss = b["score"].gather(1, pick).squeeze(1)
            true_best_w = b["win"].masked_fill(mask < 0.5, -1e9).max(-1).values
            true_best_s = b["score"].masked_fill(mask < 0.5, -1e9).max(-1).values
            regret_w += float((true_best_w - sw).sum())
            regret_s += float((true_best_s - ss).sum())
            picked_spring += float(b["spring_score"].gather(1, pick).sum())
            picked_bomb += float(b["bomb_score"].gather(1, pick).sum())
            picked_full += float(b["full_spring"].gather(1, pick).sum())

            pred_diff = win.unsqueeze(2) - win.unsqueeze(1)
            true_diff = b["win"].unsqueeze(2) - b["win"].unsqueeze(1)
            valid_pair = (mask.unsqueeze(2) > 0.5) & (
                mask.unsqueeze(1) > 0.5)
            ar = torch.arange(win.size(1), device=win.device)
            tri = ar.view(1, -1, 1) < ar.view(1, 1, -1)
            valid_pair &= tri & (true_diff.abs() > 1e-4)
            pair_hits += int(((pred_diff > 0) == (true_diff > 0))[
                valid_pair].sum())
            pair_total += int(valid_pair.sum())
    return {
        "loss": total / max(1, count),
        "regret_win": regret_w / max(1, count),
        "regret_score": regret_s / max(1, count),
        "spring_mean": picked_spring / max(1, count),
        "bomb_mean": picked_bomb / max(1, count),
        "full_spring_rate": picked_full / max(1, count),
        "pairwise_acc": pair_hits / max(1, pair_total),
        "n": count,
    }


def train_one(train_store: GpuStore, val_store: GpuStore, args, seed: int,
              device: torch.device) -> tuple:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PolicyNetV3(hidden=args.hidden,
                        history_mode=args.history_mode).to(device)
    if args.compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    steps_per_epoch = max(1, (train_store.n + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_epoch)
    objective = ObjectiveConfig(mode=args.objective_mode,
                               win_guard=args.win_guard)
    use_amp = args.amp and device.type == "cuda"
    amp_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
               if use_amp else nullcontext())

    best_score = float("inf")
    candidates = []
    bad_epochs = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot = 0.0
        steps = 0
        for bucket in train_store.buckets:
            n = len(bucket)
            if n == 0:
                continue
            perm = torch.randperm(n, device=device)
            for start in range(0, n, args.batch):
                sel = perm[start:start + args.batch]
                b = bucket.batch(sel, train_store.state, train_store.history)
                with amp_ctx:
                    loss = compute_loss(model, b, args)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach())
                steps += 1
        fit_s = time.perf_counter() - t0
        val = evaluate(model, val_store, args, objective)
        print(f"seed {seed} epoch {ep:2d} loss={tot/max(1,steps):.4f} "
              f"val_regret_win={val['regret_win']:.4f} "
              f"val_regret_score={val['regret_score']:.4f} "
              f"spring={val['spring_mean']:+.3f} "
              f"bomb={val['bomb_mean']:+.3f} "
              f"pairwise={val['pairwise_acc']:.2%} "
              f"fit={fit_s:.2f}s", flush=True)
        state = {k: v.detach().cpu().clone()
                 for k, v in model.state_dict().items()}
        candidates.append((val["regret_win"], val["regret_score"], state, val))
        if val["regret_score"] < best_score - 1e-5:
            best_score = val["regret_score"]
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"seed {seed} early stop at epoch {ep}")
                break

    if not candidates:
        raise RuntimeError("no training epochs completed")
    min_win = min(c[0] for c in candidates)
    eligible = [c for c in candidates
                if c[0] <= min_win + args.win_tolerance]
    best = min(eligible, key=lambda c: c[1])
    model.load_state_dict(best[2])
    return model, best[1], best[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str,
                    default=("data/cf_v4.train.w*.npz,"
                             "data/cf_v4.val.w*.npz"),
                    help="只允许 train/val 分片；test 分片会被拒绝")
    ap.add_argument("--out", type=str, default="models/policy_v4.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--history-mode", choices=("flatten", "gru"),
                    default="flatten")
    ap.add_argument("--loss", choices=("listwise", "pairwise"),
                    default="listwise")
    ap.add_argument("--objective-mode",
                    choices=("score_primary", "win_primary"),
                    default="score_primary")
    ap.add_argument("--win-guard", type=float, default=0.01)
    ap.add_argument("--win-weight", type=float, default=0.25,
                    help="胜率排序损失的辅助权重")
    ap.add_argument("--win-tolerance", type=float, default=0.02,
                    help="选模允许的胜率 regret 容差")
    ap.add_argument("--win-temp", type=float, default=0.2)
    ap.add_argument("--score-temp", type=float, default=0.15)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--amp", action="store_true",
                    help="前向/损失用 bf16 自动混合精度（默认关闭以对齐 CPU 版）")
    ap.add_argument("--compile", action="store_true",
                    help="用 torch.compile 包裹模型（首次编译有额外开销）")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda 不可用：请用带 GPU 的 torch 环境运行，"
                         "或显式指定 --device cpu")
    device = torch.device(args.device)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"torch={torch.__version__}")

    t0 = time.perf_counter()
    data = load_dataset(args.data)
    train_idx = np.flatnonzero(data["split"] == 0)
    val_idx = np.flatnonzero(data["split"] == 1)
    if args.max_samples > 0:
        train_idx = train_idx[:args.max_samples]
        val_idx = val_idx[:max(1, args.max_samples // 10)]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise SystemExit("need train and val samples (check generator split)")
    overlap = set(int(x) for x in data["deal_id"][train_idx]) & set(
        int(x) for x in data["deal_id"][val_idx])
    if overlap:
        raise SystemExit(f"deal leakage between train/val: "
                         f"{sorted(overlap)[:5]}")

    state_all = torch.from_numpy(
        data["states"].astype(np.float32)).to(device)
    history_all = torch.from_numpy(
        data["history"].astype(np.float32)).to(device)
    train_store = GpuStore(data, train_idx, state_all, history_all, device,
                           "train")
    val_store = GpuStore(data, val_idx, state_all, history_all, device, "val")
    mem = (f"{torch.cuda.memory_allocated() / 2**20:.0f}MB"
           if device.type == "cuda" else "-")
    print(f"loaded in {time.perf_counter() - t0:.1f}s "
          f"train={train_store.n} val={val_store.n} "
          f"actions={len(data['actions'])} device={device} gpu_mem={mem}")

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    best_score = float("inf")
    best_path = None
    best_meta = None
    for seed in seeds:
        t_seed = time.perf_counter()
        model, score, val = train_one(train_store, val_store, args, seed,
                                      device)
        seed_path = f"{stem}.seed{seed}{ext or '.pt'}"
        meta = {
            "model_type": PolicyNetV3.model_type,
            "feature_version": FEATURE_VERSION,
            "action_version": ACTION_VERSION,
            "engine_version": ENGINE_VERSION,
            "state_dim": STATE_DIM,
            "move_dim": MOVE_DIM,
            "history_steps": HISTORY_STEPS,
            "event_dim": EVENT_DIM,
            "history_mode": args.history_mode,
            "hidden": args.hidden,
            "rule_hash": DEFAULT_RULES.hash(),
            "samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "train_deals": int(len(np.unique(data["deal_id"][train_idx]))),
            "val_deals": int(len(np.unique(data["deal_id"][val_idx]))),
            "seed": seed,
            "seeds": seeds,
            "loss": args.loss,
            "objective_mode": args.objective_mode,
            "objective_version": OBJECTIVE_VERSION,
            "win_guard": args.win_guard,
            "win_weight": args.win_weight,
            "win_tolerance": args.win_tolerance,
            "win_temp": args.win_temp,
            "score_temp": args.score_temp,
            "aux_weight": args.aux_weight,
            "val": val,
            "trainer": "gpu_resident",
            "amp": bool(args.amp),
        }
        save(seed_path, model.cpu(), meta)
        print(f"saved {seed_path} (val utility regret={score:.4f}, "
              f"{time.perf_counter() - t_seed:.1f}s)", flush=True)
        if score < best_score:
            best_score = score
            best_path = seed_path
            best_meta = meta

    if best_path and os.path.abspath(best_path) != os.path.abspath(args.out):
        shutil.copyfile(best_path, args.out)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(best_meta, f, ensure_ascii=False, indent=2)
    print(f"best: {best_path} -> {args.out} "
          f"(total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
