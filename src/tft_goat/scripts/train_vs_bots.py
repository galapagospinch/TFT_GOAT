"""Entraînement PPO de l'agent contre les bots scriptés, encodeur `mlp` ou `attention`.

Usage :
  .venv/bin/python -m tft_goat.scripts.train_vs_bots --config configs/attention_ppo.yaml
  .venv/bin/python -m tft_goat.scripts.train_vs_bots --config configs/attention_ppo.yaml \
      --encoder-type mlp --out runs/mlp_vs_bots
  # surcharge ponctuelle d'une clé du YAML : --set ppo.lr=1e-4 --set reward.hp_delta=0.5

Logs : <out>/log.jsonl (une ligne par itération + lignes d'éval), checkpoints <out>/*.pt
(`best.pt` = meilleur placement moyen en éval, `final.pt`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from ..agent.bc import behavior_clone, collect_scripted_demos
from ..agent.bot_eval import eval_vs_bots
from ..agent.bot_rollout import RewardConfig, collect_vs_bots
from ..agent.config import PPOConfig
from ..agent.factory import ENCODER_TYPES, build_policy, n_params, save_checkpoint
from ..agent.ppo_fast import ppo_update_fast
from ..data.content import load_set
from ..data.sample import build_sample_content
from ..env.tft_env import TftEnv


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def make_envs(content_kind: str, n: int) -> list[TftEnv]:
    content = build_sample_content() if content_kind == "synthetic" else load_set()
    return [TftEnv(set_content=content) for _ in range(n)]


def ppo_config(cfg: dict[str, Any], lr: float) -> PPOConfig:
    p = cfg["ppo"]
    return PPOConfig(
        gamma=float(p["gamma"]), gae_lambda=float(p["gae_lambda"]), lr=lr,
        clip_coef=float(p["clip_coef"]), value_coef=float(p["value_coef"]),
        entropy_coef=float(p["entropy_coef"]), max_grad_norm=float(p["max_grad_norm"]),
        update_epochs=int(p["update_epochs"]), minibatch_size=int(p["minibatch_size"]),
        seed=int(cfg["train"]["seed"]),
    )


def train(cfg: dict[str, Any]) -> Path:
    t_cfg = cfg["train"]
    seed = int(t_cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(t_cfg.get("torch_threads", 2)))
    rng = np.random.default_rng(seed)

    envs = make_envs(cfg["content"], int(t_cfg["n_envs"]))
    eval_env = make_envs(cfg["content"], 1)[0]
    enc_type = cfg["encoder_type"]
    policy = build_policy(enc_type, envs[0], cfg["model"])
    base_lr = float(cfg["ppo"]["lr"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=base_lr, eps=1e-5)
    reward_cfg = RewardConfig(**{k: float(v) for k, v in cfg["reward"].items()})
    opponents = {k: float(v) for k, v in cfg["opponents"].items() if float(v) > 0}

    out = Path(t_cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log_f = open(out / "log.jsonl", "w")

    def log(rec: dict) -> None:
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    total = int(t_cfg["total_episodes"])
    per_iter = int(t_cfg["episodes_per_iter"])
    n_iters = int(np.ceil(total / per_iter))
    print(f"encoder={enc_type} params={n_params(policy):,} episodes={total} iters={n_iters}")
    log({"type": "meta", "encoder_type": enc_type, "n_params": n_params(policy), "config": cfg})

    best = float("inf")
    episodes = 0
    t0 = time.time()

    bc = cfg.get("bc") or {}
    if int(bc.get("games", 0)) > 0:
        demos = collect_scripted_demos(eval_env, int(bc["games"]), float(cfg["ppo"]["gamma"]),
                                       seed=seed * 1_000_000 + 77_000)
        print(f"BC : {len(demos[2])} décisions du bot scripté ({bc['games']} parties)")
        behavior_clone(
            policy, demos, epochs=int(bc.get("epochs", 4)), lr=float(bc.get("lr", 1e-3)),
            log=lambda r: (log({"type": "bc", **r}), print(r, flush=True)),
        )
        del demos
        policy.eval()
        res = eval_vs_bots(policy, eval_env, n_games=int(t_cfg["eval_games"]),
                           opponent="scripted", greedy=True, seed=500_000)
        s0 = res.summary()
        log({"type": "eval", "iter": 0, "episodes": 0, **s0})
        print(f"     EVAL après BC : place {s0['mean_placement']:.2f} ± "
              f"{s0['placement_sem']:.2f} top4 {s0['top4_rate']:.2f}", flush=True)
        best = s0["mean_placement"]
        save_checkpoint(out / "best.pt", policy, enc_type, cfg["model"],
                        {"iter": 0, "episodes": 0, "eval": s0})
    for it in range(1, n_iters + 1):
        frac = 1.0 - (it - 1) / n_iters
        lr = base_lr * frac if cfg["ppo"].get("lr_anneal", False) else base_lr
        for g in optimizer.param_groups:
            g["lr"] = lr
        pcfg = ppo_config(cfg, lr)

        policy.train()
        batch, st = collect_vs_bots(
            envs, policy, per_iter, pcfg.gamma, pcfg.gae_lambda, reward_cfg, opponents,
            agent_seats=int(t_cfg["agent_seats"]), rng=rng, seed_offset=seed * 1_000_000 + it * 1000,
        )
        episodes += st["episodes"]
        m = ppo_update_fast(policy, optimizer, batch, pcfg)
        ev_var = float(
            1 - np.var(batch.returns - batch.values) / (np.var(batch.returns) + 1e-8)
        )
        rec = {
            "type": "train", "iter": it, "episodes": episodes, "transitions": len(batch),
            "mean_placement": st["mean_placement"], "top4_rate": st["top4_rate"],
            "win_rate": st["win_rate"], "entropy": m["entropy"], "value_loss": m["value_loss"],
            "policy_loss": m["policy_loss"], "approx_kl": m["approx_kl"],
            "clipfrac": m["clipfrac"], "explained_var": ev_var, "lr": lr,
            "elapsed_s": round(time.time() - t0, 1), "action_hist": st["action_hist"],
        }
        log(rec)
        print(
            f"it {it:3d} ep {episodes:5d} | place {st['mean_placement']:.2f} "
            f"top4 {st['top4_rate']:.2f} | H {m['entropy']:.3f} V {m['value_loss']:.4f} "
            f"EV {ev_var:+.2f} KL {m['approx_kl']:.4f} | trans {len(batch):5d} | {time.time() - t0:6.0f}s",
            flush=True,
        )

        if it % int(t_cfg["eval_every"]) == 0 or it == n_iters:
            policy.eval()
            res = eval_vs_bots(policy, eval_env, n_games=int(t_cfg["eval_games"]),
                               opponent="scripted", greedy=True, seed=500_000)
            s = res.summary()
            log({"type": "eval", "iter": it, "episodes": episodes, **s})
            print(f"     EVAL greedy vs scripted : place {s['mean_placement']:.2f} "
                  f"± {s['placement_sem']:.2f} top4 {s['top4_rate']:.2f}", flush=True)
            save_checkpoint(out / f"it{it}.pt", policy, enc_type, cfg["model"],
                            {"iter": it, "episodes": episodes, "eval": s})
            if s["mean_placement"] < best:
                best = s["mean_placement"]
                save_checkpoint(out / "best.pt", policy, enc_type, cfg["model"],
                                {"iter": it, "episodes": episodes, "eval": s})

    save_checkpoint(out / "final.pt", policy, enc_type, cfg["model"],
                    {"iter": n_iters, "episodes": episodes})
    log_f.close()
    print(f"terminé : {episodes} épisodes, meilleur éval {best:.2f}, checkpoints dans {out}/")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/attention_ppo.yaml")
    p.add_argument("--encoder-type", choices=ENCODER_TYPES, default=None)
    p.add_argument("--total-episodes", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", action="append", default=[], help="surcharge YAML : a.b=valeur")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    if args.encoder_type:
        cfg["encoder_type"] = args.encoder_type
    if args.total_episodes:
        cfg["train"]["total_episodes"] = args.total_episodes
    if args.out:
        cfg["train"]["out"] = args.out
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    train(cfg)


if __name__ == "__main__":
    main()
