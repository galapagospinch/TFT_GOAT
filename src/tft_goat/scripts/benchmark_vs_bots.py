"""Benchmark de checkpoints contre les bots (scriptés / aléatoires), sortie JSON.

Usage :
  .venv/bin/python -m tft_goat.scripts.benchmark_vs_bots \
      --ckpt attention=runs/attn/best.pt --ckpt mlp=runs/mlp/best.pt \
      --games 64 --out reports/attention_benchmark.json

Pour chaque checkpoint : placement moyen / top4 / win (greedy et échantillonné) contre 7 bots
scriptés, et contre 7 bots aléatoires ; plus des statistiques de décision par stage (mix
d'actions, or moyen, niveau, taille du board). Référence : le bot scripté lui-même joue le
siège de l'agent (~4.5 attendu par symétrie).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from ..agent.bot_eval import EvalResult, eval_vs_bots
from ..agent.factory import load_checkpoint
from ..agent.scripted import scripted_action
from ..data.sample import build_sample_content
from ..data.content import load_set
from ..env.actions import (
    BENCH_BOARD_START,
    BUY_SHOP_START,
    BUY_XP,
    EQUIP,
    FIELD_BENCH_START,
    PASS,
    PICK_AUGMENT_START,
    PICK_GOD_START,
    REROLL,
    REROLL_AUGMENT,
    SELL_BENCH_START,
)
from ..env.rounds import stage_of
from ..env.tft_env import TftEnv


def action_group(a: int) -> str:
    if a == PASS:
        return "pass"
    if a == REROLL:
        return "reroll"
    if a == BUY_XP:
        return "buy_xp"
    if BUY_SHOP_START <= a < SELL_BENCH_START:
        return "buy"
    if SELL_BENCH_START <= a < FIELD_BENCH_START:
        return "sell"
    if FIELD_BENCH_START <= a < BENCH_BOARD_START:
        return "field"
    if BENCH_BOARD_START <= a < EQUIP:
        return "unfield"
    if a == EQUIP:
        return "equip"
    if PICK_AUGMENT_START <= a < PICK_GOD_START or a == REROLL_AUGMENT:
        return "augment"
    return "god"


GROUPS = ("buy", "sell", "field", "unfield", "reroll", "buy_xp", "equip", "pass", "augment", "god")


def stage_profile(res: EvalResult) -> dict:
    by_stage: dict[int, Counter] = defaultdict(Counter)
    for rnd, act, *_ in res.decisions:
        by_stage[stage_of(rnd)][action_group(act)] += 1
    snaps: dict[int, list] = defaultdict(list)
    for game in res.round_snapshots:
        for rnd, lvl, gold, board in game:
            snaps[stage_of(rnd)].append((lvl, gold, board))
    n_games = max(len(res.placements), 1)
    prof = {}
    for st in sorted(set(by_stage) | set(snaps)):
        c = by_stage.get(st, Counter())
        tot = sum(c.values())
        arr = np.array(snaps.get(st, [(np.nan,) * 3]), dtype=float)
        prof[st] = {
            "decisions_per_game": tot / n_games,
            "action_share": {g: (c[g] / tot if tot else 0.0) for g in GROUPS},
            "mean_level": float(np.nanmean(arr[:, 0])),
            "mean_gold": float(np.nanmean(arr[:, 1])),
            "mean_board": float(np.nanmean(arr[:, 2])),
            "rounds_observed": int(len(snaps.get(st, []))),
        }
    return prof


def bench_one(env, policy=None, policy_fn=None, games=64, seed=900_000) -> dict:
    out = {}
    g = eval_vs_bots(policy, env, games, "scripted", greedy=True, seed=seed, policy_fn=policy_fn)
    out["vs_scripted_greedy"] = g.summary()
    out["stage_profile"] = stage_profile(g)
    out["placements_greedy"] = g.placements
    if policy is not None:
        s = eval_vs_bots(policy, env, games, "scripted", greedy=False, seed=seed)
        out["vs_scripted_sampled"] = s.summary()
    r = eval_vs_bots(policy, env, min(games, 32), "random", greedy=True, seed=seed,
                     policy_fn=policy_fn)
    out["vs_random_greedy"] = r.summary()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", default=[], help="nom=chemin.pt")
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--content", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--seed", type=int, default=900_000)
    p.add_argument("--out", default="reports/attention_benchmark.json")
    args = p.parse_args()
    torch.set_num_threads(2)

    content = build_sample_content() if args.content == "synthetic" else load_set()
    env = TftEnv(set_content=content)
    results = {}
    results["scripted_bot_reference"] = bench_one(
        env, policy_fn=lambda e, a, o, i: scripted_action(e._state, e._state.players[a]),
        games=args.games, seed=args.seed,
    )
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        policy, ck = load_checkpoint(path, env)
        res = bench_one(env, policy, games=args.games, seed=args.seed)
        res["checkpoint"] = {"path": path, "encoder_type": ck["encoder_type"],
                             "model_cfg": ck["model_cfg"], "extra": ck["extra"],
                             "n_params": sum(p.numel() for p in policy.parameters())}
        results[name] = res
        s = res["vs_scripted_greedy"]
        print(f"{name:20s} vs scripted : {s['mean_placement']:.2f} ± {s['placement_sem']:.2f} "
              f"top4 {s['top4_rate']:.2f} win {s['win_rate']:.2f}", flush=True)
    s = results["scripted_bot_reference"]["vs_scripted_greedy"]
    print(f"{'scripted (référence)':20s} vs scripted : {s['mean_placement']:.2f} ± "
          f"{s['placement_sem']:.2f} top4 {s['top4_rate']:.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
