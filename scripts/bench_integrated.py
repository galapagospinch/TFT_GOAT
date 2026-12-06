"""Débit de la collecte PPO intégrée : TftEnv vs FastTftEnv, policy MLP vs attention.

Mesure le workload réel de l'entraînement (GameRunner in-process, lobby 2 learners + 6 bots
scriptés, inférence policy en batch dans le process principal). `--num-workers 0` : un seul process (gain de FastTftEnv à CPU égal) ;
`--num-workers 3` : configuration d'entraînement (3 workers de simulation).

    .venv/bin/python -m scripts.bench_integrated --content real --games 24 --out reports/bench_integrated.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from tft_goat.agent.collect import play_games
from tft_goat.agent.factory import build_policy
from tft_goat.agent.reward import RewardConfig
from tft_goat.agent.runner import EnvSpec, LobbySpec
from tft_goat.agent.vec import make_vec_runner


def bench(content: str, resolver: str, fast: bool, encoder: str, games: int, num_envs: int,
          num_workers: int = 0) -> dict:
    spec = EnvSpec(content=content, resolver=resolver, fast=fast)
    torch.manual_seed(0)
    policy = build_policy(encoder, spec.make(), {}).eval()
    vec = make_vec_runner(num_envs, num_workers, spec, RewardConfig.from_dict({"placement": 1.0}))
    lobby = LobbySpec(learner=2, scripted=6)
    try:
        t0 = time.perf_counter()
        batch, st = play_games(vec, policy, games, lambda _i: lobby, device="cpu", seed=4242,
                               gamma=0.995, lam=0.95)
        dt = time.perf_counter() - t0
    finally:
        vec.close()
    return {"content": content, "fast": fast, "encoder": encoder, "num_workers": num_workers,
            "games": st.n_games,
            "seconds": round(dt, 2), "games_per_s": round(st.n_games / dt, 3),
            "transitions": len(batch)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--content", default="real")
    p.add_argument("--resolver", default="heuristic")
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--encoders", default="mlp,attention")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for enc in a.encoders.split(","):
        for fast in (False, True):
            r = bench(a.content, a.resolver, fast, enc, a.games, a.num_envs, a.num_workers)
            rows.append(r)
            print(json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
