"""Benchmark de débit : env de référence vs fast_env (mono-processus, parallèle, collecte PPO).

Usage :
  # 1) mono-processus — implémentation de référence (lancer avec PYTHONPATH=<checkout main>/src
  #    pour mesurer le code AVANT optimisation) ou rapide
  .venv/bin/python -m scripts.bench_fast_env single --impl ref  --games 6
  .venv/bin/python -m scripts.bench_fast_env single --impl fast --games 6
  # 2) parties complètes en parallèle (bots scriptés), N workers
  .venv/bin/python -m scripts.bench_fast_env parallel --episodes 320 --workers 1 2 4
  # 3) collecte PPO self-play : collect_games (réf.) vs collect_games_vec (SubprocVecTftEnv)
  .venv/bin/python -m scripts.bench_fast_env ppo --min-steps 20000 --workers 4

SPS = appels env.step() par seconde (1 step = une micro-action de chaque joueur vivant).
« agent-steps/s » = transitions (joueur, action) par seconde = ce que consomme PPO.
Chaque mesure est écrite en JSON (--out) pour docs/PERF_PROFILE.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def _resolver(name: str):
    from tft_goat.data.datatft import load_meta_stats
    from tft_goat.env.combat import HeuristicResolver

    if name == "engine":
        from tft_goat.engine.resolver import EngineResolver

        return EngineResolver()
    return HeuristicResolver(load_meta_stats())


def _play(env, seed: int, policy: str) -> tuple[int, int]:
    from tft_goat.agent.scripted import scripted_action

    rng = np.random.default_rng(seed)
    obs, infos = env.reset(seed=seed)
    steps = agent_steps = 0
    while env.agents:
        if policy == "scripted":
            acts = {a: scripted_action(env._state, env._state.players[a]) for a in env.agents}
        else:
            acts = {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}
        agent_steps += len(acts)
        obs, _, _, _, infos = env.step(acts)
        steps += 1
    return steps, agent_steps


def bench_single(args) -> list[dict]:
    import tft_goat
    from tft_goat.data.content import load_set

    content = load_set()
    out = []
    for resolver in args.resolvers:
        for policy in args.policies:
            if args.impl == "fast":
                from fast_env import FastTftEnv

                env = FastTftEnv(set_content=content, resolver=_resolver(resolver))
            else:
                from tft_goat.env.tft_env import TftEnv

                env = TftEnv(set_content=content, resolver=_resolver(resolver))
            games = args.games if resolver == "heuristic" else max(2, args.games // 2)
            _play(env, 10_000, policy)  # chauffe (imports, caches)
            t0 = time.perf_counter()
            steps = agent_steps = 0
            for s in range(games):
                a, b = _play(env, s, policy)
                steps += a
                agent_steps += b
            dt = time.perf_counter() - t0
            row = {
                "part": "single", "impl": args.impl, "resolver": resolver, "policy": policy,
                "games": games, "steps": steps, "seconds": round(dt, 3),
                "sps": round(steps / dt, 1), "agent_steps_per_s": round(agent_steps / dt, 1),
                "games_per_s": round(games / dt, 3),
                "tft_goat_path": os.path.dirname(tft_goat.__file__),
            }
            print(json.dumps(row))
            out.append(row)
    return out


def bench_parallel(args) -> list[dict]:
    from fast_env import run_episodes_parallel

    out = []
    seeds = list(range(args.episodes))
    for resolver in args.resolvers:
        for w in args.workers:
            t0 = time.perf_counter()
            obs_for = frozenset() if args.obs == "none" else None
            res = run_episodes_parallel(seeds, args.policy, n_workers=w, resolver=resolver,
                                        compute_obs_for=obs_for)
            dt = time.perf_counter() - t0
            steps = sum(r["steps"] for r in res)
            row = {
                "part": "parallel", "resolver": resolver, "policy": args.policy, "workers": w,
                "obs": args.obs,
                "episodes": len(res), "steps": steps, "seconds": round(dt, 2),
                "sps": round(steps / dt, 1), "episodes_per_s": round(len(res) / dt, 2),
                "mean_rounds": round(float(np.mean([r["rounds"] for r in res])), 2),
            }
            print(json.dumps(row))
            out.append(row)
    return out


def bench_ppo(args) -> list[dict]:
    import torch

    from fast_env import make_vec_env
    from fast_env.rollout_vec import collect_games_vec
    from tft_goat.agent.network import ActorCritic
    from tft_goat.agent.rollout import collect_games
    from tft_goat.data.content import load_set
    from tft_goat.env.tft_env import TftEnv

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(0)
    content = load_set()
    ref_env = TftEnv(set_content=content, resolver=_resolver("heuristic"))
    policy = ActorCritic(n_champ=ref_env.encoder.n_champ, n_trait=ref_env.encoder.n_trait)
    out = []

    t0 = time.perf_counter()
    b = collect_games(ref_env, policy, args.min_steps, 0.997, 0.95)
    dt = time.perf_counter() - t0
    row = {"part": "ppo_collect", "impl": "collect_games(TftEnv)", "transitions": len(b),
           "games": b.n_games, "seconds": round(dt, 2), "transitions_per_s": round(len(b) / dt, 1)}
    print(json.dumps(row)); out.append(row)

    for w in args.workers:
        venv = make_vec_env(w, resolver="heuristic", use_subprocess=w > 1)
        t0 = time.perf_counter()
        b = collect_games_vec(venv, policy, args.min_steps, 0.997, 0.95)
        dt = time.perf_counter() - t0
        venv.close()
        row = {"part": "ppo_collect", "impl": f"collect_games_vec({'Subproc' if w > 1 else 'Sync'}VecTftEnv x{w})",
               "transitions": len(b), "games": b.n_games, "seconds": round(dt, 2),
               "transitions_per_s": round(len(b) / dt, 1)}
        print(json.dumps(row)); out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="part", required=True)
    s = sub.add_parser("single")
    s.add_argument("--impl", choices=["ref", "fast"], default="fast")
    s.add_argument("--games", type=int, default=6)
    s.add_argument("--resolvers", nargs="+", default=["heuristic", "engine"])
    s.add_argument("--policies", nargs="+", default=["random", "scripted"])
    p = sub.add_parser("parallel")
    p.add_argument("--episodes", type=int, default=320)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--resolvers", nargs="+", default=["heuristic"])
    p.add_argument("--policy", default="scripted")
    p.add_argument("--obs", choices=["all", "none"], default="all",
                   help="none : bots scriptés seuls -> aucune obs encodée (ils lisent le GameState)")
    q = sub.add_parser("ppo")
    q.add_argument("--min-steps", type=int, default=20_000)
    q.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    q.add_argument("--torch-threads", type=int, default=1)
    for x in (s, p, q):
        x.add_argument("--out", default=None, help="fichier JSONL où ajouter les mesures")
    args = ap.parse_args()
    rows = {"single": bench_single, "parallel": bench_parallel, "ppo": bench_ppo}[args.part](args)
    if args.out:
        meta = {"python": platform.python_version(), "cpus": os.cpu_count(), "machine": platform.machine()}
        with Path(args.out).open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({**r, **meta}) + "\n")


if __name__ == "__main__":
    main()
