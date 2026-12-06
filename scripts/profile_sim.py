"""Profilage cProfile de la boucle de simulation 8 joueurs (macro-env + combat + encodage).

Usage : .venv/bin/python -m scripts.profile_sim [--games 20] [--resolver heuristic|engine]
        [--policy random|scripted] [--top 30]

Mesure le temps réel d'une boucle `TftEnv.step()` complète (application des actions, masques,
shop, traits, combat via le resolver, encodage des observations) et imprime les fonctions les
plus coûteuses (tottime / cumtime). Les résultats sont consignés dans docs/PERF_PROFILE.md.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time

import numpy as np

from tft_goat.agent.scripted import scripted_action
from tft_goat.data.datatft import load_meta_stats
from tft_goat.env.combat import HeuristicResolver
from tft_goat.env.tft_env import TftEnv


def make_resolver(name: str):
    if name == "engine":
        from tft_goat.engine.resolver import EngineResolver

        return EngineResolver()
    return HeuristicResolver(load_meta_stats())


def play(env: TftEnv, seed: int, policy: str) -> int:
    rng = np.random.default_rng(seed)
    obs, infos = env.reset(seed=seed)
    steps = 0
    while env.agents:
        if policy == "scripted":
            acts = {a: scripted_action(env._state, env._state.players[a]) for a in env.agents}
        else:
            acts = {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}
        obs, _, _, _, infos = env.step(acts)
        steps += 1
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--resolver", default="heuristic", choices=["heuristic", "engine"])
    ap.add_argument("--policy", default="random", choices=["random", "scripted"])
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--sort", default="tottime")
    args = ap.parse_args()

    env = TftEnv(resolver=make_resolver(args.resolver))
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    steps = sum(play(env, s, args.policy) for s in range(args.games))
    prof.disable()
    dt = time.perf_counter() - t0
    print(f"{args.games} parties, {steps} env-steps, {dt:.2f}s sous profiler "
          f"-> {steps / dt:.1f} steps/s (profiler inclus)")
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats(args.sort).print_stats(args.top)
    print(s.getvalue())


if __name__ == "__main__":
    main()
