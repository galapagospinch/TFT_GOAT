"""Replays XAI (schéma tft_goat.replay/1 + champs `xai` optionnels) pour le dashboard.

Chaque siège listé est joué par `XaiPolicySeat` : à chaque décision, top-5 des actions légales
(probabilités de la politique), V(s) du critique, entropie et — encodeur attention — poids
d'attention [CLS] -> tokens. Les autres sièges sont des bots scriptés. Combat : moteur tick
(`EngineResolver`) par défaut, contenu Set 17 réel.

Échantillons par défaut (3 parties dans `replays/xai/`) :
  1. MLP fine-tuné sur le moteur tick (meilleur modèle moteur, PR #6) vs 7 scriptés
  2. Attention (BC, seul checkpoint attention versionné) vs 7 scriptés
  3. MLP moteur (P0) + Attention (P1) dans le même lobby vs 6 scriptés

    .venv/bin/python -m scripts.make_xai_replays            # les 3 échantillons
    .venv/bin/python -m scripts.make_xai_replays --game label=P0CKPT[,P1CKPT] --seed 123
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dashboard.replay_logger import EpisodeRecorderFactory, save_replay
from fast_env.vector_env import SeatPolicies, _EnvSpec, play_episode
from tft_goat.agent.xai import XaiPolicySeat

ENGINE_MLP = "reports/checkpoints/integrated_mlp_ft_engine_long_set17.pt"
ATTENTION = "reports/checkpoints/integrated_attention_bc_set17.pt"

DEFAULT_GAMES = [
    ("engine_mlp_vs_scripted", [("mlp_ft_engine", ENGINE_MLP)]),
    ("attention_vs_scripted", [("attention_bc", ATTENTION)]),
    ("engine_mlp_and_attention_lobby", [("mlp_ft_engine", ENGINE_MLP), ("attention_bc", ATTENTION)]),
]


def record_game(seats: list[tuple[str, str]], seed: int, resolver: str = "engine",
                content: str = "real", greedy: bool = False, env=None) -> dict:
    """Joue une partie : sièges 0..k-1 = checkpoints (avec XAI), le reste = scriptés."""
    learners = {f"player_{i}": s for i, s in enumerate(seats)}
    if env is None:
        env = _EnvSpec(resolver, content, frozenset(learners))()
    pols = {pid: XaiPolicySeat(path, greedy=greedy, seed=seed, label=label)
            for pid, (label, path) in learners.items()}
    names = {f"player_{i}": "scripted" for i in range(8)}
    names.update({pid: label for pid, (label, _) in learners.items()})
    meta = {"source": "scripts/make_xai_replays.py", "mode": "greedy" if greedy else "sample",
            "policies": {pid: path for pid, (_, path) in learners.items()}}
    r = play_episode(env, SeatPolicies(pols), seed,
                     recorder_factory=EpisodeRecorderFactory(names, meta))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", action="append", metavar="NAME=CKPT[,CKPT...]",
                    help="partie personnalisée (label = nom du fichier)")
    ap.add_argument("--seed", type=int, default=4_000_000)
    ap.add_argument("--resolver", default="engine", choices=("engine", "heuristic"))
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", default="replays/xai")
    args = ap.parse_args()

    games = DEFAULT_GAMES
    if args.game:
        games = []
        for spec in args.game:
            name, paths = spec.split("=", 1)
            games.append((name, [(Path(p).stem, p) for p in paths.split(",")]))
    out = Path(args.out)
    for i, (name, seats) in enumerate(games):
        seed = args.seed + i
        r = record_game(seats, seed, resolver=args.resolver, greedy=args.greedy)
        n = sum(len(pr.get("xai", [])) for rd in r["replay"]["rounds"] for pr in rd["players"].values())
        p = save_replay(r["replay"], out / f"{name}_seed{seed}.json")
        pl = {f"P{k.split('_')[1]}": r["placements"][k] for k in r["replay"]["xai"]["seats"]}
        print(f"{p}  placements {pl}  décisions XAI {n}  {r['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
