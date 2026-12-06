"""Replays dashboard (schéma tft_goat.replay/1) de lobbies de ligue : 8 sièges mixtes.

Par défaut 2 sièges par modèle (comme le format « mixed » de scripts/eval_league.py), sièges
fixes (player_0-1 = 1er modèle, …, les sièges restants = bot scripté). Politiques échantillonnées.

    .venv/bin/python -m scripts.make_selfplay_replays \
        --model selfplay=runs/selfplay_league/policy_final.pt \
        --model mlp_ft=reports/checkpoints/integrated_mlp_ft_set17.pt \
        --model attention=reports/checkpoints/integrated_attention_bc_set17.pt \
        --games 3 --out replays/selfplay
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dashboard.replay_logger import EpisodeRecorderFactory, save_replay
from fast_env import run_episodes_parallel
from fast_env.vector_env import SeatPolicies
from scripts.make_integrated_replays import CheckpointSeat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=CKPT")
    ap.add_argument("--seats-per-model", type=int, default=2)
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=7_000_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resolver", default="heuristic", help="heuristic | engine (alias tick)")
    ap.add_argument("--prefix", default="league_mixed")
    ap.add_argument("--out", default="replays/selfplay")
    args = ap.parse_args()

    seats, names, labels = {}, {}, []
    k = 0
    for spec in args.model:
        label, path = spec.split("=", 1)
        labels.append(label)
        for _ in range(args.seats_per_model):
            seats[f"player_{k}"] = CheckpointSeat(path, seed=k)
            names[f"player_{k}"] = label
            k += 1
    for i in range(k, 8):
        names[f"player_{i}"] = "scripted"
    meta = {"source": "scripts/make_selfplay_replays.py", "mode": "sample", "resolver": args.resolver,
            "models": dict(s.split("=", 1) for s in args.model)}
    out = Path(args.out)
    seeds = list(range(args.seed0, args.seed0 + args.games))
    for r in run_episodes_parallel(seeds, SeatPolicies(seats), n_workers=args.workers, resolver=args.resolver,
                                   compute_obs_for=frozenset(seats),
                                   recorder_factory=EpisodeRecorderFactory(names, meta)):
        p = save_replay(r["replay"], out / f"{args.prefix}_seed{r['seed']}.json")
        ranking = sorted(r["placements"].items(), key=lambda kv: kv[1])
        print(p, " > ".join(f"{pl}:{names[s]}" for s, pl in ranking), flush=True)


if __name__ == "__main__":
    main()
