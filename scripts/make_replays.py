"""Génère des replays JSON (dashboard) à partir d'un checkpoint `scripts/train_real.py`.

Usage :
  .venv/bin/python -m scripts.make_replays --policy runs/real_ppo_v1/policy.pt --ppo-games 4 --scripted-games 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dashboard.replay_logger import EpisodeRecorderFactory, save_replay
from fast_env import run_episodes_parallel
from fast_env.vector_env import SeatPolicies
from scripts.fast_ppo_and_replays import PPOSeat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", default="ppo")
    ap.add_argument("--ppo-games", type=int, default=4)
    ap.add_argument("--scripted-games", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=2_000_000)
    ap.add_argument("--out", default="replays")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ck = torch.load(args.policy, map_location="cpu", weights_only=False)
    seat = PPOSeat(ck["state_dict"], ck["n_champ"], ck["n_trait"], ck["hidden"])
    names = {"player_0": args.label, **{f"player_{i}": "scripted" for i in range(1, 8)}}
    meta = {"source": "scripts/make_replays.py", "policy": str(args.policy)}
    out = Path(args.out)
    seeds = list(range(args.seed0, args.seed0 + args.ppo_games))
    for r in run_episodes_parallel(seeds, SeatPolicies({"player_0": seat}), n_workers=args.workers,
                                   compute_obs_for=frozenset({"player_0"}),
                                   recorder_factory=EpisodeRecorderFactory(names, meta)):
        print(save_replay(r["replay"], out / f"{args.label}_vs_scripted_seed{r['seed']}.json"), r["placements"]["player_0"])
    seeds = list(range(args.seed0 + 1000, args.seed0 + 1000 + args.scripted_games))
    allscr = {f"player_{i}": "scripted" for i in range(8)}
    for r in run_episodes_parallel(seeds, "scripted", n_workers=args.workers, compute_obs_for=frozenset(),
                                   recorder_factory=EpisodeRecorderFactory(allscr, {"source": "scripts/make_replays.py"})):
        print(save_replay(r["replay"], out / f"scripted_x8_seed{r['seed']}.json"))


if __name__ == "__main__":
    main()
