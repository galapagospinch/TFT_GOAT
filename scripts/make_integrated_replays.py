"""Replays dashboard (schéma tft_goat.replay/1) pour les checkpoints du trainer intégré.

Accepte les checkpoints `tft_goat.ppo.v1` MLP comme attention (`load_policy` reconstruit le
bon réseau). Le siège player_0 est joué par la policy (échantillonnée, comme l'éval principale),
les 7 autres par le bot scripté, sur FastTftEnv contenu réel + resolver heuristique.

    .venv/bin/python -m scripts.make_integrated_replays \
        --policy mlp_ft=runs/integrated_mlp_ft/policy_final.pt --games 2 --out replays/integrated
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dashboard.replay_logger import EpisodeRecorderFactory, save_replay
from fast_env import run_episodes_parallel
from fast_env.vector_env import SeatPolicies


class CheckpointSeat:
    """Politique picklable : recharge le checkpoint dans le worker (CPU, 1 thread)."""

    def __init__(self, path: str, greedy: bool = False, seed: int = 0):
        self.path, self.greedy, self.seed = str(path), greedy, seed
        self._net = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_net"] = None
        return d

    def __call__(self, env, agent, obs, info, rng):
        from tft_goat.agent.checkpoint import load_policy
        from tft_goat.agent.obs import batch_masks, batch_obs

        if self._net is None:
            torch.set_num_threads(1)
            torch.manual_seed(self.seed)
            self._net, _ = load_policy(self.path, "cpu", env=env)
        o, m = batch_obs([obs]), batch_masks([info["action_mask"]])
        with torch.no_grad():
            if self.greedy:
                return int(self._net.act_greedy(o, m).item())
            return int(self._net.act(o, m)[0].item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True, metavar="LABEL=CKPT")
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--scripted-games", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=3_000_000)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", default="replays/integrated")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out = Path(args.out)
    seeds = list(range(args.seed0, args.seed0 + args.games))
    for spec in args.policy:
        label, path = spec.split("=", 1)
        names = {"player_0": label, **{f"player_{i}": "scripted" for i in range(1, 8)}}
        meta = {"source": "scripts/make_integrated_replays.py", "policy": path,
                "mode": "greedy" if args.greedy else "sample"}
        seat = CheckpointSeat(path, greedy=args.greedy)
        for r in run_episodes_parallel(seeds, SeatPolicies({"player_0": seat}), n_workers=args.workers,
                                       compute_obs_for=frozenset({"player_0"}),
                                       recorder_factory=EpisodeRecorderFactory(names, meta)):
            p = save_replay(r["replay"], out / f"{label}_vs_scripted_seed{r['seed']}.json")
            print(p, "placement", r["placements"]["player_0"], flush=True)
    if args.scripted_games:
        seeds = list(range(args.seed0 + 1000, args.seed0 + 1000 + args.scripted_games))
        allscr = {f"player_{i}": "scripted" for i in range(8)}
        for r in run_episodes_parallel(seeds, "scripted", n_workers=args.workers, compute_obs_for=frozenset(),
                                       recorder_factory=EpisodeRecorderFactory(allscr, {"source": "scripts/make_integrated_replays.py"})):
            print(save_replay(r["replay"], out / f"scripted_x8_seed{r['seed']}.json"))


if __name__ == "__main__":
    main()
