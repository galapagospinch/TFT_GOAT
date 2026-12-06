"""Étape 3 : PPO léger entraîné sur l'env parallèle, puis grand tournoi PPO vs bots scriptés
(+ génération de replays JSON pour le dashboard).

Usage :
  .venv/bin/python -m scripts.fast_ppo_and_replays --iterations 12 --rollout-steps 20000 \
      --workers 4 --eval-episodes 320 --replays 6

Sorties :
  runs/fast_ppo/policy.pt              checkpoint (gitignoré)
  runs/fast_ppo/report.json            métriques d'entraînement + éval + débit mesuré
  replays/*.json                       replays (PPO siège 0 vs 7 scriptés, et 8 scriptés)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dashboard.replay_logger import EpisodeRecorderFactory, save_replay
from fast_env import make_vec_env, run_episodes_parallel
from fast_env.rollout_vec import collect_games_vec
from fast_env.vector_env import SeatPolicies
from tft_goat.agent.config import PPOConfig
from tft_goat.agent.network import ActorCritic
from tft_goat.agent.obs import batch_masks, batch_obs
from tft_goat.agent.ppo import ppo_update


class PPOSeat:
    """Politique picklable : reconstruit le réseau dans le worker (CPU, 1 thread), greedy."""

    def __init__(self, state_dict: dict, n_champ: int, n_trait: int, hidden_dim: int):
        self.state_dict = {k: v.cpu() for k, v in state_dict.items()}
        self.n_champ, self.n_trait, self.hidden_dim = n_champ, n_trait, hidden_dim
        self._net = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_net"] = None
        return d

    def __call__(self, env, agent, obs, info, rng):
        if self._net is None:
            torch.set_num_threads(1)
            self._net = ActorCritic(self.n_champ, self.n_trait, hidden_dim=self.hidden_dim)
            self._net.load_state_dict(self.state_dict)
            self._net.eval()
        with torch.no_grad():
            return int(self._net.act_greedy(batch_obs([obs]), batch_masks([info["action_mask"]])).item())


def stats(placements: list[int]) -> dict:
    a = np.array(placements, dtype=float)
    return {"n": len(a), "mean_placement": round(float(a.mean()), 3), "win_rate": round(float((a == 1).mean()), 3),
            "top4_rate": round(float((a <= 4).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--rollout-steps", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--eval-episodes", type=int, default=320)
    ap.add_argument("--replays", type=int, default=6)
    ap.add_argument("--out", default="runs/fast_ppo")
    ap.add_argument("--replay-dir", default="replays")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cfg = PPOConfig(rollout_steps=args.rollout_steps, hidden_dim=args.hidden)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": vars(args), "train": []}

    # ---------------------------------------------------------------- entraînement self-play
    venv = make_vec_env(args.n_envs, resolver="heuristic", use_subprocess=True)
    from tft_goat.data.content import load_set
    from tft_goat.env.encoding import Encoder

    enc = Encoder(load_set())
    policy = ActorCritic(enc.n_champ, enc.n_trait, hidden_dim=cfg.hidden_dim)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    t_train = time.perf_counter()
    seed = 0
    for it in range(1, args.iterations + 1):
        t0 = time.perf_counter()
        batch = collect_games_vec(venv, policy, cfg.rollout_steps, cfg.gamma, cfg.gae_lambda, seed0=seed)
        seed += 10_000
        t1 = time.perf_counter()
        m = ppo_update(policy, opt, batch, cfg)
        t2 = time.perf_counter()
        row = {"it": it, "transitions": len(batch), "games": batch.n_games,
               "mean_game_len": round(batch.mean_game_len, 1), "collect_s": round(t1 - t0, 2),
               "update_s": round(t2 - t1, 2), "collect_transitions_per_s": round(len(batch) / (t1 - t0), 1),
               **{k: round(v, 4) for k, v in m.items()}}
        report["train"].append(row)
        print(json.dumps(row), flush=True)
    venv.close()
    report["train_seconds"] = round(time.perf_counter() - t_train, 1)
    torch.save(policy.state_dict(), out / "policy.pt")

    # ---------------------------------------------------------------- tournoi PPO vs scriptés
    seat = PPOSeat(policy.state_dict(), enc.n_champ, enc.n_trait, cfg.hidden_dim)
    seats = {"player_0": seat}
    seat_names = {"player_0": "ppo", **{f"player_{i}": "scripted" for i in range(1, 8)}}
    seeds = list(range(100_000, 100_000 + args.eval_episodes))
    t0 = time.perf_counter()
    res = run_episodes_parallel(seeds, SeatPolicies(seats), n_workers=args.workers,
                                resolver="heuristic", compute_obs_for=frozenset({"player_0"}))
    dt = time.perf_counter() - t0
    steps = sum(r["steps"] for r in res)
    report["eval_ppo_vs_scripted"] = {
        "ppo_seat0": stats([r["placements"]["player_0"] for r in res]),
        "scripted_seats": stats([r["placements"][f"player_{i}"] for r in res for i in range(1, 8)]),
        "seconds": round(dt, 2), "episodes_per_s": round(len(res) / dt, 2), "sps": round(steps / dt, 1),
        "workers": args.workers,
    }
    print(json.dumps(report["eval_ppo_vs_scripted"]), flush=True)

    # ---------------------------------------------------------------- replays
    rdir = Path(args.replay_dir)
    n_ppo = max(1, args.replays - 2)
    rep_seeds = seeds[:n_ppo]
    recs = run_episodes_parallel(rep_seeds, SeatPolicies(seats), n_workers=args.workers, resolver="heuristic",
                                 compute_obs_for=frozenset({"player_0"}),
                                 recorder_factory=EpisodeRecorderFactory(seat_names, {"source": "fast_ppo_and_replays",
                                                                                      "policy": "ppo_seat0"}))
    files = []
    for r in recs:
        files.append(str(save_replay(r["replay"], rdir / f"ppo_vs_scripted_seed{r['seed']}.json")))
    all_scripted = {f"player_{i}": "scripted" for i in range(8)}
    recs = run_episodes_parallel([200_000, 200_001], "scripted", n_workers=2, resolver="heuristic",
                                 compute_obs_for=frozenset(),
                                 recorder_factory=EpisodeRecorderFactory(all_scripted, {"source": "fast_ppo_and_replays",
                                                                                        "policy": "scripted_x8"}))
    for r in recs:
        files.append(str(save_replay(r["replay"], rdir / f"scripted_x8_seed{r['seed']}.json")))
    report["replays"] = files
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"replays": files}))


if __name__ == "__main__":
    main()
