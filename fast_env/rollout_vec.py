"""Collecte PPO self-play sur un env vectorisé — même `Batch` que agent.rollout.collect_games.

Différence clé : à chaque tick, les observations de TOUS les agents vivants de TOUTES les
parties sont empilées en un seul batch -> un seul forward réseau (au lieu d'un par partie),
pendant que les workers simulent en parallèle.
"""

from __future__ import annotations

import numpy as np
import torch

from tft_goat.agent.network import ActorCritic
from tft_goat.agent.obs import batch_masks, batch_obs
from tft_goat.agent.rollout import Batch, compute_gae


@torch.no_grad()
def collect_games_vec(
    venv, policy: ActorCritic, min_steps: int, gamma: float, lam: float,
    device: str = "cpu", seed0: int = 0,
) -> Batch:
    n = venv.n_envs
    agents_all = list(venv.possible_agents)
    bufs = {k: [] for k in ("obs", "mask", "act", "logp", "val", "adv", "ret")}
    game_rewards: list[float] = []
    game_lens: list[int] = []
    next_seed = seed0 + n
    collected = 0

    def new_traj():
        return {a: {"obs": [], "mask": [], "act": [], "logp": [], "val": [], "rew": [], "done": []}
                for a in agents_all}

    trajs = [new_traj() for _ in range(n)]
    steps = [0] * n
    results = venv.reset(seeds=list(range(seed0, seed0 + n)))
    obs = [r[0] for r in results]
    infos = [r[1] for r in results]
    alive = [list(o.keys()) for o in obs]
    active = [True] * n

    while any(active):
        flat = [(i, a) for i in range(n) if active[i] for a in alive[i]]
        b_obs = batch_obs([obs[i][a] for i, a in flat], device)
        b_mask = batch_masks([infos[i][a]["action_mask"] for i, a in flat], device)
        actions, logps, values = policy.act(b_obs, b_mask)
        actions = actions.cpu().numpy()
        logps = logps.cpu().numpy()
        values = values.cpu().numpy()
        act_dicts: list[dict[str, int]] = [{} for _ in range(n)]
        for k, (i, a) in enumerate(flat):
            t = trajs[i][a]
            t["obs"].append(obs[i][a])
            t["mask"].append(infos[i][a]["action_mask"])
            t["act"].append(int(actions[k]))
            t["logp"].append(float(logps[k]))
            t["val"].append(float(values[k]))
            act_dicts[i][a] = int(actions[k])

        live = [i for i in range(n) if active[i]]
        if hasattr(venv, "remotes"):  # sous-processus : n'envoie qu'aux parties actives
            for i in live:
                venv.remotes[i].send(("step", act_dicts[i]))
            outs = {i: venv._recv(venv.remotes[i]) for i in live}
        else:
            outs = {i: _step_one(venv, i, act_dicts[i]) for i in live}

        for i in live:
            o, rew, term, trunc, inf = outs[i]
            for a in alive[i]:
                trajs[i][a]["rew"].append(float(rew[a]))
                trajs[i][a]["done"].append(bool(term[a] or trunc[a]))
            steps[i] += 1
            alive[i] = [a for a in alive[i] if not (term[a] or trunc[a])]
            obs[i], infos[i] = o, inf
            if alive[i]:
                continue
            # partie finie -> GAE par siège
            for a in agents_all:
                t = trajs[i][a]
                if not t["act"]:
                    continue
                adv, ret = compute_gae(t["rew"], t["val"], t["done"], gamma, lam)
                bufs["obs"].extend(t["obs"]); bufs["mask"].extend(t["mask"])
                bufs["act"].extend(t["act"]); bufs["logp"].extend(t["logp"])
                bufs["val"].extend(t["val"]); bufs["adv"].extend(adv); bufs["ret"].extend(ret)
                collected += len(t["act"])
                game_rewards.append(t["rew"][-1])
            game_lens.append(steps[i])
            if collected + _pending(trajs, active, i) >= min_steps:
                active[i] = False
                continue
            # relance une partie dans ce slot
            trajs[i] = new_traj()
            steps[i] = 0
            if hasattr(venv, "remotes"):
                venv.remotes[i].send(("reset", (next_seed, {})))
                o, inf = venv._recv(venv.remotes[i])
            else:
                o, inf = venv.envs[i].reset(seed=next_seed)
            next_seed += 1
            obs[i], infos[i] = o, inf
            alive[i] = list(o.keys())

    return Batch(
        obs=bufs["obs"], masks=bufs["mask"],
        actions=np.array(bufs["act"], dtype=np.int64),
        logprobs=np.array(bufs["logp"], dtype=np.float32),
        advantages=np.array(bufs["adv"], dtype=np.float32),
        returns=np.array(bufs["ret"], dtype=np.float32),
        values=np.array(bufs["val"], dtype=np.float32),
        mean_game_reward=float(np.mean(game_rewards)) if game_rewards else 0.0,
        mean_game_len=float(np.mean(game_lens)) if game_lens else 0.0,
        n_games=len(game_lens),
    )


def _pending(trajs, active, skip: int) -> int:
    """Transitions déjà accumulées dans les parties encore en cours (hors slot `skip`)."""
    return sum(len(t["act"]) for j, tr in enumerate(trajs) if active[j] and j != skip for t in tr.values())


def _step_one(venv, i: int, acts: dict[str, int]):
    return venv.envs[i].step(acts)
