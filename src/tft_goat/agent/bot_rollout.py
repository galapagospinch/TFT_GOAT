"""Collecte PPO contre des bots (scripté / aléatoire) sur plusieurs envs vectorisés.

Différences avec `rollout.collect_games` (self-play pur) :
  - la policy contrôle `agent_seats` sièges (tirés au hasard par partie), les autres sièges
    sont joués par des bots (`opponents` = mélange pondéré scripted/random, par siège) ;
  - E parties tournent en lock-step pour batcher les forwards de la policy ;
  - seules les décisions NON triviales sont enregistrées (plus d'une action légale) : après
    PASS, l'agent n'a plus que PASS jusqu'au combat, ces pas n'apprennent rien. Les
    récompenses intermédiaires sont créditées à la dernière décision enregistrée ;
  - shaping de récompense configurable (`RewardConfig`), le placement terminal restant
    l'objectif principal.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from ..env.actions import PASS
from ..env.tft_env import placement_reward
from .obs import batch_masks, batch_obs
from .rollout import Batch, compute_gae
from .scripted import scripted_action


@dataclass(frozen=True)
class RewardConfig:
    placement: float = 1.0  # poids du reward de placement terminal (+1 .. -1)
    top4_bonus: float = 0.0  # bonus terminal si top 4
    first_bonus: float = 0.0  # bonus terminal si 1er
    hp_delta: float = 0.0  # poids de la variation de PV (/100) à chaque combat


@dataclass
class _Traj:
    obs: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    act: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    val: list = field(default_factory=list)
    rew: list = field(default_factory=list)
    round_idx: list = field(default_factory=list)
    pending: float = 0.0  # reward reçu avant la première décision enregistrée
    done: bool = False


def _opponent_kind(rng: np.random.Generator, mix: dict[str, float]) -> str:
    kinds = list(mix)
    w = np.array([mix[k] for k in kinds], dtype=float)
    return kinds[int(rng.choice(len(kinds), p=w / w.sum()))]


def _terminal_reward(placement: int, rc: RewardConfig) -> float:
    r = rc.placement * placement_reward(placement)
    if placement <= 4:
        r += rc.top4_bonus
    if placement == 1:
        r += rc.first_bonus
    return r


@torch.no_grad()
def collect_vs_bots(
    envs: list,
    policy,
    n_episodes: int,
    gamma: float,
    lam: float,
    reward_cfg: RewardConfig,
    opponents: dict[str, float],
    agent_seats: int = 1,
    rng: np.random.Generator | None = None,
    seed_offset: int = 0,
    device: str = "cpu",
) -> tuple[Batch, dict]:
    """Joue `n_episodes` trajectoires d'agent (= parties x agent_seats) et calcule le GAE."""
    rng = rng or np.random.default_rng(0)
    n_games = max(1, int(np.ceil(n_episodes / agent_seats)))
    E = len(envs)

    out = defaultdict(list)
    placements: list[int] = []
    game_lens: list[int] = []
    action_hist = np.zeros(64, dtype=np.int64)

    started = 0
    slots: list[dict | None] = [None] * E

    def start(e: int) -> dict | None:
        nonlocal started
        if started >= n_games:
            return None
        env = envs[e]
        obs, infos = env.reset(seed=seed_offset + started)
        started += 1
        seats = list(rng.choice(env.possible_agents, size=agent_seats, replace=False))
        bots = {a: _opponent_kind(rng, opponents) for a in env.possible_agents if a not in seats}
        return {
            "obs": obs, "infos": infos, "seats": seats, "bots": bots,
            "traj": {a: _Traj() for a in seats}, "hp": {a: 100 for a in seats},
            "rng": np.random.default_rng(seed_offset + started + 7919), "steps": 0,
        }

    for e in range(E):
        slots[e] = start(e)

    while any(s is not None for s in slots):
        # 1) décisions de la policy, batchées sur tous les envs
        req: list[tuple[int, str]] = []
        for e, s in enumerate(slots):
            if s is None:
                continue
            for a in s["seats"]:
                if a in envs[e].agents and s["infos"][a]["action_mask"].sum() > 1:
                    req.append((e, a))
        decided: dict[tuple[int, str], int] = {}
        if req:
            ob_list = [slots[e]["obs"][a] for e, a in req]
            mk_list = [slots[e]["infos"][a]["action_mask"] for e, a in req]
            acts, logps, vals = policy.act(batch_obs(ob_list, device), batch_masks(mk_list, device))
            acts, logps, vals = acts.cpu().numpy(), logps.cpu().numpy(), vals.cpu().numpy()
            for i, (e, a) in enumerate(req):
                t = slots[e]["traj"][a]
                t.obs.append(ob_list[i])
                t.mask.append(mk_list[i])
                t.act.append(int(acts[i]))
                t.logp.append(float(logps[i]))
                t.val.append(float(vals[i]))
                t.rew.append(t.pending)
                t.pending = 0.0
                t.round_idx.append(envs[e]._state.round_index)
                decided[(e, a)] = int(acts[i])
                action_hist[int(acts[i])] += 1

        # 2) step de chaque env
        for e, s in enumerate(slots):
            if s is None:
                continue
            env = envs[e]
            state = env._state
            act_dict: dict[str, int] = {}
            for a in env.agents:
                if a in s["traj"]:
                    if (e, a) in decided:
                        act_dict[a] = decided[(e, a)]
                    else:  # une seule action légale (PASS ou choix forcé unique)
                        act_dict[a] = int(np.flatnonzero(s["infos"][a]["action_mask"])[0])
                elif s["bots"][a] == "scripted":
                    act_dict[a] = scripted_action(state, state.players[a])
                else:
                    legal = np.flatnonzero(s["infos"][a]["action_mask"])
                    act_dict[a] = int(s["rng"].choice(legal)) if len(legal) else PASS
            prev_round = state.round_index
            obs, rewards, terms, truncs, infos = env.step(act_dict)
            s["obs"], s["infos"] = obs, infos
            s["steps"] += 1

            for a, t in s["traj"].items():
                p = env._state.players[a]
                r = 0.0
                if reward_cfg.hp_delta and (env._state.round_index != prev_round or p.placement):
                    r += reward_cfg.hp_delta * (max(p.hp, 0) - s["hp"][a]) / 100.0
                    s["hp"][a] = max(p.hp, 0)
                if a in terms and (terms[a] or truncs[a]) and not t.done:
                    r += _terminal_reward(p.placement, reward_cfg)
                    t.done = True
                if t.rew:
                    t.rew[-1] += r
                else:
                    t.pending += r

            if not env.agents or all(t.done for t in s["traj"].values()):
                # fin (pour nos sièges) : on peut finir la partie avec les bots seuls, mais ça
                # ne change rien à nos trajectoires -> on la coupe pour économiser du CPU
                for a, t in s["traj"].items():
                    p = env._state.players[a]
                    placements.append(int(p.placement) if p.placement else 0)
                    if not t.act:
                        continue
                    dones = [False] * (len(t.act) - 1) + [True]
                    adv, ret = compute_gae(t.rew, t.val, dones, gamma, lam)
                    out["obs"].extend(t.obs)
                    out["mask"].extend(t.mask)
                    out["act"].extend(t.act)
                    out["logp"].extend(t.logp)
                    out["val"].extend(t.val)
                    out["adv"].extend(adv)
                    out["ret"].extend(ret)
                    out["round"].extend(t.round_idx)
                game_lens.append(s["steps"])
                slots[e] = start(e)

    pl = np.array([p for p in placements if p > 0], dtype=float)
    batch = Batch(
        obs=out["obs"],
        masks=out["mask"],
        actions=np.array(out["act"], dtype=np.int64),
        logprobs=np.array(out["logp"], dtype=np.float32),
        advantages=np.array(out["adv"], dtype=np.float32),
        returns=np.array(out["ret"], dtype=np.float32),
        values=np.array(out["val"], dtype=np.float32),
        mean_game_reward=float(np.mean([placement_reward(int(p)) for p in pl])) if len(pl) else 0.0,
        mean_game_len=float(np.mean(game_lens)) if game_lens else 0.0,
        n_games=len(game_lens),
    )
    stats = {
        "episodes": int(len(pl)),
        "mean_placement": float(pl.mean()) if len(pl) else float("nan"),
        "top4_rate": float((pl <= 4).mean()) if len(pl) else float("nan"),
        "win_rate": float((pl == 1).mean()) if len(pl) else float("nan"),
        "action_hist": action_hist[:43].tolist(),
    }
    return batch, stats
