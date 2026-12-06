"""Collecte PPO vectorisée : N parties en parallèle, lobbies mixtes (learner/frozen/scripted/random).

Contrairement à `rollout.collect_games` (conservé pour compatibilité), on ne stocke que les
transitions de sièges **learner** ayant une vraie décision (cf. runner.py), et les
observations sont empilées UNE fois en tableaux contigus (ppo_update indexe directement,
sans re-empiler une liste de dicts à chaque minibatch).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from .network import ActorCritic
from .obs import OBS_KEYS, batch_masks, batch_obs
from .reward import COMPONENTS
from .rollout import Batch, compute_gae
from .runner import LobbySpec, RunnerResult


class FrozenPool:
    """Pool d'anciennes versions figées de la policy (self-play contre son passé)."""

    def __init__(self, max_size: int = 5):
        self.max_size = max_size
        self.policies: list[ActorCritic] = []

    def __len__(self) -> int:
        return len(self.policies)

    def add(self, policy: ActorCritic) -> None:
        snap = copy.deepcopy(policy).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.policies.append(snap)
        if len(self.policies) > self.max_size:
            self.policies.pop(0)

    def sample_ids(self, k: int, rng: np.random.Generator) -> list[int]:
        if not self.policies or k == 0:
            return []
        # biais vers les versions récentes : moitié = la plus récente, moitié uniforme
        out = []
        for _ in range(k):
            if rng.random() < 0.5:
                out.append(len(self.policies) - 1)
            else:
                out.append(int(rng.integers(len(self.policies))))
        return out


@dataclass
class RolloutStats:
    n_games: int = 0
    n_transitions: int = 0
    placements: dict[str, list[int]] = field(default_factory=dict)  # par type de siège
    reward_terms: dict[str, float] = field(default_factory=dict)  # moyenne par trajectoire learner
    mean_learner_return: float = 0.0
    mean_decisions: float = 0.0
    episodes: list[dict] = field(default_factory=list)

    def mean_placement(self, kind: str = "learner") -> float:
        v = self.placements.get(kind, [])
        return float(np.mean(v)) if v else float("nan")

    def top4(self, kind: str = "learner") -> float:
        v = self.placements.get(kind, [])
        return float(np.mean(np.array(v) <= 4)) if v else float("nan")


def _act(policy: ActorCritic, reqs, device: str, deterministic: bool):
    b_obs = batch_obs([r.obs for r in reqs], device)
    b_mask = batch_masks([r.mask for r in reqs], device)
    logits, values = policy(b_obs, b_mask)
    dist = torch.distributions.Categorical(logits=logits)
    acts = logits.argmax(-1) if deterministic else dist.sample()
    return (acts.cpu().numpy(), dist.log_prob(acts).cpu().numpy(), values.cpu().numpy())


@torch.no_grad()
def play_games(
    vec,
    policy: ActorCritic | None,
    n_games: int,
    lobby_fn,
    *,
    device: str = "cpu",
    seed: int = 0,
    frozen_pool: FrozenPool | None = None,
    record: bool = True,
    deterministic: bool = False,
    gamma: float = 0.997,
    lam: float = 0.95,
    frozen_ids_fn=None,
) -> tuple[Batch | None, RolloutStats]:
    """Joue exactement `n_games` parties complètes sur `vec` (N runners).

    `lobby_fn(game_idx) -> LobbySpec`. Si `record`, construit un Batch PPO avec les transitions
    learner (+ GAE par trajectoire). Sinon (évaluation) ne renvoie que les stats.
    `frozen_ids_fn(game_idx, lobby) -> list[int]` (optionnel) impose les membres du pool joués
    par les sièges frozen (éval de ligue) au lieu de `frozen_pool.sample_ids`.
    """
    rng = np.random.default_rng(seed + 31)
    stats = RolloutStats()
    tr_obs: list[dict] = []
    tr_mask: list[np.ndarray] = []
    tr_act: list[int] = []
    tr_logp: list[float] = []
    tr_val: list[float] = []
    tr_adv: list[float] = []
    tr_ret: list[float] = []
    traj: dict[tuple[int, str], dict[str, list]] = {}
    term_sums: dict[str, float] = {k: 0.0 for k in COMPONENTS}
    returns: list[float] = []
    n_traj = 0

    started = 0

    def _reset_args():
        nonlocal started
        lobby = lobby_fn(started)
        if lobby.frozen and (frozen_pool is None or len(frozen_pool) == 0):
            # pas encore de version figée -> ces sièges deviennent scriptés
            lobby = LobbySpec(learner=lobby.learner, frozen=0,
                              scripted=lobby.scripted + lobby.frozen, random=lobby.random)
        if frozen_ids_fn is not None:
            fids = list(frozen_ids_fn(started, lobby))
        else:
            fids = frozen_pool.sample_ids(lobby.frozen, rng) if frozen_pool else []
        args = (seed + started, lobby, fids)
        started += 1
        return args

    def _finalize(key):
        nonlocal n_traj
        t = traj.pop(key)
        if not t["act"]:
            return
        adv, ret = compute_gae(t["rew"], t["val"], t["done"], gamma, lam)
        tr_obs.extend(t["obs"])
        tr_mask.extend(t["mask"])
        tr_act.extend(t["act"])
        tr_logp.extend(t["logp"])
        tr_val.extend(t["val"])
        tr_adv.extend(adv)
        tr_ret.extend(ret)
        returns.append(float(sum(t["rew"])))
        n_traj += 1

    resets = {i: _reset_args() for i in range(min(vec.n, n_games))}
    results: dict[int, RunnerResult] = vec.call(resets=resets)
    while results:
        steps: dict[int, dict[str, int]] = {}
        resets = {}
        learner_reqs = []  # (idx, Request)
        frozen_reqs: dict[int, list] = {}
        for idx, res in results.items():
            for seat, r in res.rewards.items():
                t = traj.get((idx, seat))
                if t is not None and t["rew"]:
                    t["rew"][-1] += r
            for seat in res.finished:
                t = traj.get((idx, seat))
                if t is not None and t["done"]:
                    t["done"][-1] = True
                if record and (idx, seat) in traj:
                    _finalize((idx, seat))
            if res.game_over:
                ep = res.episode
                stats.episodes.append(ep)
                stats.n_games += 1
                for s, info in ep["seats"].items():
                    stats.placements.setdefault(info["kind"], []).append(info["placement"])
                    for k, v in info.get("reward_terms", {}).items():
                        term_sums[k] = term_sums.get(k, 0.0) + v
                for key in [k for k in traj if k[0] == idx]:
                    if traj[key]["done"]:
                        traj[key]["done"][-1] = True
                    if record:
                        _finalize(key)
                    else:
                        traj.pop(key)
                if started < n_games:
                    resets[idx] = _reset_args()
                continue
            for req in res.requests:
                if req.kind == "learner":
                    learner_reqs.append((idx, req))
                else:
                    frozen_reqs.setdefault(req.frozen_id, []).append((idx, req))

        if learner_reqs:
            if policy is None:
                raise ValueError("siège learner sans policy")
            acts, logps, vals = _act(policy, [r for _, r in learner_reqs], device, deterministic)
            for j, (idx, req) in enumerate(learner_reqs):
                steps.setdefault(idx, {})[req.seat] = int(acts[j])
                if record:
                    t = traj.setdefault((idx, req.seat), {k: [] for k in
                                        ("obs", "mask", "act", "logp", "val", "rew", "done")})
                    t["obs"].append(req.obs)
                    t["mask"].append(req.mask)
                    t["act"].append(int(acts[j]))
                    t["logp"].append(float(logps[j]))
                    t["val"].append(float(vals[j]))
                    t["rew"].append(0.0)
                    t["done"].append(False)
        for fid, lst in frozen_reqs.items():
            fpol = frozen_pool.policies[fid] if frozen_pool and fid < len(frozen_pool) else policy
            acts, _, _ = _act(fpol, [r for _, r in lst], device, deterministic)
            for j, (idx, req) in enumerate(lst):
                steps.setdefault(idx, {})[req.seat] = int(acts[j])

        results = vec.call(steps=steps, resets=resets) if (steps or resets) else {}

    n_learner_traj = max(1, len(stats.placements.get("learner", [])))
    stats.reward_terms = {k: v / n_learner_traj for k, v in term_sums.items() if v}
    stats.mean_learner_return = float(np.mean(returns)) if returns else 0.0
    stats.mean_decisions = len(tr_act) / max(1, n_traj)
    stats.n_transitions = len(tr_act)

    if not record:
        return None, stats
    obs_arr = {k: np.stack([o[k] for o in tr_obs]).astype(np.float32) for k in OBS_KEYS} if tr_obs else {}
    batch = Batch(
        obs=obs_arr,
        masks=np.stack(tr_mask).astype(bool) if tr_mask else np.zeros((0, 0), bool),
        actions=np.array(tr_act, dtype=np.int64),
        logprobs=np.array(tr_logp, dtype=np.float32),
        advantages=np.array(tr_adv, dtype=np.float32),
        returns=np.array(tr_ret, dtype=np.float32),
        values=np.array(tr_val, dtype=np.float32),
        mean_game_reward=stats.mean_learner_return,
        mean_game_len=stats.mean_decisions,
        n_games=stats.n_games,
    )
    return batch, stats
