"""Warm-start par clonage comportemental (BC) du bot scripté, avant le PPO.

Constat (logs R1–R4) : partant d'une policy aléatoire, l'agent finit ~toujours 8e contre 7 bots
scriptés -> récompense quasi constante, signal PPO très faible et forte variance entre seeds.
On initialise donc la policy en imitant le bot scripté (même espace d'observation/masque que
l'agent), et le critique sur le retour discounté de ces parties ; le PPO part ensuite d'un
niveau ~bot (≈4.5) et cherche à le dépasser. Approche standard (cf. AlphaStar : SL puis RL).
"""

from __future__ import annotations

import numpy as np
import torch

from ..env.tft_env import placement_reward
from .obs import batch_masks, batch_obs
from .scripted import scripted_action


def collect_scripted_demos(env, n_games: int, gamma: float, seed: int = 77_000):
    """Parties 8 bots scriptés ; renvoie (obs, masks, actions, returns) des décisions non
    triviales de TOUS les sièges (retour = placement discounté par décision)."""
    obs_l, mask_l, act_l, ret_l = [], [], [], []
    for g in range(n_games):
        obs, infos = env.reset(seed=seed + g)
        traj = {a: [] for a in env.possible_agents}
        while env.agents:
            acts = {}
            for a in env.agents:
                act = scripted_action(env._state, env._state.players[a])
                if infos[a]["action_mask"].sum() > 1:
                    traj[a].append((obs[a], infos[a]["action_mask"], act))
                acts[a] = act
            obs, _, _, _, infos = env.step(acts)
        for a, steps in traj.items():
            r = placement_reward(env._state.players[a].placement)
            n = len(steps)
            for i, (o, m, act) in enumerate(steps):
                obs_l.append(o)
                mask_l.append(m)
                act_l.append(act)
                ret_l.append(r * gamma ** (n - 1 - i))
    return obs_l, mask_l, np.array(act_l), np.array(ret_l, dtype=np.float32)


def behavior_clone(
    policy, demos, epochs: int = 4, lr: float = 1e-3, batch_size: int = 512,
    value_coef: float = 0.5, device: str = "cpu", log=print,
) -> dict[str, float]:
    obs_l, mask_l, acts, rets = demos
    all_obs = batch_obs(obs_l, device)
    all_mask = batch_masks(mask_l, device)
    acts_t = torch.as_tensor(acts, device=device)
    rets_t = torch.as_tensor(rets, device=device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(acts)
    stats = {}
    for ep in range(epochs):
        perm = torch.from_numpy(np.random.permutation(n))
        tot_ce = tot_v = tot_acc = 0.0
        nb = 0
        for s in range(0, n, batch_size):
            mb = perm[s : s + batch_size]
            logits, value = policy({k: v[mb] for k, v in all_obs.items()}, all_mask[mb])
            ce = torch.nn.functional.cross_entropy(logits, acts_t[mb])
            vl = ((value - rets_t[mb]) ** 2).mean()
            loss = ce + value_coef * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tot_ce += float(ce.detach())
            tot_v += float(vl.detach())
            tot_acc += float((logits.argmax(-1) == acts_t[mb]).float().mean())
            nb += 1
        stats = {"bc_epoch": ep + 1, "bc_ce": tot_ce / nb, "bc_value_loss": tot_v / nb,
                 "bc_acc": tot_acc / nb, "bc_samples": n}
        log(stats)
    return stats
