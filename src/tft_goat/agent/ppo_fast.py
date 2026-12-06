"""Mise à jour PPO identique à `ppo.ppo_update`, mais sur des observations pré-empilées.

`ppo_update` ré-empile les dicts numpy à chaque minibatch (coûteux avec des dizaines de
milliers de transitions et 4 epochs). Ici on empile UNE fois en tenseurs puis on indexe.
Ajoute aussi les diagnostics approx_kl / clipfrac (utiles au tuning du LR).
"""

from __future__ import annotations

import numpy as np
import torch

from .config import PPOConfig
from .obs import batch_masks, batch_obs
from .rollout import Batch


def ppo_update_fast(policy, optimizer, batch: Batch, cfg: PPOConfig) -> dict[str, float]:
    device = cfg.device
    n = len(batch)
    all_obs = batch_obs(batch.obs, device)
    all_mask = batch_masks(batch.masks, device)
    actions = torch.as_tensor(batch.actions, device=device)
    old_logp = torch.as_tensor(batch.logprobs, device=device)
    returns = torch.as_tensor(batch.returns, device=device)
    adv_all = torch.as_tensor(batch.advantages, device=device)
    adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

    sums = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
            "clipfrac": 0.0}
    n_updates = 0
    for _ in range(cfg.update_epochs):
        perm = torch.from_numpy(np.random.permutation(n))
        for start in range(0, n, cfg.minibatch_size):
            mb = perm[start : start + cfg.minibatch_size]
            mb_obs = {k: v[mb] for k, v in all_obs.items()}
            new_logp, entropy, value = policy.evaluate_actions(mb_obs, all_mask[mb], actions[mb])
            log_ratio = new_logp - old_logp[mb]
            ratio = log_ratio.exp()
            adv = adv_all[mb]
            pl = -torch.min(ratio * adv,
                            torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef) * adv).mean()
            vl = ((value - returns[mb]) ** 2).mean()
            ent = entropy.mean()
            loss = pl + cfg.value_coef * vl - cfg.entropy_coef * ent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                sums["approx_kl"] += float(((ratio - 1) - log_ratio).mean())
                sums["clipfrac"] += float(((ratio - 1).abs() > cfg.clip_coef).float().mean())
            sums["policy_loss"] += float(pl.detach())
            sums["value_loss"] += float(vl.detach())
            sums["entropy"] += float(ent.detach())
            n_updates += 1
    return {k: v / max(n_updates, 1) for k, v in sums.items()}
