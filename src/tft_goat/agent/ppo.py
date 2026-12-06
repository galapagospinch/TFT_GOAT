"""Mise a jour PPO (clip-surrogate + value + entropy) sur un Batch collecte."""

from __future__ import annotations

import numpy as np
import torch

from .config import PPOConfig
from .network import ActorCritic
from .obs import batch_masks, batch_obs
from .rollout import Batch


def ppo_update(
    policy: ActorCritic, optimizer: torch.optim.Optimizer, batch: Batch, cfg: PPOConfig
) -> dict[str, float]:
    device = cfg.device
    n = len(batch)
    actions = torch.as_tensor(batch.actions, device=device)
    old_logp = torch.as_tensor(batch.logprobs, device=device)
    returns = torch.as_tensor(batch.returns, device=device)
    advantages = torch.as_tensor(batch.advantages, device=device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Deux formats d'obs : liste de dicts (rollout.collect_games, historique) ou dict de
    # tableaux déjà empilés (collect.play_games) -> indexation directe, beaucoup plus rapide.
    stacked = isinstance(batch.obs, dict)
    if stacked:
        obs_t = {k: torch.as_tensor(v, device=device) for k, v in batch.obs.items()}
        mask_t = torch.as_tensor(batch.masks, device=device)

    metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
               "approx_kl": 0.0, "clipfrac": 0.0}
    n_updates = 0
    idx = np.arange(n)
    for _ in range(cfg.update_epochs):
        np.random.shuffle(idx)
        for start in range(0, n, cfg.minibatch_size):
            mb = idx[start : start + cfg.minibatch_size]
            if stacked:
                mb_t = torch.as_tensor(mb, device=device)
                mb_obs = {k: v[mb_t] for k, v in obs_t.items()}
                mb_mask = mask_t[mb_t]
            else:
                mb_obs = batch_obs([batch.obs[i] for i in mb], device)
                mb_mask = batch_masks([batch.masks[i] for i in mb], device)
            new_logp, entropy, value = policy.evaluate_actions(mb_obs, mb_mask, actions[mb])

            logratio = new_logp - old_logp[mb]
            ratio = logratio.exp()
            adv_mb = advantages[mb]
            l_unclipped = ratio * adv_mb
            l_clipped = torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef) * adv_mb
            policy_loss = -torch.min(l_unclipped, l_clipped).mean()
            value_loss = ((value - returns[mb]) ** 2).mean()
            ent = entropy.mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            metrics["policy_loss"] += float(policy_loss.item())
            metrics["value_loss"] += float(value_loss.item())
            metrics["entropy"] += float(ent.item())
            with torch.no_grad():
                kl = float(((ratio - 1) - logratio).mean().item())
                metrics["approx_kl"] += kl
                metrics["clipfrac"] += float(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
            n_updates += 1
        if cfg.target_kl is not None and n_updates and metrics["approx_kl"] / n_updates > cfg.target_kl:
            break  # early stop : la policy s'éloigne trop du batch collecté

    for k in metrics:
        metrics[k] /= max(n_updates, 1)
    return metrics
