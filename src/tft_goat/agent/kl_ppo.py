"""Transition BC -> PPO stabilisée : warm-up du critique (policy gelée) + PPO KL-régularisé.

Constat (reports/final_integrated_report.md, log `integrated_attn.jsonl`) : juste après le
warm-start BC, l'entropie de la policy attention passe de 0.26 à 1.2 en ~30 itérations PPO et
le niveau s'effondre (oubli catastrophique du comportement cloné). Deux causes :
  1. le critique BC est entraîné sur le placement seul alors que le PPO optimise la reward
     façonnée v2 -> avantages initiaux faux, gros gradients de policy dès l'itération 1 ;
  2. rien ne retient la policy près du comportement cloné (seule la clip PPO, relative au
     batch courant, et un bonus d'entropie qui pousse dans le sens inverse).

Remèdes (cf. AlphaStar « KL vers la policy supervisée », Vinyals et al. 2019 ; InstructGPT
« KL penalty vs SFT policy », Ouyang et al. 2022) :
  (a) `critic_warmup_iters` itérations où seul `value_head` apprend (paramètres de la policy
      gelés), sur des retours Monte-Carlo (λ=1) pour ne pas dépendre de l'ancien critique ;
  (b) pénalité β_t · KL(π_BC ‖ π_θ) ajoutée à la loss PPO, β décroissant linéairement de
      `coef` à `coef_end` jusqu'à la fraction `decay_until` du budget ;
  (c) warm-up linéaire du learning rate (`lr_warmup`) au début du PPO.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn

KL_DEFAULTS: dict = {
    "coef": 0.0,  # β initial (0 = désactivé)
    "coef_end": 0.0,  # β final
    "decay_until": 0.5,  # fraction du budget de parties où β atteint coef_end
    "critic_warmup_iters": 0,  # itérations critique seul (policy gelée)
    "critic_warmup_lr": 1.0e-3,
    "lr_warmup": 0.0,  # fraction du budget PPO pour monter le LR de 10 % à 100 %
}


@dataclass(frozen=True)
class KLSchedule:
    coef: float = 0.0
    coef_end: float = 0.0
    decay_until: float = 0.5
    critic_warmup_iters: int = 0
    critic_warmup_lr: float = 1e-3
    lr_warmup: float = 0.0

    @classmethod
    def from_dict(cls, d: dict | None) -> KLSchedule:
        d = {**KL_DEFAULTS, **(d or {})}
        unknown = set(d) - set(KL_DEFAULTS)
        if unknown:
            raise ValueError(f"kl : clés inconnues {sorted(unknown)}")
        if d["coef"] < 0 or d["coef_end"] < 0:
            raise ValueError("kl.coef / kl.coef_end doivent être >= 0")
        return cls(coef=float(d["coef"]), coef_end=float(d["coef_end"]),
                   decay_until=float(d["decay_until"]),
                   critic_warmup_iters=int(d["critic_warmup_iters"]),
                   critic_warmup_lr=float(d["critic_warmup_lr"]), lr_warmup=float(d["lr_warmup"]))

    @property
    def enabled(self) -> bool:
        return self.coef > 0 or self.coef_end > 0

    def beta(self, progress: float) -> float:
        """β_t : décroissance linéaire coef -> coef_end sur [0, decay_until], puis constant."""
        if self.decay_until <= 0:
            return self.coef_end
        f = min(1.0, max(0.0, progress / self.decay_until))
        return self.coef + (self.coef_end - self.coef) * f

    def lr_scale(self, progress: float) -> float:
        """Facteur de LR du warm-up : 0.1 -> 1 linéairement sur [0, lr_warmup]."""
        if self.lr_warmup <= 0 or progress >= self.lr_warmup:
            return 1.0
        return 0.1 + 0.9 * progress / self.lr_warmup


def frozen_reference(policy: nn.Module) -> nn.Module:
    """Copie gelée (eval, sans gradient) de la policy BC, ancre de la pénalité KL."""
    ref = copy.deepcopy(policy)
    ref.eval()
    ref.requires_grad_(False)
    return ref


@torch.no_grad()
def reference_logprobs(ref: nn.Module, obs: dict[str, torch.Tensor], mask: torch.Tensor,
                       chunk: int = 4096) -> torch.Tensor:
    """log π_ref(·|s) masqué (N, A), calculé une fois par itération (forward seul, par blocs)."""
    out = []
    n = mask.shape[0]
    for s in range(0, n, chunk):
        logits, _ = ref({k: v[s : s + chunk] for k, v in obs.items()}, mask[s : s + chunk])
        out.append(torch.log_softmax(logits, dim=-1))
    return torch.cat(out, 0)


def masked_kl(ref_logp: torch.Tensor, logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(π_ref ‖ π_θ) par état, restreinte aux actions légales (les illégales ont p_ref = 0)."""
    p_ref = ref_logp.exp()
    terms = torch.where(mask, p_ref * (ref_logp - logp), torch.zeros_like(logp))
    return terms.sum(-1)


def critic_parameters(policy: nn.Module) -> list[nn.Parameter]:
    """Paramètres propres au critique (tête de valeur) : seuls entraînés pendant le warm-up."""
    head = getattr(policy, "value_head", None)
    if head is None:
        raise ValueError("la policy n'expose pas de value_head : warm-up critique impossible")
    return list(head.parameters())


class PolicyFreeze:
    """Contexte : gèle tout sauf la tête de valeur (warm-up du critique)."""

    def __init__(self, policy: nn.Module):
        self.policy = policy

    def __enter__(self):
        self.policy.requires_grad_(False)
        for p in critic_parameters(self.policy):
            p.requires_grad_(True)
        return self

    def __exit__(self, *exc):
        self.policy.requires_grad_(True)
        return False
