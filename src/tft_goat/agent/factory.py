"""Construction de la policy selon `--encoder-type` (mlp | attention) + checkpoints.

Un checkpoint embarque le type d'encodeur et ses hyperparamètres : `load_checkpoint` reconstruit
le bon réseau sans que l'appelant ait à connaître l'architecture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .attention import AttentionActorCritic, champion_tables
from .network import ActorCritic

ENCODER_TYPES = ("mlp", "attention")


def build_policy(encoder_type: str, env, model_cfg: dict[str, Any] | None = None) -> nn.Module:
    """Construit la policy pour `env` (TftEnv). `model_cfg` = section `model` du YAML."""
    m = dict(model_cfg or {})
    enc = env.encoder
    if encoder_type == "mlp":
        return ActorCritic(
            n_champ=enc.n_champ,
            n_trait=enc.n_trait,
            embed_dim=int(m.get("embed_dim", 16)),
            hidden_dim=int(m.get("hidden_dim", 256)),
        )
    if encoder_type == "attention":
        traits, cost = champion_tables(enc, env.set_content)
        return AttentionActorCritic(
            n_champ=enc.n_champ,
            n_trait=enc.n_trait,
            d_model=int(m.get("d_model", 64)),
            n_heads=int(m.get("n_heads", 4)),
            n_layers=int(m.get("n_layers", 2)),
            ff_mult=int(m.get("ff_mult", 2)),
            dropout=float(m.get("dropout", 0.0)),
            champ_traits=traits if m.get("use_champion_tables", True) else None,
            champ_cost=cost if m.get("use_champion_tables", True) else None,
        )
    raise ValueError(f"encoder_type inconnu : {encoder_type!r} (attendu : {ENCODER_TYPES})")


def save_checkpoint(
    path: str | Path, policy: nn.Module, encoder_type: str, model_cfg: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_type": encoder_type,
            "model_cfg": dict(model_cfg or {}),
            "state_dict": policy.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_checkpoint(path: str | Path, env, device: str = "cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = build_policy(ck["encoder_type"], env, ck["model_cfg"]).to(device)
    policy.load_state_dict(ck["state_dict"])
    policy.eval()
    return policy, ck


def n_params(policy: nn.Module) -> int:
    return sum(p.numel() for p in policy.parameters() if p.requires_grad)
