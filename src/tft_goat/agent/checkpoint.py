"""Sauvegarde / chargement de checkpoints PPO autoportants.

Format (dict torch) :
    {"format": "tft_goat.ppo.v1", "state_dict", "model": {n_champ, n_trait, embed_dim,
     hidden_dim}, "env": {content, resolver}, "optimizer" (optionnel), "iteration",
     "games_seen", "train_config" (dict), "metrics" (dict)}

Encodeur : `encoder_type` ("mlp" par défaut | "attention", cf. `agent.factory`) et `model_cfg`
(hyperparamètres de la section `model` du YAML) sont stockés ; `load_policy` reconstruit le bon
réseau. Pour l'attention, les tables champion (traits/coût) exigent l'env : passé via `env`, ou
reconstruit depuis `ck["env"]` (EnvSpec).

`load_policy` accepte aussi l'ancien format (state_dict brut de `train.py` historique) à
condition de fournir les dimensions via `fallback_model`.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .network import ActorCritic

FORMAT = "tft_goat.ppo.v1"


def model_dims(policy: ActorCritic) -> dict[str, int]:
    return {
        "n_champ": int(policy.n_champ),
        "n_trait": int(policy.trunk[0].in_features - _fixed_in(policy)),
        "embed_dim": int(policy.embed.embedding_dim),
        "hidden_dim": int(policy.trunk[0].out_features),
    }


def _fixed_in(policy: ActorCritic) -> int:
    from ..env.encoding import GOD_FEATS

    e = policy.embed.embedding_dim
    return 10 + e + (e + 2) * 2 + 7 * 3 + GOD_FEATS


def save_checkpoint(path: str | Path, policy, *, optimizer=None, env: dict | None = None,
                    iteration: int = 0, games_seen: int = 0, train_config: dict | None = None,
                    metrics: dict | None = None, encoder_type: str | None = None,
                    model_cfg: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "model": model_dims(policy) if isinstance(policy, ActorCritic) else None,
        "encoder_type": encoder_type or ("mlp" if isinstance(policy, ActorCritic) else "attention"),
        "model_cfg": dict(model_cfg or {}),
        "env": dict(env or {}),
        "iteration": int(iteration),
        "games_seen": int(games_seen),
        "train_config": dict(train_config or {}),
        "metrics": dict(metrics or {}),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # écriture atomique : un crash ne laisse pas de checkpoint tronqué
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    if isinstance(ck, dict) and ck.get("format") == FORMAT:
        return ck
    # ancien format : state_dict brut
    return {"format": "legacy", "state_dict": ck, "model": None, "env": {}, "iteration": 0,
            "games_seen": 0, "train_config": {}, "metrics": {}}


def load_policy(path: str | Path, device: str = "cpu",
                fallback_model: dict | None = None, env=None):
    ck = load_checkpoint(path, device)
    if ck.get("encoder_type", "mlp") != "mlp":
        from .factory import build_policy

        if env is None:
            from .runner import EnvSpec

            e = ck.get("env") or {}
            env = EnvSpec(content=e.get("content", "synthetic")).make()
        policy = build_policy(ck["encoder_type"], env, ck.get("model_cfg") or {}).to(device)
        policy.load_state_dict(ck["state_dict"])
        policy.eval()
        return policy, ck
    dims = ck.get("model") or fallback_model
    if dims is None:
        raise ValueError(f"{path} : checkpoint legacy sans dimensions — fournir fallback_model")
    policy = ActorCritic(dims["n_champ"], dims["n_trait"], dims.get("embed_dim", 16),
                         dims.get("hidden_dim", 256)).to(device)
    policy.load_state_dict(ck["state_dict"])
    policy.eval()
    return policy, ck
