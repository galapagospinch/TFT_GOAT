"""Configuration d'entraînement PPO : défauts Python + YAML (`configs/ppo_train.yaml`) + CLI.

Priorité : défauts < fichier YAML < options CLI dédiées (--device, --batch-size…) < `--set a.b=v`.
La config résolue est sauvegardée dans chaque checkpoint et dans `<out>/config.yaml`.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .config import PPOConfig
from .kl_ppo import KL_DEFAULTS, KLSchedule
from .reward import RewardConfig
from .runner import LobbySpec

DEFAULTS: dict = {
    "run": {
        "out": "runs/ppo",
        "seed": 0,
        "device": "auto",  # auto | cpu | cuda
        "torch_threads": 0,  # 0 = laisser torch choisir
        "total_games": 600,  # budget d'épisodes (= parties complètes de 8 joueurs)
        "games_per_iter": 16,
        "checkpoint_every": 5,  # en itérations
        "eval_every": 10,  # en itérations (0 = jamais en cours de run)
        "eval_games": 40,
        "resume": None,
        "eval_at_start": False,  # éval juste après BC (= point de départ de la courbe PPO)
        "eval_fixed_seed": False,  # mêmes seeds à chaque éval (comparaison inter-itérations)
        "save_best": False,  # garde policy_best.pt = meilleure éval vs scripted
        # poids de départ SANS reprendre compteurs/optimiseur (fine-tuning self-play depuis un
        # checkpoint existant ; le budget total_games repart de 0)
        "init_from": None,
    },
    "env": {"content": "synthetic", "resolver": "default",
            "surrogate": "runs/surrogate/combatnet.pt",
            "fast": False},  # True = FastTftEnv (fast_env/, bit-exact, ~x plus rapide)
    # Encodeur d'état de la policy : "mlp" (ActorCritic, hyperparams ppo.embed_dim/hidden_dim)
    # ou "attention" (AttentionActorCritic, PR attention-encoder, hyperparams ci-dessous).
    "model": {"encoder_type": "mlp", "d_model": 64, "n_heads": 4, "n_layers": 2, "ff_mult": 2,
              "dropout": 0.0, "use_champion_tables": True},
    "collect": {"num_workers": 0, "num_envs": 8},
    "ppo": {
        "lr": 3.0e-4, "anneal_lr": True, "gamma": 0.995, "gae_lambda": 0.95,
        "clip_coef": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "max_grad_norm": 0.5,
        "update_epochs": 4, "minibatch_size": 1024, "target_kl": 0.03,
        "embed_dim": 16, "hidden_dim": 256,
    },
    "lobby": {
        "frozen_pool_size": 5,
        "frozen_snapshot_every": 10,
        "curriculum": [{"until": 1.0, "learner": 2, "scripted": 6}],
    },
    "reward": {"placement": 1.0},
    # Ligue self-play (agent/league.py) : remplace le FrozenPool par un pool historique persistant
    # (ancres = checkpoints `init_pool` jamais évincés + snapshots tous les
    # lobby.frozen_snapshot_every itérations), échantillonnage uniform (FSP) | pfsp | recent.
    "league": {"enabled": False, "max_size": 8, "sampling": "pfsp", "pfsp_power": 2.0,
               "recent_prob": 0.25, "init_pool": [], "save_snapshots": True},
    # warm-start par clonage du bot scripté avant PPO (0 partie = désactivé ; ignoré en reprise)
    "bc": {"games": 0, "epochs": 4, "lr": 1.0e-3},
    # transition BC -> PPO : warm-up critique + pénalité KL vers la policy BC (agent/kl_ppo.py)
    "kl": dict(KL_DEFAULTS),
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "reward":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(v: str):
    return yaml.safe_load(v)


def apply_set(cfg: dict, assignment: str) -> None:
    """Applique `a.b.c=valeur` (valeur parsée en YAML : nombres, bool, listes…)."""
    if "=" not in assignment:
        raise ValueError(f"--set attend clé=valeur, reçu {assignment!r}")
    key, val = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = _parse_scalar(val)


def load_config(path: str | Path | None = None, sets: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    for s in sets or []:
        apply_set(cfg, s)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    RewardConfig.from_dict(cfg["reward"])  # lève si terme inconnu
    KLSchedule.from_dict(cfg.get("kl"))  # lève si clé inconnue
    cur = cfg["lobby"]["curriculum"]
    if not cur:
        raise ValueError("lobby.curriculum vide")
    last = 0.0
    for phase in cur:
        lobby_from_phase(phase)  # lève si le lobby ne fait pas 8
        if phase["until"] < last:
            raise ValueError("lobby.curriculum : `until` doit être croissant")
        last = phase["until"]
    from .factory import ENCODER_TYPES
    from .league import SAMPLING

    lg = cfg.get("league") or {}
    if lg.get("enabled"):
        if lg.get("sampling", "pfsp") not in SAMPLING:
            raise ValueError(f"league.sampling doit être dans {SAMPLING}")
        for m in lg.get("init_pool") or []:
            if not isinstance(m, dict) or "path" not in m or "name" not in m:
                raise ValueError("league.init_pool : liste de {name, path}")
    if cfg["run"].get("resume") and cfg["run"].get("init_from"):
        raise ValueError("run.resume et run.init_from sont exclusifs")

    if cfg["model"]["encoder_type"] not in ENCODER_TYPES:
        raise ValueError(f"model.encoder_type doit être dans {ENCODER_TYPES}")
    if cfg["env"]["resolver"] == "neural" and cfg["env"]["content"] != "real":
        raise ValueError("resolver=neural exige env.content=real")


def lobby_from_phase(phase: dict) -> LobbySpec:
    return LobbySpec(learner=int(phase.get("learner", 0)), frozen=int(phase.get("frozen", 0)),
                     scripted=int(phase.get("scripted", 0)), random=int(phase.get("random", 0)))


def lobby_at(cfg: dict, progress: float) -> LobbySpec:
    """Lobby de la phase de curriculum courante (`progress` = fraction du budget de parties)."""
    for phase in cfg["lobby"]["curriculum"]:
        if progress < phase["until"]:
            return lobby_from_phase(phase)
    return lobby_from_phase(cfg["lobby"]["curriculum"][-1])


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda demandé mais CUDA indisponible")
    return name


def ppo_config(cfg: dict, device: str) -> PPOConfig:
    p = cfg["ppo"]
    return PPOConfig(
        gamma=float(p["gamma"]), gae_lambda=float(p["gae_lambda"]), lr=float(p["lr"]),
        clip_coef=float(p["clip_coef"]), value_coef=float(p["value_coef"]),
        entropy_coef=float(p["entropy_coef"]), max_grad_norm=float(p["max_grad_norm"]),
        update_epochs=int(p["update_epochs"]), minibatch_size=int(p["minibatch_size"]),
        target_kl=None if p.get("target_kl") in (None, 0) else float(p["target_kl"]),
        embed_dim=int(p["embed_dim"]), hidden_dim=int(p["hidden_dim"]),
        device=device, seed=int(cfg["run"]["seed"]),
    )


def dump_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)


def model_cfg(cfg: dict) -> dict:
    """Hyperparamètres passés à `agent.factory.build_policy` pour l'encodeur choisi."""
    m = dict(cfg["model"])
    m.pop("encoder_type", None)
    m["embed_dim"] = int(cfg["ppo"]["embed_dim"])
    m["hidden_dim"] = int(cfg["ppo"]["hidden_dim"])
    return m
