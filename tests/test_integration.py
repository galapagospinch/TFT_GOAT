"""Tests d'intégration des 3 branches : PPO mixed-lobby (PR #2) × FastTftEnv (PR #1) ×
encodeur attention (PR #3).

- `EnvSpec(fast=True)` (FastTftEnv) donne EXACTEMENT les mêmes parties que TftEnv via le
  GameRunner de la collecte PPO (même RNG, mêmes placements, mêmes rewards façonnées) ;
- `--encoder-type mlp|attention` choisit la policy du trainer ; le checkpoint se recharge
  avec le bon réseau via `load_policy`.
Contenu synthétique uniquement (aucun snapshot requis).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tft_goat.agent.attention import AttentionActorCritic
from tft_goat.agent.checkpoint import load_policy
from tft_goat.agent.network import ActorCritic
from tft_goat.agent.obs import batch_masks, batch_obs
from tft_goat.agent.reward import RewardConfig
from tft_goat.agent.runner import EnvSpec, GameRunner, LobbySpec

ROOT = Path(__file__).resolve().parents[1]
SHAPED = RewardConfig.from_dict({"placement": 1.0, "round_survival": 0.02, "hp_loss": 0.5,
                                 "interest": 0.03, "synergy": 0.05, "star_up": 0.1,
                                 "board_fill": 0.1, "excess_gold": 0.05})


def _play(spec: EnvSpec, seed: int, policy):
    """Partie 2 learners (policy greedy) + 6 scripted ; trace complète des décisions."""
    runner = GameRunner(spec, SHAPED, track_stats=True)
    res = runner.reset(seed=seed, lobby=LobbySpec(learner=2, scripted=6))
    trace = []
    while not res.game_over:
        acts = {}
        for req in res.requests:
            with torch.no_grad():
                a = int(policy.act_greedy(batch_obs([req.obs]), batch_masks([req.mask])).item())
            acts[req.seat] = a
            trace.append((req.seat, a, req.mask.tobytes(),
                          {k: v.tobytes() for k, v in req.obs.items()}))
        trace.append(("rewards", sorted(res.rewards.items())))
        res = runner.step(acts)
    return trace, res.episode


@pytest.mark.parametrize("seed", [3, 11])
def test_fast_runner_bit_exact_vs_reference(sample_content, seed):
    from tft_goat.env.tft_env import TftEnv

    torch.manual_seed(0)
    enc = TftEnv(set_content=sample_content).encoder
    policy = ActorCritic(enc.n_champ, enc.n_trait, embed_dim=8, hidden_dim=32).eval()
    ref = _play(EnvSpec(content="synthetic"), seed, policy)
    fast = _play(EnvSpec(content="synthetic", fast=True), seed, policy)
    assert type(GameRunner(EnvSpec(fast=True)).env).__name__ == "FastTftEnv"
    assert ref[1] == fast[1]  # mêmes placements / stats de partie
    assert ref[0] == fast[0]  # mêmes obs, masques, actions et rewards façonnées


@pytest.mark.parametrize("encoder", ["mlp", "attention"])
def test_train_cli_encoder_type_on_fast_env(tmp_path, encoder):
    from tft_goat.scripts import train as train_mod

    out = tmp_path / encoder
    args = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out),
         "--device", "cpu", "--encoder-type", encoder, "--fast-env",
         "--set", "run.eval_every=0", "--set", "model.d_model=16", "--set", "model.n_layers=1"])
    cfg = train_mod.resolve_args(args)
    assert cfg["model"]["encoder_type"] == encoder and cfg["env"]["fast"] is True
    res = train_mod.train(cfg)
    assert res["games_seen"] == 16
    policy, ck = load_policy(out / "policy_final.pt")
    assert ck["encoder_type"] == encoder
    want = AttentionActorCritic if encoder == "attention" else ActorCritic
    assert isinstance(policy, want)
    # la policy rechargée joue une partie complète
    _, episode = _play(EnvSpec(content="synthetic", fast=True), 5, policy)
    assert sorted(s["placement"] for s in episode["seats"].values()) == list(range(1, 9))


def test_unknown_encoder_type_rejected():
    from tft_goat.agent.train_config import load_config

    with pytest.raises(ValueError):
        load_config(None, ["model.encoder_type=transformer_xl"])


def test_fast_env_default_off_keeps_reference_env():
    from tft_goat.agent.train_config import load_config

    cfg = load_config(None)
    assert cfg["env"]["fast"] is False and cfg["model"]["encoder_type"] == "mlp"


def test_bc_warm_start_then_ppo(tmp_path):
    from tft_goat.scripts import train as train_mod

    out = tmp_path / "bc"
    args = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out), "--device", "cpu",
         "--fast-env", "--set", "run.eval_every=0", "--set", "bc.games=2", "--set", "bc.epochs=1"])
    res = train_mod.train(train_mod.resolve_args(args))
    assert res["games_seen"] == 16
    import json as _json

    first = _json.loads((out / "train_log.jsonl").read_text().splitlines()[0])
    assert first["type"] == "bc" and first["bc_samples"] > 0
