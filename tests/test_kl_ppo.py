"""Transition BC -> PPO stabilisée (agent/kl_ppo.py) : warm-up critique, KL vers la policy BC,
warm-up du LR, sauvegarde du meilleur checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tft_goat.agent.kl_ppo import (
    KLSchedule,
    PolicyFreeze,
    critic_parameters,
    frozen_reference,
    masked_kl,
    reference_logprobs,
)
from tft_goat.agent.network import ActorCritic

ROOT = Path(__file__).resolve().parents[1]


def test_schedule_beta_decays_linearly_then_holds():
    s = KLSchedule.from_dict({"coef": 0.5, "coef_end": 0.02, "decay_until": 0.6})
    assert s.enabled
    assert s.beta(0.0) == pytest.approx(0.5)
    assert s.beta(0.3) == pytest.approx(0.26)
    assert s.beta(0.6) == pytest.approx(0.02)
    assert s.beta(1.0) == pytest.approx(0.02)


def test_schedule_lr_warmup_and_defaults_off():
    s = KLSchedule.from_dict({"lr_warmup": 0.1})
    assert s.lr_scale(0.0) == pytest.approx(0.1)
    assert s.lr_scale(0.05) == pytest.approx(0.55)
    assert s.lr_scale(0.1) == 1.0
    off = KLSchedule.from_dict(None)
    assert not off.enabled and off.critic_warmup_iters == 0 and off.lr_scale(0.0) == 1.0


def test_schedule_rejects_unknown_key():
    with pytest.raises(ValueError):
        KLSchedule.from_dict({"beta": 0.1})


def test_masked_kl_zero_for_same_policy_and_positive_otherwise():
    mask = torch.tensor([[True, True, False, True]])
    logits = torch.tensor([[1.0, 0.0, 5.0, -1.0]]).masked_fill(~mask, -1e9)
    lp = torch.log_softmax(logits, -1)
    assert masked_kl(lp, lp, mask).item() == pytest.approx(0.0, abs=1e-6)
    other = torch.log_softmax(torch.tensor([[0.0, 2.0, 0.0, 0.0]]).masked_fill(~mask, -1e9), -1)
    kl = masked_kl(lp, other, mask).item()
    assert kl > 0 and np.isfinite(kl)


def _tiny_policy():
    torch.manual_seed(0)
    return ActorCritic(n_champ=5, n_trait=3, embed_dim=4, hidden_dim=8)


def test_policy_freeze_trains_only_value_head():
    pol = _tiny_policy()
    with PolicyFreeze(pol):
        trainable = {id(p) for p in pol.parameters() if p.requires_grad}
        assert trainable == {id(p) for p in critic_parameters(pol)}
    assert all(p.requires_grad for p in pol.parameters())


def test_frozen_reference_is_detached_copy():
    pol = _tiny_policy()
    ref = frozen_reference(pol)
    assert not any(p.requires_grad for p in ref.parameters())
    with torch.no_grad():
        next(pol.parameters()).add_(1.0)
    assert not torch.equal(next(pol.parameters()), next(ref.parameters()))


def test_train_critic_warmup_keeps_policy_then_kl_ppo(tmp_path):
    """Warm-up : la policy ne bouge pas (seule value_head change) ; puis PPO + KL loggé ;
    éval de départ + policy_best.pt."""
    from tft_goat.agent.checkpoint import load_checkpoint
    from tft_goat.scripts import train as train_mod

    out = tmp_path / "kl"
    args = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out), "--device", "cpu",
         "--fast-env", "--total-games", "16", "--games-per-iter", "8", "--checkpoint-every", "1",
         "--set", "bc.games=1", "--set", "bc.epochs=1",
         "--set", "kl.coef=0.5", "--set", "kl.coef_end=0.05", "--set", "kl.critic_warmup_iters=1",
         "--set", "kl.lr_warmup=0.5", "--set", "run.eval_every=1", "--set", "run.eval_games=4",
         "--set", "run.eval_at_start=true", "--set", "run.eval_fixed_seed=true",
         "--set", "run.save_best=true"])
    cfg = train_mod.resolve_args(args)
    res = train_mod.train(cfg)
    assert res["games_seen"] == 16
    rows = [json.loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
    assert rows[0]["type"] == "bc" and rows[1]["phase"] == "start"
    it1, it2 = rows[2], rows[3]
    assert it1["phase"] == "critic_warmup" and it1["kl_beta"] == 0.0
    assert it2["phase"] == "ppo" and it2["kl_beta"] > 0 and "kl_ref" in it2
    assert (out / "policy_best.pt").exists()
    # pendant le warm-up seuls les poids de value_head ont changé (policy gelée)
    bc = load_checkpoint(out / "policy_bc.pt", "cpu")["state_dict"]
    it1_state = load_checkpoint(out / "policy_it1.pt", "cpu")["state_dict"]
    moved = {k for k in bc if not torch.equal(bc[k], it1_state[k])}
    assert moved and all(k.startswith("value_head") for k in moved)
