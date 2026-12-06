"""Smoke tests du pipeline RL complet : env 1 épisode, masquage, collecte vectorisée,
reward shaping, mise à jour PPO, checkpoints, config YAML, benchmark, train/evaluate CLI.

Tout tourne sur le contenu synthétique (aucun accès réseau / snapshot CDragon requis).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tft_goat.agent.benchmark import run_benchmark, summarize
from tft_goat.agent.checkpoint import load_policy, save_checkpoint
from tft_goat.agent.collect import FrozenPool, play_games
from tft_goat.agent.config import PPOConfig
from tft_goat.agent.network import ActorCritic
from tft_goat.agent.ppo import ppo_update
from tft_goat.agent.reward import RewardConfig, PlayerSnapshot, shaped_terms
from tft_goat.agent.runner import EnvSpec, GameRunner, LobbySpec
from tft_goat.agent.train_config import (
    load_config,
    lobby_at,
    ppo_config,
)
from tft_goat.agent.vec import InProcessVecRunner, SubprocVecRunner
from tft_goat.env.actions import EQUIP, legal_mask
from tft_goat.env.tft_env import TftEnv

ROOT = Path(__file__).resolve().parents[1]
SPEC = EnvSpec(content="synthetic")


@pytest.fixture()
def policy(sample_content):
    torch.manual_seed(0)
    env = TftEnv(set_content=sample_content)
    return ActorCritic(env.encoder.n_champ, env.encoder.n_trait, embed_dim=8, hidden_dim=32)


# --------------------------------------------------------------------------- env
def test_env_one_full_episode_random(sample_content):
    """Une partie complète, actions aléatoires LÉGALES : terminaison + places 1..8 uniques."""
    env = TftEnv(set_content=sample_content)
    rng = np.random.default_rng(0)
    obs, infos = env.reset(seed=0)
    total_reward = {a: 0.0 for a in env.possible_agents}
    steps = 0
    while env.agents:
        acts = {}
        for a in env.agents:
            mask = infos[a]["action_mask"]
            assert mask.any() and env.observation_space(a)["scalars"].shape == obs[a]["scalars"].shape
            acts[a] = int(rng.choice(np.flatnonzero(mask)))
        obs, rew, term, trunc, infos = env.step(acts)
        for a, r in rew.items():
            total_reward[a] += r
        steps += 1
        assert steps < 20_000
    places = sorted(p.placement for p in env._state.players.values())
    assert places == list(range(1, 9))
    # reward terminal = placement_reward : somme nulle sur le lobby
    assert sum(total_reward.values()) == pytest.approx(0.0, abs=1e-9)


def test_step_core_matches_step(sample_content):
    """Le chemin rapide (step_core) et step() produisent exactement la même partie."""
    def play(use_core: bool) -> list[tuple]:
        env = TftEnv(set_content=sample_content)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        while env.agents:
            st = env._state
            acts = {a: int(rng.choice(np.flatnonzero(legal_mask(st, st.players[a]))))
                    for a in env.agents}
            if use_core:
                env.step_core(acts)
            else:
                env.step(acts)
        return [(p.placement, p.hp, p.level, p.gold) for p in env._state.players.values()]

    assert play(True) == play(False)


def test_equip_illegal_without_recipe(sample_content):
    """Régression : EQUIP n'est légal que si la paire de composants a une recette."""
    env = TftEnv(set_content=sample_content)
    env.reset(seed=0)
    st = env._state
    p = st.players["player_0"]
    from tft_goat.env.state import BoardUnit

    p.board = [BoardUnit("c1", 1, on_board=True)]
    p.components = ["cmp_bf", "cmp_bow"]
    assert legal_mask(st, p)[EQUIP]
    p.components = ["cmp_bf", "unknown_component"]
    assert not legal_mask(st, p)[EQUIP]


# --------------------------------------------------------------------------- masquage / runner
def test_runner_only_requests_real_decisions_and_policy_respects_mask(policy):
    runner = GameRunner(SPEC, RewardConfig())
    res = runner.reset(seed=1, lobby=LobbySpec(learner=2, scripted=6))
    n_req = 0
    while not res.game_over:
        acts = {}
        for req in res.requests:
            assert req.kind == "learner"
            assert int(req.mask.sum()) > 1  # jamais de décision « forcée » remontée
            from tft_goat.agent.obs import batch_masks, batch_obs

            a, _, _ = policy.act(batch_obs([req.obs]), batch_masks([req.mask]))
            a = int(a.item())
            assert req.mask[a]  # le masquage interdit toute action illégale
            acts[req.seat] = a
            n_req += 1
        res = runner.step(acts)
    assert n_req > 0
    kinds = [s["kind"] for s in res.episode["seats"].values()]
    assert kinds.count("learner") == 2 and kinds.count("scripted") == 6
    assert sorted(s["placement"] for s in res.episode["seats"].values()) == list(range(1, 9))


def test_lobby_spec_validation():
    with pytest.raises(ValueError):
        LobbySpec(learner=2, scripted=5)
    seats = [f"player_{i}" for i in range(8)]
    kinds = LobbySpec(learner=1, scripted=7).assign(seats, np.random.default_rng(0))
    assert sorted(kinds.values()).count("scripted") == 7


def test_subproc_vec_matches_inprocess():
    """Sans siège réseau, la simulation est déterministe : workers == in-process."""
    lobby = LobbySpec(learner=0, scripted=6, random=2)
    resets = {i: (100 + i, lobby, []) for i in range(4)}
    a = InProcessVecRunner(4, SPEC, RewardConfig())
    b = SubprocVecRunner(4, 2, SPEC, RewardConfig())
    try:
        ra, rb = a.call(resets=resets), b.call(resets=resets)
    finally:
        b.close()
    for i in range(4):
        assert ra[i].game_over and rb[i].game_over
        assert ra[i].episode == rb[i].episode


# --------------------------------------------------------------------------- reward shaping
def _snap(**kw) -> PlayerSnapshot:
    base = dict(round_index=5, hp=80, gold=30, alive=True, trait_score=2.0, star_score=1.0,
                board_size=4, board_cap=5)
    base.update(kw)
    return PlayerSnapshot(**base)


def test_sparse_reward_has_no_dense_terms():
    cfg = RewardConfig()
    assert cfg.is_sparse
    assert shaped_terms(cfg, _snap(), _snap(round_index=6, hp=50, trait_score=5)) == {}


def test_shaped_terms_values():
    cfg = RewardConfig(round_survival=0.1, hp_loss=1.0, interest=0.5, synergy=0.2,
                       star_up=0.3, board_fill=1.0)
    t = shaped_terms(cfg, _snap(), _snap(round_index=6, hp=60, trait_score=3.0, star_score=2.0))
    assert t["hp_loss"] == pytest.approx(-0.2)
    assert t["round_survival"] == pytest.approx(0.1)
    assert t["interest"] == pytest.approx(0.5 * 3 / 5)  # 30 or -> 3 d'intérêts
    assert t["synergy"] == pytest.approx(0.2)
    assert t["star_up"] == pytest.approx(0.3)
    assert t["board_fill"] == pytest.approx(-1.0 / 5)  # round 5 = PvP, 1 slot vide sur 5


def test_excess_gold_only_above_interest_cap():
    cfg = RewardConfig(excess_gold=1.0)
    assert shaped_terms(cfg, _snap(gold=50), _snap(round_index=6, gold=50)) == {}
    t = shaped_terms(cfg, _snap(gold=100), _snap(round_index=6, gold=100))
    assert t["excess_gold"] == pytest.approx(-1.0)
    assert shaped_terms(cfg, _snap(gold=100), _snap(gold=100)) == {}  # hors fin de round


def test_potential_terms_cancel_on_round_trip():
    cfg = RewardConfig(synergy=1.0, star_up=1.0)
    up = shaped_terms(cfg, _snap(), _snap(trait_score=4.0, star_score=3.0))
    down = shaped_terms(cfg, _snap(trait_score=4.0, star_score=3.0), _snap())
    assert sum(up.values()) + sum(down.values()) == pytest.approx(0.0)


def test_reward_config_rejects_unknown_term():
    with pytest.raises(ValueError):
        RewardConfig.from_dict({"placement": 1.0, "typo_term": 0.1})


# --------------------------------------------------------------------------- PPO
def test_ppo_one_update_on_vectorized_batch(policy):
    cfg = PPOConfig(minibatch_size=128, update_epochs=1)
    vec = InProcessVecRunner(2, SPEC, RewardConfig(hp_loss=0.5, star_up=0.1))
    batch, st = play_games(vec, policy, 2, lambda _i: LobbySpec(learner=2, scripted=6), seed=5)
    assert st.n_games == 2 and len(batch) > 0
    assert isinstance(batch.obs, dict) and batch.obs["scalars"].shape[0] == len(batch)
    assert batch.masks[np.arange(len(batch)), batch.actions].all()  # actions stockées légales
    assert np.isfinite(batch.advantages).all() and np.isfinite(batch.returns).all()
    optim = torch.optim.Adam(policy.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in policy.parameters()]
    metrics = ppo_update(policy, optim, batch, cfg)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.parameters()))


def test_frozen_pool_and_mixed_lobby(policy):
    pool = FrozenPool(max_size=2)
    for _ in range(3):
        pool.add(policy)
    assert len(pool) == 2
    vec = InProcessVecRunner(2, SPEC, RewardConfig())
    lobby = LobbySpec(learner=1, frozen=2, scripted=3, random=2)
    batch, st = play_games(vec, policy, 2, lambda _i: lobby, frozen_pool=pool, seed=9)
    kinds = [s["kind"] for ep in st.episodes for s in ep["seats"].values()]
    assert kinds.count("frozen") == 4 and kinds.count("learner") == 2
    assert len(batch) > 0


# --------------------------------------------------------------------------- checkpoints
def test_checkpoint_roundtrip(tmp_path, policy):
    optim = torch.optim.Adam(policy.parameters(), lr=1e-3)
    path = save_checkpoint(tmp_path / "ck.pt", policy, optimizer=optim,
                           env={"content": "synthetic", "resolver": "default"},
                           iteration=7, games_seen=123, train_config={"a": 1})
    loaded, ck = load_policy(path)
    assert ck["iteration"] == 7 and ck["games_seen"] == 123 and "optimizer" in ck
    env = TftEnv(set_content=SPEC.make().set_content)
    obs, infos = env.reset(seed=0)
    from tft_goat.agent.obs import batch_masks, batch_obs

    b_obs = batch_obs([obs[a] for a in env.agents])
    b_mask = batch_masks([infos[a]["action_mask"] for a in env.agents])
    policy.eval()
    with torch.no_grad():
        l1, v1 = policy(b_obs, b_mask)
        l2, v2 = loaded(b_obs, b_mask)
    assert torch.allclose(l1, l2) and torch.allclose(v1, v2)


def test_legacy_checkpoint_loads_with_dims(tmp_path, policy):
    torch.save(policy.state_dict(), tmp_path / "legacy.pt")
    with pytest.raises(ValueError):
        load_policy(tmp_path / "legacy.pt")
    dims = {"n_champ": policy.n_champ, "n_trait": 2, "embed_dim": 8, "hidden_dim": 32}
    loaded, ck = load_policy(tmp_path / "legacy.pt", fallback_model=dims)
    assert ck["format"] == "legacy"


# --------------------------------------------------------------------------- config
def test_yaml_config_and_overrides():
    cfg = load_config(ROOT / "configs" / "ppo_train.yaml",
                      ["reward.hp_loss=0.9", "collect.num_workers=0", "ppo.minibatch_size=64"])
    assert cfg["reward"]["hp_loss"] == 0.9
    assert cfg["collect"]["num_workers"] == 0
    assert ppo_config(cfg, "cpu").minibatch_size == 64
    assert lobby_at(cfg, 0.0).random == 3
    assert lobby_at(cfg, 0.99).frozen == 1
    with pytest.raises(ValueError):
        load_config(None, ["lobby.curriculum=[{until: 1.0, learner: 3}]"])


# --------------------------------------------------------------------------- benchmark / CLI
def test_benchmark_scripted_symmetry():
    r = run_benchmark(None, SPEC, 4, hero="scripted", opponents="scripted", num_envs=4)
    h = r["hero_stats"]
    assert h["n"] == 32 and h["mean_placement"] == pytest.approx(4.5)
    assert set(h["per_stage"]) >= {"2", "3"} and h["per_stage"]["2"]["level"] is not None


def test_summarize_empty():
    assert summarize([], "learner") == {"n": 0}


def test_train_and_evaluate_cli_end_to_end(tmp_path, monkeypatch):
    from tft_goat.scripts import evaluate as ev_mod
    from tft_goat.scripts import train as train_mod

    out = tmp_path / "run"
    args = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out),
         "--device", "cpu", "--set", "run.eval_games=4"])
    res = train_mod.train(train_mod.resolve_args(args))
    assert res["games_seen"] == 16
    for f in ("policy_final.pt", "policy_last.pt", "policy_it1.pt", "config.yaml", "train_log.jsonl"):
        assert (out / f).exists(), f
    log = [json.loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and "eval_vs_scripted" in log[-1]

    # reprise depuis le checkpoint : itération/parties continuent
    args2 = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out),
         "--resume", str(out / "policy_last.pt"), "--total-games", "24", "--set", "run.eval_every=0"])
    res2 = train_mod.train(train_mod.resolve_args(args2))
    assert res2["games_seen"] == 24

    md, js = tmp_path / "bench.md", tmp_path / "bench.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(out / "policy_final.pt"),
                                      "--games", "4", "--baselines", "--out-md", str(md),
                                      "--out-json", str(js), "--train-log", str(out / "train_log.jsonl"),
                                      "--compare", f"self={out / 'policy_it1.pt'}"])
    ev_mod.main()
    rep = json.loads(js.read_text())
    assert {r["label"] for r in rep["results"]} >= {"PPO sample", "Scripted (baseline)"}
    text = md.read_text()
    assert "Top-4" in text and "운영 프로필" in text and "실험 비교" in text
    assert rep["comparisons"][0]["label"] == "self"
