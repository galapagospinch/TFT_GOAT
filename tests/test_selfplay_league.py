"""Ligue self-play (agent/league.py), éval de ligue + Elo (agent/league_eval.py, scripts/eval_league.py).

Contenu synthétique uniquement (aucun snapshot CDragon requis).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tft_goat.agent.checkpoint import load_policy, save_checkpoint
from tft_goat.agent.collect import FrozenPool, play_games
from tft_goat.agent.factory import build_policy
from tft_goat.agent.league import LeaguePool
from tft_goat.agent.league_eval import (
    SCRIPTED,
    bradley_terry,
    elo_from_games,
    elo_with_ci,
    expected_score,
    lobby_for,
    mixed_counts,
    mixed_rotations,
    pairwise_wins,
    placement_stats,
    round_robin_pairs,
    seat_labels,
)
from tft_goat.agent.reward import RewardConfig
from tft_goat.agent.runner import EnvSpec, LobbySpec
from tft_goat.agent.vec import make_vec_runner

ROOT = Path(__file__).resolve().parents[1]


def _tiny():
    return torch.nn.Linear(2, 2)


def _ep(seats: list[tuple[str, int, int]]) -> dict:
    """Épisode factice : [(kind, frozen_id, placement)]."""
    return {"seats": {f"player_{i}": {"kind": k, "frozen_id": f, "placement": p}
                      for i, (k, f, p) in enumerate(seats)}}


# --------------------------------------------------------------------------- LeaguePool
def test_anchor_never_evicted_and_oldest_snapshot_goes_first():
    pool = LeaguePool(max_size=3, sampling="uniform")
    pool.add(_tiny(), "anchor", anchor=True)
    for it in (1, 2, 3, 4):
        pool.add(_tiny(), f"snap{it}", iteration=it)
    names = [e.name for e in pool.entries]
    assert names == ["anchor", "snap3", "snap4"]
    assert len(pool) == 3 and pool.entries[pool._latest].name == "snap4"


def test_snapshots_are_frozen_copies():
    net = _tiny()
    pool = LeaguePool(max_size=2)
    pool.add(net, "s1")
    with torch.no_grad():
        net.weight.add_(1.0)
    assert not torch.equal(pool.policies[0].weight, net.weight)
    assert not any(p.requires_grad for p in pool.policies[0].parameters())


def test_record_counts_pairwise_duels_learner_vs_frozen():
    pool = LeaguePool(max_size=4)
    pool.add(_tiny(), "a", anchor=True)
    pool.add(_tiny(), "b")
    # 2 learners (1er, 5e) ; frozen a (3e), frozen b (8e) ; scripted ignorés
    pool.record([_ep([("learner", -1, 1), ("learner", -1, 5), ("frozen", 0, 3), ("frozen", 1, 8),
                      ("scripted", -1, 2), ("scripted", -1, 4), ("scripted", -1, 6),
                      ("scripted", -1, 7)])])
    a, b = pool.entries
    assert (a.games, a.wins) == (2, 1)  # 1er bat le 3e, 5e perd contre le 3e
    assert (b.games, b.wins) == (2, 2)
    assert a.win_rate() == pytest.approx((1 + 1) / (2 + 2))


def test_pfsp_prefers_members_the_learner_cannot_beat():
    pool = LeaguePool(max_size=4, sampling="pfsp", pfsp_power=2.0, recent_prob=0.0)
    pool.add(_tiny(), "hard", anchor=True)
    pool.add(_tiny(), "easy")
    pool.entries[0].wins, pool.entries[0].games = 10, 100  # learner bat rarement « hard »
    pool.entries[1].wins, pool.entries[1].games = 90, 100
    w = pool.weights()
    assert w[0] > 10 * w[1] and w.sum() == pytest.approx(1.0)
    ids = pool.sample_ids(2000, np.random.default_rng(0))
    assert np.mean(np.array(ids) == 0) > 0.9


def test_uniform_and_recent_sampling():
    pool = LeaguePool(max_size=4, sampling="uniform", recent_prob=0.0)
    for n in ("a", "b", "c"):
        pool.add(_tiny(), n)
    assert np.allclose(pool.weights(), 1 / 3)
    pool.recent_prob = 1.0
    assert set(pool.sample_ids(50, np.random.default_rng(1))) == {2}
    with pytest.raises(ValueError):
        LeaguePool(sampling="elo")


def test_snapshot_persisted_and_index_written(tmp_path):
    pool = LeaguePool(max_size=2, save_dir=tmp_path / "league")
    pool.add(_tiny(), "s1", save_fn=lambda p: (torch.save({}, p), p)[1])
    assert Path(pool.entries[0].path).exists()
    pool.save_index(tmp_path / "league.json")
    idx = json.loads((tmp_path / "league.json").read_text())
    assert idx["members"][0]["name"] == "s1" and idx["sampling"] == "pfsp"


# --------------------------------------------------------------------------- Elo / stats
def test_bradley_terry_recovers_known_strengths():
    # vraies forces Elo 1000 / 1200 / 1400 → probabilités de duel exactes, gros effectifs
    elos = {"s": 1000.0, "a": 1200.0, "b": 1400.0}
    labels = list(elos)
    W = np.zeros((3, 3))
    for i, x in enumerate(labels):
        for j, y in enumerate(labels):
            if i != j:
                W[i, j] = 10_000 * expected_score(elos[x], elos[y])
    s = bradley_terry(W)
    fit = {lb: 1000 + 400 / math.log(10) * (s[i] - s[0]) for i, lb in enumerate(labels)}
    assert fit["a"] == pytest.approx(1200, abs=2) and fit["b"] == pytest.approx(1400, abs=2)


def test_pairwise_wins_ignore_same_model_and_elo_is_anchored():
    games = [[("x", 1), ("x", 2), ("y", 3), ("scripted", 4)]] * 10
    labels = ["x", "y", SCRIPTED]
    W = pairwise_wins(games, labels)
    assert W[0, 0] == 0 and W[0, 1] == 20 and W[1, 2] == 10 and W[2, 0] == 0
    elo = elo_from_games(games, labels, SCRIPTED)
    assert elo[SCRIPTED] == 1000 and elo["x"] > elo["y"] > 1000
    ci = elo_with_ci(games, labels, SCRIPTED, n_boot=5)
    assert ci[SCRIPTED]["ci95"] == [1000, 1000]


def test_equal_models_get_equal_elo():
    games = [[("a", 1), ("b", 2)], [("b", 1), ("a", 2)]] * 20
    elo = elo_from_games(games, ["a", "b"], "a")
    assert elo["b"] == pytest.approx(1000, abs=1e-6)


def test_lobby_helpers():
    labels = ["p", "q", "r", SCRIPTED]
    assert mixed_counts(labels) == {lb: 2 for lb in labels}
    lobby, fids = lobby_for({"p": 4, SCRIPTED: 4}, ["p", "q", "r"])
    assert lobby == LobbySpec(learner=0, frozen=4, scripted=4) and fids == [0, 0, 0, 0]
    _, fids = lobby_for(mixed_counts(labels), ["p", "q", "r"])
    assert fids == [0, 0, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        lobby_for({"p": 3}, ["p"])
    with pytest.raises(ValueError):
        mixed_counts(["a", "b", "c"])
    assert len(round_robin_pairs(labels)) == 6
    st = placement_stats([[("p", 1), ("q", 8)], [("p", 3), ("q", 5)]], ["p", "q"])
    assert st["p"]["mean_placement"] == 2 and st["p"]["top4_rate"] == 1 and st["q"]["win_rate"] == 0


# --------------------------------------------------------------------------- intégration
@pytest.fixture(scope="module")
def synth_ckpts(tmp_path_factory):
    d = tmp_path_factory.mktemp("ck")
    env = EnvSpec(content="synthetic").make()
    paths = []
    for k in range(2):
        torch.manual_seed(k)
        pol = build_policy("mlp", env, {"embed_dim": 8, "hidden_dim": 32})
        paths.append(save_checkpoint(d / f"p{k}.pt", pol, env={"content": "synthetic"},
                                     encoder_type="mlp"))
    return paths


def test_play_games_forced_frozen_ids_map_to_seats(synth_ckpts):
    pool = FrozenPool(8)
    for p in synth_ckpts:
        pool.policies.append(load_policy(p)[0])
    labels = ["p0", "p1"]
    lobby, fids = lobby_for({"p0": 3, "p1": 3, SCRIPTED: 2}, labels)
    vec = make_vec_runner(2, 0, EnvSpec(content="synthetic", fast=True), RewardConfig())
    _, st = play_games(vec, None, 2, lambda _i: lobby, seed=3, frozen_pool=pool, record=False,
                       frozen_ids_fn=lambda _i, _lb: fids)
    assert st.n_games == 2
    for ep in st.episodes:
        g = seat_labels(ep, labels)
        assert sorted(lb for lb, _ in g) == ["p0"] * 3 + ["p1"] * 3 + [SCRIPTED] * 2
        assert sorted(p for _, p in g) == list(range(1, 9))


def test_train_with_league_from_init_checkpoint(tmp_path, synth_ckpts):
    from tft_goat.scripts import train as train_mod

    out = tmp_path / "league_run"
    args = train_mod.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "ppo_smoke.yaml"), "--out", str(out), "--device", "cpu",
         "--fast-env", "--init-from", str(synth_ckpts[0]),
         "--set", "run.eval_every=0", "--set", "ppo.embed_dim=8", "--set", "ppo.hidden_dim=32",
         "--set", "league.enabled=true", "--set", "league.max_size=3",
         "--set", f"league.init_pool=[{{name: anchor, path: '{synth_ckpts[1]}'}}]",
         "--set", "lobby.curriculum=[{until: 1.0, learner: 2, frozen: 4, scripted: 2}]"])
    res = train_mod.train(train_mod.resolve_args(args))
    assert res["games_seen"] == 16
    idx = json.loads((out / "league.json").read_text())
    names = [m["name"] for m in idx["members"]]
    assert names[0] == "anchor" and "snap_it2" in names and len(names) <= 3
    anchor = idx["members"][0]
    assert anchor["anchor"] and anchor["games"] > 0  # le learner a affronté l'ancre
    assert (out / "league" / "snap_it2.pt").exists()
    load_policy(out / "league" / "snap_it2.pt")  # snapshot rechargeable
    rec = json.loads((out / "train_log.jsonl").read_text().splitlines()[-1])
    assert rec["lobby"]["frozen"] == 4 and rec["league"]


def test_init_from_and_resume_are_exclusive():
    from tft_goat.agent.train_config import load_config

    with pytest.raises(ValueError):
        load_config(None, ["run.init_from=a.pt", "run.resume=b.pt"])
    with pytest.raises(ValueError):
        load_config(None, ["league.enabled=true", "league.sampling=elo"])


def test_selfplay_yaml_is_valid_league_config():
    from tft_goat.agent.train_config import load_config, lobby_at

    cfg = load_config(ROOT / "configs" / "selfplay.yaml")
    assert cfg["league"]["enabled"] and cfg["run"]["total_games"] >= 6000
    assert cfg["run"]["init_from"].endswith("integrated_mlp_ft_set17.pt")
    late = lobby_at(cfg, 0.9)
    assert late.learner >= 1 and late.frozen >= 1 and late.scripted >= 1


def test_eval_league_script_end_to_end(tmp_path, synth_ckpts, monkeypatch):
    sys.path.insert(0, str(ROOT))
    from scripts import eval_league

    out = tmp_path / "ev"
    monkeypatch.setattr(sys, "argv", [
        "eval_league", "--model", f"a={synth_ckpts[0]}", "--model", f"b={synth_ckpts[1]}",
        "--model", f"c={synth_ckpts[0]}", "--mixed-games", "2", "--rr-games", "1",
        "--vs-scripted-games", "1", "--vs-scripted-models", "a", "--bootstrap", "3",
        "--num-workers", "0", "--num-envs", "2", "--torch-threads", "1",
        "--content", "synthetic", "--resolver", "default", "--out", str(out)])
    eval_league.main()
    res = json.loads((out / "eval_league.json").read_text())
    assert res["labels"] == ["a", "b", "c", SCRIPTED]
    assert res["mixed"]["n_games"] == 2 and len(res["round_robin"]["pairs"]) == 6
    assert res["total_league_games"] == 2 + 6
    assert res["elo"][SCRIPTED]["elo"] == pytest.approx(1000)
    assert "Elo" in (out / "eval_league.md").read_text()


def test_mixed_rotations_equal_seats_when_8_not_divisible():
    """6 modèles (5 policies + scripté) : 8 % 6 = 2 sièges tournent, total de sièges identique."""
    labels = ["a", "b", "c", "d", "e", "scripted"]
    rots = mixed_rotations(labels)
    assert len(rots) == 6
    assert all(sum(c.values()) == 8 for c in rots)
    totals = {lb: sum(c[lb] for c in rots) for lb in labels}
    assert set(totals.values()) == {8}
    assert mixed_rotations(["p", "q", "r", "scripted"]) == [mixed_counts(["p", "q", "r", "scripted"])]
