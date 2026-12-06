"""Tests de CombatNetV2 : featurisation par unité, anti-symétrie, resolver, checkpoint, runner."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tft_goat.engine.simulate import run_combat
from tft_goat.env.state import BoardUnit
from tft_goat.env.tft_env import TftEnv
from tft_goat.surrogate.featurize_v2 import MAX_UNITS, BoardFeaturizer, Vocab
from tft_goat.surrogate.net_v2 import CombatNetV2
from tft_goat.surrogate.resolver import NeuralResolverV2, load_resolver


@pytest.fixture()
def fz(sample_content):
    return BoardFeaturizer(sample_content)


@pytest.fixture()
def net(fz):
    torch.manual_seed(0)
    return CombatNetV2(**fz.vocab.sizes(), d=32, self_layers=1, cross_layers=1).eval()


def _boards(content, n, seed=0):
    rng = np.random.default_rng(seed)
    champs = sorted(content.champions)
    items = sorted(content.items)
    out = []
    for _ in range(n):
        k = int(rng.integers(1, 9))
        out.append([BoardUnit(str(rng.choice(champs)), int(rng.integers(1, 4)), on_board=True,
                              items=1, item_apis=(str(rng.choice(items)),)) for _ in range(k)])
    return out


def test_encode_unit_tokens(fz, sample_content):
    champ = sorted(sample_content.champions)[0]
    item = sorted(sample_content.items)[0]
    f = fz.encode([BoardUnit(champ, 2, items=1, item_apis=(item,))])
    assert f["mask"].tolist() == [True] + [False] * (MAX_UNITS - 1)
    assert f["champ"][0] == fz.champ_ix[champ] and f["star"][0] == 2
    assert f["items"][0, 0] == fz.item_ix[item]
    assert f["n_units"] == 1


def test_star_scaling_matches_engine():
    """Les PV/AD de la feature suivent STAR_SCALE du moteur (1★ -> 2★ = ×1.8), data réelle."""
    from tft_goat.data.content import load_set
    from tft_goat.engine.config import STAR_SCALE

    content = load_set()
    fz = BoardFeaturizer(content)
    champ = next(a for a, c in content.champions.items() if c.stats and c.stats.hp > 0)
    one = fz.encode([BoardUnit(champ, 1)])["num"][0]
    two = fz.encode([BoardUnit(champ, 2)])["num"][0]
    assert two[2] == pytest.approx(one[2] * STAR_SCALE[2])
    assert two[3] == pytest.approx(one[3] * STAR_SCALE[2])


def test_antisymmetric_by_construction(fz, net, sample_content):
    A, B = _boards(sample_content, 16, 1), _boards(sample_content, 16, 2)
    with torch.no_grad():
        pab = net.win_prob(fz.batch(A), fz.batch(B))
        pba = net.win_prob(fz.batch(B), fz.batch(A))
    assert torch.allclose(pab + pba, torch.ones_like(pab), atol=1e-5)


def test_permutation_invariant(fz, net, sample_content):
    A, B = _boards(sample_content, 1, 3)[0], _boards(sample_content, 1, 4)[0]
    with torch.no_grad():
        p1 = net.win_prob(fz.batch([A]), fz.batch([B]))
        p2 = net.win_prob(fz.batch([A[::-1]]), fz.batch([B]))
    assert torch.allclose(p1, p2, atol=1e-5)


def test_resolver_empty_boards_follow_engine_rule(fz, net, sample_content):
    """Board vide : même issue que le moteur, sans passer par le réseau."""
    r = NeuralResolverV2(net, fz)
    rng = np.random.default_rng(0)
    board = _boards(sample_content, 1)[0]
    for a, b in (([], board), (board, []), ([], [])):
        got = r.resolve(a, b, sample_content, rng)
        want = run_combat(a, b, sample_content, rng)
        assert (got.winner, got.survivors) == (want.winner, want.survivors)


def test_resolver_survivors_bounded(fz, net, sample_content):
    r = NeuralResolverV2(net, fz)
    rng = np.random.default_rng(0)
    for A, B in zip(_boards(sample_content, 20, 5), _boards(sample_content, 20, 6)):
        res = r.resolve(A, B, sample_content, rng)
        n = len(A) if res.winner == 0 else len(B)
        assert 1 <= res.survivors <= n


def test_checkpoint_roundtrip_and_load_resolver(tmp_path, fz, net, sample_content):
    path = tmp_path / "v2.pt"
    torch.save({"version": 2, "state_dict": net.state_dict(), "hparams": net.hparams,
                "vocab": fz.vocab.to_dict()}, path)
    r = load_resolver(str(path), sample_content)
    assert isinstance(r, NeuralResolverV2)
    assert Vocab.from_dict(fz.vocab.to_dict()) == fz.vocab
    A, B = _boards(sample_content, 4, 7), _boards(sample_content, 4, 8)
    with torch.no_grad():
        assert torch.allclose(r.net.win_prob(fz.batch(A), fz.batch(B)), net.win_prob(fz.batch(A), fz.batch(B)))


def test_run_combat_details(sample_content):
    """Les labels riches du moteur sont cohérents avec le CombatResult."""
    A, B = _boards(sample_content, 1, 9)[0], _boards(sample_content, 1, 10)[0]
    d: dict = {}
    res = run_combat(A, B, sample_content, np.random.default_rng(0), details=d)
    assert res.survivors == (d["survivors_a"] if res.winner == 0 else d["survivors_b"])
    assert 0.0 <= d["hp_frac_a"] <= 1.0 and 0.0 <= d["hp_frac_b"] <= 1.0
    assert d["duration"] >= 0.0


def test_v2_resolver_in_env(fz, net, sample_content):
    """CombatNetV2 enfiché dans l'env -> partie complète."""
    env = TftEnv(set_content=sample_content, resolver=NeuralResolverV2(net, fz))
    obs, infos = env.reset(seed=0)
    rng = np.random.default_rng(0)
    steps = 0
    while env.agents and steps < 20000:
        acts = {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}
        obs, r, t, tr, infos = env.step(acts)
        steps += 1
    assert env.agents == []
    assert sorted(p.placement for p in env._state.players.values()) == list(range(1, 9))


def test_jit_resolver_matches_eager(fz, net, sample_content):
    """Le chemin TorchScript donne exactement les mêmes issues que le réseau eager."""
    eager = NeuralResolverV2(net, fz, jit=False)
    traced = NeuralResolverV2(net, fz, jit=True)
    for A, B in zip(_boards(sample_content, 10, 11), _boards(sample_content, 10, 12)):
        r1 = eager.resolve(A, B, sample_content, np.random.default_rng(3))
        r2 = traced.resolve(A, B, sample_content, np.random.default_rng(3))
        assert (r1.winner, r1.survivors) == (r2.winner, r2.survivors)
