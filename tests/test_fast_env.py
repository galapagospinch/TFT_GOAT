"""fast_env : équivalence bit-à-bit avec l'env de référence + gains de vitesse mesurés.

Principe (cf. CLAUDE.md « fidélité d'abord ») : la couche rapide ne doit RIEN changer au jeu.
Pour une même seed et les mêmes actions, `FastTftEnv` doit produire exactement les mêmes
observations, masques, récompenses, terminaisons et placements que `TftEnv`.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from fast_env import FastTftEnv, SubprocVecTftEnv, SyncVecTftEnv, run_episodes_parallel
from fast_env.fast_ops import ContentIndex, FastEncoder, fast_active_traits, fast_legal_mask
from fast_env.rollout_vec import collect_games_vec
from fast_env.vector_env import SeatPolicies, _EnvSpec, play_episode
from tft_goat.agent.scripted import scripted_action
from tft_goat.config import cdragon_snapshot_path
from tft_goat.data.odds import roll_odds
from tft_goat.engine import grid
from tft_goat.env import shop as shop_mod
from tft_goat.env.actions import legal_mask
from tft_goat.env.combat import HeuristicResolver
from tft_goat.env.encoding import Encoder
from tft_goat.env.tft_env import TftEnv
from tft_goat.env.traits import active_traits

HAS_REAL = cdragon_snapshot_path().exists()
needs_real = pytest.mark.skipif(not HAS_REAL, reason="snapshot CDragon absent")


@pytest.fixture(scope="module")
def real_content():
    from tft_goat.data.content import load_set

    return load_set()


@pytest.fixture(scope="module", params=["sample", "real"])
def content(request, sample_content):
    if request.param == "real":
        if not HAS_REAL:
            pytest.skip("snapshot CDragon absent")
        return request.getfixturevalue("real_content")
    return sample_content


# --------------------------------------------------------------------- helpers
def _policy_actions(env, infos, rng, kind):
    if kind == "scripted":
        return {a: scripted_action(env._state, env._state.players[a]) for a in env.agents}
    return {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}


def _trace(env, seed, kind, max_steps=50_000):
    """Trace complète (bytes) d'une partie : sert à comparer deux implémentations."""
    rng = np.random.default_rng(seed)
    obs, infos = env.reset(seed=seed)
    trace = [_snap(obs, infos)]
    n = 0
    while env.agents and n < max_steps:
        acts = _policy_actions(env, infos, rng, kind)
        obs, rew, term, trunc, infos = env.step(acts)
        trace.append((sorted(rew.items()), sorted(term.items()), sorted(trunc.items()), _snap(obs, infos)))
        n += 1
    placements = {a: env._state.players[a].placement for a in env.possible_agents}
    return trace, placements, n


def _snap(obs, infos):
    return [
        (a, tuple((k, v.dtype.str, v.shape, v.tobytes()) for k, v in obs[a].items()),
         infos[a]["action_mask"].dtype.str, infos[a]["action_mask"].tobytes())
        for a in sorted(obs)
    ]


# --------------------------------------------------------------------- briques
def _reference_roll_shop(level, pool, rng):
    """Copie VERBATIM de l'implémentation d'origine (rng.choice) — référence de non-régression."""
    def _pick_cost(level, rng):
        odds = roll_odds(level)
        costs = list(odds.keys())
        probs = np.array([odds[c] for c in costs], dtype=float)
        return int(rng.choice(costs, p=probs))

    slots = []
    for _ in range(shop_mod.SHOP_SIZE):
        cost = _pick_cost(level, rng)
        champs = [c for c in pool.champions_of_cost(cost) if pool.remaining(c) > 0]
        if not champs:
            slots.append(None)
            continue
        weights = np.array([pool.remaining(c) for c in champs], dtype=float)
        weights /= weights.sum()
        slots.append(str(rng.choice(champs, p=weights)))
    return slots


def test_roll_shop_bit_exact(content):
    """Le roll_shop accéléré = même shop ET même état du flux RNG que l'original (rng.choice)."""
    for seed in range(40):
        pool_a, pool_b = shop_mod.Pool(content), shop_mod.Pool(content)
        for pool in (pool_a, pool_b):  # pool partiellement vidé (et parfois épuisé) — identique
            d = np.random.default_rng(seed + 1000)
            for champ in list(pool._remaining):
                for _ in range(int(d.integers(0, pool.remaining(champ) + 1))):
                    pool.take(champ)
        ra, rb = np.random.default_rng(seed), np.random.default_rng(seed)
        for level in range(1, 11):
            for _ in range(5):
                assert shop_mod.roll_shop(level, pool_a, ra) == _reference_roll_shop(level, pool_b, rb)
        assert ra.random() == rb.random()  # flux RNG consommé à l'identique


def test_grid_distance_memo_exact():
    for r1 in range(-2, 10):
        for c1 in range(-2, 10):
            for r2 in range(-2, 10):
                for c2 in range(-2, 10):
                    a, b = (r1, c1), (r2, c2)
                    assert grid.distance(a, b) == grid._distance_raw(a, b)


def test_fast_ops_match_reference_on_real_states(content):
    """Sur tous les états d'une partie random : masques, traits et encodage identiques."""
    env = TftEnv(set_content=content, resolver=HeuristicResolver())
    ref_enc = Encoder(content)
    fast_enc = FastEncoder(content)
    index = ContentIndex(content)
    rng = np.random.default_rng(0)
    for seed in (0, 1):
        obs, infos = env.reset(seed=seed)
        while env.agents:
            st = env._state
            for a in env.agents:
                p = st.players[a]
                assert np.array_equal(fast_legal_mask(st, p, index), legal_mask(st, p))
                board = p.board_champions
                assert fast_active_traits(board, index) == active_traits(board, content)
                assert fast_active_traits(board, index, bonus_units=1) == active_traits(
                    board, content, bonus_units=1)
                ro, fo = ref_enc.encode(st, a), fast_enc.encode(st, a)
                assert list(ro) == list(fo)
                for k in ro:
                    assert ro[k].dtype == fo[k].dtype and ro[k].shape == fo[k].shape
                    assert np.array_equal(ro[k], fo[k]), k
            obs, _, _, _, infos = env.step(_policy_actions(env, infos, rng, "random"))


def test_fast_encoder_never_aliases_cache(sample_content):
    env = FastTftEnv(set_content=sample_content)
    obs, _ = env.reset(seed=0)
    st = env._state
    o1 = env.encoder.encode(st, "player_0")
    o1["traits"][:] = 99.0  # muter l'obs renvoyée ne doit pas polluer le cache
    o2 = env.encoder.encode(st, "player_0")
    assert not np.any(o2["traits"] == 99.0)


# --------------------------------------------------------------------- env complet
@pytest.mark.parametrize("kind", ["random", "scripted"])
def test_fast_env_matches_reference(content, kind):
    """Même seed + mêmes actions -> trajectoire identique bit-à-bit (obs, masques, rewards)."""
    for seed in range(3):
        ref = _trace(TftEnv(set_content=content, resolver=HeuristicResolver()), seed, kind)
        fast = _trace(FastTftEnv(set_content=content, resolver=HeuristicResolver()), seed, kind)
        assert ref[2] == fast[2]
        assert ref[1] == fast[1]
        assert ref[0] == fast[0]


@needs_real
def test_fast_env_matches_reference_engine(real_content):
    """Idem avec le vrai moteur tick-by-tick (le resolver le plus fidèle)."""
    from tft_goat.engine.resolver import EngineResolver

    ref = _trace(TftEnv(set_content=real_content, resolver=EngineResolver()), 5, "scripted")
    fast = _trace(FastTftEnv(set_content=real_content, resolver=EngineResolver()), 5, "scripted")
    assert ref == fast


def test_fast_env_reuse_across_resets(sample_content):
    """Un même FastTftEnv réutilisé (caches chauds) reste identique à un env neuf."""
    env = FastTftEnv(set_content=sample_content)
    for seed in (3, 4, 3):
        a = _trace(env, seed, "random")
        b = _trace(TftEnv(set_content=sample_content), seed, "random")
        assert a == b


def test_compute_obs_for_subset(sample_content):
    env = FastTftEnv(set_content=sample_content, compute_obs_for={"player_0"})
    ref = TftEnv(set_content=sample_content)
    obs, infos = env.reset(seed=1)
    robs, rinfos = ref.reset(seed=1)
    assert set(obs) == {"player_0"} and set(infos) == set(env.possible_agents)
    while env.agents:
        acts = {a: scripted_action(env._state, env._state.players[a]) for a in env.agents}
        obs, _, _, _, infos = env.step(acts)
        robs, _, _, _, rinfos = ref.step(acts)
        if "player_0" in obs:
            for k in obs["player_0"]:
                assert np.array_equal(obs["player_0"][k], robs["player_0"][k])
    assert {a: p.placement for a, p in env._state.players.items()} == {
        a: p.placement for a, p in ref._state.players.items()}


# --------------------------------------------------------------------- vectorisé
def test_subproc_vec_env_matches_single_envs():
    """Lockstep multi-processus == N envs séquentiels (mêmes seeds, mêmes actions)."""
    spec = _EnvSpec(resolver="heuristic", content="synthetic")
    seeds = [11, 12]
    singles = [spec() for _ in seeds]
    single_out = [e.reset(seed=s) for e, s in zip(singles, seeds)]
    with SubprocVecTftEnv([spec, spec]) as venv:
        vec_out = venv.reset(seeds=seeds)
        rngs = [np.random.default_rng(s) for s in seeds]
        for _ in range(400):
            agents = [list(e.agents) for e in singles]
            if not all(agents):
                break
            acts = [
                {a: int(r.choice(np.flatnonzero(o[1][a]["action_mask"]))) for a in ag}
                for r, o, ag in zip(rngs, single_out, agents)
            ]
            single_out = [e.step(a) for e, a in zip(singles, acts)]
            vec_out = venv.step(acts)
            for s_res, v_res in zip(single_out, vec_out):
                (so, sr, st_, str_, si), (vo, vr, vt, vtr, vi) = s_res, v_res
                assert sr == vr and st_ == vt and str_ == vtr
                for a in so:
                    assert all(np.array_equal(so[a][k], vo[a][k]) for k in so[a])
                    assert np.array_equal(si[a]["action_mask"], vi[a]["action_mask"])
            single_out = [(o[0], o[4]) for o in single_out]
        assert venv.agents() == [list(e.agents) for e in singles]


def test_sync_vec_env_auto_reset():
    spec = _EnvSpec(resolver="heuristic", content="synthetic")
    venv = SyncVecTftEnv([spec])
    (obs, infos), = venv.reset(seeds=[0], auto_reset=True)
    finished = None
    for _ in range(50_000):
        acts = {a: scripted_action(venv.envs[0]._state, venv.envs[0]._state.players[a])
                for a in venv.envs[0].agents}
        (obs, rew, term, trunc, infos), = venv.step([acts])
        if "__episode__" in infos:
            finished = infos["__episode__"]
            break
    assert finished is not None
    assert sorted(finished["placements"].values()) == list(range(1, 9))
    assert venv.envs[0].agents  # nouvelle partie déjà relancée


def test_run_episodes_parallel_is_deterministic():
    """Parties complètes en workers == mêmes parties en séquentiel (même seed -> même partie)."""
    seeds = list(range(6))
    seq = run_episodes_parallel(seeds, "scripted", n_workers=1, content="synthetic")
    par = run_episodes_parallel(seeds, "scripted", n_workers=3, content="synthetic")
    for s, p in zip(seq, par):
        assert s["seed"] == p["seed"]
        assert s["placements"] == p["placements"]
        assert s["steps"] == p["steps"]
    assert len({r["pid"] for r in par}) > 1  # vraiment réparti entre processus


def test_collect_games_vec_batch(sample_content):
    import torch

    from tft_goat.agent.network import ActorCritic

    torch.manual_seed(0)
    spec = _EnvSpec(resolver="heuristic", content="synthetic")
    venv = SyncVecTftEnv([spec, spec])
    enc = venv.envs[0].encoder
    policy = ActorCritic(n_champ=enc.n_champ, n_trait=enc.n_trait)
    batch = collect_games_vec(venv, policy, min_steps=500, gamma=0.997, lam=0.95)
    assert len(batch) >= 500
    assert len(batch.obs) == len(batch.masks) == len(batch.actions) == len(batch.returns)
    assert batch.n_games >= 2
    # chaque action échantillonnée était légale
    for m, a in zip(batch.masks, batch.actions):
        assert m[a] == 1


# --------------------------------------------------------------------- replay
def test_replay_recorder_does_not_change_game(sample_content):
    from dashboard.replay_logger import EpisodeRecorderFactory

    spec = _EnvSpec(resolver="heuristic", content="synthetic")
    env = spec()
    plain = play_episode(env, SeatPolicies("scripted"), 7)
    rec = play_episode(env, SeatPolicies("scripted"), 7,
                       recorder_factory=EpisodeRecorderFactory({"player_0": "scripted"}))
    assert plain["placements"] == rec["placements"] and plain["steps"] == rec["steps"]
    rp = rec["replay"]
    assert rp["schema"] == "tft_goat.replay/1"
    assert rp["final"]["placements"] == rec["placements"]
    assert sorted(rp["final"]["placements"].values()) == list(range(1, 9))
    assert rp["n_rounds"] == len(rp["rounds"]) > 3
    for r in rp["rounds"]:
        for a, pr in r["players"].items():
            assert {"start", "actions", "end"} <= set(pr)
            assert len(pr["start"]["shop"]) == 5
            assert pr["end"]["hp_after"] <= pr["end"]["hp"]
    # chaque élimination journalisée correspond au placement final
    elim = {e["player"]: e["placement"] for r in rp["rounds"] for e in r["eliminated"]}
    for a, pl in elim.items():
        assert rp["final"]["placements"][a] == pl
    # resolver restauré, hooks débranchés
    assert type(env.resolver).__name__ == "HeuristicResolver"
    assert env.on_pre_combat is None and env.on_round_start is None


# --------------------------------------------------------------------- vitesse
def _sps(env, seeds, kind="random"):
    steps = 0
    t0 = time.perf_counter()
    for s in seeds:
        steps += _trace_fast(env, s, kind)
    return steps / (time.perf_counter() - t0)


def _trace_fast(env, seed, kind):
    rng = np.random.default_rng(seed)
    obs, infos = env.reset(seed=seed)
    n = 0
    while env.agents:
        obs, _, _, _, infos = env.step(_policy_actions(env, infos, rng, kind))
        n += 1
    return n


@needs_real
def test_fast_env_is_faster(real_content):
    """Gain de débit mono-processus mesuré (seuil volontairement prudent : CI bruyante)."""
    ref = TftEnv(set_content=real_content, resolver=HeuristicResolver())
    fast = FastTftEnv(set_content=real_content, resolver=HeuristicResolver())
    seeds = [0, 1]
    _sps(fast, [9])  # chauffe
    # meilleur de 3, mesures entrelacées : robuste au bruit d'une machine chargée (suite complète)
    ref_sps = fast_sps = 0.0
    for _ in range(3):
        ref_sps = max(ref_sps, _sps(ref, seeds))
        fast_sps = max(fast_sps, _sps(fast, seeds))
    assert fast_sps > 1.25 * ref_sps, (ref_sps, fast_sps)


# --------------------------------------------------------------------- sièges de bots
def test_bot_seats_env_matches_full_game(sample_content):
    """Agent au siège 0 jouant l'action scriptée == partie 8 bots scriptés (même seed)."""
    from fast_env.bot_seats import BotSeatsEnv

    for seed in range(3):
        full = FastTftEnv(set_content=sample_content)
        full.reset(seed=seed)
        while full.agents:
            full.step({a: scripted_action(full._state, full._state.players[a]) for a in full.agents})
        ref = {a: p.placement for a, p in full._state.players.items()}

        for early in (True, False):
            env = BotSeatsEnv(FastTftEnv(set_content=sample_content), ("player_0",), early_stop=early)
            obs, infos = env.reset(seed=seed)
            assert set(obs) == {"player_0"} and "action_mask" in infos["player_0"]
            while env.agents:
                act = scripted_action(env._state, env._state.players["player_0"])
                obs, rew, term, trunc, infos = env.step({"player_0": act})
            assert env.placement("player_0") == ref["player_0"]
            if not early:
                assert {a: p.placement for a, p in env._state.players.items()} == ref


def test_vec_env_with_learner_seats(sample_content):
    from fast_env import make_vec_env
    from tft_goat.agent.network import ActorCritic

    venv = make_vec_env(2, content="synthetic", learners=("player_0",), use_subprocess=False)
    assert venv.possible_agents == ["player_0"]
    enc = venv.envs[0].encoder
    batch = collect_games_vec(venv, ActorCritic(enc.n_champ, enc.n_trait), 1, 0.997, 0.95)
    assert batch.n_games == 2 and len(batch) > 0
