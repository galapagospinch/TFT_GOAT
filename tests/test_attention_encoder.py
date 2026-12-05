"""Tests de l'encodeur d'état à attention (AttentionStateEncoder / AttentionActorCritic).

Couvre : formes pour plusieurs tailles de batch, board vide / plein, masquage d'actions,
forward+backward (gradients finis sur tous les paramètres), sauvegarde/chargement de
checkpoint (sorties identiques), intégration avec la mise à jour PPO et la collecte vs bots.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tft_goat.agent.attention import (
    GLOBAL_ACTIONS,
    AttentionActorCritic,
    AttentionStateEncoder,
    champion_tables,
)
from tft_goat.agent.bot_eval import eval_vs_bots
from tft_goat.agent.bot_rollout import RewardConfig, collect_vs_bots
from tft_goat.agent.config import PPOConfig
from tft_goat.agent.factory import build_policy, load_checkpoint, save_checkpoint
from tft_goat.agent.obs import batch_masks, batch_obs
from tft_goat.agent.ppo import ppo_update
from tft_goat.env.actions import (
    BENCH_BOARD_START,
    BUY_SHOP_START,
    FIELD_BENCH_START,
    NUM_ACTIONS,
    PASS,
    SELL_BENCH_START,
)
from tft_goat.env.economy import BENCH_CAP, SHOP_SIZE
from tft_goat.env.encoding import MAX_BOARD
from tft_goat.env.tft_env import TftEnv

SMALL = {"d_model": 32, "n_heads": 4, "n_layers": 2, "ff_mult": 2}


@pytest.fixture()
def env(sample_content):
    return TftEnv(set_content=sample_content)


@pytest.fixture()
def policy(env):
    torch.manual_seed(0)
    return build_policy("attention", env, SMALL)


def _obs_batch(env, n: int, seed: int = 0):
    """n observations réelles (avec masques) tirées de parties aléatoires."""
    rng = np.random.default_rng(seed)
    obs, infos = env.reset(seed=seed)
    obs_l, mask_l = [], []
    while len(obs_l) < n:
        for a in env.agents:
            obs_l.append(obs[a])
            mask_l.append(infos[a]["action_mask"])
        acts = {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}
        obs, _, _, _, infos = env.step(acts)
        if not env.agents:
            obs, infos = env.reset(seed=seed + 1)
    return obs_l[:n], mask_l[:n]


def _synthetic_obs(env, board_n: int, bench_n: int, shop_n: int):
    """Observation construite à la main : board_n unités sur le board, etc."""
    obs, infos = env.reset(seed=0)
    o = {k: v.copy() for k, v in obs["player_0"].items()}
    nc = env.encoder.n_champ
    o["board"][:] = 0
    o["bench"][:] = 0
    o["shop"][:] = 0
    for i in range(board_n):
        o["board"][i] = [1 + i % nc, 1 + i % 3, i % 4]
    for i in range(bench_n):
        o["bench"][i] = [1 + (i + 3) % nc, 1, 0]
    for i in range(shop_n):
        o["shop"][i] = 1 + i % nc
    return o


@pytest.mark.parametrize("bsz", [1, 3, 16, 64])
def test_forward_shapes_various_batch_sizes(env, policy, bsz):
    obs_l, mask_l = _obs_batch(env, bsz)
    logits, value = policy(batch_obs(obs_l), batch_masks(mask_l))
    assert logits.shape == (bsz, NUM_ACTIONS)
    assert value.shape == (bsz,)
    assert torch.isfinite(value).all()


def test_encoder_token_layout(env):
    enc = AttentionStateEncoder(env.encoder.n_champ, env.encoder.n_trait, d_model=16, n_heads=2)
    obs_l, _ = _obs_batch(env, 4)
    h, pad = enc(batch_obs(obs_l))
    expected = 2 + MAX_BOARD + BENCH_CAP + SHOP_SIZE + env.encoder.n_trait + 7
    assert enc.n_tokens == expected
    assert h.shape == (4, expected, 16) and pad.shape == (4, expected)
    assert not pad[:, :2].any()  # [CLS] + global jamais masqués


@pytest.mark.parametrize("board_n,bench_n,shop_n", [(0, 0, 0), (MAX_BOARD, BENCH_CAP, SHOP_SIZE),
                                                    (3, 0, 5), (0, BENCH_CAP, 0)])
def test_empty_and_full_boards(env, policy, board_n, bench_n, shop_n):
    o = _synthetic_obs(env, board_n, bench_n, shop_n)
    mask = np.ones(NUM_ACTIONS, dtype=bool)
    logits, value = policy(batch_obs([o]), batch_masks([mask]))
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    _, pad = policy.encoder(batch_obs([o]))
    off = policy.encoder.off_board
    assert int((~pad[0, off : off + MAX_BOARD]).sum()) == board_n


def test_padding_makes_empty_slot_content_irrelevant(env, policy):
    """Un slot vide (idx 0) ne doit pas influencer la sortie, quelles que soient ses features."""
    policy.eval()
    o = _synthetic_obs(env, 2, 1, 2)
    o2 = {k: v.copy() for k, v in o.items()}
    o2["board"][5, 1:] = [3, 2]  # étoiles/items parasites sur un slot vide
    mask = batch_masks([np.ones(NUM_ACTIONS, dtype=bool)] * 2)
    logits, value = policy(batch_obs([o, o2]), mask)
    torch.testing.assert_close(value[0], value[1])
    # seul le logit pointeur du slot vide lui-même peut bouger (action illégale, masquée en jeu)
    keep = [i for i in range(NUM_ACTIONS) if i != BENCH_BOARD_START + 5]
    torch.testing.assert_close(logits[0, keep], logits[1, keep])


def test_action_masking_respected(env, policy):
    obs_l, _ = _obs_batch(env, 8)
    masks = []
    rng = np.random.default_rng(0)
    for _ in range(8):
        m = np.zeros(NUM_ACTIONS, dtype=bool)
        m[rng.choice(NUM_ACTIONS, size=3, replace=False)] = True
        masks.append(m)
    b_obs, b_mask = batch_obs(obs_l), batch_masks(masks)
    logits, _ = policy(b_obs, b_mask)
    probs = torch.softmax(logits, -1)
    assert (probs[~b_mask] < 1e-12).all()
    for _ in range(20):
        a, _, _ = policy.act(b_obs, b_mask)
        assert b_mask[torch.arange(8), a].all()
    g = policy.act_greedy(b_obs, b_mask)
    assert b_mask[torch.arange(8), g].all()
    # PASS seul légal -> toujours PASS
    only_pass = np.zeros(NUM_ACTIONS, dtype=bool)
    only_pass[PASS] = True
    a, _, _ = policy.act(batch_obs(obs_l[:1]), batch_masks([only_pass]))
    assert int(a.item()) == PASS


def test_pointer_heads_cover_all_actions():
    slot = set(range(BUY_SHOP_START, BUY_SHOP_START + SHOP_SIZE))
    for s in (SELL_BENCH_START, FIELD_BENCH_START, BENCH_BOARD_START):
        slot |= set(range(s, s + 9))
    assert slot.isdisjoint(GLOBAL_ACTIONS)
    assert slot | set(GLOBAL_ACTIONS) == set(range(NUM_ACTIONS))


def test_shop_logit_follows_its_token(env, policy):
    """Tête pointeur : permuter le shop permute les logits d'achat correspondants."""
    policy.eval()
    o = _synthetic_obs(env, 2, 1, 0)
    o["shop"][:] = [1, 2, 3, 4, 5]
    o2 = {k: v.copy() for k, v in o.items()}
    o2["shop"][:] = [2, 1, 3, 4, 5]
    with torch.no_grad():
        policy.encoder.shop_pos.zero_()  # neutralise la position pour tester l'équivariance
    mask = batch_masks([np.ones(NUM_ACTIONS, dtype=bool)] * 2)
    logits, _ = policy(batch_obs([o, o2]), mask)
    s = BUY_SHOP_START
    torch.testing.assert_close(logits[0, s], logits[1, s + 1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits[0, s + 1], logits[1, s], atol=1e-5, rtol=1e-4)


def test_forward_backward_all_params_get_finite_grads(env, policy):
    obs_l, mask_l = _obs_batch(env, 32)
    b_obs, b_mask = batch_obs(obs_l), batch_masks(mask_l)
    actions, _, _ = policy.act(b_obs, b_mask)
    logp, ent, value = policy.evaluate_actions(b_obs, b_mask, actions)
    loss = -logp.mean() + value.pow(2).mean() - 0.01 * ent.mean()
    loss.backward()
    for name, p in policy.named_parameters():
        assert p.grad is not None, f"pas de gradient pour {name}"
        assert torch.isfinite(p.grad).all(), f"gradient non fini pour {name}"


def test_champion_tables_match_content(env, sample_content):
    traits, cost = champion_tables(env.encoder, sample_content)
    enc = env.encoder
    assert traits[0].sum() == 0 and cost[0] == 0
    c2 = enc.champ_index["c2"]  # Brawler + Mage, coût 1
    assert cost[c2] == 1
    assert traits[c2, enc.trait_index["Brawler"]] == 1
    assert traits[c2, enc.trait_index["Mage"]] == 1


def test_checkpoint_roundtrip(env, policy, tmp_path):
    policy.eval()
    obs_l, mask_l = _obs_batch(env, 6)
    b_obs, b_mask = batch_obs(obs_l), batch_masks(mask_l)
    with torch.no_grad():
        ref_logits, ref_value = policy(b_obs, b_mask)
    path = tmp_path / "attn.pt"
    save_checkpoint(path, policy, "attention", SMALL, {"iter": 3})
    loaded, ck = load_checkpoint(path, env)
    assert isinstance(loaded, AttentionActorCritic)
    assert ck["extra"]["iter"] == 3
    with torch.no_grad():
        logits, value = loaded(b_obs, b_mask)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(value, ref_value)


def test_mlp_factory_and_checkpoint(env, tmp_path):
    pol = build_policy("mlp", env, {"embed_dim": 8, "hidden_dim": 32})
    save_checkpoint(tmp_path / "mlp.pt", pol, "mlp", {"embed_dim": 8, "hidden_dim": 32})
    loaded, ck = load_checkpoint(tmp_path / "mlp.pt", env)
    assert ck["encoder_type"] == "mlp"
    with pytest.raises(ValueError):
        build_policy("lstm", env, {})


def test_ppo_update_and_bot_collection(env, policy):
    torch.manual_seed(0)
    envs = [TftEnv(set_content=env.set_content) for _ in range(2)]
    batch, st = collect_vs_bots(
        envs, policy, n_episodes=2, gamma=0.997, lam=0.95, reward_cfg=RewardConfig(hp_delta=0.5),
        opponents={"scripted": 1.0}, agent_seats=1, rng=np.random.default_rng(0),
    )
    assert st["episodes"] == 2 and 1 <= st["mean_placement"] <= 8
    assert len(batch) > 0 and np.isfinite(batch.advantages).all()
    # seules les décisions non triviales sont stockées
    assert all(m.sum() > 1 for m in batch.masks)
    before = [p.detach().clone() for p in policy.parameters()]
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    m = ppo_update(policy, opt, batch, PPOConfig(update_epochs=1, minibatch_size=64))
    assert np.isfinite(m["value_loss"]) and np.isfinite(m["entropy"])
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.parameters()))


def test_eval_vs_bots_rotates_seats(env, policy):
    res = eval_vs_bots(policy, env, n_games=3, opponent="scripted")
    assert len(res.placements) == 3 and all(1 <= p <= 8 for p in res.placements)
    assert res.decisions  # trace des décisions journalisée


def test_behavior_clone_warm_start(env, policy):
    """Le BC sur des démos du bot scripté fait baisser la cross-entropy (fwd/bwd sur vraies obs)."""
    from tft_goat.agent.bc import behavior_clone, collect_scripted_demos

    demos = collect_scripted_demos(env, n_games=1, gamma=0.997)
    assert len(demos[2]) > 0 and all(m[a] for m, a in zip(demos[1], demos[2]))
    hist = []
    behavior_clone(policy, demos, epochs=3, lr=3e-3, batch_size=256, log=hist.append)
    assert hist[-1]["bc_ce"] < hist[0]["bc_ce"]
