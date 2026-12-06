"""XAI des replays : explications de politique + champs optionnels du schéma `tft_goat.replay/1`.

Pins :
  - les probabilités XAI sont exactement la distribution de la politique (somme 1 sur les
    actions légales, 0 sur les illégales), V(s) = la sortie du critique, et la capture de
    l'attention ne modifie pas les logits ;
  - poids d'attention [CLS] : distribution (somme 1) nulle sur les tokens masqués (slots vides) ;
  - l'enregistrement XAI n'a aucun effet sur la partie (même replay, XAI retiré) ;
  - un replay sans XAI reste un replay /1 identique à l'ancien format (rétro-compatibilité).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dashboard.replay_logger import EpisodeRecorderFactory
from dashboard.serve import resolve_replay, summarize
from fast_env.vector_env import SeatPolicies, _EnvSpec, play_episode
from tft_goat.agent.checkpoint import save_checkpoint
from tft_goat.agent.factory import build_policy
from tft_goat.agent.obs import batch_masks, batch_obs
from tft_goat.agent.xai import TOP_K, XaiPolicySeat, _token_layout, explain_batch, explain_step

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env():
    return _EnvSpec(resolver="heuristic", content="synthetic",
                    compute_obs_for=frozenset({"player_0", "player_1"}))()


@pytest.fixture(scope="module")
def ckpts(env, tmp_path_factory):
    d = tmp_path_factory.mktemp("xai_ckpt")
    out = {}
    for kind in ("mlp", "attention"):
        torch.manual_seed(0)
        net = build_policy(kind, env, {})
        out[kind] = str(save_checkpoint(d / f"{kind}.pt", net, encoder_type=kind,
                                        env={"content": "synthetic"}))
    return out


def _obs_mask(env, seed=3):
    obs, infos = env.reset(seed=seed)
    return obs["player_0"], infos["player_0"]["action_mask"]


@pytest.mark.parametrize("kind", ["mlp", "attention"])
def test_explain_batch_matches_policy(env, kind):
    torch.manual_seed(1)
    net = build_policy(kind, env, {}).eval()
    obs, mask = _obs_mask(env)
    o, m = batch_obs([obs]), batch_masks([mask])
    with torch.no_grad():
        ref_logits, ref_value = net(o, m)
    res = explain_batch(net, o, m, attention=True)
    probs = res["probs"][0].numpy()
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)
    assert np.all(probs[~mask.astype(bool)] == 0)
    ref = torch.softmax(ref_logits, -1)[0].numpy()
    np.testing.assert_allclose(probs, ref, atol=1e-6)
    torch.testing.assert_close(res["logits"], ref_logits)  # la capture ne change rien
    torch.testing.assert_close(res["value"], ref_value)
    if kind == "mlp":
        assert res["attn"] is None
    else:
        a = res["attn"][0].numpy()
        assert a.shape == (net.encoder.n_tokens,)
        assert a.sum() == pytest.approx(1.0, abs=1e-5)
        # tokens masqués (slot de board vide au 1er round) : poids nul
        layout = _token_layout(net.encoder)
        empty_board = [i for i, (g, k) in enumerate(layout) if g == "board" and obs["board"][k][0] <= 0]
        assert empty_board and np.all(a[empty_board] == 0)
        # hook bien retiré : pas d'accumulation de hooks
        assert not net.encoder.transformer.layers[-1]._forward_pre_hooks


def test_explain_step_fields(env):
    torch.manual_seed(2)
    net = build_policy("attention", env, {}).eval()
    obs, mask = _obs_mask(env)
    a, x = explain_step(net, obs, mask, greedy=True, env=env)
    assert mask[a]
    assert x["action"] == a and x["rank"] == 1  # greedy = action la plus probable
    probs = [t["prob"] for t in x["top"]]
    assert len(x["top"]) == min(TOP_K, int(mask.sum())) and probs == sorted(probs, reverse=True)
    assert all(mask[t["action"]] for t in x["top"])
    assert x["n_legal"] == int(mask.sum())
    att = x["attention"]
    assert sum(att["groups"].values()) == pytest.approx(1.0, abs=1e-3)
    assert att["top"] and all(t["group"] != "cls" and t["label"] for t in att["top"])
    json.dumps(x)


def _play(env, seats, seed=11):
    names = {f"player_{i}": "scripted" for i in range(8)}
    names.update({p: "pol" for p in seats})
    return play_episode(env, SeatPolicies(seats), seed,
                        recorder_factory=EpisodeRecorderFactory(names))["replay"]


def _strip_xai(rep: dict) -> dict:
    rep = copy.deepcopy(rep)
    rep.pop("xai", None)
    rep.pop("created", None)
    for rd in rep["rounds"]:
        for pr in rd["players"].values():
            pr.pop("xai", None)
    return rep


def test_recorder_writes_xai_steps(env, ckpts):
    seats = {"player_0": XaiPolicySeat(ckpts["mlp"], label="mlp"),
             "player_1": XaiPolicySeat(ckpts["attention"], label="att")}
    rep = _play(env, seats)
    assert rep["schema"] == "tft_goat.replay/1"
    assert set(rep["xai"]["seats"]) == {"player_0", "player_1"}
    assert rep["xai"]["seats"]["player_1"]["encoder_type"] == "attention"
    n_steps = {"player_0": 0, "player_1": 0}
    for rd in rep["rounds"]:
        for pid, pr in rd["players"].items():
            steps = pr.get("xai")
            if pid not in n_steps:
                assert steps is None  # sièges scriptés : aucun champ XAI
                continue
            for st in steps or []:
                n_steps[pid] += 1
                assert st["top"] and len(st["top"]) <= TOP_K
                assert all(t["label"] and t["type"] for t in st["top"])
                assert 0.0 <= st["prob"] <= 1.0 and isinstance(st["value"], float)
                if st["type"] == "PASS":
                    assert st["action_index"] is None
                else:
                    assert pr["actions"][st["action_index"]]["type"] == st["type"]
                assert ("attention" in st) == (pid == "player_1")
    assert n_steps["player_0"] > 20 and n_steps["player_1"] > 20
    # numéros de décision consécutifs sur toute la partie
    nums = [st["step"] for rd in rep["rounds"] for st in rd["players"].get("player_0", {}).get("xai", [])]
    assert nums == list(range(len(nums)))
    json.dumps(rep)


def test_xai_recording_does_not_change_game(env, ckpts):
    """Greedy (déterministe) : replay avec XAI == replay sans XAI, une fois les champs XAI ôtés."""
    with_x = _play(env, {"player_0": XaiPolicySeat(ckpts["attention"], greedy=True)})
    without = _play(env, {"player_0": XaiPolicySeat(ckpts["attention"], greedy=True, record=False)})
    assert "xai" not in without
    assert all("xai" not in pr for rd in without["rounds"] for pr in rd["players"].values())
    assert _strip_xai(with_x) == _strip_xai(without)


def test_committed_replays_backward_compatible():
    """Anciens replays (sans XAI) et nouveaux (replays/xai/) partagent le même schéma /1."""
    old = sorted((ROOT / "replays").glob("*.json"))
    new = sorted((ROOT / "replays" / "xai").glob("*.json"))
    assert old and len(new) >= 3
    for f in old:
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["schema"] == "tft_goat.replay/1" and "xai" not in d
    for f in new:
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["schema"] == "tft_goat.replay/1" and d["resolver"] == "EngineResolver"
        assert d["xai"]["seats"]
        kinds = {s["encoder_type"] for s in d["xai"]["seats"].values()}
        for pid in d["xai"]["seats"]:
            steps = [st for rd in d["rounds"] for st in rd["players"].get(pid, {}).get("xai", [])]
            assert steps
            if d["xai"]["seats"][pid]["encoder_type"] == "attention":
                assert all("attention" in st for st in steps)
        assert kinds <= {"mlp", "attention"}
    seats = [s["encoder_type"] for f in new
             for s in json.loads(f.read_text(encoding="utf-8"))["xai"]["seats"].values()]
    assert "mlp" in seats and "attention" in seats


def test_serve_lists_subdirs_without_traversal(tmp_path):
    (tmp_path / "xai").mkdir()
    f = tmp_path / "xai" / "a.json"
    f.write_text(json.dumps({"schema": "tft_goat.replay/1", "xai": {"seats": {}}}), encoding="utf-8")
    (tmp_path.parent / "secret.json").write_text("{}", encoding="utf-8")
    assert resolve_replay(tmp_path, "xai/a.json") == f.resolve()
    assert resolve_replay(tmp_path, "../secret.json") is None
    assert resolve_replay(tmp_path, "xai/missing.json") is None
    assert summarize(f, tmp_path)["file"] == "xai/a.json"


def test_viewer_guards_optional_xai():
    """Le viewer n'accède aux champs XAI qu'à travers des gardes (rétro-compatibilité)."""
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert 'data.schema !== "tft_goat.replay/1"' in html  # même schéma accepté
    assert "R.xai && R.xai.seats" in html
    assert "Array.isArray(rd.players[pid].xai)" in html
