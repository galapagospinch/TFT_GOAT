"""Diagnostic croisé heuristique vs moteur tick-by-tick, sur les combats RÉELLEMENT joués.

Joue des parties (policy héros vs 7 bots scriptés, ou 8 bots scriptés) où chaque combat est
résolu par le vrai moteur (`EngineResolver`), et enregistre pour CHAQUE combat :
  - les deux boards (champion, étoiles, objets), les sièges/types de joueur, le round ;
  - le vainqueur moteur + survivants ;
  - la probabilité de victoire que le `HeuristicResolver` (ancré datatft) aurait donnée.

Sert à (1) mesurer l'accord heuristique/moteur sur la distribution de boards réelle,
(2) trouver ce que la policy surévalue (unités/objets que l'heuristique paie mais que le moteur
ne récompense pas), (3) produire un dataset pour entraîner CombatNet sur le moteur.

Usage :
  .venv/bin/python -m scripts.combat_cross_eval record --games 200 --seed 500000 \
      --checkpoint reports/checkpoints/integrated_mlp_ft_set17.pt --out runs/combat/mlp_0.pkl
  .venv/bin/python -m scripts.combat_cross_eval record --games 300 --scripted-only --out runs/combat/bots_0.pkl
  .venv/bin/python -m scripts.combat_cross_eval analyze runs/combat/mlp_*.pkl --json out.json
  .venv/bin/python -m scripts.combat_cross_eval train-net runs/combat/*.pkl --out runs/surrogate/combatnet_engine.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from tft_goat.env.combat import CombatResult, HeuristicResolver, augment_power, board_strength
from tft_goat.env.state import BoardUnit


def _freeze(board) -> tuple:
    return tuple((u.champion_api, int(u.star), int(getattr(u, "items", 0)),
                  tuple(getattr(u, "item_apis", ()) or ())) for u in board)


def thaw(board: tuple) -> list[BoardUnit]:
    return [BoardUnit(c, s, on_board=True, items=i, item_apis=ia) for c, s, i, ia in board]


class RecordingResolver:
    """Enveloppe un resolver (le moteur) et journalise chaque combat avec le p heuristique."""

    def __init__(self, inner, runner, heuristic: HeuristicResolver, sink: list):
        self.inner = inner
        self.runner = runner
        self.heur = heuristic
        self.sink = sink

    def _owner(self, board) -> str | None:
        for s, p in self.runner.env._state.players.items():
            if p.board is board:
                return s
        return None

    def resolve(self, board_a, board_b, set_content, rng, augments_a=(), augments_b=()):
        res: CombatResult = self.inner.resolve(board_a, board_b, set_content, rng, augments_a, augments_b)
        m = self.heur.meta_stats
        sa = board_strength(board_a, set_content, m) * augment_power(augments_a, set_content)
        sb = board_strength(board_b, set_content, m) * augment_power(augments_b, set_content)
        p_h = 0.5 if sa + sb == 0 else sa / (sa + sb)
        sa_, sb_ = self._owner(board_a), self._owner(board_b)
        state = self.runner.env._state
        self.sink.append({
            "seed": self.runner._seed, "round": int(state.round_index),
            "seat_a": sa_, "seat_b": sb_,
            "kind_a": self.runner.kinds.get(sa_), "kind_b": self.runner.kinds.get(sb_),
            "level_a": int(state.players[sa_].level) if sa_ else None,
            "level_b": int(state.players[sb_].level) if sb_ else None,
            "a": _freeze(board_a), "b": _freeze(board_b),
            "aug_a": tuple(augments_a), "aug_b": tuple(augments_b),
            "engine_winner": int(res.winner), "survivors": int(res.survivors), "p_heur": float(p_h),
        })
        return res


# --------------------------------------------------------------------------- record
def record(args) -> None:
    import torch

    from tft_goat.agent.collect import play_games
    from tft_goat.agent.reward import RewardConfig
    from tft_goat.agent.runner import EnvSpec, LobbySpec
    from tft_goat.agent.vec import InProcessVecRunner
    from tft_goat.data.datatft import load_meta_stats

    torch.set_num_threads(1)
    spec = EnvSpec(content="real", resolver="engine", fast=True)
    vec = InProcessVecRunner(min(args.num_envs, args.games), spec, RewardConfig(), track_stats=True)
    heur = HeuristicResolver(load_meta_stats())
    sink: list = []
    for r in vec.runners:
        r.env.resolver = RecordingResolver(r.env.resolver, r, heur, sink)
    if args.scripted_only:
        policy, lobby = None, LobbySpec(learner=0, scripted=8)
    else:
        from tft_goat.agent.checkpoint import load_policy

        policy, _ = load_policy(args.checkpoint, "cpu")
        lobby = LobbySpec(learner=1, scripted=7)
    t = time.time()
    _, stats = play_games(vec, policy, args.games, lambda _i: lobby, device="cpu", seed=args.seed,
                          record=False, deterministic=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump({"checkpoint": None if args.scripted_only else args.checkpoint,
                     "combats": sink, "episodes": stats.episodes}, f)
    print(f"{stats.n_games} parties, {len(sink)} combats en {time.time() - t:.0f}s -> {out}")


# --------------------------------------------------------------------------- analyze
def _load(paths):
    combats, episodes = [], []
    for pat in paths:
        for p in sorted(glob.glob(pat)):
            d = pickle.loads(Path(p).read_bytes())
            combats += d["combats"]
            episodes += d["episodes"]
    return combats, episodes


def _hero_view(c, kind="learner"):
    """Re-oriente un combat du point de vue du siège `kind` (None si absent)."""
    if c["kind_a"] == kind:
        return c["a"], c["b"], c["engine_winner"] == 0, c["p_heur"], c["level_a"]
    if c["kind_b"] == kind:
        return c["b"], c["a"], c["engine_winner"] == 1, 1 - c["p_heur"], c["level_b"]
    return None


def analyze(args) -> dict:
    from tft_goat.data.content import load_set
    from tft_goat.env.rounds import stage_of

    content = load_set()
    combats, _ = _load(args.paths)
    real = [c for c in combats if c["a"] and c["b"]]  # combats « vides » = triviaux
    y = np.array([c["engine_winner"] == 0 for c in real], dtype=float)
    p = np.array([c["p_heur"] for c in real])
    out: dict = {"n_combats": len(combats), "n_nonempty": len(real)}
    out["agreement_heur_vs_engine"] = float(((p > 0.5) == (y > 0.5)).mean())
    out["brier_heur"] = float(((p - y) ** 2).mean())
    # calibration de l'heuristique (déciles de p)
    bins = np.clip((p * 10).astype(int), 0, 9)
    out["calibration"] = [{"p_bin": f"{b/10:.1f}-{(b+1)/10:.1f}", "n": int((bins == b).sum()),
                           "engine_win": float(y[bins == b].mean()) if (bins == b).any() else None}
                          for b in range(10)]

    kind = args.kind
    rows = [v for c in real if (v := _hero_view(c, kind)) is not None]
    if rows:
        won = np.array([r[2] for r in rows], dtype=float)
        ph = np.array([r[3] for r in rows])
        out["hero"] = {"kind": kind, "n_combats": len(rows), "engine_winrate": float(won.mean()),
                       "heur_expected_winrate": float(ph.mean()),
                       "gap": float(won.mean() - ph.mean())}
        # par stage
        by_stage = defaultdict(list)
        for c in real:
            v = _hero_view(c, kind)
            if v:
                by_stage[stage_of(c["round"])].append((v[2], v[3]))
        out["hero_by_stage"] = {int(s): {"n": len(v), "engine": float(np.mean([a for a, _ in v])),
                                         "heur": float(np.mean([b for _, b in v]))}
                                for s, v in sorted(by_stage.items())}
        # résidus par champion présent dans le board héros (moteur - attente heuristique)
        res = defaultdict(list)
        for hb, _, w, ph_, _lvl in rows:
            for api in {u[0] for u in hb}:
                res[api].append(float(w) - ph_)
        champ = [{"champion": content.champions[a].name if a in content.champions else a,
                  "cost": content.champions[a].cost if a in content.champions else None,
                  "n": len(v), "residual": float(np.mean(v))}
                 for a, v in res.items() if len(v) >= args.min_n]
        champ.sort(key=lambda d: d["residual"])
        out["hero_champion_residuals"] = champ
        # board : unités sur le board vs niveau (sous-remplissage), étoiles, objets
        fill = [len(hb) / lvl for hb, _, _, _, lvl in rows if lvl]
        out["hero_board"] = {
            "mean_units": float(np.mean([len(r[0]) for r in rows])),
            "mean_units_opp": float(np.mean([len(r[1]) for r in rows])),
            "fill_ratio_units_over_level": float(np.mean(fill)) if fill else None,
            "mean_items": float(np.mean([sum(u[2] for u in r[0]) for r in rows])),
            "mean_items_opp": float(np.mean([sum(u[2] for u in r[1]) for r in rows])),
            "mean_star": float(np.mean([np.mean([u[1] for u in r[0]]) for r in rows if r[0]])),
            "mean_star_opp": float(np.mean([np.mean([u[1] for u in r[1]]) for r in rows if r[1]])),
        }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("hero_champion_residuals",)}, indent=1,
                     ensure_ascii=False))
    if "hero_champion_residuals" in out:
        ch = out["hero_champion_residuals"]
        print("pires résidus (moteur < heuristique) :", [(d["champion"], d["n"], round(d["residual"], 3)) for d in ch[:10]])
        print("meilleurs résidus :", [(d["champion"], d["n"], round(d["residual"], 3)) for d in ch[-10:]])
    return out


# --------------------------------------------------------------------------- train-net
def train_net(args) -> None:
    import torch
    from torch import nn

    from tft_goat.data.content import load_set
    from tft_goat.env.encoding import Encoder
    from tft_goat.surrogate.featurize import batch_boards
    from tft_goat.surrogate.net import CombatNet

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    content = load_set()
    enc = Encoder(content)
    combats, _ = _load(args.paths)
    combats = [c for c in combats if c["a"] and c["b"]]
    # split par PARTIE (seed) : pas de fuite entre combats d'une même partie
    seeds = sorted({(c["seed"], id(c) if c["seed"] is None else 0) for c in combats})
    seed_ids = np.array(sorted({c["seed"] for c in combats}))
    val_seeds = set(rng.choice(seed_ids, size=max(1, len(seed_ids) // 10), replace=False).tolist())
    del seeds
    tr = [c for c in combats if c["seed"] not in val_seeds]
    va = [c for c in combats if c["seed"] in val_seeds]
    # augmentation par symétrie (A,B,y) -> (B,A,1-y)
    def tensors(cs, sym):
        A = [thaw(c["a"]) for c in cs] + ([thaw(c["b"]) for c in cs] if sym else [])
        B = [thaw(c["b"]) for c in cs] + ([thaw(c["a"]) for c in cs] if sym else [])
        y = [float(c["engine_winner"] == 0) for c in cs] + ([float(c["engine_winner"] == 1) for c in cs] if sym else [])
        return batch_boards(A, enc), batch_boards(B, enc), torch.tensor(y)

    fa, fb, y = tensors(tr, True)
    va_a, va_b, vy = tensors(va, False)
    net = CombatNet(enc.n_champ, enc.n_trait)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    n = len(y)
    idx = lambda f, i: {k: v[i] for k, v in f.items()}  # noqa: E731
    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, args.batch_size):
            mb = perm[s:s + args.batch_size]
            loss = lossf(net.logit(idx(fa, mb), idx(fb, mb)), y[mb])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(mb)
        net.eval()
        with torch.no_grad():
            pv = net.win_prob(va_a, va_b)
            acc = float(((pv > 0.5).float() == vy).float().mean())
            brier = float(((pv - vy) ** 2).mean())
        print(f"epoch {ep:2d} loss {tot / n:.4f} val_acc {acc:.3f} brier {brier:.4f}", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    ph = np.array([c["p_heur"] for c in va])
    heur_acc = float(((ph > 0.5) == (vy.numpy() > 0.5)).mean())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "n_champ": enc.n_champ, "n_trait": enc.n_trait,
                "content": "real", "source": "engine-labelled in-game boards",
                "n_train": len(tr), "n_val": len(va), "val_acc": best, "heur_val_acc": heur_acc}, args.out)
    print(f"CombatNet val_acc {best:.3f} (heuristique sur le même val : {heur_acc:.3f}) "
          f"train {len(tr)} / val {len(va)} combats -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--checkpoint", default="reports/checkpoints/integrated_mlp_ft_set17.pt")
    r.add_argument("--scripted-only", action="store_true")
    r.add_argument("--games", type=int, default=100)
    r.add_argument("--num-envs", type=int, default=8)
    r.add_argument("--seed", type=int, default=500_000)
    r.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("paths", nargs="+")
    a.add_argument("--kind", default="learner")
    a.add_argument("--min-n", type=int, default=150)
    a.add_argument("--json", default=None)
    t = sub.add_parser("train-net")
    t.add_argument("paths", nargs="+")
    t.add_argument("--out", default="runs/surrogate/combatnet_engine.pt")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"record": record, "analyze": analyze, "train-net": train_net}[args.cmd](args)


if __name__ == "__main__":
    main()
