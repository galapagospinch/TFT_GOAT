"""Entraînement / évaluation de CombatNetV2 sur les combats moteur enregistrés.

Les enregistrements viennent de `scripts/combatnet_v2.py record` (+ `relabel` optionnel).
Split train/val PAR PARTIE (fichier, seed) : aucun combat d'une partie de validation n'est vu
en entraînement. Les combats à board vide (issue triviale, réglée par règle) sont exclus.

Label principal : victoire moteur de A. Si le combat a été rejoué K fois (`relabel_k{K}`),
on entraîne sur la proba « douce » (1 + K runs) et on évalue toujours contre l'issue d'ORIGINE.
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..env.state import BoardUnit
from .featurize_v2 import BoardFeaturizer, Vocab, stack
from .net_v2 import CombatNetV2


def thaw(board: tuple) -> list[BoardUnit]:
    return [BoardUnit(c, s, on_board=True, items=i, item_apis=ia) for c, s, i, ia in board]


def load_combats(patterns: list[str]) -> list[dict]:
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            d = pickle.loads(Path(p).read_bytes())
            for c in d["combats"]:
                if c["a"] and c["b"]:
                    c["game"] = (Path(p).name, c["seed"])
                    c["source"] = Path(p).stem
                    out.append(c)
    return out


def split(combats: list[dict], val_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    games = sorted({c["game"] for c in combats})
    val = {games[i] for i in rng.choice(len(games), max(1, int(len(games) * val_frac)), replace=False)}
    return [c for c in combats if c["game"] not in val], [c for c in combats if c["game"] in val]


def relabel_key(c: dict) -> str | None:
    return next((k for k in c if k.startswith("relabel_k")), None)


def soft_label(c: dict) -> float:
    y = float(c["engine_winner"] == 0)
    k = relabel_key(c)
    if k is None:
        return y
    n = int(k[len("relabel_k"):])
    return (y + c[k]) / (1 + n)


def featurize(combats: list[dict], fz: BoardFeaturizer) -> dict[str, dict[str, torch.Tensor]]:
    A = stack([fz.encode(thaw(c["a"]), c["aug_a"]) for c in combats])
    B = stack([fz.encode(thaw(c["b"]), c["aug_b"]) for c in combats])
    na = torch.tensor([max(1, len(c["a"])) for c in combats], dtype=torch.float32)
    nb = torch.tensor([max(1, len(c["b"])) for c in combats], dtype=torch.float32)
    lab = {
        "y": torch.tensor([float(c["engine_winner"] == 0) for c in combats]),
        "soft": torch.tensor([soft_label(c) for c in combats]),
        "aux_a": torch.stack([torch.tensor([c.get("survivors_a", 0) for c in combats]) / na,
                              torch.tensor([c.get("hp_frac_a", 0.0) for c in combats])], -1).float(),
        "aux_b": torch.stack([torch.tensor([c.get("survivors_b", 0) for c in combats]) / nb,
                              torch.tensor([c.get("hp_frac_b", 0.0) for c in combats])], -1).float(),
    }
    return {"a": A, "b": B, "lab": lab}


def _sub(f: dict, i) -> dict:
    return {k: v[i] for k, v in f.items()}


@torch.no_grad()
def predict(net: CombatNetV2, A: dict, B: dict, bs: int = 4096):
    net.eval()
    ps, auxa, auxb = [], [], []
    n = len(A["champ"])
    for s in range(0, n, bs):
        sl = slice(s, s + bs)
        lg, xa, xb = net(_sub(A, sl), _sub(B, sl))
        ps.append(torch.sigmoid(lg))
        auxa.append(xa)
        auxb.append(xb)
    return torch.cat(ps), torch.cat(auxa), torch.cat(auxb)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.clip((p * 10).astype(int), 0, 9)
    calib = []
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            calib.append({"bin": f"{b/10:.1f}-{(b+1)/10:.1f}", "n": int(m.sum()),
                          "mean_p": float(p[m].mean()), "engine_win": float(y[m].mean())})
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"n": int(len(y)), "acc": float(((p > 0.5) == (y > 0.5)).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "ece": float(ece), "calibration": calib}


def train(args) -> None:
    from ..data.content import load_set

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    content = load_set()
    fz = BoardFeaturizer(content)
    combats = load_combats(args.paths)
    tr, va = split(combats, args.val_frac, args.seed)
    if args.max_train:
        tr = tr[: args.max_train]
    print(f"{len(combats)} combats non vides : train {len(tr)} / val {len(va)} "
          f"({len({c['game'] for c in va})} parties de val)", flush=True)
    t = time.time()
    T, V = featurize(tr, fz), featurize(va, fz)
    print(f"featurisation {time.time() - t:.0f}s", flush=True)
    net = CombatNetV2(**fz.vocab.sizes(), d=args.dim, self_layers=args.self_layers,
                      cross_layers=args.cross_layers, dropout=args.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(T["lab"]["y"])
    steps = args.epochs * ((n + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    bce = nn.BCEWithLogitsLoss()
    target = T["lab"]["soft"] if args.soft else T["lab"]["y"]
    vy = V["lab"]["y"].numpy()
    best, best_state, hist = 1e9, None, []
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(n)
        tot, t = 0.0, time.time()
        for s in range(0, n, args.batch_size):
            mb = perm[s:s + args.batch_size]
            a, b = _sub(T["a"], mb), _sub(T["b"], mb)
            # symétrie gratuite (tête anti-symétrique) ; on mélange juste l'ordre des côtés
            lg, xa, xb = net(a, b)
            loss = bce(lg, target[mb])
            loss = loss + args.aux_w * (((xa - T["lab"]["aux_a"][mb]) ** 2).mean()
                                        + ((xb - T["lab"]["aux_b"][mb]) ** 2).mean())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(mb)
        p, _, _ = predict(net, V["a"], V["b"])
        m = metrics(p.numpy(), vy)
        hist.append({"epoch": ep, "loss": tot / n, **{k: m[k] for k in ("acc", "brier", "logloss", "ece")}})
        print(f"epoch {ep:2d} loss {tot / n:.4f} val acc {m['acc']:.4f} brier {m['brier']:.4f} "
              f"logloss {m['logloss']:.4f} ece {m['ece']:.4f} ({time.time() - t:.0f}s)", flush=True)
        if m["logloss"] < best:  # sélection sur la logloss (calibration), pas l'accuracy
            best = m["logloss"]
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": 2, "state_dict": best_state, "hparams": net.hparams,
                "vocab": fz.vocab.to_dict(), "content": "real", "val_frac": args.val_frac,
                "split_seed": args.seed, "n_train": len(tr), "n_val": len(va), "history": hist,
                "source": "engine-labelled in-game boards (scripts/combatnet_v2.py)"}, args.out)
    print(f"-> {args.out}", flush=True)


def load_v2(path: str, content=None):
    """Checkpoint -> (CombatNetV2 en eval, BoardFeaturizer)."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    if content is None:
        from ..data.content import load_set

        content = load_set()
    fz = BoardFeaturizer(content, Vocab.from_dict(ck["vocab"]))
    net = CombatNetV2(**ck["hparams"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), fz, ck


def evaluate(args) -> dict:
    from ..data.content import load_set
    from ..engine.simulate import run_combat

    torch.set_num_threads(args.threads)
    content = load_set()
    net, fz, ck = load_v2(args.checkpoint, content)
    combats = load_combats(args.paths)
    _, va = split(combats, ck["val_frac"], ck["split_seed"])
    V = featurize(va, fz)
    y = V["lab"]["y"].numpy()
    p, xa, xb = predict(net, V["a"], V["b"])
    p = p.numpy()
    out: dict = {"checkpoint": args.checkpoint, "n_train": ck["n_train"], "n_val": len(va),
                 "v2": metrics(p, y)}
    # dégâts : survivants du vainqueur (formule moteur) — MAE en unités
    na = np.array([len(c["a"]) for c in va])
    nb = np.array([len(c["b"]) for c in va])
    surv_true = np.array([c["survivors"] for c in va])
    xa, xb = xa.numpy(), xb.numpy()
    surv_pred = np.where(p > 0.5, xa[:, 0] * na, xb[:, 0] * nb)
    out["damage"] = {"survivors_mae": float(np.abs(surv_pred - surv_true).mean()),
                     "survivors_mae_when_winner_right": float(
                         np.abs(surv_pred - surv_true)[(p > 0.5) == (y > 0.5)].mean()),
                     "baseline_mae_mean": float(np.abs(surv_true.mean() - surv_true).mean()),
                     "hp_frac_mae_a": float(np.abs(xa[:, 1] - V["lab"]["aux_a"][:, 1].numpy()).mean())}
    # baselines sur le MÊME val : heuristique ancrée datatft, CombatNet v1 (PR #6)
    try:
        from ..data.datatft import load_meta_stats
        from ..env.combat import augment_power, board_strength

        ms = load_meta_stats()
        ph = []
        for c in va:
            sa = board_strength(thaw(c["a"]), content, ms) * augment_power(c["aug_a"], content)
            sb = board_strength(thaw(c["b"]), content, ms) * augment_power(c["aug_b"], content)
            ph.append(0.5 if sa + sb == 0 else sa / (sa + sb))
        out["heuristic"] = metrics(np.array(ph), y)
    except Exception as e:  # pragma: no cover - data datatft absente
        out["heuristic"] = {"error": str(e)}
    if args.v1 and Path(args.v1).exists():
        from ..env.encoding import Encoder
        from .featurize import batch_boards
        from .net import CombatNet

        enc = Encoder(content)
        ck1 = torch.load(args.v1, weights_only=False)
        n1 = CombatNet(ck1["n_champ"], ck1["n_trait"])
        n1.load_state_dict(ck1["state_dict"])
        n1.eval()
        with torch.no_grad():
            p1 = n1.win_prob(batch_boards([thaw(c["a"]) for c in va], enc),
                             batch_boards([thaw(c["b"]) for c in va], enc)).numpy()
        out["v1"] = metrics(p1, y)
    # plafond moteur : oracle = majorité des K rejouées (indépendantes de l'issue d'origine)
    rk = [relabel_key(c) for c in va]
    if all(rk):
        k = int(rk[0][len("relabel_k"):])
        q = np.array([c[rk[0]] / k for c in va])
        oracle = np.where(q > 0.5, 1.0, np.where(q < 0.5, 0.0, 0.5))
        out["engine_ceiling"] = {
            "k_reruns": k,
            "oracle_majority_acc": float(np.where(oracle == 0.5, 0.5, (oracle == y)).mean()),
            "rerun_self_agreement": float(np.mean([(c[rk[0]] / k) if c["engine_winner"] == 0
                                                   else 1 - c[rk[0]] / k for c in va])),
            "oracle_brier": float(((q - y) ** 2).mean()),
            "v2_acc_vs_majority": float(((p > 0.5) == (q > 0.5))[q != 0.5].mean()),
        }
    # par stage et par source
    from ..env.rounds import stage_of

    by = {}
    for key, fn in (("stage", lambda c: int(stage_of(c["round"]))), ("source", lambda c: c["source"])):
        groups: dict = {}
        for i, c in enumerate(va):
            groups.setdefault(fn(c), []).append(i)
        by[key] = {str(g): {"n": len(ix), "acc": float(((p[ix] > 0.5) == (y[ix] > 0.5)).mean())}
                   for g, ix in sorted(groups.items())}
    out["by"] = by
    # vitesse : moteur vs réseau (1 combat / appel, et par lots)
    sample = va[: args.speed_n]
    boards = [(thaw(c["a"]), thaw(c["b"]), c["aug_a"], c["aug_b"]) for c in sample]
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    for a, b, ga, gb in boards:
        run_combat(a, b, content, rng, ga, gb)
    t_engine = (time.perf_counter() - t) / len(boards)
    torch.set_num_threads(1)
    with torch.inference_mode():
        t = time.perf_counter()
        for a, b, ga, gb in boards:
            net.win_prob(fz.batch([a], [ga]), fz.batch([b], [gb]))
        t_single = (time.perf_counter() - t) / len(boards)
        t = time.perf_counter()
        for s in range(0, len(boards), 64):
            ch = boards[s:s + 64]
            net.win_prob(fz.batch([x[0] for x in ch], [x[2] for x in ch]),
                         fz.batch([x[1] for x in ch], [x[3] for x in ch]))
        t_batch = (time.perf_counter() - t) / len(boards)
    # chemin réel de l'env : NeuralResolverV2.resolve (featurisation + TorchScript figé)
    from .resolver import NeuralResolverV2

    res = NeuralResolverV2(net, fz, jit=True)
    a, b, ga, gb = boards[0]
    res.resolve(a, b, content, rng, ga, gb)  # tracing hors chrono
    t = time.perf_counter()
    for a, b, ga, gb in boards:
        res.resolve(a, b, content, rng, ga, gb)
    t_res = (time.perf_counter() - t) / len(boards)
    out["speed"] = {"n": len(boards), "engine_ms": t_engine * 1e3, "net_single_eager_ms": t_single * 1e3,
                    "resolver_jit_ms": t_res * 1e3, "net_batch64_ms": t_batch * 1e3,
                    "speedup_single_eager": t_engine / t_single, "speedup_resolver_jit": t_engine / t_res,
                    "speedup_batch64": t_engine / t_batch, "threads": 1}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
    short = {k: ({kk: vv for kk, vv in v.items() if kk != "calibration"} if isinstance(v, dict) else v)
             for k, v in out.items() if k != "by"}
    print(json.dumps(short, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="CombatNetV2 train/evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("paths", nargs="+")
    t.add_argument("--out", default="reports/checkpoints/combatnet_v2_set17.pt")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--dim", type=int, default=96)
    t.add_argument("--self-layers", type=int, default=2)
    t.add_argument("--cross-layers", type=int, default=2)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--aux-w", type=float, default=0.5)
    t.add_argument("--soft", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--max-train", type=int, default=0)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("paths", nargs="+")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--v1", default="reports/checkpoints/combatnet_engine_set17.pt")
    e.add_argument("--speed-n", type=int, default=2000)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    {"train": train, "evaluate": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
