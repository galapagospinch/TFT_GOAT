"""CombatNetV2 : dataset moteur tick à grande échelle + entraînement + évaluation.

Sous-commandes :
  record   — joue des parties réelles (Set 17, contenu réel) où CHAQUE combat est résolu par le
             moteur tick-by-tick, et journalise les deux boards (champion, étoiles, objets réels),
             augments, round/niveau, vainqueur, survivants des deux côtés, fraction de PV restants,
             durée. Lobbies mixtes : 8 bots scriptés, 1 policy apprise + 7 bots, 4 + 4.
  relabel  — rejoue K fois chaque combat enregistré avec d'autres graines -> P(A gagne) « douce »
             (label moins bruité ; permet aussi d'estimer le plafond de Bayes du moteur).
  train    — entraîne CombatNetV2 (encodeur d'ensemble + cross-attention, cf. surrogate/net_v2.py).
  evaluate — accuracy, Brier, calibration, accord vs plafond moteur, vitesse vs moteur.

Usage typique (4 vCPU) :
  python -m scripts.combatnet_v2 record --games 300 --mode scripted --seed 7000000 --out runs/cnv2/rec_s0.pkl
  python -m scripts.combatnet_v2 relabel runs/cnv2/rec_s0.pkl --k 4
  python -m scripts.combatnet_v2 train 'runs/cnv2/rec_*.pkl' --out reports/checkpoints/combatnet_v2_set17.pt
  python -m scripts.combatnet_v2 evaluate 'runs/cnv2/rec_*.pkl' --checkpoint reports/checkpoints/combatnet_v2_set17.pt
"""

from __future__ import annotations

import argparse
import glob
import pickle
import time
from pathlib import Path

import numpy as np

from tft_goat.env.combat import CombatResult


def _freeze(board) -> tuple:
    return tuple((u.champion_api, int(u.star), int(getattr(u, "items", 0)),
                  tuple(getattr(u, "item_apis", ()) or ())) for u in board)


class DetailRecorder:
    """Resolver moteur qui journalise chaque combat avec ses labels riches."""

    def __init__(self, runner, sink: list):
        self.runner = runner
        self.sink = sink

    def _owner(self, board):
        for s, p in self.runner.env._state.players.items():
            if p.board is board:
                return s
        return None

    def resolve(self, board_a, board_b, set_content, rng, augments_a=(), augments_b=()):
        from tft_goat.engine.simulate import run_combat

        d: dict = {}
        res: CombatResult = run_combat(board_a, board_b, set_content, rng, augments_a, augments_b,
                                       details=d)
        st = self.runner.env._state
        sa, sb = self._owner(board_a), self._owner(board_b)
        self.sink.append({
            "seed": self.runner._seed, "round": int(st.round_index),
            "kind_a": self.runner.kinds.get(sa), "kind_b": self.runner.kinds.get(sb),
            "level_a": int(st.players[sa].level) if sa else None,
            "level_b": int(st.players[sb].level) if sb else None,
            "a": _freeze(board_a), "b": _freeze(board_b),
            "aug_a": tuple(augments_a), "aug_b": tuple(augments_b),
            "engine_winner": int(res.winner), "survivors": int(res.survivors), **d,
        })
        return res


# --------------------------------------------------------------------------- record
def record(args) -> None:
    import torch

    from tft_goat.agent.collect import play_games
    from tft_goat.agent.reward import RewardConfig
    from tft_goat.agent.runner import EnvSpec, LobbySpec
    from tft_goat.agent.vec import InProcessVecRunner

    torch.set_num_threads(1)
    spec = EnvSpec(content="real", resolver="engine", fast=True)
    vec = InProcessVecRunner(min(args.num_envs, args.games), spec, RewardConfig(), track_stats=True)
    sink: list = []
    for r in vec.runners:
        r.env.resolver = DetailRecorder(r, sink)
    if args.mode == "scripted":
        policy, lobby = None, LobbySpec(learner=0, scripted=8)
    else:
        from tft_goat.agent.checkpoint import load_policy

        policy, _ = load_policy(args.checkpoint, "cpu")
        lobby = (LobbySpec(learner=1, scripted=7) if args.mode == "hero"
                 else LobbySpec(learner=4, scripted=4))
    t = time.time()
    _, stats = play_games(vec, policy, args.games, lambda _i: lobby, device="cpu", seed=args.seed,
                          record=False, deterministic=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump({"checkpoint": None if args.mode == "scripted" else args.checkpoint,
                     "mode": args.mode, "combats": sink}, f)
    print(f"{stats.n_games} parties, {len(sink)} combats en {time.time() - t:.0f}s -> {out}", flush=True)


# --------------------------------------------------------------------------- relabel
def _relabel_chunk(payload):
    from tft_goat.data.content import load_set
    from tft_goat.engine.simulate import run_combat
    from tft_goat.env.state import BoardUnit

    combats, k, seed = payload
    content = load_set()
    rng = np.random.default_rng(seed)
    out = []
    for c in combats:
        a = [BoardUnit(ch, s, on_board=True, items=i, item_apis=ia) for ch, s, i, ia in c["a"]]
        b = [BoardUnit(ch, s, on_board=True, items=i, item_apis=ia) for ch, s, i, ia in c["b"]]
        wins = 0
        for _ in range(k):
            wins += run_combat(a, b, content, rng, c["aug_a"], c["aug_b"]).winner == 0
        out.append(wins)
    return out


def relabel(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    for path in sorted(p for pat in args.paths for p in glob.glob(pat)):
        d = pickle.loads(Path(path).read_bytes())
        cs = d["combats"]
        if all(f"relabel_k{args.k}" in c for c in cs):
            print(f"{path} : déjà relabellisé", flush=True)
            continue
        t = time.time()
        idx = [i for i, c in enumerate(cs) if c["a"] and c["b"]]
        chunks = [idx[i:i + 2000] for i in range(0, len(idx), 2000)]
        with ProcessPoolExecutor(args.workers) as ex:
            res = ex.map(_relabel_chunk, [([cs[i] for i in ch], args.k, hash((path, j)) % 2**31)
                                          for j, ch in enumerate(chunks)])
            for ch, wins in zip(chunks, res):
                for i, w in zip(ch, wins):
                    cs[i][f"relabel_k{args.k}"] = int(w)
        Path(path).write_bytes(pickle.dumps(d))
        print(f"{path} : {len(idx)} combats x{args.k} en {time.time() - t:.0f}s", flush=True)


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ("train", "evaluate"):
        from tft_goat.surrogate import train_v2

        return train_v2.main(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--mode", choices=["scripted", "hero", "quad"], default="scripted")
    r.add_argument("--checkpoint", default=None)
    r.add_argument("--games", type=int, default=100)
    r.add_argument("--num-envs", type=int, default=8)
    r.add_argument("--seed", type=int, default=7_000_000)
    r.add_argument("--out", required=True)
    rl = sub.add_parser("relabel")
    rl.add_argument("paths", nargs="+")
    rl.add_argument("--k", type=int, default=4)
    rl.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"record": record, "relabel": relabel}[args.cmd](args)


if __name__ == "__main__":
    main()
