"""ReplayRecorder — enregistre une partie 8 joueurs complète en JSON (schéma `tft_goat.replay/1`).

Contenu par round : shop de début de round, actions effectives (après coercition, exactement
comme l'env les applique), état de fin de planification (or, niveau, PV, board/banc avec étoiles
et objets, traits actifs, augments), combats (adversaire, vainqueur, dégâts), éliminations.
En fin de partie : placements finaux + distribution des actions par siège.

Branchement (aucun effet sur la simulation — vérifié par tests/test_fast_env.py) :
    rec = ReplayRecorder(env, seed=s, seats={"player_0": "ppo", ...})
    obs, infos = env.reset(seed=s); rec.on_reset()
    while env.agents:
        rec.before_step(acts); env.step(acts); rec.after_step(acts)
    replay = rec.finish()   # dict JSON-sérialisable ; save_replay(replay, "replays/x.json")

Nécessite un `FastTftEnv` (hooks on_pre_combat / on_round_start).
"""

from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tft_goat.env.actions import (
    BENCH_BOARD_START,
    BUY_SHOP_START,
    BUY_XP,
    EQUIP,
    FIELD_BENCH_START,
    N_AUGMENT_CHOICES,
    N_GOD_CHOICES,
    NUM_ACTIONS,
    PASS,
    PICK_AUGMENT_START,
    PICK_GOD_START,
    REROLL,
    REROLL_AUGMENT,
    SELL_BENCH_START,
)
from tft_goat.env.rounds import is_pvp, round_in_stage, stage_of
from tft_goat.env.shop import SHOP_SIZE

SCHEMA = "tft_goat.replay/1"
_SLOTS = 9

ACTION_TYPES = ("PASS", "REROLL", "BUY_XP", "BUY", "SELL", "FIELD", "BENCH", "EQUIP",
                "PICK_AUGMENT", "PICK_GOD", "REROLL_AUGMENT")


def action_type(a: int) -> str:
    if a == PASS:
        return "PASS"
    if a == REROLL:
        return "REROLL"
    if a == BUY_XP:
        return "BUY_XP"
    if BUY_SHOP_START <= a < BUY_SHOP_START + SHOP_SIZE:
        return "BUY"
    if SELL_BENCH_START <= a < SELL_BENCH_START + _SLOTS:
        return "SELL"
    if FIELD_BENCH_START <= a < FIELD_BENCH_START + _SLOTS:
        return "FIELD"
    if BENCH_BOARD_START <= a < BENCH_BOARD_START + _SLOTS:
        return "BENCH"
    if a == EQUIP:
        return "EQUIP"
    if PICK_AUGMENT_START <= a < PICK_AUGMENT_START + N_AUGMENT_CHOICES:
        return "PICK_AUGMENT"
    if PICK_GOD_START <= a < PICK_GOD_START + N_GOD_CHOICES:
        return "PICK_GOD"
    if a == REROLL_AUGMENT:
        return "REROLL_AUGMENT"
    return "UNKNOWN"


class _ResolverProxy:
    """Enveloppe le resolver pour journaliser chaque combat (même rng, même résultat)."""

    def __init__(self, inner, recorder: ReplayRecorder):
        self.inner = inner
        self.recorder = recorder

    def resolve(self, board_a, board_b, set_content, rng, augments_a=(), augments_b=()):
        res = self.inner.resolve(board_a, board_b, set_content, rng, augments_a, augments_b)
        self.recorder._log_fight(board_a, board_b, res)
        return res

    def __getattr__(self, name):
        return getattr(self.inner, name)


class ReplayRecorder:
    def __init__(self, env, seed: int | None = None, seats: dict[str, str] | None = None,
                 meta: dict | None = None):
        if not hasattr(env, "on_pre_combat"):
            raise TypeError("ReplayRecorder exige un FastTftEnv (hooks on_pre_combat/on_round_start)")
        self.env = env
        self.seed = seed
        self.seats = dict(seats or {})
        self.meta = dict(meta or {})
        self.rounds: list[dict] = []
        self._cur: dict | None = None
        self._hp_before: dict[str, int] = {}
        self._action_counts: dict[str, Counter] = {}
        self._orig_resolver = None
        content = env.set_content
        self._names = {api: c.name for api, c in content.champions.items()}
        self._costs = {api: c.cost for api, c in content.champions.items()}
        self._item_names = {api: it.name for api, it in content.items.items()}
        self._aug_names = {api: a.name for api, a in content.augments.items()}
        self._aug_tiers = {api: a.tier for api, a in content.augments.items()}

    # ------------------------------------------------------------------ hooks
    def on_reset(self) -> None:
        env = self.env
        self._orig_resolver = env.resolver
        env.resolver = _ResolverProxy(env.resolver, self)
        env.on_pre_combat = self._pre_combat
        env.on_round_start = self._next_round
        self._action_counts = {a: Counter() for a in env.possible_agents}
        self.rounds = []
        self._round_start()  # le reset a déjà fait start_round(0) avant qu'on soit branché

    def before_step(self, actions: dict[str, int]) -> None:
        env = self.env
        st = env._state
        for a in env.agents:
            p = st.players[a]
            if p.passed:
                continue
            act = self._coerce(actions.get(a, PASS), env.encoder.legal_mask(st, a))
            kind = action_type(act)
            self._action_counts[a][kind] += 1
            if kind == "PASS":
                continue  # PASS = fin de planification : compté, pas listé
            self._cur["players"][a]["actions"].append(self._describe(st, p, act, kind))

    def after_step(self, actions: dict[str, int]) -> None:
        pass  # tout est capturé par les hooks

    def finish(self) -> dict:
        env = self.env
        if self._orig_resolver is not None:
            env.resolver = self._orig_resolver
            self._orig_resolver = None
        env.on_pre_combat = None
        env.on_round_start = None
        st = env._state
        if self._cur is not None and self._cur.get("end") is None:
            self._snapshot_end()
        self._close_round()
        rounds = [r for r in self.rounds if r.get("end")]
        for r in rounds:
            r.pop("closed", None)
            r.pop("end", None)
        final = {a: st.players[a].placement for a in env.possible_agents}
        return {
            "schema": SCHEMA,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "seed": self.seed,
            "patch": env.set_content.patch,
            "resolver": type(self._unwrap(env.resolver)).__name__,
            "players": list(env.possible_agents),
            "seats": {a: self.seats.get(a, "unknown") for a in env.possible_agents},
            "lobby_gods": list(st.lobby_gods),
            "meta": self.meta,
            "n_rounds": len(rounds),
            "rounds": rounds,
            "final": {"placements": final, "last_round": st.round_index},
            "action_counts": {a: dict(c) for a, c in self._action_counts.items()},
            # tables de référence (le viewer résout apiName -> nom/coût/traits/paliers)
            "champions": {api: {"name": c.name, "cost": c.cost, "traits": list(c.traits)}
                          for api, c in env.set_content.champions.items()},
            "traits": {n: list(bps) for n, bps in env.encoder.index.trait_bps.items()},
            "action_types": list(ACTION_TYPES),
        }

    # ------------------------------------------------------------------ interne
    @staticmethod
    def _unwrap(r):
        return r.inner if isinstance(r, _ResolverProxy) else r

    @staticmethod
    def _coerce(act, mask: np.ndarray) -> int:
        # même règle que TftEnv.step
        try:
            act = int(act)
        except (TypeError, ValueError):
            act = PASS
        if act < 0 or act >= NUM_ACTIONS or not mask[act]:
            act = PASS if mask[PASS] else int(np.flatnonzero(mask)[0])
        return act

    def _describe(self, st, p, act: int, kind: str) -> dict:
        d: dict = {"type": kind}
        if kind == "BUY":
            api = p.shop[act - BUY_SHOP_START]
            d.update(slot=act - BUY_SHOP_START, champion=api, name=self._names.get(api, api),
                     cost=self._costs.get(api, 0))
        elif kind == "SELL":
            idx = act - SELL_BENCH_START
            if idx < len(p.bench):
                u = p.bench[idx]
                d.update(champion=u.champion_api, name=self._names.get(u.champion_api, u.champion_api),
                         star=u.star)
        elif kind == "FIELD":
            idx = act - FIELD_BENCH_START
            if idx < len(p.bench):
                d.update(champion=p.bench[idx].champion_api,
                         name=self._names.get(p.bench[idx].champion_api, ""))
        elif kind == "BENCH":
            idx = act - BENCH_BOARD_START
            if idx < len(p.board):
                d.update(champion=p.board[idx].champion_api,
                         name=self._names.get(p.board[idx].champion_api, ""))
        elif kind == "PICK_AUGMENT":
            idx = act - PICK_AUGMENT_START
            if idx < len(p.augment_offer):
                api = p.augment_offer[idx]
                d.update(augment=api, name=self._aug_names.get(api, api), tier=self._aug_tiers.get(api))
        elif kind == "PICK_GOD":
            idx = act - PICK_GOD_START
            if idx < len(p.god_offer):
                d.update(champion=p.god_offer[idx], name=self._names.get(p.god_offer[idx], ""),
                         god=p.god_offer_gods[idx] if idx < len(p.god_offer_gods) else None)
        d["gold"] = p.gold
        return d

    def _unit(self, u) -> dict:
        return {
            "champion": u.champion_api,
            "star": u.star,
            "items": [self._item_names.get(i, i) for i in u.item_apis] or ([None] * u.items if u.items else []),
        }

    def _round_start(self) -> None:
        st = self.env._state
        r = st.round_index
        self._cur = {
            "round_index": r,
            "stage": f"{stage_of(r)}-{round_in_stage(r)}",
            "pvp": bool(is_pvp(r)),
            "players": {},
            "fights": [],
            "eliminated": [],
            "end": None,
        }
        for a, p in st.players.items():
            if not p.alive:
                continue
            self._cur["players"][a] = {
                "start": {
                    "gold": p.gold, "level": p.level, "xp": p.xp, "hp": p.hp, "streak": p.streak,
                    "shop": list(p.shop),  # apiNames (None = slot vide) ; noms/coûts dans `champions`
                    "augment_offer": [{"augment": x, "name": self._aug_names.get(x, x),
                                       "tier": self._aug_tiers.get(x)} for x in p.augment_offer],
                },
                "actions": [],
            }
        self.rounds.append(self._cur)

    def _snapshot_end(self) -> None:
        from fast_env.fast_ops import fast_active_traits

        st = self.env._state
        idx = self.env.encoder.index
        for a, p in st.players.items():
            if a not in self._cur["players"]:
                continue
            self._cur["players"][a]["end"] = {
                "gold": p.gold, "level": p.level, "xp": p.xp, "hp": p.hp, "streak": p.streak,
                "alive": p.alive,
                "board": [self._unit(u) for u in p.board],
                "bench": [self._unit(u) for u in p.bench],
                "traits": fast_active_traits([u.champion_api for u in p.board], idx),
                "augments": [{"augment": x, "name": self._aug_names.get(x, x), "tier": self._aug_tiers.get(x)}
                             for x in p.chosen_augments],
                "components": len(p.components),
                "god_votes": dict(p.god_votes),
                "aligned_god": p.aligned_god,
            }
            self._hp_before[a] = p.hp
        self._cur["end"] = True

    def _pre_combat(self) -> None:
        # PV après combat / éliminations : relevés au début du round suivant (start_round ne
        # touche pas aux PV) ou dans finish() pour le dernier round.
        self._snapshot_end()

    def _next_round(self) -> None:
        self._close_round()
        self._round_start()

    def _log_fight(self, board_a, board_b, res) -> None:
        st = self.env._state
        def owner(board):
            for a, p in st.players.items():
                if p.board is board:
                    return a
            return None
        a, b = owner(board_a), owner(board_b)
        already = {x for f in self._cur["fights"] for x in (f["a"], f["b"])}
        self._cur["fights"].append({
            "a": a, "b": b,
            "ghost": b in already,  # combat « fantôme » (joueur impair) : seul `a` prend des dégâts
            "winner": a if res.winner == 0 else b,
            "survivors": int(res.survivors),
        })

    def _close_round(self) -> None:
        """Dégâts subis + éliminés du round qui vient de se résoudre."""
        cur = self._cur
        if cur is None or cur.get("end") is None or cur.get("closed"):
            return
        st = self.env._state
        for a, rec in cur["players"].items():
            end = rec["end"]
            p = st.players[a]
            end["hp_after"] = p.hp
            end["damage_taken"] = max(0, self._hp_before.get(a, p.hp) - p.hp)
            if not p.alive and p.placement > 0 and end["alive"]:
                cur["eliminated"].append({"player": a, "placement": p.placement})
        cur["closed"] = True


class EpisodeRecorderFactory:
    """Factory picklable pour `run_episodes_parallel(recorder_factory=...)`."""

    def __init__(self, seats: dict[str, str] | None = None, meta: dict | None = None):
        self.seats = seats
        self.meta = meta

    def __call__(self, env, seed):
        return ReplayRecorder(env, seed=seed, seats=self.seats, meta=self.meta)


def save_replay(replay: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(replay, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path
