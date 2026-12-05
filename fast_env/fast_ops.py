"""Opérations chaudes réécrites avec index précalculés — MÊMES sorties que les originales.

Chaque fonction ici a une jumelle de référence dans `tft_goat.env` :
  fast_active_traits  <-> env.traits.active_traits
  fast_legal_mask     <-> env.actions.legal_mask
  FastEncoder.encode  <-> env.encoding.Encoder.encode
L'équivalence est vérifiée sur des milliers d'états réels par tests/test_fast_env.py.
Aucune règle de jeu n'est (re)définie ici : seulement des recherches précalculées.
"""

from __future__ import annotations

import numpy as np

from tft_goat.data.gods import SET17_GODS
from tft_goat.data.models import SetContent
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
from tft_goat.env.economy import (
    BENCH_CAP,
    COMPONENTS_PER_ITEM,
    ITEMS_MAX,
    MAX_LEVEL,
    REROLL_COST,
    SHOP_SIZE,
    XP_BUY_COST,
)
from tft_goat.env.actions import legal_mask as _ref_legal_mask
from tft_goat.env.encoding import (
    GOD_FEATS,
    GOD_VOTE_SLOTS,
    MAX_BOARD,
    MAX_OPP,
    UNIT_FEATS,
    Encoder,
)
from tft_goat.env.state import GameState, PlayerState

_BENCH_SLOTS = 9
_GOD_INDEX = {g: i for i, g in enumerate(SET17_GODS)}
_N_GODS = len(_GOD_INDEX)
_TRAIT_CACHE_MAX = 200_000


class ContentIndex:
    """Tables dérivées d'un SetContent immuable, construites une seule fois.

    Remplace les reconstructions par appel du code de référence (`_traits_by_name` refait à
    chaque `active_traits`, `Trait.breakpoints` re-trié à chaque accès, `.get()` pydantic…).
    """

    def __init__(self, set_content: SetContent):
        self.set_content = set_content
        # même sémantique que traits._traits_by_name : en cas de nom dupliqué, le dernier gagne
        by_name = {t.name: t for t in set_content.traits.values()}
        self.trait_bps: dict[str, tuple[int, ...]] = {n: tuple(t.breakpoints) for n, t in by_name.items()}
        self.champ_traits: dict[str, tuple[str, ...]] = {
            api: tuple(c.traits) for api, c in set_content.champions.items()
        }
        self.champ_cost: dict[str, int] = {api: c.cost for api, c in set_content.champions.items()}


def fast_active_traits(board_champions, index: ContentIndex, *, bonus_units: int = 0) -> dict[str, int]:
    """Équivalent exact de `env.traits.active_traits` (champions uniques, paliers triés)."""
    counts: dict[str, int] = {}
    seen: set[str] = set()
    champ_traits = index.champ_traits
    for api in board_champions:
        if api in seen:
            continue
        seen.add(api)
        traits = champ_traits.get(api)
        if traits is None:
            continue
        for name in traits:
            counts[name] = counts.get(name, 0) + 1
    result: dict[str, int] = {}
    trait_bps = index.trait_bps
    for name, count in counts.items():
        bps = trait_bps.get(name)
        if bps is None:
            continue
        n = count + (bonus_units if bps != (1,) else 0)
        tier = 0
        for bp in bps:
            if n >= bp:
                tier += 1
        if tier > 0:
            result[name] = tier
    return result


def fast_legal_mask(state: GameState, player: PlayerState, index: ContentIndex) -> np.ndarray:
    """Équivalent exact de `env.actions.legal_mask` (même dtype bool, mêmes bits)."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[PASS] = True
    if player.passed:
        return mask
    gold = player.gold
    if player.augment_offer:
        mask[PASS] = False
        for i in range(min(N_AUGMENT_CHOICES, len(player.augment_offer))):
            mask[PICK_AUGMENT_START + i] = True
        mask[REROLL_AUGMENT] = gold >= REROLL_COST
        return mask
    if player.god_offer:
        mask[PASS] = False
        for i in range(min(N_GOD_CHOICES, len(player.god_offer))):
            mask[PICK_GOD_START + i] = True
        return mask
    mask[REROLL] = gold >= REROLL_COST
    mask[BUY_XP] = gold >= XP_BUY_COST and player.level < MAX_LEVEL
    n_bench = len(player.bench)
    n_board = len(player.board)
    bench_room = n_bench < BENCH_CAP
    if bench_room:
        remaining = state.pool._remaining
        cost_of = index.champ_cost
        shop = player.shop
        for i in range(SHOP_SIZE):
            champ = shop[i]
            if champ is not None and gold >= cost_of.get(champ, 0) and remaining.get(champ, 0) > 0:
                mask[BUY_SHOP_START + i] = True
    nb = min(n_bench, _BENCH_SLOTS)
    if nb:
        mask[SELL_BENCH_START:SELL_BENCH_START + nb] = True
        if n_board < player.level:  # board_cap == level
            mask[FIELD_BENCH_START:FIELD_BENCH_START + nb] = True
    if bench_room:
        nbo = min(n_board, _BENCH_SLOTS)
        if nbo:
            mask[BENCH_BOARD_START:BENCH_BOARD_START + nbo] = True
    if len(player.components) >= COMPONENTS_PER_ITEM:
        for u in player.board:
            if u.items < ITEMS_MAX:
                # Cas rare : on délègue la décision EQUIP à la règle de référence pour ne
                # jamais diverger si elle évolue (ex. exigence d'une recette valide).
                mask[EQUIP] = bool(_ref_legal_mask(state, player)[EQUIP])
                break
    return mask


class FastEncoder(Encoder):
    """Encoder avec index précalculés + cache du vecteur de traits par composition de board.

    Sorties identiques à `Encoder` (mêmes clés, shapes, dtypes, valeurs). Les tableaux
    renvoyés sont toujours des objets NEUFS (le cache n'expose jamais d'alias mutable).
    """

    def __init__(self, set_content: SetContent):
        super().__init__(set_content)
        self.index = ContentIndex(set_content)
        self._trait_cache: dict[tuple[str, ...], np.ndarray] = {}
        self._others: dict[tuple[str, ...], dict[str, list[str]]] = {}

    def _traits_vec(self, player: PlayerState) -> np.ndarray:
        key = tuple(u.champion_api for u in player.board)
        vec = self._trait_cache.get(key)
        if vec is None:
            vec = np.zeros(self.n_trait, dtype=np.float32)
            trait_index = self.trait_index
            for name, tier in fast_active_traits(key, self.index).items():
                idx = trait_index.get(name)
                if idx is not None:
                    vec[idx] = tier
            if len(self._trait_cache) > _TRAIT_CACHE_MAX:
                self._trait_cache.clear()
            self._trait_cache[key] = vec
        return vec.copy()

    def _units(self, units, n: int) -> np.ndarray:
        arr = np.zeros((n, UNIT_FEATS), dtype=np.float32)
        ci = self.champ_index
        for i, u in enumerate(units[:n]):
            arr[i, 0] = ci.get(u.champion_api, 0)
            arr[i, 1] = u.star
            arr[i, 2] = u.items
        return arr

    def _gods_vec(self, state: GameState, p: PlayerState) -> np.ndarray:
        vec = np.zeros(GOD_FEATS, dtype=np.float32)
        lobby = tuple(state.lobby_gods)
        for god in lobby:
            gi = _GOD_INDEX.get(god)
            if gi is not None:
                vec[gi] = 1.0
        base = _N_GODS
        for i, god in enumerate(p.god_offer_gods[:GOD_VOTE_SLOTS]):
            if god in lobby:
                vec[base + i] = float(lobby.index(god) + 1)
        base += GOD_VOTE_SLOTS
        for god, n in p.god_votes.items():
            gi = _GOD_INDEX.get(god)
            if gi is not None:
                vec[base + gi] = n / 3.0
        base += _N_GODS
        gi = _GOD_INDEX.get(p.aligned_god) if p.aligned_god is not None else None
        if gi is not None:
            vec[base + gi] = 1.0
        vec[-1] = 1.0 if p.god_boon else 0.0
        return vec

    def _other_ids(self, state: GameState, agent: str) -> list[str]:
        key = tuple(state.players.keys())
        per = self._others.get(key)
        if per is None:
            ordered = sorted(key)
            per = self._others[key] = {a: [b for b in ordered if b != a] for a in key}
        return per[agent]

    def own_parts(self, state: GameState, p: PlayerState) -> dict[str, np.ndarray]:
        """Partie de l'observation qui ne dépend QUE du joueur (+ round/lobby)."""
        scalars = np.array(
            [p.gold, p.level, p.xp, p.hp, p.streak, state.round_index, MAX_LEVEL,
             len(p.components), p.augment_power, 1.0 if p.augment_offer else 0.0],
            dtype=np.float32,
        )
        ci = self.champ_index
        shop = np.array([ci.get(c, 0) if c else 0 for c in p.shop], dtype=np.float32)
        return {
            "scalars": scalars,
            "shop": shop,
            "bench": self._units(p.bench, BENCH_CAP),
            "board": self._units(p.board, MAX_BOARD),
            "traits": self._traits_vec(p),
            "gods": self._gods_vec(state, p),
        }

    def opponents_table(self, state: GameState) -> dict[str, tuple[float, float, float]]:
        return {aid: (q.hp, q.level, len(q.board)) for aid, q in state.players.items()}

    def opponents(self, state: GameState, agent: str, table=None) -> np.ndarray:
        if table is None:
            table = self.opponents_table(state)
        opp = np.zeros((MAX_OPP, 3), dtype=np.float32)
        for i, aid in enumerate(self._other_ids(state, agent)[:MAX_OPP]):
            opp[i] = table[aid]
        return opp

    @staticmethod
    def assemble(own: dict[str, np.ndarray], opp: np.ndarray) -> dict[str, np.ndarray]:
        # même ordre de clés que Encoder.encode
        return {
            "scalars": own["scalars"],
            "shop": own["shop"],
            "bench": own["bench"],
            "board": own["board"],
            "traits": own["traits"],
            "opponents": opp,
            "gods": own["gods"],
        }

    def encode(self, state: GameState, agent: str) -> dict[str, np.ndarray]:
        return self.assemble(self.own_parts(state, state.players[agent]), self.opponents(state, agent))

    def legal_mask(self, state: GameState, agent: str) -> np.ndarray:
        return fast_legal_mask(state, state.players[agent], self.index)

    def action_mask(self, state: GameState, agent: str) -> np.ndarray:
        return self.legal_mask(state, agent).astype(np.int8)
