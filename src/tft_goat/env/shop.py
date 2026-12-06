"""Pool de champions partage + tirage du shop.

Le pool est partage entre les 8 joueurs : acheter une copie la retire du pool (plus rare
pour les autres), la revendre la rend. Roller le shop ne consomme PAS le pool (les unites
affichees ne sont retirees qu'a l'achat).
"""

from __future__ import annotations

import numpy as np

from ..data.models import SetContent
from ..data.odds import pool_size, roll_odds
from .economy import SHOP_SIZE

COSTS = (1, 2, 3, 4, 5)


def _is_non_shop_unit(champ) -> bool:
    """Unités TFT<set>_ présentes dans setData mais jamais vendues en boutique.

    Constaté sur le snapshot CDragon `/latest/` du 2026-12-06 (patch postérieur à 17.4) :
    - `TFT17_PrimordianTracker` : cost=1, aucun trait, 0 PV (compteur technique du trait) ;
    - `TFT17_MissFortune_TraitClone` : cost=3, copie de Miss Fortune portant le trait choisi
      (la MF achetable est `TFT17_MissFortune`, trait « Choose Trait »).
    Sans ce filtre le pool passait à 16 (1-cost) / 14 (3-cost) au lieu du roster jouable
    15/13/13/14/10 (skill tft-knowledge, references/set17-space-gods.md).
    """
    if champ.stats.hp <= 0 and not champ.traits:
        return True
    return champ.api_name.endswith("_TraitClone")


class Pool:
    """Compteur de copies restantes par champion, indexe par cout."""

    def __init__(self, set_content: SetContent):
        self._remaining: dict[str, int] = {}
        self._by_cost: dict[int, list[str]] = {c: [] for c in COSTS}
        # Seules les unités jouables du set (préfixe TFT<set>_) entrent dans le pool achetable.
        # Les unités PvE/evergreen (TFT_BlueGolem, TFT9_SLIME_Crab, TFT_TrainingDummy...) ont
        # cost=1 dans setData mais NE sont PAS vendues en boutique → exclues (sinon pool 1-cost
        # pollué à 18 au lieu de 15 + un Training Dummy pouvait apparaître dans le shop).
        playable_prefix = f"TFT{set_content.set_number}_"
        champs = list(set_content.champions.values())
        # Filtre appliqué seulement si le préfixe du set existe (contenu réel) ; sinon (contenu
        # synthétique de test, set_number=0) on garde tout — pas de pollution PvE à filtrer.
        apply_filter = any(c.api_name.startswith(playable_prefix) for c in champs)
        for champ in champs:
            if champ.cost not in self._by_cost:
                continue  # ignore les unites hors 1..5 (invocations, etc.)
            if apply_filter and not champ.api_name.startswith(playable_prefix):
                continue  # unité PvE/evergreen, pas dans le pool de boutique
            if apply_filter and _is_non_shop_unit(champ):
                continue  # objet technique du set (tracker, clone de trait), jamais en boutique
            self._remaining[champ.api_name] = pool_size(champ.cost)
            self._by_cost[champ.cost].append(champ.api_name)

    def remaining(self, champion: str) -> int:
        return self._remaining.get(champion, 0)

    def champions_of_cost(self, cost: int) -> list[str]:
        return self._by_cost.get(cost, [])

    def take(self, champion: str) -> bool:
        """Retire une copie (achat). False si indisponible."""
        if self._remaining.get(champion, 0) <= 0:
            return False
        self._remaining[champion] -= 1
        return True

    def give_back(self, champion: str, copies: int = 1) -> None:
        """Rend des copies au pool (vente)."""
        if champion in self._remaining:
            self._remaining[champion] += copies

    def total_remaining(self) -> int:
        return sum(self._remaining.values())


# --- tirage pondere : chemin rapide, BIT-EXACT vs Generator.choice(a, p=...) ---------------
# `Generator.choice(a, p=p)` (taille None) fait exactement : cdf = p.cumsum(); cdf /= cdf[-1];
# u = rng.random(); idx = cdf.searchsorted(u, side="right"). On reproduit ces operations a
# l'identique (memes flottants, MEME consommation du flux RNG) sans le cout de validation /
# conversion de `choice` (~10 us par appel, 1er poste du shop au profilage, cf.
# docs/PERF_PROFILE.md). Pinne par tests/test_fast_env.py::test_roll_shop_bit_exact.
_COST_CDF_CACHE: dict[int, tuple[tuple[int, ...], np.ndarray]] = {}


def _cost_cdf(level: int) -> tuple[tuple[int, ...], np.ndarray]:
    cached = _COST_CDF_CACHE.get(level)
    if cached is None:
        odds = roll_odds(level)
        costs = tuple(odds.keys())
        cdf = np.array([odds[c] for c in costs], dtype=float).cumsum()
        cdf /= cdf[-1]
        cached = _COST_CDF_CACHE[level] = (costs, cdf)
    return cached


def _pick_cost(level: int, rng: np.random.Generator) -> int:
    costs, cdf = _cost_cdf(level)
    return int(costs[int(cdf.searchsorted(rng.random(), side="right"))])


def roll_shop(level: int, pool: Pool, rng: np.random.Generator) -> list[str | None]:
    """Tire SHOP_SIZE slots ponderes par les copies restantes (sans consommer le pool)."""
    slots: list[str | None] = []
    remaining = pool._remaining
    for _ in range(SHOP_SIZE):
        cost = _pick_cost(level, rng)
        champs = [c for c in pool.champions_of_cost(cost) if remaining.get(c, 0) > 0]
        if not champs:
            slots.append(None)
            continue
        weights = np.array([remaining[c] for c in champs], dtype=float)
        weights /= weights.sum()
        cdf = weights.cumsum()
        cdf /= cdf[-1]
        slots.append(champs[int(cdf.searchsorted(rng.random(), side="right"))])
    return slots
