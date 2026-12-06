"""Reward shaping (récompenses denses) optionnelle, calculée HORS de l'env.

`TftEnv` reste inchangé : sa seule récompense est le placement terminal (+1 .. -1). Le
collecteur PPO ajoute ici des termes denses calculés à partir de *snapshots* du joueur avant
et après chaque step. Chaque terme est désactivable (poids 0) et configuré dans
`configs/ppo_train.yaml` (section `reward`).

Termes (tous des choix de *design RL*, pas des chiffres de jeu — aucune donnée TFT inventée) :
- placement        : multiplicateur du reward terminal de l'env (placement_reward).
- round_survival   : bonus à chaque round traversé vivant (survie longue = meilleur placement).
- hp_loss          : pénalité proportionnelle aux PV perdus (/100).
- interest         : bonus proportionnel aux intérêts touchés au début du round (0..5)/5
                     -> incite à banquer (règle d'intérêt réelle : economy.interest).
- synergy          : différence de potentiel Σ paliers de traits actifs sur le board.
- star_up          : différence de potentiel des améliorations (2★ = 1, 3★ = 4).
- board_fill       : pénalité, à chaque combat PvP, des slots de board laissés vides (/cap).
- excess_gold      : pénalité de l'or banqué AU-DELÀ du plafond d'intérêt (50 = MAX_INTEREST×10),
                     par round : cet or ne rapporte plus rien (ajouté après le run v1, où la policy
                     thésaurisait 110–170 or au lieu de monter de niveau).

Les termes « delta » (synergy, star_up) sont des différences de potentiel : un aller-retour
(poser puis retirer une unité) rapporte exactement 0, donc pas de farming possible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from ..env.economy import MAX_INTEREST, interest
from ..env.rounds import is_pvp
from ..env.state import GameState, PlayerState
from ..env.traits import active_traits

_STAR_POTENTIAL = {1: 0.0, 2: 1.0, 3: 4.0}

COMPONENTS = ("placement", "round_survival", "hp_loss", "interest", "synergy", "star_up", "board_fill",
              "excess_gold")
INTEREST_CAP_GOLD = MAX_INTEREST * 10  # au-delà, l'or banqué ne rapporte plus d'intérêt


@dataclass(frozen=True)
class RewardConfig:
    placement: float = 1.0
    round_survival: float = 0.0
    hp_loss: float = 0.0
    interest: float = 0.0
    synergy: float = 0.0
    star_up: float = 0.0
    board_fill: float = 0.0
    excess_gold: float = 0.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "RewardConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"termes de reward inconnus : {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in d.items()})

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @property
    def is_sparse(self) -> bool:
        return all(getattr(self, k) == 0.0 for k in COMPONENTS if k != "placement")


@dataclass(frozen=True)
class PlayerSnapshot:
    """Résumé bon marché d'un joueur, pris avant/après un step."""

    round_index: int
    hp: int
    gold: int
    alive: bool
    trait_score: float
    star_score: float
    board_size: int
    board_cap: int


def snapshot(state: GameState, player: PlayerState, *, need_traits: bool = True) -> PlayerSnapshot:
    trait_score = 0.0
    if need_traits:
        trait_score = float(sum(active_traits(player.board_champions, state.set_content).values()))
    star_score = float(sum(_STAR_POTENTIAL.get(u.star, 0.0) for u in player.all_units()))
    return PlayerSnapshot(
        round_index=state.round_index,
        hp=player.hp,
        gold=player.gold,
        alive=player.alive,
        trait_score=trait_score,
        star_score=star_score,
        board_size=len(player.board),
        board_cap=player.board_cap,
    )


def shaped_terms(cfg: RewardConfig, before: PlayerSnapshot, after: PlayerSnapshot) -> dict[str, float]:
    """Termes denses (déjà pondérés) entre deux snapshots du même joueur. Hors placement."""
    out: dict[str, float] = {}
    round_advanced = after.round_index > before.round_index or (
        not after.alive and before.alive
    )
    if cfg.hp_loss:
        lost = max(0, before.hp - max(after.hp, 0))
        if lost:
            out["hp_loss"] = -cfg.hp_loss * lost / 100.0
    if round_advanced:
        if cfg.round_survival and after.alive:
            out["round_survival"] = cfg.round_survival
        if cfg.interest and after.alive:
            # intérêts versés au start_round sur l'or banqué en fin de planification
            out["interest"] = cfg.interest * interest(before.gold) / 5.0
        if cfg.board_fill and is_pvp(before.round_index) and before.board_cap > 0:
            empty = max(0, before.board_cap - before.board_size)
            if empty:
                out["board_fill"] = -cfg.board_fill * empty / before.board_cap
        if cfg.excess_gold and after.alive and before.gold > INTEREST_CAP_GOLD:
            out["excess_gold"] = -cfg.excess_gold * (before.gold - INTEREST_CAP_GOLD) / INTEREST_CAP_GOLD
    if cfg.synergy and after.alive:
        d = after.trait_score - before.trait_score
        if d:
            out["synergy"] = cfg.synergy * d
    if cfg.star_up and after.alive:
        d = after.star_score - before.star_score
        if d:
            out["star_up"] = cfg.star_up * d
    return out
