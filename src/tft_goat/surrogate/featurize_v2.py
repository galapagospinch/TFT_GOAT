"""Featurisation par unité pour CombatNetV2 (encodeur d'ensemble + cross-attention).

Contrairement à `featurize.py` (embedding moyen + nombre d'objets), chaque unité devient un
« token » complet :
  - identité du champion, étoiles, identité RÉELLE des objets (jusqu'à 3) + compteur d'objets env (bonus génériques moteur) ;
  - stats de base réelles (CDragon) mises à l'échelle des étoiles (même règle que le moteur,
    `engine.config.STAR_SCALE`) : PV, AD, armure, RM, vitesse d'attaque, portée, mana ;
  - ses traits et le palier ACTIF de chacun sur ce board (la synergie vue par l'unité).
Au niveau du board : vecteur de paliers de traits, augments (identités), nombre d'unités.

Les vocabulaires (champions, objets, augments, traits) sont construits depuis le contenu et
sauvegardés dans le checkpoint (`Vocab.to_dict`) : un checkpoint reste lisible même si l'ordre
des clés change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data.models import SetContent
from ..engine.config import STAR_SCALE
from ..env.state import BoardUnit
from ..env.traits import active_traits

# God Boon « +1 à tous les traits non uniques » (même constante que le moteur)
LARGE_QUEST_API = "TFT17_Augment_AurelionSolGodAugment_LargeQuest"

MAX_UNITS = 12  # board max réaliste (niveau 10 + bonus) ; au-delà on tronque
MAX_ITEMS = 3
MAX_UNIT_TRAITS = 3  # 0..3 traits par champion dans la data Set 17
MAX_AUGS = 4
N_NUM = 10  # nb de features numériques par unité


@dataclass
class Vocab:
    champs: list[str]
    items: list[str]
    augments: list[str]
    traits: list[str]  # noms de traits (clé utilisée par active_traits)

    @classmethod
    def from_content(cls, content: SetContent) -> "Vocab":
        return cls(
            champs=sorted(content.champions),
            items=sorted(content.items),
            augments=sorted(content.augments),
            traits=sorted({t.name for t in content.traits.values()}),
        )

    def to_dict(self) -> dict:
        return {"champs": self.champs, "items": self.items, "augments": self.augments,
                "traits": self.traits}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(**d)

    def sizes(self) -> dict[str, int]:
        return {"n_champ": len(self.champs), "n_item": len(self.items),
                "n_aug": len(self.augments), "n_trait": len(self.traits)}


class BoardFeaturizer:
    """Board (liste de BoardUnit) -> tableaux numpy de taille fixe (index 0 = padding)."""

    def __init__(self, content: SetContent, vocab: Vocab | None = None):
        self.content = content
        self.vocab = vocab or Vocab.from_content(content)
        self.champ_ix = {a: i + 1 for i, a in enumerate(self.vocab.champs)}
        self.item_ix = {a: i + 1 for i, a in enumerate(self.vocab.items)}
        self.aug_ix = {a: i + 1 for i, a in enumerate(self.vocab.augments)}
        self.trait_ix = {n: i + 1 for i, n in enumerate(self.vocab.traits)}
        # stats statiques par (champion, étoile) — calculées une fois
        self._num: dict[tuple[str, int], np.ndarray] = {}

    def _unit_num(self, api: str, star: int) -> np.ndarray:
        key = (api, star)
        v = self._num.get(key)
        if v is None:
            ch = self.content.champions.get(api)
            st = ch.stats if ch else None
            sc = STAR_SCALE.get(star, 1.0)
            if st is None:
                v = np.zeros(N_NUM, dtype=np.float32)
            else:
                mana = st.mana if st.mana else 0.0
                v = np.array([
                    (ch.cost if ch else 0) / 5.0, star / 3.0,
                    st.hp * sc / 2000.0, st.damage * sc / 150.0,
                    st.armor / 100.0, st.magic_resist / 100.0, st.attack_speed,
                    (st.attack_range or 1.0) / 4.0, mana / 100.0,
                    (st.initial_mana or 0.0) / 100.0,
                ], dtype=np.float32)
            self._num[key] = v
        return v

    def encode(self, board: list[BoardUnit], augments: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
        U = MAX_UNITS
        champ = np.zeros(U, np.int64)
        star = np.zeros(U, np.int64)
        items = np.zeros((U, MAX_ITEMS), np.int64)
        generic = np.zeros(U, np.float32)
        num = np.zeros((U, N_NUM), np.float32)
        utrait = np.zeros((U, MAX_UNIT_TRAITS), np.int64)
        utier = np.zeros((U, MAX_UNIT_TRAITS), np.float32)
        mask = np.zeros(U, bool)
        board = board[:U]
        active = active_traits([u.champion_api for u in board], self.content,
                               bonus_units=int(LARGE_QUEST_API in augments))
        for i, u in enumerate(board):
            mask[i] = True
            champ[i] = self.champ_ix.get(u.champion_api, 0)
            star[i] = min(max(int(u.star), 1), 3)
            apis = tuple(getattr(u, "item_apis", ()) or ())[:MAX_ITEMS]
            for j, a in enumerate(apis):
                items[i, j] = self.item_ix.get(a, 0)
            # compteur env : le moteur applique AUSSI `items` bonus génériques (engine/unit.py)
            generic[i] = int(getattr(u, "items", 0))
            num[i] = self._unit_num(u.champion_api, star[i])
            ch = self.content.champions.get(u.champion_api)
            for j, t in enumerate((ch.traits if ch else ())[:MAX_UNIT_TRAITS]):
                utrait[i, j] = self.trait_ix.get(t, 0)
                utier[i, j] = active.get(t, 0)
        tvec = np.zeros(len(self.vocab.traits), np.float32)
        for name, tier in active.items():
            k = self.trait_ix.get(name)
            if k:
                tvec[k - 1] = tier
        aug = np.zeros(MAX_AUGS, np.int64)
        for j, a in enumerate(augments[:MAX_AUGS]):
            aug[j] = self.aug_ix.get(a, 0)
        return {"champ": champ, "star": star, "items": items, "generic": generic, "num": num,
                "utrait": utrait, "utier": utier, "mask": mask, "tvec": tvec, "aug": aug,
                "n_units": np.float32(len(board))}

    def batch(self, boards, augments=None, device: str = "cpu") -> dict[str, torch.Tensor]:
        augments = augments or [()] * len(boards)
        feats = [self.encode(b, a) for b, a in zip(boards, augments)]
        return stack(feats, device)


def stack(feats: list[dict[str, np.ndarray]], device: str = "cpu") -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.stack([f[k] for f in feats]), device=device) for k in feats[0]}
