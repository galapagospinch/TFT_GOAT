"""Ligue de self-play (Fictitious Self-Play / PFSP) : pool historique de policies figées.

Le pool historique remplace `collect.FrozenPool` pendant l'entraînement self-play :

- **ancres** (`add(..., anchor=True)`) : checkpoints de départ (ex. la MLP 3.09) — jamais évincées,
  pour que la policy ne « oublie » pas comment battre ses versions passées ;
- **snapshots** périodiques de la policy en apprentissage (tous les `frozen_snapshot_every`
  itérations) ; au-delà de `max_size`, le plus ancien snapshot non-ancre est évincé ;
- **échantillonnage** des sièges `frozen` :
    * `uniform` : Fictitious Self-Play classique (moyenne uniforme des versions passées) ;
    * `pfsp`    : Prioritized FSP (AlphaStar) — poids ∝ (1 − p_win)^power, où p_win est le taux
      de victoire *en duel* du learner contre ce membre (lissé par un a priori 50 %) : on joue
      plus souvent les versions qu'on ne bat pas encore ;
    * `recent_prob` : part des sièges forcés sur le snapshot le plus récent (self-play « pur »).

Une « victoire en duel » = le learner finit mieux classé que le siège frozen dans la même partie
(comparaison par paire, la même définition que l'Elo de `scripts/eval_league.py`).

Le pool garde les mêmes attributs que `FrozenPool` (`policies`, `__len__`, `sample_ids`, `add`) :
`collect.play_games` l'utilise sans modification.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SAMPLING = ("uniform", "pfsp", "recent")


@dataclass
class LeagueEntry:
    name: str
    anchor: bool = False
    added_at: int = 0  # itération d'ajout
    wins: float = 0.0  # duels gagnés par le learner contre ce membre
    games: float = 0.0  # duels joués
    path: str | None = None  # snapshot disque (si save_dir)

    def win_rate(self, prior: float = 2.0) -> float:
        """Taux de victoire du learner contre ce membre, lissé vers 0.5 (`prior` duels fictifs)."""
        return (self.wins + 0.5 * prior) / (self.games + prior)


class LeaguePool:
    def __init__(self, max_size: int = 8, sampling: str = "pfsp", pfsp_power: float = 2.0,
                 recent_prob: float = 0.25, save_dir: str | Path | None = None):
        if sampling not in SAMPLING:
            raise ValueError(f"league.sampling doit être dans {SAMPLING}, pas {sampling!r}")
        if max_size < 1:
            raise ValueError("league : max_size >= 1")
        self.max_size = int(max_size)
        self.sampling = sampling
        self.pfsp_power = float(pfsp_power)
        self.recent_prob = float(recent_prob)
        self.save_dir = Path(save_dir) if save_dir else None
        self.policies: list = []
        self.entries: list[LeagueEntry] = []
        self._latest: int | None = None  # index du dernier snapshot non-ancre

    def __len__(self) -> int:
        return len(self.policies)

    # ------------------------------------------------------------------ membres
    def add(self, policy, name: str, *, anchor: bool = False, iteration: int = 0,
            copy_policy: bool = True, save_fn=None) -> int:
        """Ajoute une policy figée. Renvoie son index. `save_fn(path)` persiste le snapshot."""
        snap = copy.deepcopy(policy) if copy_policy else policy
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        entry = LeagueEntry(name=name, anchor=anchor, added_at=int(iteration))
        if self.save_dir is not None and save_fn is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            entry.path = str(save_fn(self.save_dir / f"{name}.pt"))
        self.policies.append(snap)
        self.entries.append(entry)
        if not anchor:
            self._latest = len(self.policies) - 1
        self._evict()
        return self.index_of(name)

    def _evict(self) -> None:
        while len(self.policies) > self.max_size:
            victims = [i for i, e in enumerate(self.entries) if not e.anchor and i != self._latest]
            if not victims:
                break  # que des ancres (+ le plus récent) : on dépasse plutôt que d'évincer une ancre
            i = victims[0]  # le plus ancien
            self.policies.pop(i)
            self.entries.pop(i)
            if self._latest is not None and self._latest > i:
                self._latest -= 1

    def index_of(self, name: str) -> int:
        for i, e in enumerate(self.entries):
            if e.name == name:
                return i
        raise KeyError(name)

    # ------------------------------------------------------------------ échantillonnage
    def weights(self) -> np.ndarray:
        n = len(self.entries)
        if n == 0:
            return np.zeros(0)
        if self.sampling == "uniform":
            w = np.ones(n)
        elif self.sampling == "recent":
            w = np.zeros(n)
            w[self._latest if self._latest is not None else n - 1] = 1.0
        else:  # pfsp « hard » : (1 - p_win)^power, plancher pour ne jamais exclure un membre
            w = np.array([max(1e-3, 1.0 - e.win_rate()) ** self.pfsp_power for e in self.entries])
        return w / w.sum()

    def sample_ids(self, k: int, rng: np.random.Generator) -> list[int]:
        if not self.policies or k <= 0:
            return []
        w = self.weights()
        out = []
        for _ in range(k):
            if self._latest is not None and rng.random() < self.recent_prob:
                out.append(self._latest)
            else:
                out.append(int(rng.choice(len(w), p=w)))
        return out

    # ------------------------------------------------------------------ résultats
    def record(self, episodes: list[dict]) -> None:
        """Met à jour les duels learner-vs-membre à partir des épisodes de `play_games`."""
        for ep in episodes:
            seats = ep["seats"].values()
            learners = [s["placement"] for s in seats if s["kind"] == "learner"]
            for s in seats:
                if s["kind"] != "frozen":
                    continue
                fid = int(s.get("frozen_id", -1))
                if not 0 <= fid < len(self.entries):
                    continue
                e = self.entries[fid]
                for lp in learners:
                    e.games += 1
                    e.wins += float(lp < s["placement"])

    def summary(self) -> list[dict]:
        w = self.weights()
        return [{**asdict(e), "win_rate": e.win_rate(), "sample_weight": float(w[i])}
                for i, e in enumerate(self.entries)]

    def save_index(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "sampling": self.sampling, "pfsp_power": self.pfsp_power,
            "recent_prob": self.recent_prob, "max_size": self.max_size,
            "members": self.summary()}, indent=2, ensure_ascii=False), encoding="utf-8")
