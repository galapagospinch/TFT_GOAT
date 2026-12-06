"""Évaluation croisée de ligue : lobbies mixtes de 8, round robin 4v4, Elo (Bradley–Terry).

Chaque modèle évalué est soit une policy (checkpoint, siège `frozen` d'un pool d'éval), soit le
bot scripté (siège `scripted`). Une partie de 8 est décomposée en **duels par paire** : pour deux
sièges de modèles différents, celui qui finit mieux classé gagne le duel (pas d'égalité en TFT).
Les duels entre deux sièges du même modèle sont ignorés.

Elo : ajustement Bradley–Terry au maximum de vraisemblance sur tous les duels (algorithme MM de
Hunter 2004), converti en échelle Elo (400·log10), ancré `anchor = 1000`. Contrairement à un Elo
séquentiel, le résultat ne dépend pas de l'ordre des parties. IC 95 % par bootstrap sur les
parties.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ..env.tft_env import N_PLAYERS
from .runner import LobbySpec

SCRIPTED = "scripted"


def seat_labels(ep: dict, policy_labels: list[str]) -> list[tuple[str, int]]:
    """[(label du modèle, placement)] pour les 8 sièges d'un épisode de `play_games`."""
    out = []
    for info in ep["seats"].values():
        if info["kind"] == "scripted":
            out.append((SCRIPTED, int(info["placement"])))
        elif info["kind"] == "frozen":
            out.append((policy_labels[int(info["frozen_id"])], int(info["placement"])))
        else:
            out.append((info["kind"], int(info["placement"])))
    return out


def lobby_for(counts: dict[str, int], policy_labels: list[str]) -> tuple[LobbySpec, list[int]]:
    """Lobby + ids frozen pour `counts` = {label: nb de sièges} (somme 8)."""
    if sum(counts.values()) != N_PLAYERS:
        raise ValueError(f"un lobby d'éval doit compter {N_PLAYERS} sièges : {counts}")
    fids: list[int] = []
    for label, n in counts.items():
        if label != SCRIPTED:
            fids += [policy_labels.index(label)] * n
    return LobbySpec(learner=0, frozen=len(fids), scripted=counts.get(SCRIPTED, 0)), fids


def mixed_counts(labels: list[str]) -> dict[str, int]:
    if N_PLAYERS % len(labels):
        raise ValueError(f"{len(labels)} modèles ne divisent pas un lobby de {N_PLAYERS}")
    return {lb: N_PLAYERS // len(labels) for lb in labels}


def mixed_rotations(labels: list[str]) -> list[dict[str, int]]:
    """Lobbies mixtes de 8 quand le nombre de modèles ne divise pas 8.

    Chaque modèle reçoit `8 // n` sièges, et les `8 % n` sièges restants tournent : la rotation k
    donne un siège de plus aux modèles k, k+1, … (cyclique). Sur les n rotations, chaque modèle
    occupe exactement le même nombre de sièges (équité). Si n divise 8 : une seule rotation
    (= `mixed_counts`).
    """
    n = len(labels)
    if not 1 <= n <= N_PLAYERS:
        raise ValueError(f"{n} modèles pour un lobby de {N_PLAYERS}")
    base, rem = divmod(N_PLAYERS, n)
    if rem == 0:
        return [mixed_counts(labels)]
    rots = []
    for k in range(n):
        c = {lb: base for lb in labels}
        for j in range(rem):
            c[labels[(k + j) % n]] += 1
        rots.append(c)
    return rots


def round_robin_pairs(labels: list[str]) -> list[tuple[str, str]]:
    return list(combinations(labels, 2))


# --------------------------------------------------------------------------- statistiques
def placement_stats(games: list[list[tuple[str, int]]], labels: list[str]) -> dict[str, dict]:
    per: dict[str, list[int]] = {lb: [] for lb in labels}
    for g in games:
        for lb, pl in g:
            per.setdefault(lb, []).append(pl)
    out = {}
    for lb, v in per.items():
        if not v:
            continue
        a = np.array(v)
        out[lb] = {
            "n": int(a.size),
            "mean_placement": float(a.mean()),
            "se": float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else float("nan"),
            "top4_rate": float((a <= 4).mean()),
            "win_rate": float((a == 1).mean()),
            "placement_hist": {str(k): int((a == k).sum()) for k in range(1, 9)},
        }
    return out


def pairwise_wins(games: list[list[tuple[str, int]]], labels: list[str]) -> np.ndarray:
    """W[i, j] = nb de duels où le modèle i finit devant le modèle j."""
    idx = {lb: i for i, lb in enumerate(labels)}
    W = np.zeros((len(labels), len(labels)))
    for g in games:
        for (la, pa), (lb, pb) in combinations(g, 2):
            if la == lb:
                continue
            if pa < pb:
                W[idx[la], idx[lb]] += 1
            else:
                W[idx[lb], idx[la]] += 1
    return W


def bradley_terry(W: np.ndarray, iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """Forces BT (MM de Hunter) ; renvoie log-forces centrées. Lissage +0.5 duel par paire jouée."""
    n = W.shape[0]
    N = W + W.T
    W = W + 0.5 * (N > 0)  # évite les forces infinies (modèle invaincu sur une paire)
    N = W + W.T
    p = np.ones(n)
    wins = W.sum(1)
    for _ in range(iters):
        denom = np.array([sum(N[i, j] / (p[i] + p[j]) for j in range(n) if j != i and N[i, j])
                          for i in range(n)])
        new = np.where(denom > 0, wins / np.maximum(denom, 1e-12), p)
        new = new / math.exp(np.mean(np.log(np.maximum(new, 1e-12))))
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return np.log(np.maximum(p, 1e-12))


def elo_from_games(games: list[list[tuple[str, int]]], labels: list[str], anchor_label: str,
                   anchor: float = 1000.0) -> dict[str, float]:
    s = bradley_terry(pairwise_wins(games, labels))
    a = s[labels.index(anchor_label)]
    return {lb: float(anchor + 400.0 / math.log(10) * (s[i] - a)) for i, lb in enumerate(labels)}


def elo_with_ci(games: list[list[tuple[str, int]]], labels: list[str], anchor_label: str,
                n_boot: int = 200, seed: int = 0) -> dict[str, dict]:
    point = elo_from_games(games, labels, anchor_label)
    rng = np.random.default_rng(seed)
    boots = {lb: [] for lb in labels}
    for _ in range(n_boot):
        sample = [games[i] for i in rng.integers(len(games), size=len(games))]
        for lb, v in elo_from_games(sample, labels, anchor_label).items():
            boots[lb].append(v)
    return {lb: {"elo": point[lb],
                 "ci95": [float(np.percentile(boots[lb], 2.5)), float(np.percentile(boots[lb], 97.5))]
                 if n_boot else None}
            for lb in labels}


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))
