"""GameRunner : pilote UNE partie TftEnv pour la collecte PPO / l'évaluation, sans torch.

Le runner contrôle lui-même les sièges « scripted » et « random » et ne remonte au processus
principal que les **vraies décisions** des sièges pilotés par un réseau (« learner » = policy
en apprentissage, « frozen » = ancienne version figée pour le self-play) :

- un siège dont le masque n'a qu'UNE action légale (déjà PASS ce round, choix forcé…) est
  joué automatiquement — ces pas « sans décision » polluaient le batch PPO (~moitié des
  transitions dans l'ancien `collect_games`) et allongeaient l'horizon de discount ;
- le runner avance la partie autant que nécessaire jusqu'à la prochaine décision d'un siège
  réseau (ou la fin de partie) : un aller-retour réseau par décision, pas par step d'env.

Les récompenses (placement terminal de l'env + reward shaping optionnel, cf. reward.py) sont
accumulées par siège learner entre deux décisions puis remontées avec le résultat.

Le runner est picklable-friendly (EnvSpec) : il tourne indifféremment in-process ou dans un
worker multiprocessing (vec.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..env.actions import REROLL, legal_mask
from ..env.rounds import stage_of
from ..env.tft_env import N_PLAYERS, TftEnv
from .reward import RewardConfig, shaped_terms, snapshot
from .scripted import scripted_action

SEAT_KINDS = ("learner", "frozen", "scripted", "random")
POLICY_KINDS = ("learner", "frozen")


@dataclass(frozen=True)
class EnvSpec:
    """Recette picklable de construction de l'env (pour les workers)."""

    content: str = "synthetic"  # "synthetic" | "real"
    resolver: str = "default"  # "default" | "heuristic" | "neural" (=combatnet) | "engine" (=tick)
    surrogate: str = "runs/surrogate/combatnet.pt"
    fast: bool = False  # True = FastTftEnv (fast_env/) : mêmes sorties bit-à-bit, plus rapide

    def make(self) -> TftEnv:
        from ..data.content import load_set
        from ..data.sample import build_sample_content

        content = build_sample_content() if self.content == "synthetic" else load_set()
        if self.fast:
            from fast_env import FastTftEnv

            env = FastTftEnv(set_content=content)
        else:
            env = TftEnv(set_content=content)
        if self.resolver in ("neural", "combatnet"):
            if self.content != "real":
                raise ValueError("le surrogate neural exige content=real")
            import torch

            from ..surrogate.net import CombatNet
            from ..surrogate.resolver import NeuralResolver

            torch.set_num_threads(1)
            ck = torch.load(self.surrogate, weights_only=False)
            net = CombatNet(ck["n_champ"], ck["n_trait"])
            net.load_state_dict(ck["state_dict"])
            env.resolver = NeuralResolver(net, env.encoder, "cpu")
        elif self.resolver in ("engine", "tick"):
            # vrai moteur tick-by-tick (vérité terrain combat) — ~1-2 ordres de grandeur plus lent
            from ..engine.resolver import EngineResolver

            env.resolver = EngineResolver()
        elif self.resolver == "heuristic" and self.content == "real":
            from ..data.datatft import load_meta_stats
            from ..env.combat import HeuristicResolver

            env.resolver = HeuristicResolver(load_meta_stats())
        return env


@dataclass(frozen=True)
class LobbySpec:
    """Composition d'un lobby de 8 : nb de sièges par type."""

    learner: int = 8
    frozen: int = 0
    scripted: int = 0
    random: int = 0

    def __post_init__(self):
        total = self.learner + self.frozen + self.scripted + self.random
        if total != N_PLAYERS:
            raise ValueError(f"un lobby doit compter {N_PLAYERS} sièges, pas {total} ({self})")
        if min(self.learner, self.frozen, self.scripted, self.random) < 0:
            raise ValueError(f"nombre de sièges négatif : {self}")

    def assign(self, seats: list[str], rng: np.random.Generator) -> dict[str, str]:
        """Répartit les types sur des sièges tirés au hasard (aucun biais de siège)."""
        kinds = (["learner"] * self.learner + ["frozen"] * self.frozen
                 + ["scripted"] * self.scripted + ["random"] * self.random)
        order = rng.permutation(len(seats))
        return {seats[int(i)]: kinds[k] for k, i in enumerate(order)}


@dataclass
class Request:
    """Décision demandée au processus principal pour un siège réseau."""

    seat: str
    kind: str  # "learner" | "frozen"
    frozen_id: int
    obs: dict[str, np.ndarray]
    mask: np.ndarray


@dataclass
class RunnerResult:
    requests: list[Request] = field(default_factory=list)
    rewards: dict[str, float] = field(default_factory=dict)  # learner : reward depuis la dernière décision
    finished: list[str] = field(default_factory=list)  # sièges learner terminés pendant cet appel
    game_over: bool = False
    episode: dict | None = None  # statistiques de partie (à game_over)


class GameRunner:
    def __init__(self, env_spec: EnvSpec, reward_cfg: RewardConfig | None = None,
                 track_stats: bool = False):
        self.env = env_spec.make()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.track_stats = track_stats
        self._need_traits = bool(self.reward_cfg.synergy)
        self.kinds: dict[str, str] = {}
        self.frozen_ids: dict[str, int] = {}
        self._acc: dict[str, float] = {}
        self._terms: dict[str, dict[str, float]] = {}
        self._rng = np.random.default_rng(0)
        self._death_round: dict[str, int] = {}
        self._round_log: dict[str, list[dict]] = {}
        self._rerolls: dict[str, int] = {}
        self._seed = 0
        # masque légal : version indexée de fast_env si dispo (même résultat que legal_mask)
        index = getattr(self.env, "_index", None)
        if index is not None:
            from fast_env.fast_ops import fast_legal_mask

            self._legal = lambda state, p: fast_legal_mask(state, p, index)
        else:
            self._legal = legal_mask

    # ------------------------------------------------------------------
    def reset(self, seed: int, lobby: LobbySpec, frozen_ids: list[int] | None = None) -> RunnerResult:
        """Nouvelle partie. `frozen_ids[k]` = index (dans le pool figé) du k-ième siège frozen."""
        self._seed = int(seed)
        self._rng = np.random.default_rng(seed + 7_919)
        self.kinds = lobby.assign(list(self.env.possible_agents), self._rng)
        ids = list(frozen_ids or [])
        frozen_seats = sorted(s for s, k in self.kinds.items() if k == "frozen")
        self.frozen_ids = {s: (ids[i] if i < len(ids) else 0) for i, s in enumerate(frozen_seats)}
        self.env.reset(seed=seed)
        self._acc = {s: 0.0 for s, k in self.kinds.items() if k == "learner"}
        self._terms = {s: {} for s in self._acc}
        self._death_round = {}
        self._round_log = {s: [] for s in self.kinds}
        self._rerolls = {s: 0 for s in self.kinds}
        return self._advance({})

    def step(self, actions: dict[str, int]) -> RunnerResult:
        return self._advance(actions)

    # ------------------------------------------------------------------
    def _decision_masks(self) -> dict[str, np.ndarray]:
        """Masques des sièges réseau ayant une VRAIE décision (> 1 action légale)."""
        state = self.env._state
        out = {}
        for s in self.env.agents:
            if self.kinds[s] not in POLICY_KINDS:
                continue
            p = state.players[s]
            if p.passed:
                continue
            m = self._legal(state, p)
            if int(m.sum()) > 1:
                out[s] = m
        return out

    def _advance(self, actions: dict[str, int]) -> RunnerResult:
        env = self.env
        res = RunnerResult()
        pending = dict(actions)
        cfg = self.reward_cfg
        while True:
            if not env.agents:
                break
            if not pending:
                masks = self._decision_masks()
                if masks:
                    enc = env.encoder
                    res.requests = [
                        Request(s, self.kinds[s], self.frozen_ids.get(s, -1),
                                enc.encode(env._state, s), m.astype(np.int8))
                        for s, m in masks.items()
                    ]
                    break
            state = env._state
            act_dict: dict[str, int] = {}
            for s in env.agents:
                p = state.players[s]
                if p.passed:
                    act_dict[s] = 0
                    continue
                kind = self.kinds[s]
                if s in pending:
                    act_dict[s] = int(pending[s])
                elif kind == "scripted":
                    act_dict[s] = scripted_action(state, p, self._legal(state, p))
                elif kind == "random":
                    act_dict[s] = int(self._rng.choice(np.flatnonzero(self._legal(state, p))))
                else:  # siège réseau sans décision réelle : l'unique action légale
                    act_dict[s] = int(np.flatnonzero(self._legal(state, p))[0])
            pending = {}

            before = {s: snapshot(state, state.players[s], need_traits=self._need_traits)
                      for s in env.agents if s in self._acc}
            round_before = state.round_index
            if self.track_stats:
                pre = {s: (state.players[s].gold, state.players[s].level) for s in env.agents}
                for s, a in act_dict.items():
                    if a == REROLL:
                        self._rerolls[s] += 1

            acting, rewards, terms, truncs = env.step_core(act_dict)

            for s, b in before.items():
                after = snapshot(state, state.players[s], need_traits=self._need_traits)
                for name, v in shaped_terms(cfg, b, after).items():
                    self._acc[s] += v
                    self._terms[s][name] = self._terms[s].get(name, 0.0) + v
                if terms.get(s) or truncs.get(s):
                    v = cfg.placement * float(rewards.get(s, 0.0))
                    self._acc[s] += v
                    self._terms[s]["placement"] = self._terms[s].get("placement", 0.0) + v
                    res.finished.append(s)
            for s in acting:
                if (terms.get(s) or truncs.get(s)) and s not in self._death_round:
                    self._death_round[s] = round_before
            if self.track_stats and (state.round_index != round_before or not env.agents):
                for s, (g, lvl) in pre.items():
                    self._round_log[s].append(
                        {"round": round_before, "stage": stage_of(round_before), "gold": g,
                         "level": lvl, "rerolls": self._rerolls[s]})
                    self._rerolls[s] = 0

        # remonte les rewards accumulées (attribuées à la dernière décision de chaque siège)
        for s in list(self._acc):
            if self._acc[s]:
                res.rewards[s] = self._acc[s]
                self._acc[s] = 0.0
        if not env.agents:
            res.game_over = True
            res.episode = self._episode_stats()
        return res

    def _episode_stats(self) -> dict:
        state = self.env._state
        seats = {}
        for s, k in self.kinds.items():
            p = state.players[s]
            seats[s] = {
                "kind": k,
                "frozen_id": self.frozen_ids.get(s, -1),
                "placement": int(p.placement),
                "death_round": int(self._death_round.get(s, state.round_index)),
                "final_level": int(p.level),
            }
            if s in self._terms:
                seats[s]["reward_terms"] = dict(self._terms[s])
            if self.track_stats:
                seats[s]["rounds"] = self._round_log[s]
        return {"seed": self._seed, "rounds": int(state.round_index), "seats": seats}
