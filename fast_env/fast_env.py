"""FastTftEnv — drop-in de `TftEnv`, mêmes sorties bit-à-bit pour une même seed.

Différences avec `TftEnv` (performances uniquement, aucune règle de jeu modifiée) :
- `FastEncoder` : index de contenu précalculés, cache du vecteur de traits par board,
  ordre des adversaires précalculé (cf. fast_ops.py) ;
- le masque de coercition du step passe par `fast_legal_mask` (même résultat que
  `legal_mask`, sans les recherches pydantic par slot) ;
- option `compute_obs_for` : ne calcule obs/masques que pour un sous-ensemble d'agents
  (ex. seul le siège de l'agent RL quand les 7 autres sont des bots scriptés qui lisent
  directement le GameState). Par défaut (None) : tous, exactement comme TftEnv.

L'enchaînement RNG (state.rng) est strictement identique : `step()` reproduit la logique
de `TftEnv.step()` ligne à ligne. Toute évolution de `TftEnv.step()` doit être reportée ici —
tests/test_fast_env.py::test_fast_env_matches_reference le détecte immédiatement.
"""

from __future__ import annotations

import numpy as np

from tft_goat.data.models import SetContent
from tft_goat.data.stats_models import MetaStats
from tft_goat.env.actions import NUM_ACTIONS, PASS, apply_action
from tft_goat.env.combat import CombatResolver
from tft_goat.env.rounds import assign_eliminations, finalize_if_over, resolve_combat, start_round
from tft_goat.env.tft_env import MAX_PLANNING_STEPS, MAX_ROUNDS, TftEnv, placement_reward

from .fast_ops import FastEncoder, fast_legal_mask


class FastTftEnv(TftEnv):
    metadata = {"name": "tft_goat_fast_v0"}

    def __init__(
        self,
        set_content: SetContent | None = None,
        resolver: CombatResolver | None = None,
        meta_stats: MetaStats | None = None,
        compute_obs_for: set[str] | None = None,
    ):
        super().__init__(set_content, resolver, meta_stats)
        self.encoder = FastEncoder(self.set_content)
        self._index = self.encoder.index
        self.compute_obs_for = compute_obs_for
        self._own_cache: dict[str, tuple[int, dict[str, np.ndarray]]] = {}
        self._phase_id = 0
        self._pass_only = np.zeros(NUM_ACTIONS, dtype=np.int8)
        self._pass_only[PASS] = 1
        self.last_step_was_combat = False
        # Hooks optionnels (replay logger) : appelés sans argument. Aucun effet sur la simulation.
        self.on_pre_combat = None  # juste avant resolve_combat (boards = boards qui combattent)
        self.on_round_start = None  # juste après start_round (nouveau shop / revenu)

    def _observe(self, agents):
        """obs + masques des `agents`, avec cache de la partie « propre » des joueurs passés.

        Invariant exploité : une fois `passed=True`, l'état PROPRE d'un joueur (or, shop, banc,
        board, traits, dieux…) ne change plus jusqu'à la fin de la phase de planification —
        les actions n'agissent que sur le joueur qui les émet (et sur le pool / rng, absents
        de l'observation). Seul le tableau `opponents` peut bouger : il est recalculé à chaque
        step. Le cache est invalidé à chaque changement de phase (`_phase_id`).
        """
        state = self._state
        enc = self.encoder
        targets = agents if self.compute_obs_for is None else [a for a in agents if a in self.compute_obs_for]
        table = enc.opponents_table(state)
        obs, infos = {}, {}
        cache = self._own_cache
        phase = self._phase_id
        for a in targets:
            p = state.players[a]
            hit = cache.get(a)
            if hit is not None and hit[0] == phase:
                own = {k: v.copy() for k, v in hit[1].items()}
                mask = self._pass_only.copy()
            else:
                own = enc.own_parts(state, p)
                mask = enc.action_mask(state, a)
                if p.passed:
                    cache[a] = (phase, {k: v.copy() for k, v in own.items()})
            obs[a] = enc.assemble(own, enc.opponents(state, a, table))
            infos[a] = {"action_mask": mask}
        if self.compute_obs_for is not None:
            for a in agents:
                infos.setdefault(a, {})
        return obs, infos

    def reset(self, seed: int | None = None, options: dict | None = None):
        # reset() de TftEnv calcule obs/infos avec self.encoder (déjà FastEncoder) ; on ne le
        # réutilise pas pour respecter compute_obs_for sans double encodage.
        from tft_goat.data.gods import choose_lobby_gods
        from tft_goat.env.shop import Pool
        from tft_goat.env.state import GameState, PlayerState

        rng = np.random.default_rng(seed)
        players = {aid: PlayerState(agent_id=aid) for aid in self.possible_agents}
        self._state = GameState(
            players=players, pool=Pool(self.set_content),
            set_content=self.set_content, rng=rng, round_index=0,
            lobby_gods=choose_lobby_gods(rng),
        )
        self.agents = list(self.possible_agents)
        self._phase_steps = 0
        self._done = set()
        self._own_cache = {}
        self._phase_id += 1
        start_round(self._state)
        if self.on_round_start is not None:
            self.on_round_start()
        return self._observe(self.agents)

    def step(self, actions: dict[str, int]):
        acting, rewards, terminations, truncations = self.step_core(actions)
        obs, infos = self._observe(acting)
        return obs, rewards, terminations, truncations, infos

    def step_core(self, actions: dict[str, int]):
        """Miroir de `TftEnv.step_core` (logique de jeu SANS encodage des observations).

        Utilisé par `tft_goat.agent.runner.GameRunner` (collecte PPO) quand `EnvSpec.fast=True` :
        les obs ne sont encodées qu'à la demande pour les sièges réseau ayant une vraie décision.
        """
        state = self._state
        acting = list(self.agents)
        rewards = {a: 0.0 for a in acting}
        terminations = {a: False for a in acting}
        truncations = {a: False for a in acting}
        index = self._index

        for a in acting:
            p = state.players[a]
            if p.passed:
                continue
            try:
                act = int(actions.get(a, PASS))
            except (TypeError, ValueError):
                act = PASS
            mask = fast_legal_mask(state, p, index)
            if act < 0 or act >= NUM_ACTIONS or not mask[act]:
                act = PASS if mask[PASS] else int(np.flatnonzero(mask)[0])
            apply_action(state, p, act)

        self._phase_steps += 1
        planning_done = (
            all(p.passed for p in state.alive_players())
            or self._phase_steps >= MAX_PLANNING_STEPS
        )

        game_over = False
        self.last_step_was_combat = planning_done
        if planning_done:
            self._phase_id += 1  # invalide le cache d'observation (combat + nouveau round)
            if self.on_pre_combat is not None:
                self.on_pre_combat()
            resolve_combat(state, self.resolver)
            assign_eliminations(state)
            game_over = finalize_if_over(state)
            if state.round_index >= MAX_ROUNDS and not game_over:
                game_over = self._truncate_by_hp(state)
            if not game_over:
                state.round_index += 1
                start_round(state)
                self._phase_steps = 0
                if self.on_round_start is not None:
                    self.on_round_start()

        for a in acting:
            p = state.players[a]
            if p.placement > 0 and a not in self._done:
                rewards[a] = placement_reward(p.placement)
                terminations[a] = True
                self._done.add(a)

        self.agents = [a for a in acting if not terminations[a] and not truncations[a]]
        return acting, rewards, terminations, truncations
