"""BotSeatsEnv — l'agent apprenant n'occupe que certains sièges ; les autres sont joués par des
bots (scripté / random) DANS le même processus (donc dans le worker en mode vectorisé).

API PettingZoo restreinte aux sièges apprenants :
  - `possible_agents` / `agents` = sièges apprenants (encore en vie) ;
  - `step(actions)` complète les actions des bots puis appelle `FastTftEnv.step` ;
  - l'épisode se termine dès que TOUS les sièges apprenants sont éliminés (`early_stop=True`,
    défaut) : leur placement est alors définitif, la suite de la partie entre bots est inutile
    pour l'apprentissage comme pour l'éval. `early_stop=False` joue la partie jusqu'au bout.
Les obs ne sont encodées que pour les sièges apprenants (les bots lisent le GameState).
"""

from __future__ import annotations

import numpy as np

from .fast_env import FastTftEnv


def _scripted(env: FastTftEnv, agent: str, rng) -> int:
    from tft_goat.agent.scripted import scripted_action

    return scripted_action(env._state, env._state.players[agent])


def _random(env: FastTftEnv, agent: str, rng) -> int:
    mask = env.encoder.legal_mask(env._state, agent)
    return int(rng.choice(np.flatnonzero(mask)))


BOTS = {"scripted": _scripted, "random": _random}


class BotSeatsEnv:
    metadata = {"name": "tft_goat_bot_seats_v0"}

    def __init__(self, env: FastTftEnv, learners=("player_0",), bot: str = "scripted",
                 early_stop: bool = True):
        self.env = env
        self.learners = tuple(learners)
        self.bot = bot
        self.early_stop = early_stop
        env.compute_obs_for = set(self.learners)
        self.possible_agents = list(self.learners)
        self.agents: list[str] = []
        self._rng = np.random.default_rng(0)

    # passe-plats utiles (encoder, état, resolver, hooks du replay logger)
    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed: int | None = None, options: dict | None = None):
        self._rng = np.random.default_rng(None if seed is None else seed + 1_000_003)
        obs, infos = self.env.reset(seed=seed, options=options)
        self.agents = [a for a in self.learners if a in self.env.agents]
        return {a: obs[a] for a in self.agents}, {a: infos[a] for a in self.agents}

    def step(self, actions: dict[str, int]):
        env = self.env
        bot = BOTS[self.bot]
        full = {}
        for a in env.agents:
            full[a] = int(actions.get(a, 0)) if a in self.learners else bot(env, a, self._rng)
        acting = list(self.agents)
        obs, rew, term, trunc, infos = env.step(full)
        out = (
            {a: obs[a] for a in acting if a in obs},
            {a: rew[a] for a in acting},
            {a: term[a] for a in acting},
            {a: trunc[a] for a in acting},
            {a: infos[a] for a in acting},
        )
        self.agents = [a for a in acting if not (term[a] or trunc[a])]
        if not self.early_stop and not self.agents:
            # termine la partie entre bots (placements finaux complets)
            while env.agents:
                env.step({a: bot(env, a, self._rng) for a in env.agents})
        return out

    def placement(self, agent: str) -> int:
        return self.env._state.players[agent].placement
