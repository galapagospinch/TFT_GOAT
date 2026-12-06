"""Sélection du resolver de combat pour l'éval/l'entraînement (heuristic | tick | combatnet)."""

from __future__ import annotations

import numpy as np
import pytest

from tft_goat.agent.runner import EnvSpec, GameRunner, LobbySpec
from tft_goat.engine.resolver import EngineResolver
from tft_goat.env.combat import HeuristicResolver
from tft_goat.scripts.evaluate import COMBAT_RESOLVERS


def test_cli_names_map_to_envspec_resolvers():
    assert COMBAT_RESOLVERS == {"heuristic": "heuristic", "tick": "engine", "combatnet": "neural"}


@pytest.mark.parametrize("name", ["engine", "tick"])
def test_envspec_engine_builds_tick_engine(name):
    env = EnvSpec(content="synthetic", resolver=name).make()
    assert isinstance(env.resolver, EngineResolver)


def test_envspec_default_stays_heuristic():
    assert isinstance(EnvSpec(content="synthetic").make().resolver, HeuristicResolver)


def test_combatnet_alias_requires_real_content():
    with pytest.raises(ValueError):
        EnvSpec(content="synthetic", resolver="combatnet").make()


def test_full_game_with_tick_engine_and_recording_resolver():
    """Une partie complète 8 bots scriptés sous le vrai moteur ; le recorder ne change rien."""
    from scripts.combat_cross_eval import RecordingResolver, thaw

    runner = GameRunner(EnvSpec(content="synthetic", resolver="engine"))
    sink: list = []
    runner.env.resolver = RecordingResolver(runner.env.resolver, runner, HeuristicResolver(), sink)
    res = runner.reset(seed=3, lobby=LobbySpec(learner=0, scripted=8))
    assert res.game_over
    placements = sorted(s["placement"] for s in res.episode["seats"].values())
    assert placements == list(range(1, 9))
    assert sink, "aucun combat enregistré"
    c = sink[-1]
    assert c["kind_a"] == "scripted" and 0.0 <= c["p_heur"] <= 1.0
    # un board enregistré se reconstruit et repasse dans le moteur
    out = EngineResolver().resolve(thaw(c["a"]), thaw(c["b"]), runner.env._state.set_content,
                                   np.random.default_rng(0))
    assert out.winner in (0, 1)
