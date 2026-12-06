"""Évaluation d'une policy contre des bots, avec rotation de siège et trace des décisions.

Complète `evaluate.eval_vs_opponents` (siège fixe, pas de trace) : ici le siège de l'agent
tourne sur les 8 places, et chaque décision non triviale est journalisée (round, action,
or, niveau, PV) pour analyser le comportement par phase de jeu (rapport de benchmark).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..env.actions import PASS
from .obs import batch_masks, batch_obs
from .scripted import scripted_action


@dataclass
class EvalResult:
    placements: list[int] = field(default_factory=list)
    # une ligne par décision de l'agent : (round, action, gold, level, hp, board_size)
    decisions: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)
    # par partie : (round, level, gold, board_size) en début de chaque round
    round_snapshots: list[list[tuple[int, int, int, int]]] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        arr = np.array(self.placements, dtype=float)
        n = len(arr)
        return {
            "games": n,
            "mean_placement": float(arr.mean()),
            "placement_sem": float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "top4_rate": float((arr <= 4).mean()),
            "win_rate": float((arr == 1).mean()),
        }


def _bot_action(kind: str, env, a: str, infos, rng) -> int:
    if kind == "scripted":
        return scripted_action(env._state, env._state.players[a])
    legal = np.flatnonzero(infos[a]["action_mask"])
    return int(rng.choice(legal)) if len(legal) else PASS


@torch.no_grad()
def eval_vs_bots(
    policy,
    env,
    n_games: int = 50,
    opponent: str = "scripted",
    greedy: bool = True,
    seed: int = 10_000,
    device: str = "cpu",
    policy_fn=None,
) -> EvalResult:
    """L'agent joue le siège `g % 8` de la partie g ; les 7 autres sièges = `opponent`.

    `policy_fn(env, agent, obs, infos) -> action` permet d'évaluer un bot comme « agent »
    (référence : un bot scripté contre 7 bots scriptés doit faire ~4.5).
    """
    res = EvalResult()
    for g in range(n_games):
        rng = np.random.default_rng(seed + g)
        obs, infos = env.reset(seed=seed + g)
        seat = env.possible_agents[g % len(env.possible_agents)]
        snaps: list[tuple[int, int, int, int]] = []
        last_round = -1
        while env.agents:
            state = env._state
            me = state.players[seat]
            if seat in env.agents and state.round_index != last_round:
                last_round = state.round_index
                snaps.append((state.round_index, me.level, me.gold, len(me.board)))
            act_dict = {}
            for a in env.agents:
                if a != seat:
                    act_dict[a] = _bot_action(opponent, env, a, infos, rng)
                    continue
                mask = infos[a]["action_mask"]
                if policy_fn is not None:
                    act = int(policy_fn(env, a, obs, infos))
                elif mask.sum() <= 1:
                    act = int(np.flatnonzero(mask)[0])
                else:
                    b_obs, b_mask = batch_obs([obs[a]], device), batch_masks([mask], device)
                    if greedy:
                        act = int(policy.act_greedy(b_obs, b_mask).item())
                    else:
                        act = int(policy.act(b_obs, b_mask)[0].item())
                if mask.sum() > 1:
                    res.decisions.append(
                        (state.round_index, act, me.gold, me.level, me.hp, len(me.board))
                    )
                act_dict[a] = act
            obs, rewards, terms, truncs, infos = env.step(act_dict)
            if env._state.players[seat].placement:
                break  # placement de l'agent connu : inutile de finir la partie
        res.placements.append(int(env._state.players[seat].placement))
        res.round_snapshots.append(snaps)
    return res
