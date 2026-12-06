"""Environnements vectorisés multi-processus (style SB3 SubprocVecEnv) pour TftEnv 8 joueurs.

Deux modes :

1. **Lockstep** (`SubprocVecTftEnv` / `SyncVecTftEnv`) — pour l'entraînement avec une policy
   centrale (GPU/CPU du processus principal). Chaque worker détient un `FastTftEnv` ; le
   principal envoie une liste de dicts d'actions, reçoit les sorties PettingZoo de chaque
   partie. API identique à N appels `env.step()` successifs :
       venv = make_vec_env(4)
       results = venv.reset(seeds=[0, 1, 2, 3])          # [(obs, infos), ...]
       results = venv.step([acts0, acts1, acts2, acts3]) # [(obs, rew, term, trunc, infos), ...]
   Option `auto_reset=True` : une partie terminée est relancée (seed suivante) et le résultat
   porte `infos["__episode__"]` (placements finaux) — usage SB3 classique.

2. **Episodes complets en worker** (`run_episodes_parallel`) — quand TOUS les sièges sont
   joués par des politiques picklables (bots scriptés, random, ou un petit réseau CPU), la
   partie entière tourne dans le worker : zéro IPC par micro-step. C'est le mode de débit max
   (éval, génération de replays, benchmarks).

Les workers utilisent le contexte `spawn` par défaut sous Windows/macOS et `fork` sous Linux
(plus rapide à démarrer ; le SetContent est alors partagé copy-on-write).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

EnvFactory = Callable[[], Any]


def default_env_factory(resolver: str = "heuristic", content: str = "real", compute_obs_for=None):
    """Fabrique picklable d'un FastTftEnv (contenu + resolver choisis par nom)."""
    return _EnvSpec(resolver=resolver, content=content, compute_obs_for=compute_obs_for)


class _EnvSpec:
    """Factory picklable (une lambda ne passe pas en `spawn`).

    `learners` (optionnel) : enveloppe l'env dans un `BotSeatsEnv` — seuls ces sièges sont
    exposés, les autres sont joués par `bot` dans le même processus.
    """

    def __init__(self, resolver: str = "heuristic", content: str = "real", compute_obs_for=None,
                 learners=None, bot: str = "scripted", early_stop: bool = True):
        self.resolver = "engine" if resolver == "tick" else resolver  # alias CLI
        self.content = content
        self.compute_obs_for = compute_obs_for
        self.learners = tuple(learners) if learners else None
        self.bot = bot
        self.early_stop = early_stop

    @property
    def possible_agents(self) -> list[str]:
        return list(self.learners) if self.learners else [f"player_{i}" for i in range(8)]

    def __call__(self):
        from tft_goat.data.content import load_set
        from tft_goat.data.sample import build_sample_content
        from tft_goat.env.combat import HeuristicResolver

        from .fast_env import FastTftEnv

        content = build_sample_content() if self.content == "synthetic" else load_set()
        if self.resolver == "engine":
            from tft_goat.engine.resolver import EngineResolver

            resolver = EngineResolver()
        elif self.resolver == "heuristic" and self.content == "real":
            from tft_goat.data.datatft import load_meta_stats

            resolver = HeuristicResolver(load_meta_stats())
        else:
            resolver = HeuristicResolver()
        env = FastTftEnv(set_content=content, resolver=resolver, compute_obs_for=self.compute_obs_for)
        if self.learners:
            from .bot_seats import BotSeatsEnv

            return BotSeatsEnv(env, self.learners, bot=self.bot, early_stop=self.early_stop)
        return env


def _episode_summary(env) -> dict:
    st = env._state
    return {
        "placements": {a: st.players[a].placement for a in st.players},
        "rounds": st.round_index,
    }


# --------------------------------------------------------------------------- worker
def _worker_main(remote, parent_remote, factory) -> None:
    parent_remote.close()
    try:
        env = factory()
    except Exception:  # pragma: no cover - remonté au parent
        remote.send(("error", traceback.format_exc()))
        return
    remote.send(("ready", None))
    seed = 0
    auto_reset = False
    seed_stride = 1
    while True:
        try:
            cmd, data = remote.recv()
        except EOFError:
            break
        try:
            if cmd == "reset":
                seed, opts = data
                auto_reset = opts.get("auto_reset", False)
                seed_stride = opts.get("seed_stride", 1)
                remote.send(("ok", env.reset(seed=seed)))
            elif cmd == "step":
                obs, rew, term, trunc, infos = env.step(data)
                if auto_reset and not env.agents:
                    summary = _episode_summary(env)
                    seed += seed_stride
                    obs, infos = env.reset(seed=seed)
                    infos["__episode__"] = summary
                remote.send(("ok", (obs, rew, term, trunc, infos)))
            elif cmd == "agents":
                remote.send(("ok", list(env.agents)))
            elif cmd == "call":
                fn, args = data
                remote.send(("ok", fn(env, *args)))
            elif cmd == "episodes":
                policy_factory, seeds, kwargs = data
                remote.send(("ok", [play_episode(env, policy_factory, s, **kwargs) for s in seeds]))
            elif cmd == "close":
                remote.send(("ok", None))
                break
            else:
                remote.send(("error", f"commande inconnue {cmd!r}"))
        except Exception:
            remote.send(("error", traceback.format_exc()))
    remote.close()


def _default_context() -> str:
    return "fork" if sys.platform.startswith("linux") else "spawn"


class SubprocVecTftEnv:
    """N `FastTftEnv` dans N processus ; communication par Pipe (lockstep)."""

    def __init__(self, env_fns: Sequence[EnvFactory], start_method: str | None = None):
        self.n_envs = len(env_fns)
        ctx = mp.get_context(start_method or _default_context())
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_envs)])
        self.processes = []
        for work_remote, remote, fn in zip(work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker_main, args=(work_remote, remote, fn), daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()
        for r in self.remotes:
            self._recv(r)  # "ready"
        self.closed = False
        pa = getattr(env_fns[0], "possible_agents", None)
        self.possible_agents = list(pa) if pa else [f"player_{i}" for i in range(8)]

    @staticmethod
    def _recv(remote):
        status, payload = remote.recv()
        if status == "error":
            raise RuntimeError(f"worker FastTftEnv en erreur :\n{payload}")
        return payload

    def _broadcast(self, cmds: Sequence[tuple[str, Any]]):
        for r, c in zip(self.remotes, cmds):
            r.send(c)
        return [self._recv(r) for r in self.remotes]

    def reset(self, seeds: Sequence[int] | None = None, auto_reset: bool = False):
        seeds = list(seeds) if seeds is not None else list(range(self.n_envs))
        opts = {"auto_reset": auto_reset, "seed_stride": self.n_envs}
        return self._broadcast([("reset", (s, opts)) for s in seeds])

    def step(self, actions: Sequence[dict[str, int]]):
        return self._broadcast([("step", a) for a in actions])

    def step_async(self, actions: Sequence[dict[str, int]]) -> None:
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))

    def step_wait(self):
        return [self._recv(r) for r in self.remotes]

    def agents(self) -> list[list[str]]:
        return self._broadcast([("agents", None)] * self.n_envs)

    def env_method(self, fn: Callable, *args):
        """Exécute `fn(env, *args)` dans chaque worker (fn doit être picklable)."""
        return self._broadcast([("call", (fn, args))] * self.n_envs)

    def run_episodes(self, policy_factory, seeds: Sequence[int], **kwargs) -> list[dict]:
        """Répartit `seeds` entre les workers ; chaque partie est jouée en entier dans le worker."""
        chunks = [list(seeds[i::self.n_envs]) for i in range(self.n_envs)]
        outs = self._broadcast([("episodes", (policy_factory, c, kwargs)) for c in chunks])
        by_seed = {r["seed"]: r for chunk in outs for r in chunk}
        return [by_seed[s] for s in seeds]

    def close(self) -> None:
        if self.closed:
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
                r.recv()
            except (BrokenPipeError, EOFError):
                pass
        for p in self.processes:
            p.join(timeout=5)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass


class SyncVecTftEnv:
    """Même API que SubprocVecTftEnv, en séquentiel dans le processus courant (debug / n=1)."""

    def __init__(self, env_fns: Sequence[EnvFactory]):
        self.envs = [fn() for fn in env_fns]
        self.n_envs = len(self.envs)
        self.possible_agents = list(self.envs[0].possible_agents)
        self._seeds = [0] * self.n_envs
        self._auto = False

    def reset(self, seeds: Sequence[int] | None = None, auto_reset: bool = False):
        self._seeds = list(seeds) if seeds is not None else list(range(self.n_envs))
        self._auto = auto_reset
        return [e.reset(seed=s) for e, s in zip(self.envs, self._seeds)]

    def step(self, actions: Sequence[dict[str, int]]):
        out = []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            obs, rew, term, trunc, infos = e.step(a)
            if self._auto and not e.agents:
                summary = _episode_summary(e)
                self._seeds[i] += self.n_envs
                obs, infos = e.reset(seed=self._seeds[i])
                infos["__episode__"] = summary
            out.append((obs, rew, term, trunc, infos))
        return out

    def agents(self) -> list[list[str]]:
        return [list(e.agents) for e in self.envs]

    def env_method(self, fn: Callable, *args):
        return [fn(e, *args) for e in self.envs]

    def run_episodes(self, policy_factory, seeds: Sequence[int], **kwargs) -> list[dict]:
        return [play_episode(self.envs[0], policy_factory, s, **kwargs) for s in seeds]

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_vec_env(
    n_envs: int,
    resolver: str = "heuristic",
    content: str = "real",
    use_subprocess: bool = True,
    compute_obs_for=None,
    start_method: str | None = None,
    learners=None,
    bot: str = "scripted",
):
    """Raccourci : N FastTftEnv (contenu/resolver par nom) en sous-processus ou en séquentiel.

    `learners=("player_0",)` : seuls ces sièges sont exposés, les 7 autres sont des `bot`.
    """
    fns = [_EnvSpec(resolver, content, compute_obs_for, learners, bot) for _ in range(n_envs)]
    if use_subprocess and n_envs > 1:
        return SubprocVecTftEnv(fns, start_method=start_method)
    return SyncVecTftEnv(fns)


# --------------------------------------------------------------------------- épisodes complets
class SeatPolicies:
    """Factory picklable : une politique par siège ("scripted", "random", ou callable picklable).

    Une politique est un callable `(env, agent, obs, info, rng) -> action`.
    """

    def __init__(self, seats: dict[str, Any] | str = "scripted"):
        self.seats = seats

    def __call__(self, env) -> dict[str, Callable]:
        agents = env.possible_agents
        if isinstance(self.seats, str):
            return {a: _resolve_policy(self.seats) for a in agents}
        return {a: _resolve_policy(self.seats.get(a, "scripted")) for a in agents}


def _scripted(env, agent, obs, info, rng):
    from tft_goat.agent.scripted import scripted_action

    return scripted_action(env._state, env._state.players[agent])


def _random(env, agent, obs, info, rng):
    mask = info.get("action_mask")
    if mask is None:
        mask = env.encoder.action_mask(env._state, agent)
    return int(rng.choice(np.flatnonzero(mask)))


def _resolve_policy(p):
    if p == "scripted":
        return _scripted
    if p == "random":
        return _random
    if callable(p):
        return p
    raise ValueError(f"politique inconnue {p!r}")


def play_episode(env, policy_factory, seed: int, recorder_factory=None, max_steps: int = 20_000) -> dict:
    """Joue une partie complète ; renvoie placements, nb de steps et (option) le replay."""
    import time

    policies = policy_factory(env)
    rng = np.random.default_rng(seed + 7_919)
    recorder = recorder_factory(env, seed) if recorder_factory else None
    t0 = time.perf_counter()
    obs, infos = env.reset(seed=seed)
    if recorder:
        recorder.on_reset()
    steps = 0
    while env.agents and steps < max_steps:
        acts = {a: policies[a](env, a, obs.get(a), infos.get(a, {}), rng) for a in env.agents}
        if recorder:
            recorder.before_step(acts)
        obs, rew, term, trunc, infos = env.step(acts)
        if recorder:
            recorder.after_step(acts)
        steps += 1
    out = {
        "seed": seed,
        "steps": steps,
        "seconds": time.perf_counter() - t0,
        **_episode_summary(env),
        "pid": os.getpid(),
    }
    if recorder:
        out["replay"] = recorder.finish()
    return out


def run_episodes_parallel(
    seeds: Sequence[int],
    policies: SeatPolicies | Callable | str = "scripted",
    n_workers: int | None = None,
    resolver: str = "heuristic",
    content: str = "real",
    recorder_factory=None,
    compute_obs_for=None,
    start_method: str | None = None,
) -> list[dict]:
    """Joue toutes les parties de `seeds` en parallèle (une partie entière par tâche worker).

    `n_workers=0` ou `1` : séquentiel dans le processus courant (référence pour le speed-up).
    """
    if isinstance(policies, (str, dict)):
        policies = SeatPolicies(policies)
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    spec = _EnvSpec(resolver, content, compute_obs_for)
    if n_workers <= 1:
        env = spec()
        return [play_episode(env, policies, s, recorder_factory=recorder_factory) for s in seeds]
    ctx = mp.get_context(start_method or _default_context())
    with ctx.Pool(n_workers, initializer=_pool_init, initargs=(spec,)) as pool:
        return pool.map(_pool_play, [(policies, s, recorder_factory) for s in seeds], chunksize=1)


_POOL_ENV = None


def _pool_init(spec) -> None:
    global _POOL_ENV
    _POOL_ENV = spec()


def _pool_play(args) -> dict:
    policies, seed, recorder_factory = args
    return play_episode(_POOL_ENV, policies, seed, recorder_factory=recorder_factory)
