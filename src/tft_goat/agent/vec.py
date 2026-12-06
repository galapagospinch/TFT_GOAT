"""Exécution vectorisée de N GameRunner : in-process ou répartis sur des workers (processus).

Interface commune (`VecRunner`) :
    results = vec.call(steps={idx: {seat: action}}, resets={idx: (seed, lobby, frozen_ids)})
renvoie {idx: RunnerResult} pour chaque runner sollicité. Le processus principal regroupe
ensuite toutes les décisions en UN forward batché du réseau (CPU ou CUDA) : les workers ne
font que la simulation (pure Python, sans torch), ce qui parallélise le goulot réel — l'env —
sur les cœurs CPU disponibles.

`SubprocVecRunner` utilise le contexte multiprocessing « spawn » (sûr avec torch, CUDA, macOS
et Colab). `make_vec_runner(num_workers=0)` retombe sur l'exécution in-process.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Protocol

from .reward import RewardConfig
from .runner import EnvSpec, GameRunner, LobbySpec, RunnerResult

ResetArgs = tuple[int, LobbySpec, list[int]]


class VecRunner(Protocol):
    n: int

    def call(self, steps: dict[int, dict[str, int]] | None = None,
             resets: dict[int, ResetArgs] | None = None) -> dict[int, RunnerResult]: ...

    def close(self) -> None: ...


class InProcessVecRunner:
    def __init__(self, n_envs: int, env_spec: EnvSpec, reward_cfg: RewardConfig,
                 track_stats: bool = False):
        self.n = n_envs
        self.runners = [GameRunner(env_spec, reward_cfg, track_stats) for _ in range(n_envs)]

    def call(self, steps=None, resets=None) -> dict[int, RunnerResult]:
        out: dict[int, RunnerResult] = {}
        for idx, args in (resets or {}).items():
            out[idx] = self.runners[idx].reset(*args)
        for idx, acts in (steps or {}).items():
            out[idx] = self.runners[idx].step(acts)
        return out

    def set_reward_cfg(self, cfg: RewardConfig) -> None:
        for r in self.runners:
            r.reward_cfg = cfg
            r._need_traits = bool(cfg.synergy)

    def close(self) -> None:
        pass


def _worker(conn, indices: list[int], env_spec: EnvSpec, reward_cfg: RewardConfig,
            track_stats: bool) -> None:
    runners = {i: GameRunner(env_spec, reward_cfg, track_stats) for i in indices}
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "call":
                steps, resets = payload
                out = {}
                for idx, args in resets.items():
                    out[idx] = runners[idx].reset(*args)
                for idx, acts in steps.items():
                    out[idx] = runners[idx].step(acts)
                conn.send(out)
            elif cmd == "reward_cfg":
                for r in runners.values():
                    r.reward_cfg = payload
                    r._need_traits = bool(payload.synergy)
                conn.send(True)
            elif cmd == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        conn.close()


class SubprocVecRunner:
    def __init__(self, n_envs: int, num_workers: int, env_spec: EnvSpec,
                 reward_cfg: RewardConfig, track_stats: bool = False):
        self.n = n_envs
        num_workers = max(1, min(num_workers, n_envs))
        ctx = mp.get_context("spawn")
        self._owner: dict[int, int] = {}
        self._conns = []
        self._procs = []
        for w in range(num_workers):
            indices = list(range(w, n_envs, num_workers))
            for i in indices:
                self._owner[i] = w
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker,
                               args=(child, indices, env_spec, reward_cfg, track_stats),
                               daemon=True)
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        self._closed = False

    def call(self, steps=None, resets=None) -> dict[int, RunnerResult]:
        steps = steps or {}
        resets = resets or {}
        per_w: dict[int, tuple[dict, dict]] = {}
        for idx, acts in steps.items():
            per_w.setdefault(self._owner[idx], ({}, {}))[0][idx] = acts
        for idx, args in resets.items():
            per_w.setdefault(self._owner[idx], ({}, {}))[1][idx] = args
        for w, payload in per_w.items():
            self._conns[w].send(("call", payload))
        out: dict[int, RunnerResult] = {}
        for w in per_w:
            out.update(self._conns[w].recv())
        return out

    def set_reward_cfg(self, cfg: RewardConfig) -> None:
        for c in self._conns:
            c.send(("reward_cfg", cfg))
        for c in self._conns:
            c.recv()

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    def __del__(self):  # filet : ne laisse jamais de worker orphelin
        try:
            self.close()
        except Exception:
            pass


def make_vec_runner(n_envs: int, num_workers: int, env_spec: EnvSpec,
                    reward_cfg: RewardConfig, track_stats: bool = False):
    if num_workers <= 0:
        return InProcessVecRunner(n_envs, env_spec, reward_cfg, track_stats)
    return SubprocVecRunner(n_envs, num_workers, env_spec, reward_cfg, track_stats)
