"""fast_env — couche haute performance au-dessus de `tft_goat.env.TftEnv`.

- `FastTftEnv` : drop-in de `TftEnv` (même API PettingZoo, mêmes sorties bit-à-bit pour une
  même seed) avec index de contenu précalculés et caches d'encodage.
- `SubprocVecTftEnv` / `SyncVecTftEnv` : N parties 8 joueurs en parallèle (style SubprocVecEnv).
- `run_episodes_parallel` : parties complètes jouées DANS les workers (bots scriptés / random),
  sans aller-retour IPC par micro-step — le mode le plus rapide pour l'éval et la génération
  de replays.

Profil et chiffres : docs/PERF_PROFILE.md.
"""

from .fast_env import FastTftEnv
from .vector_env import SubprocVecTftEnv, SyncVecTftEnv, make_vec_env, run_episodes_parallel

__all__ = [
    "FastTftEnv",
    "SubprocVecTftEnv",
    "SyncVecTftEnv",
    "make_vec_env",
    "run_episodes_parallel",
]
