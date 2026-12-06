# Profil de performance & fast_env

> Mesures du 2026-12-05 — conteneur Linux x86_64, **4 vCPU**, Python 3.13, numpy 2.5.
> Données brutes : `docs/perf/bench_2026-12-05.jsonl`, `docs/perf/fast_ppo_report_2026-12-05.json`.
> Reproduire : `scripts/profile_sim.py` (cProfile), `scripts/bench_fast_env.py` (débit),
> `scripts/fast_ppo_and_replays.py` (PPO + tournoi + replays).

**Mise à jour 2026-12-06 — données réelles.** Le snapshot CDragon est désormais commité sur `main` ;
les mesures ont été refaites dessus (§3.5). Les tableaux §1–§3.4 restent ceux du 2026-12-05,
mesurés sur le contenu reconstruit décrit ci-dessous.

**Caveat data (mesures du 2026-12-05).** Le snapshot CDragon n'était pas téléchargeable depuis le conteneur de mesure
(hôte bloqué par le proxy réseau). Le contenu a été reconstruit localement à partir des fiches
générées `docs/fiches/` (83 champions, 44 traits, 687 items, 276 augments — mêmes effectifs que
le snapshot ; la suite pytest complète passe dessus). Les **ratios** avant/après sont valables ;
les valeurs absolues peuvent légèrement différer avec le vrai snapshot. Re-mesurer en local :
`.venv/bin/python -m scripts.bench_fast_env single --impl ref|fast`.

## 1. Où passe le temps (cProfile, code `main` avant optimisation)

### Resolver heuristique, 10 parties, actions aléatoires légales (12 861 steps, 9,3 s)

| Fonction | tottime | cumtime | Part du `step()` (8,0 s) |
|---|---:|---:|---:|
| `Encoder.encode` (obs × 8 joueurs × chaque step) | 0,79 s | **4,51 s** | **56 %** |
| └ `Encoder._traits_vec` → `active_traits` | 0,22 s | 2,53 s | 32 % |
| &nbsp;&nbsp;└ `_traits_by_name` reconstruit à CHAQUE appel + `Trait.breakpoints` re-trié à chaque accès | 0,44 s | 0,99 s | 12 % |
| `legal_mask` (appelé 2× par agent et par step : coercition + `info`) | 0,87 s | 1,46 s | 18 % |
| `roll_shop` → `Generator.choice(p=…)` (validation + conversion ~10 µs/appel) | 0,48 s | 1,29 s | 16 % |

### Moteur tick-by-tick, 3 parties, bots scriptés (657 steps, 4,3 s)

| Fonction | tottime | cumtime | Part |
|---|---:|---:|---:|
| `engine.simulate.run_combat` | 1,42 s | **3,45 s** | **80 %** |
| └ `engine.grid.distance` (483 851 appels, fonction pure) | 0,44 s | 0,72 s | 17 % |
| └ `target_of`, `step_toward`, `deal_physical`… | — | — | reste |
| encodage + masques + shop | — | ~0,7 s | 16 % |

**Conclusions.** (1) Avec le resolver heuristique, le coût est dominé par des *recalculs inutiles*
d'état dérivé (index de traits, paliers triés, observation de joueurs qui ont déjà PASS). (2) Avec
le vrai moteur, le combat tick-by-tick écrase tout : seul le parallélisme multi-processus le
divise. (3) Aucun `deepcopy` n'existe dans la boucle (l'état est muté en place) — il n'y avait
rien à retirer de ce côté ; le gain vient du cache d'état dérivé.

## 2. Ce qui a été fait

Tout est **bit-exact** : même seed + mêmes actions ⇒ mêmes obs, masques, récompenses, placements
(vérifié par `tests/test_fast_env.py`, sur contenu synthétique ET réel, resolver heuristique ET moteur).

| Changement | Où | Garantie |
|---|---|---|
| Tirage pondéré du shop sans `rng.choice` : mêmes opérations flottantes (`cumsum`, `/cdf[-1]`, `searchsorted(rng.random())`) → même flux RNG | `src/tft_goat/env/shop.py` | `test_roll_shop_bit_exact` vs copie verbatim de l'original |
| Memo de `grid.distance` (fonction pure) | `src/tft_goat/engine/grid.py` | `test_grid_distance_memo_exact` (toutes paires, hors grille incluse) |
| `ContentIndex` : traits par champion, paliers triés par nom de trait, coûts — construits une fois | `fast_env/fast_ops.py` | `test_fast_ops_match_reference_on_real_states` |
| `fast_legal_mask`, `fast_active_traits`, `FastEncoder` (cache du vecteur de traits par composition de board, ordre des adversaires précalculé) | `fast_env/fast_ops.py` | idem + `test_fast_encoder_never_aliases_cache` |
| Cache d'observation des joueurs **déjà passés** (leur état propre ne peut plus changer avant la fin de phase ; seul `opponents` est recalculé) | `fast_env/fast_env.py` | `test_fast_env_matches_reference*` |
| `compute_obs_for` : n'encode que les sièges qui en ont besoin (les bots scriptés lisent le `GameState`) | `fast_env/fast_env.py` | `test_compute_obs_for_subset` |
| `SubprocVecTftEnv` / `SyncVecTftEnv` (lockstep, auto-reset), `run_episodes_parallel` (parties entières dans les workers) | `fast_env/vector_env.py` | `test_subproc_vec_env_matches_single_envs`, `test_run_episodes_parallel_is_deterministic` |
| `collect_games_vec` : un seul forward réseau pour tous les joueurs de toutes les parties | `fast_env/rollout_vec.py` | `test_collect_games_vec_batch` |

## 3. Résultats mesurés

SPS = appels `env.step()` par seconde (1 step = une micro-action de chaque joueur vivant).
« Référence » = code `main` (commit `d5358e9`) mesuré dans un checkout séparé.

### 3.1 Mono-processus (mêmes parties : nombre de steps identique des deux côtés)

| Resolver | Politique | Parties | Référence (SPS) | FastTftEnv (SPS) | Gain |
|---|---|---:|---:|---:|---:|
| heuristique | bots scriptés ×8 | 320 | 1 653 | 3 479 | **×2,10** |
| heuristique | random légal | 20 | 3 072 | 5 695 | ×1,85 |
| moteur | random légal | 10 | 2 166 | 3 104 | ×1,43 |
| moteur | bots scriptés ×8 | 320 / 10 | 502 (320 p.) | 610 (10 p.) / 592 (320 p.) | ×1,18 |

### 3.2 Parallèle — 320 parties complètes, bots scriptés ×8 (`run_episodes_parallel`)

| Resolver | Config | Temps | SPS | Parties/s | vs référence |
|---|---|---:|---:|---:|---:|
| heuristique | référence `main`, 1 processus | 42,8 s | 1 653 | 7,5 | ×1 |
| heuristique | fast, 1 worker | 20,4 s | 3 464 | 15,7 | ×2,1 |
| heuristique | fast, 2 workers | 11,1 s | 6 359 | 28,8 | ×3,8 |
| heuristique | fast, 4 workers | 5,6 s | **12 740** | **57,6** | **×7,7** |
| heuristique | fast, 4 workers, `compute_obs_for=∅` | 3,2 s | **22 232** | **100,6** | **×13,4** |
| moteur | référence `main`, 1 processus | 130,1 s | 502 | 2,5 | ×1 |
| moteur | fast, 1 worker | 110,2 s | 592 | 2,9 | ×1,18 |
| moteur | fast, 4 workers | 28,0 s | **2 331** | **11,4** | **×4,6** |

### 3.3 Collecte PPO self-play (policy centrale, réseau par défaut, torch 1 thread)

| Collecteur | Transitions/s |
|---|---:|
| `collect_games(TftEnv)` | 7 037 |
| `collect_games_vec(SubprocVecTftEnv ×4)` | 13 933 (×2,0) |
| `collect_games_vec(SubprocVecTftEnv ×8)` | 14 377 (×2,0) |

Ici le plafond est le processus principal (forward réseau + mise en batch des obs dict), pas la
simulation : loi d'Amdahl. Piste suivante : obs pré-empilées en tableaux contigus côté worker
(mémoire partagée) au lieu de dicts picklés.

### 3.4 Étape 3 — PPO léger + tournoi 320 parties

`scripts/fast_ppo_and_replays.py --iterations 20 --rollout-steps 20000` : 20 itérations PPO
self-play (8 parties/itération, ~58 k transitions/itération, ≈ 9 200 transitions/s de collecte,
4,6 min au total), réseau `hidden=128`.

Tournoi 320 parties, PPO (greedy) au siège 0 contre 7 bots scriptés, 4 workers : **13,3 s**
(24 parties/s, 8 464 SPS).

| Siège | Parties | Placement moyen | 1er | Top-4 |
|---|---:|---:|---:|---:|
| PPO (20 itérations) | 320 | 6,37 | 3,4 % | 17,5 % |
| bots scriptés | 2 240 | 4,23 | 13,8 % | 54,6 % |

Lecture honnête : le PPO s'améliore (non entraîné : ~7,8 de placement moyen sur 16 parties de
contrôle) mais reste **nettement plus faible** que le bot scripté après 4,6 min d'entraînement.
Les replays montrent pourquoi : il thésaurise l'or (> 200 g) et monte peu de niveau. Ce run
valide le pipeline et le débit, pas la force de l'agent.

### 3.5 Données réelles (snapshot `main`, 88 champions) — 2026-12-06

Brut : `docs/perf/bench_real_2026-12-06.jsonl`. Mêmes nombres de steps côté référence et fast ⇒ mêmes parties.

| Config (320 parties, bots scriptés ×8) | Référence `main` | fast | Gain |
|---|---:|---:|---:|
| heuristique, 1 processus | 1 917 SPS | 3 944 SPS | ×2,06 |
| heuristique, 4 workers | — | 14 426 SPS | ×7,5 |
| heuristique, 4 workers, `compute_obs_for=∅` | — | 23 954 SPS | ×12,5 |
| moteur, 4 workers | 621 SPS | 3 009 SPS | ×4,8 |
| collecte PPO self-play (transitions/s, ×8 envs) | 8 514 | 18 810 | ×2,2 |

Entraînement / évaluation sur données réelles : `reports/real_data_training_report.md`.

## 4. Remarques de fidélité relevées en passant (non corrigées ici)

- Le pool de boutique contient des unités spéciales préfixées `TFT17_` (ex.
  `TFT17_DarkStar_FakeUnit` = « Mini Black Hole », `TFT17_IvernMinion`) : les fiches les marquent
  « Jouable : oui » et les bots les achètent. À vérifier contre le vrai jeu (filtre de pool).
- `scripted_action` n'achète jamais pour vendre ni ne réorganise : bancs saturés de doublons 1★.
