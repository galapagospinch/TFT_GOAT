# Replay viewer

Viewer web autonome (un seul `index.html`, aucune dépendance CDN, aucun build).

```bash
# 1) générer des replays (PPO siège 0 vs 7 bots scriptés + parties 8 bots)
.venv/bin/python -m scripts.fast_ppo_and_replays --iterations 20 --eval-episodes 320 --replays 6
# 2) servir et ouvrir
.venv/bin/python -m dashboard.serve --open      # http://127.0.0.1:8765/
```

Sans serveur : ouvrir `dashboard/index.html` directement dans le navigateur puis glisser-déposer
un ou plusieurs `replays/*.json` (ou bouton « Choisir des fichiers »).

Vue : statistiques multi-replays par type de siège (placement moyen, 1er, top-4, histogramme),
timeline par round (slider, ▶, flèches ←/→), état du lobby (PV, or, niveau, série, dégâts),
combats du round, board/banc (étoiles, objets, coût), traits actifs avec paliers, augments/dieu,
shop de début de round, actions effectives, courbes or/PV/niveau (survol = valeurs, clic = aller
au round, clic légende = masquer), distribution des actions par joueur.

Enregistrer ses propres parties : `dashboard/replay_logger.py` (`ReplayRecorder`, schéma
`tft_goat.replay/1`), branché sur un `fast_env.FastTftEnv` ; ou
`run_episodes_parallel(..., recorder_factory=EpisodeRecorderFactory(seats))`.
