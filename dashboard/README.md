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

## XAI — « pourquoi ce choix ? » (optionnel, rétro-compatible)

```bash
.venv/bin/python -m scripts.make_xai_replays     # 3 parties moteur tick -> replays/xai/
.venv/bin/python -m dashboard.serve --open       # liste aussi les sous-dossiers de replays/
```

Les sièges joués par `tft_goat.agent.xai.XaiPolicySeat` enregistrent à **chaque décision**
(PASS compris) : action choisie + probabilité/rang, **top-5 des actions légales** avec leurs
probabilités de politique, **V(s) du critique**, entropie et, pour l'encodeur attention, les
**poids d'attention [CLS] → tokens** (dernière couche, moyenne des têtes ; regroupés par
board/banc/shop/traits/adversaires/global + top-8 tokens nommés).

Format : le schéma reste `tft_goat.replay/1`. Champs ajoutés, tous optionnels :
`replay.xai` (méta : sièges expliqués, checkpoint, type d'encodeur) et
`rounds[i].players[pid].xai` (liste des décisions ; `action_index` relie une décision à
`actions[]`, `null` pour PASS). Un ancien replay n'a pas ces champs : la carte XAI est
simplement masquée.

Viewer : carte « 의사결정 설명 (XAI) » sous la carte joueur. Clic sur une décision (ou ↑/↓)
→ panneau de droite : barres top-5 (action choisie en bleu), courbe V(s) sur toute la partie
(trait fin = chaque décision, points = moyenne par round, bande = round courant ; clic = saut),
attention. Limites : V(s) est le retour façonné attendu par le critique (pas une proba de
victoire) ; l'attention de [CLS] est un indicateur de saillance, pas une attribution causale.
