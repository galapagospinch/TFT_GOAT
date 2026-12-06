# 정식 Set 17 데이터 학습·평가 리포트 (2026-12-06)

## 요약 (결론 먼저)

- **데이터:** `main`에 커밋된 정식 CDragon 스냅샷(24.2 MB)을 사용했습니다. 챔피언 88 / 시너지 44 / 아이템 687 / 증강 273개입니다. 이전에 fiches로 재구성한 데이터(83 / 44 / 687 / 276)를 대체합니다.
- **차원 재설정:** 챔피언 임베딩 89행(0 = 빈 칸), `traits` 44차원, 관측 7개 텐서(아래 §1), 행동 43개입니다. 네트워크는 로드된 데이터에서 차원을 자동으로 읽어 생성합니다(파라미터 119,228개).
- **학습:** 스크립트 봇 모방(BC) 웜스타트 후 PPO로 7명의 스크립트 봇과 대전했습니다. 1차는 **2,016판**(7.4분), 2차는 **6,016판**(11.7분)입니다.
- **결과(홀드아웃 1,000판, 모든 행이 같은 시드):** PPO 1차 **5.03 ± 0.14위**, BC 단독 5.20위, 스크립트 봇 4.61위, 랜덤 7.60위입니다.
  - 같은 시드로 짝지어 비교하면 PPO는 스크립트 봇보다 **0.41 ± 0.12위 뒤처집니다**. 아직 스크립트 봇을 넘지 못했습니다.
  - 2차(6,016판)는 5.21위로 BC(5.17위)보다 나아지지 않았습니다. 판수를 늘려도 개선되지 않았습니다.
  - 랜덤 봇 7명을 상대로는 PPO가 평균 1.60위, 1위율 71%입니다.
- **원인 진단:** 현재 `ActorCritic`은 상점·벤치·보드 슬롯을 평균 풀링합니다. 그래서 "몇 번 슬롯을 산다/올린다" 같은 슬롯 지정 행동을 구분하기 어렵습니다(BC 모방 정확도가 87~91%에서 멈춤). 보상은 최종 순위 하나뿐이라 희소합니다.
  - 개선책은 슬롯별 인코딩(attention encoder, PR #3)과 보상 셰이핑(PR #2)입니다. 이번 PR과 합치면 바로 다시 학습할 수 있습니다.

| | 1차 (2,016판) | 2차 (6,016판) |
|---|---:|---:|
| BC 데모 | 400판 / 76k 전이, 10 epoch, 정확도 87.0% | 800판 / 153k 전이, 15 epoch, 정확도 91.5% |
| PPO | 32판/iter, entropy 0.01 | 64판/iter, entropy 0.005 |
| PPO greedy vs 7 스크립트 | **5.03 ± 0.14** | 5.21 ± 0.14 |
| BC 단독 vs 7 스크립트 | 5.20 ± 0.14 | 5.17 ± 0.14 |
| 짝지어 비교 PPO − 스크립트 | +0.41 ± 0.12 | +0.60 ± 0.11 |
| PPO vs 7 랜덤 | 1.60 ± 0.07 | 1.55 ± 0.08 |

## 시뮬레이션 속도 (정식 데이터, 4 vCPU)

| 구성 | main 원본 | fast_env | 배율 |
|---|---:|---:|---:|
| 스크립트 봇 320판, 휴리스틱 전투, 1프로세스 | 1,917 SPS | 3,944 SPS | ×2.06 |
| 같은 조건, 4워커 | — | 14,426 SPS | ×7.5 |
| 같은 조건, 4워커 + 관측 생략 | — | 23,954 SPS | ×12.5 |
| 320판, 실제 전투 엔진, 4워커 | 621 SPS | 3,009 SPS | ×4.8 |
| PPO 셀프플레이 데이터 수집 (전이/초) | 8,514 | 18,810 | ×2.2 |

원본 측정 결과는 `docs/perf/bench_real_2026-12-06.jsonl`에 있습니다.

## 데이터 경고 (코드와 무관, 확인 필요)

커밋된 스냅샷은 저장소에 핀 고정된 17.4 검증값과 2군데 다릅니다. CI 주석에 적혀 있듯, `latest`가 더 새 패치를 받아온 것으로 보입니다.

- `tests/test_traits.py`: Anima 단계 (3, 5)인데 검증값은 (3, 6)입니다.
- `tests/test_shop_pool.py`: 1코스트 풀이 16종인데 검증값은 15종입니다. `TFT17_PrimordianTracker`가 상점 풀에 들어와 있습니다.
  - 그 밖에 `TFT17_MissFortune_TraitClone`(3코스트)과 `TFT17_DarkStar_FakeUnit`도 풀에 섞여 있습니다.
- 위 학습은 이 스냅샷을 그대로 사용했습니다. 풀 필터 수정은 게임 규칙을 바꾸는 일이라 이번 PR에서는 하지 않았습니다.

---

# Détail — run 1 (2 016 parties)

Généré par `scripts/train_real.py` — durée totale 7.4 min (4 vCPU, torch 2.15.0+cu132).

## 1. Données et dimensions

- Snapshot : `data/cdragon/cdragon_17.4.json` (24.2 MB), patch 17.4
- Contenu : **88 champions**, 44 traits, 687 items, 273 augments
- Pool de boutique par coût : {1: 16, 2: 13, 3: 14, 4: 14, 5: 10}
- Observation : `bench` (9, 3), `board` (10, 3), `gods` (31,), `opponents` (7, 3), `scalars` (10,), `shop` (5,), `traits` (44,)
- Embedding champions : 89 lignes (0 = vide) · actions : Discrete(43)
- Réseau ActorCritic : 119,228 paramètres (hidden 256)

## 2. Entraînement

**BC** : 400 parties de démonstration du bot scripté (siège 0), 76,462 transitions, 4.5 s de collecte + 6.7 s d'entraînement.

| époque | cross-entropy | précision imitation | MSE valeur |
|---:|---:|---:|---:|
| 1 | 1.0044 | 63.6% | 0.2177 |
| 2 | 0.4832 | 79.3% | 0.1692 |
| 3 | 0.4581 | 80.0% | 0.1553 |
| 4 | 0.4408 | 80.5% | 0.1409 |
| 5 | 0.4236 | 81.0% | 0.1276 |
| 6 | 0.4084 | 81.4% | 0.1148 |
| 7 | 0.3892 | 82.2% | 0.1017 |
| 8 | 0.3658 | 83.6% | 0.0925 |
| 9 | 0.3412 | 85.7% | 0.0849 |
| 10 | 0.3219 | 87.0% | 0.078 |

**PPO** vs 7 bots scriptés : **2016 parties** en 2.2 min (lr 0.0001, entropie 0.01, 16 envs en sous-processus).

| itér. | parties cumulées | placement moyen (entraînement, échantillonné) | entropie | perte valeur |
|---:|---:|---:|---:|---:|
| 1 | 32 | 4.72 | 0.341 | 0.0160 |
| 5 | 160 | 6.09 | 0.326 | 0.0160 |
| 9 | 288 | 4.69 | 0.352 | 0.0143 |
| 13 | 416 | 5.66 | 0.350 | 0.0152 |
| 17 | 544 | 5.28 | 0.354 | 0.0150 |
| 21 | 672 | 5.25 | 0.352 | 0.0142 |
| 25 | 800 | 5.12 | 0.349 | 0.0150 |
| 29 | 928 | 5.28 | 0.337 | 0.0136 |
| 33 | 1056 | 4.88 | 0.333 | 0.0105 |
| 37 | 1184 | 5.62 | 0.345 | 0.0087 |
| 41 | 1312 | 5.19 | 0.342 | 0.0094 |
| 45 | 1440 | 5.97 | 0.343 | 0.0097 |
| 49 | 1568 | 4.88 | 0.348 | 0.0121 |
| 53 | 1696 | 5.12 | 0.341 | 0.0102 |
| 57 | 1824 | 5.00 | 0.349 | 0.0106 |
| 61 | 1952 | 5.12 | 0.370 | 0.0100 |
| 63 | 2016 | 5.44 | 0.380 | 0.0098 |

## 3. Évaluation (seeds tenues à l'écart, mêmes seeds pour chaque ligne)

Siège 0 = politique évaluée ; 7 autres sièges = bots. Placement : 1 = meilleur, hasard = 4,5.

| Politique au siège 0 | Adversaires | Parties | Placement moyen ± IC95 | 1er | Top-4 | Niveau final moyen |
|---|---|---:|---:|---:|---:|---:|
| **PPO final (greedy)** | 7 scriptés | 1000 | 5.03 ± 0.14 | 9.7% | 38.7% | 9.31 |
| PPO final (échantillonné) | 7 scriptés | 1000 | 5.09 ± 0.14 | 7.9% | 38.3% | 9.32 |
| BC seul (avant PPO) | 7 scriptés | 1000 | 5.20 ± 0.14 | 8.2% | 35.8% | 9.43 |
| Réseau non entraîné | 7 scriptés | 1000 | 8.00 ± 0.00 | 0.0% | 0.0% | 8.0 |
| Aléatoire légal | 7 scriptés | 1000 | 7.60 ± 0.06 | 0.2% | 3.0% | 7.58 |
| Bot scripté (référence) | 7 scriptés | 1000 | 4.61 ± 0.14 | 12.4% | 48.0% | 9.58 |
| **PPO final (greedy)** | 7 aléatoires | 1000 | 1.60 ± 0.07 | 71.1% | 95.2% | 9.87 |
| Bot scripté | 7 aléatoires | 1000 | 1.47 ± 0.07 | 78.2% | 96.1% | 9.97 |

Comparaison appariée (même seed) PPO − bot scripté : **+0.41 ± 0.12** places (négatif = PPO meilleur).

Histogramme des placements (1er → 8e) :

- **PPO final (greedy)** : [97, 85, 91, 114, 135, 170, 128, 180]
- BC seul (avant PPO) : [82, 84, 85, 107, 141, 155, 138, 208]
- Bot scripté (référence) : [124, 113, 114, 129, 124, 134, 116, 146]
- Aléatoire légal : [2, 4, 8, 16, 17, 45, 116, 792]

## 4. Débit

- Éval PPO vs scriptés : 30.05 parties/s (4 workers)
- Collecte PPO : voir `collect_s` par itération dans le JSON.

