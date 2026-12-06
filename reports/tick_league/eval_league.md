# 리그 교차 평가

- 모델: `tick_selfplay` = `reports/checkpoints/tick_selfplay_set17.pt`, `tick_long` = `reports/checkpoints/integrated_mlp_ft_engine_long_set17.pt`, `selfplay_heur` = `reports/checkpoints/selfplay_league_set17.pt`, `mlp_ft_heur` = `reports/checkpoints/integrated_mlp_ft_set17.pt`, `attention` = `reports/checkpoints/integrated_attention_bc_set17.pt`, `scripted` = `스크립트 봇`
- 환경: content `real`, resolver `engine`, fast env · 정책 샘플링 · 소요 1846초

## Elo (Bradley–Terry, 혼합 + 라운드 로빈 전체 duel, 스크립트 봇 = 1000)

| 모델 | Elo | 95% CI (bootstrap) |
|---|---:|---|
| tick_selfplay | 1147 | 1131 ~ 1160 |
| tick_long | 1057 | 1043 ~ 1071 |
| attention | 1017 | 1005 ~ 1030 |
| scripted | 1000 | 1000 ~ 1000 |
| mlp_ft_heur | 997 | 983 ~ 1009 |
| selfplay_heur | 995 | 982 ~ 1006 |

## 8인 혼합 로비 (600판, 모델당 1.33 좌석)

| 모델 | 좌석 수 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---:|---:|---:|---:|---:|
| tick_selfplay | 800 | 3.40 ± 0.07 | 71.0% | 22.0% | 3.4% |
| tick_long | 800 | 4.19 ± 0.08 | 56.2% | 15.2% | 11.1% |
| attention | 800 | 4.63 ± 0.08 | 46.0% | 10.5% | 12.9% |
| scripted | 800 | 4.90 ± 0.08 | 44.2% | 8.8% | 17.0% |
| mlp_ft_heur | 800 | 4.90 ± 0.08 | 42.2% | 8.4% | 14.8% |
| selfplay_heur | 800 | 4.98 ± 0.08 | 40.2% | 10.1% | 15.9% |

## 라운드 로빈 (4 대 4, 쌍당 100판)

| A | B | A 평균 등수 | B 평균 등수 | A Top-4 | B Top-4 | A 1등 | B 1등 | A의 duel 승률 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tick_selfplay | tick_long | 3.88 | 5.12 | 61.5% | 38.5% | 16.0% | 9.0% | 65.6% |
| tick_selfplay | selfplay_heur | 3.69 | 5.30 | 65.5% | 34.5% | 18.5% | 6.5% | 70.1% |
| tick_selfplay | mlp_ft_heur | 3.64 | 5.36 | 64.8% | 35.2% | 18.2% | 6.8% | 71.6% |
| tick_selfplay | attention | 3.74 | 5.26 | 64.5% | 35.5% | 19.0% | 6.0% | 69.1% |
| tick_selfplay | scripted | 3.75 | 5.25 | 62.0% | 38.0% | 17.8% | 7.2% | 68.8% |
| tick_long | selfplay_heur | 4.06 | 4.94 | 57.2% | 42.8% | 16.8% | 8.2% | 60.9% |
| tick_long | mlp_ft_heur | 4.18 | 4.82 | 55.5% | 44.5% | 15.5% | 9.5% | 58.0% |
| tick_long | attention | 4.36 | 4.64 | 53.5% | 46.5% | 11.5% | 13.5% | 53.4% |
| tick_long | scripted | 4.20 | 4.80 | 54.0% | 46.0% | 14.8% | 10.2% | 57.5% |
| selfplay_heur | mlp_ft_heur | 4.49 | 4.51 | 50.2% | 49.8% | 14.5% | 10.5% | 50.2% |
| selfplay_heur | attention | 4.59 | 4.41 | 48.8% | 51.2% | 11.8% | 13.2% | 47.8% |
| selfplay_heur | scripted | 4.42 | 4.58 | 50.2% | 49.8% | 12.5% | 12.5% | 51.9% |
| mlp_ft_heur | attention | 4.58 | 4.42 | 49.0% | 51.0% | 12.5% | 12.5% | 48.1% |
| mlp_ft_heur | scripted | 4.50 | 4.50 | 49.5% | 50.5% | 11.8% | 13.2% | 50.1% |
| attention | scripted | 4.46 | 4.54 | 50.2% | 49.8% | 13.0% | 12.0% | 51.1% |

## Duel 승률 행렬 (행 모델이 열 모델보다 높은 등수로 끝난 비율, 전 형식 합산)

| | tick_selfplay | tick_long | selfplay_heur | mlp_ft_heur | attention | scripted |
|---|---:|---:|---:|---:|---:|---:|
| tick_selfplay | — | 63.7% | 69.9% | 70.6% | 68.6% | 68.4% |
| tick_long | 36.3% | — | 60.2% | 59.0% | 54.7% | 58.3% |
| selfplay_heur | 30.1% | 39.8% | — | 48.9% | 46.5% | 51.1% |
| mlp_ft_heur | 29.4% | 41.0% | 51.1% | — | 47.2% | 49.6% |
| attention | 31.4% | 45.3% | 53.5% | 52.8% | — | 52.1% |
| scripted | 31.6% | 41.7% | 48.9% | 50.4% | 47.9% | — |

## 1 대 7 스크립트 봇 (기존 3.09등 평가와 같은 시드)

| 모델 | 판수 | 평균 등수 (±SE) | Top-4 | 1등 |
|---|---:|---:|---:|---:|
| tick_selfplay | 1000 | 3.18 ± 0.06 | 74.5% | 25.2% |
| tick_long | 1000 | 3.94 ± 0.07 | 60.3% | 16.6% |

