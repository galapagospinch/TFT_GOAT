# 리그 교차 평가

- 모델: `selfplay` = `reports/checkpoints/selfplay_league_set17.pt`, `mlp_ft` = `reports/checkpoints/integrated_mlp_ft_set17.pt`, `attention` = `reports/checkpoints/integrated_attention_bc_set17.pt`, `scripted` = `스크립트 봇`
- 환경: content `real`, resolver `heuristic`, fast env · 정책 샘플링 · 소요 650초

## Elo (Bradley–Terry, 혼합 + 라운드 로빈 전체 duel, 스크립트 봇 = 1000)

| 모델 | Elo | 95% CI (bootstrap) |
|---|---:|---|
| selfplay | 1181 | 1172 ~ 1192 |
| mlp_ft | 1160 | 1151 ~ 1171 |
| attention | 1100 | 1090 ~ 1110 |
| scripted | 1000 | 1000 ~ 1000 |

## 8인 혼합 로비 (1000판, 모델당 2 좌석)

| 모델 | 좌석 수 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---:|---:|---:|---:|---:|
| selfplay | 2000 | 3.71 ± 0.05 | 64.7% | 19.4% | 5.9% |
| mlp_ft | 2000 | 3.98 ± 0.05 | 60.0% | 15.3% | 6.7% |
| attention | 2000 | 4.62 ± 0.05 | 47.4% | 11.2% | 12.7% |
| scripted | 2000 | 5.69 ± 0.05 | 28.0% | 4.0% | 24.8% |

## 라운드 로빈 (4 대 4, 쌍당 200판)

| A | B | A 평균 등수 | B 평균 등수 | A Top-4 | B Top-4 | A 1등 | B 1등 | A의 duel 승률 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| selfplay | mlp_ft | 4.49 | 4.51 | 49.4% | 50.6% | 13.4% | 11.6% | 50.3% |
| selfplay | attention | 3.99 | 5.01 | 59.4% | 40.6% | 15.4% | 9.6% | 62.7% |
| selfplay | scripted | 3.55 | 5.45 | 68.5% | 31.5% | 20.2% | 4.8% | 73.7% |
| mlp_ft | attention | 4.21 | 4.79 | 55.9% | 44.1% | 12.5% | 12.5% | 57.2% |
| mlp_ft | scripted | 3.62 | 5.38 | 67.4% | 32.6% | 18.8% | 6.2% | 71.9% |
| attention | scripted | 3.94 | 5.06 | 59.8% | 40.2% | 18.1% | 6.9% | 64.0% |

## Duel 승률 행렬 (행 모델이 열 모델보다 높은 등수로 끝난 비율, 전 형식 합산)

| | selfplay | mlp_ft | attention | scripted |
|---|---:|---:|---:|---:|
| selfplay | — | 52.4% | 62.0% | 74.0% |
| mlp_ft | 47.6% | — | 58.0% | 71.6% |
| attention | 38.0% | 42.0% | — | 63.9% |
| scripted | 26.0% | 28.4% | 36.1% | — |

## 1 대 7 스크립트 봇 (기존 3.09등 평가와 같은 시드)

| 모델 | 판수 | 평균 등수 (±SE) | Top-4 | 1등 |
|---|---:|---:|---:|---:|
| selfplay | 1000 | 3.03 ± 0.06 | 76.8% | 31.7% |
| mlp_ft | 1000 | 3.11 ± 0.07 | 74.3% | 32.0% |

