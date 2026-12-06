# 틱 엔진 기반 셀프 플레이 리그 학습 + 리그 평가 (Set 17, 실데이터)

브랜치 `feat/tick-selfplay` (base `main` @ e16dffd — PR #5 셀프 플레이 리그와 PR #6 틱 엔진 파인튜닝이
둘 다 병합된 상태임을 확인함). 설정 `configs/tick_selfplay.yaml`.

## 결론

- **4.0등 돌파: 예.** 틱 엔진에서 1 대 7 스크립트 봇 1,000판 **3.18등** (± 0.06, Top-4 74.5%, 1등 25.2%).
  출발점인 PR #6 최고 체크포인트는 같은 시드·같은 평가에서 3.94등 (PR #6 보고값 4.03등)이므로
  **0.76등 개선** (표준오차의 약 8배).
- **리그 Elo 1위:** 틱 엔진 혼합 + 라운드 로빈 3,600판 Bradley–Terry Elo **1147** (95% CI 1131~1160),
  출발 모델 1057, 나머지 앵커 3종은 스크립트 봇(1000)과 구분되지 않음 (995~1017).
- **8인 혼합 로비(6모델) 600판:** 평균 3.40등 / Top-4 71.0% — 출발 모델 4.19등.
  4 대 4 라운드 로빈에서는 모든 상대에게 duel 승률 65.6~71.6%.
- **PFSP 작동 확인:** PR #5에서는 단일 계열 풀이라 PFSP 가중치가 사실상 균등했다. 이번에는 이종 앵커
  풀(틱 MLP·휴리스틱 MLP·휴리스틱 셀프플레이·Attention)에서 learner의 duel 승률이 0.48~0.66으로
  벌어졌고, 샘플링 가중치도 0.058~0.133으로 차등화됐다 (아래 표).
- **한계:** 같은 예산의 "리그 없이 스크립트 봇 상대 틱 파인튜닝" 대조군을 이번에 돌리지 않았다.
  가장 가까운 비교는 PR #6 장기 파인튜닝(+6,144판, LR 3e-4 고정, 스크립트 봇 상대: 4.32 → 4.03, −0.29)
  이며, 이번 리그 학습(+6,144판, LR 2e-4 → 5% 감쇠)은 −0.76이다. LR 스케줄도 다르므로 개선분 전체를
  리그 효과로 돌릴 수는 없다.

## 1. 학습 설정

| 항목 | 값 |
|---|---|
| 출발 체크포인트 | `reports/checkpoints/integrated_mlp_ft_engine_long_set17.pt` (PR #6, 틱 4.03등) |
| 전투 resolver | `engine` (틱 엔진, `--combat-resolver tick`과 동일) |
| 예산 | 6,144판 (64 it × 96판), 76분, 약 1.8판/초 (4 vCPU, 워커 3) |
| PPO | lr 2e-4 선형 감쇠(→ 5%), clip 0.2, entropy 0.01, epochs 4, target_kl 0.03 |
| 로비 | 진행 25%까지 learner 2 / frozen 3 / scripted 3, 이후 learner 2 / frozen 4 / scripted 2 |
| 리그 | PFSP (power 2), recent_prob 0.25, max_size 10, 8 it마다 스냅샷 |
| 앵커 (축출 불가) | `tick_long_4.03` (출발점), `mlp_ft_heur` (PR #4), `selfplay_heur` (PR #5), `attention_bc` (PR #4, Attention 인코더) |
| 보상 | 기존 v2 기본값 (placement 1.0, hp_loss 0.5, interest 0.03, excess_gold 0.05 …) |

## 2. 수렴 추이 (`reports/train_logs/tick_selfplay.jsonl`)

| 구간 (it) | 누적 판수 | 리그 로비 learner 평균 등수 | Top-4 | frozen 평균 등수 | 엔트로피 | 1 대 7 중간 평가 (128판) |
|---|---:|---:|---:|---:|---:|---:|
| 1-8 | 768 | 4.04 | 58.5% | 4.54 | 1.96 | — |
| 9-16 | 1536 | 4.02 | 59.7% | 4.46 | 1.96 | 3.88 |
| 17-24 | 2304 | 4.07 | 58.0% | 4.42 | 1.97 | — |
| 25-32 | 3072 | 3.97 | 60.7% | 4.41 | 1.92 | 3.53 |
| 33-40 | 3840 | 3.93 | 60.7% | 4.43 | 1.89 | — |
| 41-48 | 4608 | 3.89 | 60.4% | 4.45 | 1.82 | 3.53 |
| 49-56 | 5376 | 3.96 | 60.5% | 4.34 | 1.84 | — |
| 57-64 | 6144 | 3.88 | 60.3% | 4.36 | 1.81 | 3.14 |

읽는 법: 리그 로비 안의 등수는 상대(풀)가 계속 강해지므로 완만하게만 내려간다 (frozen 평균 등수
4.54 → 4.36 = 풀이 강해짐). 고정 상대인 1 대 7 평가는 3.88 → 3.53 → 3.53 → 3.14로 내려갔다.
마지막 구간은 LR이 거의 0까지 감쇠돼 정책 변화가 작다 (엔트로피 1.96 → 1.81로 완만히 감소, 붕괴 없음).
**완전 수렴이라고 보기는 어렵다:** 마지막 중간 평가에서도 개선이 이어졌으므로 예산을 늘리면 더 오를 여지가 있다.

## 3. 최종 리그 풀과 PFSP (`reports/train_logs/tick_selfplay.league.json`)

| 멤버 | 종류 | 대전 duel 수 | learner 승률 | 샘플링 가중치 |
|---|---|---:|---:|---:|
| tick_long_4.03 | 앵커 (틱 MLP) | 5,768 | 0.554 | 0.098 |
| mlp_ft_heur | 앵커 (휴리스틱 MLP) | 4,016 | 0.640 | 0.064 |
| selfplay_heur | 앵커 (휴리스틱 셀프플레이) | 3,950 | 0.656 | 0.058 |
| attention_bc | 앵커 (Attention) | 4,400 | 0.623 | 0.070 |
| snap_it24 ~ snap_it56 | 스냅샷 | 2,116~4,762 | 0.479~0.528 | 0.110~0.133 |
| snap_it64 | 마지막 스냅샷 | 0 | — | 0.123 |

휴리스틱 계열 앵커는 빨리 "쉬운 상대"가 되어 가중치가 낮아지고, 비슷한 실력의 최근 스냅샷이 가장 자주
뽑힌다 — PFSP가 의도대로 작동한다. 스냅샷 it8, it16은 max_size 10을 넘어 축출됐다.

## 4. 틱 엔진 최종 리그 평가 (`reports/tick_league/eval_league.md`)

환경: 실데이터, resolver `engine`, 정책 샘플링. 총 3,600판 리그 + 2,000판 1 대 7.

### Elo (Bradley–Terry, 스크립트 봇 = 1000)

| 모델 | Elo | 95% CI |
|---|---:|---|
| **tick_selfplay (이번)** | **1147** | 1131 ~ 1160 |
| tick_long (PR #6 출발점) | 1057 | 1043 ~ 1071 |
| attention (PR #4) | 1017 | 1005 ~ 1030 |
| scripted | 1000 | — |
| mlp_ft_heur (PR #4) | 997 | 983 ~ 1009 |
| selfplay_heur (PR #5) | 995 | 982 ~ 1006 |

### 8인 혼합 로비 (6모델, 600판, 회전 배치로 모델당 800좌석)

| 모델 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---:|---:|---:|---:|
| **tick_selfplay** | **3.40 ± 0.07** | 71.0% | 22.0% | 3.4% |
| tick_long | 4.19 ± 0.08 | 56.2% | 15.2% | 11.1% |
| attention | 4.63 ± 0.08 | 46.0% | 10.5% | 12.9% |
| scripted | 4.90 ± 0.08 | 44.2% | 8.8% | 17.0% |
| mlp_ft_heur | 4.90 ± 0.08 | 42.2% | 8.4% | 14.8% |
| selfplay_heur | 4.98 ± 0.08 | 40.2% | 10.1% | 15.9% |

6모델은 8을 나누지 못하므로 `mixed_rotations`로 남는 2좌석을 모델 간에 회전시켜 좌석 수를 맞췄다.

### 4 대 4 라운드 로빈 (쌍당 100판) — tick_selfplay 기준

| 상대 | tick_selfplay 평균 등수 | 상대 평균 등수 | duel 승률 |
|---|---:|---:|---:|
| tick_long | 3.88 | 5.12 | 65.6% |
| selfplay_heur | 3.69 | 5.30 | 70.1% |
| mlp_ft_heur | 3.64 | 5.36 | 71.6% |
| attention | 3.74 | 5.26 | 69.1% |
| scripted | 3.75 | 5.25 | 68.8% |

### 1 대 7 스크립트 봇 (1,000판, 시드 100000 — 이전 보고서들과 동일 시드)

| 모델 | 평균 등수 (±SE) | Top-4 | 1등 | 평균 생존 스테이지 |
|---|---:|---:|---:|---:|
| **tick_selfplay** | **3.18 ± 0.06** | 74.5% | 25.2% | 5.68 |
| tick_long | 3.94 ± 0.07 | 60.3% | 16.6% | 5.38 |

참고로 휴리스틱 resolver 시절 최고 MLP(3.09등)는 틱 엔진에서 4.42등이었다 (PR #6). 이번 모델은 틱
엔진에서 처음으로 휴리스틱 시절 수준의 등수에 도달했다.

## 5. 샘플 리플레이 (`replays/tick_selfplay/`)

틱 엔진, 4모델 × 2좌석 (tick_selfplay / tick_long / attention / selfplay_heur), 시드 7000000~7000002.
대시보드(`dashboard/`)로 재생 가능 (스키마 `tft_goat.replay/1`).

| 파일 | 순위 |
|---|---|
| `tick_mixed_seed7000000.json` | 1·2 tick_selfplay > 3·4 tick_long > attention > selfplay_heur … |
| `tick_mixed_seed7000001.json` | 1 attention > 2 tick_long > 3 attention > 4 tick_selfplay … |
| `tick_mixed_seed7000002.json` | 1 tick_selfplay > 2·3 tick_long > 4 attention … 7 tick_selfplay |

3판은 표본일 뿐이며 성능 판단은 위의 대규모 평가를 따른다.

## 6. 코드 변경

- `configs/tick_selfplay.yaml` — 틱 엔진 리그 학습 설정 (이종 앵커 4종).
- `src/tft_goat/agent/league_eval.py::mixed_rotations` — 모델 수가 8을 나누지 않을 때 좌석 회전으로
  공정한 혼합 로비 구성 (+ 테스트 `tests/test_selfplay_league.py`).
- `scripts/eval_league.py` — 혼합 로비가 `mixed_rotations` 사용.
- `scripts/make_selfplay_replays.py` — `--resolver engine|tick`, `--prefix` 옵션.
- `fast_env/vector_env.py` — resolver 이름 `tick`을 `engine` 별칭으로 허용.
- 체크포인트 `reports/checkpoints/tick_selfplay_set17.pt`, 학습 로그 `reports/train_logs/tick_selfplay.*`.

`pytest` 전체: **307 passed** (로컬, 3분 45초).

## 7. 재현

```bash
.venv/bin/python -m tft_goat.scripts.train --config configs/tick_selfplay.yaml --torch-threads 4
cp runs/tick_selfplay/policy_final.pt reports/checkpoints/tick_selfplay_set17.pt
.venv/bin/python -m scripts.eval_league --resolver engine \
  --model tick_selfplay=reports/checkpoints/tick_selfplay_set17.pt \
  --model tick_long=reports/checkpoints/integrated_mlp_ft_engine_long_set17.pt \
  --model selfplay_heur=reports/checkpoints/selfplay_league_set17.pt \
  --model mlp_ft_heur=reports/checkpoints/integrated_mlp_ft_set17.pt \
  --model attention=reports/checkpoints/integrated_attention_bc_set17.pt \
  --mixed-games 600 --rr-games 100 --vs-scripted-games 1000 \
  --vs-scripted-models tick_selfplay,tick_long --out reports/tick_league
.venv/bin/python -m scripts.make_selfplay_replays --resolver engine --prefix tick_mixed \
  --model tick_selfplay=reports/checkpoints/tick_selfplay_set17.pt \
  --model tick_long=reports/checkpoints/integrated_mlp_ft_engine_long_set17.pt \
  --model attention=reports/checkpoints/integrated_attention_bc_set17.pt \
  --model selfplay_heur=reports/checkpoints/selfplay_league_set17.pt \
  --games 3 --out replays/tick_selfplay
```

## 8. 다음 단계 제안

같은 예산의 무(無)리그 틱 파인튜닝 대조군(같은 LR 스케줄)을 돌리면 개선분 중 리그 효과를 분리할 수 있다.
