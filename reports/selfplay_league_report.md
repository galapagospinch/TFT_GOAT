# Self-Play 리그 학습 리포트 (Fictitious Self-Play / PFSP)

- 작성: 2026-12-06 · 브랜치 `feat/selfplay-league` (분기점: `feat/integrated-tft-goat`, PR #4는 아직 `main`에 병합되지 않음)
- 출발점: `reports/checkpoints/integrated_mlp_ft_set17.pt` (1 대 7 스크립트 봇 3.09등)
- 데이터: CDragon 스냅샷 `data/cdragon/cdragon_17.4.json` · 전투: `HeuristicResolver` · FastTftEnv · CPU 4 vCPU, GPU 없음
- 결과 체크포인트: `reports/checkpoints/selfplay_league_set17.pt`

## 결론

1. **Self-play 모델이 리그 전체에서 1위다. 다만 기존 3.09 모델보다 앞선 폭은 작다.** Elo(스크립트 봇 = 1000)는 self-play **1181**, 기존 MLP **1160**, Attention **1100**이다. 8인 혼합 로비 1000판에서도 평균 등수 3.71 대 3.98로 앞선다.
2. **4 대 4 직접 대결에서는 차이가 없다.** Self-play와 기존 MLP를 200판 맞붙이면 평균 등수 4.49 대 4.51, duel 승률 50.3%다. 학습 중 측정한 기존 모델(앵커) 상대 duel 승률도 6,144판 내내 51%였다. Self-play가 기존 모델을 **확실히 넘어섰다고 볼 근거는 없다.**
3. **스크립트 봇 상대 성능은 떨어지지 않았다.** 1 대 7 평가(1000판, 이전과 같은 시드)에서 self-play **3.03 ± 0.06등**, 기존 모델 3.11 ± 0.07등이다(이번 실행에서 다시 잰 값). 차이는 표준오차 안이다. 스크립트 봇 비중을 줄여도 대(對)봇 실력은 유지됐다는 뜻이다.
4. **Attention 모델은 리그에서 가장 약한 학습 모델이다(Elo 1100).** 1 대 7 평가에서 3.56등이었던 결과와 순서가 같다. 그래도 스크립트 봇은 모든 형식에서 이긴다.
5. `pytest` 결과는 §6에 있다. 새 테스트 15개를 추가했다(`tests/test_selfplay_league.py`).

> 주의: 모든 상대는 **이 프로젝트 안의 모델과 스크립트 봇**이다. 실제 사람 상대 실력은 검증하지 않았다. 전투는 틱 엔진이 아니라 휴리스틱 resolver로 계산했다. 학습 시드는 1개다.

## 1. 리그 교차 평가 (`scripts/eval_league.py`, 정책 샘플링, 총 2,200판 + 1v7 2,000판)

### Elo (Bradley–Terry 최대우도, 혼합 + 라운드 로빈의 모든 duel, 스크립트 봇 = 1000)

| 모델 | Elo | 95% CI (게임 단위 bootstrap 200회) |
|---|---:|---|
| **selfplay** (이번 학습) | **1181** | 1172 ~ 1192 |
| mlp_ft (기존 3.09) | 1160 | 1151 ~ 1171 |
| attention (BC+PPO 3072판) | 1100 | 1090 ~ 1110 |
| scripted | 1000 | (기준) |

Elo 21점 차이는 duel 기대 승률로 약 53%다. 두 구간이 거의 맞닿아 있으므로 **작은 차이**로 읽어야 한다.

### 8인 혼합 로비 (1000판, 모델당 2좌석, 좌석 위치는 매 판 무작위)

| 모델 | 좌석 수 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---:|---:|---:|---:|---:|
| **selfplay** | 2000 | **3.71 ± 0.05** | **64.7%** | **19.4%** | 5.9% |
| mlp_ft | 2000 | 3.98 ± 0.05 | 60.0% | 15.3% | 6.7% |
| attention | 2000 | 4.62 ± 0.05 | 47.4% | 11.2% | 12.7% |
| scripted | 2000 | 5.69 ± 0.05 | 28.0% | 4.0% | 24.8% |

기준값: 실력이 모두 같다면 평균 4.50등, Top-4 50%, 1등 12.5%다.

### 라운드 로빈 (모든 쌍, 4 대 4, 쌍당 200판)

| A | B | A 평균 등수 | B 평균 등수 | A Top-4 | B Top-4 | A 1등 | B 1등 | A의 duel 승률 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| selfplay | mlp_ft | 4.49 | 4.51 | 49.4% | 50.6% | 13.4% | 11.6% | 50.3% |
| selfplay | attention | 3.99 | 5.01 | 59.4% | 40.6% | 15.4% | 9.6% | 62.7% |
| selfplay | scripted | 3.55 | 5.45 | 68.5% | 31.5% | 20.2% | 4.8% | 73.7% |
| mlp_ft | attention | 4.21 | 4.79 | 55.9% | 44.1% | 12.5% | 12.5% | 57.2% |
| mlp_ft | scripted | 3.62 | 5.38 | 67.4% | 32.6% | 18.8% | 6.2% | 71.9% |
| attention | scripted | 3.94 | 5.06 | 59.8% | 40.2% | 18.1% | 6.9% | 64.0% |

### Duel 승률 행렬 (행 모델이 열 모델보다 높은 등수로 끝난 비율, 혼합 + 라운드 로빈 합산)

| | selfplay | mlp_ft | attention | scripted |
|---|---:|---:|---:|---:|
| selfplay | — | 52.4% | 62.0% | 74.0% |
| mlp_ft | 47.6% | — | 58.0% | 71.6% |
| attention | 38.0% | 42.0% | — | 63.9% |
| scripted | 26.0% | 28.4% | 36.1% | — |

### 1 대 7 스크립트 봇 (1000판, 평가 시드 100000~, 이전 리포트와 같은 시드)

| 모델 | 평균 등수 (±SE) | Top-4 | 1등 |
|---|---:|---:|---:|
| **selfplay** | **3.03 ± 0.06** | **76.8%** | 31.7% |
| mlp_ft (이번 실행에서 다시 잼) | 3.11 ± 0.07 | 74.3% | 32.0% |
| mlp_ft (이전 리포트) | 3.09 ± 0.07 | 75.1% | 31.9% |

정책을 샘플링으로 돌리기 때문에, 같은 체크포인트·같은 시드여도 실행마다 ±0.02 정도 달라진다(3.09 → 3.11).

### 해석

- **혼합 로비와 4 대 4의 결과가 다른 이유.** 혼합 로비에서 self-play가 앞서는 차이(3.71 대 3.98)의 대부분은 **약한 상대(스크립트 봇·attention)를 더 잘 잡아먹는 능력**에서 나온다. duel 승률이 스크립트 봇 상대 74.0% 대 71.6%, attention 상대 62.0% 대 58.0%다. 둘끼리만 붙으면 50.3%로 동률이다. 즉 self-play로 **기존 모델을 직접 공략하는 법은 배우지 못했고**, 혼합된 상대에 대한 일반적인 견고함이 조금 늘었다.
- **스크립트 봇 과적합은 "깨졌다"고 하기 어렵다.** 학습 로비를 스크립트 2명 + 과거 버전 4명으로 바꿨는데도 대(對)봇 성능은 그대로(3.03)이고, 리그 상대 성능은 조금 올랐다. 그러나 이 리그는 모두 같은 계열(같은 출발점의 MLP)이라 전략 다양성이 낮다. PFSP 가중치가 학습 내내 거의 균등했던 것(모든 멤버 상대 승률 49~52%)이 그 증거다. **이기기 어려운 상대가 없었기 때문에 우선순위 샘플링이 할 일이 없었다.**

## 2. 학습 (`configs/selfplay.yaml`)

| 항목 | 값 |
|---|---|
| 출발 가중치 | `integrated_mlp_ft_set17.pt` (`run.init_from`: 가중치만 로드, 옵티마이저·카운터는 0부터) |
| 예산 | **6,144판** (64 iteration × 96판), lr 1e-4 (선형 감소), entropy 0.01, 보상 셰이핑 v2 |
| 로비 (0~25%) | learner 2 + 과거 버전 3 + 스크립트 3 |
| 로비 (25~100%) | learner 2 + 과거 버전 4 + 스크립트 2 |
| 과거 버전 풀 | 앵커 = 출발 체크포인트(제거되지 않음) + 8 iteration(768판)마다 스냅샷, 최대 8개, 가장 오래된 스냅샷부터 제거 |
| 샘플링 | PFSP `(1 − p_win)^2` + 25%는 가장 최근 스냅샷 |
| 소요 시간 | 1,596초 (수집 1,446초 + 업데이트 96초 + 중간 평가) |

학습 곡선 (8 iteration 평균):

| iteration | 누적 판수 | 로비 L/F/S | learner 평균 등수 | 과거 버전 평균 등수 | 스크립트 평균 등수 | 중간 평가 vs 스크립트 7명 (128판) |
|---|---:|---|---:|---:|---:|---:|
| 1–8 | 768 | 2/3/3 | 3.84 | 3.82 | 5.62 | — |
| 9–16 | 1,536 | 2/3/3 | 3.77 | 3.80 | 5.68 | 3.14 |
| 17–24 | 2,304 | 2/4/2 | 4.01 | 4.04 | 5.92 | — |
| 25–32 | 3,072 | 2/4/2 | 3.88 | 4.07 | 5.98 | 2.71 |
| 33–40 | 3,840 | 2/4/2 | 4.00 | 4.03 | 5.94 | — |
| 41–48 | 4,608 | 2/4/2 | 3.96 | 4.07 | 5.89 | 3.16 |
| 49–56 | 5,376 | 2/4/2 | 3.95 | 4.03 | 6.00 | — |
| 57–64 | 6,144 | 2/4/2 | 3.90 | 4.02 | 6.07 | 2.85 |

128판짜리 중간 평가는 표준오차가 약 ±0.19라서 노이즈가 크다. 최종 판단에는 위의 1000판 평가를 쓴다. 학습 내내 스크립트 봇의 평균 등수가 5.6 → 6.1로 나빠졌다. 학습 모델과 과거 버전이 함께 봇을 더 강하게 밀어낸다는 뜻이다.

최종 리그 상태 (`reports/train_logs/selfplay_league.league.json`):

| 멤버 | 앵커 | learner와 duel 수 | learner 승률 | 샘플링 가중치 |
|---|:-:|---:|---:|---:|
| mlp_ft_3.09 | ✓ | 11,790 | 51.3% | 0.12 |
| snap_it16 | | 7,204 | 51.1% | 0.12 |
| snap_it24 | | 5,532 | 50.7% | 0.12 |
| snap_it32 | | 4,822 | 49.4% | 0.13 |
| snap_it40 | | 3,542 | 50.4% | 0.13 |
| snap_it48 | | 2,830 | 49.8% | 0.13 |
| snap_it56 | | 2,102 | 51.5% | 0.12 |
| snap_it64 | | 0 | — | 0.13 |

(`snap_it8`은 풀 크기 제한 8에 걸려 제거됐다.)

**속도.** 리그 로비에서는 수집 속도가 약 4~6판/초로, 스크립트 위주 로비(13~16판/초)보다 느리다. 한 판에 신경망 좌석이 2개에서 6개로 늘었고, 과거 버전마다 따로 forward를 돌리기 때문이다. 병목은 메인 프로세스의 추론이다(워커는 대기 상태).

## 3. 구현

| 파일 | 내용 |
|---|---|
| `src/tft_goat/agent/league.py` | `LeaguePool`: 앵커(제거 안 됨)와 주기적 스냅샷, `uniform`(고전 FSP) / `pfsp` / `recent` 샘플링, learner 대 멤버 duel 기록(`record`), 스냅샷 디스크 저장, `league.json` 인덱스. `FrozenPool`과 같은 인터페이스라 `play_games`는 수정 없이 사용한다 |
| `src/tft_goat/agent/league_eval.py` | 한 판을 좌석 쌍 duel로 분해, 같은 모델끼리의 duel 제외, Bradley–Terry MM 적합 → Elo, bootstrap 신뢰구간, 혼합 로비·라운드 로빈 로비 구성 |
| `src/tft_goat/scripts/train.py` | `league.enabled`이면 `LeaguePool` 사용(`league.init_pool`에 지정한 체크포인트를 앵커로 로드), 매 iteration `record`, 스냅샷 저장, 로그에 `league`와 `frozen_mean_placement` 기록. 새 옵션 `run.init_from` / `--init-from`(가중치만 로드, `--resume`과 동시 사용 불가) |
| `src/tft_goat/agent/collect.py` | `play_games(frozen_ids_fn=...)`: 평가용으로 frozen 좌석의 모델을 고정 지정 |
| `src/tft_goat/agent/train_config.py` | `league` 기본값과 검증 |
| `configs/selfplay.yaml` | 이번 실행 설정 |
| `scripts/eval_league.py` | 혼합 로비 + 라운드 로빈 + (선택) 1 대 7 평가, Elo 계산, JSON·Markdown 출력 |
| `scripts/make_selfplay_replays.py` | 혼합 로비 리플레이(대시보드 스키마 `tft_goat.replay/1`) |

**Elo 계산 방식.** 8인 한 판을 서로 다른 모델 좌석 쌍의 duel로 나눈다(높은 등수가 승리, TFT에는 동순위가 없다). 같은 모델끼리의 duel은 뺀다. 전체 duel에 Bradley–Terry 모델을 최대우도로 맞추고(Hunter 2004 MM 알고리즘), `400·log10` 척도로 바꿔 스크립트 봇을 1000에 고정한다. 순차 Elo와 달리 게임 순서에 영향을 받지 않는다. 신뢰구간은 게임 단위로 다시 뽑는 bootstrap이다. 같은 판 안의 duel끼리 상관이 있어서 게임 단위로 뽑았다.

## 4. 샘플 리플레이 (`replays/selfplay/`)

혼합 로비(player_0–1 = selfplay, 2–3 = mlp_ft, 4–5 = attention, 6–7 = 스크립트 봇) 3판이다. 열람 방법: `.venv/bin/python -m dashboard.serve --open` 실행 후 파일을 드래그앤드롭한다. 3판짜리 샘플이므로 성능 지표로 읽으면 안 된다.

| 파일 | 최종 순위 (1등 → 8등) |
|---|---|
| `league_mixed_seed7000000.json` | mlp_ft > attention > mlp_ft > selfplay > scripted > selfplay > scripted > attention |
| `league_mixed_seed7000001.json` | mlp_ft > attention > scripted > selfplay > mlp_ft > attention > selfplay > scripted |
| `league_mixed_seed7000002.json` | attention > scripted > selfplay > attention > selfplay > mlp_ft > scripted > mlp_ft |

이 3판에서는 self-play 모델이 1등을 하지 못했다. 1000판 평균(§1)과 다른 결과로, 3판 표본의 노이즈가 얼마나 큰지 보여 준다.

## 5. 재현

```bash
# 학습 (6,144판, 약 27분 / 4 vCPU)
.venv/bin/python -m tft_goat.scripts.train --config configs/selfplay.yaml
cp runs/selfplay_league/policy_final.pt reports/checkpoints/selfplay_league_set17.pt
# 리그 평가 (혼합 1000판 + 라운드 로빈 6쌍 × 200판 + 1v7 2 × 1000판, 약 11분)
.venv/bin/python -m scripts.eval_league \
    --model selfplay=reports/checkpoints/selfplay_league_set17.pt \
    --model mlp_ft=reports/checkpoints/integrated_mlp_ft_set17.pt \
    --model attention=reports/checkpoints/integrated_attention_bc_set17.pt \
    --mixed-games 1000 --rr-games 200 --vs-scripted-games 1000 --vs-scripted-models selfplay,mlp_ft \
    --torch-threads 2 --out reports/league
# 리플레이
.venv/bin/python -m scripts.make_selfplay_replays --model selfplay=reports/checkpoints/selfplay_league_set17.pt \
    --model mlp_ft=reports/checkpoints/integrated_mlp_ft_set17.pt \
    --model attention=reports/checkpoints/integrated_attention_bc_set17.pt --games 3
```

산출물: `reports/league/eval_league.{md,json}` · 학습 로그 `reports/train_logs/selfplay_league.{jsonl,config.yaml,league.json}` · 스냅샷은 `runs/selfplay_league/league/`(git 제외)

## 6. 테스트

- `.venv/bin/python -m pytest -q`: **300개 전부 통과** (175초). 기존 285개에 새 테스트 15개를 더했다.
- `tests/test_selfplay_league.py`가 확인하는 것:
  - 앵커는 제거되지 않고, 가장 오래된 스냅샷부터 제거된다.
  - 스냅샷은 학습 중인 가중치와 분리된 복사본이다.
  - duel 집계가 정확하다.
  - PFSP는 이기기 어려운 멤버를 더 자주 뽑는다. uniform과 recent 샘플링도 동작한다.
  - Bradley–Terry가 알려진 Elo(1000/1200/1400)를 ±2 이내로 복원한다. 같은 모델끼리의 duel은 제외된다. 실력이 같으면 Elo도 같다.
  - 로비 구성 헬퍼가 올바르게 동작한다. 평가용 frozen 좌석이 지정한 모델로 고정된다.
  - 리그를 켠 학습이 `--init-from`부터 `league.json`과 스냅샷 생성까지 끝까지 돈다.
  - `init_from`과 `resume`은 함께 쓸 수 없고, 잘못된 샘플링 값은 거부된다.
  - `configs/selfplay.yaml`이 유효하다.
  - `eval_league` 스크립트가 처음부터 끝까지 실행된다(합성 컨텐츠).

## 7. 한계와 다음 단계

- **리그의 다양성이 부족하다.** 모든 멤버가 같은 출발점에서 나온 MLP라서 PFSP가 거의 균등하게 샘플링했다. 다음 후보는 다음과 같다.
  - Attention 모델과 다른 보상 설정으로 학습한 모델을 **앵커로 추가**한다. 이번에는 평가 대상과 겹치지 않도록 일부러 넣지 않았다.
  - AlphaStar 방식의 **exploiter**를 둔다. 현재 main 에이전트만 이기도록 따로 학습하는 에이전트다.
- **예산.** 6,144판으로는 직접 대결 기준 향상이 나오지 않았다. 리그 학습은 보통 훨씬 긴 학습이 필요하다. 다만 이 VM에서는 4~6판/초라서 비용이 크다. 과거 버전 forward를 한 번에 묶어 처리하거나 GPU를 쓰면 빨라진다.
- 사람 상대 실력, 틱 엔진 전투, 학습 시드 간 분산은 측정하지 않았다.
