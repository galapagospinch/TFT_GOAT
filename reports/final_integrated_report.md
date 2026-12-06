# 최종 통합 리포트: PPO(PR #2) × 고속 시뮬레이션(PR #1) × Attention 인코더(PR #3)

- 작성: 2026-12-06 · 브랜치 `feat/integrated-tft-goat`
- 데이터: CDragon 스냅샷 `data/cdragon/cdragon_17.4.json` (실제로는 `/latest/`, 17.4 이후 패치 · 챔피언 88 / 시너지 44)
- 전투: `HeuristicResolver` (datatft 메타 기반) · 평가 상대: 스크립트 봇 7명 · 하드웨어: 클라우드 VM 4 vCPU, GPU 없음

## 결론

1. **최고 모델은 PR #2 MLP를 고속 환경에서 추가 학습한 버전**이다. 평균 **3.09등**, Top-4 75.1%, 1등 31.9% (1000판). 기존 PR #2 모델을 같은 환경·시드로 다시 잰 값(3.17등)보다 0.09등 좋지만, 표준오차가 ±0.07이라 **통계적으로 뚜렷한 향상은 아니다**.
2. **같은 학습 예산에서는 Attention이 MLP보다 확실히 낫다.** BC 웜스타트 + PPO 3072판으로 똑같이 학습하면 Attention 3.56등, MLP 4.19등이다. 차이 0.63등은 표준오차의 약 6배다. 다만 Attention은 학습 시간이 약 12배(3408초 대 273초) 걸렸다.
3. **PR #1의 "7.5배 고속화"는 PPO 학습 루프에서는 재현되지 않는다.** 실제 학습 경로에서 측정한 이득은 단일 프로세스 기준 1.05~1.19배이고, worker 3개 기준으로는 차이가 없다. 7.5배는 8좌석 관측값을 전부 인코딩하는 `env.step()` 기준 수치다. PR #2의 러너는 이미 관측 인코딩을 생략하고(`step_core`), 병목도 정책 추론과 공통 게임 로직(상점·전투)에 있기 때문이다.
4. `pytest` 결과: **285개 전부 통과**. 스냅샷 기대값 2건을 갱신했고(아래 §4), 통합 테스트 7개와 상점 풀 테스트 1개를 새로 추가했다.

> 주의: 모든 수치는 **스크립트 봇 상대** 기준이다. 실제 사람 상대 실력과는 다르다. 전투도 틱 엔진이 아니라 휴리스틱 resolver로 계산했다.

## 1. 평가 결과 (주인공 1석 vs 스크립트 봇 7석, 1000판, 정책 샘플링, 평가 시드 100000~ 공통)

| 모델 | 인코더 | 학습 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---|---|---:|---:|---:|---:|
| **PR #2 real_v2 + 고속 환경 추가 학습** | MLP | 기존 6048판 + 3072판 | **3.09 ± 0.07** | **75.1%** | **31.9%** | 4.3% |
| PR #2 real_v2 (기존, 통합 환경에서 재평가) | MLP | 6048판 | 3.17 ± 0.07 | 74.2% | 29.4% | 4.0% |
| Attention, BC + PPO | Attention (PR #3) | BC 100판 + 3072판 | 3.56 ± 0.07 | 65.2% | 25.5% | 5.8% |
| MLP, BC + PPO (같은 예산 대조군) | MLP | BC 100판 + 3072판 | 4.19 ± 0.07 | 55.5% | 16.5% | 10.4% |
| 스크립트 봇 (기준선) | — | — | 4.50 | 50.0% | 12.5% | 12.5% |
| 랜덤 (기준선) | — | — | 7.70 | 1.3% | 0.1% | 82.3% |

등수 분포 (1등 → 8등, 판수):

| 모델 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP 추가 학습 | 319 | 172 | 155 | 105 | 90 | 69 | 47 | 43 |
| MLP real_v2 (기존) | 294 | 190 | 139 | 119 | 81 | 77 | 60 | 40 |
| Attention BC+PPO | 255 | 168 | 126 | 103 | 112 | 95 | 83 | 58 |
| MLP BC+PPO | 165 | 156 | 106 | 128 | 105 | 125 | 111 | 104 |

상세 리포트(스테이지별 골드·레벨·리롤 프로필, 학습 곡선)는 `reports/final/eval_*.md` / `.json`에 있다.

### 해석

- **기존 PR #2 수치(3.01등)와의 차이.** PR #2가 보고한 3.01등은 통합 전 환경에서 잰 값이다. 통합 환경에서는 상점 풀 버그를 고쳤기 때문에(§4) 같은 체크포인트도 3.17등이 나온다. 공정하게 비교하려면 같은 환경에서 잰 3.17 → 3.09를 봐야 한다.
- **Attention > MLP (같은 예산).** PR #3의 합성 데이터 결과(Attention 3.31, MLP 3.66)와 같은 방향이 실제 Set 17 데이터에서도 재현됐다. 엔티티 단위 attention이 슬롯 대상 행동(구매·배치)을 구분할 수 있는 반면, MLP는 슬롯을 평균 풀링해서 구분하지 못한다는 기존 가설과 맞는다.
- **BC + PPO 3072판은 처음부터 학습한 PR #2의 6048판보다 약하다.** BC 직후에는 성능이 좋다(Attention 첫 반복 학습 중 3.2등). 그런데 커리큘럼이 스크립트 봇 6명 단계로 넘어가면서 4.3~4.8등으로 떨어졌다가 다시 회복하는 중이었다. 예산을 6048판 이상으로 늘린 Attention 실험이 다음 후보다.

## 2. 속도 측정 (실제 PPO 수집 경로: GameRunner, 학습자 2석 + 스크립트 6석, 실제 데이터)

| 인코더 | workers | TftEnv (판/초) | FastTftEnv (판/초) | 배율 |
|---|---:|---:|---:|---:|
| MLP | 0 (단일 프로세스) | 7.66 | 9.09 | 1.19× |
| Attention | 0 | 2.35 | 2.46 | 1.05× |
| MLP | 3 | 7.50 | 7.23 | 0.96× |
| Attention | 3 | 2.32 | 2.36 | 1.02× |

출처: `scripts/bench_integrated.py` → `reports/final/bench_workers{0,3}.json`. 정책은 무작위 초기화 상태다. 학습된 정책으로 실제 학습할 때 기록된 수집 속도는 MLP 13~16판/초(workers 3)였다.

- 학습 시간 내역 (3072판 기준). MLP는 수집 196초 + 업데이트 62초다. Attention은 수집 690초 + **업데이트 2693초**(CPU, torch 4스레드)다. Attention의 병목은 CPU에서 돌리는 PPO 업데이트이므로, GPU가 있으면 가장 크게 줄어들 부분이다.
- FastTftEnv는 TftEnv와 비트 단위로 같은 결과를 낸다. PPO 러너 경로에서도 관측·마스크·보상·등수가 똑같다는 것을 테스트로 확인했다(`tests/test_integration.py::test_fast_runner_bit_exact_vs_reference`). 따라서 학습 결과의 충실도에는 영향이 없다.

## 3. 통합 내용

| 출처 | 통합된 것 |
|---|---|
| PR #2 | 혼합 로비 PPO 학습기, 보상 셰이핑 v2(YAML 기본값), 벡터 수집, 체크포인트, `evaluate.py` |
| PR #1 | `fast_env/`(FastTftEnv, 벡터 env, 봇 좌석), `dashboard/` 리플레이 뷰어. 상점 RNG 고속 경로 포함 |
| PR #3 | `AttentionActorCritic`, `agent/factory.py`, BC 웜스타트(`agent/bc.py`), `train_vs_bots`/`benchmark_vs_bots` |

새로 추가하거나 변경한 부분:
- `--encoder-type mlp|attention` (= `model.encoder_type`): PR #2 학습기에서 두 인코더를 고를 수 있다. 체크포인트에 `encoder_type`/`model_cfg`를 저장하고, `load_policy`가 맞는 네트워크로 다시 만든다.
- `--fast-env` (= `env.fast`): `EnvSpec(fast=True)`로 GameRunner를 FastTftEnv 위에서 돌린다. `FastTftEnv.step_core`를 추가했고(`TftEnv.step_core`와 대응), 인덱스 기반 합법 행동 마스크를 스크립트 봇에도 넘긴다.
- `bc.games` (YAML): PR #3의 BC 웜스타트를 PR #2 학습기에 붙였다. 재개(`--resume`)할 때는 무시한다.
- `configs/integrated_real.yaml`: 실제 데이터 + 고속 환경 + 보상 v2 + BC 설정 파일.
- 병합 충돌 2건: `env/actions.py`는 양쪽 PR이 같은 EQUIP 수정을 해서 PR #2 버전을 유지했다. `scripts/train.py`는 PR #2 학습기를 기준으로 PR #3의 인코더 선택을 합쳤다.

## 4. 테스트 기대값 갱신 (최신 스냅샷)

| 테스트 | 변경 | 근거 |
|---|---|---|
| `test_traits.py::test_set17_trait_breakpoints_match_real_data` | Anima `(3, 6)` → `(3, 5)` | 커밋된 `/latest/` 스냅샷의 실제 단계값 |
| `test_shop_pool.py::test_real_pool_roster_matches_verified_set17` | **기대값 15/13/13/14/10 유지**, 대신 상점 풀 버그 수정 | 아래 설명 |
| `test_equip_mask.py::test_equip_illegal_without_recipe` | 레시피가 없는 조합을 직접 만들어 테스트 | PR #2에서 합성 데이터의 모든 조합에 레시피가 생겼기 때문 |

**상점 풀 수정 (충실도 문제).** 새 스냅샷에는 상점에서 팔지 않는 기술용 유닛 2개가 `TFT17_` 접두어를 달고 들어 있었다. `TFT17_PrimordianTracker`(1코스트, 시너지 없음, 체력 0)와 `TFT17_MissFortune_TraitClone`(3코스트)이다. 그래서 1코스트 풀이 16, 3코스트 풀이 14로 부풀어 있었다. 이 상태에 테스트 기대값을 맞추면, 시뮬레이션에서 체력 0짜리 유닛이 상점에 뜨는 버그를 테스트가 오히려 정상으로 고정해 버린다. 그래서 `env/shop.py`에서 두 유닛을 제외하고, 플레이 가능한 로스터 15/13/13/14/10(skill `tft-knowledge` 기준)을 유지했다. 제외 여부는 `test_real_pool_excludes_technical_set_units`로 고정했다. Briar는 이전부터 15명 안에 있던 실제 1코스트다.

## 5. 샘플 리플레이 (`replays/integrated/`, 대시보드 스키마 `tft_goat.replay/1`)

| 파일 | 내용 | 주인공 등수 |
|---|---|---:|
| `mlp_ft_vs_scripted_seed3000000.json` | MLP 추가 학습 모델 vs 스크립트 7명 | 3 |
| `mlp_ft_vs_scripted_seed3000001.json` | 〃 | 1 |
| `attention_vs_scripted_seed3000000.json` | Attention 모델 vs 스크립트 7명 | 1 |
| `attention_vs_scripted_seed3000001.json` | 〃 | 1 |
| `scripted_x8_seed3001000.json` | 스크립트 봇 8명 (기준) | — |

열람 방법: `.venv/bin/python -m dashboard.serve --open` 실행 후 파일을 드래그앤드롭한다. 시드 2개짜리 샘플이므로 성능 지표로 읽으면 안 된다.

## 6. 재현

```bash
# 학습 (실제 데이터 · 고속 환경 · BC + PPO)
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --encoder-type attention --torch-threads 4 --out runs/integrated_attn
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --encoder-type mlp --out runs/integrated_mlp
# PR #2 모델 추가 학습
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --out runs/integrated_mlp_ft \
    --resume reports/checkpoints/ppo_real_v2_set17.pt --total-games 9120
# 평가 (1000판, 시드 공통)
.venv/bin/python -m tft_goat.scripts.evaluate --checkpoint reports/checkpoints/integrated_mlp_ft_set17.pt --games 1000 --num-workers 3
# 속도 · 리플레이
.venv/bin/python -m scripts.bench_integrated --games 48 --num-envs 24 --num-workers 0
.venv/bin/python -m scripts.make_integrated_replays --policy mlp_ft=reports/checkpoints/integrated_mlp_ft_set17.pt \
    --policy attention=reports/checkpoints/integrated_attention_bc_set17.pt --games 2
```

체크포인트: `reports/checkpoints/integrated_{mlp_ft,mlp_bc,attention_bc}_set17.pt` · 학습 로그: `reports/train_logs/integrated_*.jsonl`

## 7. 한계와 다음 단계

- 상대가 스크립트 봇뿐이다. 실제 사람 상대 실력은 검증하지 않았다.
- 전투는 휴리스틱 resolver로 계산했다. 틱 엔진이나 surrogate로 다시 평가해야 한다.
- 시드는 1개뿐이다. 학습 시드 간 분산은 측정하지 않았다.
- 다음 후보는 세 가지다.
  - Attention을 6048판 이상 학습한다. GPU가 있으면 업데이트 병목이 줄어든다.
  - Attention에서 BC → PPO로 넘어가는 구간의 성능 하락을 줄인다. 커리큘럼 1단계를 늘리거나 학습률을 낮추는 방법이 있다.
  - 고속화 작업은 정책 추론과 IPC 쪽에 집중한다.
