# 전투 엔진 교차 평가: 휴리스틱 vs 실제 틱 엔진 (Set 17)

브랜치 `feat/combat-engine-eval` (기반: `feat/integrated-tft-goat`, PR #4 — 아직 `main`에 병합되지 않아 그 브랜치에서 분기).
모든 평가: 주인공 1석 vs 스크립트 봇 7석, **구성당 1000판**, 정책 샘플링, 평가 시드 100000~ 공통, 실제 CDragon 컨텐츠, `FastTftEnv`.
이전 리포트의 3.09등(MLP)·3.56등(Attention)과 약간 다른 것은 병렬 환경 수 등 실행 조건 차이로 보이며 표준오차 범위 안이다. 평균 등수 표준오차는 약 ±0.07 (σ≈2.2/√1000). 같은 시드를 쓰므로 모델 간 비교는 그보다 약간 더 정밀하다.

## 요약 (결론 먼저)

1. **기존 모델의 강함은 대부분 휴리스틱 전투의 산물이었다.** 실제 틱 엔진으로 바꾸면 MLP 최고 모델은 3.14 → **4.42등**, Attention 모델은 3.63 → **4.41등**으로 떨어진다. 4.5등이 스크립트 봇과 같은 실력(대칭)이므로, 틱 엔진에서는 두 모델 모두 **스크립트 봇과 거의 같은 수준**이다. 1등 비율은 29% → 12%.
2. **원인: 휴리스틱이 틱 엔진과 거의 맞지 않는다.** 실제 게임에서 나온 전투 16.5만 건을 두 방식으로 모두 풀어 보니, 승자 예측 일치율이 **57%** 뿐이다 (동전 던지기 50%). 틱 엔진은 같은 대진을 다시 돌려도 93% 같은 결과가 나오는 거의 결정적인 시뮬레이터라서, 휴리스틱은 "운"을, 틱 엔진은 "보드 실력"을 평가한다.
3. **모델이 배운 약점: "비싼 1성 유닛을 많이 깔고, 업그레이드와 아이템은 덜 한다."** MLP 모델은 상대 봇보다 보드 총 코스트가 1.6배(11.4 vs 7.2)지만 별 업그레이드 수는 1/4 (0.28 vs 1.18), 아이템은 더 적다 (2.25 vs 2.61). 휴리스틱은 코스트를 선형으로 쳐주지만, 틱 엔진에서 승리를 가장 잘 설명하는 것은 **아이템 수, 유닛 수, 코스트×별** 순이다.
4. **틱 엔진에서 짧게 파인튜닝하면 개선된다 (대조군으로 확인).** MLP 모델을 틱 엔진에서 +3072판 학습하면 틱 성적 4.42 → **4.32등**. 같은 예산을 휴리스틱에서 학습한 대조군은 틱 성적이 오히려 **4.65등**으로 나빠졌다. 즉 같은 학습량이면 엔진 적응 쪽이 0.33등 낫다 (약 3σ). 원래 모델 대비 개선폭(0.10등)은 아직 통계적으로 뚜렷하지 않다.
5. **장기 파인튜닝** (+6144판 추가, LR 고정): 틱 ****4.03**등 / Top-4 59.0% / 1등 17.7%**, 휴리스틱 2.98등. 원래 모델(4.42등) 대비 **0.39등 개선**으로, 표준오차의 약 4배라 통계적으로 뚜렷하다. Top-4는 51% → 59%. 휴리스틱 성적도 떨어지지 않았다 (3.14 → 2.98). 틱 엔진에서 아직 수렴하지 않았으므로 예산을 더 주면 더 오를 여지가 있다.
6. **CombatNet(신경망 surrogate)** 을 틱 엔진 결과로 새로 학습했다. 검증 정확도 **65%** (같은 검증셋에서 휴리스틱 56%). 엔진의 재현 한계(93%)에는 한참 못 미친다. 현재 특징량이 아이템 *개수*만 보고 아이템 종류와 위치를 보지 못하기 때문이다. combatnet 평가는 MLP 5.08등 / Attention 4.43등으로 틱 엔진과 순위가 다르므로, **지금 CombatNet은 틱 엔진의 대용으로 쓰기 이르다.**

> "배치"에 대한 주의: 이 저장소의 틱 엔진은 유닛 위치를 **자동으로** 정한다 (탱커 앞줄 중앙, 딜러 뒷줄 구석, `engine/simulate.py::_build_team`). 에이전트의 행동 공간(43개)에는 위치 지정 행동이 없다. 그래서 여기서 말하는 배치 약점은 **어떤 유닛을 몇 성으로, 어떤 아이템과 함께 필드에 올리는가**(보드 구성)의 약점이다. 위치 선정 학습은 행동 공간 확장이 필요한 별도 작업이다.

## 1. 교차 평가 결과 (1000판씩)

| 모델 | 휴리스틱 | 틱 엔진 | CombatNet(엔진 증류) |
|---|---|---|---|
| `integrated_mlp_ft_set17` (기존 최고) | **3.14** / Top4 74.9% / 1등 29.4% | 4.42 / 51.0% / 11.9% | 5.08 / 41.0% / 11.5% |
| `integrated_attention_bc_set17` | 3.63 / 65.8% / 24.8% | 4.41 / 50.7% / 12.5% | 4.43 / 50.9% / 14.6% |
| MLP + 틱 엔진 파인튜닝 +3072 (`integrated_mlp_ft_engine_set17`) | 2.88 / 79.3% / 34.3% | **4.32** / 52.0% / 14.2% | — |
| MLP + 휴리스틱 파인튜닝 +3072 (대조군, `..._heurctrl_set17`) | 3.04 / 75.2% / 31.5% | 4.65 / 46.5% / 12.7% | — |
| MLP + 틱 엔진 장기 파인튜닝 +6144 추가 (`..._engine_long_set17`) | 2.98 / 77.5% / 33.1% | **4.03** / 59.0% / 17.7% | — |

셀 = 평균 등수 / Top-4 / 1등. 스크립트 봇 자신은 어떤 resolver에서든 대칭상 4.5등이다.

등수 분포 (MLP 기존 최고):

| 등수 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 휴리스틱 | 294 | 197 | 131 | 127 | 85 | 74 | 56 | 36 |
| 틱 엔진 | 119 | 136 | 127 | 128 | 130 | 135 | 125 | 100 |

틱 엔진에서는 분포가 거의 평평하다. 주인공이 봇보다 특별히 낫지 않다는 뜻이다. 평균 생존 라운드도 37.0 → 28.0으로 짧아진다.

## 2. 왜 이렇게 다른가: 전투 16.5만 건 분석

`scripts/combat_cross_eval.py record`로 실제 게임(봇 8명 600판 + 각 모델 주인공 500판)을 **틱 엔진으로** 진행하면서, 모든 전투에 대해 휴리스틱이 줬을 승률도 같이 기록했다.

| 지표 | 값 |
|---|---|
| 기록한 전투 | 164,745 |
| 휴리스틱 vs 틱 엔진 승자 일치율 | **56.7%** |
| 휴리스틱 Brier 점수 (틱 엔진 승패 기준) | 0.244 (항상 0.5를 말하면 0.25) |
| 틱 엔진 자기 일치율 (같은 대진 8회 반복, 다수결 기준) | **93.3%**, 대진의 74%는 8회 모두 같은 결과 |
| CombatNet (엔진 증류) 검증 정확도 | **65.3%** (같은 검증셋에서 휴리스틱 55.5%) |

휴리스틱 보정 곡선: 휴리스틱 확률 0.4~0.5 구간의 실제 엔진 승률은 46%, 0.6~0.7 구간은 61%다. 방향은 맞지만 거의 모든 전투를 0.3~0.7로 본다. 실제 엔진은 대부분 한쪽이 확실히 이기는데, 휴리스틱은 그 차이를 구분하지 못한다.

틱 엔진 승패를 보드 특징 차이로 로지스틱 회귀한 결과 (표준화 계수, 봇 게임 4.7만 건): 아이템 수 **+0.50**, 코스트×별 **+0.42**, 유닛 수 **+0.28**, 활성 시너지 +0.13, 평균 코스트 +0.12, 총 코스트(나머지 고정 시) −0.18. 휴리스틱(`board_strength`)은 아이템 보너스가 작고 코스트를 선형으로 가산한다.

## 3. 배치(보드 구성) 약점

틱 엔진 게임에서 주인공 보드 vs 같은 전투의 상대 봇 보드 (전 라운드 평균):

| 모델 | 유닛 수 | 총 코스트 | 별 업그레이드 수 (Σ(★−1)) | 아이템 | 활성 시너지 단계 | 엔진 전투 승률 | 휴리스틱 기대 승률 |
|---|---|---|---|---|---|---|---|
| MLP 기존 최고 | 6.60 vs 6.55 | **11.4 vs 7.2** | **0.28 vs 1.18** | **2.25 vs 2.61** | 3.07 vs 2.33 | 50.3% | 56.1% |
| Attention | 6.44 vs 6.53 | 7.7 vs 7.2 | 1.88 vs 1.18 | **2.17 vs 2.60** | 2.71 vs 2.33 | 49.7% | 53.3% |
| MLP + 틱 파인튜닝 | 6.77 vs 6.64 | 12.4 vs 7.3 | 0.24 vs 1.21 | 2.37 vs 2.69 | 3.34 vs 2.37 | **54.1%** | 57.9% |

해석:

- **MLP는 "비싼 1성" 전략**을 배웠다. 휴리스틱은 코스트를 그대로 힘으로 쳐 주므로 4~5코 1성을 일찍 올리는 것이 이득이었다. 틱 엔진에서는 그 보너스가 사라진다.
- **두 모델 모두 아이템을 봇보다 적게 단다** (−0.35~−0.43개). 엔진에서 가장 강한 승리 요인이 아이템이다.
- 휴리스틱 기대 승률보다 실제 엔진 승률이 낮다 (MLP −5.8%p, Attention −3.6%p). 모델이 휴리스틱이 과대평가하는 보드를 고르도록 학습되었다는 뜻이다.
- 휴리스틱 대비 엔진에서 가장 손해를 본 유닛 (주인공 보드에 있을 때 엔진 승률 − 휴리스틱 기대치, 표본 150 이상): MLP는 Tahm Kench −0.19, Miss Fortune −0.19, Master Yi −0.18, Diana −0.17, Aurelion Sol −0.15. Attention은 Meepsie −0.24, Aurora −0.22, Bel'Veth −0.20, Milio −0.17. 이 수치는 특정 유닛의 엔진 구현이 약하다는 신호일 수도 있다. 엔진 충실도 점검 목록(`docs/COMBAT_COVERAGE.md`)과 대조해 볼 후보다.
- 틱 엔진 파인튜닝 후 유닛 수와 아이템이 조금 늘고 엔진 전투 승률이 50.3% → 54.1%로 올랐다. 다만 "비싼 1성" 성향은 그대로다 (+3072판으로는 정책 성향이 바뀌지 않았다).

상세 JSON: `reports/combat_eval/an_*.json` (보정 곡선, 스테이지별 승률, 유닛별 잔차).

## 4. 파인튜닝 설정

- 시작점: `integrated_mlp_ft_set17.pt` (9120판 학습). `configs/integrated_real.yaml` 그대로, `--resolver engine`만 변경.
- 단기: `--total-games 12192` (+3072판, 기존 LR 감쇠 스케줄 유지 → 실질 LR ≈ 0.25×3e-4), 약 16분 (3~4.5 판/초).
- 대조군: 같은 명령에 `--resolver heuristic`. 같은 시드(17), 같은 예산.
- 장기: 단기 결과에서 이어 `--total-games 18336` (+6144판), `--set ppo.anneal_lr=false` (LR 3e-4 고정), 시드 23.

## 5. 속도

| resolver | 1000판 평가 (3 workers, 4 vCPU) | 학습 처리량 |
|---|---|---|
| 휴리스틱 | 86~96초 | 약 10 판/초 |
| 틱 엔진 | 260~340초 | 3~4.5 판/초 |
| CombatNet | 94~154초 | — |

틱 엔진은 7대7 전투 1회에 약 3.5ms로, 예상보다 훨씬 싸다 (전투 1회 = 최대 400틱, 0.1초 간격). 그래서 **앞으로의 학습과 평가는 틱 엔진을 기본으로 해도 3~4배 느려질 뿐**이다. 휴리스틱으로 학습한 결과는 틱 엔진에서 거의 이전되지 않으므로, 그렇게 바꾸는 것을 권한다.

## 6. 변경 사항

- `agent/runner.py::EnvSpec`: `resolver`에 `engine`/`tick` (틱 엔진), `combatnet` (= `neural`) 추가.
- `scripts/evaluate.py`: `--combat-resolver heuristic|tick|combatnet`, `--surrogate PATH`.
- `scripts/train.py`: `--resolver`에 `engine`/`tick`/`combatnet` 허용.
- `scripts/combat_cross_eval.py` (신규): `record` (틱 엔진 게임 + 전투별 휴리스틱 확률 기록), `analyze` (일치율, 보정, 유닛 잔차, 보드 구성), `train-net` (게임에서 나온 보드로 CombatNet 학습, 게임 단위 검증 분할, 대칭 증강).
- `tests/test_combat_resolver_select.py` (신규, 6개).
- 체크포인트: `reports/checkpoints/integrated_mlp_ft_engine_set17.pt`, `..._heurctrl_set17.pt`, `..._engine_long_set17.pt`, `combatnet_engine_set17.pt`.

공유 파일(`GameRunner`, `evaluate.py`) 변경은 선택지 추가로만 최소화했다 (self-play 리그 브랜치와의 병합을 쉽게 하기 위해).

## 7. 한계와 다음 단계

- 모든 수치는 **스크립트 봇 상대**다. 사람 상대 실력이 아니다.
- 틱 엔진의 충실도 자체가 아직 검증 중이다 (`docs/COMBAT_COVERAGE.md`, 실제 경기 대비 Spearman +0.44). "틱 엔진 성적 = 진짜 실력"은 아니고, 휴리스틱보다 나은 대리 지표일 뿐이다.
- 다음 단계 제안: (1) 앞으로 학습을 틱 엔진 기본으로 전환하고 예산을 늘리기, (2) 보상 셰이핑의 `star_up`과 아이템 장착 항을 재검토하기, (3) CombatNet 특징량에 아이템 종류를 넣기, (4) 위치 지정 행동 추가는 별도 설계가 필요하다.

## 재현

```bash
# 교차 평가 (모델 × resolver, 1000판)
.venv/bin/python -m tft_goat.scripts.evaluate --checkpoint reports/checkpoints/integrated_mlp_ft_set17.pt \
    --games 1000 --num-workers 3 --combat-resolver tick --out-md reports/combat_eval/integrated_mlp_ft_set17_tick.md \
    --out-json reports/combat_eval/integrated_mlp_ft_set17_tick.json
.venv/bin/python -m tft_goat.scripts.evaluate --checkpoint ... --combat-resolver combatnet \
    --surrogate reports/checkpoints/combatnet_engine_set17.pt
# 전투 기록 + 분석 + CombatNet
.venv/bin/python -m scripts.combat_cross_eval record --scripted-only --games 600 --seed 700000 --out runs/combat/bots_0.pkl
.venv/bin/python -m scripts.combat_cross_eval record --checkpoint reports/checkpoints/integrated_mlp_ft_set17.pt \
    --games 500 --seed 600000 --out runs/combat/mlp_0.pkl
.venv/bin/python -m scripts.combat_cross_eval analyze runs/combat/mlp_0.pkl --json reports/combat_eval/an_mlp.json
.venv/bin/python -m scripts.combat_cross_eval train-net runs/combat/bots_0.pkl runs/combat/mlp_0.pkl runs/combat/attn_0.pkl \
    --epochs 15 --out runs/surrogate/combatnet_engine.pt
# 틱 엔진 파인튜닝 (+3072) / 대조군
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --out runs/ft_engine \
    --resume reports/checkpoints/integrated_mlp_ft_set17.pt --total-games 12192 --resolver engine --seed 17 --eval-every 1000
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --out runs/ft_heur_ctrl \
    --resume reports/checkpoints/integrated_mlp_ft_set17.pt --total-games 12192 --resolver heuristic --seed 17 --eval-every 1000
# 장기
.venv/bin/python -m tft_goat.scripts.train --config configs/integrated_real.yaml --out runs/ft_engine_long \
    --resume reports/checkpoints/integrated_mlp_ft_engine_set17.pt --total-games 18336 --resolver engine --seed 23 \
    --eval-every 1000 --set ppo.anneal_lr=false
```
