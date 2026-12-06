# Attention 3.0등 돌파 도전: BC → PPO 전환 안정화 (KL-regularized PPO)

- 작성: 2026-12-06 · 브랜치 `feat/attention-kl-ppo` (기반: `feat/integrated-tft-goat` = PR #4, 미병합)
- 데이터: CDragon 스냅샷 `data/cdragon/cdragon_17.4.json` (실제 Set 17) · 전투: `HeuristicResolver` · `--fast-env`
- 하드웨어: 클라우드 VM 4 vCPU, GPU 없음 (torch 4스레드, 수집 worker 3)

## 결론

1. **3.0등 돌파는 못 했다.** 최종 모델(BC + PPO 9,216판)은 1,000판 공정 평가에서 **3.05 ± 0.07등**, Top-4 75.4%, 1등 33.0%다. 95% 신뢰구간 [2.92, 3.18]이 3.0을 포함하므로 "돌파"라고 말할 수 없다.
2. **Attention이 처음으로 기존 최고 MLP(3.09등)와 같은 수준에 도달했다.** 차이 0.03등은 표준오차(±0.07) 안이므로 통계적으로 동률이다. 총 학습량도 9,216판 대 9,120판으로 거의 같다.
3. **요청하신 6,144판 예산(6,336판 = 크리틱 워밍업 192판 + PPO 6,144판)에서는 3.75등**으로, 기존 Attention(3,072판, 3.56등)보다 오히려 0.19등 나빴다. 3.05등은 남은 시간으로 9,216판까지 이어서 학습한 결과다.
4. **KL 안정화 자체의 효과는 확인되지 않았다.** 데이터를 보면 "BC → PPO 전환 시 성능 하락"의 원인은 망각이 아니었다. BC 단독 정책은 이미 스크립트 봇 수준(4.69등, 128판)이었다. 학습 곡선에서 보이던 급락은 커리큘럼이 "스크립트 3 + 랜덤 3" 로비에서 "스크립트 6" 로비로 바뀌는 시점의 난이도 변화였다. 강한 KL(β 0.5)은 정책을 BC 수준에 묶어 두기만 했다(§3).
5. `pytest` 전체 통과 (§6).

> 주의: 모든 수치는 **스크립트 봇 7명 상대** 기준이며 실제 사람 상대 실력이 아니다. 학습 시드는 1개뿐이다.

## 1. 최종 비교표 (주인공 1석 vs 스크립트 봇 7석, 1,000판, 정책 샘플링, 평가 시드 100000~ 공통)

| 모델 | 인코더 | 학습 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |
|---|---|---|---:|---:|---:|---:|
| **Attention + KL 안정화, 연장 (최종)** | Attention | BC 100판 + 9,216판 | **3.05 ± 0.07** | **75.4%** | **33.0%** | 3.8% |
| PR #2 real_v2 + 고속 환경 추가 학습 (기존 최고) | MLP | 6,048판 + 3,072판 | 3.09 ± 0.07 | 75.1% | 31.9% | 4.3% |
| Attention + KL 안정화, 연장 (자동 저장 최고 체크포인트, it 88) | Attention | BC 100판 + 8,448판 | 3.19 ± 0.07 | 73.3% | 30.9% | 4.3% |
| Attention BC + PPO (기존, PR #4) | Attention | BC 100판 + 3,072판 | 3.56 ± 0.07 | 65.2% | 25.5% | 5.8% |
| **Attention + KL 안정화, 요청 예산** | Attention | BC 100판 + 6,336판 | 3.75 ± 0.07 | 64.6% | 20.9% | 8.1% |
| BC 단독 (PPO 전) | Attention | BC 100판 | 4.69 (128판만) | 47% | 9% | — |
| 스크립트 봇 (기준선) | — | — | 4.50 | 50.0% | 12.5% | 12.5% |

등수 분포 (1등 → 8등, 판수):

| 모델 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention KL 연장 (최종) | 330 | 179 | 125 | 120 | 91 | 70 | 47 | 38 |
| Attention KL 연장 (최고 체크포인트 it 88) | 309 | 169 | 149 | 106 | 84 | 72 | 68 | 43 |
| MLP 추가 학습 (기존 최고) | 319 | 172 | 155 | 105 | 90 | 69 | 47 | 43 |
| Attention KL 6,336판 | 209 | 165 | 130 | 142 | 108 | 91 | 74 | 81 |

상세(스테이지별 골드·레벨·리롤 프로필): `reports/attention_kl/eval_attn_kl{,_9216_final,_9216_best}.{md,json}`. 기존 행은 `reports/final/eval_*.json`에서 그대로 가져왔다(같은 평가 스크립트·시드).

### 최고 체크포인트 자동 저장에 대해

학습 중 평가(128판, 고정 시드 900000~)로 고른 최고 체크포인트(it 88, 학습 중 2.91등)는 1,000판 공정 평가에서 3.19등이었다. 반면 마지막 체크포인트(it 96, 학습 중 3.05등)는 3.05등이었다. 128판 평가는 표준오차가 약 ±0.19라서, 여러 번 잰 값 중 최솟값을 고르면 운 좋은 측정이 뽑힌다(winner's curse). 이 때문에 최종 비교에는 두 체크포인트를 모두 1,000판으로 다시 재서 넣었다. 기능 자체(`run.save_best`)는 동작하지만, 선택 기준으로 쓰려면 평가 판수를 512판 이상으로 늘려야 한다.

## 2. 구현 (BC → PPO 전환 안정화)

새 모듈 `src/tft_goat/agent/kl_ppo.py`, YAML 섹션 `kl:`. 기본값은 전부 꺼져 있어 기존 설정의 동작은 바뀌지 않는다.

| 장치 | 동작 | 설정 키 |
|---|---|---|
| (a) 크리틱 단독 워밍업 | 처음 N회 반복 동안 `value_head`만 학습한다. 나머지 파라미터는 `requires_grad=False`로 고정한다(`PolicyFreeze`). 이 구간에서는 GAE λ=1(몬테카를로 리턴)을 쓴다. BC 크리틱은 placement만 보고 학습했지만 PPO는 보상 셰이핑 v2를 쓰기 때문에, 처음 몇 번의 어드밴티지가 틀리는 것을 막기 위해서다. | `kl.critic_warmup_iters`, `kl.critic_warmup_lr` |
| (b) KL 정규화 PPO | loss에 β_t·KL(π_BC ‖ π_θ)를 더한다. 합법 행동에 대해서만 정확한 범주형 KL을 계산한다. π_BC는 BC 직후의 고정 복사본이며, 그 log-prob는 반복마다 한 번만 계산한다(forward만, 약 +8% 비용). β는 `coef`에서 `coef_end`까지 `decay_until` 지점까지 선형으로 줄어든다. | `kl.coef`, `kl.coef_end`, `kl.decay_until` |
| (c) LR 워밍업 | PPO 시작부터 LR을 10% → 100%로 선형 증가시킨다(기존 선형 감쇠와 곱해진다). | `kl.lr_warmup` |
| 평가·저장 | `run.eval_at_start`(BC 직후 평가 = 곡선의 시작점), `run.eval_fixed_seed`(매 평가에 같은 시드), `run.save_best`(`policy_best.pt`), BC 직후 `policy_bc.pt` 저장 | `run.*` |

변경 파일: `agent/kl_ppo.py`(신규), `agent/ppo.py`(`ref_logp`/`kl_coef`/`critic_only` 키워드 추가, 기본값이면 기존과 같은 경로), `scripts/train.py`, `agent/train_config.py`, `scripts/evaluate.py`(학습 표에서 시작점 행 제외), `configs/attention_kl_ppo.yaml`, `scripts/plot_attention_kl.py`, `tests/test_kl_ppo.py`.

## 3. 학습 곡선 (BC → PPO 전환 구간 포함)

![learning curve](attention_kl/learning_curve.png)

위: 학습 로비 안 learner 평균 등수. 가운데: 스크립트 봇 7명 상대 평가(128판, 고정 시드. 기존 Attention은 64판, 시드가 매번 다름). 아래: 정책 엔트로피. 모두 y축이 낮을수록 좋다(엔트로피 제외).

| 실행 | 설정 | 결과 |
|---|---|---|
| v1 (중단) | β 0.5 → 0.02 (60% 구간), entropy 0.003 | 2,400판까지 평가 4.69 → 5.27 → 4.90 → 5.14등. 엔트로피 0.25로 고정. BC 수준에서 벗어나지 못해 **2,400판에서 중단**하고 v2로 다시 시작했다. 로그: `reports/train_logs/attention_kl_v1_strong.jsonl` |
| v2 (요청 예산) | β 0.1 → 0 (30% 구간), entropy 0.01, epochs 3, 크리틱 워밍업 2회, LR 워밍업 8% | 6,336판. 평가 4.69(BC) → 4.6 근처 정체(~4,000판) → 4.08 → 3.40(128판). 1,000판 공정 평가 3.75등. 4,747초 |
| v2 연장 | v2 마지막 체크포인트에서 재개, KL 없음, 9,216판까지 | 평가 3.27 → 3.14 → 2.91 → 3.05(128판). 1,000판 공정 평가 3.05등. 2,543초 |

전환 구간 해석:

- **크리틱 워밍업 2회(192판) 동안 정책은 정확히 그대로다**(테스트로 확인: `value_head` 외 가중치 변화 없음). 이 구간 learner 등수 3.29/3.41은 BC 정책 그대로의 성능이다.
- **기존 Attention의 "성능 하락"은 커리큘럼 전환이었다.** 기존 로그에서 learner 등수가 3.3 → 4.8로 떨어진 시점(it 6)은 정확히 로비가 "스크립트 3 + 랜덤 3"에서 "스크립트 6"으로 바뀐 때다. 이번 v1/v2에서도 같은 시점(15% 지점)에 똑같이 떨어진다. KL로 엔트로피를 0.25에 묶어 둔 v1도 마찬가지다. 그리고 BC 단독 정책을 스크립트 7명 상대로 재면 4.69등이다. 즉 BC 정책은 처음부터 봇 수준이었고, 잃어버린 실력은 없었다.
- **기존 Attention의 엔트로피 상승(0.26 → 1.24)은 KL로 확실히 억제됐다**(v2는 6,336판 시점에도 0.54). 하지만 같은 판수에서 비교하면 기존 실행이 더 빨리 좋아졌다(3,072판 평가: 기존 4.00 / 64판, v2 4.56 / 128판). 이 과제에서는 BC 정책 근처에 머무는 것보다 탐색이 더 중요했던 것으로 보인다.
- 다만 v2의 커리큘럼 구간은 총 예산의 비율로 정해지므로, 같은 판수 시점의 로비 구성이 기존 실행과 다르다. 따라서 같은 판수끼리 비교해도 완전히 공정하지는 않다.

## 4. 시간 예산 (요청: 총 실행 3시간 이내, 상한 4시간)

| 단계 | 시간 |
|---|---:|
| 구현·스모크 테스트 | 약 7분 |
| v1 (2,400판에서 중단) | 36분 |
| v2 BC(100판) + 6,336판 | 약 83분 (BC 약 3.5분 포함) |
| v2 1,000판 평가 | 2.5분 (첫 시도는 리포트 표 버그로 실패, 재실행 포함 약 5분) |
| 연장 학습 3,072판 → 9,216판 | 42분 |
| 1,000판 평가 2회 (best, final) | 5.3분 |
| pytest · 리포트 · PR | 약 10분 |
| **합계 (스레드 시작 08:33 → 약 11:40 UTC)** | **약 3시간 7분** |

3시간 목표는 약 7분 넘겼고, 4시간 상한 안에서 끝났다. 반복당 소요 시간은 업데이트 45~65초 + 수집 15~25초였다. 기존 Attention(반복당 업데이트 60~105초)보다 빨랐던 이유는 `update_epochs`를 4에서 3으로 줄였기 때문이다.

## 5. 재현

```bash
# 요청 예산 학습 (BC 100판 + 크리틱 워밍업 192판 + PPO 6,144판)
.venv/bin/python -m tft_goat.scripts.train --config configs/attention_kl_ppo.yaml
# 9,216판까지 연장 (KL·워밍업 없이 재개)
.venv/bin/python -m tft_goat.scripts.train --config configs/attention_kl_ppo.yaml --out runs/attention_kl_cont \
    --resume runs/attention_kl/policy_final.pt --total-games 9216 \
    --set kl.coef=0 --set kl.coef_end=0 --set kl.critic_warmup_iters=0 --set kl.lr_warmup=0 --set run.eval_at_start=false
# 공정 평가 (1,000판, 시드 100000~)
.venv/bin/python -m tft_goat.scripts.evaluate --checkpoint reports/checkpoints/attention_kl_9216_set17.pt --games 1000 --num-workers 3
# 곡선
.venv/bin/python -m scripts.plot_attention_kl --out reports/attention_kl/learning_curve.png \
    --run "baseline=reports/train_logs/integrated_attn.jsonl" --run "v2=reports/train_logs/attention_kl.jsonl"
```

체크포인트: `reports/checkpoints/attention_kl_{6336,9216}_set17.pt` · 로그: `reports/train_logs/attention_kl{,_cont,_v1_strong}.{jsonl,config.yaml}`

## 6. 테스트

`.venv/bin/python -m pytest -q` 결과: **292 passed** (197초). 기존 285개 + `tests/test_kl_ppo.py` 7개

새 테스트 `tests/test_kl_ppo.py`(7개): β 감쇠·LR 워밍업 스케줄, 알 수 없는 키 거부, 마스킹된 KL(같은 정책이면 0, 다르면 양수이고 유한), `PolicyFreeze`가 `value_head`만 학습 가능하게 두는지, 고정 참조 정책이 분리돼 있는지, 그리고 CLI 종단 테스트(BC → 크리틱 워밍업 중 `value_head` 외 가중치 불변 → KL-PPO에서 `kl_ref` 로깅 → `policy_best.pt` 생성).

## 7. 다음 단계 제안

- **3.0 아래로 내려가려면 학습량이 가장 확실한 수단이다.** 9,216판 시점에도 곡선이 계속 좋아지고 있었다(학습 로비 등수 3.4 근처, 엔트로피 상승 중). 12,000~15,000판이면 3.0 아래가 기대되지만, CPU로는 약 1시간이 더 필요하다. GPU가 있으면 업데이트 병목이 크게 줄어든다.
- KL은 빼거나 β를 0.02 이하로 두는 것이 낫다. 크리틱 워밍업과 LR 워밍업은 비용이 거의 없으므로 유지해도 된다.
- 학습 시드 2~3개로 반복해서 3.05가 운이었는지 확인해야 한다(현재 시드 1개).
- 상대가 스크립트 봇뿐이다. 사람 상대 실력과는 별개이며, 틱 엔진 기반 전투로 다시 평가해야 한다.
