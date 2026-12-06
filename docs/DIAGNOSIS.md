# PPO 파이프라인 진단 (2026-12, 브랜치 `feat/ppo-training-benchmark`)

ROADMAP §1 "에이전트를 실제로 잘하게 만들기"(스크립트 봇에게 Top-4 약 40%로 패배)를 해결하기 위해
기존 코드를 진단한 결과와, 이 브랜치에서 적용한 개선을 정리한다.
수치는 모두 이 VM(4 vCPU, CPU 전용 torch)에서 합성 컨텐츠(`data/sample.py`)로 측정했다.

## 1. 구조 요약

| 층 | 위치 | 핵심 |
|---|---|---|
| 환경 | `env/tft_env.py` | PettingZoo `ParallelEnv` 8인. 1 step = 플레이어당 마이크로 액션 1개. 모두 PASS하거나 50 step이면 전투 해결 후 다음 라운드 |
| 관측 | `env/encoding.py` | Dict: scalars(10), shop(5), bench(9×3), board(10×3), traits, opponents(7×3), gods(31) |
| 액션 | `env/actions.py` | Discrete(43): PASS/REROLL/BUY_XP/BUY×5/SELL×9/FIELD×9/BENCH×9/EQUIP/증강 3택+리롤/신 3택. 마스크는 `info["action_mask"]` |
| 전투 | `env/combat.py`, `engine/`, `surrogate/` | `CombatResolver` 인터페이스: Heuristic(기본) / Neural(CombatNet) / Engine(틱 기반) |
| 에이전트 | `agent/` | CleanRL 스타일 PPO, 공유 policy 8석 셀프플레이, 마스킹된 Categorical |
| 스크립트 봇 | `agent/scripted.py` | 증강·신 선택 → 중복/시너지 우선 구매 → EQUIP → 배치 → 54골드 이상이면 XP/리롤 |

## 2. 발견한 병목과 결함

### 2.1 (버그) 합성 컨텐츠에서 EQUIP 무한 루프
`legal_mask`는 컴포넌트 2개만 있으면 EQUIP을 합법으로 표시했지만, 합성 컨텐츠에는 `bf+bow` 레시피만
있어서 `bf+bf` 같은 조합은 `_equip`이 아무것도 하지 않았다. 스크립트 봇은 EQUIP을 우선하므로
**매 라운드 50 step 상한까지 EQUIP만 반복**했고, 그 결과 유닛을 필드에 올리지도, 레벨업하지도 못했다.
- 영향: 합성 컨텐츠의 스크립트 봇이 사실상 불구 상태였고, 시뮬레이션 시간의 대부분이 이 루프에 쓰였다.
- 수정: EQUIP은 앞의 두 컴포넌트에 레시피가 있을 때만 합법(`actions.py`). 실제 TFT처럼 합성
  컨텐츠에도 모든 컴포넌트 쌍에 레시피를 추가(`data/sample.py`). 회귀 테스트 `test_equip_illegal_without_recipe`.

### 2.2 학습 신호: 선택지가 없는 전이 58%
기존 `collect_games`는 살아 있는 모든 좌석의 모든 env step을 전이로 저장했다. 이미 PASS한 좌석처럼
합법 액션이 하나뿐인 전이가 **57.6%**(측정값)였다.
- 배치의 절반 이상이 그래디언트가 0인 샘플이었고, 할인(γ)이 의미 없는 step에도 적용되어
  좌석당 약 1,000 step의 지평선에서 γ=0.997이면 초반 결정에 대한 최종 보상 가중치가 약 0.05까지 줄었다.
- 개선: `GameRunner`가 강제 액션을 자동으로 처리하고 **실제 결정만** 네트워크로 올린다
  (좌석당 약 200개 결정). γ는 결정 단위로 적용된다.

### 2.3 보상: 희소한 최종 순위 보상만 존재
보상이 탈락 시점의 `placement_reward`(+1..-1) 하나뿐이었다. 수백 개 결정에 대한 신용 할당이 매우
어렵고, 에이전트가 경제와 보드 관리 같은 중간 목표를 학습하기 힘들다.
- 개선: `agent/reward.py`에 밀집 보상 옵션(라운드 생존, 체력 손실, 이자, 시너지 Δ, 성급 Δ, 빈 보드 슬롯)을
  추가하고 `configs/ppo_train.yaml`로 분리했다. 시너지와 성급은 포텐셜 차분이라 왕복하면 0이 되어
  파밍이 불가능하다.

### 2.4 상대: 순수 셀프플레이만 존재
학습 로비가 8석 모두 같은 policy였다. 스크립트 봇은 평가에만 쓰였고, 학습 중에는 한 번도 만나지 않았다.
- 개선: 혼합 로비(learner / frozen 과거 버전 / scripted / random)와 진행도 기반 커리큘럼.

### 2.5 처리량
| 경로 | 처리량 |
|---|---|
| 기존 `collect_games` (8석 셀프플레이, EQUIP 수정 후에도) | 약 1.05 게임/s, 8.4k 전이/s (58%는 무의미) |
| 기존 평가 vs scripted (EQUIP 버그 포함) | 약 1.5 게임/s |
| 신규 `play_games` in-process (2 learner + 6 scripted, 48 env) | 약 15 게임/s |
| 신규 `play_games` + 워커 3개 (spawn) | 약 22–25 게임/s |

원인과 대책:
- `TftEnv.step`이 매 step마다 **8석 전부**의 관측과 마스크를 인코딩했다(프로파일상 수집 시간의 약 40%).
  → `TftEnv.step_core()`를 추가해 게임 로직을 한 곳에 두고, `step()` = `step_core()` + 인코딩으로 바꿨다.
  PettingZoo 인터페이스는 그대로다. 러너는 결정이 필요한 좌석만 인코딩한다.
- `ppo_update`가 미니배치마다 dict 리스트를 `np.stack`했다. → 수집 시점에 한 번만 쌓고 인덱싱한다.
- env는 순수 Python이라 GIL에 묶인다. → `SubprocVecRunner`(spawn)로 워커가 시뮬레이션하고,
  메인 프로세스는 모든 결정을 **한 번의 배치 forward**(CPU/CUDA)로 처리한다.
- 남은 병목: `legal_mask`(호출당 약 10µs, 스크립트 봇과 env가 중복 호출)와 `roll_shop`의 `rng.choice`.
  RNG 스트림을 바꾸면 기존 시드 재현성이 깨지므로 이번에는 손대지 않았다. 워커 확장이 약 1.5배에서
  멈추는 이유는 메인 프로세스의 IPC와 pickle 비용이다. 다음 단계는 비동기 파이프라인이나 공유 메모리다.

### 2.6 운영 측면
- 체크포인트가 `state_dict`만 저장했다(차원, 옵티마이저, 설정이 없음). → 자기 기술적인 포맷과 재개(`--resume`),
  레거시 로드를 지원한다.
- device는 하드코딩된 `cpu`였고, 배치, 워커, 저장 주기를 CLI로 제어할 수 없었다. → YAML + CLI로 제어한다.
- 평가는 placement/top4/win만 계산했다. → 생존 라운드, 스테이지별 골드/레벨/리롤, 베이스라인을 포함한 `evaluate.py`.

## 3. 이 VM의 제약 (중요)
- **CommunityDragon(raw.communitydragon.org)이 이 VM의 네트워크 정책에서 차단**되어 있어서,
  `data/cdragon/cdragon_17.4.json`(gitignore 대상)을 받을 수 없다. 그래서
  - 실제 Set 17 컨텐츠가 필요한 기존 테스트 94개는 이 VM에서 네트워크 오류로 실패한다(코드 결함이 아니다.
    CI는 스냅샷을 캐시해서 돌린다).
  - 학습과 벤치마크는 **합성 컨텐츠**(챔피언 8, 특성 2)에서 수행했다. 실제 컨텐츠에서는
    `--set env.content=real`(선택적으로 `env.resolver=heuristic|neural`)로 같은 파이프라인이 그대로 동작한다.

### 3.1 업데이트 (2026-12-06): 실제 Set 17 데이터
main에 `cdragon_17.4.json`이 커밋된 뒤, 실제 컨텐츠(챔피언 88, 특성 44)로 다시 학습했다. 관측 차원은
`Encoder`가 컨텐츠에서 자동으로 정한다(shop/bench/board 인덱스 0..88, traits 44). 액션 공간 Discrete(43)은
컨텐츠와 무관하다. datatft 기반 HeuristicResolver를 사용했고, 처리량은 약 6~9 게임/초(워커 3개)이다.
결과는 1000판 기준 평균 3.01등, Top-4 75.4%이다(`reports/benchmark_report_set17.md`).
전체 pytest는 232개 통과, 2개 실패이다. 실패한 둘은 스냅샷 데이터가 기존 검증 수치와 달라서 생긴다
(1코스트 풀 16 ≠ 15, Briar 포함 / Anima 브레이크포인트 (3,5) ≠ (3,6)). 커밋된 스냅샷이 `latest`라서
17.4 이후 패치일 가능성이 있다.

## 4. 남은 개선 포인트 (우선순위순)
1. 실제 컨텐츠(`content=real`)와 Heuristic/Neural resolver로 재학습하고 벤치마크한다(네트워크 허용 환경에서).
2. 관측 강화: 상대 보드 구성, 상점 유닛 비용/특성 원핫, 컴포넌트 정체성(ROADMAP §3과 연결).
3. 액션 공간: EQUIP 대상 선택, 판매 대상 선택 개선. 현재는 최고 비용 유닛에 자동 장착한다.
4. 처리량: 비동기 수집(워커별 독립 배치)과 `legal_mask` 캐시.
5. 가치 정규화(PopArt)와 보상 스케일 자동 조정. 장기 학습 안정화에 필요하다.
