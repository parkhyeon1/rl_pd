# Reward Cleanup — 2026-08-05

## 코드 소유권

보상 로직은 `rl_pd/rewards/reward.py` 한 파일에서 관리한다.

```text
RewardConfig
└─ 보상별 enabled flag와 weight/value

RewardCalculator
├─ step reward
├─ split-validity curriculum reward
├─ 출력 가능 비율 P
├─ AM
├─ SEM
├─ terminal 성공/실패 결과
└─ episode component 누적값
```

Env는 geometry transition과 terminal 조건을 계산하고, 보상 계산에 필요한
상태를 `RewardCalculator`에 전달한다. 활성화 여부와 배점은 config의
`reward` section에서만 통제한다.

## 적용된 보상 구조

```text
step reward
├─ split 성공 또는 실패 결과
├─ no-split 패널티
├─ step 비용
└─ size progress (현재 weight 0)

terminal quality
├─ P: 출력 가능한 파트 비율 × 10
├─ AM: overhang, concavity, roughness (1:1:1, 총 10)
└─ SEM: part 점수와 label 점수의 평균 (총 10)

terminal result
├─ 성공: P + AM + SEM + success_bonus
└─ 실패: P + AM + SEM + failure_terminal_penalty
```

출력 가능 비율은 다음과 같다.

```text
printable_ratio = 출력 가능한 파트 수 / 전체 파트 수
출력 가능 조건 = part AABB diagonal <= original AABB diagonal * target_diagonal_ratio
P = 10 * printable_ratio
```

## 제거된 항목

- 자식 파트 크기 편차 보상
- soft printability 보상
- 조기 성공·잔여 step 보너스
- success terminal offset
- failure return upper-bound 계산
- reward separation margin
- over-split terminal 보상

## 분할 결과 용어

- split 성공: 선택한 부모가 실제 자식 파트들로 분할되어 part 수가 증가한 결과
- split 실패: 평면이 mesh를 가르지 못하거나 결과가 사용할 수 없어 part 상태가 유지된 결과
- no-split: reward 관점에서 part 증가가 확인되지 않은 step에 적용되는 추가 패널티

## Episode 종료 정책 메모

현재 `max_episode_steps`는 유지한다. 무한 episode로 변경하지 않는다.

향후에는 max step을 대체하지 않고 다음 조기 실패 종료를 추가 검토한다.

- 연속 split 실패 횟수
- 일정 step 동안 최대 part diagonal 개선 없음
- 분할 직후 지나치게 작은 child가 반복 생성됨

전역 `min_part_volume / max_part_volume < 0.1`은 의자 다리처럼 정상적으로
작은 semantic part도 실패시킬 수 있으므로 현재 종료 조건으로 사용하지 않는다.
