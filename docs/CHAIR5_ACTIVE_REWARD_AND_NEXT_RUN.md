# Chair5 Active Reward And Next Run

> **2026-08-05 업데이트:** 이 문서의 기존 legacydense reward 설명은 실험
> 이력으로만 남긴다. 현재 활성 보상식은
> [REWARD_CLEANUP_20260805.md](REWARD_CLEANUP_20260805.md)를 우선한다.
> size-deviation, soft printability, step-efficiency, terminal offset 및
> failure upper-bound 계산은 제거되었다.

## 2026-07-09 Failure Reward Correction

`chair5_graph_e2e_env8_origin01_legacydense_20260709_101453` was started before
the failure reward correction. In that run, terminal failures can still have
positive `episode/reward_total` because failure terminal used:

```text
reward_terminal = reward_terminal_raw + failure_terminal_penalty
```

with `failure_terminal_penalty = -10.0`, while `reward_terminal_raw` is often
around 21-24.

The corrected code now treats `failure_terminal_penalty` as the upper bound for
the whole failed episode return. With `failure_terminal_penalty = -10.0`, any
terminal failure is bounded to be no greater than about -10 even after positive
split and size-deviation step rewards.

The failure offset now includes:

```text
30.0                         # P + AM + SEM raw upper bound
+ max_positive_step_return   # includes split, size_progress, and size_deviation
- failure_terminal_penalty   # e.g. subtracting -10 raises the offset by 10
```

Stop any pre-fix legacydense run and start a fresh run after this correction.

이 문서는 현재 Chair5 run에서
SAC가 실제로 받는 reward 항목과, 로그 전용 지표를 구분하기 위한
요약이다.

기준 파일:

- `rl_pd/envs/part_decomposition_env.py`
- `rl_pd/configs/chair5_graph_e2e_origin01_legacydense.json`

## 현재 Config

```text
target_diagonal_ratio = 0.5
max_episode_steps = 18
target_parts = 19
success_min_parts = 2
success_max_parts = None

split_success_reward = 1.0
split_failure_penalty = -0.5
no_split_penalty = -0.05
time_penalty = 0.1

size_progress_reward_weight = 0.0
min_size_progress_for_reward = 0.0
size_deviation_reward_weight = 1.0

success_bonus = 20.0
step_efficiency_multiplier = 1.0
reward_separation_margin = 1.0
failure_terminal_penalty = -10.0
terminal_over_split_penalty = 0.75

save_replay_buffer = false  # current default; historical runs used true
```

## 실제 학습 Reward

SAC가 받는 값은 `step_reward` 하나다. 매 step마다 다음 항목이 더해진다.

```text
step_reward =
    reward_split
  + reward_no_split
  + reward_time
  + reward_size_progress
  + reward_size_deviation
  + reward_terminal_if_terminal
```

| 항목 | 적용 시점 | 현재 값/수식 | 실제 영향 |
|---|---:|---|---|
| `reward_split` | 매 step | split 성공 `+1.0`, 실패 `-0.5` | 레거시처럼 split 성공 자체를 강한 dense signal로 준다. |
| `reward_no_split` | 매 step | effective split 아니면 `-0.05` | no-op/invalid split에 약한 추가 패널티를 준다. |
| `reward_time` | 매 step | `-0.1` | 레거시와 비슷한 step penalty를 준다. |
| `reward_size_progress` | effective split일 때 | 현재 weight `0.0` | 현재는 로그용이다. |
| `reward_size_deviation` | physical split일 때 | `1.0 * size_deviation_score` | 레거시의 size deviation dense signal을 복구한다. |
| `reward_printability` | terminal | `10 * printable_soft_ratio` | 최종 part들의 soft printability를 보상한다. |
| `reward_am` | terminal | AM score | 최종 build orientation 이후 제조 품질을 보상한다. |
| `reward_semantic` | terminal | semantic manager 결과 | 최종 semantic 적합도를 보상한다. |
| `reward_success_bonus` | terminal success | `+20.0` | 레거시 성공 base에 맞춰 성공 episode를 명확히 올린다. |
| `reward_step_efficiency` | terminal success | 남은 step 수 `* 1.0` | 더 빠른 성공을 보상한다. |
| `reward_over_split` | terminal | `-0.75 * over_split_parts` | `success_max_parts`가 있을 때 초과 part를 벌준다. 현재는 `success_max_parts=None`이라 사실상 0이다. |
| success terminal offset | terminal success | `-10.0` | 성공 시 P=10 floor를 보정한다. |
| failure terminal penalty | terminal failure | failed episode return upper bound `-10.0` | failure가 positive split/size-deviation reward만으로 양수가 되지 않게 막는다. |

## Effective Split

물리적으로 valid child 2개가 생긴 것만으로는 reward 관점의 성공 split이 아니다.

```text
threshold = original_aabb_diagonal * target_diagonal_ratio
before = selected_part_diag / threshold
after = max(child_diag_0, child_diag_1) / threshold
size_progress = max(0, before - after)

effective_split_success =
    split_success
    and part_count increased
    and (
      min_size_progress_for_reward <= 0
      or size_progress > min_size_progress_for_reward
    )
```

현재 `min_size_progress_for_reward = 0.0` 이므로, progress gate는 꺼져 있다.
물리적으로 part count가 증가한 split은 reward 관점에서도 effective split이다.

## 로그 전용 또는 현재 비활성 항목

아래 항목들은 TensorBoard에 찍히거나 config에 존재하지만, 현재 reward에
직접 더해지지 않는다.

| 항목 | 상태 |
|---|---|
| `missing_splits` | `target_parts - num_parts` 진단값이다. 직접 reward가 아니다. |
| `remaining_part_capacity` | `missing_splits`와 같은 의미의 진단값이다. |
| `reward_part_count` | 현재 항상 `0.0`이다. reward에 영향이 없다. |
| `terminal_missing_part_penalty` | config에는 있지만 현재 계산식에서 사용되지 않는다. |
| `reward_printability_hard` | hard printable ratio 로그다. 실제 terminal reward는 soft printability를 쓴다. |
| `split/effective_success_count` | episode 내 effective split 수 로그다. 직접 reward 항은 아니지만, 각 step의 `reward_no_split`, `reward_size_progress`에 간접 반영된다. |
| `success_max_parts` | 현재 `None`이다. over-split cap/penalty는 사실상 꺼져 있다. |

## 실패 Run 해석

`missing_splits` 폭증은 직접 reward 원인이 아니라 증상이다.

```text
effective split 감소
-> num_parts 감소
-> missing_splits 증가
-> printability hard/soft 감소
-> terminal reward 감소
-> total reward 감소
```

따라서 `missing_splits`를 바로 reward로 넣기 전에, 먼저 policy가
effective split을 안정적으로 유지하지 못하는 이유를 확인해야 한다.

`sizeprog02/minprog005` 계열에서 관찰된 문제:

- 30k~40k 사이에 split policy가 붕괴했다.
- 최근 구간은 평균 part 수가 1~2개로 떨어지고 effective split이 거의 0이 됐다.
- part 선택은 항상 largest part였으므로 selection 문제가 아니다.
- critic/actor loss가 함께 커져 SAC 안정성도 나빠졌다.
- 결론: progress gate와 큰 failure offset을 둔 구조는 실패했다.

레거시가 안정적으로 학습됐다는 점을 기준으로 다음 run은 레거시식 dense split
reward를 복구한다.

## 다음 Run 원칙

현재 실행 중인 `minprog005_fresh_recheck`는 계속 보지 않는다. 멈춘 뒤,
`legacydense` config로 fresh run을 시작한다.

다음 판단 기준:

```text
30k~40k 사이에 episode/num_parts가 1~2개로 붕괴하지 않음
split/success_count와 split/effective_success_count가 유지됨
train/critic_loss가 수백 단위로 폭증하지 않음
episode/success가 0으로 장기간 고정되지 않음
```

## 다음 실행 명령

먼저 현재 돌고 있는 학습이 있으면 `Ctrl+C`로 멈춘다.

그 다음 다음 명령을 실행한다.

```bash
cd /mnt/c/qkrgustjr/pd
conda activate pointm2ae_rtx5090

python rl_pd/train/train_new_decomposition.py \
  --config rl_pd/configs/chair5_graph_e2e_origin01_legacydense.json
```

TensorBoard:

```bash
cd /mnt/c/qkrgustjr/pd
conda activate pointm2ae_rtx5090

tensorboard \
  --logdir rl_pd/outputs \
  --host 0.0.0.0 \
  --port 6006
```
