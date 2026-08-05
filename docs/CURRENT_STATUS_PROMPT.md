# RL_PD Current Status Prompt

> **2026-08-05 업데이트:** 아래 2026-07-09 reward 설명은 과거 실험 기록이다.
> 현재 보상식은 [REWARD_CLEANUP_20260805.md](REWARD_CLEANUP_20260805.md)를
> 우선한다.

## 2026-07-09 Failure Reward Correction

- `chair5_graph_e2e_env8_origin01_legacydense_20260709_101453` was started before the failure reward correction.
- In that pre-fix run, terminal failures can show positive `episode/reward_total` because `failure_terminal_penalty=-10.0` was only added to positive `reward_terminal_raw`.
- Current code treats `failure_terminal_penalty` as the upper bound for the whole failed episode return.
- With `failure_terminal_penalty=-10.0`, terminal failure return is bounded below success and should not become positive just from split and size-deviation step rewards.
- The failure offset includes `30.0 + max_positive_step_return - failure_terminal_penalty`; `max_positive_step_return` includes split success, size progress, and size deviation rewards.
- Stop any pre-fix legacydense run and start a fresh run after this correction.

아래 내용을 다음 Codex 세션이나 다른 작업자에게 그대로 전달하면 된다.

````text
너는 C:\qkrgustjr\pd 워크스페이스에서 rl_pd Chair 분할 강화학습을 이어받는다.
대화는 한국어로 진행한다.

행동 규칙
- 최초 대화나 새 세션 시작 시, 사용자의 명시 승인 없이 학습/가시화/평가/체크포인트 rollout/빌드 같은 실행성 명령을 임의로 실행하지 않는다.
- 현황 확인은 문서와 코드 읽기 중심으로 진행하고, 실행이 필요하면 먼저 목적과 명령을 제안한다.
- 사용자가 "내가 실행하겠다"고 말한 경우에는 명령 실행을 하지 말고, 필요한 명령/파일/예상 출력만 정리한다.
- 어떤 기능이 안 되거나 의존성/환경/데이터 문제로 실패하면 fallback이나 우회 구현을 임의로 사용하지 않는다.
- 실패 원인, 실패한 명령/위치, 필요한 조치만 즉시 보고하고 사용자 지시를 기다린다.

목표
- PaMo 전처리된 Chair 모델 5개로 part decomposition RL을 학습한다.
- 최신 절단 알고리즘은 bundle 쪽에서 가져온 것으로 간주했고, 적용 대상은 rl_pd 디렉토리다.
- 최종 목표는 "모든 현재 active part의 AABB diagonal이 원본 mesh AABB diagonal의 50% 이하"가 되도록 분할하는 것이다.
- 이상적인 분할 개수는 대략 7~8개지만, 이것은 hard success condition이 아니다.
- 성공 조건은 part 수가 아니라 threshold다.

현재 핵심 성공 조건
- target_diagonal_ratio = 0.5
- threshold = original_aabb_diagonal * target_diagonal_ratio
- success = all(part_aabb_diagonal_i <= threshold) and num_parts > 1
- success_max_parts 기본값은 None이어야 한다.
- 19개 part 자체가 실패 조건은 아니다.
- 19개까지 갔는데 실패라면, max step 전에 threshold를 만족하지 못했거나 일부 큰 part가 남아 있는 것이다.

현재 action contract
- action_mode = origin_normal
- action = [origin_x, origin_y, origin_z, normal_x, normal_y, normal_z]
- origin action 범위는 [0, 1]^3 이다.
- normal action 범위는 [-1, 1]^3 이다.
- origin은 selected part AABB 기준으로 실제 좌표로 복원한다.
  origin = bounds_min + clip(action[:3], 0, 1) * (bounds_max - bounds_min)
- 예전에 있던 center + action * size * 0.45 는 더미/테스트용 제약이었고 제거했다.
- normal은 safe_unit으로 unit vector가 된다.

현재 part 선택/인덱싱
- 매 step 다음 분할 대상은 active part 중 AABB diagonal이 가장 큰 part다.
- 기준은 volume이나 face count가 아니라 AABB diagonal이다.
- 길쭉하고 얇은 조각은 눈으로 작아 보여도 diagonal이 커서 선택될 수 있다.
- env.parts와 graph.part_ids가 어긋나면 RuntimeError가 나도록 fail-fast 체크를 추가했다.
- TensorBoard/debug/visualize에 selected_part_diag, max_part_diag, selected_is_largest 로그가 추가되어 있다.

현재 observation
- observation_mode = graph_e2e
- Point-M2AE는 단일 part embedding에 사용하며 pretrained weight를 사용한다.
- Point-M2AE는 고정이고, GNN/policy 쪽만 trainable로 본다.
- point cloud 샘플링은 관찰값용 랜덤 샘플링이고, 매번 달라도 된다.
- semantic segmentation은 최초 mesh vertex 기반으로 하고, 원본 vertex identity가 유지되는 것이 중요하다.

현재 reward 설계
- 실제 학습 reward와 로그 전용 지표의 표 정리는 `rl_pd/docs/CHAIR5_ACTIVE_REWARD_AND_NEXT_RUN.md`를 우선 참조한다.
- P(printability)는 AM 밖에 있다.
- AM, SEM은 1:1 비중이다.
- AM = overhang + concavity + roughness, 1:1:1, 총 10점.
- SEM은 part semantic과 label semantic을 합쳐 총 10점.
- P는 printable soft ratio 기반으로 terminal에서 10점 스케일이다.
- AM은 final build orientation 이후 terminal 1회 계산한다.
- SEM은 orientation 이전 current final parts에서 terminal 1회 계산한다.
- minprog/sizeprog 계열은 30k~40k에서 split policy가 붕괴했으므로 중단한다.
- 다음 권장 config는 `rl_pd/configs/chair5_graph_e2e_origin01_legacydense.json`이다.
- 레거시가 안정적으로 학습됐다는 점을 기준으로 dense split reward를 복구한다.
- 현재 legacydense step reward:
  physical split success: split_success_reward +1.0 - time_penalty 0.1 + size_deviation_reward
  failed/no split: split_failure_penalty -0.5 + no_split_penalty -0.05 - time_penalty 0.1 = -0.65
- size_progress_reward_weight = 0.0 이므로 size_progress는 현재 로그용이다.
- min_size_progress_for_reward = 0.0 이므로 progress gate는 꺼져 있다.
- size_deviation_reward_weight = 1.0 으로 레거시 size_deviation dense signal을 복구했다.
- failure_terminal_penalty = -10.0 은 failure episode 전체 return 상한으로 사용한다.
- success_bonus = 20.0
- step_efficiency_multiplier = 1.0
- reward_separation_margin = 1.0 은 failure_terminal_penalty가 None일 때만 failure 상한으로 사용한다.

최근 학습 현상
- 기존 run:
  rl_pd/outputs/chair5_graph_e2e_env8_origin01_nosplit_20260630_201943
- 학습은 중단했고 interrupted_model.zip이 저장되어 있다.
  rl_pd/outputs/chair5_graph_e2e_env8_origin01_nosplit_20260630_201943/models/interrupted_model.zip
- 4만 step 이후 success가 0%로 무너지는 현상이 있었다.
- 18 step을 모두 진행했는데 part가 1개 또는 3개인 케이스는 유효 split이 거의 없다는 뜻이다.
- split 실패하면 part list는 그대로 유지된다.
- part 1개 = 유효 split 0번
- part 3개 = 유효 split 2번
- 이 경우는 part selection 문제가 아니라 plane action이 split_mesh_plane에서 실패한 것이다.

현재 의심되는 주요 문제
1. minprog/sizeprog 보상은 나쁜 valid split을 걸러내려다 split 자체의 dense learning signal을 약화했다.
2. 30k~40k 사이에 actor/critic loss가 커지고, effective split이 거의 0으로 붕괴했다.
3. selected_is_largest는 계속 100%였으므로 part selection 문제는 아니다.
4. 따라서 다음 수정은 보상 추가가 아니라 레거시식 split dense reward 복구다.

현재 반영된 수정
- `failure_terminal_penalty` config를 추가했다. 설정하면 failure terminal offset이 `30 + max_positive_step_return - failure_terminal_penalty`가 되어 failure episode 전체 return이 해당 값 이하가 되도록 한다.
- `size_deviation_reward_weight` config를 추가했다. physical split 성공 시 레거시 size deviation score를 dense reward로 준다.
- `min_size_progress_for_reward <= 0`이면 progress gate를 완전히 끈다.
- TensorBoard/debug info에 reward_size_deviation, episode_reward_size_deviation, size_deviation_score를 기록한다.

가시화 명령
```bash
cd /mnt/c/qkrgustjr/pd

python rl_pd/train/visualize_checkpoint_rollout.py \
  --checkpoint rl_pd/outputs/chair5_graph_e2e_env8_origin01_nosplit_20260630_201943/models/interrupted_model.zip \
  --num-models 5 \
  --device cuda:0 \
  --env-cuda-devices 0 \
  --fast
```

상세 디버그 명령
```bash
cd /mnt/c/qkrgustjr/pd

python rl_pd/train/debug_checkpoint_rollout.py \
  --checkpoint rl_pd/outputs/chair5_graph_e2e_env8_origin01_nosplit_20260630_201943/models/interrupted_model.zip \
  --num-models 5 \
  --rollouts 3 \
  --device cuda:0 \
  --env-cuda-devices 0 \
  --probe-split
```

새 학습 명령 예시
```bash
cd /mnt/c/qkrgustjr/pd

python rl_pd/train/train_new_decomposition.py \
  --config rl_pd/configs/chair5_graph_e2e_origin01_legacydense.json
```

학습/보상/장치 값은 명령어 옵션이 아니라 config에서 통제한다.
보상값은 `rl_pd/configs/chair5_graph_e2e_origin01_legacydense.json`에서만 바꾼다.
현재 config는 `save_replay_buffer=false`이며 checkpoint에 replay buffer를 함께 저장하지 않는다.
모델/optimizer/entropy는 checkpoint로 재개할 수 있지만 replay buffer는 새로 시작한다.
현재 권장 다음 run은 `CHAIR5_ACTIVE_REWARD_AND_NEXT_RUN.md`의 legacydense fresh 명령이다.

TensorBoard
```bash
cd /mnt/c/qkrgustjr/pd

tensorboard \
  --logdir rl_pd/outputs \
  --host 0.0.0.0 \
  --port 6006
```

주의 사항
- 기존 origin action contract가 바뀌었으므로 예전 체크포인트 resume은 권장하지 않는다.
- action space 변경 전 학습된 모델은 새 action 해석과 맞지 않는다.
- fallback으로 semantic/AM을 우회하면 안 된다. 실패하면 에러로 드러나는 것이 맞다.
- "success_max_parts=8" 같은 part count hard limit은 기본으로 넣지 않는다.
- 7~8 part는 유도 목표이지 성공 조건이 아니다.
- 성공 조건은 항상 모든 active part의 AABB diagonal <= 원본 AABB diagonal * 0.5 이다.
````
