# actions

현재 우선순위는 새 action space 설계가 아니라, observation graph dataset을 만들 때 사용한 더미 분할 정책을 재사용하는 것이다.

구현:

```text
dummy_policy.py
```

역할:

- 가장 큰 AABB diagonal part 선택
- AABB center를 cut origin으로 사용
- 가장 긴 AABB axis를 cut normal로 사용
- `DEFAULT_NUM_CUTS = 7`, 즉 초기 상태 포함 최대 8 part trajectory

자세한 내용은 `rl_pd/docs/ACTION_PLAN.md`를 참고한다.
