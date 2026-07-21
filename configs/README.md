# configs

이 디렉터리는 새 `rl_pd` 실행 경로에서 사용할 설정과 의존성 기록을 둔다.

현재 파일:

```text
chair5_graph_e2e_origin01_sizeprog02.json
requirements-legacy-rl.txt
```

목적:

- 1일 학습 run에 필요한 legacy RL 최소 의존성 고정
- `gymnasium`, `stable-baselines3`, `trimesh`, `scipy` 등 Env 실행 필수 패키지 기록
- 새 `rl_pd` 학습 run의 data/env/reward/semantic/training/runtime 값을 config로 고정

새 학습은 다음처럼 config를 입력으로 실행한다.

```bash
python rl_pd/train/train_new_decomposition.py \
  --config rl_pd/configs/chair5_graph_e2e_origin01_sizeprog02.json
```

`train_new_decomposition.py`는 JSON/YAML config를 읽고, 실행 시 실제 resolved 값들을 `run_config.json`으로 다시 저장한다.
레거시 학습 config는 여전히 `rl_pd.train.legacy_train_from_config` wrapper가 실행 시 prepared config를 생성한다.
