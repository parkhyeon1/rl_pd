# train

Current training entrypoint:

```bash
python -m rl_pd.train.train_new_decomposition \
  --config rl_pd/configs/chair5_graph_e2e_origin01_sizeprog02.json
```

Experiment values should live in the config file. CLI flags are kept only for
explicit one-off overrides.

This path uses the new backend:

```text
PartDecompositionEnv -> rl_pd.engine.split_mesh_plane -> cut_face_subdivision
```

It does not call legacy `RecursiveDecomposer` or `trimesh.slice_plane`.

Dummy bbox-halving export for environment checks:

```bash
python -m rl_pd.train.dummy_new_split_export \
  --dataset-json decomposition_test/batch_result_airplane_train5_minimal.json \
  --num-models 1 \
  --max-cuts 3
```

Legacy wrappers remain only for later comparison:

```text
legacy_train_from_config.py
legacy_smoke.py
```
