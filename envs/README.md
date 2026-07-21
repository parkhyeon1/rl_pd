# envs

This directory will hold Gymnasium environments.

Initial target:

```text
PartDecompositionEnv
```

The Env should call `rl_pd.engine.split_mesh_plane` and should build
observations through `observation.build_compact_observation`.

See `rl_pd/docs/ENVIRONMENT_PLAN.md`.
