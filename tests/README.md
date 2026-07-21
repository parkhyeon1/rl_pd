# tests

This directory will hold smoke and regression tests for the refactored RL Env.

Initial tests:

- Env reset returns `(768,)` float32 observation.
- Env step accepts one valid action.
- failed split returns stable `info`.
- max-pool and GNN observation paths both satisfy the same observation space.
