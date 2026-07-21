# Chair4 Observation Spec

This document fixes the observation contract for the PaMo-preprocessed Chair RL
experiment. Use all 5 prepared Chair models when available; use 4 only if one
model must be excluded for a concrete runtime/data issue.

## Goal

Use graph observation in an end-to-end RL setup:

```text
part mesh
-> frozen Point-M2AE part encoder
-> part/node embeddings
-> randomly initialized trainable graph encoder
-> SAC policy
-> action
-> split
-> reward
```

The graph encoder should be trained from the RL loss, not loaded from a
pretrained GNN checkpoint. The Point-M2AE part encoder is pretrained and frozen.

## Current Code

Current `PartDecompositionEnv` returns a flat Box observation:

```text
obs shape = (768,)
obs = [selected_part_embedding, graph_embedding]
```

Dimensions:

```text
selected_part_embedding = 384
graph_embedding         = 384
total                   = 768
```

For Chair4, `selected_part_embedding` means:

```text
embedding of the currently selected largest part
```

`graph_embedding` means:

```text
embedding pooled from all active parts in the assembly graph, including the selected part
```

Current node features:

```text
X: [num_parts, 384]
```

Current edges:

```text
edge_index: [2, num_edges]
edge_attr:  [num_edges, 6]
edge_attr = [origin_norm(3), normal(3)]
```

Current graph embedding path:

```text
if pretrained/frozen gnn_forward exists:
    H = gnn_forward(X, edge_index, edge_attr)
else:
    H = X
graph_embedding = max_pool(H)
```

Important limitation:

```text
gnn_forward is a Python/numpy callback from Env side.
It runs under no_grad when loaded from observation.gnn.checkpoint.
It is not part of the SAC policy computation graph.
Therefore it cannot be trained end-to-end by SAC.
```

## Current Encoder Options

Part embedding has two modes:

```text
default:
  geometry_embedding(mesh) -> 384

optional:
  Point-M2AE encode_mesh_optional(mesh) -> 384
  fallback to geometry_embedding on failure
```

For the Chair4 end-to-end graph experiment, the fixed contract is:

```text
use_point_m2ae = true
node feature = frozen Point-M2AE part embedding
graph encoder = random initialized, trainable inside policy
```

SAC must not update Point-M2AE weights. Only the graph encoder and policy/value
networks are trained end-to-end. `geometry_embedding` is only a fallback/debug
path when Point-M2AE loading fails or is intentionally disabled.

Point-M2AE is run for every active part whose embedding is missing. After a
successful split, only the new child parts need new Point-M2AE embeddings; the
unchanged active parts keep their cached frozen embeddings.

## Point-M2AE Point Contract

Point-M2AE points are observation-only encoder input.

For each active part mesh:

```text
current part mesh
-> draw 2048 surface points from that mesh
-> normalize points for Point-M2AE
-> frozen Point-M2AE
-> 384D part embedding
```

These points are not semantic points. They do not carry semantic labels or
persistent original-vertex identity across splits. They may be regenerated
whenever a part embedding must be computed.

The real environment state remains mesh-based:

```text
action changes/cuts meshes
part meshes are split, moved, restored, or oriented
Point-M2AE observes normalized points derived from the current part mesh
```

Do not use Point-M2AE point samples for SEM assignment.

## Semantic Point Contract

Semantic segmentation uses a different point set from Point-M2AE.

At episode initialization:

```text
original mesh vertices
-> remove vertices until the required network count is reached
-> normalize retained vertex coordinates for RISurConv
-> run semantic segmentation once
```

This is vertex deletion/downsampling from the original mesh, not surface point
sampling. Each semantic label belongs to a retained original vertex:

```text
semantic_vertex[k] = retained original mesh vertex
semantic_label[k]  = RISurConv label for that retained vertex
```

After cuts, splits, moves, assembly restoration, and build orientation:

```text
the retained original vertices are preserved
semantic labels are not recomputed
new cut-plane vertices do not create new semantic labels
SEM uses the retained semantic vertices that belong to each final part
```

The coordinates may move with the owning part or be evaluated after restoring
parts to the original assembly frame, but the semantic source is still the
retained original vertex itself.

## Desired End-to-End Design

The trainable GNN must live inside the policy network, not inside the Env.

Recommended architecture:

```text
Env emits graph observation tensors
SAC custom feature extractor owns trainable GNN
feature extractor outputs fixed-size policy feature
SAC actor/critic consume that feature
```

This means replacing the current flat 768D observation with a structured or
padded graph observation.

## Observation Space

SB3 needs static observation shapes. Use `spaces.Dict` with padded graph fields.

Suggested fixed maximum:

```text
max_parts = max_episode_steps + 1
max_edges = max_parts * (max_parts - 1)
node_dim  = 384
edge_dim  = 6
```

`max_parts` is a padding bound for graph observation, not a reward objective and
not a terminal condition.

Observation:

```text
{
  "node_features":      float32 [max_parts, 384],
  "node_mask":          float32 [max_parts],
  "edge_index":         int64   [2, max_edges],
  "edge_attr":          float32 [max_edges, 6],
  "edge_mask":          float32 [max_edges],
  "selected_node_index": int64  [1],
  "global_features":    float32 [G]
}
```

`global_features` may include:

```text
step_count / max_episode_steps
num_parts / target_parts
target_diagonal_ratio
original_diagonal
model_extent
```

The first implementation may set `global_features` to a small fixed vector or
omit it if selected node and graph pooling are enough.

## Policy Feature Extractor

The custom SAC feature extractor should:

```text
1. read padded graph tensors
2. run trainable GNN only on masked nodes/edges
3. compute selected_part_embedding from selected node
4. compute graph_embedding by masked max-pooling all active node embeddings
5. concatenate [selected_part_embedding, graph_embedding, optional global_features]
6. output fixed policy feature vector
```

Recommended output:

```text
policy_features = [selected_node_h, graph_h]
shape = 768
```

This keeps the downstream policy architecture similar to the current flat 768D
contract while making the GNN trainable.

## Random Initialization

For end-to-end training:

```text
do not pass --gnn-checkpoint
do not call load_gnn_forward
do not use Env-side gnn_forward
initialize GNN in policy feature extractor
let actor/critic optimizers update GNN parameters
```

In SB3 SAC, this likely means:

```text
policy_kwargs = {
  "features_extractor_class": GraphFeatureExtractor,
  "features_extractor_kwargs": {...},
}
```

The feature extractor must be a PyTorch module.

## Current Shortcut Baselines

Baseline A: no GNN.

```text
Env flat obs = [selected Point-M2AE embedding, max_pool(raw Point-M2AE embeddings)]
--no-gnn
```

This is not end-to-end graph learning, but it is useful for debugging splits and
rewards.

Baseline B: pretrained frozen GNN.

```text
Env flat obs = [selected embedding, max_pool(pretrained GNN node embeddings)]
--gnn-checkpoint observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
```

This is not end-to-end. It is a fixed feature pipeline.

Target C: random trainable policy GNN.

```text
Env Dict graph obs
custom SAC graph feature extractor
random GNN initialization
trained by SAC
```

## Migration Steps

1. Keep current flat observation path for smoke tests.
2. Add a graph observation mode to `PartDecompositionEnv`.
3. Emit padded graph tensors from `PartGraphState`.
4. Add a custom SB3 feature extractor with trainable `PartDecompGNN`.
5. Add training flag:

```text
--observation-mode flat | graph_e2e
```

6. For `graph_e2e`, ignore `--gnn-checkpoint`.
7. Verify reset/step observation shapes.
8. Run a 10-step Chair4 smoke training.

## Open Decisions

Part embedding source:

```text
Chair4 contract: frozen Point-M2AE node features
fallback/debug only: geometry_embedding
future: trainable mesh encoder, only as a separate experiment
```

Graph max size:

```text
max_parts should be max_episode_steps + 1 for binary split episodes
```

Failed split graph update:

```text
recommended: only successful splits update graph
failed actions do not add edges
```

Selected part:

```text
current: largest AABB diagonal
future: policy may also select part
```

## Current Code Gap

Current code cannot train the GNN end-to-end because:

```text
Env computes graph_embedding before the policy sees obs
pretrained GNN forward uses no_grad
policy receives only flat numpy vectors
SAC optimizer has no reference to GNN parameters
```

Required migration:

```text
move GNN from Env-side observation builder into policy-side feature extractor
change observation from flat vector to padded graph Dict
keep 768D post-GNN feature as the policy feature output
```

Semantic code gap:

```text
current SemanticRewardManager uses surface points from original_mesh.sample(...)
current SEM matching uses nearest surface distance against original_2048_points
target Chair contract requires retained original mesh vertices instead
```

Point-M2AE surface sampling is allowed because it is only the frozen observation
encoder input. SEM must not reuse that sampling logic.
