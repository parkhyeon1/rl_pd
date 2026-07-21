# Chair4 Action Spec

This document fixes the action contract for the PaMo-preprocessed Chair RL
experiment. Use all 5 prepared Chair models when available; use 4 only if one
model must be excluded for a concrete runtime/data issue.

## Goal

The policy controls the full cutting plane for the selected part:

```text
action = [origin_offset_x, origin_offset_y, origin_offset_z,
          normal_x, normal_y, normal_z]
```

Action space:

```text
origin: [0, 1]^3
normal: [-1, 1]^3

Box(
  low=[0, 0, 0, -1, -1, -1],
  high=[1, 1, 1, 1, 1, 1],
  dtype=float32
)
```

This corresponds to `action_mode = origin_normal`.

## Selected Part

Current selected-part policy:

```text
selected_part = active part with largest AABB diagonal
```

The current Chair4 contract does not include part selection in the action.
Part selection may be made trainable later, but not in this action contract.

## Origin Mapping

For the selected parent part:

```text
bounds = mesh.bounds
size = bounds[1] - bounds[0]
```

Map action origin:

```text
origin_normalized = clip(action[:3], 0, 1)
origin = bounds[0] + origin_normalized * size
```

Meaning:

```text
action[:3] = [0, 1] normalized position inside the selected part AABB
No inset scale is applied. The action is directly unnormalized to the selected
part AABB.
```

## Normal Mapping

Map action normal:

```text
normal_action = action[3:6]
normal = safe_unit(normal_action, fallback=longest_axis_normal)
```

If the normal vector is near zero or invalid:

```text
normal = selected part longest AABB axis
```

## Backend Call

The action is converted to:

```text
parts, report = split_mesh_plane(parent.mesh, origin, normal)
```

The backend is the latest `cut_face_subdivision` implementation copied from
`cutting_code_bundle`.

## Success Contract

A split action succeeds only if:

```text
report["split_success"] is true
valid child meshes == 2
each child has exactly one valid connected component
```

On success:

```text
replace parent with two children
register graph split edge/history
compute frozen Point-M2AE embeddings for new child parts
```

On failure:

```text
keep current part state unchanged
do not update graph
increment step count
apply split failure reward
record split_reason in info
```

## No Simplified Action Baseline

The Chair4 target action is not normal-only.

Do not use this as the target experiment:

```text
action_mode = normal
action = normal only
origin = part center
```

That mode is only a legacy/debug fallback and should not be reported as the
Chair4 action contract.

## Required Training Flag

Chair4 runs should use:

```text
--action-mode origin_normal
```

## Current Code Status

`PartDecompositionEnv` already implements both action modes:

```text
normal
origin_normal
```

No code change is required to enable the target action mode, but training
scripts/configs must pass:

```text
action_mode = origin_normal
```

## Future Extension

Possible later action extensions:

```text
policy selects part index
origin parameterization in local PCA frame instead of AABB frame
normal parameterization on sphere with explicit angular representation
```

These are not part of the Chair4 first action contract.
