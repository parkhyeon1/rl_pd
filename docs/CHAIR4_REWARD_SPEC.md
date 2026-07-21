# Chair4 Reward Spec

This document fixes the reward contract for the PaMo-preprocessed Chair RL
experiment. Use all 5 prepared Chair models when available; use 4 only if one
model must be excluded for a concrete runtime/data issue.

## Goal

The terminal components are logged as three equal-scale scores plus a small
explicit success bonus:

```text
R_raw = P + A + S
```

Definitions:

```text
P = printability reward
A = AM reward
S = SEM reward
B_success = explicit terminal success bonus, success only
```

Scale:

```text
P range:       0..10
A range:       0..10
S range:       0..10
B_success:     0 or small positive value
A:S scale:     1:1
```

Do not combine AM and SEM into another named score. `P`, `A`, and `S` remain
the raw terminal component logs. The actual terminal reward is signed after
those components are computed: failures must stay below zero even when
`R_raw` is high, and successful episodes should start just above zero and then
increase densely with AM and SEM. Do not multiply AM or SEM by printability.
Thresholds are guidance signals for printability and success detection, not
AM/SEM multipliers.

## Reward Timing

Per step:

```text
apply split reward
apply optional small time penalty
```

At terminal, before build orientation:

```text
compute SEM on current, non-oriented parts
compute printability on current parts
```

At terminal, after one build-orientation pass:

```text
compute AM on oriented parts
```

Final terminal addition:

```text
if success:
    terminal_reward += R_raw + B_success - success_terminal_offset
else:
    terminal_reward += R_raw - failure_terminal_offset
```

Terminal condition:

```text
max_episode_steps = 18
max possible parts with binary splits = 19
terminal if max_episode_steps is reached
optional early success if all active parts satisfy the printability threshold
failure if max_episode_steps is reached before the threshold is satisfied
optional failure if an explicit success_max_parts guard is configured
```

The printability threshold may be used to report success and to compute `P`,
but it must not multiply AM/SEM or replace their dense scores.

Do not declare success or failure from part count alone. The primary success
condition is:

```text
all(part_aabb_diagonal_i <= original_aabb_diagonal * target_diagonal_ratio)
```

With `target_diagonal_ratio = 0.5`, every final active part must be no larger
than 50% of the original mesh AABB diagonal. A 19-part episode is a failure
when it reaches max step without satisfying that threshold, not because the
number 19 itself is the success criterion.

## Step Reward

The step reward describes whether the action produced a valid split and whether
the episode used extra steps.

Keep:

```text
split_success_reward
split_failure_penalty
no_split_penalty
optional small time_penalty
```

Recommended for the clean Chair experiment:

```text
valid split step reward = 0.0
invalid split penalty   = -0.2
no split penalty        = -0.3 if the active part count does not increase
                         or size progress is too small
time penalty            = small negative
```

The time penalty is the main mechanism that discourages unnecessary extra
splits. Avoid a positive per-split reward, because it can make excessive
splitting attractive even when terminal structure is not improved. A successful
split is still better than a failed split because it receives only the time
penalty, while a failed split receives the invalid split penalty plus the time
penalty. Repeated actions that do not increase the active part count, such as
`no_loops`, additionally receive `no_split_penalty`. A formally valid split
that only chips off a small part should also receive `no_split_penalty` unless
it reduces the selected largest part by the configured progress threshold.

Use only one conservative size-progress shaping term as a step reward for the
Chair run:

```text
before = selected_part_diag / threshold
after = max(child_diag_0, child_diag_1) / threshold
size_progress = max(0, before - after)
reward_size_progress = size_progress_reward_weight * size_progress
```

Reward-effective split success is stricter than geometric split success:

```text
effective_split_success =
    split_success
    and part_count increased
    and size_progress > min_size_progress_for_reward
```

The current Chair config sets `size_progress_reward_weight` to `0.2` and
`min_size_progress_for_reward` to `0.05`. Do not add a separate
printable-ratio step reward, because printable ratio can increase when many
small printable chips are split off while one large unprintable part remains.

## P: Printability Reward

Printability is outside AM.

Log:

```text
printable_ratio
printable_soft_ratio
target_diagonal_ratio
avg_size_deviation
```

Compute:

```text
threshold = original_diagonal * target_diagonal_ratio
printable_ratio = count(part_diagonal_i <= threshold) / num_parts
per_part_soft_i = min(1, threshold / part_diagonal_i)
printable_soft_ratio = mean(per_part_soft_i)
P = 10 * printable_soft_ratio
```

Range:

```text
P = 0..10
```

Interpretation:

```text
0  = parts are far above the printability threshold
10 = all active parts are at or below the printability threshold
```

The hard `printable_ratio` remains the terminal success label. The soft ratio
provides dense distance-to-printability reward before every part crosses the
threshold. It must not multiply AM or SEM.

## B: Success Bonus

Add a small explicit terminal bonus only when the episode satisfies the success
condition:

```text
B_success = success_bonus if all active parts satisfy the printability threshold
B_success = 0 otherwise
```

Recommended clean Chair value:

```text
success_bonus = 10.0
```

This is one third of the `P + A + S` maximum of 30. It separates success from
near-success while keeping AM, SEM, and printability as the dominant raw
terminal signals.

Add step-efficiency reward only for successful episodes:

```text
steps_saved = max_episode_steps - current_step
E_success = steps_saved * step_efficiency_multiplier
E_success = 0 for failed episodes
```

The multiplier must be non-negative. This rewards earlier success without
hard-coding a preferred step such as 9.

## A: AM Reward

AM contains exactly three additive terms:

```text
A = overhang + concavity + roughness
```

The three terms have equal weight:

```text
overhang : concavity : roughness = 1 : 1 : 1
```

Each normalized term is in `0..1`, where higher is better. Scale each by
`10 / 3`:

```text
overhang_score  = (10 / 3) * normalized_overhang
concavity_score = (10 / 3) * normalized_concavity
roughness_score = (10 / 3) * normalized_roughness

A = overhang_score + concavity_score + roughness_score
```

AM range:

```text
0..10
```

Normalization:

```text
normalized_concavity = 1 - clipped_concavity_raw
normalized_overhang  = 1 - clipped_overhang_raw
normalized_roughness = 1 - clipped_roughness_raw
```

All raw values should be clipped to `0..1` before inversion.

## Build Orientation

AM must be computed after exactly one terminal build-orientation pass.

If build orientation fails:

```text
overhang and roughness are not trustworthy
AM failure should be logged explicitly
AM fallback must not silently appear as a full 0..10 AM result
```

The experiment should report whether AM used real orientation data.

## S: SEM Reward

SEM is computed before build orientation, on the current final parts in the
original assembly frame.

Semantic segmentation is run once at episode initialization:

```text
original mesh vertices
-> remove vertices until the required network count is reached
-> normalize retained vertex coordinates for RISurConv
-> assign one semantic label to each retained original vertex
```

This is not surface point sampling. The retained original vertices must remain
part of the mesh state through cutting, splitting, moving, assembly restoration,
and build orientation. New cut-plane vertices do not create new semantic labels.

SEM is computed from the retained semantic vertices that belong to each final
part. Do not recompute semantic segmentation after splits, and do not use
Point-M2AE observation samples for SEM.

SEM has two equal additive sub-scores:

```text
SEM_part  = part-centric semantic purity
SEM_label = label-centric semantic concentration
```

Final SEM:

```text
SEM_score = (SEM_part + SEM_label) / 2
S = 10 * SEM_score
```

SEM range:

```text
0..10
```

For Chair:

```text
category = Chair
semantic labels = [12, 13, 14, 15]
```

## SEM Part Score

For each final part, compute the distribution of semantic labels inside that
part.

For a part with label ratios `p_i`:

```text
part_score = (sum(p_i^2) - 1/n) / (1 - 1/n)
```

For Chair:

```text
n = 4
```

Average over parts with matched semantic points:

```text
SEM_part = mean(part_score)
```

Interpretation:

```text
1.0 = each part is semantically pure
0.0 = labels are evenly mixed inside parts
```

## SEM Label Score

For each semantic label, compute how concentrated that label is across final
parts.

If label `l` is split across parts with ratios `r_i`:

```text
label_score = sum(r_i^2)
```

Average over labels present in the original semantic prediction:

```text
SEM_label = mean(label_score)
```

Interpretation:

```text
1.0 = each semantic label stays concentrated in one part
0.0 = labels are scattered across many parts
```

## Expected Distribution

Use signed terminal reward for learning, while logging raw `P`, `A`, and `S`
separately:

```text
R_raw = P + A + S

success terminal:
    terminal_reward = R_raw + B_success + E_success - success_terminal_offset

failure terminal:
    terminal_reward = R_raw + over_split_penalty - failure_terminal_offset
```

Recommended offsets for the clean Chair run:

```text
success_terminal_offset = 10.0
failure_terminal_offset = 30.0 + max_positive_step_return + reward_separation_margin
max_positive_step_return = max_episode_steps * max(split_success_reward - time_penalty, 0)
reward_separation_margin > 0
over_split_penalty = -terminal_over_split_penalty * max(0, num_parts - success_max_parts)
```

This makes the best possible failed episode finish slightly below zero even
after accumulated positive split/time reward. Since success guarantees `P = 10`,
the success offset removes only that floor; the default `success_bonus = 10.0`
therefore remains a real success objective. Better successful decompositions
receive increasingly high dense reward from AM and SEM.

The environment validates the lower bound:

```text
min_step_return = min(
    split_success_reward - time_penalty,
    split_failure_penalty + no_split_penalty - time_penalty,
    0
)

min_success_episode_return =
    success_bonus + max_episode_steps * min_step_return

min_success_episode_return must be > 0
```

This keeps the ordering independent of a hard-coded "good" step count:

```text
best possible failed max-step episode <= -reward_separation_margin
worst bounded successful episode       > 0
```

Logical consequence:

```text
best failure  < 0
worst success > 0
```

The desired behavior is:

```text
good 7-8 part decompositions receive high signed terminal reward
unnecessary extra splits are discouraged by time penalty and AM/SEM degradation
19-part max-step outcomes are not rewarded just for having many parts
```

## Logging Contract

The Env info and TensorBoard logs should expose:

```text
reward_split
reward_time
reward_printability
reward_printability_hard
reward_am
reward_semantic
reward_terminal
reward_terminal_raw
reward_terminal_offset
reward_success_bonus
am_score
am_overhang_score
am_concavity_score
am_roughness_score
am_overhang_raw
am_concavity_raw
am_roughness_raw
am_orientation_success
semantic_score
semantic_part_score
semantic_label_score
printable_ratio
printable_soft_ratio
avg_size_deviation
```

The names may map to existing fields during migration, but the meanings above
are the experiment contract.

## Implementation Notes

Current reward implementation should follow this runtime behavior:

```text
log P, A, and S as raw 0..10 terminal component scores
use signed terminal reward for episode return
log reward_terminal_raw and reward_terminal_offset for debugging
use reward_size_progress only for selected-largest-part diagonal reduction
compute SEM before build orientation
compute AM after one terminal build orientation
do not use part count alone as terminal success
```

Semantic vertex-retention behavior should be audited separately from the reward
scale whenever the SEM preprocessing code is changed.
