# Visualization Scripts

This directory contains reproducible visualization utilities for the RL-PD
experiments.

## Airplane RISurConv + Mitsuba pipeline

The main script is:

```bash
python rl_pd/visualization_scripts/airplane_mitsuba_risurconv.py
```

Default behavior:

- loads the first cleaned airplane mesh from `decomposition_test/batch_result_airplane_train5_minimal.json`
- takes original mesh vertices only
- removes random vertices until 2048 points remain
- normalizes the selected points for RISurConv
- runs RISurConv with the pretrained ShapeNet part checkpoint
- saves neutral and semantic colored point clouds
- renders neutral and semantic point clouds with Mitsuba when the `mitsuba`
  Python package is installed

Default outputs are written to:

```text
rl_pd/outputs/mitsuba_airplane_semantic/
```

Important files:

- `airplane_selected_points_normalized.ply`
- `airplane_selected_points_raw.ply`
- `airplane_risurconv_semantic_labels.npy`
- `airplane_risurconv_semantic_colored.ply`
- `airplane_risurconv_semantic_colored.html`
- `airplane_mitsuba_neutral.png`
- `airplane_mitsuba_risurconv_labels.png`
- `summary.json`

If Mitsuba is not installed, the script still writes the NPY/PLY/RISurConv
outputs and records `mitsuba_available=false` in `summary.json`.

From WSL, the reproducible launcher is:

```bash
bash rl_pd/visualization_scripts/run_airplane_mitsuba_risurconv_wsl.sh
```
