# NWMM / N2M / Mobi-pi Fair Comparison

## Setting

- Environment: RoboCasa `kitchen / single_stage / kitchen_doors / CloseSingleDoor`
- Scene: `layout1_style1`
- Policy: `bc_xfmr`, seed `1`
- Episodes: `10`
- Eval output: `--vis` enabled for the completed NWMM and N2M runs
- Shared runtime for current runs: `NWMM/vendor/mobipi`

## Run Status

| Method | Current run status | Accuracy source | Success |
|---|---:|---:|---:|
| NWMM, pure WM | Completed | Current rerun under `NWMM/runs/logs_world_mobi_v3wm_realtime` | `10/10` |
| N2M fixed pose | Completed | Current rerun under `NWMM/runs/fair_n2m_fixed_pose` | `10/10` |
| Mobi-pi original | Blocked in current env | Historical same setting log under `mobipi/logs/CloseSingleDoor/mobipi/...` | `9/10` |

Mobi-pi was attempted three times in the same setting. It failed before episode
completion because original Mobi-pi requires 3DGS rendering through `gsplat`:

1. First run: `ninja` was not visible to the PyTorch extension loader.
2. Second run: `nvcc` did not support auto-selected `compute_89`.
3. Arch workaround run with `TORCH_CUDA_ARCH_LIST=8.6+PTX`: `gsplat` CUDA
   extension still failed to compile with the current `nvcc/GCC` toolchain.

So the table below uses the historical Mobi-pi run for accuracy, but marks the
current rerun as not reproducible in this environment without fixing the 3DGS
CUDA toolchain.

## Quantitative Results

| Method | Pose source | Candidate count | Success | Mean selected pose `[x,y,theta]` | Mean nav abs error | Eval wall-clock |
|---|---|---:|---:|---|---|---:|
| NWMM | Realtime local RGB-D point cloud -> JEPA-style WM -> 32 poses -> medoid | `32` | `10/10` | `[0.878, -1.088, 1.651]` | `[0.00036, 0.00037, 0.00036]` | `542.9s` |
| N2M | Offline N2M pose predictor result, fixed pose replay | `1` | `10/10` | `[0.825, -1.073, 1.543]` | `[0.00066, 0.00021, 0.00026]` | `428.8s` |
| Mobi-pi | 3DGS render + visual scorer + online BO | about `3000` scored samples / episode | `9/10` historical | `[2.237, -3.036, 1.707]` | `[0.0307, 0.2387, 0.00079]` | historical ep0-to-ep9 `3817.7s` |

Notes:

- NWMM and N2M wall-clock include environment reset, navigation, policy rollout,
  video writing, and plotting.
- Mobi-pi historical wall-clock is estimated from episode file timestamps because
  the current Mobi-pi rerun is blocked by `gsplat` compilation.
- Mobi-pi selected-pose mean has high variance because one failed episode and
  BO exploration poses are included in the same log.

## Latency

NWMM core pose proposal microbenchmark on the saved local point clouds:

| Component | Mean latency |
|---|---:|
| PCD read + point sampling to 2048 points | `2.01 ms` |
| WM forward, 32 poses | `0.56 ms` |
| WM medoid selection | `0.09 ms` |
| Total measured pose proposal path | `2.66 ms` |

This excludes simulator RGB-D rendering, navigation, and policy rollout. The
important algorithmic point is that NWMM has no BO loop and no 3DGS renderer in
the pose-selection path.

N2M fixed-pose eval has almost zero online pose-selection latency in this replay
setting because the pose is precomputed. Its cost is moved offline to dataset
construction and pose predictor training/sampling.

Mobi-pi has the heaviest online search path: it scores thousands of candidate
poses per episode, repeatedly rendering through 3DGS and computing visual /
collision / identity scores. In this current environment, that dependency is
also what prevents rerunning Mobi-pi without repairing the CUDA extension stack.

## Pipeline Comparison

| Stage | Mobi-pi | N2M | NWMM |
|---|---|---|---|
| 3D environment representation | Requires per-scene 3DGS model | Uses point cloud / SIR data distilled from Mobi-pi-style results | Uses realtime local RGB-D point cloud; no 3DGS in pose selection |
| Candidate pose generation | Online BO samples and refines poses every episode | Offline trained pose predictor or fixed predicted pose | WM directly proposes 32 candidate poses from local physical context |
| Scoring / selection | Hybrid visual score, detector, DINO features, collision score, BO | SIR likelihood / learned pose distribution, depending on variant | No Mobi/N2M scorer; selects medoid from WM output set |
| Online search | Heavy, per episode | None in fixed-pose replay; predictor sampling if used online | None beyond one WM forward |
| Training requirement | No pose predictor, but requires per-scene 3DGS reconstruction and policy | Needs SIR / pose-predictor training data, originally distilled from Mobi-pi logs | Needs WM finetuning; current V3 uses local PCDs + high-quality pose targets |
| Runtime fragility | High: 3DGS + `gsplat` CUDA stack + VLM / DINO / BO | Medium: predictor/checkpoint dependency, but no 3DGS at eval in fixed-pose setting | Lower: local RGB-D + lightweight WM checkpoint |
| Generalization concern | Search can adapt per episode, but expensive | Pose predictor may be brittle if SIR data insufficient | Current model is scene/task-specific; needs broader WM training for new scenes |

## Interpretation

NWMM reaches the same `10/10` accuracy as the strong N2M fixed-pose baseline in
this scene, while keeping online pose generation realtime and avoiding both
Mobi-pi's 3DGS renderer and N2M/SIR scoring at inference.

Compared with N2M, NWMM is less of a pure fixed-pose replay: it still reads the
local physical observation and lets the world model output a candidate set. But
the current checkpoint is trained on only 10 paired local contexts in this scene,
so the pose distribution is very tight. For a stronger claim, the next step is
to train NWMM on more layouts/styles/tasks and evaluate cross-scene robustness.

Compared with Mobi-pi, NWMM removes the main bottleneck in the figure: no
per-episode BO, no 3DGS search, and no visual scorer loop. The tradeoff is that
Mobi-pi's search can recover from some pose-distribution uncertainty, while NWMM
pushes that burden into the learned world model.

## Artifacts

- Structured summary: `NWMM/results/close_single_door_scene1/fair_comparison_summary.json`
- NWMM latency microbenchmark: `NWMM/results/close_single_door_scene1/nwmm_pose_latency_microbench.json`
- NWMM current run: `NWMM/runs/logs_world_mobi_v3wm_realtime/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1`
- N2M current run: `NWMM/runs/fair_n2m_fixed_pose/CloseSingleDoor/n2m_fixed_pose/bc_xfmr/layout1_style1_seed1`
- Mobi-pi failed rerun logs:
  - `NWMM/runs/fair_mobipi/CloseSingleDoor/mobipi/bc_xfmr/console_20260706_192730.log`
  - `NWMM/runs/fair_mobipi_rerun/CloseSingleDoor/mobipi/bc_xfmr/console_20260706_192959.log`
  - `NWMM/runs/fair_mobipi_archtest/CloseSingleDoor/mobipi/bc_xfmr/console_20260706_194045.log`
- Mobi-pi historical same-setting run:
  `mobipi/logs/CloseSingleDoor/mobipi/bc_xfmr/layout1_style1_seed1`
