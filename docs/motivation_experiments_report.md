# Active-Sensing Mobilization: Multi-Architecture Motivation Study

**Benchmarks & Scenes**:
- **RoboCasa**: 4 diverse kitchen tasks (`CloseSingleDoor`, `CloseDrawer`, `TurnOnMicrowave`, `TurnOnSinkFaucet`) × 5 unseen test kitchen layouts (**Layouts 1, 4, 7, 8, 9** = **20 unseen kitchen-task scenes**)
- **LIBERO-Spatial**: 10 manipulation tasks across pose offsets (`0 cm → 10 cm → 20 cm → 30 cm → 50–100 cm`)

**Policy & World-Model Architectures Evaluated (4 Distinct Families)**:
1. **VLA — OpenPI $\pi_{0.5}$** (`pi05_libero`, 3B flow-matching Vision-Language-Action model)
2. **WAM — GAM** (`Geometric-Action-Model`, 14 GB 3D-aware World Action Model)
3. **BC-Transformer & BC-Nav** (`bc_xfmr` 300-demo & `bc_xfmr_nav` 1500-demo mobile-nav policies)
4. **JEPA — V-JEPA2-AC** (`vjepa2_ac_droid`, 16 GB ViT-Giant Action-Conditioned Video-JEPA)

---

## Claim 1: Execution Basin Collapse & Sensing ≠ Execution Across All Architectures

**Figure**: [fig1a_sensing_vs_execution.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig1a_sensing_vs_execution.png) | [fig1a_sensing_vs_execution.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig1a_sensing_vs_execution.pdf)

### Cross-Architecture Task Success vs. Distance to Task Pose

| Architecture | Policy | Benchmark & Scope | 0 cm | 10 cm | 20 cm | 30 cm | 50+ cm |
|---|---|---|---:|---:|---:|---:|---:|
| **VLA** | OpenPI $\pi_{0.5}$ | LIBERO-Spatial (5 tasks, 50 rollouts) | **100%** | 90% | **0%** | **0%** | **0%** |
| **WAM** | GAM (14 GB) | LIBERO-Spatial (10 tasks + pose sweep) | **100%** | 100% | 80% | 60% | **0%** |
| **BC-Nav** | `bc_xfmr_nav` (1500 demos) | RoboCasa (Door + Drawer, 284 rollouts) | **57%** | 43% | 46% | 25% | **11%** |
| **BC-Transformer** | `bc_xfmr` (300 demos) | RoboCasa (4 tasks, 583 rollouts) | **46%** | 25% | 6% | 10% | **3%** |

- **Sensing ≠ Execution decoupling** (`bc_xfmr / CloseSingleDoor`, 145 valid poses):
  - Best-view pose fails in **4/5 unseen kitchens** (**20.0%** Top-1 SR, **16.0%** Top-5 SR).
  - Nearby obstacle 3D visibility is **negatively correlated** with task success ($r = -0.372, p < 10^{-5}$): backed-off poses reveal 30.7% of nearby obstacles (0–8% SR), while in-basin poses reveal only 23.3% (51.9% SR).
- **Takeaway**: Every architecture — including 3B frontier VLAs ($\pi_{0.5}$), 14 GB World Action Models (GAM), and nav-trained BC policies — collapses sharply outside a tight execution basin.

---

## Claim 2: Active Scan Completes Occluded 3D Geometry Across 20 Unseen Scenes

**Figure**: [fig1b_active_angle_regulation.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig1b_active_angle_regulation.png) | [fig1b_active_angle_regulation.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig1b_active_angle_regulation.pdf)

### Multi-Task Active Sensing Summary (4 RoboCasa Tasks × 5 Unseen Kitchens = 20 Scenes, 130 Episodes)

| Strategy | Target 3D View | Obstacle 3D View | Mean Parallax | Multi-View Voxels | Base Travel |
|---|---:|---:|---:|---:|---:|
| Single view (static arrival) | 34.7% | 32.7% | 11.0° | 40.6% | 0.00 m |
| Wrist peek only (arm-only) | 39.2% | **42.8%** (+10.1 pp) | 13.0° | 53.2% | **0.00 m** |
| Fixed orbit | 43.2% | 39.5% | 17.2° | 57.6% | 0.24 m |
| Fixed side shift | 43.4% | 42.3% | 16.3° | 55.6% | 0.30 m |
| Straight approach | 45.4% | 39.8% | 19.9° | 71.5% | 0.33 m |
| **Active scan (Ours)** | **52.2%** (+17.5 pp) | **49.0%** (+16.3 pp) | **23.4°** (2.1×) | **75.7%** | 0.59 m |

- **Per-task target 3D gains (Single view → Active scan)**:
  - `CloseSingleDoor` (40 eps): `31.8% → 49.9% (+18.1 pp)`
  - `CloseDrawer` (30 eps): `20.8% → 36.8% (+16.0 pp)`
  - `TurnOnSinkFaucet` (30 eps): `44.9% → 68.1% (+23.2 pp)`
  - `TurnOnMicrowave` (30 eps): `42.1% → 54.9% (+12.8 pp)`

---

## Claim 3: Zero-Render Handoff Readiness — Lightweight 3D Beats 2D Policy & 16 GB V-JEPA2

**Figures**:
- [fig2a_2d_vs_3d_transfer.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig2a_2d_vs_3d_transfer.png) / [.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig2a_2d_vs_3d_transfer.pdf)
- [fig2b_handoff_success.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig2b_handoff_success.png) / [.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig2b_handoff_success.pdf)

### Cross-Kitchen Generalization (Same Kitchen LOO vs. New Kitchen LOSO, Zero Rendering)

| Pose Selector / Representation | Model Overhead | Latency / Pose | Same Kitchen AUC | New Kitchen AUC | New Kitchen Top-1 SR |
|---|---|---:|---:|---:|---:|
| Random pose (uniform grid) | 0 | 0 ms | 0.50 | 0.50 | 17.9% |
| Action variance (Policy GMM) | Policy only | 26.6 ms | — | 0.39 | **0%** (0/5) |
| Best view (Max target 3D vis) | 0 | < 1 ms | — | 0.73 | **20%** (1/5) |
| RGB features (Policy 2D, 208-D) | Policy only | 26.6 ms | **0.84** | **0.28** (-0.56) | **40%** (2/5) |
| **V-JEPA2 (16 GB ViT-Giant, 1408-D)** | **16 GB WM** | **111.1 ms** | **0.84** | **0.58** (-0.26) | **60%** (3/5) |
| **3D spatial (Ours, 6-D linear)** | **< 1 KB** | **0.01 ms** | **0.79** | **0.81** (+0.02) | **80%** (4/5) |

- **Additional multi-task & multi-policy LOSO check (`CloseDrawer` + `bc_xfmr_nav`)**:
  - `bc_xfmr / CloseDrawer`: RGB features `0.84 → 0.50` (Top-1 `0/3`) vs. 3D spatial `0.82 → 0.70` (Top-1 `1/3`).
  - `bc_xfmr_nav / CloseDrawer`: RGB features `0.75 → 0.64` (Top-1 `2/3`) vs. 3D spatial `0.77 → 0.73` (Top-1 **`3/3 = 100%`**).

**Takeaway**: Neither frozen 2D policy features (collapse to `0.28`) nor even a **16 GB V-JEPA2 external world model** (drops `0.84 → 0.58`, `111 ms/pose`) reliably predicts execution readiness across new kitchens. Lightweight **zero-render 3D spatial features** eliminate cross-scene domain shift (`0.81` AUC, `80%` Top-1 SR, `0.01 ms/pose`), directly justifying our lightweight, plug-in active-sensing architecture.

---

### Reproducibility Scripts
- [exp1_sensing_vs_execution.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp1_sensing_vs_execution.py) (RoboCasa `bc_xfmr` & `bc_xfmr_nav`, 4 tasks)
- [exp1_vla_pi05_libero.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp1_vla_pi05_libero.py) (OpenPI $\pi_{0.5}$ VLA on LIBERO-Spatial)
- [exp2_active_angle_regulation.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp2_active_angle_regulation.py) (4 RoboCasa tasks × 5 unseen kitchens)
- [extract_vjepa2_exp3_feats.py](file:///data/yjliu/robot/NWMM/scripts/motivation/extract_vjepa2_exp3_feats.py) (Frozen 16 GB V-JEPA2-AC feature extraction)
- [exp3_handoff_readiness.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp3_handoff_readiness.py) & [plot_motivation_figures.py](file:///data/yjliu/robot/NWMM/scripts/motivation/plot_motivation_figures.py)
