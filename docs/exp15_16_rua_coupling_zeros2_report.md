# Exp 15 & Exp 16 Report: S1-Free RUA Comparison, Bidirectional Tight Coupling, Zero-S2 Self-Adaptation & Real-Time Drift Recovery

## 1. Motivation & Research Questions
Following the 12/27 research review meeting (Prof. Yang & Prof. Li), we conducted four targeted closed-loop MuJoCo evaluations across **5 strictly unseen RoboCasa kitchens** (`Layouts 1, 4, 7, 8, 9`, `N = 28` paired non-zero arrival episodes across `small / medium / large` regimes + `TurnOnMicrowave` multi-task check) to answer:

1. **S1-Free RUA Question (Prof. Li)**: *"With Robot-Use Agents (RUA) + Skydive ($\ge 5\text{ Hz}$ low-latency video) + GPT-Ada controlling robots directly without an S1 VLA/WAM policy (`VLM → 3D Waypoints → IK/OSC`), does the spatial/embodiment gap disappear, and how does our coupled `S1.5 + S1` compare?"*
2. **Tight Bidirectional Coupling & Real-Time Recovery Question (Prof. Yang)**: *"How is the 3D middleware (`S1.5`) coupled step-by-step with both upper `S2` and lower `S1` in real time, rather than acting as an isolated geometric module?"*
3. **Local Edge & Zero-S2 Question (Prof. Yang & Prof. Li)**: *"Can the entire stack run 100% on-device without cloud dependency, survive mid-task S2 dropouts, and even self-adapt when **no S2 VLM exists at all** (Zero-S2 pure-S1 self-bootstrapping)?"*

---

## 2. Quantitative Comparison Against S1-Free RUA (`Exp 15` & `Exp 15B`)

### 2.1 Unseen Kitchen Results (`CloseSingleDoor` `N=28` Paired Episodes & `TurnOnMicrowave` `N=6`)

| Paradigm / System Configuration | Uses S1? | Base Alignment | 3D Memory | `CloseSingleDoor` SR (`N=28`) | Coarse Arrival (`med+lg`, `N=18`) | `TurnOnMicrowave` (`L7`, `N=6`) | Dominant Failure Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Standard `S2 → S1` Direct** ([Exp 4](file:///data/yjliu/robot/NWMM/docs/exp4_e2e_s2_s15_s1_validation_report.md)) | Frozen `S1` | None (`39.3 cm` off) | None | `0.0%` (0/28) | `0.0%` (0/18) | `0.0%` | Viewpoint & kinematic OOD outside `15 cm` S1 basin |
| **`RUA-Direct` (`VLM → Depth + 3D OSC`)** ([exp15](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15_s1_free_rua_comparison.py)) | **NO S1** | None (`39.3 cm` off) | Single-View 3D | **`0.0%`** (0/28) | **`0.0%`** (0/18) | **`0.0%`** (0/6) | `25%` arm reach / 2D-3D drift (`>8.5 cm`); `75%` hinge contact slip/jam |
| **`Ideal-Skydive-5Hz-RUA` (`5 Hz Oracle 3D → OSC`)** ([exp15](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15_s1_free_rua_comparison.py)) | **NO S1** | None (`39.3 cm` off) | **5 Hz Oracle 3D** | **`7.1%`** (2/28) | **`11.1%`** (2/18) | **`0.0%`** (0/6) | Reaches `2.76 cm` of surface, yet **`92.9%` fail on hinged arc compliance** |
| **`RUA + S1.5` (`VLM ↔ S1.5 Base Align → 3D OSC`)** ([exp15b](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15b_calibrated_bidir_and_zeros2.py)) | **NO S1** | 20 Hz `S0` (`p*`) | 2 cm Voxels | `0.0%` (0/28) | `0.0%` (0/18) | `0.0%` (0/6) | Improves EEF reach (`7.4 → 4.7 cm`), but lacks 20 Hz contact compliance |
| **Ours: Zero-Privilege Edge `S2 ↔ S1.5 ↔ S1`** ([Exp 9](file:///data/yjliu/robot/NWMM/docs/exp9_zero_privilege_s2_s15_s0_report.md) / [exp15](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15_s1_free_rua_comparison.py)) | Frozen `S1` (0 Retrain) | 20 Hz `S0` (`8.7 cm` med) | **2 cm Voxels (`20.5 ms`)** | **`28.6%`** (8/28) | **`44.4%`** (8/18) | **`20.0%`** ([Exp 4](file:///data/yjliu/robot/NWMM/docs/exp4_e2e_s2_s15_s1_validation_report.md)) | **Matches Oracle Seg (`28.6%`), 100% On-Device (`Qwen2.5-VL-3B`)** |
| **Ours (`Oracle-Seg + Macro & Micro 0.37 ms 3D→S1`)** ([exp12](file:///data/yjliu/robot/NWMM/scripts/motivation/exp12_3d_map_to_s1_s2_coupling.py)) | Frozen `S1` (0 Retrain) | 20 Hz `S0` (`p*`) | **2 cm Voxels + 3D→S1** | **`32.1%`** (9/28) | — | — | **Unseen L8 jumps `0.0% → 75.0%` (`+7.1 pp` over Pose-Only)** |

> [!IMPORTANT]
> **Why Removing S1 (RUA / Skydive) Does NOT Eliminate the Gap**: Even when an S1-free RUA is granted **zero perception error and 5 Hz continuous 3D updates (`Ideal-Skydive-5Hz-RUA`)**, it achieves only **`7.1%` (`2/28`)** on `CloseSingleDoor` and **`0.0%`** on `TurnOnMicrowave`! It reaches within `2.76 cm` of the target, proving the bottleneck is **physical**: (1) unaligned mobile base poses constrain the 7-DoF arm's sweep workspace, and (2) articulated hinges and small buttons require **20–50 Hz closed-loop visuomotor contact compliance (`S1`)**, which discrete 5 Hz RUA waypoints cannot replace.

---

## 3. Step-by-Step Bidirectional Coupling & Real-Time Drift Recovery (`Exp 10`, `Exp 12`, `Exp 13`, `Exp 15B`, `Exp 16`)

### 3.1 Four-Way Proof That `S1.5` Is Tightly Coupled (Not an Isolated 3D Add-On)
1. **Upward `S1.5 → S2` 3D Geometric Sanity & Close-FOV Audit**:
   - In close-range arrivals (`small` regime, `~21.8 cm`), `Qwen2.5-VL-3B`'s 2D bounding box saturates the camera FOV and bleeds onto adjacent cabinets (`59.9 cm` 3D centroid error in one-way `S2 → S1.5`).
   - `S1.5` detects close-FOV saturation / depth spread in 3D, drives `S0` back `-0.28 m` to re-query `S2` from an unsaturated vantage, and enforces multi-view 3D consensus (`||c_2 - c_1|| <= 0.44 m`), cutting close-FOV centroid error by **60%** (`59.9 cm → 23.9 cm`, reaching `2.2–2.5 cm` on unseen L1/L7 in [exp15b](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15b_calibrated_bidir_and_zeros2.py)) and close-FOV base pose error from `33.3 cm → 13.5 cm`.
2. **Macro `S1.5 ↔ S1` Policy-Conditioned Readiness Probe (`20.5 ms` GPU Zero-Render)**:
   - Decoupled 3D-Geometry-Only placement (`0.55 m` along 3D PCA normal without `S1` camera frustum & readiness probe, [exp10](file:///data/yjliu/robot/NWMM/scripts/motivation/exp10_coupling_and_drift_recovery.py)): **`0.0%` SR** (`37.3 cm` pose error).
   - `S1`-Coupled `S1.5`: **`34.5%` SR** (`10.3 cm` pose error, `21.9 ms` planning, `1.95 GB` peak VRAM).
3. **Micro `S1.5 → S1` 20 Hz Action Residual & Obstacle Shield (`0.34–0.37 ms/step`)**:
   - Pure `3D → S1` without `S1.5` base mobilization ([exp14](file:///data/yjliu/robot/NWMM/scripts/motivation/exp14_3d_map_assisted_s1_no_s15.py)): **`0.0%` SR** across all non-zero arrivals.
   - Macro `S1.5` + Micro distance-gated `3D → S1` residual (smoothly decaying to `0` inside the `<9 cm` contact zone so native `S1` compliance is preserved): lifts `Pose-Only` from **`25.0% → 32.1%` (`+7.1 pp`, L8: `0% → 75%`)** in [exp12](file:///data/yjliu/robot/NWMM/scripts/motivation/exp12_3d_map_to_s1_s2_coupling.py) and from **`10.7% → 17.9%` (L7: `16.7% → 66.7%`)** under zero-privilege local VLM in [exp15](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15_s1_free_rua_comparison.py).
4. **Real-Time Online Mid-Execution Physical Wheel-Slip Recovery ([exp16](file:///data/yjliu/robot/NWMM/scripts/motivation/exp16_zero_s2_and_drift_recovery.py))**:
   - At `step = 24` of `S1` manipulation, we inject a real MuJoCo physical wheel-slip velocity disturbance producing a **`61.0 cm` mean base drift**:
     - **Frozen `S1` Alone (No `S1.5` Recovery)**: **`0.0%` (0/28)** across all 5 unseen kitchens.
     - **`S1.5` Closed-Loop Recovery** (safe OSC arm retraction $\to$ non-destructive pure-GPU re-optimization on persistent $\mathcal{M}_t$ in **`20.8 ms` with `0` VLM re-queries** $\to$ 20 Hz `S0` re-alignment $\to$ `3D → S1` resumption): **`28.6%` (8/28)** overall (**Unseen L7: `83.3%`**, **Unseen L8: `50.0%`**), recovering **100% of nominal unperturbed accuracy**!

---

## 4. Pure Local Edge Stack, Disconnected Fallback & Zero-S2 Self-Adaptation (`Exp 11` & `Exp 16B`)

| Deployment Mode | Cloud API | Local VLM (`Qwen2.5-VL-3B`) | `S1.5` 3D Runtime | Unseen Kitchen SR (`N=28`) | Safety / Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure Cloud `S2 → S1` (Offline / Blackout)** | Required | None | None | **`0.0%`** | Total failure under network loss |
| **Mode C: Complete `Zero-S2` (`S1` Jacobian + 3D Protrusion)** ([exp16b](file:///data/yjliu/robot/NWMM/scripts/motivation/exp16b_zero_s2_protrusion_s1.py)) | **0** | **0 (No VLM Loaded!)** | Active (`29.3 ms`) | **`6.9%` (L8: `40.0%`)** | **100% Collision-Free**; `0` VLM VRAM; unlocks L8 from `0% → 40%` |
| **Mode B-Fallback: Mid-Task S2 Dropout (`1-Shot → 0 Queries`)** ([exp11](file:///data/yjliu/robot/NWMM/scripts/motivation/exp11_cloud_vs_local_fallback.py)) | **0** | Drops after View 1 | Persistent $\mathcal{M}_t$ (`22.4 ms`) | **`21.4%` (Med: `50.0%`)** | **100% Collision-Free**; survives total VLM dropout mid-scan |
| **Mode B-Full: 100% On-Device Edge Stack** ([Exp 9](file:///data/yjliu/robot/NWMM/docs/exp9_zero_privilege_s2_s15_s0_report.md)) | **0** | Active On-Device | Active (`23.6 ms`, `<2 GB`) | **`28.6%` (Coarse: `44.4%`)** | **100% Collision-Free**; matches Oracle simulator segmentation |

---

## 5. Reproducibility Index
- **Scripts**:
  - S1-Free RUA vs. Coupled Evaluation: [exp15_s1_free_rua_comparison.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15_s1_free_rua_comparison.py) & [exp15b_calibrated_bidir_and_zeros2.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp15b_calibrated_bidir_and_zeros2.py)
  - Online 61 cm Drift Recovery & Zero-S2 Attribution: [exp16_zero_s2_and_drift_recovery.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp16_zero_s2_and_drift_recovery.py) & [exp16b_zero_s2_protrusion_s1.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp16b_zero_s2_protrusion_s1.py)
  - 3-Way Zero-Privilege Coupled Demo Renderer: [render_coupled_rua_s15_demo.py](file:///data/yjliu/robot/NWMM/scripts/motivation/render_coupled_rua_s15_demo.py)
  - Presentation & Figure Builder: [build_1227_figures_and_ppt.py](file:///data/yjliu/robot/NWMM/scripts/motivation/build_1227_figures_and_ppt.py)
- **Videos & Presentations**:
  - Upgraded 3-Way Demo Video: [s2s1_rua_s15_coupled_demo.mp4](file:///data/yjliu/robot/NWMM/results/motivation/videos/s2s1_rua_s15_coupled_demo.mp4)
  - Upgraded Presentation Deck: [Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx](file:///data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx)
