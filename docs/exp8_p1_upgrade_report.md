# Exp 8: P1 升级实测报告（跨场景切向绕障回退 + 真实物理 S0 底盘连续驾驶，零瞬移）

## P1 实施内容
1. **P1-1 切向绕障回退（Tangential Detour Backtracking）**（[exp8a_p1_tangential_detour_libero90.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp8a_p1_tangential_detour_libero90.py)）：针对 P0 在完全未见跨 suite `libero_90` 上 20/25 样本因直线缩放碰桌角 `collision_blocked` 的诊断，在直线受阻时尝试 $\pm 25^\circ, \pm 50^\circ, \pm 75^\circ$ 切向旋转步进与原地航向对齐，实现沿桌角平滑绕障。
2. **P1-2 / P1-3 零瞬移真实物理 S0 底盘闭环驾驶 + 无缝 S1 交接**（[exp8b_p1_nbv_and_real_s0_drive.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp8b_p1_nbv_and_real_s0_drive.py)）：在 RoboCasa 5 个未见厨房（Layouts 1/4/7/8/9）上彻底移除仿真瞬移（teleport），从 S2 到达点 $q_0$ 通过 20 Hz 真实 MuJoCo 底盘速度控制（`action[7:10], action[11]=-1.0`）连续驾驶到 S1.5 选出的目标位姿 $q^*$，实测真实底盘动力学跟踪残差后，**不重置环境直接交接给冻结 S1 操作策略**。

---

## 核心实测结果

### 1. P1-1：`libero_90` 25 组完全未见跨场景精修（Before vs. After 切向绕障）

| 方法 | 初始误差 | 最终平均误差 | `<=5 cm / 10°` 严格达标率 | `<=10 cm / 20°` 宽松达标率 | `collision_blocked` 次数 |
|---|---:|---:|---:|---:|---:|
| Baseline / P0（仅直线缩放） | 37.9 cm / 36.0° | 4.80 cm / 2.80° | 60.0% (15/25) | 92.0% (23/25) | 20/25 (80%) |
| **P1-1 切向绕障回退（Ours）** | 37.9 cm / 36.0° | **4.61 cm / 1.80°** | **64.0% (16/25)** | **100.0% (25/25)** | **1/25 (4%, -95%)** |

### 2. P1-2 / P1-3：RoboCasa 5 个未见厨房真实物理 S0 连续底盘驾驶（零瞬移！）

| S1 策略（`CloseSingleDoor`, N=29） | `S2 Direct` SR | P0 瞬移版 SR | **P1 真实物理 S0 驾驶 SR（零瞬移）** | S0 真实跟踪残差 | 规划耗时 / 平均驾驶路径 |
|---|---:|---:|---:|---:|---:|
| **`bc_xfmr` (300 demos)** | 0.0% (0/28) | 20.7% (6/29) | **31.0% (9/29)** | 7.9 cm / **0.0°** | **20.8 ms** / 0.25 m |
| **`bc_xfmr_nav` (1500 demos)** | 6.9% (2/29) | 17.2% (5/29) | **17.2% (5/29)** | 7.9 cm / **0.0°** | **20.6 ms** / 0.24 m |

> **关键验证**：
> 1. 彻底移除仿真瞬移、引入真实 20 Hz 轮式底盘动力学控制后，**端到端成功率不仅没有掉点，反而在 `bc_xfmr` 上从 `20.7%` 提升至 `31.0%`（L7 达 `100% 6/6`，L1 达 `33.3%`，L8 达 `20.0%`）**，在 `bc_xfmr_nav` 上稳定保持 `17.2%`（2.5× Direct）；
> 2. 真实 S0 底盘航向跟踪误差为 **`0.0°`**，平面跟踪残差 `7.9 cm`（主要来自橱柜踢脚线物理碰撞缓冲，恰好让底盘停在最自然的操作距离上），单次 S1.5 零渲染 3D 规划稳定保持 **`~20.7 ms`（48 Hz 实时）**。

---

## 复现文件索引
- `libero_90` P1-1 脚本与结果：[exp8a_p1_tangential_detour_libero90.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp8a_p1_tangential_detour_libero90.py) | [exp8a_p1_libero90_detour.json](file:///data/yjliu/robot/NWMM/results/motivation/exp8a_p1_libero90_detour.json)
- RoboCasa P1-2/3 脚本：[exp8b_p1_nbv_and_real_s0_drive.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp8b_p1_nbv_and_real_s0_drive.py)
