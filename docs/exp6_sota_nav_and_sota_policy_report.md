# Exp 6: Real Navigation Arrival Error & SOTA VLA ($\pi_{0.5}$) / SOTA WAM (GAM) Accuracy Report

## 实验目的
用具体实验数据回答：**“当前最 SOTA 的导航模型 + 最 SOTA 的操作策略直接拼接，Accuracy 到底如何？粗到达问题是否真的存在？”**

本实验由两部分闭环实测组成（共 255 次真实 MuJoCo 闭环操作 rollout）：
1. **Exp 6A（真实导航停靠误差实测）**：在 RoboCasa 5 个完全未见厨房（Layouts 1, 4, 7, 8, 9）上，实测标准 ObjectNav（停止阈值 `1.0 m / 0.8 m / 0.6 m`，满足目标可见与无碰撞）以及真实跨厨房 1500-demo 端到端导航策略 `BC-Nav`（`place_robot_for_nav=True`，平均起点距目标 `160 cm`）的**真实底盘停靠误差与直接操作成功率**。
2. **Exp 6B + Exp 5（两大 SOTA 操作策略在相同 45 组未见任务导航到达点上的端到端对照）**：在 LIBERO-Spatial 5 个严格未见 held-out 任务（`task_ids = 1, 3, 5, 7, 9`）× 3 档导航到达误差（`small ~16.8 cm / 10.4°`、`medium ~29.8 cm / 27.2°`、`large ~42.4 cm / 40.2°`）× 3 trials = **45 组相同到达点**上，分别跑满 **3B SOTA VLA（OpenPI $\pi_{0.5}$）**（90 rollouts）与 **14 GB SOTA WAM（GAM）**（90 rollouts），对比 `Nav Direct` vs. `Nav + S1.5`。

---

## 核心实验数值

![Exp 6 SOTA Nav + SOTA VLA/WAM Validation](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig6_sota_nav_plus_sota_vla_wam.png)

### 1. Exp 6A：真实导航在 5 个未见厨房的停靠误差（证明粗到达客观存在）

| 导航方式（5 个未见 RoboCasa 厨房） | 样本数 | 实测平均 XY 误差（中位数） | 实测平均航向误差 | 直接交接操作 SR |
|---|---:|---:|---:|---:|
| ObjectNav（标准 `d_stop ≤ 1.0 m`） | 20 | **38.9 cm** (30.2 cm) | **22.6°** | **0.0%** (0/20) |
| ObjectNav（较严 `d_stop ≤ 0.8 m`） | 20 | **34.1 cm** (26.5 cm) | **25.5°** | **5.0%** (1/20) |
| ObjectNav（极严 `d_stop ≤ 0.6 m`） | 20 | **39.9 cm** (36.0 cm) | **29.7°** | **0.0%** (0/20) |
| 真实跨厨房 `BC-Nav`（1500 demos，平均起点 160 cm） | 15 | 最近 **125.2 cm** / 终点 **147.9 cm** | **75.5°** | **6.7%** (1/15) |

> **关键证据**：即便导航严格满足 `0.6–1.0 m` ObjectNav 成功条件且目标清晰可见，实际底盘相对操作盆地的残余误差依然高达 **`34.1–39.9 cm / 22.6°–29.7°`**（恰好落在下面 `medium` 与 `large` 档位区间！）。

### 2. Exp 6B + Exp 5：两大 SOTA 操作策略在相同 45 组导航到达点上的 Accuracy（180 次真实闭环 Rollout）

| 导航到达误差档位（实测均值） | 3B SOTA VLA (`OpenPI π0.5`) Direct | **3B SOTA VLA + S1.5** | 14 GB SOTA WAM (`GAM`) Direct | **14 GB SOTA WAM + S1.5** | S1.5 精修后残余误差 |
|---|---:|---:|---:|---:|---:|
| `small` (`16.8 cm / 10.4°`, N=15) | 86.7% (13/15) | **100.0% (15/15)** | 53.3% (8/15) | **93.3% (14/15)** | 4.5 cm / 2.6° |
| `medium` (`29.8 cm / 27.2°`, N=15) | **26.7% (4/15)** | **93.3% (14/15)** | **13.3% (2/15)** | **86.7% (13/15)** | 3.4 cm / 3.5° |
| `large` (`42.4 cm / 40.2°`, N=15) | **0.0% (0/15)** | **100.0% (15/15)** | **0.0% (0/15)** | **100.0% (15/15)** | 2.1 cm / 2.0° |
| **总计 Overall (N=45, 180 rollouts)** | **37.8% (17/45)** | **97.8% (44/45)** | **22.2% (10/45)** | **93.3% (42/45)** | **3.3 cm / 2.7°** |

---

## 核心结论
1. **粗到达问题 100% 真实存在且无法靠收紧导航距离阈值自然解决**：在 5 个未见厨房中，即便把 ObjectNav 停止阈值收紧到 `0.6–0.8 m`，底盘相对操作盆地的实测误差依然稳定在 **`34–40 cm / 23°–30°`**。
2. **在真实的 30–42 cm 导航到达误差下，最 SOTA 的 VLA（$\pi_{0.5}$）和 WAM（GAM）都会严重崩塌**：
   - `medium`（~30 cm）档：**3B VLA $\pi_{0.5}$ 仅 `26.7%`**，**14 GB WAM GAM 仅 `13.3%`**；
   - `large`（~42 cm）档：**两者全部崩塌至 `0.0% (0/15)`**。
3. **加入轻量 S1.5（中位延迟 `205 ms`，压至 `3.3 cm / 2.7°`）后，两大 SOTA 策略全部恢复至近 100%**：
   - **3B SOTA VLA (`OpenPI π0.5`)**：**`37.8% → 97.8%` (+60.0 pp)**，`large` 档 `0.0% → 100.0%`；
   - **14 GB SOTA WAM (`GAM`)**：**`22.2% → 93.3%` (+71.1 pp)**，`large` 档 `0.0% → 100.0%`。

---

## 复现文件索引
- 脚本：[exp6a_real_nav_arrival_error.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp6a_real_nav_arrival_error.py) | [exp6b_sota_vla_pi05_e2e.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp6b_sota_vla_pi05_e2e.py) | [analyze_and_plot_exp6.py](file:///data/yjliu/robot/NWMM/scripts/motivation/analyze_and_plot_exp6.py)
- 汇总数据：[exp6_unified_summary.json](file:///data/yjliu/robot/NWMM/results/motivation/exp6_unified_summary.json)
- 对比图：[fig6_sota_nav_plus_sota_vla_wam.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig6_sota_nav_plus_sota_vla_wam.png) | [fig6_sota_nav_plus_sota_vla_wam.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig6_sota_nav_plus_sota_vla_wam.pdf)
