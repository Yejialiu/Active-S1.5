# Exp 5: SOTA WAM (14 GB GAM) End-to-End Validation Under S2 Arrival Errors

## 实验设置
验证在 **SOTA 3D-aware World Action Model（14 GB 冻结 GAM, `Geometric-Action-Model`）** 作为本地 S1 执行策略时，S2 粗规划到达误差对端到端操作成功率的冲击，以及加入 **S1.5 闭环位姿精修（复用 GAM 自带冻结 DA3 3D 视觉主干 + 5.6M 轻量 Pose/Gate 头，零额外世界模型、零图像渲染）** 后的真实端到端操作恢复效果。

- **严格未见任务集**：LIBERO-Spatial 全部 5 个 held-out 奇数任务（`task_ids = 1, 3, 5, 7, 9`，pose/gate 头仅在偶数任务 `0, 2, 4, 6, 8` 上训练）。
- **S2 粗规划到达误差档位**：
  - `small`：$r \le 20\text{ cm}, |\Delta\text{yaw}| \le 20^\circ$（实测均值 `16.8 cm / 10.4°`）
  - `medium`：$r \le 35\text{ cm}, |\Delta\text{yaw}| \le 45^\circ$（实测均值 `29.8 cm / 27.2°`）
  - `large`：$r \le 50\text{ cm}, |\Delta\text{yaw}| \le 90^\circ$（实测均值 `42.4 cm / 40.2°`）
- **规模**：5 任务 × 3 档 × 3 trials = **45 组无碰撞 S2 到达点 × 2 条件 = 90 次真实 14 GB GAM WAM 闭环操作 rollout**（所有初始位姿与精修中间/终点位姿均通过 MuJoCo `contact + mj_geomDistance` 安全检查）。

---

## 核心结果

![Exp 5 SOTA WAM GAM End-to-End Validation](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig5_sota_wam_gam_e2e.png)

### 1. 不同 S2 粗规划到达误差档位下的端到端操作成功率

| S2 到达误差档位 | 初始平均误差 | `S2 Direct → 14 GB GAM WAM` | **`S2 + S1.5 → 14 GB GAM WAM`** | S1.5 精修后误差 | 绝对增益 |
|---|---:|---:|---:|---:|---:|
| `small` ($r \le 20\text{ cm}, \pm 20^\circ$) | 16.8 cm / 10.4° | 53.3% (8/15) | **93.3% (14/15)** | 4.5 cm / 2.6° | +40.0 pp |
| `medium` ($r \le 35\text{ cm}, \pm 45^\circ$) | 29.8 cm / 27.2° | 13.3% (2/15) | **86.7% (13/15)** | 3.4 cm / 3.5° | +73.3 pp |
| `large` ($r \le 50\text{ cm}, \pm 90^\circ$) | 42.4 cm / 40.2° | **0.0% (0/15)** | **100.0% (15/15)** | 2.1 cm / 2.0° | **+100.0 pp** |
| **总计 (Overall, N=45)** | **29.7 cm / 25.9°** | **22.2% (10/45)** | **93.3% (42/45)** | **3.3 cm / 2.7°** | **+71.1 pp** |

### 2. 5 个严格未见任务分解

| Unseen Task | 任务指令 | `S2 Direct` SR | **`S2 + S1.5` SR** | 初始 → 精修后误差 |
|---|---|---:|---:|---:|
| Task 1 | pick up the black bowl next to the ramekin and place it on the plate | 33.3% (3/9) | **100.0% (9/9)** | 31.0 cm / 19.9° → 3.6 cm / 3.3° |
| Task 3 | pick up the black bowl on the cookie box and place it on the plate | 33.3% (3/9) | **100.0% (9/9)** | 28.3 cm / 26.8° → 4.0 cm / 2.8° |
| Task 5 | pick up the black bowl on the ramekin and place it on the plate | 33.3% (3/9) | **100.0% (9/9)** | 29.0 cm / 20.0° → 4.1 cm / 2.8° |
| Task 7 | pick up the black bowl on the stove and place it on the plate | 0.0% (0/9) | **66.7% (6/9)** | 29.9 cm / 33.3° → 2.5 cm / 2.9° |
| Task 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 11.1% (1/9) | **100.0% (9/9)** | 30.3 cm / 29.5° → 2.2 cm / 1.7° |

---

## 核心结论

1. **即使是 14 GB 3D-aware SOTA WAM（GAM），在 S2/S1/S0 分层架构下也严重受制于位姿偏移**：
   - 在 `small`（~16.8 cm）误差下成功率已从 100% 掉到 **53.3%**；
   - 在典型 S2 误差 `medium`（~29.8 cm / 27.2°）下骤降至 **13.3% (2/15)**；
   - 在 `large`（~42.4 cm / 40.2°）下完全崩塌至 **0.0% (0/15)**。
2. **加入轻量 S1.5 后实现端到端满血恢复**：
   - 仅用 **2.38 步**、中位延迟 **`205 ms`**（远快于云端 S2 往返延迟，且零额外显存/世界模型），即将平均位姿误差从 `29.7 cm / 25.9°` 压降至 **`3.3 cm / 2.7°`**（77.8% 满足 `5 cm / 10°` 严格阈值）；
   - 真实端到端 14 GB GAM WAM 操作成功率从 **`22.2%` 飙升至 `93.3%`（+71.1 pp）**，其中 4/5 未见任务达到 **100.0% (9/9)**，`large` 误差档达到 **100.0% (15/15)**。

---

## 复现文件索引
- 脚本：[exp5_sota_wam_gam_e2e.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp5_sota_wam_gam_e2e.py) | [analyze_and_plot_exp5.py](file:///data/yjliu/robot/NWMM/scripts/motivation/analyze_and_plot_exp5.py)
- 汇总数据：[exp5_wam_gam_summary.json](file:///data/yjliu/robot/NWMM/results/motivation/exp5_wam_gam_summary.json)
- 对比图：[fig5_sota_wam_gam_e2e.png](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig5_sota_wam_gam_e2e.png) | [fig5_sota_wam_gam_e2e.pdf](file:///data/yjliu/robot/NWMM/results/motivation/figures/fig5_sota_wam_gam_e2e.pdf)
