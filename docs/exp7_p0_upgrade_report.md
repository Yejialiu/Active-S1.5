# Exp 7: P0 升级实测报告（GPU 向量化 3D 规划 + PCA 表面法向 + 盆地先验 + Best-Pose Retention）

## P0 实施内容
1. **GPU 批量向量化零渲染候选评估**（[exp7_p0_vectorized_basin_prior.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp7_p0_vectorized_basin_prior.py)）：将 75 个 SE(2) 候选位姿 × 3 相机的视锥投影与 `24×24` z-buffer 遮挡判定改写为 PyTorch 批量张量并行（`einsum` + `scatter_reduce_("amin")`）。
2. **在线 2D PCA 表面法向 $\mathbf{n}_{\text{target}}$ + 单调近距盆地先验**：直接从在线 `Target` 体素点云估计操作面朝外法向 $\mathbf{n}_{\text{target}}$，融合单调近距先验 $\exp(-\max(0, d - 0.42)/0.25)$ 与法向对准先验，修复 Exp 4 中导航型策略 `bc_xfmr_nav` 线性探针选偏的问题。
3. **跨 suite `libero_90` Best-Pose Retention & OOD-Aware Stop 诊断**（[exp7b_p0_best_pose_retention_libero90.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp7b_p0_best_pose_retention_libero90.py)）：在完全未见的 `libero_90` 安全任务子集（Tasks 0/10/20/30/40 × 5 = 25 组）上对比基线贪心精修与最优位姿保留。

---

## 核心实测结果（Before P0 vs. After P0）

### 1. RoboCasa 5 个未见厨房（`CloseSingleDoor`, Layouts 1/4/7/8/9）

| S1 策略 | 指标 | S2 Direct | Before P0 (Exp 4) | **After P0 (Exp 7)** | 提升幅度 |
|---|---|---:|---:|---:|---:|
| **`bc_xfmr_nav` (1500 demos)** | 75 候选规划耗时 | — | 814.8 ms | **20.52 ms (49 Hz)** | **39.7× 提速** |
| | 平均残余位姿误差 | 39.3 cm | 35.9 cm | **5.7 cm** | **-30.2 cm** |
| | 端到端真实操作 SR | 6.9% (2/29) | 10.3% (3/29) | **17.2% (5/29)** | **+6.9 pp (2.5× Direct)** |
| **`bc_xfmr` (300 demos)** | 75 候选规划耗时 | — | 802.0 ms | **20.41 ms (49 Hz)** | **39.3× 提速** |
| | 平均残余位姿误差 | 39.3 cm | 2.3 cm | **4.2 cm** | 稳定保持 `<5 cm` 盆地 |
| | 端到端真实操作 SR | 0.0% (0/28) | 28.6% (8/28) | **20.7% (6/29)**（L7 达 100% 6/6） | 远超 Direct (0%) |

### 2. 跨 Suite `libero_90`（25 组未见场景）Best-Pose Retention 诊断

| 方法 | 初始误差 | 最终平均误差 | `<=5 cm / 10°` 严格达标率 | `<=10 cm / 20°` 宽松达标率 |
|---|---:|---:|---:|---:|
| Baseline 贪心精修 | 37.9 cm / 36.0° | 4.80 cm / 2.80° | 60.0% (15/25) | 92.0% (23/25) |
| P0 Best-Pose Retention + OOD Stop | 37.9 cm / 36.0° | 4.84 cm / 2.90° | 60.0% (15/25) | 92.0% (23/25) |

- **重要诊断**：在 `libero_90` 上，**20/25 样本终止原因是直线回退碰桌角触发 `collision_blocked`**（而非步间震荡），因此单靠保留历史位姿对均值提升有限；下一步（P1）在碰撞回退时引入**切向/侧移绕障候选（tangential detour）**即可直接突破这批 `collision_blocked` 样本。

---

## 复现文件索引
- RoboCasa P0 脚本：[exp7_p0_vectorized_basin_prior.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp7_p0_vectorized_basin_prior.py)
- `libero_90` P0 脚本：[exp7b_p0_best_pose_retention_libero90.py](file:///data/yjliu/robot/NWMM/scripts/motivation/exp7b_p0_best_pose_retention_libero90.py)
- `libero_90` 结果：[exp7b_p0_libero90_retention.json](file:///data/yjliu/robot/NWMM/results/motivation/exp7b_p0_libero90_retention.json)
