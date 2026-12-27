# GAM Robot-Camera Pose Prediction on LIBERO

## 汇报摘要

目标是在 manipulation 前，根据机器人自带 RGB 相机预测移动底座的 SE(2)
位姿修正，使机器人回到任务对应的 canonical manipulation pose。当前阶段只评估
pose adjustment，不把 manipulation success 与 pose success 混在一起。

当前最重要的结论：

1. Released GAM manipulation policy 在 canonical pose 的 LIBERO spatial tasks 上可用：
   10 个任务达到 10/10；但在 1 m、全 yaw 的随机 collision-free base pose 上为
   0/50。因此需要独立的 pose-adjustment stage。
2. 当前 pose 模型只使用机器人自带的两幅 RGB：`robot0_robotview` 和
   `robot0_eye_in_hand`，并加入 task language 和 EEF proprio；不使用 external
   `agentview` 作为模型输入。
3. 在训练 suite 内的未见 task 上，fresh-RGB closed-loop refinement 将平均误差从
   34.30 cm / 42.53 deg 降到 3.69 cm / 4.64 deg；72.9% 达到 5 cm / 10 deg，
   87.1% 达到 10 cm / 20 deg。所有保留样本和 endpoint 都通过碰撞检查。
4. 在完全未训练且 canonical target 也安全的 `libero_90` suite 子集上，平均误差从
   39.19 cm / 34.62 deg 降到 5.04 cm / 2.14 deg；56.0% 达到严格阈值，96.0%
   达到宽松阈值。其它四个 `libero_90` task 的 canonical target 本身与 fixture
   穿透，已被明确排除，不能作为 pose benchmark。
5. 当前结果支持“pose predictor 可以跨 task 改善 pose”，但尚不能支持“已解决跨
   scene/suite generalization”或“已经提高最终 manipulation success”的结论。

![Current result summary](figures/gam_libero_report/gam_pose_generalization_results.png)

## 建议汇报顺序

建议按以下 10 页组织口头汇报：

1. 问题：为什么 GAM manipulation 前需要 base-pose adjustment。
2. Canonical pose 10/10 与 broad random pose 0/50，建立问题动机。
3. 任务场景、robot cameras 和随机 base-pose setting。
4. 数据 target：current robot-frame delta，而不是 world-frame target regression。
5. 模型结构、冻结/训练参数规模和 closed-loop pipeline。
6. 单任务相机消融与 near-zero iterative refinement。
7. 多 suite、heldout-task split 和训练内未见 task 结果。
8. 完全未见 `libero_90` suite 结果。
9. 一个成功 refine 实例和一个残余 XY failure 实例。
10. 当前边界、下一步 leave-one-suite-out / OOD stop / manipulation handoff。

## 任务与场景

训练和 within-suite task generalization 使用四个 suite：

| Suite | 训练 task IDs | Heldout task IDs | 任务特点 |
| --- | --- | --- | --- |
| `libero_spatial` | 0,2,4,6,8 | 1,3,5,7,9 | 同类物体、不同空间关系 |
| `libero_object` | 0,2,4,6,8 | 1,3,5,7,9 | 不同物体、相似目标 |
| `libero_goal` | 0,2,4,6,8 | 1,3,5,7,9 | 不同 manipulation goal |
| `libero_10` | 0,2,4,6,8 | 1,3,5,7,9 | 长时程、多场景任务 |

严格 cross-suite 测试使用训练 manifest 中完全没有出现的 `libero_90`。原计划均匀
选取 task IDs `0,10,...,80`，但 explicit geom-distance audit 发现 task 50/60/70/80
的 canonical target 自身与 living-room/table fixture 穿透，因此正式报告只保留
target 安全的 task 0/10/20/30/40，共 25 个样本。这个过滤是安全性要求，不是按模型
结果挑选样本。

![LIBERO-90 task montage](figures/gam_libero_report/libero90_task_scene_montage.png)

Cross-suite 任务清单：

| Task ID | Language instruction |
| ---: | --- |
| 0 | close the top drawer of the cabinet |
| 10 | put the black bowl on top of the cabinet |
| 20 | turn on the stove |
| 30 | put the black bowl on the plate |
| 40 | put the frying pan on the cabinet shelf |

## 实验 Setting

每个样本先加载 LIBERO official init state，然后仅改变 robot root pose：

- XY 在以 canonical pose 为圆心、半径 0.5 m 的圆盘内按面积均匀采样；
- yaw 在 `[-90 deg, 90 deg]` 均匀采样；
- candidate 与环境发生 robot/non-robot contact 时拒绝并重采样；
- 相机分辨率为 224 x 224；
- pose correction 后重新从 simulator 渲染两幅 robot RGB；
- 每个 trajectory 最少执行一次、最多执行六次 correction；
- candidate correction 按 `1, .75, .5, .25, .125, .0625` 尺度做碰撞回退。

碰撞判定不是只读 `sim.data.contact`：LIBERO 中 Panda root 和部分 fixture
是 world-welded/static geom，static-static 穿透可能没有 contact。当前每次候选
位姿和 endpoint 都同时执行 contact 检查与 `mujoco.mj_geomDistance` 检查，几何
穿透容忍度为 `0.1 mm`；发现任一 robot/environment geom 距离小于该阈值就拒绝
该 pose。因而旧的 contact-only 数据不再用于下面的精度结论。

![Top-down setting](figures/gam_libero_report/libero90_topdown_setting_task20.png)

同一 task 下不同初始 pose 的真实 birdview：

![Multiple base poses](figures/gam_libero_report/libero90_multiple_pose_birdview_task20.png)

`galleryview` 和 `birdview` 只用于汇报可视化与安全检查。模型的视觉输入严格为：

```text
robot0_robotview RGB
robot0_eye_in_hand RGB
```

## Pose Target

监督目标不是 world-frame subtraction。对于当前 world pose
`q=(x,y,yaw)` 和 task canonical pose `q*`：

```text
[dx_robot, dy_robot] = R(yaw)^T ([x*, y*] - [x, y])
dyaw = wrap(yaw* - yaw)
```

推理时再用 inverse SE(2) transform 将 robot-frame delta 应用回 world pose。这样
相同视觉运动在不同 robot yaw 下仍使用一致的 robot-relative target，避免常见的
world/robot axis sign 错误。

## 模型与 Pipeline

![Pipeline and model size](figures/gam_libero_report/gam_pose_pipeline_and_model.png)

### 输入与特征维度

| 模态 | 处理 | 输出维度 |
| --- | --- | ---: |
| `robot0_robotview` | GAM DA3 4 x 4 grid，每 token 固定投影到 128D | 2048 |
| `robot0_eye_in_hand` | 同上 | 2048 |
| Task language | Frozen T5-base pooled feature | 768 |
| EEF proprio | canonical position + axis-angle + gripper | 7 |
| 合计 | 拼接后输入 pose/gate heads | **4871** |

### 参数规模

| 组件 | 参数量 | 训练状态 |
| --- | ---: | --- |
| GAM DA3-Giant student | 2,542,429,137 | frozen |
| T5-base encoder | 109,628,544 | frozen |
| Pose MLP | 4,344,337 | trainable |
| Continue gate | 1,257,231 | trainable |
| Pose + gate trainable total | **5,601,568** | trainable |
| Released GAM future predictor | 210,201,095 | 本 pose head 不使用 |
| Released GAM action head | 7,177,784 | 本 pose head 不使用 |

Pose head 为 `LayerNorm -> Linear(4871,768) -> GELU -> Dropout ->
Linear(768,768) -> GELU -> Linear(768,3) -> Tanh`。输出 scale 为
`[0.5 m, 0.5 m, 90 deg]`。

Continue gate 为 `LayerNorm -> Linear(4871,256) -> GELU -> Dropout ->
Linear(256,1)`，target residual 超过 2 cm 或 2 deg 时标为 continue。由于 stop
样本较少，使用 class-balanced BCE。

当前 checkpoint 文件约 22 MB；released spatial GAM checkpoint 约 14 GB。运行时
只从 GAM checkpoint 恢复 DA3 student 作为 frozen visual backbone。

## 数据规模与 Split

当前 multi-suite 数据集：

```text
data/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_2p991
```

| Split | 样本数 | 说明 |
| --- | ---: | --- |
| Train | 1859 | collision-clean、canonical target 安全的四个 suite |
| Validation | 348 | 仅 seen task，用于 checkpoint/gate selection |
| Test | 784 | collision-clean；unsafe `libero_10` target tasks 已排除 |
| Cross-suite test | 25 | `libero_90` safe target tasks 0/10/20/30/40 x 5 poses |

训练图像和 validation/test 图像按 manifest 分离；heldout odd tasks 没有进入训练。
Cross-suite 的 `libero_90` image、task、proprio 和 pose label 均不进入训练或模型选择。

当前正式 checkpoint 没有序列化 optimizer、epoch 和 learning-rate 参数，因此正式汇报
不应把当前脚本默认值当作该 checkpoint 的确定训练超参数。可确定的信息以 checkpoint
JSON 中保存的结构、seed、feature cache、normalization 和 split 为准。

## 实验演进

### 1. Released GAM manipulation feasibility

| Protocol | Result | 结论 |
| --- | ---: | --- |
| LIBERO spatial，canonical base，10 tasks x 1 | 10/10 | released checkpoint 和本地 simulator integration 正常 |
| Task 2，canonical base，5 init states | 5/5 | canonical manipulation 稳定 |
| 1 m disk + full yaw，10 tasks x 5 | 0/50 | manipulation policy 不直接覆盖大 base-pose shift |

### 2. Manipulation entry basin

Task 2 的单变量 sweep：

| Perturbation | Success |
| --- | ---: |
| XY <= 0.1 m | 5/5 |
| XY <= 0.2 m | 4/5 |
| XY <= 0.3 m | 3/5 |
| yaw <= 10 deg | 5/5 |
| yaw <= 20 deg | 5/5 |
| yaw <= 45 deg | 2/5 |

联合 `10 cm / 20 deg` 在 10 tasks 上为 8/10；更严格的 `5 cm / 10 deg` 在全部
10 tasks 上为 10/10，并在两个 cabinet-sensitive tasks 上额外达到 10/10。因此当前
保守 manipulation handoff threshold 使用 5 cm / 10 deg。

### 3. Onboard camera ablation

早期单任务 100-sample heldout 结果：

| Input | Mean XY | Mean yaw | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: |
| wrist only | 6.73 cm | 3.51 deg | 44% | 78% |
| robotview only | **4.88 cm** | **2.48 deg** | **60%** | **89%** |
| robotview + wrist | 4.94 cm | 2.60 deg | 60% | 89% |

固定在 base 上的 robotview 对 base-pose recovery 最直接；wrist view 受到 arm pose
影响。双相机在这个早期小数据实验中没有优于 robotview-only，但为匹配 GAM 双图输入和
更复杂多任务场景，当前 multi-suite model 仍使用 robotview + wrist。

### 4. Near-zero supervision 与 iterative refinement

只在大范围随机 pose 上训练时，模型在已经接近 target 后仍预测约 8 cm correction，
导致第二步 oscillation。加入 near、micro 和 exact-zero train samples 后：

| Policy | Mean XY | Mean yaw | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: |
| old model, one refine | 5.07 cm | 2.68 deg | 60% | 90% |
| old model, always two | 5.18 cm | 3.58 deg | 48% | 94% |
| near-zero model, one refine | 5.28 cm | 2.93 deg | 58% | 88% |
| near-zero model, always two | **0.86 cm** | **0.89 deg** | **99%** | **100%** |

该实验说明 iterative refinement 必须有 near-zero/stop supervision，不能仅依靠大范围
pose regression。

### 5. Single-task wide-range adaptive refinement

在单个稳定 task 上，将范围扩展到 1 m / full yaw，并训练 learned gate：

- 200 个 pure wide-range test poses；
- 初始平均误差 69.1 cm / 84.5 deg；
- 最终平均误差 3.43 cm / 3.71 deg；
- 5 cm / 10 deg：94.5%；
- 10 cm / 20 deg：96.0%；
- accepted endpoints collision-free：100%。

这是单任务上最强的结果，但不能代表 multi-task 或 cross-suite generalization。

### 6. Multi-suite heldout-task generalization

训练四个 suite 的偶数 tasks，测试同 suite 的奇数 tasks。Fresh-RGB adaptive 评估
使用 collision-clean manifest 中保留下来的 85 个 heldout samples：

| Stage | Mean XY | Mean yaw | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: |
| Initial | 34.30 cm | 42.53 deg | 0% | 0% |
| Adaptive final | **3.69 cm** | **4.64 deg** | **72.9%** | **87.1%** |

98.8% 样本改善 XY，96.5% 改善 yaw，平均执行 3.18 次 correction；所有 accepted
endpoints collision-free。按 suite 的严格成功率：`spatial=68%`、`goal=72%`、
`object=96%`、`libero_10=30%`。

### 7. Strict cross-suite generalization

冻结同一 collision-clean checkpoint，直接测试训练完全未出现且 canonical target
安全的 `libero_90` task 0/10/20/30/40：

| Stage | Mean XY | Mean yaw | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: |
| Initial | 39.19 cm | 34.62 deg | 0.0% | 0.0% |
| Adaptive final | **5.04 cm** | **2.14 deg** | **56.0%** | **96.0%** |

100% 样本的 XY 和 yaw 均得到改善，且所有 accepted endpoints collision-free；17/25
样本因没有安全 candidate 而 `collision_blocked`。这说明新 collision-aware controller
不会把机器人推入桌体，但 OOD 下安全 backtracking 会牺牲收敛率。

## Refine 实例

### 成功实例：Task 20 / turn on the stove

Sample 12 从 43.2 cm / 44.0 deg 出发：

```text
step 0: 43.2 cm / 44.0 deg
step 1:  9.6 cm /  9.8 deg
step 2:  1.8 cm /  1.6 deg
```

每一列都是应用 correction 后从 simulator 重新渲染的 birdview、galleryview、
robotview 和 wrist view。

![Successful refinement](figures/gam_libero_report/libero90_refine_success_task20_sample12.png)

### 碰撞阻塞实例：Task 10 / black bowl on cabinet

Sample 5 的 correction 第一步曾将误差从 20.9 cm / 80.7 deg 降到 3.2 cm / 0.5 deg，
但下一步候选会与 fixture 穿透，因而被安全回退阻塞；最终保留 5.8 cm / 0.9 deg 的
无碰撞 pose。这是安全策略拒绝危险 endpoint 的例子，不是把机器人卡进桌子。

![Collision-blocked refinement](figures/gam_libero_report/libero90_refine_failure_task10_sample5.png)

成功/失败的 world-pose trajectory 和 error curve 对比：

![Pose trajectories](figures/gam_libero_report/libero90_refine_pose_and_error_curves.png)

## 当前能够与不能够声称的结论

可以声称：

- GAM/DA3 frozen visual representation 能支持 robot-frame base-pose prediction；
- 当前 pose head 在未见 task 上显著改善 pose；
- 在完全未见 suite 的安全 target 子集上也能改善 yaw 和多数 XY pose；
- fresh RGB closed loop、SE(2) transform 和 collision-safe application 已打通；
- 所有正式数据和 endpoint 都通过 contact + `mj_geomDistance` 检查；
- `5 cm / 10 deg` 是有 manipulation basin 实验证据支持的保守 handoff threshold。

不能声称：

- 不能把 pose success 当作 manipulation success；
- 不能说 cross-suite 已解决：safe target 子集 strict success 为 56.0%；
- 不能把 unsafe canonical target task 当作 pose failure；它们应先重新定义 safe manipulation pose；
- 不能用 25-sample cross-suite test 当作完整 LIBERO-90 benchmark；
- 当前 teleport-base evaluation 不是实际 mobile-base dynamics/navigation rollout。

## 下一步实验

优先级建议：

1. Leave-one-suite-out：每次移除一个完整 suite 训练，再测试该 suite，报告均值和方差。
2. OOD-aware stop：同时检查 predicted delta norm、gate probability 和图像 embedding
   distance；连续两步不改善时回退到 best-so-far pose。
3. Best-pose retention：当前 trajectory 若后一步误差变大，应保留历史最小 predicted
   residual 或经过 critic 验证的 endpoint，避免 OOD 下反复尝试危险 candidate。
4. 增加 cross-suite near/micro/zero augmentation，但保持 target suite image 不进入训练，
   以区分 distribution coverage 与 task memorization。
5. 只有达到 5 cm / 10 deg 才启动 manipulation，并分别报告：pose success、
   manipulation-given-pose success、end-to-end success。
6. 将 teleport correction 替换为实际 mobile-base controller 后重新测量 navigation
   execution residual。

## 复现与文件索引

核心 checkpoint：

```text
checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt
```

核心数据与结果：

```text
data/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_2p991
data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25
results/gam_delta_pose_multisuite_robotview_wrist_pose_clean_targets_heldout_adaptive_5pertask.jsonl
results/gam_delta_pose_multisuite_robotview_wrist_pose_clean_targets_heldout_adaptive_5pertask.metrics.json
results/gam_delta_pose_libero90_pose_clean_targets_safe_adaptive_5pertask.jsonl
results/gam_delta_pose_libero90_pose_clean_targets_safe_adaptive_5pertask.metrics.json
```

代码入口：

```text
scripts/collect_gam_delta_pose_multitask.py
scripts/train_gam_delta_pose_head.py
scripts/eval_gam_delta_pose_adaptive_sim.py
scripts/visualize_gam_libero_pose_report.py
nwmm/gam_delta_pose.py
```

重新生成本文所有图片：

```bash
MPLCONFIGDIR=/tmp/matplotlib-gam-report \
CUDA_VISIBLE_DEVICES=GPU_ID MUJOCO_EGL_DEVICE_ID=GPU_ID \
  /home/yjliu/miniconda3/envs/mobipi/bin/python \
  scripts/visualize_gam_libero_pose_report.py \
  --render-gpu-device-id GPU_ID
```

图片目录：

```text
docs/figures/gam_libero_report
```

完整历史和 RoboCasa manipulation adaptation 记录仍保存在：

```text
docs/gam_robocasa_close_single_door_plan.md
```
