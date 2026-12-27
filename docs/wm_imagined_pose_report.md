# WM Imagined Delta-Pose Scoring Eval Report

日期: 2026-08-05

## 实验目标

`docs/report.md` 里的 `wm_sensing` 实验用 simulator teacher 评估候选 pose:

```text
teleport candidate pose -> render candidate RGB -> WM/GAM signals -> score candidate
```

这次实验实际跑的是 deployable/no-render 版本:

```text
current robotview RGB + candidate robot-frame delta pose
-> CandidateSuccessCritic / WM scorer
-> wm_success_probability(candidate | current RGB)
-> 只执行 selected candidate
```

关键约束: 候选打分阶段不使用 simulator 对每个 candidate pose render future view。Simulator 仍用于 LIBERO episode reset、执行 selected endpoint、碰撞检查和离线 pose error 统计。

## 环境修正

之前 `single_arm_env` 缺失来自 robosuite 版本不匹配。`mobipi` conda env 里默认 robosuite 是 1.5.0，而 vendored LIBERO/GAM 需要 1.4 系列。实际 eval 使用了工程内依赖:

```text
PYTHONPATH=/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/.gam_eval_deps:
           /data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/LIBERO:
           /data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/src:
           /data/yjliu/robot/NWMM
LIBERO_CONFIG_PATH=/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/.libero_config_da3
CUDA_VISIBLE_DEVICES=7
MUJOCO_EGL_DEVICE_ID=7
```

注意这里 `MUJOCO_EGL_DEVICE_ID` 必须设成 `7`，因为 vendored robosuite 的 EGL binding 检查它是否出现在 `CUDA_VISIBLE_DEVICES` 中。

## Eval 设置

对齐 `docs/report.md` 中 safe `libero_90` small evaluation:

```text
task: close the top drawer of the cabinet
suite: libero_90/task_0
split: test / heldout_task
samples: 5
max_refines: 2
min_refines: 0
candidate scales: 1.0, 0.75, 0.5
lateral offsets: 0
yaw offsets: 0
```

输入数据:

```text
data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25
```

pose head:

```text
checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt
```

## 运行结果总表

| Method | Candidate scoring | Candidate render count | Final XY mean | Final yaw mean | <=5cm/10deg | <=10cm/20deg | Mean refines | Collision blocked | Plateau |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `delta` matched n=5 | apply GAM delta prior directly | N/A | 3.84 cm | 4.83 deg | 60% | 100% | 2.0 | 0 | 0 |
| `wm_sensing` n=5 | rendered simulator teacher | >0, by design | 4.55 cm | 5.37 deg | 60% | 100% | 2.0 | 0 | 0 |
| `wm_imagined` scratch smoke | current RGB + candidate delta | 0 | 24.88 cm | 34.07 deg | 20% | 20% | 0.2 | 2 | 3 |
| `wm_imagined` VJEPA2 default threshold | current RGB + candidate delta | 0 | 33.45 cm | 49.88 deg | 0% | 0% | 0.0 | 0 | 5 |
| `wm_imagined` VJEPA2 gain=0 | current RGB + candidate delta | 0 | 24.88 cm | 34.07 deg | 20% | 20% | 0.2 | 5 | 0 |
| `wm_jepa_pose` VJEPA2 manifest32 e2 | current RGB + candidate delta -> pose-JEPA latent match | 0 | 26.47 cm | 45.35 deg | 0% | 40% | 0.6 | 1 | 3 |
| `wm_gam_future` GAM-native n=5 | current RGB + GAM action/proprio token -> `future_predictor` latent rollout | 0 | 28.78 cm | 42.18 deg | 0% | 0% | 1.0 | 0 | 3 |
| `wm_gam_future` progress + collision fallback n=5 | GAM future latent change progress + ranked collision-free endpoint fallback | 0 | 11.01 cm | 28.95 deg | 0% | 40% | 2.0 | 0 | 0 |
| `wm_gam_future` learned value random512 n=5 | frozen GAM future rollout features + learned pose-progress value head | 0 | 13.81 cm | 31.36 deg | 20% | 40% | 1.6 | 0 | 1 |
| `wm_gam_future` rendered-latent JEPA train64 e2 n=5 | GAM-native JEPA fine-tuned against rendered future-image early latents | 0 | 11.21 cm | 29.59 deg | 0% | 40% | 2.0 | 0 | 0 |
| `wm_gam_future` prompt+pose JEPA progress n=5 | prompt-conditioned GAM JEPA + explicit SE(2) pose token | 0 | 5.57 cm | 14.22 deg | 20% | 60% | 1.8 | 1 | 0 |
| `wm_gam_future` prompt+pose JEPA + value/rank n=5 | K pose samples -> prompt/pose-conditioned future latent -> learned value selection | 0 | 3.44 cm | 3.24 deg | 80% | 100% | 1.8 | 1 | 0 |

结论很直接: no-render `wm_imagined` eval 已经真实跑通，并且日志确认 candidate scoring 阶段没有 render；但当前 scorer 还不能替代 rendered `wm_sensing` teacher。matched `delta` 和 rendered `wm_sensing` 都达到 60% strict success，而 no-render scorer 只有 0-20%。

## No-Render 证据

三个 `wm_imagined` 运行的 JSONL 都记录了候选阶段 render count:

```text
results/gam_delta_pose_libero90_wm_imagined_n5.jsonl
  candidate_render_count: [0, 0, 0, 0, 0, 0]
  candidates with wm_success_probability: 24 / 24
  score_source: current_rgb_candidate_conditioned_wm

results/gam_delta_pose_libero90_wm_imagined_vjepa2_ac_droid_n5.jsonl
  candidate_render_count: [0, 0, 0, 0, 0]
  candidates with wm_success_probability: 20 / 20
  score_source: current_rgb_candidate_conditioned_wm

results/gam_delta_pose_libero90_wm_imagined_vjepa2_ac_droid_n5_gain0.jsonl
  candidate_render_count: [0, 0, 0, 0, 0, 0]
  candidates with wm_success_probability: 24 / 24
  score_source: current_rgb_candidate_conditioned_wm

results/gam_delta_pose_libero90_wm_jepa_pose_vjepa2_manifest32_e2_n5.jsonl
  candidate_render_count: [0, 0, 0, 0, 0, 0, 0]
  candidates with wm_jepa_pose_score: 28 / 28
  score_source: current_rgb_pose_jepa_candidate_delta
```

这说明候选 pose 的分数确实来自当前 RGB 条件下的 WM scorer，而不是 simulator-rendered candidate RGB。

## 具体运行文件

Matched `delta` baseline:

```text
results/gam_delta_pose_libero90_delta_n5_matched.jsonl
results/gam_delta_pose_libero90_delta_n5_matched.metrics.json
```

已有 rendered teacher:

```text
results/gam_delta_pose_libero90_wm_sensing_n5.jsonl
results/gam_delta_pose_libero90_wm_sensing_n5.metrics.json
```

Scratch no-render scorer:

```text
checkpoint: /tmp/libero_wm_imagined_smoke.pt
results/gam_delta_pose_libero90_wm_imagined_n5.jsonl
results/gam_delta_pose_libero90_wm_imagined_n5.metrics.json
```

VJEPA2-AC-DROID no-render scorer:

```text
checkpoint: checkpoints/gam_delta_pose/libero_wm_imagined_vjepa2_ac_droid_n5.pt
offline metrics: results/gam_delta_pose_libero90_wm_imagined_vjepa2_ac_droid_n5_offline.metrics.json
default threshold eval: results/gam_delta_pose_libero90_wm_imagined_vjepa2_ac_droid_n5.jsonl
gain=0 eval: results/gam_delta_pose_libero90_wm_imagined_vjepa2_ac_droid_n5_gain0.jsonl
```

Pose-JEPA world model trained on GAM delta-pose manifest:

```text
checkpoint: checkpoints/gam_delta_pose/gam_pose_jepa_vjepa2_ac_droid_manifest_32_e2.pt
metadata: checkpoints/gam_delta_pose/gam_pose_jepa_vjepa2_ac_droid_manifest_32_e2.json
eval: results/gam_delta_pose_libero90_wm_jepa_pose_vjepa2_manifest32_e2_n5.jsonl
metrics: results/gam_delta_pose_libero90_wm_jepa_pose_vjepa2_manifest32_e2_n5.metrics.json
```

## VJEPA2-AC-DROID Scorer

为了更贴近“用 WM 对 pose 输入感知世界”的要求，本次还训练了一版 frozen pretrained VJEPA2-AC-DROID encoder 的 candidate scorer，而不是只用 scratch CNN。

训练命令:

```bash
CUDA_VISIBLE_DEVICES=7 \
PYTHONPATH=/data/yjliu/robot/NWMM \
/home/yjliu/miniconda3/envs/mobipi/bin/python \
scripts/train_imagined_wm_scorer.py \
  --results results/gam_delta_pose_libero90_wm_sensing_n5.jsonl \
  --manifests data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25/manifest.jsonl \
  --image-encoder vjepa2_ac_droid \
  --epochs 5 \
  --batch-size 4 \
  --lr 1e-3 \
  --output checkpoints/gam_delta_pose/libero_wm_imagined_vjepa2_ac_droid_n5.pt
```

日志确认加载了 pretrained VJEPA2-AC-DROID:

```text
loaded pretrained encoder from epoch 40
Encoder: VisionTransformer, frozen=True
loaded pretrained predictor from epoch 315
```

同数据离线 teacher agreement:

```json
{
  "num_candidates": 15,
  "mse": 0.0004269454220775515,
  "mae": 0.016667131334543228,
  "pearson": 0.6323580855565085,
  "top1_agreement": 1.0,
  "num_candidate_sets": 5
}
```

这个结果只能说明 VJEPA scorer 能拟合同一个 n=5 rendered teacher log，不能作为泛化结论。

## Pose-JEPA Training on GAM Delta-Pose Data

为了把能力放回 JEPA world model 本身，本次新增了 GAM manifest 训练入口:

```text
scripts/train_gam_pose_jepa_manifest.py
```

它直接读取 `data/gam_delta_pose/.../manifest.jsonl`，用当前 `robot0_robotview` RGB 作为 world observation，用 `target_delta_robot` 作为 robot-frame pose target，训练 `ImagePoseJEPAWorldModel` 的 pose head 和 latent head:

```text
current RGB -> predicted target delta poses + predicted target latents
candidate delta -> target_encoder(candidate delta)
score(candidate) = - min_j [pose_dist(candidate, pred_pose_j)
                            + latent_weight * latent_dist(candidate_latent, pred_latent_j)]
```

也就是说，`wm_jepa_pose` selector 不是另一个独立 success critic，而是使用 JEPA world model 对当前视觉世界的 pose/latent 预测，再把输入 candidate delta 放进同一个 latent geometry 里打分。

本次已跑通一个小规模 VJEPA2-AC-DROID 训练:

```bash
CUDA_VISIBLE_DEVICES=7 \
PYTHONPATH=/data/yjliu/robot/NWMM \
/home/yjliu/miniconda3/envs/mobipi/bin/python \
scripts/train_gam_pose_jepa_manifest.py \
  --data-dir data/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_2p991 \
  --image-encoder vjepa2_ac_droid \
  --pretrained-model-name vjepa2_ac_droid \
  --pretrained-feature-dim 1408 \
  --freeze-pretrained-image-encoder \
  --epochs 2 \
  --batch-size 4 \
  --num-candidates 4 \
  --top-k 1 \
  --max-train-rows 32 \
  --max-eval-rows 25 \
  --output checkpoints/gam_delta_pose/gam_pose_jepa_vjepa2_ac_droid_manifest_32_e2.pt
```

训练日志确认加载 pretrained VJEPA2-AC-DROID encoder/predictor。小训练结束后，25-row eval 指标仍很弱:

```text
best refined XY mean: 36.09 cm
best refined yaw mean: 45.40 deg
best <=5cm/10deg: 0%
best <=10cm/20deg: 0%
```

这符合预期: 这里只训练了 32 rows、2 epochs，并且 frozen 1B visual encoder，只是证明训练和 eval interface 正确。

使用该 checkpoint 运行同口径 no-render LIBERO n=5 eval:

```text
selector: wm_jepa_pose
candidate_render_count: 0 for all candidate scoring steps
final XY mean: 26.47 cm
final yaw mean: 45.35 deg
<=5cm/10deg: 0%
<=10cm/20deg: 40%
```

这个结果还不能替代 `delta` 或 `wm_sensing`，但它已经是“JEPA 部分对 pose 输入感知世界”的实际闭环: current RGB 进入 VJEPA2 world encoder，candidate delta 进入 pose target encoder，然后用 JEPA pose/latent distance 选择要移动的 delta pose。

## GAM-Native Future Predictor Smoke

上面这条 `wm_jepa_pose` 仍然是“pose-JEPA world model”分支，不是 GAM 自带的未来预测器。为了完全对齐用户要求，我新增了 `wm_gam_future` selector，直接加载 GAM checkpoint 里的:

```text
student_da3
future_predictor
```

并把候选 `delta pose` 转成 GAM action/proprio token 输入，走 future latent rollout 打分。

实现文件:

```text
nwmm/gam_future_scorer.py
scripts/eval_gam_delta_pose_adaptive_sim.py  (--selector wm_gam_future)
```

CPU smoke 结果如下:

```json
{
  "sample_index": 0,
  "scores": [-182.94, -224.81, -215.13, -204.42],
  "best_index": 0,
  "load_info": {
    "student_missing": [],
    "student_unexpected": [],
    "future_missing": [],
    "future_unexpected": ["lang_pos", "lang_type_embed", "lang_proj.weight", "lang_proj.bias"],
    "checkpoint_has_future_predictor": true
  }
}
```

这说明我们现在确实走的是 GAM 自带的 JEPA/future-predictor 路径；而且它和 `wm_jepa_pose` 是两条不同的实验线，不再混淆。

## GAM-Native Future Predictor 实际 Eval

按上表同一口径在 `libero_90/task_0`、held-out test、n=5 上实际运行:

```text
selector: wm_gam_future
checkpoint: checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt
GAM checkpoint: vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt
candidate render count: 0 for every refinement
score source: current_rgb_gam_future_predictor_candidate_delta
```

结果:

```text
initial XY mean: 33.45 cm
final XY mean: 28.78 cm
initial yaw mean: 49.88 deg
final yaw mean: 42.18 deg
<=5cm/10deg: 0%
<=10cm/20deg: 0%
mean refines: 1.0
collision blocked: 0
plateau: 3 / 5
```

对应记录文件为 `results/gam_delta_pose_libero90_wm_gam_future_n5.jsonl`。该评测仍需要 simulator 为每个 episode 提供初始观测以及执行最终 selected endpoint；但 candidate pose 的评分阶段没有对候选逐一调用 simulator render，分数完全来自 GAM 自带 `student_da3 + future_predictor` 的 action/proprio-conditioned future latent rollout。

针对原始 `-latent_change` 分数天然偏好零动作的问题，新增 `--wm-gam-score-mode progress`，直接使用 GAM 预测的 future latent change 作为 progress proxy；同时在最高分 endpoint 碰撞时按 GAM score 尝试次优候选。这个 fallback 只做 endpoint collision check，不渲染候选 RGB。

同口径 n=5 结果:

```text
final XY mean: 11.01 cm
final yaw mean: 28.95 deg
XY improved: 100%
yaw improved: 60%
<=5cm/10deg: 0%
<=10cm/20deg: 40%
collision blocked: 0
plateau: 0
candidate render count: 0
```

记录文件: `results/gam_delta_pose_libero90_wm_gam_future_progress_fallback_n5.jsonl`。

## GAM Future Learned Value Head

新增 `scripts/train_gam_future_value_head.py` 和 `--wm-gam-score-mode value`。训练时冻结 GAM，候选 delta 进入 GAM `future_predictor`，value head 使用以下特征预测执行后的 pose-progress value:

```text
pooled current visual latent
pooled action-conditioned future visual latent
future-current latent energy
candidate delta pose
global latent-change magnitude
```

训练只使用 multisuite manifest 的 `train` rows；held-out `libero_90/task_0` n=5 没有参与训练。训练标签由 candidate 执行后相对 `target_delta_robot` 的 XY/yaw residual 构造，不需要 simulator candidate render。

本次训练了 32、128、顺序 512 和跨任务随机 512 row 版本。随机 512 使用 5330 个训练 candidates、1326 个 validation candidates，validation MSE 为 0.1010。对应 checkpoint:

```text
checkpoints/gam_delta_pose/gam_future_value_multisuite_random512.pt
```

held-out n=5 真实 eval:

```text
final XY mean: 13.81 cm
final yaw mean: 31.36 deg
<=5cm/10deg: 20%
<=10cm/20deg: 40%
collision blocked: 0
plateau: 1
candidate render count: 0
```

结果文件: `results/gam_delta_pose_libero90_wm_gam_future_value_random512_n5.jsonl`。它首次在 GAM-native learned-value 分支达到 20% strict success，但均值仍不如 `progress + collision fallback`，因此当前默认继续使用 `progress`；`value` 保留为下一轮加入真实 proprio、action normalization 和 pairwise ranking loss 的训练入口。

## Simulator-Rendered Future Latent 微调 GAM JEPA

实现了离线 teacher-render 训练方案:

```text
current RGB --GAM student_da3--> current early latent
candidate delta pose --GAM action token--> GAM future_predictor --> predicted future latent
simulator-rendered future RGB --same GAM student_da3, stop-gradient--> target future latent
loss = raw future-latent MSE + 0.5 * normalized latent-delta MSE
```

这里 encoder 和 predictor 都来自 GAM checkpoint，没有使用外部 VJEPA/JEPA。`student_da3` 作为 frozen target encoder；微调 `future_predictor` 的 action-history projection、最后 2 个 transformer blocks、visual output norm/projection，共 36,246,272 个参数。

新增文件:

```text
scripts/collect_gam_jepa_pose_pairs.py
scripts/finetune_gam_jepa_pose_pairs.py
```

离线训练数据使用 multisuite `train` rows，未使用 held-out `libero_90/task_0` eval rows。train64 数据包含 64 个 current states、192 个 simulator-rendered candidate future images:

```text
data/gam_jepa_pose_pairs_multisuite_train64
```

2 epoch 训练 loss:

```text
epoch 1 mean: 0.948959
epoch 2 mean: 0.924648
```

checkpoint:

```text
checkpoints/gam_delta_pose/gam_future_predictor_rendered_train64_e2.pt
```

使用 `--wm-gam-finetuned-predictor` 加载后运行 held-out n=5:

```text
final XY mean: 11.21 cm
final yaw mean: 29.59 deg
XY improved: 100%
yaw improved: 60%
<=5cm/10deg: 0%
<=10cm/20deg: 40%
collision blocked: 0
plateau: 0
candidate render count during eval: 0
```

结果文件: `results/gam_delta_pose_libero90_wm_gam_future_rendered_jepa_train64_e2_n5.jsonl`。微调后的 future latent prediction loss 有下降，但闭环指标与未微调 `progress` 的 11.01 cm / 28.95 deg 基本持平；当前瓶颈已经从 JEPA rollout fidelity 转移到 candidate objective，因为 `progress` 仍按 latent-change magnitude 而不是与 task/goal latent 的距离排序。

## Prompt + Explicit Delta-Pose Conditioned GAM JEPA

进一步修正了两个关键接口。原 GAM config 的 predictor 实际为 `use_language: true`、T5 token conditioning；旧 scorer 错误地强制关闭 language，并把 candidate delta 塞进 `past_action_history`。现在恢复 checkpoint 自带 prompt branch，并在 GAM `future_predictor` 中加入独立 `pose_condition_proj`。

pose token 使用连续 SE(2) 表示:

```text
[dx / 0.5, dy / 0.5, sin(dyaw), cos(dyaw), normalized_motion_scale]
```

完整流程:

```text
current image -> GAM student_da3 early latent
task prompt -> GAM T5 tokens -> native concat language conditioning
K candidate delta poses -> pose_condition_proj
GAM future_predictor -> K predicted future latents
learned task-conditioned value/ranking head -> selected pose
```

![Prompt and pose conditioned GAM JEPA pipeline](figures/gam_prompt_pose/gam_prompt_pose_pipeline.png)

图中上半部分是离线 JEPA 微调：simulator render 只生成 future-image teacher，由同一个 GAM `student_da3` 编码成 stop-gradient target；预测分支只接收 current-image early tokens、原生 T5 prompt tokens 和显式 delta-pose token。下半部分是部署/评测：每个 sampled pose 都由 GAM latent rollout 和 value/rank head 评分，整个候选选择过程不 render future image（`candidate_render_count=0`）。

JEPA 使用前述 192 个 simulator-rendered train transitions 微调。prompt+pose 版本的 loss:

```text
epoch 1: 0.790252
epoch 2: 0.775472
```

明显低于旧的“pose 当 past action”版本 0.948959 -> 0.924648。checkpoint:

```text
checkpoints/gam_delta_pose/gam_future_predictor_prompt_pose_rendered_train64_e2.pt
```

随后从 512 个 multisuite train rows 构造 5330 个 candidates，训练 value head，并加入同一 candidate set 内的 pairwise ranking loss。checkpoint:

```text
checkpoints/gam_delta_pose/gam_prompt_pose_future_rank_random512.pt
```

held-out `libero_90/task_0` n=5 消融:

```text
prompt+pose JEPA + progress:
  final XY: 5.57 cm
  final yaw: 14.22 deg
  <=5cm/10deg: 20%
  <=10cm/20deg: 60%

prompt+pose JEPA + learned value/rank:
  final XY: 3.44 cm
  final yaw: 3.24 deg
  XY improved: 100%
  yaw improved: 100%
  <=5cm/10deg: 80%
  <=10cm/20deg: 100%
```

结果文件:

```text
results/gam_delta_pose_libero90_wm_gam_prompt_pose_progress_n5.jsonl
results/gam_delta_pose_libero90_wm_gam_prompt_pose_rank_n5.jsonl
```

两个 eval 的每个 candidate-scoring step 都记录 `candidate_render_count: 0`。Simulator future-image render 仅用于离线 JEPA teacher 数据采集；真实 selector 输入只有 current image、prompt、proprio/历史上下文和 sampled delta poses。需要注意 n=5 很小，80% strict 结果应继续在更多 held-out tasks 和 n=25/50 上验证。

## Held-Out Multi-Task n=25

进一步在同一 safe-target manifest 的全部 25 个样本上评测，覆盖 5 个 `libero_90` held-out tasks，每个 task 5 个初始位姿，统一 `max_refines=2`。

| Method | Final XY | Final yaw | <=5cm/10deg | <=10cm/20deg | XY improved | Yaw improved | Mean refines | Candidate renders |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| matched `delta` r2 | 5.49 cm | 2.88 deg | 44% | 92% | 100% | 100% | 1.96 | N/A |
| prompt+pose JEPA `progress` | 6.00 cm | 10.05 deg | 44% | 76% | 100% | 100% | 2.00 | 0 |
| prompt+pose JEPA `value/rank` | 9.06 cm | 7.89 deg | 52% | 80% | 92% | 92% | 1.80 | 0 |
| prompt+pose JEPA hybrid 0.5 | 8.32 cm | 10.17 deg | 40% | 80% | 100% | 96% | 1.96 | 0 |

![Held-out n25 overall comparison](figures/gam_prompt_pose/gam_prompt_pose_n25_overall.png)

整体图同时展示均值误差和阈值成功率，避免只看单一指标。`value/rank` 的 strict success 最高（52%），但 XY 均值差于 `delta` 和 `progress`，说明它提高了落入严格阈值的样本数，同时也引入了少数大误差长尾。`progress` 的 XY 均值最接近 matched `delta`，但 yaw 和 lenient success 仍有明显差距。fallback、hybrid 和 pose-branch 消融均未形成一致改进。

`value/rank` 的逐 task strict / lenient:

```text
task_0:  100% / 100%
task_10:  20% /  60%
task_20:  40% /  80%
task_30:  60% /  80%
task_40:  40% /  80%
```

![Held-out n25 per-task comparison](figures/gam_prompt_pose/gam_prompt_pose_n25_per_task.png)

逐任务图进一步定位差异：`value/rank` 在 task_0 和 task_30 的 strict success 优于 matched `delta`，但 task_10/task_20 的 XY 长尾显著；`progress` 在 task_20 的平均 XY 最低且 strict success 最高，却没有在其他任务稳定复现。这表明当前 ranking head 的收益依赖任务，不能由 task_0 的 n=5 结果外推。

这说明 n=5 的 80% strict 不能外推为总体性能；扩展到 n=25 后 strict 为 52%。Learned value 比 matched delta 的 strict 高 8 个百分点，但均值和 lenient 较差，主要长尾来自 task_10/task_20 以及 3 次 value plateau。纯 `progress` 的 XY 均值最接近 matched delta，且所有样本 XY/yaw 都改善，但 yaw 和 threshold success 仍落后。

结果文件:

```text
results/gam_delta_pose_libero90_delta_matched_n25_r2.jsonl
results/gam_delta_pose_libero90_wm_gam_prompt_pose_progress_n25.jsonl
results/gam_delta_pose_libero90_wm_gam_prompt_pose_rank_n25.jsonl
results/gam_delta_pose_libero90_wm_gam_prompt_pose_hybrid05_n25.jsonl
```

当前推荐仍是保留两个 selector 目标分别报告，而不是挑一个数字: `progress` 衡量 GAM future rollout 的稳健性，`value/rank` 衡量 task-conditioned pose selection。下一步应在 train tasks 上增加 rendered transitions 和 hard-negative candidates，并专门训练 plateau/collision-aware ranking，降低 task_10/task_20 的长尾。

### Selector Follow-Up Ablations

为处理 `value/rank` 的 3 次 plateau，新增 value uncertainty fallback: value 选择 current 或相对 current margin 小于 0.01 时退回 progress。它消除了 plateau，但 n=25 降为:

```text
final XY: 7.04 cm
final yaw: 9.71 deg
<=5cm/10deg: 32%
<=10cm/20deg: 64%
```

因此 margin fallback 不采用。线性 hybrid 0.5 同样未改善，说明不能靠推理期启发式融合修复 ranking calibration。

另一个消融把 value head 改成 latent trunk + 独立 4D candidate-pose/motion branch，并把 pairwise rank weight 从 0.5 增加到 2.0。训练 rank loss 仍停留在随机排序基线约 0.693，held-out n=25 也显著退化:

```text
final XY: 22.89 cm
final yaw: 15.60 deg
<=5cm/10deg: 16%
<=10cm/20deg: 36%
```

该 checkpoint `gam_prompt_pose_future_rank_posebranch_random512.pt` 仅保留作失败消融，不作为推荐模型。当前证据表明瓶颈不是 pose 数值被 LayerNorm 稀释，而是把 GAM spatial future tokens 全局 mean-pool 后再做 MLP ranking 丢失了任务相关空间结构。下一版 ranking head 应直接对 prompt tokens、current spatial tokens、candidate future spatial tokens 做 cross-attention，并用 candidate-set listwise loss 训练。

## Problem Formulation, Challenges, and Design

### 从 Fixed-Base Manipulation 到 Mobile Deployment

Fixed-base manipulation policy 通常假设稳定的相机视角、固定的 robot-object
坐标关系和可达的机械臂工作空间。训练数据只覆盖有限的视角、base pose 和手臂构型；
当同一个 frozen policy 部署到移动平台后，base motion 会同时引入:

- 未见过的相机角度、物体尺度、遮挡和 robot-frame object pose；
- 不同的机械臂 reachability、joint margin 和操作余量；
- robot body、机械臂与环境之间新的碰撞约束；
- 即使导航已经到达任务区域，执行位置不同也会产生显著不同的任务成功率。

因此，导航终点不能只优化到目标区域的距离，而应直接为下游 manipulation 选择
policy-compatible pose。目标可以写为:

```text
p* = argmax_{p in P} P(task success | current observation, task, candidate pose p)
```

本工作的目标是在**不重新训练 frozen manipulation policy**的条件下提高移动部署准确率。
这里的 no-retraining 专指 manipulation policy；world-model future predictor 和
pose value/ranking head 仍通过离线数据进行适配。

### Challenge 1: 移动部署造成任务相关的空间分布偏移

候选 base pose 是否合适不是一个仅由 pose prior 决定的问题。同一个 pose 在不同场景、
不同物体状态或不同任务下可能具有完全不同的 manipulation compatibility。只学习“历史上
哪些 pose 容易成功”，容易忽略当前观测中的物体位置、遮挡、工作空间和任务目标。

对应设计是 **task- and pose-conditioned future-state imagination**:

```text
current RGB / spatial observation
        +
task prompt
        +
K candidate robot-frame SE(2) delta poses
        -> GAM student_da3 current spatial tokens
        -> GAM future_predictor
        -> K imagined future spatial latents
        -> task-conditioned value/ranking head
        -> ranked collision-feasible pose
        -> navigate/refine
        -> execute frozen manipulation policy
```

具体模型接口如下:

1. 当前图像由 GAM `student_da3` 编码为 current spatial visual tokens；
2. task prompt 通过 GAM 原生 T5 conditioner 提供任务语义；
3. 每个候选 base delta 使用连续 SE(2) token，避免 yaw 在 `+/-pi` 处不连续:

   ```text
   [dx / 0.5, dy / 0.5, sin(dyaw), cos(dyaw), normalized_motion_scale]
   ```

4. `future_predictor` 为每个候选预测 action/pose-conditioned future spatial latent；
5. learned value/ranking head 比较候选的 task progress，并加入同一 candidate set 内的
   pairwise ranking supervision；
6. evaluator 按分数顺序执行 endpoint collision check，选择 collision-free candidate，
   到达后使用 fresh observation 继续闭环 refine。

这里需要区分两条实验路线。早期 `PoseJEPAWorldModel/ImagePoseJEPAWorldModel` 从当前
RGB-D point cloud 或 RGB 直接预测一组 pose/latent，并以 medoid 或 latent distance 选 pose；
它验证了 WM-only proposal interface，但不是当前性能最好的主线。当前主线是报告前述
prompt + explicit delta-pose conditioned GAM future latent rollout + value/ranking head。

### Challenge 2: 决策时拿不到候选 pose 的真实 future observation

在实际执行前，系统只有 current observation，不能真的移动到每个候选位置再观察后决定。
已有 rendered `wm_sensing` teacher 或 Mobi-pi 的 3DGS 路线可以为候选生成 future RGB，
但它们需要 simulator teleport/render 或 per-scene 3D reconstruction。对应设计是
**no-render latent imagination**:

```text
current observation + task + candidate pose
        -> imagined future latent
        -> task-conditioned value
```

而不是:

```text
teleport or 3DGS-render every candidate
        -> candidate RGB
        -> policy/pose score
```

当前 `wm_gam_future` 部署评测中，每个 candidate-scoring step 都记录
`candidate_render_count=0`。Simulator 只用于 episode reset、执行最终 selected endpoint、
endpoint collision check 和离线 pose-error 统计。离线 JEPA 微调阶段可以使用
simulator-rendered future image 作为 stop-gradient latent teacher，但部署时预测分支只输入
current image、task prompt、proprio/history context 和 candidate delta pose。

## 与 N2M 和 Mobi-pi 的关系

| Method | 核心建模对象 | 关键能力 | 主要 limitation |
|---|---|---|---|
| N2M | 从 rollout 学习 successful initial-pose preference | 证明 navigation endpoint 应为 downstream manipulation 服务 | 更接近成功 pose 分布学习；对当前场景及 candidate motion 后的 future state 缺少显式建模 |
| Mobi-pi | 在 3DGS-rendered candidate view 上优化 frozen-policy compatibility | 显式考虑候选 pose 引起的 viewpoint shift | 需要 per-scene capture、3DGS reconstruction/registration 和 candidate-wise rendering |
| 本工作 | task- and pose-conditioned future spatial latent | 从当前观测直接想象候选 pose 后的状态并进行 no-render ranking | 当前训练规模和跨任务 ranking calibration 仍有限，存在 task-dependent long tail |

### 相对 N2M 解决的 limitation

N2M 的关键洞察是 navigation 不应只到达任务区域，而应移动到有利于 manipulation 的
preferred pose。但 rollout-derived pose preference 容易依赖训练数据中出现过的成功 pose
分布。当前方法把问题从:

```text
历史 rollout 中什么 pose 更容易成功？
```

推进为:

```text
在当前场景和当前任务下，如果执行这个 candidate motion，future spatial state 是否更适合 frozen policy？
```

因此候选评分联合依赖 current observation、task prompt 和 candidate pose，而不是只使用
pose prior；当前 GAM 主线在 inference 中也不需要 N2M/SIR proposal 或 N2M scorer。

### 相对 Mobi-pi 解决的 limitation

Mobi-pi 通过 3DGS render 直接检查候选 viewpoint 与 frozen policy 的兼容性，但新场景通常
需要额外的图像采集、3D reconstruction 和 camera-scene registration，候选优化还需要重复
render 和 scoring。当前方法保留其“寻找 policy-compatible base pose”的目标，同时尝试移除:

- 每个新场景单独训练完整 3DGS 的要求；
- 部署阶段对每个 candidate 显式生成 RGB 的要求；
- 对每个 rendered view 运行完整 frozen policy 的候选优化成本；
- 只进行一次开环 pose optimization、不能使用到达后的 fresh observation refine 的限制。

三者可以简化概括为:

```text
N2M:     learn pose preference from past rollouts
Mobi-pi: reconstruct the scene and render candidate views
Ours:    predict candidate-conditioned future states in a task-aware spatial latent space
```

需要强调，当前实验还不能证明本方法在整体任务成功率上全面超过 N2M 或 Mobi-pi。
held-out multi-task n=25 中 `value/rank` strict pose accuracy 为 52%，高于 matched `delta`
的 44%，但平均 XY error 和 lenient success 更差，并存在 task_10/task_20 long tail。
当前严谨结论是验证了 no-render task-conditioned pose selection 的可行性，而不是已经建立
对已有工作的全面性能优势。

## 3D World Model 的必要性

### 1. Base pose 是空间几何干预，而不是普通图像扰动

改变 base pose 会同时改变 camera extrinsics、object 在 robot frame 中的位置、视角和遮挡、
机械臂到目标的距离、workspace margin 以及 robot-environment collision relationship。这些变化
由 SE(2)/SE(3) 几何耦合。只使用 `current RGB + pose` 的无结构 success classifier，容易学习
appearance/pose 与标签的相关性，却不能稳定推理移动后的 robot-object-workspace 关系。

报告中的消融也支持这个判断：scratch/VJEPA probability critic 和早期小数据 Pose-JEPA
在 no-render 闭环中只有 0--20% strict success；恢复 task prompt、显式 SE(2) pose condition
和 spatial future latent 后，n=5 达到 80%，held-out n=25 达到 52%。这些数字仍受样本规模
限制，但说明正确的 task/pose/spatial interface 比单纯更换视觉 encoder 更关键。

### 2. Pose selection 本质上需要反事实 future-state prediction

所有 candidates 共享同一个 current observation；真正区分候选的是反事实问题：如果机器人
执行 `(dx, dy, dyaw)`，未来的可见性、空间布局和 manipulation compatibility 会怎样？对应的
world-model transition 为:

```text
z_future(k) = F_WM(z_current, task, proprio/history, delta_pose(k))
value(k)    = V(z_current, z_future(k), task, delta_pose(k))
```

没有 transition model，selector 容易退化为静态 pose prior；没有 3D-aware spatial
representation，future predictor 又容易只描述 appearance change，而忽略 object、robot 和
workspace 的相对几何。

### 3. 3D latent imagination 是显式 3D rendering 的轻量替代

Mobi-pi 的结果已经说明，可靠比较 base poses 需要考虑候选 pose 引起的三维 viewpoint shift。
本工作不是否定这种 3D reasoning，而是把显式路径:

```text
3D scene -> render future RGB -> score
```

替换为:

```text
3D-aware current latent + candidate pose -> predict future spatial latent -> score
```

目标是在保留空间反事实推理的同时，去掉部署阶段的 per-scene reconstruction 和
per-candidate rendering。

### 4. 当前实现边界：3D-aware latent WM，而非完整显式 3D simulator

当前主线使用 GAM DA3 spatial tokens 和 future predictor，具备 3D-aware perception 和
pose-conditioned spatial prediction，但不会显式输出完整 mesh、point cloud、depth 或可渲染
scene。因此现阶段更准确的表述是 **task- and pose-conditioned 3D-aware latent world
model**，而不是完整显式 3D world model。

当前 value head 对 spatial future tokens 做 global mean pooling，这会损失任务相关局部空间
结构，也是 pose-branch 消融无法解决 ranking long tail 的可能原因。下一版应让 scoring head
直接在 prompt tokens、current spatial tokens 和 candidate future spatial tokens 之间做
cross-attention，并使用 candidate-set listwise loss、collision/reachability supervision 训练，
从而真正利用“目标物体在哪里、从哪里接近、哪些局部区域会碰撞”等三维关系。

## 失败原因分析

`wm_imagined` 结果弱主要有两个原因。

第一，训练数据太少。scratch success critic 版只是在 n=5 teacher log 上做 pipeline smoke；VJEPA2 success critic 版也是同一个 n=5 teacher log 上训练出来的。新增 `wm_jepa_pose` 虽然用 GAM manifest 训练，但当前只跑了 32 rows、2 epochs，还没有覆盖足够多任务、初始位姿和 collision pattern。

第二，score 尺度和 selector 阈值还没有校准。`wm_sensing` teacher 的 hand-weighted score 是负数 residual/gate proxy，candidate gain 可到 0.09-0.62；而 no-render scorer 输出 sigmoid probability，候选间 gain 常在 1e-4 到 1e-3。沿用 `--sensing-score-min-improvement 0.01` 会导致 VJEPA2 scorer 全部 plateau。把阈值设为 0 后它会尝试移动，但有 5 次 endpoint collision blocked，最终仍只成功改善 1/5。

## 和 report.md 的关系

`docs/report.md` 中 `wm_sensing n=5` 的核心结果是:

```text
initial mean XY: 33.45 cm
final mean XY: 4.55 cm
initial mean yaw: 49.88 deg
final mean yaw: 5.37 deg
<=5 cm / 10 deg: 60%
<=10 cm / 20 deg: 100%
```

本次 no-render `wm_imagined` 最好端到端结果是:

```text
final mean XY: 24.88 cm
final mean yaw: 34.07 deg
<=5 cm / 10 deg: 20%
<=10 cm / 20 deg: 20%
candidate_render_count: 0
```

所以它达到了“完全不用 simulator render 候选 pose 来打分”的实验要求，但还没有达到 rendered teacher 的效果。

## 下一步

要把这个方向推进到可对标甚至替代 `wm_sensing`，建议下一轮不要再用 n=5 smoke teacher，而是:

1. 在 training tasks 上导出大规模 rendered `wm_sensing` teacher log，至少覆盖多 task、多 init pose、多 collision case。
2. 保存每个 refinement 后的 fresh observation，让 `refine_index>0` 也能训练 no-render scorer。
3. 对 no-render probability scorer 单独校准 selector 阈值和 motion/collision penalty，而不是复用 rendered teacher 的 score-gain 阈值。
4. 在 disjoint held-out tasks 上重新跑 matched `delta / wm_sensing / wm_imagined`。

当前严谨结论: eval 已经真实跑通，`wm_imagined` 和 `wm_jepa_pose` 都确实用 WM 当前图像+pose 输入预测 candidate score，候选阶段 render count 为 0；当前 scorer / pose-JEPA 仍只是 proof-of-concept，效果明显落后于 rendered teacher 和 delta baseline。
