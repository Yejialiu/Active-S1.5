# Rollout-Labeled Candidate Success Critic

This pipeline replaces direct regression to Mobi-pi's top-scored pose with a
candidate-conditioned estimate of end-to-end rollout success.

## 0. Mandatory manipulation-policy feasibility gate

Before collecting pose labels, run the manipulation policy at RoboCasa's
task-defined canonical/default base pose, with no navigation or learned pose
selection:

```bash
NUM_EPISODES=10 bash scripts/run_policy_feasibility_audit.sh
```

Every held-out layout must have non-zero success to establish that at least one
base pose can solve the task. A layout should reach at least 50% at this oracle
pose before it is treated as a stable pose-mobilization benchmark. Layouts with
zero success receive a local oracle pose sweep; if that also fails, improve or
replace the manipulation policy before training a mobilization model.

## Data semantics

`sampled_scores` uses negative sentinels:

- `-1`: object detection failure
- `-2`: collision failure
- `-3`: FOV failure
- `> 0`: valid continuous visual score

Negative sentinels are never included in score softmax, ranking, or pose-target
selection. Repeated fixed-pose rollouts provide the primary labels.

## Required split

- training layouts: `0,2,3,5,6`
- held-out evaluation layouts: `1,4,7,8,9`

`train_success_critic.py` rejects labels outside the training split by default.

## 1. Generate source BO logs on training layouts

Run standard Mobi-pi without `--skip_detection` and keep collision checking:

```bash
cd vendor/mobipi/mobipi/eval
python eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 0,2,3,5,6 \
  --seed 1 \
  --num_episodes 5 \
  --bo_num_samples 100 \
  --num_init_samples 100 \
  --save_rgb_paired_logs \
  --base_estimator ET
```

Only positive-score candidates should seed a rollout-success region.

## 2. Generate and execute perturbations

```bash
python scripts/generate_pose_perturbations.py \
  --center X,Y,THETA \
  --source-info /path/to/ep0_info.npz \
  --max-candidates 80 \
  --repeat 2 \
  --output runs/fixed_pose_candidates/train_layout0_ep0.json
```

Execute the resulting JSON with `eval_mobipi.py --fixed_pose_file`, on the same
training layout/style from which the context RGB and pose were captured.

## 3. Aggregate episode outcomes

```bash
python scripts/summarize_fixed_pose_rollouts.py \
  --pose-file runs/fixed_pose_candidates/train_layout0_ep0.json \
  --run-dir /path/to/CloseSingleDoor/n2m_fixed_pose/bc_xfmr/layout0_style0_seed1 \
  --output runs/rollout_labels/train_layout0_ep0_labels.json
```

The output retains `num_success`, `num_trials`, and `nav_success_trials` for
each candidate.

## 4. Train the critic

```bash
python scripts/train_success_critic.py \
  --labels 'runs/rollout_labels/train_*_labels.json' \
  --image-encoder vjepa2_ac_droid \
  --output checkpoints/close_single_door/success_critic_vjepa2_seed1.pt \
  --epochs 100 \
  --batch-size 32 \
  --seed 1
```

Train seeds 1, 2, and 3 for an uncertainty ensemble once each single model is
validated. The current evaluation integration accepts one critic checkpoint;
the joint-success probability is saved as the candidate score.

## 5. Evaluate on held-out layouts

```bash
WM_SELECT=critic \
SUCCESS_CRITIC=checkpoints/close_single_door/success_critic_vjepa2_seed1.pt \
SCENE_IDS=1,4,7,8,9 \
NUM_EPISODES=20 \
bash scripts/run_v3wm_scene_generalization_eval.sh
```

Report end-to-end success separately from navigation success and manipulation
success conditioned on successful navigation.
