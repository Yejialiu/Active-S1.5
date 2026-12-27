# CloseSingleDoor Manipulation-Policy Feasibility Gate

Date: 2026-07-14

## Purpose

Pose-mobilization methods may only be evaluated after establishing that the
fixed manipulation policy can solve the task in each scene from RoboCasa's
task-defined canonical/default base pose. Otherwise a failure cannot be
attributed to mobile-base pose selection.

## Seed-1 canonical-pose audit

Policy checkpoint:

`vendor/mobipi/ckpts/robocasa/bc_xfmr/04-12-CloseSingleDoor/seed_1_CloseSingleDoor_mg-300/20250413055045/models/model_epoch_1000.pth`

No navigation or learned pose model was used. Each held-out scene was evaluated
for 10 manipulation rollouts at the task-defined canonical base pose.

| Layout | Canonical-pose success | Feasibility | Stability (>=50%) |
| --- | ---: | --- | --- |
| 1 | 9/10 | demonstrated | pass |
| 4 | 10/10 | demonstrated | pass |
| 7 | 9/10 | demonstrated | pass |
| 8 | 3/10 | demonstrated | fail |
| 9 | 7/10 | demonstrated | pass |

All five scenes pass the basic existence gate: each scene has at least one
successful manipulation rollout at a correct base pose. Therefore none must be
discarded solely because the task is impossible for the current policy.

Layout8 has a low manipulation-policy ceiling. Failures there cannot be
interpreted purely as pose-selection failures. Before the final comparison,
evaluate the seed-2 and seed-3 manipulation checkpoints and either select a
single checkpoint that is stable on all five scenes or report layout8 as a weak
policy scene.

Machine-readable result:

`results/generalization/policy_feasibility_default_pose_10ep.json`

## Correct paired protocol

The original baseline evaluator ran multiple resets inside one environment,
while pose methods recreated seed-0 environments episode by episode. This was
not an exact task-instance match. Both evaluators now accept explicit
`env_seeds`, and the baseline stores per-episode:

- environment seed;
- canonical base pose;
- target object and task language;
- manipulation success.

For every `(layout, style, env_seed)` instance:

1. Run the manipulation policy at the canonical/default base pose.
2. Run the pose-mobilization method from a randomized initial base pose on the
   same task instance.
3. Report canonical oracle success, mobilized success, navigation success, and
   manipulation success conditioned on successful navigation.
4. Report mobilization efficiency `mobilized_success / oracle_success` in
   addition to raw end-to-end success.

Instances with no canonical success after repeated trials are manipulation
policy failures. They must not be used as positive pose targets or counted as
evidence against a pose-selection method.
