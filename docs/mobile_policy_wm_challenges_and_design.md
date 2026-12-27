# Mobilizing Frozen Manipulation Policies with a 3D-Aware World Model

## 1. Problem Setting

Fixed-base manipulation policies are usually trained under a narrow distribution of
camera viewpoints, robot base poses, arm configurations, and reachable workspaces.
These assumptions no longer hold when the same frozen policy is deployed on a mobile
platform. Base motion changes not only the robot position, but also:

- camera viewpoint, scale, and occlusion;
- object pose in the robot coordinate frame;
- arm reachability, joint margin, and manipulation clearance;
- robot-environment collision constraints;
- the compatibility between the observation and the frozen policy's training distribution.

Consequently, reaching the task area is not sufficient. Task success can be highly
sensitive to the exact pose from which the manipulation policy is executed.

The goal of this work is therefore:

> Improve mobile manipulation accuracy without retraining the frozen manipulation
> policy, by selecting a task-compatible and collision-feasible execution pose.

The no-retraining assumption applies specifically to the manipulation policy. The
world-model predictor and pose value/ranking head can still be adapted offline.

Formally, given current observation (o_t), task instruction (g), and a set of
candidate base poses \(\mathcal{P}\), the system seeks

\[
p^*=\arg\max_{p\in\mathcal{P}}
P(\text{task success}\mid o_t,g,p).
\]

## 2. Existing Work and Remaining Limitations

### 2.1 N2M: Learning Pose Preference from Rollout

N2M learns which initial robot poses are associated with successful manipulation
rollouts. After navigation, it adds a transition stage that moves the robot toward a
preferred manipulation pose.

Its central insight is important:

> Navigation should optimize for downstream manipulation, rather than merely reaching
> the vicinity of the target.

However, rollout-derived pose preference is primarily a learned distribution over
previously successful poses. Its limitations include:

- dependence on pose patterns covered by the rollout dataset;
- limited explicit modeling of the current scene and object state;
- no direct prediction of how a candidate base motion changes the future observation;
- weak representation of task-dependent visibility, reachability, and collision changes.

In other words, N2M primarily asks:

```text
Which poses were preferred in previous successful rollouts?
```

The desired system should instead ask:

```text
In the current scene and for the current task, what spatial state will result
from this candidate motion, and will it be compatible with the frozen policy?
```

### 2.2 Mobi-π: Mobilizing a Frozen Manipulation Policy

Mobi-π formulates policy mobilization as finding a base pose compatible with a frozen
manipulation policy. It captures the scene, reconstructs it with 3D Gaussian Splatting,
renders observations from candidate poses, scores these poses, and optimizes the base
configuration.

Its central insight is:

> Many mobile manipulation failures are caused by out-of-distribution viewpoints and
> base poses rather than by an intrinsically incapable manipulation policy.

Mobi-π explicitly considers the viewpoint induced by each candidate pose, but this
comes with deployment requirements:

- scene-specific image capture and 3DGS reconstruction;
- camera-scene registration;
- relatively static and reconstructable environments;
- candidate-wise rendering and policy/pose scoring;
- additional preparation and computation for every new scene.

The desired method should preserve Mobi-π's spatial counterfactual reasoning while
avoiding explicit candidate-view rendering during deployment.

### 2.3 Comparison

| Method | Modeled quantity | Main strength | Main limitation |
|---|---|---|---|
| N2M | Successful initial-pose preference from rollout | Connects navigation endpoint to manipulation success | Does not explicitly predict the candidate-conditioned future scene state |
| Mobi-π | Frozen-policy compatibility on 3DGS-rendered views | Explicitly evaluates candidate viewpoint shift | Requires per-scene reconstruction, registration, and candidate rendering |
| Ours | Task- and pose-conditioned future spatial latent | Direct no-render imagination and ranking from the current observation | Current ranking data and cross-task calibration remain limited |

A compact distinction is:

```text
N2M:     learn pose preference from past rollouts
Mobi-π: reconstruct the scene and render candidate views
Ours:    predict candidate-conditioned future states in a task-aware spatial latent space
```

## 3. Challenges and Corresponding Design

### Challenge 1: Mobile deployment introduces task-dependent spatial shift

A base pose cannot be evaluated only as a coordinate or a task-independent prior. The
same pose may be useful for one object state or task and unsuitable for another. Pose
quality depends jointly on the current scene, manipulation instruction, future
viewpoint, arm workspace, and collision constraints.

#### Design: Task- and pose-conditioned future-state imagination

The current system uses the following pipeline:

```text
Current RGB / spatial observation
             +
Task prompt
             +
K candidate robot-frame SE(2) delta poses
             ↓
GAM student_da3 spatial encoder
             ↓
Current spatial tokens
             ↓
GAM future_predictor conditioned on task and candidate pose
             ↓
K imagined future spatial latents
             ↓
Task-conditioned value/ranking head
             ↓
Ranked collision-feasible execution pose
             ↓
Navigate and refine from a fresh observation
             ↓
Execute the frozen manipulation policy
```

The components are:

1. **Current-state encoder.** GAM `student_da3` converts the current image into
   spatial visual tokens.
2. **Task condition.** The task prompt is encoded by GAM's native T5 text
   conditioner.
3. **Explicit pose condition.** Each robot-frame base delta is represented as

   ```text
   [dx / 0.5, dy / 0.5, sin(dyaw), cos(dyaw), normalized_motion_scale]
   ```

   The sine/cosine representation avoids the yaw discontinuity at \(\pm\pi\).
4. **Future-state predictor.** GAM `future_predictor` predicts a spatial latent for
   the state resulting from each candidate motion.
5. **Candidate ranking.** A learned value head scores task progress using current
   and predicted future features. Training includes within-set pairwise ranking loss.
6. **Safety and refinement.** Candidates are checked in ranked order for endpoint
   collision. After moving, the system can use a fresh observation for another
   refinement step.

The main implementation is in `nwmm/gam_future_scorer.py`, with evaluation and
closed-loop refinement in `scripts/eval_gam_delta_pose_adaptive_sim.py`.

### Challenge 2: Candidate future observations are unavailable before execution

At decision time, all candidates share the same current observation. The robot cannot
physically visit every candidate pose before choosing one. A simulator teacher or 3DGS
can render candidate views, but such rendering is not generally available during real
deployment.

#### Design: No-render latent imagination

The deployed selector uses:

```text
current observation + task + candidate pose
        → imagined future latent
        → task-conditioned value
```

instead of:

```text
teleport or 3DGS-render every candidate
        → candidate RGB
        → frozen-policy or pose score
```

Every candidate-scoring step in the current `wm_gam_future` evaluation records:

```text
candidate_render_count = 0
```

The simulator is still used for episode reset, execution of the selected endpoint,
endpoint collision checking, and offline pose-error measurement. During offline JEPA
adaptation, rendered future images may provide stop-gradient latent targets. At
deployment time, however, the prediction branch receives only the current image, task
prompt, proprioceptive/history context, and candidate delta pose.

## 4. What Limitations of Prior Work Are Addressed?

### 4.1 Beyond N2M's static rollout preference

The current method conditions pose selection on the current observation, task prompt,
and explicit candidate motion. It therefore models a candidate-specific future state
rather than only matching the candidate against a learned success-pose distribution.

This provides three conceptual extensions over N2M:

- **scene conditioning:** pose preference changes with the observed geometry;
- **task conditioning:** the same scene can induce different poses for different goals;
- **transition reasoning:** the model predicts the consequence of a candidate motion.

The current GAM-based inference path does not require the N2M/SIR proposal set or N2M
scorer.

### 4.2 Beyond Mobi-π's explicit scene rendering

The method retains Mobi-π's objective of finding a base pose compatible with a frozen
policy, while removing the following requirements from online candidate selection:

- per-scene 3DGS construction;
- candidate-view RGB rendering;
- repeated execution of a full manipulation policy on every rendered view;
- reliance on a single open-loop pose optimization before execution.

Instead, candidate consequences are predicted in spatial latent space, and the robot
can refine its decision after receiving a new observation at the selected pose.

This is currently a reduction in deployment assumptions and computation, not yet a
claim of comprehensive performance superiority over N2M or Mobi-π.

## 5. Why Is a 3D World Model Necessary?

### 5.1 Base motion is a geometric intervention

Changing the base pose jointly changes camera extrinsics, object position in the robot
frame, occlusion, reachable workspace, arm margin, and collision relationships. These
effects are coupled through SE(2)/SE(3) geometry. They are not equivalent to a generic
appearance perturbation.

A structure-free classifier over current RGB and pose can learn correlations between
appearance, pose labels, and success. It does not necessarily learn how the
robot-object-workspace relationship transforms under base motion.

### 5.2 Pose selection is a counterfactual prediction problem

Candidate selection requires answering:

> If the robot executes this base delta, what spatial state will follow, and will that
> state support the requested manipulation task?

The desired computation is

\[
z_{t+1}^{(k)} = F_{WM}(z_t,g,q_t,\Delta p_k),
\]

followed by

\[
V_k=V(z_t,z_{t+1}^{(k)},g,\Delta p_k),
\]

where \(z_t\) is the current spatial state, \(g\) the task, \(q_t\) the robot context,
and \(\Delta p_k\) a candidate base motion.

Without a transition model, the selector can collapse into a static pose prior. Without
a 3D-aware spatial representation, the transition model may describe appearance change
while missing the relative geometry among the robot, object, and workspace.

### 5.3 Latent 3D imagination replaces explicit 3D rendering

Mobi-π demonstrates that candidate poses must be evaluated through their induced 3D
viewpoint changes. The current method preserves this requirement but changes the
computational form:

```text
Mobi-π:
explicit 3D scene → render candidate RGB → score

Ours:
3D-aware current latent + candidate pose
    → predict future spatial latent → score
```

The purpose of the world model is therefore not merely to use a stronger visual
backbone. It supplies the spatial counterfactual needed to avoid per-scene
reconstruction and per-candidate rendering at deployment time.

### 5.4 Current technical boundary

The current GAM-based system is best described as a **task- and pose-conditioned
3D-aware latent world model**. It uses DA3 spatial tokens and a future predictor, but it
does not explicitly output a complete mesh, point cloud, depth map, or renderable scene.
It should therefore not yet be described as a full explicit 3D simulator.

Early `PoseJEPAWorldModel` and `ImagePoseJEPAWorldModel` experiments directly predicted
pose/latent sets from RGB-D point clouds or RGB observations. They established the
WM-only proposal interface, but the main current pipeline is the prompt- and explicit
delta-pose-conditioned GAM future rollout with a learned value/ranking head.

## 6. Evidence and Current Limitations

Early scratch/VJEPA success critics and small-data Pose-JEPA models achieved only
0--20% strict pose success in no-render closed-loop evaluation. After restoring task
prompt conditioning, adding an explicit SE(2) pose token, and predicting spatial future
latents, the GAM value/rank variant achieved:

- **n=5:** 3.44 cm mean XY error, 3.24 degree mean yaw error, and 80% strict success;
- **held-out multi-task n=25:** 52% strict success, compared with 44% for the matched
  delta baseline.

These results support the importance of the task/pose/spatial interface, but they do
not establish broad superiority. On n=25, the value/rank model has worse mean XY error
and lenient success than the matched delta baseline, with task-dependent long-tail
errors on task_10 and task_20.

The current value head globally mean-pools the future spatial tokens before MLP
ranking. This can discard task-relevant local geometry. A more suitable next design is
cross-attention among:

```text
task prompt tokens
        ↕
current spatial tokens
        ↕
candidate future spatial tokens
```

It should be trained with candidate-set listwise ranking and explicit collision and
reachability supervision. This would allow the scorer to retain local relationships
such as target location, approach direction, arm clearance, and potential collision
regions.

## 7. Summary

The central challenge in mobilizing a frozen manipulation policy is not simply moving
the robot close to the task. It is selecting an execution pose that preserves a useful
viewpoint, reachable workspace, safe geometry, and an observation distribution
compatible with the frozen policy.

N2M learns this preference from successful rollouts. Mobi-π evaluates it through an
explicit reconstructed scene and rendered candidate views. The current work instead
predicts the task-conditioned future spatial state of each candidate pose directly in
latent space. This design retains the necessary 3D counterfactual reasoning while
removing candidate rendering and per-scene 3DGS requirements from online deployment.

The current evidence establishes feasibility, not final superiority: no-render
candidate selection works, explicit task and pose conditioning materially improve the
pipeline, and the remaining bottleneck is robust spatial ranking across tasks and
collision configurations.
