### Preliminary Results

Our preliminary results support the feasibility of maintaining reliable 3D human-pose estimates while a mobile sensing platform changes its viewpoint. On our self-collected moving-camera dataset, MoViD consistently outperformed WHAM across side-follow, horizontal-orbit, vertical-motion, and mixed trajectories, reducing PA-MPJPE by 12.9% on average. These trajectories emulate the lateral motion, rotation around the person, and camera-height changes that occur when a mobile robot actively repositions. The results therefore establish a perception foundation for the proposed active-sensing loop: the robot can seek a more informative and comfortable viewpoint without losing consistent motion evidence during the transition. The proposed work will build on this foundation by learning when such motion is worthwhile and when fatigue, anxiety, or cognitive load should instead favor stationary camera adjustment.

![Preliminary evidence for view-robust mobile human sensing](figures/human_active_sensing/preliminary_view_robust_perception.png)

**Figure X. Preliminary results for human-centered active sensing.** We compare MoViD with WHAM on a self-collected moving-camera dataset containing side-follow, horizontal-orbit, vertical-motion, and mixed trajectories. These trajectories serve as a proxy for viewpoint changes caused by mobile-robot repositioning. MoViD reduces PA-MPJPE by 12.9% on average, demonstrating that reliable human-motion perception can be maintained while the sensing platform moves. Lower is better. These results validate the view-invariant perception component; human-state-aware sensing-action selection is the proposed next step.

#### Result provenance and scope

- The moving-camera result is reported in Section 6.6.1 and Figure 16 of the MoViD camera-ready paper; the plotted per-trajectory values were recovered from the original high-resolution figure.
- The UAV trajectories are used as a moving-camera proxy for mobile-robot viewpoint changes, not as evidence of human-aware robot navigation.
- These are preliminary results for the view-invariant perception component, not yet results for the proposed human-state-aware action-selection policy.
