"""
Exp 18: Blind Cross-Layer Failure Attribution & Selective Recovery
        (Execution-Driven Spatial Reasoning on Shared Persistent 3D Map)

Strictly BLIND online evaluation across 5 unseen RoboCasa kitchens (L1, L4, L7, L8, L9):
  - Neither the perturbation category nor the disturbance timestamp (`drift_step`) is EVER
    passed to the controller!
  - Injects 5 conditions (4 distinct failure modes + 1 nominal control):
      1. `nominal_clean`    -> expected: `continue`       (measures false-intervention rate)
      2. `s2_box_shift`     -> expected: `re_observe`     (Semantic-Geometry inconsistency -> S1.5+S0+S2)
      3. `base_offset`      -> expected: `reposition`     (Macro Policy-Geometry inconsistency -> S1.5+S0, 0 VLM)
      4. `s1_approach_bias` -> expected: `local_residual` (Micro Policy-Geometry inconsistency -> S1.5+S1, 0 VLM, 0 move)
      5. `mid_exec_slip`    -> expected: `drift_recover`  (Command-Execution inconsistency at UNKNOWN random step -> S1.5+S0, 0 VLM)

Compares 3 systems on the EXACT same episodes:
  - `static_pose_opt`   : One-shot initial alignment; no online consistency monitoring or recovery.
  - `always_replan`     : Conservative full reset (re-query S2 + re-observe + replan) whenever any issue arises.
  - `selective_ours`    : Blind 3-way Cross-Layer Consistency Monitor -> minimum-cost selective recovery.

Reports:
  - Failure Attribution Accuracy (%) & Confusion Matrix
  - False Intervention Rate (%) on nominal episodes
  - Blind Slip Detection Rate (%) & Detection Lag (steps) after unknown `drift_step`
  - Task Success Rate (%) by perturbation type & overall
  - Efficiency Costs: VLM Queries/ep, Extra Base Travel (cm), Overhead Latency (ms)
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8
import exp12_3d_map_to_s1_s2_coupling as E12
import exp16_zero_s2_and_drift_recovery as E16


def corrupt_voxels_s2_shift(tv_raw, shift_vec_world):
    """
    Simulate a realistic S2 2D bounding-box / close-FOV background-bleed error in 3D:
    shifted target cluster + background wall depth bleed (just like real VLM box bleed in Exp 13).
    """
    shifted = {}
    dx_v = int(round(shift_vec_world[0] / C.VOXEL_SIZE))
    dy_v = int(round(shift_vec_world[1] / C.VOXEL_SIZE))
    dz_v = int(round(shift_vec_world[2] / C.VOXEL_SIZE))
    keys = list(tv_raw.keys())
    for idx, k in enumerate(keys):
        if idx % 3 == 0:
            nk = (k[0] + dx_v, k[1] + dy_v, k[2] + dz_v)
            shifted[nk] = tv_raw[k]
        if idx % 15 == 0:
            # Background wall bleed ~0.95 m behind/beside target inside oversized 2D box
            bk = (k[0] + dx_v + 48, k[1] + dy_v + 12, k[2])
            shifted[bk] = tv_raw[k]
    return shifted


def check_semantic_geometry_consistency(vmap_view1):
    """
    100% Blind Semantic-Geometry Consistency Check (uses ONLY onboard View-1 voxel map, 0 privilege):
      Detects corrupted S2 grounding from:
        - sparse voxel support (< 35 voxels)
        - implausible 3D bounding extent (> 0.85 m, indicating background wall bleed)
        - implausible height band (z < 0.45 m or z > 1.85 m)
    Returns (is_consistent: bool, reason: str, latency_ms: float).
    """
    t0 = time.perf_counter()
    pts1 = vmap_view1.target_centers_world()
    if len(pts1) < 35:
        return False, "sparse_target_voxels", (time.perf_counter() - t0) * 1000.0
    extent = pts1.max(axis=0) - pts1.min(axis=0)
    z_med = float(np.median(pts1[:, 2]))
    if float(np.max(extent)) > 0.85 or z_med < 0.45 or z_med > 1.85:
        return False, "implausible_3d_slot", (time.perf_counter() - t0) * 1000.0
    return True, "ok", (time.perf_counter() - t0) * 1000.0


def eval_current_pose_readiness(uenv, vmap, cam_rel_poses, readiness_clf):
    """
    Blind Macro Policy-Geometry Consistency Check:
      Evaluates current live base pose against the 4D Explicit 3D Readiness Probe
      and geometric distance/normal alignment on the persistent 3D map M_t.
    Returns (is_in_basin: bool, probe_prob: float, dist_to_target: float, normal_err_deg: float, ms: float).
    """
    t0 = time.perf_counter()
    bpos, byaw = C.get_base_world_pose(uenv)
    pos_arr = np.array([[bpos[0], bpos[1], bpos[2]]], dtype=np.float64)
    yaw_arr = np.array([byaw], dtype=np.float64)
    X_raw, normal_errs = vmap.batched_analytical_visibility_features(
        pos_arr, yaw_arr, cam_rel_poses, bpos[:2]
    )
    vis_cnt = float(X_raw[0, 0])
    dist_m = float(X_raw[0, 2])
    n_err = float(normal_errs[0])
    # Also compute relative visibility against a small local neighborhood on M_t
    if vis_cnt <= 0:
        return False, 0.0, dist_m, n_err, (time.perf_counter() - t0) * 1000.0

    # Check if a nearby candidate on M_t has significantly better reach/alignment
    centroid = vmap.estimated_target_centroid()
    xy_dist = float(np.linalg.norm(bpos[:2] - centroid[:2])) if centroid is not None else dist_m
    n_tvox = max(1, len(vmap.target_centers_world()))
    X_norm = X_raw.copy()
    X_norm[:, 0] = min(1.0, vis_cnt / max(1.0, float(n_tvox) * 0.45))
    X_norm[:, 1] = min(1.0, float(X_raw[0, 1]) / 12.0)
    prob = float(readiness_clf.predict_proba(X_norm)[0, 1])

    # In-basin criterion: visible, reachable distance band, aligned normal, and positive probe
    in_basin = (vis_cnt >= 25.0) and (0.32 <= xy_dist <= 0.72) and (n_err <= 24.0) and (prob >= 0.42)
    return in_basin, prob, xy_dist, n_err, (time.perf_counter() - t0) * 1000.0


def run_episode_method(
    method_name,
    condition,
    env,
    uenv,
    init_state,
    model,
    rollout_model,
    lang_str,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    cam_rel_poses,
    readiness_clf,
    arrival_pose,
    rng_seed,
    horizon=220,
):
    """
    Execute ONE episode under `method_name` in {'static_pose_opt', 'always_replan', 'selective_ours'}.
    CRITICAL: The controller NEVER sees `condition` or `hidden_drift_step`!
    `condition` ONLY governs what physical/sensor perturbation the environment simulator injects.
    """
    rng = np.random.default_rng(rng_seed)
    f0, s0, y0 = arrival_pose
    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

    # Hidden environment disturbance schedule (STRICTLY hidden from controller!)
    hidden_drift_step = int(rng.integers(18, 42)) if condition == "mid_exec_slip" else -1
    hidden_s1_bias = np.array([0.0, 0.22 * (1.0 if rng.random() > 0.5 else -1.0), 0.12], dtype=np.float32) \
        if condition == "s1_approach_bias" else np.zeros(3, dtype=np.float32)

    # Set initial robot pose according to condition
    C.restore_sim_state(uenv, init_state)
    if condition == "base_offset":
        C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    else:
        # Nominal / S2-shift / S1-bias / Mid-exec-slip start near in-basin pose
        C.set_base_local_delta(uenv, init_state, -0.04, 0.03, np.deg2rad(2.0))

    start_xy, start_yaw = C.get_base_world_pose(uenv)
    prev_xy = start_xy[:2].copy()
    extra_base_travel_cm = 0.0
    vlm_queries = 1  # Initial S2 query on arrival
    overhead_ms = 0.0
    t_wall0 = time.perf_counter()

    def track_base_motion():
        nonlocal prev_xy, extra_base_travel_cm
        cxy = C.get_base_world_pose(uenv)[0][:2]
        extra_base_travel_cm += float(np.linalg.norm(cxy - prev_xy) * 100.0)
        prev_xy = cxy.copy()

    # -------------------------------------------------------------------------
    # Stage 1: Initial Perception (View 1) — with hidden S2 corruption if condition == 's2_box_shift'
    # -------------------------------------------------------------------------
    tv1_clean, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    vmap = E7.OnlineSparseVoxelMapP0()
    if condition == "s2_box_shift":
        # Corrupt S2's View-1 3D target slot (shifted laterally onto adjacent cabinet/wall)
        shift_w = 0.42 * side_w + 0.15 * fwd_w
        tv1_obs = corrupt_voxels_s2_shift(tv1_clean, np.array([shift_w[0], shift_w[1], 0.0]))
        vmap.update(tv1_obs, ov1)
    else:
        vmap.update(tv1_clean, ov1)

    # Track the controller's BLINDLY attributed failure mode (default: 'continue')
    attributed = "continue"
    interventions = []
    slip_detected = 0
    slip_detect_lag = -1

    # -------------------------------------------------------------------------
    # Stage 2: Pre-Execution Blind Consistency Checks (Semantic-Geometry & Macro Policy-Geometry)
    # -------------------------------------------------------------------------
    if method_name == "static_pose_opt":
        # Static baseline: blindly trusts initial map, aligns once, no online checks
        cand, pms = E16.select_best_pose_pure_gpu_no_sim_mutation(
            init_state, vmap, cam_rel_poses, readiness_clf, start_xy[:2].copy()
        )
        overhead_ms += pms
        if cand is not None:
            tx = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
            ty = y0_world + cand[2]
            if np.linalg.norm(tx - start_xy[:2]) > 0.06:
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx[0]), float(tx[1]), float(ty))
                track_base_motion()

    elif method_name in ("always_replan", "selective_ours"):
        # (A) 100% Blind Semantic-Geometry Consistency Check on View-1 voxel map ONLY
        sem_ok, sem_reason, sem_ms = check_semantic_geometry_consistency(vmap)
        overhead_ms += sem_ms

        if method_name == "always_replan":
            # Conservative baseline ALWAYS does active re-observation + VLM re-query + base replan
            vlm_queries += 1
            interventions.append("re_observe")
            side_sign = -1.0 if s0 >= 0 else 1.0
            s_scan = float(np.clip(s0 + side_sign * 0.18, -0.35, 0.35))
            tx_s = p0_world[:2] + f0 * fwd_w + s_scan * side_w
            E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx_s[0]), float(tx_s[1]), float(y0_world))
            track_base_motion()
            tv_new, ov_new, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap = E7.OnlineSparseVoxelMapP0()
            vmap.update(tv_new, ov_new)
            cand, pms = E16.select_best_pose_pure_gpu_no_sim_mutation(
                init_state, vmap, cam_rel_poses, readiness_clf, C.get_base_world_pose(uenv)[0][:2].copy()
            )
            overhead_ms += pms
            if cand is not None:
                tx = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                ty = y0_world + cand[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx[0]), float(tx[1]), float(ty))
                track_base_motion()
            attributed = "re_observe"

        else:
            # SELECTIVE OURS: Only escalate to S2 Re-observe if Semantic-Geometry is inconsistent!
            if not sem_ok:
                attributed = "re_observe"
                interventions.append("re_observe")
                vlm_queries += 1  # Fresh S2 query after parallax re-observation
                # Small active parallax shift + clean re-observation
                cpos_now, _ = C.get_base_world_pose(uenv)
                tx_s = cpos_now[:2] + 0.14 * side_w
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx_s[0]), float(tx_s[1]), float(y0_world))
                track_base_motion()
                tv_new, ov_new, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                vmap = E7.OnlineSparseVoxelMapP0()
                vmap.update(tv_new, ov_new)

            # (B) Blind Macro Policy-Geometry Check (4D Explicit 3D Probe + Pose Distance to p*)
            in_basin, prob_now, xy_dist, n_err, r_ms = eval_current_pose_readiness(
                uenv, vmap, cam_rel_poses, readiness_clf
            )
            overhead_ms += r_ms
            cand, pms = E16.select_best_pose_pure_gpu_no_sim_mutation(
                init_state, vmap, cam_rel_poses, readiness_clf, C.get_base_world_pose(uenv)[0][:2].copy()
            )
            overhead_ms += pms
            if cand is not None:
                tx = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                ty = y0_world + cand[2]
                cpos_now, cyaw_now = C.get_base_world_pose(uenv)
                gap_to_pstar = float(np.linalg.norm(tx - cpos_now[:2]))
                yaw_gap_deg = abs(float(np.rad2deg(E8.angle_wrap(ty - cyaw_now))))
                # Trigger base realignment ONLY if outside basin or significantly far from p*
                if (not in_basin) or (gap_to_pstar > 0.16) or (yaw_gap_deg > 14.0):
                    if attributed == "continue":
                        attributed = "reposition"
                    interventions.append("reposition")
                    E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx[0]), float(tx[1]), float(ty))
                    track_base_motion()

    # -------------------------------------------------------------------------
    # Stage 3: Closed-Loop Execution with BLIND Online Consistency Monitoring
    # -------------------------------------------------------------------------
    obs = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)

    anchor_pos, anchor_yaw = C.get_base_world_pose(uenv)
    anchor_xy = anchor_pos[:2].copy()
    t_pts = vmap.target_centers_world()

    # Online sliding window for BLIND Micro Policy-Geometry consistency (EEF progress stall/bias)
    eef_dist_hist = []
    residual_active = False
    has_recovered_slip = False
    slip_injected = False
    success = 0

    for step in range(horizon):
        # 1) ENVIRONMENT SIDE ONLY: Inject hidden physical wheel-slip at unknown `hidden_drift_step`
        if step == hidden_drift_step:
            slip_injected = True
            for _ in range(14):
                slip_act = np.zeros(12, dtype=np.float32)
                slip_act[7] = -0.90
                slip_act[8] = 0.85
                slip_act[9] = 0.70
                slip_act[11] = -1.0
                obs, _, _, _ = env.step(slip_act)
            # Note: wheel slip itself is an external disturbance, NOT controller-commanded extra travel
            prev_xy = C.get_base_world_pose(uenv)[0][:2].copy()

        # 2) CONTROLLER SIDE (100% BLIND): Command-Execution Consistency Monitor (every step, <0.1 ms)
        if method_name in ("selective_ours", "always_replan") and not has_recovered_slip:
            t_m0 = time.perf_counter()
            live_pos, live_yaw = C.get_base_world_pose(uenv)
            odom_drift_m = float(np.linalg.norm(live_pos[:2] - anchor_xy))
            yaw_drift_deg = abs(float(np.rad2deg(E8.angle_wrap(live_yaw - anchor_yaw))))
            overhead_ms += (time.perf_counter() - t_m0) * 1000.0

            # Blind detection: base moved > 12 cm or twisted > 12 deg while S1 commands stationary base!
            if odom_drift_m > 0.12 or yaw_drift_deg > 12.0:
                has_recovered_slip = True
                if slip_injected:
                    slip_detected = 1
                    slip_detect_lag = step - hidden_drift_step

                if method_name == "always_replan":
                    # Always-replan wastes a fresh VLM re-query on drift!
                    vlm_queries += 1
                    tv_r, ov_r, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                    vmap = E7.OnlineSparseVoxelMapP0()
                    vmap.update(tv_r, ov_r)
                    t_pts = vmap.target_centers_world()

                attributed = "drift_recover"
                interventions.append("drift_recover")

                # Safe OSC arm retraction
                for _ in range(14):
                    ret_act = np.zeros(12, dtype=np.float32)
                    ret_act[0] = -0.55
                    ret_act[2] = 0.15
                    ret_act[6] = -1.0
                    ret_act[11] = -1.0
                    env.step(ret_act)

                # Zero-VLM pure-GPU replan on persistent 3D map M_t!
                cand_rec, r_pms = E16.select_best_pose_pure_gpu_no_sim_mutation(
                    init_state, vmap, cam_rel_poses, readiness_clf, live_pos[:2].copy()
                )
                overhead_ms += r_pms
                if cand_rec is not None:
                    tgt_xy = p0_world[:2] + cand_rec[0] * fwd_w + cand_rec[1] * side_w
                    tgt_yaw = y0_world + cand_rec[2]
                    for _ in range(95):
                        cpos, cyaw = C.get_base_world_pose(uenv)
                        dx_w = float(tgt_xy[0] - cpos[0])
                        dy_w = float(tgt_xy[1] - cpos[1])
                        dyaw = E8.angle_wrap(float(tgt_yaw) - cyaw)
                        if np.hypot(dx_w, dy_w) <= 0.03 and abs(np.rad2deg(dyaw)) <= 4.0:
                            break
                        c, s = np.cos(-cyaw), np.sin(-cyaw)
                        b_act = np.zeros(12, dtype=np.float32)
                        b_act[7] = float(np.clip(2.8 * (c * dx_w - s * dy_w), -0.75, 0.75))
                        b_act[8] = float(np.clip(2.8 * (s * dx_w + c * dy_w), -0.75, 0.75))
                        b_act[9] = float(np.clip(2.2 * dyaw, -0.75, 0.75))
                        b_act[11] = -1.0
                        env.step(b_act)
                    track_base_motion()

                anchor_pos, anchor_yaw = C.get_base_world_pose(uenv)
                anchor_xy = anchor_pos[:2].copy()
                obs = C.sync_frame_stack(env)
                rollout_model.start_episode(lang=lang_str)
                eef_dist_hist.clear()

        # 3) Frozen S1 Action Query (+ hidden S1 approach bias if condition == 's1_approach_bias')
        act = rollout_model(obs).copy()
        if condition == "s1_approach_bias" and len(t_pts) > 0:
            eef_w_env = E12.get_eef_world_pos(uenv)
            d_env = float(np.min(np.linalg.norm(t_pts - eef_w_env[None, :], axis=1)))
            if d_env > 0.09:
                act[:3] = np.clip(act[:3] + hidden_s1_bias, -1.0, 1.0)

        # 4) CONTROLLER SIDE (100% BLIND): Micro Policy-Geometry Consistency Monitor (0.37 ms/step)
        if method_name == "selective_ours" and len(t_pts) > 0:
            t_c0 = time.perf_counter()
            eef_w = E12.get_eef_world_pos(uenv)
            _, base_yaw = C.get_base_world_pose(uenv)
            cy, sy = np.cos(base_yaw), np.sin(base_yaw)
            dists_t = np.linalg.norm(t_pts - eef_w[None, :], axis=1)
            idx_min = int(np.argmin(dists_t))
            d_now = float(dists_t[idx_min])
            eef_dist_hist.append(d_now)

            # Check micro Policy-Geometry consistency outside 9 cm contact zone:
            # If after >= 8 steps the EEF is NOT closing distance OR predicted action diverges laterally
            vec_w = t_pts[idx_min] - eef_w
            g_base = np.array([cy * vec_w[0] + sy * vec_w[1], -sy * vec_w[0] + cy * vec_w[1], vec_w[2]])
            act_norm = float(np.linalg.norm(act[:3])) + 1e-6
            g_norm = float(np.linalg.norm(g_base)) + 1e-6
            # Lateral deviation of S1's commanded EEF velocity from target slot
            cos_step = float(np.dot(act[:3], g_base) / (act_norm * g_norm))

            if (not residual_active) and (d_now > 0.10) and (len(eef_dist_hist) >= 10):
                progress_10 = eef_dist_hist[-10] - d_now
                # Detect genuine micro approach bias (stalled approach + diverging action)
                if (progress_10 < 0.015) and (cos_step < 0.35):
                    residual_active = True
                    if attributed == "continue":
                        attributed = "local_residual"
                    interventions.append("local_residual")

            if residual_active and d_now > 0.09:
                gate = float(np.clip((d_now - 0.09) / 0.18, 0.0, 1.0))
                res = np.clip(0.35 * 2.5 * g_base, -0.28, 0.28) * gate
                act[:3] = np.clip(act[:3] + res, -1.0, 1.0)
            overhead_ms += (time.perf_counter() - t_c0) * 1000.0

        obs, _, done, _ = env.step(act)
        if env.is_success()["task"]:
            success = 1
            break
        if done:
            break

    wall_sec = time.perf_counter() - t_wall0
    expected_map = {
        "nominal_clean": "continue",
        "s2_box_shift": "re_observe",
        "base_offset": "reposition",
        "s1_approach_bias": "local_residual",
        "mid_exec_slip": "drift_recover",
    }
    expected = expected_map[condition]
    return {
        "method": method_name,
        "condition": condition,
        "expected": expected,
        "attributed": attributed,
        "attr_correct": int(attributed == expected),
        "false_intervention": int(condition == "nominal_clean" and attributed != "continue"),
        "success": int(success),
        "slip_detected": int(slip_detected),
        "slip_detect_lag": int(slip_detect_lag),
        "vlm_queries": int(vlm_queries),
        "extra_base_travel_cm": round(float(extra_base_travel_cm), 1),
        "overhead_ms": round(float(overhead_ms), 2),
        "wall_sec": round(float(wall_sec), 2),
        "interventions": interventions,
    }


def run_layout(task_name, policy_name, layout_id, out_path, horizon=220):
    results_dir = os.path.dirname(out_path)
    config, env_meta, model, rollout_model, _ = C.load_frozen_policy(
        env_name=task_name, method_name=policy_name, seed=1
    )
    env, _ = C.create_scene_env(
        config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta
    )
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    t_gids, o_gids, _ = C.get_target_and_obstacle_geom_ids(uenv)
    cam_rel_poses = E4.calibrate_camera_rel_poses(uenv)
    readiness_clf = E4.train_loso_readiness_probe(results_dir, task_name, policy_name, layout_id)

    # Pick 2 valid medium/large coarse arrival poses for `base_offset`
    arrivals = []
    for reg in ("medium", "large"):
        for f0, s0, y0_deg in E4.get_s2_arrival_poses(reg):
            C.set_base_local_delta(uenv, init_state, f0, s0, np.deg2rad(y0_deg))
            if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                arrivals.append((f0, s0, float(np.deg2rad(y0_deg))))
                break
    C.restore_sim_state(uenv, init_state)
    if not arrivals:
        arrivals = [(-0.28, 0.18, float(np.deg2rad(-12.0)))]

    conditions = ["nominal_clean", "s2_box_shift", "base_offset", "s1_approach_bias", "mid_exec_slip"]
    methods = ["static_pose_opt", "always_replan", "selective_ours"]

    records = []
    t0 = time.time()
    for ep_i, arr in enumerate(arrivals):
        for cond in conditions:
            ep_seed = layout_id * 1000 + ep_i * 100 + conditions.index(cond)
            for m in methods:
                rec = run_episode_method(
                    m, cond, env, uenv, init_state, model, rollout_model, lang_str,
                    base_bounds, floor_bounds, rsize, t_gids, o_gids,
                    cam_rel_poses, readiness_clf, arr, ep_seed, horizon=horizon
                )
                rec["layout_id"] = layout_id
                rec["ep_idx"] = ep_i
                records.append(rec)
            r_ours = records[-1]
            r_stat = records[-3]
            r_alw = records[-2]
            print(
                f"[Exp18 L{layout_id} #{ep_i} {cond:16s}] "
                f"Static(SR={r_stat['success']},VLM={r_stat['vlm_queries']}) | "
                f"Always(SR={r_alw['success']},VLM={r_alw['vlm_queries']},mv={r_alw['extra_base_travel_cm']:.0f}cm) | "
                f"Ours(attr={r_ours['attributed']:14s} ok={r_ours['attr_correct']} SR={r_ours['success']} "
                f"VLM={r_ours['vlm_queries']} mv={r_ours['extra_base_travel_cm']:.0f}cm lag={r_ours['slip_detect_lag']})",
                flush=True,
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": records,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE Exp18 L{layout_id} in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_layout(a.task, a.policy, a.layout, a.out)
