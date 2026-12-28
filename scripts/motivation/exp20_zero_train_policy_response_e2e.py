"""
Exp 20: 100% Zero-Training End-to-End Mobile Manipulation Closed-Loop
        (Design 1 + Design 2 + Design 3: Policy-Induced 3D Affordance &
         Policy Response-Based Active Mobilization — ZERO 4D LOSO Probe!)

Compares 3 systems head-to-head on the EXACT same coarse arrival episodes across
5 unseen RoboCasa kitchens (L1, L4, L7, L8, L9) with REAL 20 Hz wheeled S0 drive (0 teleport):
  1. `s2_direct`            : Frozen S1 directly from S2 coarse arrival.
  2. `s15_trained_4d_probe` : S1.5 with supervised 4D LOSO readiness probe + 0.37 ms 3D->S1 guide.
  3. `s15_zero_train_d3`    : 100% ZERO-TRAINING S1.5 (NO LOSO classifier!):
       - Design 2: Policy-Induced 3D Affordance anchor from multi-view S1 action rays on 2 cm 3D map
       - Zero-Training GPU Base Pose Opt (analytical visibility + affordance reach + PCA normal)
       - Design 3: Online Policy-Response Verification & Local Refinement using Exp 19B's
                   zero-training Affordance-Conditioned Reachability (ray convergence + 3D target coverage)
       - 20 Hz real S0 base drive + 0.37 ms 3D->S1 residual guidance.
"""
import os
import sys
import json
import math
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
import exp19b_cross_view_equivariance_robocasa as E19B


def compute_policy_induced_affordance_anchor(vmap, scan_rays, sigma=0.14):
    """
    Design 2 (Policy-Induced 3D Affordance Map, 100% Zero-Training):
      Projects frozen S1's world-frame action rays {(o_i, d_i)} from the active scan views
      onto the 2 cm 3D target voxels and computes a weighted 3D manipulation anchor.
    """
    t_pts = vmap.target_centers_world()
    if len(t_pts) == 0:
        return None
    geom_c = t_pts.mean(axis=0)
    if not scan_rays:
        return geom_c

    weights = np.zeros(len(t_pts), dtype=np.float64)
    for o_w, d_w in scan_rays:
        # Perpendicular distance from each target voxel to the forward action ray
        rel = t_pts - o_w[None, :]
        proj = np.clip(rel @ d_w, 0.0, 0.65)
        closest = o_w[None, :] + proj[:, None] * d_w[None, :]
        dists = np.linalg.norm(t_pts - closest, axis=1)
        weights += np.exp(-0.5 * (dists / sigma) ** 2)

    w_sum = float(weights.sum())
    if w_sum < 1e-6:
        return geom_c
    aff_c = (weights[:, None] * t_pts).sum(axis=0) / w_sum
    # Blend policy-induced affordance anchor with geometric centroid (prevents OOD ray drift)
    return 0.65 * aff_c + 0.35 * geom_c


def select_best_pose_zero_train_gpu(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    vmap,
    cam_rel_poses,
    robot_xy_now,
    affordance_anchor=None,
    normal_sigma_deg=22.0,
):
    """
    100% ZERO-TRAINING GPU Base Pose Optimization (NO 4D LOSO logistic regression probe!):
      Combines 4 purely analytical / policy-grounded 3D criteria:
        1) Unoccluded 3D target visibility in S1's real camera frustum
        2) Multi-camera view redundancy (number of onboard cameras seeing target)
        3) Monotonic reachability to the Policy-Induced 3D Affordance anchor (ideal ~0.48 m)
        4) PCA surface normal alignment
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    anchor = affordance_anchor if affordance_anchor is not None else vmap.estimated_target_centroid()
    if anchor is None:
        return None, 0.0

    init_pos = init_state["init_base_pos"]
    init_yaw = init_state["init_base_yaw"]
    fwd_dir_w = np.array([math.cos(init_yaw), math.sin(init_yaw)], dtype=np.float64)
    side_dir_w = np.array([-math.sin(init_yaw), math.cos(init_yaw)], dtype=np.float64)

    fwd_grid = [-0.40, -0.25, -0.12, -0.05, 0.0]
    side_grid = [-0.25, -0.12, 0.0, 0.12, 0.25]
    dyaw_grid_deg = [-15.0, 0.0, 15.0]

    cands, cand_pos_list, cand_yaw_list = [], [], []
    for f in fwd_grid:
        for s in side_grid:
            for y_deg in dyaw_grid_deg:
                y_rad = float(np.deg2rad(y_deg))
                xy = init_pos[:2] + f * fwd_dir_w + s * side_dir_w
                cands.append((f, s, y_rad))
                cand_pos_list.append([xy[0], xy[1], init_pos[2]])
                cand_yaw_list.append(init_yaw + y_rad)

    cand_positions = np.array(cand_pos_list, dtype=np.float64)
    cand_yaws = np.array(cand_yaw_list, dtype=np.float64)

    # Pure 3D voxel chassis collision filtering
    col_ok = vmap.batched_collision_filter_3d(cand_positions[:, :2], robot_radius=0.09)
    valid_idx = np.where(col_ok)[0]
    if len(valid_idx) == 0:
        col_ok = vmap.batched_collision_filter_3d(cand_positions[:, :2], robot_radius=0.05)
        valid_idx = np.where(col_ok)[0]
    if len(valid_idx) == 0:
        return None, (time.perf_counter() - t0) * 1000.0

    X_raw, normal_errs = vmap.batched_analytical_visibility_features(
        cand_positions[valid_idx], cand_yaws[valid_idx], cam_rel_poses, robot_xy_now
    )
    vis_ok = X_raw[:, 0] > 0
    if not np.any(vis_ok):
        return None, (time.perf_counter() - t0) * 1000.0

    valid_idx = valid_idx[vis_ok]
    X_raw = X_raw[vis_ok]
    normal_errs = normal_errs[vis_ok]

    # Normalize analytical visibility & S1 camera-frustum centering (100% zero learned weights!)
    vis_score = X_raw[:, 0] / max(1e-6, float(X_raw[:, 0].max()))

    # Vectorized S1 Camera-Frustum Centering: reward placing the 3D Affordance anchor near S1's optical axis
    center_scores = np.zeros(len(valid_idx), dtype=np.float64)
    c_pos_v = cand_positions[valid_idx]
    c_yaw_v = cand_yaws[valid_idx]
    cy_v = np.cos(c_yaw_v)
    sy_v = np.sin(c_yaw_v)
    n_body_cams = 0
    for cam_name in C.BODY_CAMERAS:
        if cam_name not in cam_rel_poses:
            continue
        rel_p, rel_R, _, _ = cam_rel_poses[cam_name]
        # World camera position for each candidate base pose
        wx = c_pos_v[:, 0] + cy_v * rel_p[0] - sy_v * rel_p[1]
        wy = c_pos_v[:, 1] + sy_v * rel_p[0] + cy_v * rel_p[1]
        wz = c_pos_v[:, 2] + rel_p[2]
        # Vector from camera to 3D affordance anchor in world frame -> transform to base frame -> camera frame
        dw_x = anchor[0] - wx
        dw_y = anchor[1] - wy
        dw_z = anchor[2] - wz
        db_x = cy_v * dw_x + sy_v * dw_y
        db_y = -sy_v * dw_x + cy_v * dw_y
        db_z = dw_z
        # In camera frame (optical axis = +Z_cam = rel_R[:, 2])
        cam_fwd_b = rel_R[:, 2]
        dot_z = db_x * cam_fwd_b[0] + db_y * cam_fwd_b[1] + db_z * cam_fwd_b[2]
        norm_d = np.sqrt(db_x ** 2 + db_y ** 2 + db_z ** 2) + 1e-6
        cos_ang = np.clip(dot_z / norm_d, 0.0, 1.0)
        # Sharp reward for keeping 3D affordance centered in S1's camera frustum (0 training!)
        center_scores += np.exp(-0.5 * (np.arccos(cos_ang) / np.deg2rad(22.0)) ** 2)
        n_body_cams += 1
    if n_body_cams > 0:
        center_scores /= float(n_body_cams)

    # Monotonic reachability to the Policy-Induced 3D Affordance anchor (zero learned weights!)
    aff_dists = np.linalg.norm(cand_positions[valid_idx, :2] - anchor[:2][None, :], axis=1)
    reach_score = np.exp(-np.maximum(0.0, aff_dists - 0.42) / 0.25)
    normal_score = np.exp(-0.5 * (normal_errs / normal_sigma_deg) ** 2)

    # 100% Zero-Training analytical score (Visibility + S1 Frustum Centering + Reach + PCA Normal)
    scores = 0.25 * vis_score + 0.20 * center_scores + 0.30 * reach_score + 0.25 * normal_score

    best_i = int(np.argmax(scores))
    f, s, y_rad = cands[int(valid_idx[best_i])]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return (f, s, y_rad), ms


def policy_response_local_refine(
    env,
    uenv,
    init_state,
    model,
    rollout_model,
    lang_str,
    vmap,
    affordance_anchor,
    base_bounds,
    floor_bounds,
    rsize,
):
    """
    Design 3 v2 (Multi-Direction Policy Response-Based Active Mobilization, 100% Zero-Training):
      At the aligned base pose p0*, evaluates frozen S1's live world-frame action ray against the
      3D affordance anchor (3D Target Coverage = -min_dist(ray, anchor)).
      If the ray misses by > 13 cm, probes up to 3 collision-free small real base shifts
      (lateral along miss vector, opposite lateral, and +6 cm forward toward anchor) via 20 Hz S0,
      scoring each by zero-training 3D Target Coverage + Cross-View Ray Convergence,
      and moves to the strictly best Policy-Response pose!
    Returns (refined: int, refine_ms: float, best_ray_dist_m: float).
    """
    t0 = time.perf_counter()
    anchor = affordance_anchor if affordance_anchor is not None else vmap.estimated_target_centroid()
    if anchor is None:
        return 0, 0.0, 9.9

    obs0 = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)
    o0, d0, _, _ = E19B.query_s1_world_ray(model, rollout_model, obs0, uenv)
    dist0, closest0 = E19B.ray_closest_point_to_target(o0, d0, anchor)

    # Already well-aligned with 3D affordance anchor
    if dist0 <= 0.13:
        return 0, (time.perf_counter() - t0) * 1000.0, dist0

    bpos0, byaw0 = C.get_base_world_pose(uenv)
    fwd_b = np.array([math.cos(byaw0), math.sin(byaw0)], dtype=np.float64)
    side_b = np.array([-math.sin(byaw0), math.cos(byaw0)], dtype=np.float64)

    miss_xy = anchor[:2] - closest0[:2]
    miss_norm = float(np.linalg.norm(miss_xy))
    probe_deltas = []
    if miss_norm >= 1e-4:
        u_miss = miss_xy / miss_norm
        probe_deltas.append(0.08 * u_miss)
    probe_deltas.append(0.08 * side_b)
    probe_deltas.append(-0.08 * side_b)
    probe_deltas.append(0.06 * fwd_b)

    best_xy = bpos0[:2].copy()
    best_dist = dist0
    best_score = -dist0
    refined = 0

    for d_xy in probe_deltas[:3]:
        cand_xy = bpos0[:2] + d_xy
        if not bool(vmap.batched_collision_filter_3d(cand_xy[None, :], robot_radius=0.09)[0]):
            continue
        E8.drive_base_closed_loop_s0(env, uenv, init_state, float(cand_xy[0]), float(cand_xy[1]), float(byaw0))
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        obs_k = C.sync_frame_stack(env)
        rollout_model.start_episode(lang=lang_str)
        ok, dk, _, _ = E19B.query_s1_world_ray(model, rollout_model, obs_k, uenv)
        dk_t, _ = E19B.ray_closest_point_to_target(ok, dk, anchor)
        spread_k, _ = E19B.multi_ray_convergence([o0, ok], [d0, dk])
        # Zero-training Policy-Response score: 3D target coverage + cross-view convergence
        score_k = -dk_t - 0.25 * spread_k
        if score_k > best_score + 0.015:
            best_score = score_k
            best_dist = dk_t
            best_xy = cand_xy.copy()
            refined = 1

    # Drive cleanly to the winning local pose (or back to p0* if none improved)
    E8.drive_base_closed_loop_s0(env, uenv, init_state, float(best_xy[0]), float(best_xy[1]), float(byaw0))
    return refined, (time.perf_counter() - t0) * 1000.0, best_dist


def run_layout(task_name, policy_name, layout_id, out_path, horizon=240):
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
    # Supervised 4D LOSO probe ONLY for the comparison baseline (`s15_trained_4d_probe`)
    readiness_clf = E4.train_loso_readiness_probe(results_dir, task_name, policy_name, layout_id)

    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([math.cos(y0_world), math.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-math.sin(y0_world), math.cos(y0_world)], dtype=np.float64)

    trials = []
    t_start = time.time()

    for regime in ["small", "medium", "large"]:
        arrivals = E4.get_s2_arrival_poses(regime)
        valid_arrivals = []
        for f0, s0, y0_deg in arrivals:
            C.set_base_local_delta(uenv, init_state, f0, s0, np.deg2rad(y0_deg))
            if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                valid_arrivals.append((f0, s0, float(np.deg2rad(y0_deg))))
            if len(valid_arrivals) >= 2:
                break
        C.restore_sim_state(uenv, init_state)

        for a_idx, (f0, s0, y0) in enumerate(valid_arrivals):
            init_err_cm = float(math.hypot(f0, s0) * 100.0)

            # -----------------------------------------------------------------
            # Shared 2-View Active Scan (builds 2 cm 3D map + collects S1 action rays!)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()

            vmap = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap.update(tv1, ov1)
            obs_v1 = C.sync_frame_stack(env)
            rollout_model.start_episode(lang=lang_str)
            o1, d1, _, _ = E19B.query_s1_world_ray(model, rollout_model, obs_v1, uenv)
            scan_rays = [(o1, d1)]

            side_sign = -1.0 if s0 >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = s0 + side_sign * dlat
                y_new = float(np.clip(math.atan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
                if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    tv2, ov2, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                    vmap.update(tv2, ov2)
                    obs_v2 = C.sync_frame_stack(env)
                    rollout_model.start_episode(lang=lang_str)
                    o2, d2, _, _ = E19B.query_s1_world_ray(model, rollout_model, obs_v2, uenv)
                    scan_rays.append((o2, d2))
                    break

            # -----------------------------------------------------------------
            # Method 1: S2 Direct (No S1.5)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_direct, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # Method 2: S1.5 with Trained 4D LOSO Probe (Previous Supervised Best)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_4d, plan_ms_4d, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy0,
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand_4d is not None:
                tx = p0_world[:2] + cand_4d[0] * fwd_w + cand_4d[1] * side_w
                ty = y0_world + cand_4d[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx[0]), float(tx[1]), float(ty))
            pos_4d, _ = C.get_base_world_pose(uenv)
            err_4d_cm = float(np.linalg.norm(pos_4d[:2] - p0_world[:2]) * 100.0)
            use_res = (task_name == "CloseSingleDoor")
            sr_4d, _, _, _ = E12.run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=use_res,
            )

            # -----------------------------------------------------------------
            # Method 3: 100% ZERO-TRAINING Design 1+2+3 (NO 4D LOSO PROBE!)
            # -----------------------------------------------------------------
            aff_anchor = compute_policy_induced_affordance_anchor(vmap, scan_rays)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_zt, plan_ms_zt = select_best_pose_zero_train_gpu(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, robot_xy0, affordance_anchor=aff_anchor,
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand_zt is not None:
                tx = p0_world[:2] + cand_zt[0] * fwd_w + cand_zt[1] * side_w
                ty = y0_world + cand_zt[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tx[0]), float(tx[1]), float(ty))

            # Design 3 Verification: only trigger local policy-response step if severely off-target (ray_dist > 0.30 m)
            obs_chk = C.sync_frame_stack(env)
            rollout_model.start_episode(lang=lang_str)
            o_chk, d_chk, _, _ = E19B.query_s1_world_ray(model, rollout_model, obs_chk, uenv)
            ray_dist_m, _ = E19B.ray_closest_point_to_target(o_chk, d_chk, aff_anchor if aff_anchor is not None else vmap.estimated_target_centroid())
            refined, ref_ms = 0, 0.0
            if ray_dist_m > 0.30:
                refined, ref_ms, ray_dist_m = policy_response_local_refine(
                    env, uenv, init_state, model, rollout_model, lang_str,
                    vmap, aff_anchor, base_bounds, floor_bounds, rsize,
                )
            pos_zt, _ = C.get_base_world_pose(uenv)
            err_zt_cm = float(np.linalg.norm(pos_zt[:2] - p0_world[:2]) * 100.0)
            coll_free_zt = int(C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize))

            sr_zt, _, _, _ = E12.run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=use_res,
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": round(init_err_cm, 1),
                "sr_direct": int(sr_direct),
                "sr_trained_4d": int(sr_4d),
                "err_4d_cm": round(err_4d_cm, 1),
                "plan_ms_4d": round(float(plan_ms_4d), 2),
                "sr_zero_train_d3": int(sr_zt),
                "err_zt_cm": round(err_zt_cm, 1),
                "plan_ms_zt": round(float(plan_ms_zt), 2),
                "refined_step": int(refined),
                "refine_ms": round(float(ref_ms), 2),
                "ray_dist_m": round(float(ray_dist_m), 3),
                "coll_free_zt": coll_free_zt,
            }
            trials.append(rec)
            print(
                f"[Exp20 L{layout_id} {regime:6s} #{a_idx}] "
                f"Direct={sr_direct} | Trained4D={sr_4d} (err={err_4d_cm:4.1f}cm) | "
                f"ZeroTrain-D3={sr_zt} (err={err_zt_cm:4.1f}cm, ref={refined}, {plan_ms_zt:.1f}ms)",
                flush=True,
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": round(time.time() - t_start, 1),
        "n_trials": len(trials),
        "sr_direct": float(np.mean([r["sr_direct"] for r in trials])),
        "sr_trained_4d": float(np.mean([r["sr_trained_4d"] for r in trials])),
        "sr_zero_train_d3": float(np.mean([r["sr_zero_train_d3"] for r in trials])),
        "mean_err_4d_cm": float(np.mean([r["err_4d_cm"] for r in trials])),
        "mean_err_zt_cm": float(np.mean([r["err_zt_cm"] for r in trials])),
        "mean_plan_ms_zt": float(np.mean([r["plan_ms_zt"] for r in trials])),
        "coll_free_rate_zt": float(np.mean([r["coll_free_zt"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp20 L{layout_id} ({out['elapsed_sec']}s): "
        f"Direct={out['sr_direct']*100:.1f}% | Trained4D={out['sr_trained_4d']*100:.1f}% (err={out['mean_err_4d_cm']:.1f}cm) | "
        f"ZeroTrain-D3={out['sr_zero_train_d3']*100:.1f}% (err={out['mean_err_zt_cm']:.1f}cm, {out['mean_plan_ms_zt']:.1f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_layout(a.task, a.policy, a.layout, a.out)
