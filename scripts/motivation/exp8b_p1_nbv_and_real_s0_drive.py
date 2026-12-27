"""
P1-2 & P1-3: Zero-Render NBV Active Scan (with Early Stop) + REAL Physical S0
Closed-Loop Wheeled Base Driving (ZERO TELEPORT!) -> Seamless Frozen S1 Handoff
across all 5 unseen RoboCasa kitchens (Layouts 1, 4, 7, 8, 9).

Instead of teleporting the robot base from S2 arrival pose q0 to selected pose q*,
executes continuous 20 Hz MuJoCo wheeled-base control (`env.step(action)` with
body-frame proportional SE(2) velocity tracking), measures real S0 tracking residual
(XY cm, yaw deg) and travel time, and immediately hands off to frozen S1 policy!
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7


def angle_wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def nbv_active_scan_early_stop(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    f0,
    s0,
    y0,
    voxel_map,
    deficit_stop_thresh=0.32,
):
    """
    P1-2 Cost-Aware Zero-Render NBV Active Scan with Early Stop:
      1. Initial observation at S2 arrival pose.
      2. Zero-base-cost Wrist Peek L/R (checks deficit after each peek -> early stops!).
      3. Only if geometric deficit still exceeds deficit_stop_thresh, executes 1 lateral Base Shift.
    Returns (base_travel_m, early_stopped: bool, n_scan_views: int).
    """
    base_travel = 0.0
    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    prev_xy = C.get_base_world_pose(uenv)[0][:2].copy()

    tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    voxel_map.update(tv, ov)
    n_views = 1

    # Cost-aware Tier 1: Zero-base-cost Wrist Peek with Early Stop check
    wrist_sweeps = [
        {0: 0.60, 1: -0.35, 3: 0.35, 5: -0.50},
        {0: -0.60, 1: -0.35, 3: 0.35, 5: -0.50},
    ]
    for wd in wrist_sweeps:
        C.set_base_local_delta(uenv, init_state, f0, s0, y0)
        C.set_arm_wrist_delta(uenv, init_state["arm_qpos"], wd)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
        voxel_map.update(tv, ov)
        n_views += 1
        deficit = voxel_map.estimate_deficit_frontier_count() / max(1, len(voxel_map.target_rays))
        if deficit <= deficit_stop_thresh and len(voxel_map.target_rays) >= 300:
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            return base_travel, True, n_views

    # Cost-aware Tier 2: One lateral side shift only if deficit remains above threshold
    deficit = voxel_map.estimate_deficit_frontier_count() / max(1, len(voxel_map.target_rays))
    if deficit > deficit_stop_thresh or len(voxel_map.target_rays) < 100:
        side_sign = -1.0 if s0 >= 0 else 1.0
        for dlat in [0.24, -0.24]:
            s_new = s0 + side_sign * dlat
            y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
            C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
            if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                continue
            cur_xy = C.get_base_world_pose(uenv)[0][:2].copy()
            base_travel += float(np.linalg.norm(cur_xy - prev_xy))
            tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            voxel_map.update(tv, ov)
            n_views += 1
            break

    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    return base_travel, False, n_views


def drive_base_closed_loop_s0(
    env,
    uenv,
    init_state,
    target_x,
    target_y,
    target_yaw,
    max_steps=140,
    pos_tol_m=0.025,
    yaw_tol_deg=3.5,
):
    """
    P1-3 Real Physical S0 Closed-Loop Wheeled-Base Controller (ZERO TELEPORT!):
    Drives PandaOmron mobile base smoothly via 12-D MuJoCo actions:
      action[7] = vx_body, action[8] = vy_body, action[9] = wz_body, action[11] = -1.0 (base mode)
    while holding arm joints at nominal canonical pose.
    Returns (tracking_xy_err_cm, tracking_yaw_err_deg, nav_steps, path_len_m).
    """
    arm_idxs = uenv.robots[0]._ref_joint_pos_indexes
    arm_q0 = init_state["arm_qpos"].copy()
    prev_xy = C.get_base_world_pose(uenv)[0][:2].copy()
    path_len = 0.0
    steps = 0

    for st in range(max_steps):
        cur_pos, cur_yaw = C.get_base_world_pose(uenv)
        dx_w = target_x - float(cur_pos[0])
        dy_w = target_y - float(cur_pos[1])
        dist_xy = float(np.hypot(dx_w, dy_w))
        dyaw = angle_wrap(target_yaw - cur_yaw)

        if dist_xy <= pos_tol_m and abs(np.rad2deg(dyaw)) <= yaw_tol_deg:
            break

        # Transform world XY error into current robot body frame
        c, s = np.cos(-cur_yaw), np.sin(-cur_yaw)
        err_fwd = c * dx_w - s * dy_w
        err_side = s * dx_w + c * dy_w

        act = np.zeros(12, dtype=np.float32)
        act[7] = float(np.clip(2.8 * err_fwd, -0.75, 0.75))
        act[8] = float(np.clip(2.8 * err_side, -0.75, 0.75))
        act[9] = float(np.clip(2.2 * dyaw, -0.75, 0.75))
        act[11] = -1.0  # mobile base active mode

        env.step(act)
        # Keep arm rigidly tucked at nominal pose during base driving (S0 upper-body hold)
        uenv.sim.data.qpos[arm_idxs] = arm_q0
        uenv.sim.forward()

        new_xy = C.get_base_world_pose(uenv)[0][:2].copy()
        path_len += float(np.linalg.norm(new_xy - prev_xy))
        prev_xy = new_xy
        steps = st + 1

    # Measure final physical S0 tracking residual
    end_pos, end_yaw = C.get_base_world_pose(uenv)
    res_xy_cm = float(np.hypot(target_x - end_pos[0], target_y - end_pos[1]) * 100.0)
    res_yaw_deg = float(abs(np.rad2deg(angle_wrap(target_yaw - end_yaw))))
    return res_xy_cm, res_yaw_deg, steps, path_len


def run_p1_layout(task_name, policy_name, layout_id, out_path, horizon=250):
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

    # Warm up CUDA batched projection
    warm_map = E7.OnlineSparseVoxelMapP0()
    tv_w, ov_w, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    warm_map.update(tv_w, ov_w)
    E7.select_best_pose_p0(
        uenv, init_state, base_bounds, floor_bounds, rsize,
        warm_map, cam_rel_poses, readiness_clf, init_state["init_base_pos"][:2],
    )
    C.restore_sim_state(uenv, init_state)

    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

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
            init_err_cm = float(np.hypot(f0, s0) * 100.0)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy_now = C.get_base_world_pose(uenv)[0][:2].copy()

            # 1. P1-2 Zero-Render NBV Active Scan with Early Stop
            as_map = E7.OnlineSparseVoxelMapP0()
            scan_travel, early_stopped, n_views = nbv_active_scan_early_stop(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                t_gids, o_gids, f0, s0, y0, as_map,
            )

            # 2. Vectorized P0 Zero-Render Pose Selection (<22 ms)
            cand, plan_ms, n_eval = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                as_map, cam_rel_poses, readiness_clf, robot_xy_now,
            )

            # 3. P1-3 REAL Physical S0 Closed-Loop Base Driving from S2 arrival q0 -> q* (ZERO TELEPORT!)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                tgt_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                tgt_yaw = y0_world + cand[2]
                s0_res_cm, s0_res_deg, nav_steps, nav_path_m = drive_base_closed_loop_s0(
                    env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw)
                )
            else:
                s0_res_cm, s0_res_deg, nav_steps, nav_path_m = 0.0, 0.0, 0, 0.0

            # Measure true final physical error to canonical pose AFTER S0 driving
            end_pos, end_yaw = C.get_base_world_pose(uenv)
            final_err_cm = float(np.linalg.norm(end_pos[:2] - p0_world[:2]) * 100.0)
            final_yaw_deg = float(abs(np.rad2deg(angle_wrap(end_yaw - y0_world))))

            # 4. Seamless Handoff to Frozen S1 Manipulation Policy (NO RESET, NO TELEPORT!)
            succ, manip_steps = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            rec = {
                "task": task_name,
                "policy": policy_name,
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "scan_travel_m": float(scan_travel),
                "early_stopped": int(early_stopped),
                "n_scan_views": int(n_views),
                "plan_ms": float(plan_ms),
                "s0_track_res_cm": float(s0_res_cm),
                "s0_track_res_deg": float(s0_res_deg),
                "s0_nav_steps": int(nav_steps),
                "s0_nav_path_m": float(nav_path_m),
                "final_err_cm": final_err_cm,
                "final_yaw_deg": final_yaw_deg,
                "p1_s0_success": int(succ),
                "manip_steps": int(manip_steps),
            }
            trials.append(rec)
            print(
                f"[P1-S0 {policy_name} L{layout_id} | {regime:6s} #{a_idx}] "
                f"init={init_err_cm:4.1f}cm -> S0_end={final_err_cm:4.1f}cm/{final_yaw_deg:4.1f}° "
                f"(track_res={s0_res_cm:.1f}cm, {nav_steps}st, early={int(early_stopped)}, plan={plan_ms:.1f}ms) | SR={int(succ)}",
                flush=True,
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "p1_s0_sr": float(np.mean([r["p1_s0_success"] for r in trials])),
        "mean_final_err_cm": float(np.mean([r["final_err_cm"] for r in trials])),
        "mean_s0_track_res_cm": float(np.mean([r["s0_track_res_cm"] for r in trials])),
        "early_stop_rate": float(np.mean([r["early_stopped"] for r in trials])),
        "mean_scan_travel_m": float(np.mean([r["scan_travel_m"] for r in trials])),
        "mean_plan_ms": float(np.mean([r["plan_ms"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE P1-S0 {policy_name} L{layout_id}: SR={out['p1_s0_sr']*100:.1f}%, "
        f"final_err={out['mean_final_err_cm']:.1f}cm, s0_res={out['mean_s0_track_res_cm']:.1f}cm, "
        f"early_stop={out['early_stop_rate']*100:.0f}%, scan_travel={out['mean_scan_travel_m']:.2f}m",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr_nav")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_p1_layout(a.task, a.policy, a.layout, a.out)
