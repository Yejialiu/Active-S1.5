"""
Exp 13: Bidirectional S2 <-> S1.5 <-> S1 Closed-Loop 3D Coupling (Full Local Qwen2.5-VL-3B).

Directly addresses Advisor Feedback on tight coupling with BOTH S2 (upper) and S1 (lower):
  1) S2 -> S1.5: Local S2 (Qwen2.5-VL-3B) provides task semantics + 2D bounding box.
  2) S1.5 -> S2 (3D Feedback Trigger & Active Re-Grounding):
     - S1.5 projects S2's 2D box into 3D voxels V_target and checks 3D geometric sanity:
       * Is the target too close (<0.58 m, causing close-range FOV truncation / background bleed)?
       * Is the 3D cluster too sparse (<40 voxels) or depth-corrupted (spread > 0.28 m)?
     - If triggered, S1.5 sends a 3D feedback signal back to S2+S0: drives S0 back to an
       unobstructed full-FOV vantage (-0.32 m), re-queries S2 for a clean 2D box, and enforces
       3D multi-view voxel consensus (rejecting outlier S2 boxes).
  3) S1.5 -> S1 (3D-Guided S1 Action Coupling):
     - Feeds M_t = (V_target, V_obs, n_hat) directly into frozen S1 at 20 Hz (GMM 3D filter +
       3D target-surface EEF residual + normal assist).

Compares One-Way S2->S1.5->S1 (Exp 11) vs. Bidirectional S2<->S1.5<->S1 across all 5 unseen
RoboCasa kitchens, especially highlighting the hard Close-Range (Small) regime!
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
import exp8b_p1_nbv_and_real_s0_drive as E8
import exp9_zero_privilege_s2_vlm_s15_s0_e2e as E9
import exp12_3d_map_to_s1_s2_coupling as E12


def check_3d_grounding_sanity(vmap, robot_xy):
    """
    S1.5 -> S2 3D Geometric Sanity Gate:
    Returns (is_healthy: bool, reason: str, dist_m: float, spread_m: float).
    """
    pts = vmap.target_centers_world()
    if len(pts) < 40:
        return False, "sparse_3d_voxels", 9.9, 9.9
    c3 = np.median(pts, axis=0)
    dist_m = float(np.linalg.norm(c3[:2] - robot_xy))
    spread_m = float(np.percentile(np.linalg.norm(pts - c3[None, :], axis=1), 85))
    if dist_m < 0.58:
        return False, f"close_fov_bleed(d={dist_m:.2f}m)", dist_m, spread_m
    if spread_m > 0.38:
        return False, f"high_3d_spread({spread_m:.2f}m)", dist_m, spread_m
    return True, "ok", dist_m, spread_m


def run_exp13(task_name, policy_name, layout_id, out_path, vlm_port=8095, horizon=250):
    results_dir = os.path.dirname(out_path)
    prompt_phrase = E9.TASK_TO_PHRASE.get(task_name, "open cabinet door")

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
    _, _, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)
    cam_rel_poses = E4.calibrate_camera_rel_poses(uenv)
    readiness_clf = E4.train_loso_readiness_probe(results_dir, task_name, policy_name, layout_id)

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
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()

            # Step 1: Initial S2 -> S1.5 Grounding
            vmap_init = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, vlm_ms, nb1 = E9.observe_zero_privilege_voxels(
                uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
            )
            vmap_init.update(tv1, ov1)
            healthy, reason, d3d, spr3d = check_3d_grounding_sanity(vmap_init, robot_xy0)

            # Step 2: S1.5 -> S2 3D Feedback Trigger!
            feedback_triggered = 0
            vmap = E7.OnlineSparseVoxelMapP0()
            if not healthy:
                feedback_triggered = 1
                # Step back to a clean full-FOV vantage and re-query S2 (discard corrupted close-range box!)
                f_back = f0 - 0.34
                s_back = s0
                y_back = float(np.clip(np.arctan2(-s_back, max(0.55 - f_back, 0.25)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f_back, s_back, y_back)
                if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    f_back = f0 - 0.22
                    C.set_base_local_delta(uenv, init_state, f_back, s_back, y_back)
                tv_b, ov_b, ms_b, _ = E9.observe_zero_privilege_voxels(
                    uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
                )
                vlm_ms += ms_b
                if len(tv_b) >= 20:
                    vmap.update(tv_b, ov_b)
                else:
                    vmap.update(tv1, ov1)
                    vmap.update(tv_b, ov_b)
                f_ref, s_ref = f_back, s_back
            else:
                vmap.update(tv1, ov1)
                f_ref, s_ref = f0, s0

            # Multi-view parallax view from clean reference distance
            side_sign = -1.0 if s_ref >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = s_ref + side_sign * dlat
                y_new = float(np.clip(np.arctan2(-s_new, max(0.55 - f_ref, 0.25)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f_ref, s_new, y_new)
                if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    continue
                tv2, ov2, ms2, _ = E9.observe_zero_privilege_voxels(
                    uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
                )
                vlm_ms += ms2
                # 3D Consistency Gate: only fuse View 2 target voxels if median is within 0.45 m of View 1 consensus
                c_prev = vmap.estimated_target_centroid()
                if c_prev is not None and len(tv2) > 0:
                    pts2 = np.array([[k[0]*C.VOXEL_SIZE, k[1]*C.VOXEL_SIZE, k[2]*C.VOXEL_SIZE] for k in tv2.keys()])
                    c2 = np.median(pts2, axis=0)
                    if np.linalg.norm(c2[:2] - c_prev[:2]) <= 0.45:
                        vmap.update(tv2, ov2)
                    else:
                        vmap.update({}, ov2)  # Reject outlier 2D box, keep 3D obstacle geometry!
                else:
                    vmap.update(tv2, ov2)
                break

            est_c = vmap.estimated_target_centroid()
            c_err_cm = float(np.linalg.norm(est_c[:2] - true_tpos[:2]) * 100.0) if est_c is not None else 999.0

            # Step 3: S1.5 Pose Optimization + Real 20 Hz S0 Drive
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand, plan_ms, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy0
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                t_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                t_yaw = y0_world + cand[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
            end_pos, _ = C.get_base_world_pose(uenv)
            final_err_cm = float(np.linalg.norm(end_pos[:2] - p0_world[:2]) * 100.0)

            # Step 4a: Run frozen S1 blind (ablation: S2<->S1.5 only)
            sr_s2_only, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # Step 4b: Re-drive to same p* and run FULL Bidirectional S2<->S1.5<->S1 (with 3D-Guided S1!)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
            sr_bidir_full, steps_full, c_ms, _ = E12.run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=True
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "feedback_triggered": feedback_triggered,
                "sanity_reason": reason,
                "c_err_cm": c_err_cm,
                "final_err_cm": final_err_cm,
                "sr_s2_bidir_only": int(sr_s2_only),
                "sr_bidir_full": int(sr_bidir_full),
                "vlm_ms": float(vlm_ms),
                "plan_ms": float(plan_ms),
                "s1_coupling_ms": float(c_ms),
            }
            trials.append(rec)
            print(
                f"[Exp13 L{layout_id} {regime:6s} #{a_idx}] fb={feedback_triggered}({reason}) "
                f"c_err={c_err_cm:4.1f}cm err={final_err_cm:4.1f}cm | "
                f"S2<->S1.5={int(sr_s2_only)} | Full_S2<->S1.5<->S1={int(sr_bidir_full)}",
                flush=True
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_s2_bidir_only": float(np.mean([r["sr_s2_bidir_only"] for r in trials])),
        "sr_bidir_full": float(np.mean([r["sr_bidir_full"] for r in trials])),
        "mean_c_err_cm": float(np.mean([r["c_err_cm"] for r in trials])),
        "mean_final_err_cm": float(np.mean([r["final_err_cm"] for r in trials])),
        "feedback_rate": float(np.mean([r["feedback_triggered"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp13 L{layout_id}: S2<->S1.5={out['sr_s2_bidir_only']*100:.1f}% | "
        f"Full_Bidir={out['sr_bidir_full']*100:.1f}% | err={out['mean_final_err_cm']:.1f}cm | "
        f"fb_rate={out['feedback_rate']*100:.0f}%",
        flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--vlm-port", type=int, default=8095)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp13(a.task, a.policy, a.layout, a.out, vlm_port=a.vlm_port)
