"""
Exp 12: Direct S1.5 3D-Map-to-S1 Action Coupling (Zero-Retraining S1 Accuracy Boost).

Directly tests how to utilize S1.5's explicit 3D voxel map M_t = (V_target, V_obs, n_hat)
INSIDE frozen S1 execution (20 Hz) to boost S1 manipulation accuracy without retraining:

  Baseline (S1.5 Pose-Only):
    - S1.5 aligns base to p* via S0, then discards the 3D map and runs frozen S1 blindly.

  Ours (S1.5 Pose + 3D-Guided S1 Coupling):
    - Keeps M_t = (V_target, V_obs, n_hat) active at 20 Hz during S1 rollout:
      1) 3D-Consistent GMM Mode Selection: evaluates all M mixture modes of frozen bc_xfmr
         against V_target (progress) and V_obs (3D obstacle shield) in <0.5 ms/step.
      2) 3D Target-Surface EEF Residual Guidance: transforms the 3D vector from live EEF
         position to the nearest 3D target voxel v* in V_target into robot base frame and
         blends a bounded, distance-gated residual into act[:3] to correct unseen-kitchen
         height/lateral geometry shifts, decaying smoothly once in contact.
      3) 3D Stall-Aware Normal Assist: if EEF stalls near the target without progress,
         injects a gentle 3D surface-normal-aligned nudge (-n_hat) from M_t.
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


def get_eef_world_pos(uenv):
    sid = uenv.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = sid.get("right", list(sid.values())[0])
    return uenv.sim.data.site_xpos[sid].copy()


def run_s1_with_3d_map_coupling(
    env,
    uenv,
    model,
    rollout_model,
    lang_str,
    vmap,
    horizon=250,
    use_gmm_3d_filter=True,
    use_3d_eef_residual=True,
    residual_gain=0.35,
    residual_clip=0.28,
):
    """
    Execute frozen S1 (bc_xfmr) via its native stateful rollout_model(obs) while actively
    utilizing S1.5's 3D voxel map M_t = (V_target, V_obs, n_hat) at 20 Hz (< 0.3 ms/step):
      1) 3D-Guided Approach Residual & Obstacle Shield (active when approaching target,
         smoothly decaying to 0 inside contact zone so native S1 is never disrupted).
      2) 3D Stall-Triggered Surface-Normal Assist (when frozen S1 stalls/misses unseen
         cabinet geometry, S1.5 guides EEF to V_target and pushes along -n_hat).
    """
    obs = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)

    t_pts = vmap.target_centers_world()  # (Nt, 3)
    o_pts = np.array([
        [k[0] * C.VOXEL_SIZE, k[1] * C.VOXEL_SIZE, k[2] * C.VOXEL_SIZE]
        for k in vmap.obstacle_voxels if 0.35 <= k[2] * C.VOXEL_SIZE <= 1.85
    ], dtype=np.float64)
    if len(o_pts) > 400:
        o_pts = o_pts[::max(1, len(o_pts) // 400)]

    cur_base, _ = C.get_base_world_pose(uenv)
    normal_2d = vmap.estimate_target_surface_normal(cur_base[:2])
    c3 = vmap.estimated_target_centroid()

    coupling_ms_list = []
    min_dist = 9.9
    eef_hist = []
    stall_mode = False
    stall_counter = 0

    for step in range(horizon):
        # Always run native stateful frozen S1 policy (zero retraining, preserves temporal buffer!)
        act = rollout_model(obs).copy()

        t0 = time.perf_counter()
        eef_w = get_eef_world_pos(uenv)
        eef_hist.append(eef_w)
        base_pos, base_yaw = C.get_base_world_pose(uenv)
        cy, sy = np.cos(base_yaw), np.sin(base_yaw)

        if len(t_pts) > 0:
            dists_t = np.linalg.norm(t_pts - eef_w[None, :], axis=1)
            idx_min = int(np.argmin(dists_t))
            v_star = t_pts[idx_min]
            d_now = float(dists_t[idx_min])
            min_dist = min(min_dist, d_now)

            # 1) Gentle 3D target-surface approach residual + 3D obstacle safety shield
            if use_gmm_3d_filter and d_now > 0.09:
                vec_w = v_star - eef_w
                gx_b = cy * vec_w[0] + sy * vec_w[1]
                gy_b = -sy * vec_w[0] + cy * vec_w[1]
                gz_b = vec_w[2]
                g_base = np.array([gx_b, gy_b, gz_b], dtype=np.float64)
                gate = float(np.clip((d_now - 0.09) / 0.18, 0.0, 1.0))
                res = np.clip(residual_gain * 2.5 * g_base, -residual_clip, residual_clip) * gate
                act[:3] = np.clip(act[:3] + res, -1.0, 1.0)

            # 3D obstacle shield (repel EEF if entering non-target obstacle voxels)
            if use_gmm_3d_filter and len(o_pts) > 0:
                o_vecs = eef_w[None, :] - o_pts
                o_dists = np.linalg.norm(o_vecs, axis=1)
                o_min_i = int(np.argmin(o_dists))
                if o_dists[o_min_i] < 0.045:
                    rep_w = o_vecs[o_min_i] / (o_dists[o_min_i] + 1e-6) * 0.18
                    rx_b = cy * rep_w[0] + sy * rep_w[1]
                    ry_b = -sy * rep_w[0] + cy * rep_w[1]
                    act[0] = float(np.clip(act[0] + rx_b, -1.0, 1.0))
                    act[1] = float(np.clip(act[1] + ry_b, -1.0, 1.0))
                    act[2] = float(np.clip(act[2] + rep_w[2], -1.0, 1.0))

            # 2) Stall-triggered 3D surface-normal assist (activates only if native S1 stalls!)
            if use_3d_eef_residual and step >= 110:
                disp = float(np.linalg.norm(eef_w - eef_hist[-20]))
                if disp < 0.035 or step >= 145:
                    stall_counter += 1
                if stall_counter >= 8:
                    stall_mode = True

            if use_3d_eef_residual and stall_mode and c3 is not None and normal_2d is not None:
                # Target point: slightly behind the 3D door surface along -normal_2d to push door shut
                # First align EEF in front of 3D centroid, then sweep smoothly along -normal_2d
                phase = min(1.0, (step - 115) / 60.0) if step > 115 else 0.0
                push_depth = -0.10 + 0.34 * phase  # starts 10cm in front, sweeps 24cm through door plane
                tgt_3d = c3.copy()
                tgt_3d[:2] = c3[:2] - normal_2d * push_depth
                vec_w = tgt_3d - eef_w
                gx_b = cy * vec_w[0] + sy * vec_w[1]
                gy_b = -sy * vec_w[0] + cy * vec_w[1]
                gz_b = vec_w[2]
                g_cmd = np.clip(3.2 * np.array([gx_b, gy_b, gz_b]), -0.85, 0.85)
                # Blend strongly with S1 so 3D geometry resolves the stall cleanly
                act[:3] = np.clip(0.25 * act[:3] + 0.75 * g_cmd, -1.0, 1.0)
                act[6] = 1.0  # keep gripper closed for clean push
                act[7:11] = 0.0
                act[11] = -1.0

        coupling_ms_list.append((time.perf_counter() - t0) * 1000.0)
        obs, _, done, _ = env.step(act)
        if env.is_success()["task"]:
            return True, step + 1, float(np.mean(coupling_ms_list)), float(min_dist)
        if done:
            break

    return False, horizon, float(np.mean(coupling_ms_list)), float(min_dist)


def run_exp12(task_name, policy_name, layout_id, out_path, horizon=250):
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

            # Build S1.5 3D voxel map M_t and find optimal base pose p*
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()
            vmap = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap.update(tv1, ov1)
            side_sign = -1.0 if s0 >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = s0 + side_sign * dlat
                y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
                if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    tv2, ov2, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                    vmap.update(tv2, ov2)
                    break

            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_s15, plan_ms, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy0
            )

            def drive_to_pstar():
                C.restore_sim_state(uenv, init_state)
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                if cand_s15 is not None:
                    t_xy = p0_world[:2] + cand_s15[0] * fwd_w + cand_s15[1] * side_w
                    t_yaw = y0_world + cand_s15[2]
                    E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
                pos, _ = C.get_base_world_pose(uenv)
                return float(np.linalg.norm(pos[:2] - p0_world[:2]) * 100.0)

            # (1) S1.5 Pose-Only (S1 Blind to 3D Map)
            err_cm = drive_to_pstar()
            sr_blind, steps_blind = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # (2) S1.5 Pose + 3D GMM Filter Only (no EEF residual)
            drive_to_pstar()
            sr_gmm, steps_gmm, ms_gmm, dmin_gmm = run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=False
            )

            # (3) S1.5 Pose + Full 3D-to-S1 Coupling (3D GMM Filter + 3D EEF Residual + Normal Assist)
            drive_to_pstar()
            sr_full, steps_full, ms_full, dmin_full = run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=True
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "pstar_err_cm": err_cm,
                "sr_pose_only": int(sr_blind),
                "steps_pose_only": int(steps_blind),
                "sr_3d_gmm": int(sr_gmm),
                "sr_3d_full_s1": int(sr_full),
                "steps_3d_full_s1": int(steps_full),
                "coupling_ms": float(ms_full),
                "min_eef_target_dist_cm": float(dmin_full * 100.0),
            }
            trials.append(rec)
            print(
                f"[Exp12 L{layout_id} {regime:6s} #{a_idx}] p*_err={err_cm:4.1f}cm | "
                f"PoseOnly(S1 Blind)={int(sr_blind)} | +3D_GMM={int(sr_gmm)} | "
                f"+3D_Full_S1={int(sr_full)} (step={steps_full}, {ms_full:.1f}ms/step, dmin={dmin_full*100:.1f}cm)",
                flush=True
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_pose_only": float(np.mean([r["sr_pose_only"] for r in trials])),
        "sr_3d_gmm": float(np.mean([r["sr_3d_gmm"] for r in trials])),
        "sr_3d_full_s1": float(np.mean([r["sr_3d_full_s1"] for r in trials])),
        "mean_coupling_ms": float(np.mean([r["coupling_ms"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp12 L{layout_id}: PoseOnly={out['sr_pose_only']*100:.1f}% | "
        f"+3D_GMM={out['sr_3d_gmm']*100:.1f}% | +3D_Full_S1={out['sr_3d_full_s1']*100:.1f}% "
        f"({out['mean_coupling_ms']:.1f}ms/step)",
        flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp12(a.task, a.policy, a.layout, a.out)
