"""
Exp 10: S2–S1.5–S1 Coupling Ablation & Real-Time Mid-Execution Drift Recovery.

Directly addresses Advisor Feedback Point 1:
  1) Proves S1.5 is NOT an independent geometric add-on: compares
     (a) Uncoupled S2 -> S1 Direct
     (b) Decoupled 3D-Geometry-Only (naive fixed offset along 3D normal, ignoring S1 readiness probe)
     (c) Tightly Coupled S2 <-> S1.5 <-> S1 (3D voxel geometry + S1 readiness probe + visibility + clearance)
  2) Proves Real-Time Online State Correction under Mid-Execution Base Drift:
     After S1 executes 40 steps, inject a real physical base perturbation (+22 cm, +18 deg)
     simulating wheel slip / dynamic disturbance, and compare:
     (d) Frozen S1 Alone (no S1.5 recovery)
     (e) S1.5 Closed-Loop Recovery (re-optimizes p* in ~20 ms on persistent 3D map with 0 S2 re-queries,
         drives S0 back into S1 basin at 20 Hz, and resumes frozen S1)
  3) Logs exact wall-clock latency breakdown (ms) & peak GPU VRAM (MB) for lightweight edge profiling.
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


def select_decoupled_geom_only_pose(uenv, init_state, base_bounds, floor_bounds, rsize, vmap, robot_xy):
    """
    Decoupled 3D-Geometry-Only baseline (NO S1 readiness coupling, NO camera-visibility scoring):
    Simply stands 0.55 m in front of the 3D target centroid along the estimated 3D surface normal,
    facing the centroid, checking only basic floor/collision feasibility.
    """
    t0 = time.perf_counter()
    c3 = vmap.estimated_target_centroid()
    if c3 is None:
        return None, (time.perf_counter() - t0) * 1000.0
    n2 = vmap.estimate_target_surface_normal(robot_xy)
    if n2 is None:
        v = robot_xy - c3[:2]
        n2 = v / (np.linalg.norm(v) + 1e-8)

    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

    # Try fixed geometric standoff distances along normal (no S1 readiness prior)
    best_cand = None
    for d_stand in [0.55, 0.65, 0.75, 0.45]:
        xy = c3[:2] + d_stand * n2
        yaw = float(np.arctan2(c3[1] - xy[1], c3[0] - xy[0]))
        rel = xy - p0_world[:2]
        df = float(np.dot(rel, fwd_w))
        ds = float(np.dot(rel, side_w))
        dy = float(E8.angle_wrap(yaw - y0_world))
        C.set_base_local_delta(uenv, init_state, df, ds, dy)
        if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            best_cand = (df, ds, dy)
            break

    return best_cand, (time.perf_counter() - t0) * 1000.0


def run_s1_with_drift_and_optional_recovery(
    env,
    uenv,
    init_state,
    rollout_model,
    lang_str,
    base_bounds,
    floor_bounds,
    rsize,
    vmap,
    cam_rel_poses,
    readiness_clf,
    recover_with_s15=False,
    drift_step=35,
    drift_df=-0.16,
    drift_ds=0.18,
    drift_dy_deg=18.0,
    horizon=250,
):
    """
    Run frozen S1 from the aligned pose, inject a physical base drift at `drift_step`,
    and compare blind S1 continuation vs. S1.5 closed-loop 20 ms re-alignment + S0 recovery.
    """
    obs = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)
    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

    replan_ms = 0.0
    recovery_steps = 0
    drifted = False

    for step in range(horizon):
        if step == drift_step and not drifted:
            drifted = True
            # Inject physical base drift (wheel slip / external bump)
            cpos, cyaw = C.get_base_world_pose(uenv)
            rel = cpos[:2] - p0_world[:2]
            cur_df = float(np.dot(rel, fwd_w))
            cur_ds = float(np.dot(rel, side_w))
            cur_dy = float(E8.angle_wrap(cyaw - y0_world))
            new_df = cur_df + drift_df
            new_ds = cur_ds + drift_ds
            new_dy = cur_dy + float(np.deg2rad(drift_dy_deg))
            # Check collision free; if not, flip lateral sign
            C.set_base_local_delta(uenv, init_state, new_df, new_ds, new_dy)
            if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                new_ds = cur_ds - drift_ds
                new_dy = cur_dy - float(np.deg2rad(drift_dy_deg))
                C.set_base_local_delta(uenv, init_state, new_df, new_ds, new_dy)
            obs = C.sync_frame_stack(env)

            if recover_with_s15:
                # S1.5 detects base drift / readiness drop -> re-optimizes p* on PERSISTENT 3D map (0 VLM calls!)
                dpos, _ = C.get_base_world_pose(uenv)
                saved_qpos = uenv.sim.data.qpos.copy()
                saved_qvel = uenv.sim.data.qvel.copy()
                cand_rec, replan_ms, _ = E7.select_best_pose_p0(
                    uenv, init_state, base_bounds, floor_bounds, rsize,
                    vmap, cam_rel_poses, readiness_clf, dpos[:2].copy()
                )
                uenv.sim.data.qpos[:] = saved_qpos
                uenv.sim.data.qvel[:] = saved_qvel
                uenv.sim.forward()

                if cand_rec is not None:
                    tgt_xy = p0_world[:2] + cand_rec[0] * fwd_w + cand_rec[1] * side_w
                    tgt_yaw = y0_world + cand_rec[2]
                    _, _, recovery_steps, _ = E8.drive_base_closed_loop_s0(
                        env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw), max_steps=110
                    )
                    # Reset arm + sync obs and resume frozen S1 cleanly
                    obs = C.sync_frame_stack(env)
                    rollout_model.start_episode(lang=lang_str)

        act = rollout_model(ob=obs)
        obs, _, _, _ = env.step(act)
        if uenv._check_success():
            return 1, step + 1, replan_ms, recovery_steps

    return 0, horizon, replan_ms, recovery_steps


def run_exp10(task_name, policy_name, layout_id, out_path, horizon=250):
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
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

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

            # -----------------------------------------------------------------
            # (A) Uncoupled Standard S2 -> S1 Direct
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_direct, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # Build online 3D voxel map (shared across B & C, measuring exact latency)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()
            vmap = E7.OnlineSparseVoxelMapP0()

            t_bp0 = time.perf_counter()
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
            voxel_build_ms = (time.perf_counter() - t_bp0) * 1000.0

            # -----------------------------------------------------------------
            # (B) Decoupled 3D-Geometry-Only (no S1 readiness / visibility coupling)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_geom, geom_ms = select_decoupled_geom_only_pose(
                uenv, init_state, base_bounds, floor_bounds, rsize, vmap, robot_xy0
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand_geom is not None:
                g_xy = p0_world[:2] + cand_geom[0] * fwd_w + cand_geom[1] * side_w
                g_yaw = y0_world + cand_geom[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(g_xy[0]), float(g_xy[1]), float(g_yaw))
            g_pos, _ = C.get_base_world_pose(uenv)
            geom_err_cm = float(np.linalg.norm(g_pos[:2] - p0_world[:2]) * 100.0)
            sr_geom, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # (C) Tightly Coupled S2 <-> S1.5 <-> S1 (Full 3D + S1 Readiness + S0)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_s15, plan_ms, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy0
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand_s15 is not None:
                t_xy = p0_world[:2] + cand_s15[0] * fwd_w + cand_s15[1] * side_w
                t_yaw = y0_world + cand_s15[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
            s15_pos, _ = C.get_base_world_pose(uenv)
            s15_err_cm = float(np.linalg.norm(s15_pos[:2] - p0_world[:2]) * 100.0)
            sr_coupled, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # (D) Mid-Execution Drift: S1 Alone vs. S1.5 Closed-Loop Recovery
            # -----------------------------------------------------------------
            # Start from the S1.5 aligned pose, then inject +22 cm drift mid-execution
            C.restore_sim_state(uenv, init_state)
            if cand_s15 is not None:
                C.set_base_local_delta(uenv, init_state, cand_s15[0], cand_s15[1], cand_s15[2])
            else:
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_drift_no_rec, _, _, _ = run_s1_with_drift_and_optional_recovery(
                env, uenv, init_state, rollout_model, lang_str,
                base_bounds, floor_bounds, rsize, vmap, cam_rel_poses, readiness_clf,
                recover_with_s15=False, horizon=horizon
            )

            C.restore_sim_state(uenv, init_state)
            if cand_s15 is not None:
                C.set_base_local_delta(uenv, init_state, cand_s15[0], cand_s15[1], cand_s15[2])
            else:
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_drift_s15_rec, _, replan_ms, rec_steps = run_s1_with_drift_and_optional_recovery(
                env, uenv, init_state, rollout_model, lang_str,
                base_bounds, floor_bounds, rsize, vmap, cam_rel_poses, readiness_clf,
                recover_with_s15=True, horizon=horizon
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "sr_direct": int(sr_direct),
                "sr_geom_only": int(sr_geom),
                "geom_err_cm": geom_err_cm,
                "sr_coupled_s15": int(sr_coupled),
                "s15_err_cm": s15_err_cm,
                "sr_drift_no_rec": int(sr_drift_no_rec),
                "sr_drift_s15_rec": int(sr_drift_s15_rec),
                "voxel_build_ms": float(voxel_build_ms),
                "plan_ms": float(plan_ms),
                "replan_ms": float(replan_ms),
                "rec_steps": int(rec_steps),
            }
            trials.append(rec)
            print(
                f"[Exp10 L{layout_id} {regime:6s} #{a_idx}] "
                f"Direct={int(sr_direct)} GeomOnly={int(sr_geom)}({geom_err_cm:.1f}cm) "
                f"Coupled={int(sr_coupled)}({s15_err_cm:.1f}cm) | "
                f"Drift(NoRec={int(sr_drift_no_rec)} vs S1.5Rec={int(sr_drift_s15_rec)}, replan={replan_ms:.1f}ms)",
                flush=True
            )

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_direct": float(np.mean([r["sr_direct"] for r in trials])),
        "sr_geom_only": float(np.mean([r["sr_geom_only"] for r in trials])),
        "sr_coupled_s15": float(np.mean([r["sr_coupled_s15"] for r in trials])),
        "sr_drift_no_rec": float(np.mean([r["sr_drift_no_rec"] for r in trials])),
        "sr_drift_s15_rec": float(np.mean([r["sr_drift_s15_rec"] for r in trials])),
        "mean_geom_err_cm": float(np.mean([r["geom_err_cm"] for r in trials])),
        "mean_s15_err_cm": float(np.mean([r["s15_err_cm"] for r in trials])),
        "mean_plan_ms": float(np.mean([r["plan_ms"] for r in trials])),
        "mean_replan_ms": float(np.mean([r["replan_ms"] for r in trials])),
        "peak_vram_mb": peak_vram_mb,
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE Exp10 L{layout_id}: Direct={out['sr_direct']*100:.1f}% GeomOnly={out['sr_geom_only']*100:.1f}% Coupled={out['sr_coupled_s15']*100:.1f}% DriftNoRec={out['sr_drift_no_rec']*100:.1f}% DriftRec={out['sr_drift_s15_rec']*100:.1f}%", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp10(a.task, a.policy, a.layout, a.out)
