"""
Exp 14: Pure 3D-Map-Assisted S1 (NO S1.5 Base Mobilization / ZERO Base Relocation).

Directly answers: Without moving the mobile base with S1.5, can the online 3D voxel map
M_t = (V_target, V_obs, n_hat) serve as extra 3D spatial information INSIDE frozen S1
to improve S1 manipulation accuracy?

Compares 3 methods starting from the EXACT SAME pose (NO S1.5 base driving!):
  (1) Frozen S1 Alone (Blind to 3D Map)
  (2) S1 + 3D Distribution Map (Product-of-Experts Action Steering):
      Builds a 3D affordance & obstacle-safety distribution map P_3D(x) over 3D EEF space
      from M_t, samples K=32 candidate EEF actions around S1's prediction, and weights them
      by P_3D(x_next) in <0.5 ms/step (zero retraining!).
  (3) S1 + 3D Arm Active Adaptation (3D Distribution Map + Active Normal-Aligned Arm Adaptation):
      Uses the 3D target surface & surface normal from M_t to actively adapt the 7-DoF arm's
      3D approach & contact trajectory to compensate for unseen-kitchen geometry & base offset
      WITHOUT moving the mobile base.

Evaluated across all 5 unseen RoboCasa kitchens (Layouts 1, 4, 7, 8, 9) and 4 arrival regimes:
  zero (0 cm), small (<=20 cm), medium (<=35 cm), large (<=50 cm).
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


def get_eef_world_pos(uenv):
    sid = uenv.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = sid.get("right", list(sid.values())[0])
    return uenv.sim.data.site_xpos[sid].copy()


def run_s1_with_3d_distribution_map(
    env,
    uenv,
    rollout_model,
    lang_str,
    vmap,
    mode="poe_dist",
    horizon=250,
    n_samples=32,
):
    """
    Pure 3D-Map-Assisted S1 (NO base mobilization by S1.5):
      mode == "poe_dist":
        3D Distribution Map (Product-of-Experts) action steering over S1's EEF action.
        Constructs P_3D(x) = exp(-d(x, V_target)^2 / 2*sigma^2) * exp(-penalty(d(x, V_obs)))
        and computes the PoE-weighted action at 20 Hz.
      mode == "arm_adapt":
        3D Distribution Map + Active 7-DoF Arm Adaptation: combines PoE steering with
        distance-gated 3D target-surface reaching & surface-normal contact adaptation.
    """
    obs = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)

    t_pts = vmap.target_centers_world()  # (Nt, 3)
    o_pts = np.array([
        [k[0] * C.VOXEL_SIZE, k[1] * C.VOXEL_SIZE, k[2] * C.VOXEL_SIZE]
        for k in vmap.obstacle_voxels if 0.35 <= k[2] * C.VOXEL_SIZE <= 1.85
    ], dtype=np.float64)
    if len(o_pts) > 350:
        o_pts = o_pts[::max(1, len(o_pts) // 350)]

    base0, _ = C.get_base_world_pose(uenv)
    normal_2d = vmap.estimate_target_surface_normal(base0[:2])
    c3 = vmap.estimated_target_centroid()
    rng = np.random.default_rng(42)

    step_ms = []
    min_dist = 9.9
    eef_hist = []

    for step in range(horizon):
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

            # -----------------------------------------------------------------
            # (A) 3D Spatial Distribution Map (PoE Action Steering)
            # -----------------------------------------------------------------
            # Sample K candidate EEF velocities around frozen S1's prediction act[:3]
            sigma_a = 0.28 if d_now > 0.08 else 0.12
            noise = rng.normal(0.0, sigma_a, size=(n_samples, 3))
            noise[0] = 0.0  # always include S1's exact nominal action
            cand_a = np.clip(act[:3][None, :] + noise, -1.0, 1.0)  # (K, 3)

            # Predict 1-step 3D EEF position in world frame (~0.022 m per unit action)
            dx_b, dy_b, dz_b = cand_a[:, 0] * 0.022, cand_a[:, 1] * 0.022, cand_a[:, 2] * 0.022
            dx_w = cy * dx_b - sy * dy_b
            dy_w = sy * dx_b + cy * dy_b
            next_eef = eef_w[None, :] + np.stack([dx_w, dy_w, dz_b], axis=-1)  # (K, 3)

            # Evaluate 3D Distribution Map log P_3D(next_eef):
            # 1) Target affordance potential (distance to nearest 3D target voxel v_star)
            d_next = np.linalg.norm(next_eef - v_star[None, :], axis=1)
            # Prior from S1 policy: Gaussian centered on act[:3]
            log_p_s1 = -0.5 * np.sum((cand_a - act[:3][None, :]) ** 2, axis=1) / (sigma_a ** 2)
            # 3D Affordance Distribution term (stronger during approach, gently decays in contact)
            beta_t = 90.0 if d_now > 0.09 else 25.0
            log_p_target = -beta_t * (d_next - d_now)

            # 2) 3D Obstacle Safety Distribution term from V_obs
            log_p_obs = np.zeros(n_samples, dtype=np.float64)
            if len(o_pts) > 0:
                # Vectorized min distance to obstacle voxels
                od = np.min(np.linalg.norm(next_eef[:, None, :] - o_pts[None, :, :], axis=2), axis=1)
                log_p_obs = np.where(od < 0.045, -12.0 * (0.045 - od) / 0.045, 0.0)

            # Product-of-Experts posterior weights
            log_w = log_p_s1 + log_p_target + log_p_obs
            log_w -= np.max(log_w)
            w = np.exp(log_w)
            w /= (np.sum(w) + 1e-12)
            act[:3] = np.clip(np.sum(w[:, None] * cand_a, axis=0), -1.0, 1.0)

            # -----------------------------------------------------------------
            # (B) Arm Active Adaptation (3D Target-Surface & Normal Adaptation)
            # -----------------------------------------------------------------
            if mode == "arm_adapt":
                # 1) Smooth 3D target-surface reach adaptation when base is slightly offset
                if d_now > 0.07:
                    vec_w = v_star - eef_w
                    gx_b = cy * vec_w[0] + sy * vec_w[1]
                    gy_b = -sy * vec_w[0] + cy * vec_w[1]
                    gz_b = vec_w[2]
                    gate = float(np.clip((d_now - 0.07) / 0.16, 0.0, 1.0))
                    adapt = np.clip(0.95 * np.array([gx_b, gy_b, gz_b]), -0.32, 0.32) * gate
                    act[:3] = np.clip(act[:3] + adapt, -1.0, 1.0)

                # 2) If arm reaches door surface but stalls due to base offset angle,
                #    adapt EEF gently along 3D surface normal -n_hat
                if step >= 50 and d_now < 0.12 and normal_2d is not None:
                    disp = float(np.linalg.norm(eef_w - eef_hist[-20]))
                    if disp < 0.022:
                        push_w = -normal_2d * 0.28
                        px_b = cy * push_w[0] + sy * push_w[1]
                        py_b = -sy * push_w[0] + cy * push_w[1]
                        pz_b = np.clip((c3[2] - eef_w[2]) * 1.2, -0.15, 0.15) if c3 is not None else 0.0
                        act[0] = float(np.clip(act[0] + px_b, -1.0, 1.0))
                        act[1] = float(np.clip(act[1] + py_b, -1.0, 1.0))
                        act[2] = float(np.clip(act[2] + pz_b, -1.0, 1.0))

        step_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, _, done, _ = env.step(act)
        if env.is_success()["task"]:
            return True, step + 1, float(np.mean(step_ms)), float(min_dist)
        if done:
            break

    return False, horizon, float(np.mean(step_ms)), float(min_dist)


def run_exp14(task_name, policy_name, layout_id, out_path, horizon=250):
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

    trials = []
    t_start = time.time()

    # Include zero_err (0 cm), small (<=20 cm), medium (<=35 cm), large (<=50 cm)
    regime_specs = [("zero", [(0.0, 0.0, 0.0)])]
    for reg in ["small", "medium", "large"]:
        arrivals = E4.get_s2_arrival_poses(reg)
        valid = []
        for f0, s0, y0_deg in arrivals:
            C.set_base_local_delta(uenv, init_state, f0, s0, np.deg2rad(y0_deg))
            if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                valid.append((f0, s0, float(np.deg2rad(y0_deg))))
            if len(valid) >= 2:
                break
        regime_specs.append((reg, valid))
    C.restore_sim_state(uenv, init_state)

    for regime, poses in regime_specs:
        for a_idx, (f0, s0, y0) in enumerate(poses):
            init_err_cm = float(np.hypot(f0, s0) * 100.0)

            # Build 3D voxel map M_t from current arrival pose (NO base relocation!)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            vmap = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap.update(tv1, ov1)

            # (1) Frozen S1 Alone (No 3D Map)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_s1, st_s1 = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # (2) S1 + 3D Distribution Map (PoE Action Steering, NO base move)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_poe, st_poe, ms_poe, d_poe = run_s1_with_3d_distribution_map(
                env, uenv, rollout_model, lang_str, vmap, mode="poe_dist", horizon=horizon
            )

            # (3) S1 + 3D Arm Active Adaptation (NO base move)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_arm, st_arm, ms_arm, d_arm = run_s1_with_3d_distribution_map(
                env, uenv, rollout_model, lang_str, vmap, mode="arm_adapt", horizon=horizon
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "sr_s1_alone": int(sr_s1),
                "sr_3d_dist_map": int(sr_poe),
                "sr_3d_arm_adapt": int(sr_arm),
                "ms_poe": float(ms_poe),
                "ms_arm": float(ms_arm),
                "min_dist_poe_cm": float(d_poe * 100.0),
                "min_dist_arm_cm": float(d_arm * 100.0),
            }
            trials.append(rec)
            print(
                f"[Exp14 L{layout_id} {regime:6s} #{a_idx} err={init_err_cm:4.1f}cm] "
                f"S1_Alone={int(sr_s1)} | +3D_DistMap={int(sr_poe)} ({ms_poe:.2f}ms) | "
                f"+3D_ArmAdapt={int(sr_arm)} ({ms_arm:.2f}ms, dmin={d_arm*100:.1f}cm)",
                flush=True
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_s1_alone": float(np.mean([r["sr_s1_alone"] for r in trials])),
        "sr_3d_dist_map": float(np.mean([r["sr_3d_dist_map"] for r in trials])),
        "sr_3d_arm_adapt": float(np.mean([r["sr_3d_arm_adapt"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp14 L{layout_id}: S1_Alone={out['sr_s1_alone']*100:.1f}% | "
        f"+3D_DistMap={out['sr_3d_dist_map']*100:.1f}% | +3D_ArmAdapt={out['sr_3d_arm_adapt']*100:.1f}%",
        flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp14(a.task, a.policy, a.layout, a.out)
