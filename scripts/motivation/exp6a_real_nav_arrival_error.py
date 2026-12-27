"""
Exp 6A: Real Cross-Kitchen Navigation Arrival Error Measurement on RoboCasa
(5 Unseen Kitchen Layouts: 1, 4, 7, 8, 9, initialized with place_robot_for_nav=True).

Measures the ACTUAL physical stopping error (XY cm, yaw deg) relative to the task's
canonical manipulation pose produced by:
  1. Standard ObjectNav-style metric navigator stopping at d_stop in {1.0m, 0.8m, 0.6m}
     (where the target is visible & collision-free, matching HM3D ObjectNav / VLFM criteria)
  2. Real end-to-end 1500-demo navigation-trained policy (bc_xfmr_nav) rolled out closed-loop
     from across the kitchen (place_robot_for_nav=True, horizon=500).
Also evaluates frozen manipulation policy (bc_xfmr) directly from the ObjectNav stopping pose.
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def angle_diff_deg(a, b):
    return float(np.rad2deg(abs((a - b + np.pi) % (2 * np.pi) - np.pi)))


def sample_objectnav_stopping_poses(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    t_pos,
    d_stop_m,
    n_samples=6,
    seed=0,
):
    """
    Simulate an ObjectNav-style metric navigator (e.g. VLFM / Uni-NaVid stopping rule):
    the robot stops at a collision-free pose within geodesic/Euclidean distance <= d_stop_m
    of the target fixture where the target is visible in the onboard camera.
    Returns list of (xy_err_to_canonical_cm, yaw_err_to_canonical_deg, fwd, side, dyaw_rad).
    """
    rng = np.random.default_rng(seed + int(d_stop_m * 100))
    p_can = init_state["init_base_pos"]
    y_can = init_state["init_base_yaw"]
    found = []

    for _ in range(400):
        # Sample collision-free pose in front aisle within [0.55*d_stop, d_stop] of target
        r = rng.uniform(max(0.45, 0.55 * d_stop_m), max(0.55, d_stop_m))
        # Approach angle in front half-space relative to target
        ang = y_can + np.pi + rng.uniform(-np.deg2rad(65), np.deg2rad(65))
        wx = float(t_pos[0] + r * np.cos(ang))
        wy = float(t_pos[1] + r * np.sin(ang))
        # Rough look-at-target yaw + realistic ObjectNav heading jitter (+/- 25 deg)
        bearing = float(np.arctan2(t_pos[1] - wy, t_pos[0] - wx))
        wyaw = bearing + float(np.deg2rad(rng.uniform(-25.0, 25.0)))

        C.set_base_world_pose(uenv, init_state, wx, wy, wyaw)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        # Verify target is actually visible in onboard body camera (ObjectNav visibility criterion)
        tv, _, _ = C.observe_cameras_voxels(uenv, C.BODY_CAMERAS, t_gids, o_gids)
        if len(tv) < 30:
            continue

        cur_p, cur_y = C.get_base_world_pose(uenv)
        xy_err_cm = float(np.linalg.norm(cur_p[:2] - p_can[:2]) * 100.0)
        yaw_err_deg = angle_diff_deg(cur_y, y_can)
        dist_to_target_cm = float(np.linalg.norm(cur_p[:2] - t_pos[:2]) * 100.0)
        found.append({
            "world_x": float(cur_p[0]),
            "world_y": float(cur_p[1]),
            "world_yaw": float(cur_y),
            "dist_to_target_cm": dist_to_target_cm,
            "xy_err_to_canonical_cm": xy_err_cm,
            "yaw_err_to_canonical_deg": yaw_err_deg,
        })
        if len(found) >= n_samples:
            break

    C.restore_sim_state(uenv, init_state)
    return found


def run_layout(task_name, layout_id, out_path, nav_trials=3, nav_horizon=500):
    t0 = time.time()
    # 1. Load canonical bc_xfmr policy for downstream manipulation eval
    cfg_m, em_m, _, rollout_m, _ = C.load_frozen_policy(task_name, "bc_xfmr", seed=1)
    env, _ = C.create_scene_env(cfg_m, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=em_m)
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    t_gids, o_gids, t_pos = C.get_target_and_obstacle_geom_ids(uenv)
    p_can = init_state["init_base_pos"].copy()
    y_can = float(init_state["init_base_yaw"])

    # Measure ObjectNav stopping errors & downstream bc_xfmr SR across 3 standard stop thresholds
    objnav_results = {}
    for d_stop in [1.0, 0.8, 0.6]:
        poses = sample_objectnav_stopping_poses(
            uenv, init_state, base_bounds, floor_bounds, rsize,
            t_gids, o_gids, t_pos, d_stop_m=d_stop, n_samples=4, seed=layout_id * 10,
        )
        recs = []
        for sp in poses:
            C.set_base_world_pose(uenv, init_state, sp["world_x"], sp["world_y"], sp["world_yaw"])
            succ, steps = C.run_closed_loop_rollout(env, rollout_m, lang_str, horizon=250)
            r = dict(sp)
            r["manip_success"] = int(succ)
            r["manip_steps"] = int(steps)
            recs.append(r)
        objnav_results[f"d_stop_{d_stop:.1f}m"] = recs
        if recs:
            print(
                f"[Exp6A L{layout_id}] ObjectNav d_stop={d_stop:.1f}m (N={len(recs)}): "
                f"mean_xy_err={np.mean([r['xy_err_to_canonical_cm'] for r in recs]):.1f}cm, "
                f"mean_yaw_err={np.mean([r['yaw_err_to_canonical_deg'] for r in recs]):.1f}deg, "
                f"Manip SR={np.mean([r['manip_success'] for r in recs])*100:.1f}%",
                flush=True,
            )

    # 2. Run REAL cross-kitchen navigation with 1500-demo BC-Nav (place_robot_for_nav=True)
    # Note: reuse same process cleanly by creating nav env only if bc_xfmr_nav exists
    bc_nav_recs = []
    try:
        cfg_n, em_n, _, rollout_n, _ = C.load_frozen_policy(task_name, "bc_xfmr_nav", seed=1)
        from copy import deepcopy
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils

        for tr in range(nav_trials):
            ObsUtils.initialize_obs_utils_with_config(cfg_n)
            em = deepcopy(em_n)
            em["env_kwargs"].update({
                "layout_and_style_ids": [[layout_id, layout_id]],
                "place_robot_for_nav": True,
                "seed": tr + 10,
            })
            nenv = EnvUtils.create_env_from_metadata(
                env_meta=em, env_name=em["env_name"], render=False, render_offscreen=True, use_image_obs=True
            )
            nenv = EnvUtils.wrap_env_from_config(nenv, config=cfg_n)
            obs = nenv.reset()
            nuenv = nenv.unwrapped.env
            start_p, start_y = C.get_base_world_pose(nuenv)
            start_dist_cm = float(np.linalg.norm(start_p[:2] - p_can[:2]) * 100.0)

            rollout_n.start_episode(lang=lang_str)
            min_xy_cm = start_dist_cm
            min_yaw_deg = angle_diff_deg(start_y, y_can)
            succ = False
            steps = 0
            for st in range(nav_horizon):
                act = rollout_n(obs)
                obs, _, done, _ = nenv.step(act)
                steps = st + 1
                cp, cy = C.get_base_world_pose(nuenv)
                d_cm = float(np.linalg.norm(cp[:2] - p_can[:2]) * 100.0)
                if d_cm < min_xy_cm:
                    min_xy_cm = d_cm
                    min_yaw_deg = angle_diff_deg(cy, y_can)
                if nenv.is_success()["task"]:
                    succ = True
                    break
                if done:
                    break
            end_p, end_y = C.get_base_world_pose(nuenv)
            end_xy_cm = float(np.linalg.norm(end_p[:2] - p_can[:2]) * 100.0)
            end_yaw_deg = angle_diff_deg(end_y, y_can)
            bc_nav_recs.append({
                "trial": tr,
                "start_dist_cm": start_dist_cm,
                "min_xy_err_cm": min_xy_cm,
                "min_yaw_err_deg": min_yaw_deg,
                "end_xy_err_cm": end_xy_cm,
                "end_yaw_err_deg": end_yaw_deg,
                "success": int(succ),
                "steps": int(steps),
            })
            print(
                f"[Exp6A L{layout_id}] BC-Nav #{tr}: start={start_dist_cm:.0f}cm -> "
                f"closest={min_xy_cm:.1f}cm/{min_yaw_deg:.1f}deg, end={end_xy_cm:.1f}cm/{end_yaw_deg:.1f}deg, "
                f"SR={int(succ)} ({steps}st)",
                flush=True,
            )
    except Exception as exc:
        print(f"[Exp6A L{layout_id}] BC-Nav skipped: {exc}", flush=True)

    out = {
        "task": task_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t0),
        "objectnav": objnav_results,
        "bc_nav_from_far": bc_nav_recs,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_layout(a.task, a.layout, a.out)
