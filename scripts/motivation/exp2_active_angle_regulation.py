"""
Motivation Experiment 2:
  Active Angle Regulation (Side Shift, Orbit, Wrist Peek, Active Angle-Regulated Approach)
  vs. Passive Single-View and Passive Straight-Line Approach.

All trajectories are planned natively in local robot-aisle coordinates (fwd, side, dyaw)
and evaluated across all 5 unseen RoboCasa test kitchen layouts (TEST_LAYOUTS = [1, 4, 7, 8, 9]).
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def sample_arrival_poses(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    ref_target,
    n_poses=8,
):
    """
    Sample diverse realistic post-navigation arrival poses in local (fwd, side, dyaw_deg):
    backed off 25-60 cm, laterally offset 20-55 cm, and angled off-axis.
    """
    candidates = [
        (-0.35, -0.40, 25.0),
        (-0.35, 0.40, -25.0),
        (-0.45, -0.30, 30.0),
        (-0.45, 0.30, -30.0),
        (-0.30, -0.50, 30.0),
        (-0.30, 0.50, -30.0),
        (-0.25, -0.35, 35.0),
        (-0.25, 0.35, -35.0),
        (-0.50, -0.25, 25.0),
        (-0.50, 0.25, -25.0),
        (-0.40, -0.15, 35.0),
        (-0.40, 0.15, -35.0),
        (-0.20, -0.45, 30.0),
        (-0.20, 0.45, -30.0),
        (-0.55, -0.20, 20.0),
        (-0.55, 0.20, -20.0),
        (-0.30, -0.25, -20.0),
        (-0.30, 0.25, 20.0),
        (-0.20, -0.25, 30.0),
        (-0.20, 0.25, -30.0),
        (-0.15, -0.35, 25.0),
        (-0.15, 0.35, -25.0),
    ]
    valid = []
    for fwd, side, dyaw_deg in candidates:
        C.set_base_local_delta(uenv, init_state, fwd, side, np.deg2rad(dyaw_deg))
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        tv, _, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
        cov = len(tv.keys() & ref_target) / max(1, len(ref_target))
        if cov < 0.02:
            continue
        valid.append(
            {
                "fwd": float(fwd),
                "side": float(side),
                "dyaw_deg": float(dyaw_deg),
                "init_cov": float(cov),
            }
        )
        if len(valid) >= n_poses:
            break
    C.restore_sim_state(uenv, init_state)
    return valid


def _is_local_free(uenv, init_state, base_bounds, floor_bounds, rsize, fwd, side, dyaw):
    C.set_base_local_delta(uenv, init_state, fwd, side, dyaw)
    return C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize)


def _look_at_target_dyaw(fwd, side, target_fwd=0.52):
    """
    Compute local dyaw (radians) pointing from (fwd, side) toward the target fixture
    located roughly at (+target_fwd, 0.0) in the robot's initial local frame.
    """
    df = target_fwd - fwd
    ds = 0.0 - side
    return float(np.clip(np.arctan2(ds, max(df, 0.15)), -np.deg2rad(60), np.deg2rad(60)))


def eval_local_trajectory(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    ref_target,
    ref_obstacle,
    waypoints,
):
    """
    Execute a sequence of (fwd, side, dyaw_rad, wrist_deltas_dict) waypoints,
    checking collision at every step and fusing observed 3D voxels & viewing rays.
    """
    fused_target_rays = {}
    fused_obstacles = set()
    base_travel = 0.0
    prev_xy = None
    valid_steps = 0
    blocked_steps = 0
    step_covs = []

    for fwd, side, dyaw, wrist_deltas in waypoints:
        C.set_base_local_delta(uenv, init_state, fwd, side, dyaw)
        if wrist_deltas:
            C.set_arm_wrist_delta(uenv, init_state["arm_qpos"], wrist_deltas)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            blocked_steps += 1
            step_covs.append(
                len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target))
            )
            continue

        pos, _ = C.get_base_world_pose(uenv)
        cur_xy = pos[:2].copy()
        if prev_xy is not None:
            base_travel += float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy
        valid_steps += 1

        tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
        for k, rays in tv.items():
            fused_target_rays.setdefault(k, []).extend(rays)
        fused_obstacles.update(ov)

        step_covs.append(
            len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target))
        )

    target_cov = len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target))
    obs_cov = len(fused_obstacles & ref_obstacle) / max(1, len(ref_obstacle))
    mean_par, p90_par, mv_frac = C.compute_parallax_angles_deg(
        {k: v for k, v in fused_target_rays.items() if k in ref_target}
    )

    return {
        "target_cov": float(target_cov),
        "obs_cov": float(obs_cov),
        "mean_parallax_deg": float(mean_par),
        "p90_parallax_deg": float(p90_par),
        "multi_view_vox_frac": float(mv_frac),
        "base_travel_m": float(base_travel),
        "valid_steps": int(valid_steps),
        "blocked_steps": int(blocked_steps),
        "step_covs": [float(c) for c in step_covs],
    }


def build_local_strategy_waypoints(uenv, init_state, base_bounds, floor_bounds, rsize, arrival):
    """
    Generate 4-step local trajectories for all 6 strategies starting from arrival pose.
    """
    f0 = arrival["fwd"]
    s0 = arrival["side"]
    y0 = float(np.deg2rad(arrival["dyaw_deg"]))
    side_sign = -1.0 if s0 >= 0 else 1.0  # sweep across front toward opposite flank

    # 1. Single-View (static arrival)
    wp_single = [(f0, s0, y0, None)]

    # 2. Passive Straight-Line Approach (walks straight forward along initial heading y0
    #    without active viewing-angle regulation or oracle target center!)
    wp_straight = [(f0, s0, y0, None)]
    for step_m in [0.14, 0.28, 0.42]:
        f = f0 + step_m * np.cos(y0)
        s = s0 + step_m * np.sin(y0)
        wp_straight.append((float(f), float(s), y0, None))

    # 3. Active Base Side Shift (pure lateral translation -> strong stereo parallax baseline)
    wp_side = [(f0, s0, y0, None)]
    for dlat in [0.22, 0.44, 0.66]:
        s = s0 + side_sign * dlat
        f = f0
        y = _look_at_target_dyaw(f, s)
        if not _is_local_free(uenv, init_state, base_bounds, floor_bounds, rsize, f, s, y):
            if _is_local_free(uenv, init_state, base_bounds, floor_bounds, rsize, f - 0.10, s, y):
                f = f - 0.10
        wp_side.append((float(f), float(s), y, None))

    # 4. Active Base Orbit (curved arc around target from arrival flank to opposite flank)
    wp_orbit = [(f0, s0, y0, None)]
    arc_deltas = [
        (0.28, 0.14),   # swing laterally + step in
        (0.56, 0.24),   # cross center with oblique vantage
        (0.84, 0.12),   # opposite flank -> unveils occluded side & collision boundaries
    ]
    for dlat, dfwd in arc_deltas:
        s = s0 + side_sign * dlat
        f = min(0.0, f0 + dfwd)
        y = _look_at_target_dyaw(f, s)
        if not _is_local_free(uenv, init_state, base_bounds, floor_bounds, rsize, f, s, y):
            f_alt = f0
            y = _look_at_target_dyaw(f_alt, s)
            if _is_local_free(uenv, init_state, base_bounds, floor_bounds, rsize, f_alt, s, y):
                f = f_alt
        wp_orbit.append((float(f), float(s), y, None))

    # 5. Active Wrist Peek (ZERO base travel! Sweeps arm/wrist camera while base is fixed)
    wp_wrist = [
        (f0, s0, y0, None),
        (f0, s0, y0, {0: 0.65, 1: -0.35, 3: 0.35, 5: -0.50}),
        (f0, s0, y0, {0: -0.65, 1: -0.35, 3: 0.35, 5: -0.50}),
        (f0, s0, y0, {0: 0.0, 1: -0.50, 3: 0.55, 5: -0.65}),
    ]

    # 6. Active Angle-Regulated Approach (Slide 7 & 8: Base Orbit + simultaneous Wrist Peek)
    wp_hybrid = [
        (f0, s0, y0, None),
        (wp_orbit[1][0], wp_orbit[1][1], wp_orbit[1][2], {0: 0.55, 1: -0.35, 3: 0.35, 5: -0.50}),
        (wp_orbit[2][0], wp_orbit[2][1], wp_orbit[2][2], {0: -0.55, 1: -0.35, 3: 0.35, 5: -0.50}),
        (wp_orbit[3][0], wp_orbit[3][1], wp_orbit[3][2], {0: 0.0, 1: -0.50, 3: 0.55, 5: -0.65}),
    ]

    C.restore_sim_state(uenv, init_state)
    return {
        "single_view": wp_single,
        "straight_line": wp_straight,
        "side_shift": wp_side,
        "orbit": wp_orbit,
        "wrist_peek": wp_wrist,
        "active_hybrid": wp_hybrid,
    }


def eval_deficit_driven_active(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    ref_target,
    ref_obstacle,
    arrival,
    n_steps=3,
):
    """
    Closed-loop Deficit-Driven Active Angle Regulation (PPTX Slide 7 & 8):
    Starting from arrival pose, at each step autonomously chooses the best
    collision-free primitive from {Side Shift, Orbit, Step-In, Wrist Peek}
    that maximizes new 3D target + obstacle completion (zero rendering).
    """
    f_cur = arrival["fwd"]
    s_cur = arrival["side"]
    y_cur = float(np.deg2rad(arrival["dyaw_deg"]))

    fused_target_rays = {}
    fused_obstacles = set()
    base_travel = 0.0
    step_covs = []
    chosen_primitives = []

    # Step 0: initial observation
    C.set_base_local_delta(uenv, init_state, f_cur, s_cur, y_cur)
    prev_xy = C.get_base_world_pose(uenv)[0][:2].copy()
    tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    for k, rays in tv.items():
        fused_target_rays.setdefault(k, []).extend(rays)
    fused_obstacles.update(ov)
    step_covs.append(len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target)))

    wrist_poses = [
        ("wrist_peek", {0: 0.65, 1: -0.35, 3: 0.35, 5: -0.50}),
        ("wrist_peek", {0: -0.65, 1: -0.35, 3: 0.35, 5: -0.50}),
        ("wrist_peek", {0: 0.0, 1: -0.50, 3: 0.55, 5: -0.65}),
    ]
    used_wrist = set()

    for step in range(n_steps):
        # Candidate collision-free primitives around current pose
        candidates = []
        for sgn in [-1.0, 1.0]:
            # Side Shift
            s_new = s_cur + sgn * 0.22
            y_new = _look_at_target_dyaw(f_cur, s_new)
            candidates.append(("side_shift", f_cur, s_new, y_new, None))
            # Orbit (arc inward + laterally)
            f_orb = min(0.0, f_cur + 0.14)
            s_orb = s_cur + sgn * 0.24
            y_orb = _look_at_target_dyaw(f_orb, s_orb)
            candidates.append(("orbit", f_orb, s_orb, y_orb, None))
        # Approach with angle alignment
        f_in = min(0.0, f_cur + 0.16)
        candidates.append(("approach_align", f_in, s_cur * 0.65, _look_at_target_dyaw(f_in, s_cur * 0.65), None))
        # Low-cost Wrist Peek (0 base travel!)
        for wi, (wname, wd) in enumerate(wrist_poses):
            if wi not in used_wrist:
                candidates.append((f"{wname}_{wi}", f_cur, s_cur, y_cur, wd))

        best_score = -1.0
        best_choice = None
        best_obs = None

        for pname, cf, cs, cy, wd in candidates:
            C.set_base_local_delta(uenv, init_state, cf, cs, cy)
            if wd is not None:
                C.set_arm_wrist_delta(uenv, init_state["arm_qpos"], wd)
            if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                continue
            tv_c, ov_c, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            new_t = len((tv_c.keys() & ref_target) - fused_target_rays.keys()) / max(1, len(ref_target))
            new_o = len((ov_c & ref_obstacle) - fused_obstacles) / max(1, len(ref_obstacle))
            # Weighted information gain (prioritize target completion + collision-boundary discovery)
            score = new_t + 0.5 * new_o
            if score > best_score:
                best_score = score
                best_choice = (pname, cf, cs, cy, wd)
                best_obs = (tv_c, ov_c, C.get_base_world_pose(uenv)[0][:2].copy())

        if best_choice is None:
            step_covs.append(step_covs[-1])
            continue

        pname, f_cur, s_cur, y_cur, wd = best_choice
        if pname.startswith("wrist_peek_"):
            used_wrist.add(int(pname.split("_")[-1]))
            chosen_primitives.append("wrist_peek")
        else:
            chosen_primitives.append(pname)
        tv_c, ov_c, cur_xy = best_obs
        base_travel += float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy
        for k, rays in tv_c.items():
            fused_target_rays.setdefault(k, []).extend(rays)
        fused_obstacles.update(ov_c)
        step_covs.append(len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target)))

    target_cov = len(fused_target_rays.keys() & ref_target) / max(1, len(ref_target))
    obs_cov = len(fused_obstacles & ref_obstacle) / max(1, len(ref_obstacle))
    mean_par, p90_par, mv_frac = C.compute_parallax_angles_deg(
        {k: v for k, v in fused_target_rays.items() if k in ref_target}
    )
    C.restore_sim_state(uenv, init_state)
    return {
        "target_cov": float(target_cov),
        "obs_cov": float(obs_cov),
        "mean_parallax_deg": float(mean_par),
        "p90_parallax_deg": float(p90_par),
        "multi_view_vox_frac": float(mv_frac),
        "base_travel_m": float(base_travel),
        "valid_steps": int(1 + len(chosen_primitives)),
        "blocked_steps": 0,
        "step_covs": [float(c) for c in step_covs],
        "chosen_primitives": chosen_primitives,
    }


def run_all_scenes(out_dir, layouts=None, n_poses=8, task_name="CloseSingleDoor"):
    os.makedirs(out_dir, exist_ok=True)
    if layouts is None:
        layouts = C.TEST_LAYOUTS
    config, env_meta, _, _, _ = C.load_frozen_policy(env_name=task_name, method_name="bc_xfmr", seed=1)

    all_episodes = []
    t_all = time.time()

    for layout_id in layouts:
        t0 = time.time()
        print(f"\n[Exp2][{task_name}] === Layout {layout_id} (style {layout_id}) ===", flush=True)
        env, _ = C.create_scene_env(config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta)
        uenv = env.unwrapped.env
        init_state = C.save_initial_sim_state(uenv)
        base_bounds, floor_bounds, def_pos, def_ori, rsize = C.get_env_map_and_default_robot_init_pose(
            env=uenv
        )
        t_gids, o_gids, t_pos = C.get_target_and_obstacle_geom_ids(uenv)
        ref_target, ref_obstacle = C.build_reference_3d_voxel_sets(
            uenv, init_state, base_bounds, floor_bounds, rsize, t_gids, o_gids
        )
        arrivals = sample_arrival_poses(
            uenv,
            init_state,
            base_bounds,
            floor_bounds,
            rsize,
            t_gids,
            o_gids,
            ref_target,
            n_poses=n_poses,
        )
        print(
            f"[Exp2][L{layout_id}] Ref voxels: target={len(ref_target)}, obs={len(ref_obstacle)}; "
            f"sampled {len(arrivals)} arrival poses.",
            flush=True,
        )

        for ep_idx, arr in enumerate(arrivals):
            strat_wps = build_local_strategy_waypoints(
                uenv, init_state, base_bounds, floor_bounds, rsize, arr
            )
            ep_res = {
                "layout_id": layout_id,
                "ep_idx": ep_idx,
                "arrival": arr,
                "strategies": {},
            }
            for sname, wps in strat_wps.items():
                ep_res["strategies"][sname] = eval_local_trajectory(
                    uenv,
                    init_state,
                    base_bounds,
                    floor_bounds,
                    rsize,
                    t_gids,
                    o_gids,
                    ref_target,
                    ref_obstacle,
                    wps,
                )
            ep_res["strategies"]["deficit_driven_active"] = eval_deficit_driven_active(
                uenv,
                init_state,
                base_bounds,
                floor_bounds,
                rsize,
                t_gids,
                o_gids,
                ref_target,
                ref_obstacle,
                arr,
                n_steps=3,
            )
            all_episodes.append(ep_res)
            s_str = " | ".join(
                f"{k}:{v['target_cov']*100:4.1f}%"
                for k, v in ep_res["strategies"].items()
            )
            print(f"  [L{layout_id} ep{ep_idx}] {s_str}", flush=True)

        del env
        print(f"[Exp2][L{layout_id}] Finished in {time.time()-t0:.1f}s.", flush=True)

    strat_names = [
        "single_view",
        "straight_line",
        "side_shift",
        "orbit",
        "wrist_peek",
        "active_hybrid",
        "deficit_driven_active",
    ]
    agg = {}
    for s in strat_names:
        t_covs = [e["strategies"][s]["target_cov"] for e in all_episodes]
        o_covs = [e["strategies"][s]["obs_cov"] for e in all_episodes]
        pars = [e["strategies"][s]["mean_parallax_deg"] for e in all_episodes]
        p90s = [e["strategies"][s]["p90_parallax_deg"] for e in all_episodes]
        mvs = [e["strategies"][s]["multi_view_vox_frac"] for e in all_episodes]
        dists = [e["strategies"][s]["base_travel_m"] for e in all_episodes]
        blocks = [e["strategies"][s]["blocked_steps"] for e in all_episodes]
        agg[s] = {
            "target_cov_mean": float(np.mean(t_covs)),
            "target_cov_std": float(np.std(t_covs)),
            "obs_cov_mean": float(np.mean(o_covs)),
            "obs_cov_std": float(np.std(o_covs)),
            "mean_parallax_deg": float(np.mean(pars)),
            "p90_parallax_deg": float(np.mean(p90s)),
            "multi_view_vox_frac": float(np.mean(mvs)),
            "base_travel_m_mean": float(np.mean(dists)),
            "blocked_steps_mean": float(np.mean(blocks)),
        }

    out = {
        "task_name": task_name,
        "layouts": layouts,
        "n_episodes": len(all_episodes),
        "elapsed_sec": time.time() - t_all,
        "aggregate": agg,
        "episodes": all_episodes,
    }
    fname = f"exp2_{task_name}_active_sensing.json" if task_name != "CloseSingleDoor" else "exp2_active_sensing.json"
    out_path = os.path.join(out_dir, fname)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Exp2] ALL DONE ({len(all_episodes)} episodes in {out['elapsed_sec']:.1f}s) -> {out_path}")
    for s in strat_names:
        a = agg[s]
        print(
            f"  {s:15s}: target_3D={a['target_cov_mean']*100:5.1f}% "
            f"obs_3D={a['obs_cov_mean']*100:5.1f}% "
            f"parallax={a['mean_parallax_deg']:4.1f}deg (p90={a['p90_parallax_deg']:4.1f}deg) "
            f"mv_vox={a['multi_view_vox_frac']*100:4.1f}% "
            f"base_cost={a['base_travel_m_mean']:.2f}m"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="CloseSingleDoor")
    parser.add_argument("--out_dir", type=str, default="/data/yjliu/robot/NWMM/results/motivation")
    parser.add_argument("--n_poses", type=int, default=8)
    parser.add_argument("--layout_id", type=int, default=None, help="Run a single layout in an isolated process")
    args = parser.parse_args()
    if args.layout_id is not None:
        os.makedirs(args.out_dir, exist_ok=True)
        run_all_scenes(args.out_dir, layouts=[args.layout_id], n_poses=args.n_poses, task_name=args.task)
        src_name = f"exp2_{args.task}_active_sensing.json" if args.task != "CloseSingleDoor" else "exp2_active_sensing.json"
        dst_name = f"exp2_{args.task}_layout{args.layout_id}.json" if args.task != "CloseSingleDoor" else f"exp2_layout{args.layout_id}.json"
        os.replace(os.path.join(args.out_dir, src_name), os.path.join(args.out_dir, dst_name))
    else:
        run_all_scenes(args.out_dir, n_poses=args.n_poses, task_name=args.task)
