"""
Exp 15C: Ideal 5 Hz RUA + S1.5 Base Alignment Upper Bound (5 Unseen RoboCasa Kitchens, N=28 + Microwave L7).
Evaluates two upper-bound conditions for S1-free RUA when mobile base alignment IS provided:
  (A) Ideal 5 Hz RUA + S1.5 (Oracle-3D S1.5 base alignment -> 20 Hz S0 drive to p* -> 5 Hz Oracle 3D OSC, NO S1)
  (B) Ideal 5 Hz RUA @ 0 cm Basin Center (exact ground-truth basin pose -> 5 Hz Oracle 3D OSC, NO S1)
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8
import exp15_s1_free_rua_comparison as E15

RESULTS_DIR = "/data/yjliu/robot/NWMM/results/motivation"
OUT_JSON = os.path.join(RESULTS_DIR, "exp15c_ideal_rua_plus_s15.json")


def eval_task_layout(task_name, layout_id, policy_name="bc_xfmr"):
    config, env_meta, _, _, _ = C.load_frozen_policy(
        env_name=task_name, method_name=policy_name, seed=1
    )
    env, _ = C.create_scene_env(
        config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta
    )
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    t_gids, o_gids, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)
    cam_rel_poses = E4.calibrate_camera_rel_poses(uenv)
    readiness_clf = E4.train_loso_readiness_probe(RESULTS_DIR, task_name, policy_name, layout_id)

    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

    # Condition (B): 0 cm exact basin center -> Ideal 5 Hz RUA OSC (1 deterministic trial per layout)
    C.restore_sim_state(uenv, init_state)
    sr_zero, st_zero, dmin_zero, fm_zero = E15.run_s1_free_rua_osc(
        env, uenv, task_name, vmap_init=None, oracle_5hz=True, t_gids=t_gids, o_gids=o_gids
    )

    trials = []
    for regime in ["small", "medium", "large"]:
        valid_arrivals = []
        for f0, s0, y0_deg in E4.get_s2_arrival_poses(regime):
            C.set_base_local_delta(uenv, init_state, f0, s0, np.deg2rad(y0_deg))
            if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                valid_arrivals.append((f0, s0, float(np.deg2rad(y0_deg))))
            if len(valid_arrivals) >= 2:
                break
        C.restore_sim_state(uenv, init_state)

        for a_idx, (f0, s0, y0) in enumerate(valid_arrivals):
            # Build S1.5 2-view 3D voxel map & optimize p*
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()
            vmap = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap.update(tv1, ov1)
            side_sign = -1.0 if s0 >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = s0 + side_sign * dlat
                y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.22)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
                if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    tv2, ov2, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                    vmap.update(tv2, ov2)
                    break

            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand, plan_ms, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize, vmap, cam_rel_poses, readiness_clf, robot_xy0
            )

            # Drive real 20 Hz S0 base to p*
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                t_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                t_yaw = y0_world + cand[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
            epos, _ = C.get_base_world_pose(uenv)
            final_err_cm = float(np.linalg.norm(epos[:2] - p0_world[:2]) * 100.0)

            # Run Ideal 5 Hz RUA (oracle_5hz=True, NO S1) from aligned p*!
            sr, st, dmin, fm = E15.run_s1_free_rua_osc(
                env, uenv, task_name, vmap_init=None, oracle_5hz=True, t_gids=t_gids, o_gids=o_gids
            )
            trials.append({
                "regime": regime,
                "arrival_idx": a_idx,
                "final_err_cm": round(final_err_cm, 2),
                "sr_ideal_rua_plus_s15": int(sr),
                "dmin_cm": round(float(dmin * 100.0), 2),
                "fail_mode": fm,
            })

    # EnvRobosuite does not expose .close(); let GC clean up
    sr_mean = float(np.mean([t["sr_ideal_rua_plus_s15"] for t in trials]))
    print(
        f"[{task_name} L{layout_id}] Ideal5Hz_RUA+S1.5 = {sr_mean*100:.1f}% ({sum(t['sr_ideal_rua_plus_s15'] for t in trials)}/{len(trials)}), "
        f"mean_final_err={np.mean([t['final_err_cm'] for t in trials]):.1f}cm, "
        f"mean_dmin={np.mean([t['dmin_cm'] for t in trials]):.1f}cm | "
        f"Ideal5Hz_RUA@0cm = {sr_zero*100:.0f}% (dmin={dmin_zero*100:.1f}cm, {fm_zero})",
        flush=True
    )
    return {
        "task": task_name,
        "layout_id": layout_id,
        "n_trials": len(trials),
        "sr_ideal_rua_plus_s15": sr_mean,
        "sr_ideal_rua_at_0cm": int(sr_zero),
        "dmin_at_0cm_cm": round(float(dmin_zero * 100.0), 2),
        "fail_at_0cm": fm_zero,
        "trials": trials,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    ap.add_argument("--layout", type=int, default=None)
    args = ap.parse_args()

    if args.task and args.layout is not None:
        r = eval_task_layout(args.task, args.layout)
        p = os.path.join(RESULTS_DIR, f"exp15c_{args.task}_L{args.layout}.json")
        with open(p, "w") as f:
            json.dump(r, f, indent=2)
        return

    t0 = time.time()
    all_res = []
    for lid in [1, 4, 7, 8, 9]:
        p = os.path.join(RESULTS_DIR, f"exp15c_CloseSingleDoor_L{lid}.json")
        all_res.append(json.load(open(p)) if os.path.exists(p) else eval_task_layout("CloseSingleDoor", lid))
    pm = os.path.join(RESULTS_DIR, "exp15c_TurnOnMicrowave_L7.json")
    micro_res = json.load(open(pm)) if os.path.exists(pm) else eval_task_layout("TurnOnMicrowave", 7)

    door_trials = [t for r in all_res for t in r["trials"]]
    pooled_sr = float(np.mean([t["sr_ideal_rua_plus_s15"] for t in door_trials]))
    pooled_0cm = float(np.mean([r["sr_ideal_rua_at_0cm"] for r in all_res]))
    fail_counts = {}
    for t in door_trials:
        fail_counts[t["fail_mode"]] = fail_counts.get(t["fail_mode"], 0) + 1

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "close_single_door_5kitchens": {
            "n_trials": len(door_trials),
            "sr_ideal_rua_plus_s15": pooled_sr,
            "sr_ideal_rua_at_0cm": pooled_0cm,
            "mean_final_err_cm": float(np.mean([t["final_err_cm"] for t in door_trials])),
            "mean_dmin_cm": float(np.mean([t["dmin_cm"] for t in door_trials])),
            "fail_breakdown": fail_counts,
            "per_layout": all_res,
        },
        "turn_on_microwave_L7": micro_res,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== SUMMARY (N={len(door_trials)}, {out['elapsed_sec']}s) ===", flush=True)
    print(f"CloseSingleDoor (5 kitchens): Ideal5Hz_RUA + S1.5 = {pooled_sr*100:.1f}%, Ideal5Hz_RUA @ 0cm = {pooled_0cm*100:.1f}%, fails={fail_counts}", flush=True)
    print(f"TurnOnMicrowave (L7):         Ideal5Hz_RUA + S1.5 = {micro_res['sr_ideal_rua_plus_s15']*100:.1f}%, Ideal5Hz_RUA @ 0cm = {micro_res['sr_ideal_rua_at_0cm']*100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
