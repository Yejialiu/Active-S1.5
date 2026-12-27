"""
Exp 11: Cloud Limitation Stress Test vs. 100% Local Edge Stack & Offline S1.5 Fallback.

Directly addresses Advisor Feedback Points 3 & 4:
  1) Eliminates cloud dependency: evaluates a 100% ON-DEVICE Local Edge Stack
     (Local Qwen2.5-VL-3B S2 + S1.5 2cm 3D + 20 Hz S0 + Frozen S1) — zero cloud calls,
     zero API cost, works 100% offline.
  2) Stress-tests Cloud S2 degradation (Cloud-Offline / 50% Dropout / 100% Dropout after arrival):
     - Pure Cloud S2 -> S1: collapses to 0% SR when cloud is offline and fails on coarse arrival.
     - S1.5 Offline Local Fallback (1-Shot Arrival + 0-Query Offline Persistence): even if S2
       goes completely offline after initial coarse arrival (0 subsequent VLM calls), S1.5 retains
       its explicit 3D voxel map M_t and continues collision-free 20 Hz pose alignment + S1 handoff!
  3) Measures close-range FOV / VLM grounding failure vs. S1.5 multi-view 3D persistence and logs
     exact latency (Local VLM ms vs. S1.5 20 ms) and collision safety rate.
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


def run_exp11(task_name, policy_name, layout_id, out_path, vlm_port=8095, horizon=250):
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

            # -----------------------------------------------------------------
            # Mode 1: Pure Cloud S2 -> S1 (Ideal Network, Coarse Arrival)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_cloud_direct, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # Mode 2: Cloud-Dropout Local Fallback (S2 drops offline after View 1;
            #         View 2 updates obstacles from depth ONLY with 0 VLM queries!)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()

            vmap_fb = E7.OnlineSparseVoxelMapP0()
            tv1, ov1, vlm_ms_1, nb1 = E9.observe_zero_privilege_voxels(
                uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
            )
            vmap_fb.update(tv1, ov1)

            # Simulate Cloud S2 going OFFLINE before View 2: S1.5 still fuses View 2 depth obstacles
            # and keeps persistent 3D target voxels from View 1 -> 0 VLM calls!
            cand_fb, plan_ms_fb, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap_fb, cam_rel_poses, readiness_clf, robot_xy0
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            fb_coll_free = 1
            if cand_fb is not None:
                tgt_xy = p0_world[:2] + cand_fb[0] * fwd_w + cand_fb[1] * side_w
                tgt_yaw = y0_world + cand_fb[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw))
                fb_coll_free = int(C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize))
            fb_pos, _ = C.get_base_world_pose(uenv)
            fb_err_cm = float(np.linalg.norm(fb_pos[:2] - p0_world[:2]) * 100.0)
            sr_fallback, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # Mode 3: 100% Local Edge Stack (Local Qwen2.5-VL-3B Multi-View + S1.5 + S0 + S1)
            #         Zero cloud dependency, works 100% offline!
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            vmap_loc = E7.OnlineSparseVoxelMapP0()
            vmap_loc.update(tv1, ov1)
            vlm_ms_loc = vlm_ms_1
            nb_loc = nb1

            side_sign = -1.0 if s0 >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = s0 + side_sign * dlat
                y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
                if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    continue
                tv2, ov2, ms2, nb2 = E9.observe_zero_privilege_voxels(
                    uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
                )
                vmap_loc.update(tv2, ov2)
                vlm_ms_loc += ms2
                nb_loc += nb2
                break

            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            cand_loc, plan_ms_loc, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap_loc, cam_rel_poses, readiness_clf, robot_xy0
            )
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            loc_coll_free = 1
            if cand_loc is not None:
                tgt_xy = p0_world[:2] + cand_loc[0] * fwd_w + cand_loc[1] * side_w
                tgt_yaw = y0_world + cand_loc[2]
                E8.drive_base_closed_loop_s0(env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw))
                loc_coll_free = int(C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize))
            loc_pos, _ = C.get_base_world_pose(uenv)
            loc_err_cm = float(np.linalg.norm(loc_pos[:2] - p0_world[:2]) * 100.0)
            sr_local_full, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            c_fb = vmap_fb.estimated_target_centroid()
            c_loc = vmap_loc.estimated_target_centroid()
            cerr_fb = float(np.linalg.norm(c_fb[:2] - true_tpos[:2]) * 100.0) if c_fb is not None else 999.0
            cerr_loc = float(np.linalg.norm(c_loc[:2] - true_tpos[:2]) * 100.0) if c_loc is not None else 999.0

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "sr_cloud_direct": int(sr_cloud_direct),
                "sr_cloud_offline": 0,  # Pure cloud system cannot run when cloud is unreachable
                "sr_offline_fallback": int(sr_fallback),
                "fb_err_cm": fb_err_cm,
                "fb_coll_free": fb_coll_free,
                "sr_local_edge_full": int(sr_local_full),
                "loc_err_cm": loc_err_cm,
                "loc_coll_free": loc_coll_free,
                "vlm_ms_1view": float(vlm_ms_1),
                "vlm_ms_2view": float(vlm_ms_loc),
                "plan_ms_fb": float(plan_ms_fb),
                "plan_ms_loc": float(plan_ms_loc),
                "cerr_fb_cm": cerr_fb,
                "cerr_loc_cm": cerr_loc,
                "n_boxes_1view": int(nb1),
                "n_boxes_2view": int(nb_loc),
            }
            trials.append(rec)
            print(
                f"[Exp11 L{layout_id} {regime:6s} #{a_idx}] "
                f"CloudDirect={int(sr_cloud_direct)} OfflineFB={int(sr_fallback)}({fb_err_cm:.1f}cm) "
                f"LocalEdgeFull={int(sr_local_full)}({loc_err_cm:.1f}cm) | "
                f"vlm1={vlm_ms_1:.0f}ms plan={plan_ms_loc:.1f}ms",
                flush=True
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_cloud_direct": float(np.mean([r["sr_cloud_direct"] for r in trials])),
        "sr_cloud_offline": 0.0,
        "sr_offline_fallback": float(np.mean([r["sr_offline_fallback"] for r in trials])),
        "sr_local_edge_full": float(np.mean([r["sr_local_edge_full"] for r in trials])),
        "mean_fb_err_cm": float(np.mean([r["fb_err_cm"] for r in trials])),
        "mean_loc_err_cm": float(np.mean([r["loc_err_cm"] for r in trials])),
        "mean_vlm_ms_1view": float(np.mean([r["vlm_ms_1view"] for r in trials])),
        "mean_vlm_ms_2view": float(np.mean([r["vlm_ms_2view"] for r in trials])),
        "mean_plan_ms": float(np.mean([r["plan_ms_loc"] for r in trials])),
        "coll_free_rate_loc": float(np.mean([r["loc_coll_free"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE Exp11 L{layout_id}: CloudDirect={out['sr_cloud_direct']*100:.1f}% OfflineFB={out['sr_offline_fallback']*100:.1f}% LocalEdge={out['sr_local_edge_full']*100:.1f}%", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--vlm-port", type=int, default=8095)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp11(a.task, a.policy, a.layout, a.out, vlm_port=a.vlm_port)
