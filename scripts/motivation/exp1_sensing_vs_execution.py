"""
Motivation Experiment 1 & 3 Data Collection:
  - Exp 1: Sensing Angle != Execution Pose (Decoupling of 3D Visibility & Policy Basin)
  - Exp 3: Zero-Render Handoff Readiness Probes from Frozen bc_xfmr Native Representations

Runs on unseen RoboCasa test kitchen layouts (TEST_LAYOUTS = [1, 4, 7, 8, 9])
with frozen bc_xfmr (CloseSingleDoor, seed=1). Zero 3DGS, zero rendering, no prior logs.
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def run_scene(layout_id, style_id, out_dir, horizon=250, task_name="CloseSingleDoor", method_name="bc_xfmr"):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    print(f"[Exp1] Loading {method_name}/{task_name} and RoboCasa layout={layout_id}, style={style_id}...")
    config, env_meta, model, rollout_model, lang_encoder = C.load_frozen_policy(
        env_name=task_name, method_name=method_name, seed=1
    )
    env, _ = C.create_scene_env(config, layout_id=layout_id, style_id=style_id, seed=0, env_meta=env_meta)
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, def_pos, def_ori, rsize = C.get_env_map_and_default_robot_init_pose(
        env=uenv
    )
    t_gids, o_gids, t_pos = C.get_target_and_obstacle_geom_ids(uenv)

    print(f"[Exp1][L{layout_id}] Building ground-truth 3D reference voxel sets...")
    ref_target, ref_obstacle = C.build_reference_3d_voxel_sets(
        uenv, init_state, base_bounds, floor_bounds, rsize, t_gids, o_gids
    )
    print(
        f"[Exp1][L{layout_id}] Reference 3D voxels: target={len(ref_target)}, obstacle={len(ref_obstacle)}"
    )

    fwd_vals = [0.0, -0.08, -0.20, -0.40]
    side_vals = [-0.30, -0.10, 0.0, 0.10, 0.30]
    yaw_vals_deg = [-25.0, 0.0, 25.0]

    records = []
    feats_list = []

    idx = 0
    for fwd in fwd_vals:
        for side in side_vals:
            for dyaw_deg in yaw_vals_deg:
                dyaw = float(np.deg2rad(dyaw_deg))
                C.set_base_local_delta(uenv, init_state, fwd, side, dyaw)
                col_free = C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize)
                pos, yaw = C.get_base_world_pose(uenv)

                if not col_free:
                    records.append(
                        {
                            "idx": idx,
                            "fwd": fwd,
                            "side": side,
                            "dyaw_deg": dyaw_deg,
                            "world_x": float(pos[0]),
                            "world_y": float(pos[1]),
                            "world_yaw": float(yaw),
                            "collision_free": False,
                        }
                    )
                    idx += 1
                    continue

                # 1. Single-view 3D visibility from onboard cameras (all 3 & body-only)
                tv_all, ov_all, px_all = C.observe_cameras_voxels(
                    uenv, C.ONBOARD_CAMERAS, t_gids, o_gids
                )
                tv_body, ov_body, px_body = C.observe_cameras_voxels(
                    uenv, C.BODY_CAMERAS, t_gids, o_gids
                )
                tv_wrist, ov_wrist, px_wrist = C.observe_cameras_voxels(
                    uenv, ["robot0_eye_in_hand"], t_gids, o_gids
                )

                target_cov_all = len(tv_all.keys() & ref_target) / max(1, len(ref_target))
                obs_cov_all = len(ov_all & ref_obstacle) / max(1, len(ref_obstacle))
                target_cov_body = len(tv_body.keys() & ref_target) / max(1, len(ref_target))
                target_cov_wrist = len(tv_wrist.keys() & ref_target) / max(1, len(ref_target))

                # Distance & angle to target fixture
                dist_to_target = float(np.linalg.norm(pos[:2] - t_pos[:2]))
                dist_to_default = float(np.linalg.norm(pos[:2] - init_state["init_base_pos"][:2]))
                vec_to_target = t_pos[:2] - pos[:2]
                bearing = float(np.arctan2(vec_to_target[1], vec_to_target[0]))
                heading_err_deg = float(
                    np.rad2deg(abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi))
                )

                # 2. Frozen policy native zero-render probes (single forward pass)
                probe = C.query_frozen_policy_probes(model, rollout_model, env, lang_str)
                feat_idx = len(feats_list)
                feats_list.append(probe["feat"])

                # 3. Ground-truth closed-loop rollout of frozen bc_xfmr policy
                success, steps = C.run_closed_loop_rollout(
                    env, rollout_model, lang_str, horizon=horizon
                )

                rec = {
                    "idx": idx,
                    "feat_idx": feat_idx,
                    "fwd": fwd,
                    "side": side,
                    "dyaw_deg": dyaw_deg,
                    "world_x": float(pos[0]),
                    "world_y": float(pos[1]),
                    "world_yaw": float(yaw),
                    "collision_free": True,
                    "dist_to_target": dist_to_target,
                    "dist_to_default": dist_to_default,
                    "heading_err_deg": heading_err_deg,
                    "target_cov_all": float(target_cov_all),
                    "obs_cov_all": float(obs_cov_all),
                    "target_cov_body": float(target_cov_body),
                    "target_cov_wrist": float(target_cov_wrist),
                    "target_px_all": float(px_all),
                    "target_px_wrist": float(px_wrist),
                    "gmm_total_var": float(probe["gmm_total_var"]),
                    "gmm_arm_var": float(probe["gmm_arm_var"]),
                    "mode_dispersion": float(probe["mode_dispersion"]),
                    "mix_entropy": float(probe["mix_entropy"]),
                    "probe_latency_ms": float(probe["latency_ms"]),
                    "success": bool(success),
                    "rollout_steps": int(steps),
                }
                records.append(rec)
                print(
                    f"[Exp1][L{layout_id}] ({fwd:+.2f},{side:+.2f},{dyaw_deg:+.0f}deg) "
                    f"cov={target_cov_all*100:4.1f}% obs={obs_cov_all*100:4.1f}% "
                    f"var={probe['gmm_total_var']:.3f} lat={probe['latency_ms']:.1f}ms "
                    f"-> succ={int(success)} ({steps}st)",
                    flush=True,
                )
                idx += 1

    valid = [r for r in records if r["collision_free"]]
    succ_recs = [r for r in valid if r["success"]]
    fail_recs = [r for r in valid if not r["success"]]

    summary = {
        "task_name": task_name,
        "method_name": method_name,
        "layout_id": layout_id,
        "style_id": style_id,
        "lang": lang_str,
        "target_fixture": C.get_target_fixture(uenv).name,
        "target_pos": [float(x) for x in t_pos],
        "init_base_pos": [float(x) for x in init_state["init_base_pos"]],
        "init_base_yaw": float(init_state["init_base_yaw"]),
        "ref_target_voxels": len(ref_target),
        "ref_obstacle_voxels": len(ref_obstacle),
        "n_grid": len(records),
        "n_valid": len(valid),
        "n_success": len(succ_recs),
        "success_rate": len(succ_recs) / max(1, len(valid)),
        "elapsed_sec": time.time() - t_start,
        "records": records,
    }

    prefix = f"exp1_{method_name}_{task_name}_layout{layout_id}" if (task_name != "CloseSingleDoor" or method_name != "bc_xfmr") else f"exp1_layout{layout_id}"
    json_path = os.path.join(out_dir, f"{prefix}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    npz_path = os.path.join(out_dir, f"{prefix}_feats.npz")
    np.savez_compressed(npz_path, feats=np.stack(feats_list, axis=0) if feats_list else np.zeros((0, 1)))
    print(
        f"[Exp1][{method_name}/{task_name}/L{layout_id}] DONE in {summary['elapsed_sec']:.1f}s: "
        f"{len(succ_recs)}/{len(valid)} succeeded ({summary['success_rate']*100:.1f}%). Saved to {json_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="CloseSingleDoor")
    parser.add_argument("--method", type=str, default="bc_xfmr")
    parser.add_argument("--layout_id", type=int, required=True)
    parser.add_argument("--style_id", type=int, default=None)
    parser.add_argument("--out_dir", type=str, default="/data/yjliu/robot/NWMM/results/motivation")
    parser.add_argument("--horizon", type=int, default=450)
    args = parser.parse_args()
    run_scene(args.layout_id, args.style_id or args.layout_id, args.out_dir, args.horizon, args.task, args.method)
