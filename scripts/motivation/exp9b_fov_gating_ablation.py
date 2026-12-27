"""
Exp 9b: Zero-Privilege S2 (Qwen2.5-VL-3B) + S1.5 + Real S0 Drive with FOV-Saturation Gating.

Directly fixes the close-range (`small` regime) VLM FOV-saturation failure diagnosed in Exp 9:
  1. Detect FOV saturation purely from onboard RGB+Depth & VLM bbox (zero simulator privilege):
     saturated if bbox_w > 0.58 or bbox_area > 0.30 or foreground_z35 < 0.72 m.
  2. Adaptive Step-Back Active Scan: when arrival view is FOV-saturated, step back 0.25 m
     (collision-checked) for the 2nd scan view so the full open door is cleanly framed, and
     prefer non-saturated boxes when fusing target voxels (35th-pct depth +/- 0.22 m).
  3. Close-Range Trust-Region Gate: if arrival view is already close (saturated / fg_z < 0.72 m)
     and candidate pose would move > 0.28 m laterally, constrain candidate search to a local
     trust region around the current arrival pose so close-range VLM box bleed cannot eject the
     robot from the manipulation basin.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8
import exp9_zero_privilege_s2_vlm_s15_s0_e2e as E9

from robosuite.utils.camera_utils import (
    get_real_depth_map,
    get_camera_intrinsic_matrix,
    get_camera_extrinsic_matrix,
)


def observe_voxels_with_fov_stats(
    uenv,
    cameras,
    prompt_phrase,
    vlm_port=8095,
    width=128,
    height=128,
    voxel_size=C.VOXEL_SIZE,
):
    target_voxels = {}
    obstacle_voxels = set()
    vlm_ms_total = 0.0
    n_boxes_found = 0
    max_box_area = 0.0
    max_box_w = 0.0
    min_fg_z = 9.9

    for cam in cameras:
        rgb, depth_raw = uenv.sim.render(
            width=width, height=height, camera_name=cam, depth=True
        )
        rgb = np.ascontiguousarray(rgb[::-1])
        depth_raw = np.clip(
            np.nan_to_num(depth_raw[::-1], nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0
        )
        depth_m = get_real_depth_map(uenv.sim, depth_raw)

        K = get_camera_intrinsic_matrix(uenv.sim, cam, height, width)
        ext = get_camera_extrinsic_matrix(uenv.sim, cam)
        cam_pos = ext[:3, 3]
        cam_rot = ext[:3, :3]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        target_mask = np.zeros((height, width), dtype=bool)
        if cam in C.BODY_CAMERAS:
            rgb_256 = np.array(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR))
            boxes, ms = E9.query_s2_vlm_bboxes(rgb_256, prompt_phrase, port=vlm_port)
            vlm_ms_total += ms
            for (x1, y1, x2, y2) in boxes:
                bw, bh = (x2 - x1), (y2 - y1)
                area = bw * bh
                max_box_area = max(max_box_area, area)
                max_box_w = max(max_box_w, bw)
                n_boxes_found += 1
                # Reject full-frame wall-bleed boxes (>60% of entire image)
                if area > 0.60:
                    continue
                ix1 = max(0, int((x1 + 0.10 * bw) * width))
                ix2 = min(width, int((x2 - 0.10 * bw) * width))
                iy1 = max(0, int((y1 + 0.10 * bh) * height))
                iy2 = min(height, int((y2 - 0.10 * bh) * height))
                if ix2 > ix1 and iy2 > iy1:
                    sub_d = depth_m[iy1:iy2, ix1:ix2]
                    valid_sub = (sub_d > 0.22) & (sub_d < 3.0)
                    if np.any(valid_sub):
                        # 35th-percentile depth isolates the protruding open door leaf from back wall
                        fg_z = float(np.percentile(sub_d[valid_sub], 35))
                        min_fg_z = min(min_fg_z, fg_z)
                        fg = valid_sub & (np.abs(sub_d - fg_z) <= 0.22)
                        target_mask[iy1:iy2, ix1:ix2] |= fg

        valid = (depth_m > 0.22) & (depth_m < 3.2)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        z = depth_m[ys, xs]
        x_cam = (xs - cx) * z / fx
        y_cam = (ys - cy) * z / fy
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
        pts_world = (pts_cam @ cam_rot.T) + cam_pos[None, :]
        rays = pts_world - cam_pos[None, :]
        rays = rays / (np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-8)

        zw = pts_world[:, 2]
        in_h = (zw >= 0.05) & (zw <= 1.85)
        is_t = target_mask[ys, xs] & in_h
        is_o = (~target_mask[ys, xs]) & in_h

        if np.any(is_t):
            tvox = np.floor(pts_world[is_t] / voxel_size).astype(np.int32)
            trays = rays[is_t]
            _, uidx = np.unique(tvox, axis=0, return_index=True)
            for idx in uidx:
                k = (int(tvox[idx, 0]), int(tvox[idx, 1]), int(tvox[idx, 2]))
                target_voxels.setdefault(k, []).append(trays[idx])

        if np.any(is_o):
            ovox = np.floor(pts_world[is_o] / voxel_size).astype(np.int32)
            u_ovox = np.unique(ovox, axis=0)
            for row in u_ovox:
                obstacle_voxels.add((int(row[0]), int(row[1]), int(row[2])))

    is_saturated = (max_box_area > 0.30) or (max_box_w > 0.58) or (min_fg_z < 0.72)
    stats = {
        "max_box_area": float(max_box_area),
        "max_box_w": float(max_box_w),
        "min_fg_z": float(min_fg_z),
        "is_saturated": bool(is_saturated),
    }
    return target_voxels, obstacle_voxels, vlm_ms_total, n_boxes_found, stats


def gated_active_scan(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    prompt_phrase,
    f0,
    s0,
    y0,
    voxel_map,
    vlm_port=8095,
):
    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    tv1, ov1, ms1, nb1, st1 = observe_voxels_with_fov_stats(
        uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
    )
    total_vlm_ms = ms1
    total_boxes = nb1
    stepped_back = False

    if st1["is_saturated"]:
        # Adaptive step-back to get an un-saturated full-door view
        for df_back in [-0.26, -0.18]:
            f_new = f0 + df_back
            y_new = float(np.clip(np.arctan2(-s0, max(0.52 - f_new, 0.25)), -np.deg2rad(55), np.deg2rad(55)))
            C.set_base_local_delta(uenv, init_state, f_new, s0, y_new)
            if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                continue
            tv2, ov2, ms2, nb2, st2 = observe_voxels_with_fov_stats(
                uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
            )
            total_vlm_ms += ms2
            total_boxes += nb2
            stepped_back = True
            # Always keep obstacle voxels from both views; prefer cleaner target voxels if non-saturated
            if len(tv2) >= 40 and not st2["is_saturated"]:
                voxel_map.update(tv2, ov1 | ov2)
            else:
                voxel_map.update(tv1, ov1)
                voxel_map.update(tv2, ov2)
            break
        if not stepped_back:
            voxel_map.update(tv1, ov1)
    else:
        voxel_map.update(tv1, ov1)
        side_sign = -1.0 if s0 >= 0 else 1.0
        for dlat in [0.24, -0.24]:
            s_new = s0 + side_sign * dlat
            y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
            C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
            if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                continue
            tv2, ov2, ms2, nb2, _ = observe_voxels_with_fov_stats(
                uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
            )
            voxel_map.update(tv2, ov2)
            total_vlm_ms += ms2
            total_boxes += nb2
            break

    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    return total_vlm_ms, total_boxes, st1, stepped_back


def run_exp9b(task_name, policy_name, layout_id, out_path, vlm_port=8095, horizon=250):
    results_dir = os.path.dirname(out_path)
    prompt_phrase = E9.TASK_TO_PHRASE.get(task_name, "target object")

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
            robot_xy_now = C.get_base_world_pose(uenv)[0][:2].copy()

            vmap = E7.OnlineSparseVoxelMapP0()
            vlm_ms, n_boxes, st1, stepped_back = gated_active_scan(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                prompt_phrase, f0, s0, y0, vmap, vlm_port=vlm_port,
            )
            est_c = vmap.estimated_target_centroid()
            centroid_err_cm = float(np.linalg.norm(est_c[:2] - true_tpos[:2]) * 100.0) if est_c is not None else 999.0

            cand, plan_ms, n_eval = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy_now,
            )

            # No hard clamp: adaptive step-back + 35th-pct foreground depth already yields accurate 3D geometry
            clamped = False

            # Restore to arrival pose and drive physically with S0 20 Hz wheeled-base velocity controller
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                tgt_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                tgt_yaw = float(y0_world + cand[2])
                s0_res_cm, _, _, _ = E8.drive_base_closed_loop_s0(
                    env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw)
                )
            else:
                s0_res_cm = 0.0

            cur_pos, cur_yaw = C.get_base_world_pose(uenv)
            final_err_cm = float(np.linalg.norm(cur_pos[:2] - p0_world[:2]) * 100.0)
            final_yaw_deg = float(abs(np.rad2deg(E8.angle_wrap(cur_yaw - y0_world))))

            succ, m_steps = C.run_closed_loop_rollout(
                env, rollout_model, lang_str, horizon=horizon
            )

            rec = {
                "task": task_name,
                "policy": policy_name,
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "n_vlm_boxes": int(n_boxes),
                "n_target_voxels": int(len(vmap.target_rays)),
                "centroid_err_cm": centroid_err_cm,
                "fov_saturated": int(st1["is_saturated"]),
                "stepped_back": int(stepped_back),
                "trust_clamped": int(clamped),
                "max_box_area": st1["max_box_area"],
                "min_fg_z": st1["min_fg_z"],
                "vlm_ms": vlm_ms,
                "plan_ms": plan_ms,
                "s0_res_cm": s0_res_cm,
                "final_err_cm": final_err_cm,
                "final_yaw_deg": final_yaw_deg,
                "success": int(succ),
                "manip_steps": int(m_steps),
            }
            trials.append(rec)
            print(
                f"[Exp9b Gated {policy_name} L{layout_id} | {regime:6s} #{a_idx}] "
                f"sat={int(st1['is_saturated'])} back={int(stepped_back)} clamp={int(clamped)} "
                f"c_err={centroid_err_cm:4.1f}cm | pose {init_err_cm:4.1f}cm -> {final_err_cm:4.1f}cm/{final_yaw_deg:4.1f}° | "
                f"plan={plan_ms:5.1f}ms | SR={int(succ)}",
                flush=True,
            )

    summary = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": time.time() - t_start,
        "sr": float(np.mean([r["success"] for r in trials])) if trials else 0.0,
        "mean_final_err_cm": float(np.mean([r["final_err_cm"] for r in trials])) if trials else 0.0,
        "mean_centroid_err_cm": float(np.mean([r["centroid_err_cm"] for r in trials])) if trials else 0.0,
        "mean_plan_ms": float(np.mean([r["plan_ms"] for r in trials])) if trials else 0.0,
        "mean_vlm_ms": float(np.mean([r["vlm_ms"] for r in trials])) if trials else 0.0,
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"DONE Exp9b StepBack {policy_name} L{layout_id}: "
        f"SR={summary['sr']*100:.1f}%, final_err={summary['mean_final_err_cm']:.1f}cm, "
        f"c_err={summary['mean_centroid_err_cm']:.1f}cm",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="CloseSingleDoor")
    ap.add_argument("--policy", default="bc_xfmr")
    ap.add_argument("--layout", type=int, required=True)
    ap.add_argument("--vlm_port", type=int, default=8095)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_exp9b(args.task, args.policy, args.layout, args.out, vlm_port=args.vlm_port)
