"""
Exp 9: FULL ZERO-PRIVILEGE, ZERO-TELEPORT S2 -> S1.5 -> S0 -> S1 End-to-End System!
  - S2  (Real VLM):  Qwen2.5-VL-3B-Instruct (port 8095) grounds target 2D bbox from raw RGB + text
                     (ZERO simulator geom_id segmentation, ZERO oracle target_pos!)
  - S1.5 (3D Map):   Online 2.5 cm Sparse Voxel Map built strictly from S2 bbox + onboard depth + FK
                     + depth-cluster filtering + PCA surface normal + GPU batched zero-render (~20 ms)
  - S0  (Real Base): Continuous 20 Hz MuJoCo wheeled-base velocity driving from q0 -> q* (ZERO TELEPORT!)
  - S1  (Frozen):    Seamless handoff to frozen manipulation policy (bc_xfmr / bc_xfmr_nav)

Evaluates across all 5 unseen RoboCasa kitchens (Layouts 1, 4, 7, 8, 9) and compares directly
against Oracle-Segmentation (Exp 8b) and S2 Direct (Exp 4).
"""
import io
import os
import sys
import json
import time
import base64
import urllib.request
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8

from robosuite.utils.camera_utils import (
    get_real_depth_map,
    get_camera_intrinsic_matrix,
    get_camera_extrinsic_matrix,
)

TASK_TO_PHRASE = {
    "CloseSingleDoor": "open cabinet door",
    "CloseDrawer": "open drawer",
    "TurnOnMicrowave": "microwave",
    "TurnOnSinkFaucet": "kitchen sink faucet",
}


def query_s2_vlm_bboxes(rgb_uint8, prompt_phrase, port=8095):
    """Query local S2 Qwen2.5-VL-3B microservice for normalized [x1,y1,x2,y2] target bboxes."""
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="JPEG", quality=90)
    payload = json.dumps({
        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "prompt": prompt_phrase,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/ground",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("bboxes", []), float(data.get("latency_ms", 0.0))


def observe_zero_privilege_voxels(
    uenv,
    cameras,
    prompt_phrase,
    vlm_port=8095,
    width=128,
    height=128,
    voxel_size=C.VOXEL_SIZE,
):
    """
    ZERO-PRIVILEGE 3D voxel backprojection (NO simulator segmentation, NO geom_ids!):
      - Renders onboard RGB + Depth only.
      - Queries real S2 VLM (Qwen2.5-VL-3B) on body cameras for 2D target bbox.
      - Uses depth-consistency filtering inside the bbox (median_z +/- 0.28m) to isolate
        target surface voxels cleanly from background walls.
      - All other non-floor/non-self foreground points (z_world in [0.05, 1.85m]) -> obstacle voxels.
    """
    target_voxels = {}
    obstacle_voxels = set()
    vlm_ms_total = 0.0
    n_boxes_found = 0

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

        # Query S2 VLM on body cameras (wide FOV); wrist camera contributes obstacle/foreground geometry
        target_mask = np.zeros((height, width), dtype=bool)
        if cam in C.BODY_CAMERAS:
            # Upsample slightly to 256x256 for crisp VLM grounding
            rgb_256 = np.array(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR))
            boxes, ms = query_s2_vlm_bboxes(rgb_256, prompt_phrase, port=vlm_port)
            vlm_ms_total += ms
            for (x1, y1, x2, y2) in boxes:
                n_boxes_found += 1
                # Shrink box slightly inward (8%) to reduce background edge bleed
                bw, bh = (x2 - x1), (y2 - y1)
                ix1 = max(0, int((x1 + 0.08 * bw) * width))
                ix2 = min(width, int((x2 - 0.08 * bw) * width))
                iy1 = max(0, int((y1 + 0.08 * bh) * height))
                iy2 = min(height, int((y2 - 0.08 * bh) * height))
                if ix2 > ix1 and iy2 > iy1:
                    sub_d = depth_m[iy1:iy2, ix1:ix2]
                    valid_sub = (sub_d > 0.22) & (sub_d < 3.0)
                    if np.any(valid_sub):
                        med_z = float(np.median(sub_d[valid_sub]))
                        # Keep pixels on the foreground object surface within +/- 28 cm of box median depth
                        fg = valid_sub & (np.abs(sub_d - med_z) <= 0.28)
                        target_mask[iy1:iy2, ix1:ix2] |= fg

        # Backproject all valid pixels (exclude self-body <0.22m and far background >3.2m)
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

        # Height filter: exclude floor (<0.05m) and ceiling (>1.85m)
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
            # Deduplicate obstacle voxels
            u_ovox = np.unique(ovox, axis=0)
            for row in u_ovox:
                obstacle_voxels.add((int(row[0]), int(row[1]), int(row[2])))

    return target_voxels, obstacle_voxels, vlm_ms_total, n_boxes_found


def zero_privilege_active_scan(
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
    """Zero-privilege active scan: S2 VLM grounding at arrival + 1 lateral shift if needed."""
    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    tv, ov, vlm_ms, n_boxes = observe_zero_privilege_voxels(
        uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
    )
    voxel_map.update(tv, ov)
    total_vlm_ms = vlm_ms
    total_boxes = n_boxes

    # One cost-aware lateral shift for multi-view parallax & occlusion clearance
    side_sign = -1.0 if s0 >= 0 else 1.0
    for dlat in [0.24, -0.24]:
        s_new = s0 + side_sign * dlat
        y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
        C.set_base_local_delta(uenv, init_state, f0, s_new, y_new)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        tv2, ov2, ms2, nb2 = observe_zero_privilege_voxels(
            uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
        )
        voxel_map.update(tv2, ov2)
        total_vlm_ms += ms2
        total_boxes += nb2
        break

    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    return total_vlm_ms, total_boxes


def run_exp9(task_name, policy_name, layout_id, out_path, vlm_port=8095, horizon=250):
    results_dir = os.path.dirname(out_path)
    prompt_phrase = TASK_TO_PHRASE.get(task_name, "target object")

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
    _, _, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)  # ONLY for post-hoc centroid error logging!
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

            # 1. ZERO-PRIVILEGE S2 VLM (Qwen2.5-VL-3B) + Depth Active Scan
            vmap = E7.OnlineSparseVoxelMapP0()
            vlm_ms, n_boxes = zero_privilege_active_scan(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                prompt_phrase, f0, s0, y0, vmap, vlm_port=vlm_port,
            )
            est_c = vmap.estimated_target_centroid()
            centroid_err_cm = float(np.linalg.norm(est_c[:2] - true_tpos[:2]) * 100.0) if est_c is not None else 999.0

            # 2. Vectorized S1.5 Zero-Render Pose Selection (~20 ms)
            cand, plan_ms, n_eval = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap, cam_rel_poses, readiness_clf, robot_xy_now,
            )

            # 3. REAL Physical S0 Wheeled-Base Continuous Driving (ZERO TELEPORT!)
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            if cand is not None:
                tgt_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                tgt_yaw = y0_world + cand[2]
                s0_res_cm, s0_res_deg, nav_steps, _ = E8.drive_base_closed_loop_s0(
                    env, uenv, init_state, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_yaw)
                )
            else:
                s0_res_cm, s0_res_deg, nav_steps = 0.0, 0.0, 0

            end_pos, end_yaw = C.get_base_world_pose(uenv)
            final_err_cm = float(np.linalg.norm(end_pos[:2] - p0_world[:2]) * 100.0)
            final_yaw_deg = float(abs(np.rad2deg(E8.angle_wrap(end_yaw - y0_world))))

            # 4. Seamless Handoff to Frozen S1 Manipulation Policy
            succ, manip_steps = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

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
                "vlm_ms": float(vlm_ms),
                "plan_ms": float(plan_ms),
                "s0_res_cm": float(s0_res_cm),
                "final_err_cm": final_err_cm,
                "final_yaw_deg": final_yaw_deg,
                "success": int(succ),
                "manip_steps": int(manip_steps),
            }
            trials.append(rec)
            print(
                f"[Exp9 ZeroPriv {policy_name} L{layout_id} | {regime:6s} #{a_idx}] "
                f"boxes={n_boxes} tvox={len(vmap.target_rays)} c_err={centroid_err_cm:4.1f}cm | "
                f"pose {init_err_cm:4.1f}cm -> {final_err_cm:4.1f}cm/{final_yaw_deg:4.1f}° | "
                f"vlm={vlm_ms:.0f}ms plan={plan_ms:.1f}ms | SR={int(succ)}",
                flush=True,
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "sr": float(np.mean([r["success"] for r in trials])),
        "mean_final_err_cm": float(np.mean([r["final_err_cm"] for r in trials])),
        "mean_centroid_err_cm": float(np.mean([r["centroid_err_cm"] for r in trials])),
        "mean_plan_ms": float(np.mean([r["plan_ms"] for r in trials])),
        "mean_vlm_ms": float(np.mean([r["vlm_ms"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp9 ZeroPriv {policy_name} L{layout_id}: SR={out['sr']*100:.1f}%, "
        f"final_err={out['mean_final_err_cm']:.1f}cm, c_err={out['mean_centroid_err_cm']:.1f}cm",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="CloseSingleDoor")
    p.add_argument("--policy", type=str, default="bc_xfmr")
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--vlm-port", type=int, default=8095)
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_exp9(a.task, a.policy, a.layout, a.out, vlm_port=a.vlm_port)
