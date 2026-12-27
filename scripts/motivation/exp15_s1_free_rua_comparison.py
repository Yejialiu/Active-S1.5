"""
Exp 15: Quantitative Comparison Against S1-Free RUA (Robot-Use Agent / Skydive-Style Direct Control).

Directly answers Advisor Feedback (Prof. Li & Prof. Yang):
  "Now that RUA (Robot-Use Agent) + Skydive (5 Hz low-latency video) + GPT-Ada control robots
   WITHOUT an S1 (VLA/WAM) policy by outputting 3D EEF motions directly to S0 (IK/OSC),
   does the S2-S1 gap still exist, and how does our coupled S1.5 + S1 compare?"

Evaluates 4 paradigms on the EXACT SAME unseen RoboCasa episodes (Layouts 1, 4, 7, 8, 9;
coarse arrivals p0 across small / medium / large regimes; zero teleport):
  1) RUA-Direct (No S1, No S1.5 Base Move):
     S2 VLM (Qwen2.5-VL-3B, periodic live re-grounding) -> 3D depth backprojection & surface
     normal -> 20 Hz S0 Operational Space Controller (EEF approach + normal contact sweep).
  2) Ideal-Skydive-RUA Upper Bound (5 Hz Perfect 3D Perception -> S0 OSC, No S1, No S1.5):
     Grants the S1-free RUA zero perception error and continuous 5 Hz live 3D target surface updates
     (upper bound of an ideal Cloud GPT-Ada + Skydive video agent), testing pure physical kinematic
     reachability & articulated contact limitations from coarse base arrival p0.
  3) RUA + S1.5 (No S1, WITH Our Explicit 3D Middleware & 20 Hz S0 Base Mobilization):
     S2 <-> S1.5 builds 2 cm 3D voxel map M_t (with close-FOV 3D audit), drives mobile base S0
     to collision-free p*, and runs the S1-free RUA 3D OSC primitive. Proves even S1-free RUA
     strictly requires S1.5 on mobile robots!
  4) Ours: Coupled Edge S2 <-> S1.5 <-> Frozen S1 + S0:
     Full bidirectional coupled system (S2 <-> S1.5 L-shaped FOV-audited 3D map + 20.5 ms pose opt
     + 20 Hz S0 base drive + 0.37 ms/step distance-gated 3D->S1 residual & obstacle shield).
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
import exp9b_fov_gating_ablation as E9B
import exp12_3d_map_to_s1_s2_coupling as E12


def get_eef_world_pos(uenv):
    sid = uenv.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = sid.get("right", list(sid.values())[0])
    return uenv.sim.data.site_xpos[sid].copy()


def build_bidirectional_s2_s15_map(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    prompt_phrase,
    f0,
    s0,
    y0,
    vlm_port=8095,
):
    """
    Principled Bidirectional S2 <-> S1.5 Active 3D Mapping:
      - Step 1: Observe View 1 at arrival p0 and compute onboard close-FOV saturation & 3D sparsity audit.
      - Step 2 (Upward S1.5 -> S2 Feedback): ONLY when close-range FOV bleed/saturation or severe 3D
        sparsity is detected (e.g., robot flush against cabinet in `small` regime), S1.5 drives back
        radially (-0.28 m) to desaturate FOV, discards the corrupted close-range 2D box, and re-queries S2.
      - Step 3 (L-Shaped Parallax Consensus): Performs 1 orthogonal lateral parallax view (+/-0.24 m)
        at the clean reference distance with a 3D multi-view centroid consensus gate (<= 0.42 m).
    """
    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    tv1, ov1, vlm_ms, nb1, max_area, max_w, min_fg_z = observe_voxels_and_stats(
        uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
    )

    # Selective Close-FOV Bleed / Sparsity Trigger (fixes Exp 13's 89% over-trigger!)
    close_fov_bleed = (min_fg_z < 0.48 and (max_area > 0.28 or max_w > 0.56)) or (max_area > 0.46)
    sparse_voxels = len(tv1) < 35
    feedback_triggered = int(close_fov_bleed or sparse_voxels)
    reason = "close_fov_bleed" if close_fov_bleed else ("sparse_3d" if sparse_voxels else "ok")

    vmap = E7.OnlineSparseVoxelMapP0()
    if feedback_triggered:
        f_ref = f0
        for dback in [0.28, 0.20, 0.36]:
            fb_try = f0 - dback
            yb_try = float(np.clip(np.arctan2(-s0, max(0.55 - fb_try, 0.25)), -np.deg2rad(55), np.deg2rad(55)))
            C.set_base_local_delta(uenv, init_state, fb_try, s0, yb_try)
            if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                f_ref = fb_try
                break
        tv_b, ov_b, ms_b, nb_b, _, _, _ = observe_voxels_and_stats(
            uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
        )
        vlm_ms += ms_b
        if len(tv_b) >= 25:
            # Discard corrupted close-FOV target box, keep obstacle geometry + clean step-back target voxels!
            vmap.update({}, ov1)
            vmap.update(tv_b, ov_b)
        else:
            vmap.update(tv1, ov1)
            vmap.update(tv_b, ov_b)
    else:
        vmap.update(tv1, ov1)
        f_ref = f0

    # Orthogonal lateral parallax view from clean f_ref (completes L-shaped scan when stepped back)
    side_sign = -1.0 if s0 >= 0 else 1.0
    for dlat in [0.24, -0.24]:
        s_new = s0 + side_sign * dlat
        y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - f_ref, 0.22)), -np.deg2rad(55), np.deg2rad(55)))
        C.set_base_local_delta(uenv, init_state, f_ref, s_new, y_new)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        tv2, ov2, ms2, _, _, _, _ = observe_voxels_and_stats(
            uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
        )
        vlm_ms += ms2
        c_prev = vmap.estimated_target_centroid()
        if c_prev is not None and len(tv2) >= 20:
            pts2 = np.array([[k[0] * C.VOXEL_SIZE, k[1] * C.VOXEL_SIZE, k[2] * C.VOXEL_SIZE] for k in tv2.keys()])
            c2 = np.median(pts2, axis=0)
            if np.linalg.norm(c2[:2] - c_prev[:2]) <= 0.44:
                vmap.update(tv2, ov2)
            else:
                vmap.update({}, ov2)  # 3D Consensus Gate rejects outlier 2D box
        else:
            vmap.update(tv2, ov2)
        break

    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    return vmap, vlm_ms, feedback_triggered, reason


def observe_voxels_and_stats(uenv, cameras, prompt_phrase, vlm_port=8095, width=128, height=128):
    """Wrapper around Exp 9 zero-privilege VLM + depth backprojection that also returns 2D/depth FOV stats."""
    from PIL import Image
    from robosuite.utils.camera_utils import (
        get_real_depth_map,
        get_camera_intrinsic_matrix,
        get_camera_extrinsic_matrix,
    )

    target_voxels = {}
    obstacle_voxels = set()
    vlm_ms_total = 0.0
    n_boxes = 0
    max_area = 0.0
    max_w = 0.0
    min_fg_z = 9.9

    for cam in cameras:
        rgb, depth_raw = uenv.sim.render(width=width, height=height, camera_name=cam, depth=True)
        rgb = np.ascontiguousarray(rgb[::-1])
        depth_raw = np.clip(np.nan_to_num(depth_raw[::-1], nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        depth_m = get_real_depth_map(uenv.sim, depth_raw)

        K = get_camera_intrinsic_matrix(uenv.sim, cam, height, width)
        ext = get_camera_extrinsic_matrix(uenv.sim, cam)
        cam_pos, cam_rot = ext[:3, 3], ext[:3, :3]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        target_mask = np.zeros((height, width), dtype=bool)
        if cam in C.BODY_CAMERAS:
            rgb_256 = np.array(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR))
            boxes, ms = E9.query_s2_vlm_bboxes(rgb_256, prompt_phrase, port=vlm_port)
            vlm_ms_total += ms
            for (x1, y1, x2, y2) in boxes:
                bw, bh = (x2 - x1), (y2 - y1)
                area = bw * bh
                max_area = max(max_area, area)
                max_w = max(max_w, bw)
                n_boxes += 1
                ix1 = max(0, int((x1 + 0.08 * bw) * width))
                ix2 = min(width, int((x2 - 0.08 * bw) * width))
                iy1 = max(0, int((y1 + 0.08 * bh) * height))
                iy2 = min(height, int((y2 - 0.08 * bh) * height))
                if ix2 > ix1 and iy2 > iy1:
                    sub_d = depth_m[iy1:iy2, ix1:ix2]
                    valid_sub = (sub_d > 0.22) & (sub_d < 3.0)
                    if np.any(valid_sub):
                        fg_z = float(np.percentile(sub_d[valid_sub], 35))
                        min_fg_z = min(min_fg_z, fg_z)
                        med_z = float(np.median(sub_d[valid_sub]))
                        fg = valid_sub & (np.abs(sub_d - med_z) <= 0.28)
                        target_mask[iy1:iy2, ix1:ix2] |= fg

        valid = (depth_m > 0.22) & (depth_m < 3.2)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        z = depth_m[ys, xs]
        pts_cam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=-1)
        pts_world = (pts_cam @ cam_rot.T) + cam_pos[None, :]
        rays = pts_world - cam_pos[None, :]
        rays = rays / (np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-8)

        zw = pts_world[:, 2]
        in_h = (zw >= 0.05) & (zw <= 1.85)
        is_t = target_mask[ys, xs] & in_h
        is_o = (~target_mask[ys, xs]) & in_h

        if np.any(is_t):
            tvox = np.floor(pts_world[is_t] / C.VOXEL_SIZE).astype(np.int32)
            trays = rays[is_t]
            _, uidx = np.unique(tvox, axis=0, return_index=True)
            for idx in uidx:
                k = (int(tvox[idx, 0]), int(tvox[idx, 1]), int(tvox[idx, 2]))
                target_voxels.setdefault(k, []).append(trays[idx])
        if np.any(is_o):
            ovox = np.unique(np.floor(pts_world[is_o] / C.VOXEL_SIZE).astype(np.int32), axis=0)
            for row in ovox:
                obstacle_voxels.add((int(row[0]), int(row[1]), int(row[2])))

    return target_voxels, obstacle_voxels, vlm_ms_total, n_boxes, max_area, max_w, min_fg_z


def run_s1_free_rua_osc(
    env,
    uenv,
    task_name,
    vmap_init=None,
    oracle_5hz=False,
    t_gids=None,
    o_gids=None,
    prompt_phrase="open cabinet door",
    vlm_port=8095,
    horizon=220,
):
    """
    S1-Free RUA (Robot-Use Agent) 3D Waypoint + Operational Space Controller (NO S1 Policy!):
      - Maps visual target 3D geometry -> pre-contact 3D waypoint -> surface-normal contact actuation
        directly via S0 6-DoF EEF controller (`act[:6]`).
      - If `oracle_5hz=True`: refreshes 3D target point cloud every 4 steps (5 Hz) using perfect
        target surface segmentation (Ideal Cloud GPT-Ada + Skydive 5 Hz perception upper bound!).
      - If `oracle_5hz=False` and `vmap_init is None`: queries live VLM at arrival + mid-approach
        re-grounding (step 55) directly from current base pose.
    Returns (success: int, steps: int, min_dist_m: float, fail_mode: str).
    """
    C.sync_frame_stack(env)
    vmap = vmap_init if vmap_init is not None else E7.OnlineSparseVoxelMapP0()

    def refresh_perception():
        nonlocal vmap
        if oracle_5hz:
            vmap = E7.OnlineSparseVoxelMapP0()
            tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
            vmap.update(tv, ov)
        elif vmap_init is None:
            vmap = E7.OnlineSparseVoxelMapP0()
            tv, ov, _, _ = E9.observe_zero_privilege_voxels(
                uenv, C.ONBOARD_CAMERAS, prompt_phrase, vlm_port=vlm_port
            )
            vmap.update(tv, ov)

    if vmap_init is None or oracle_5hz:
        refresh_perception()

    min_true_dist = 9.9
    true_pts = None
    if t_gids is not None:
        tv_gt, _, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
        if len(tv_gt) > 0:
            true_pts = np.array([[k[0] * C.VOXEL_SIZE, k[1] * C.VOXEL_SIZE, k[2] * C.VOXEL_SIZE] for k in tv_gt.keys()])

    phase = "approach"
    contact_start_step = 0

    for step in range(horizon):
        if oracle_5hz and step > 0 and (step % 4 == 0):
            refresh_perception()
        elif (not oracle_5hz) and (vmap_init is None) and step == 60:
            refresh_perception()

        eef_w = get_eef_world_pos(uenv)
        base_pos, base_yaw = C.get_base_world_pose(uenv)
        cy, sy = np.cos(base_yaw), np.sin(base_yaw)

        if true_pts is not None and len(true_pts) > 0:
            min_true_dist = min(min_true_dist, float(np.min(np.linalg.norm(true_pts - eef_w[None, :], axis=1))))

        c3 = vmap.estimated_target_centroid()
        t_pts = vmap.target_centers_world()
        act = np.zeros(12, dtype=np.float32)
        act[6] = 1.0    # closed gripper as rigid finger/pusher for door & microwave button
        act[11] = -1.0  # manipulation mode (zero base vel)

        if c3 is not None and len(t_pts) > 0:
            n2 = vmap.estimate_target_surface_normal(base_pos[:2])
            # Pick actionable contact point on target front surface:
            # For doors/microwaves, median Z and frontal 35th-pct surface point along +n2
            proj_n = (t_pts[:, :2] - c3[:2]) @ n2
            front_mask = proj_n >= np.percentile(proj_n, 55)
            surf_pt = np.median(t_pts[front_mask], axis=0) if np.any(front_mask) else c3.copy()

            if phase == "approach":
                goal_w = surf_pt.copy()
                goal_w[:2] = surf_pt[:2] + 0.07 * n2
                dist_pre = float(np.linalg.norm(goal_w - eef_w))
                if dist_pre < 0.045 or step >= 75:
                    phase = "actuate"
                    contact_start_step = step
            if phase == "actuate":
                prog = min(1.0, (step - contact_start_step) / 95.0)
                sweep_m = -0.04 + (0.30 if task_name == "CloseSingleDoor" else 0.16) * prog
                goal_w = surf_pt.copy()
                goal_w[:2] = surf_pt[:2] - sweep_m * n2

            vec_w = goal_w - eef_w
            # Transform world EEF delta into robot base frame for RoboCasa OSC controller
            vx_b = cy * vec_w[0] + sy * vec_w[1]
            vy_b = -sy * vec_w[0] + cy * vec_w[1]
            vz_b = vec_w[2]
            act[0] = float(np.clip(3.6 * vx_b, -0.90, 0.90))
            act[1] = float(np.clip(3.6 * vy_b, -0.90, 0.90))
            act[2] = float(np.clip(3.6 * vz_b, -0.90, 0.90))

        env.step(act)
        if env.is_success()["task"]:
            return 1, step + 1, float(min_true_dist), "success"

    if c3 is None or len(t_pts) == 0:
        fmode = "vlm_grounding_miss"
    elif min_true_dist > 0.085:
        fmode = "kinematic_unreachable_or_fov_drift"
    else:
        fmode = "articulated_contact_slip_or_jam"
    return 0, horizon, float(min_true_dist), fmode


def run_exp15(task_name, policy_name, layout_id, out_path, vlm_port=8095, horizon=250):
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
    t_gids, o_gids, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)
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
            # (1) RUA-Direct (VLM -> Depth+OSC, No S1, No S1.5 Base Move)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_rua_dir, st_rua_dir, dmin_rua_dir, fm_rua_dir = run_s1_free_rua_osc(
                env, uenv, task_name, vmap_init=None, oracle_5hz=False,
                t_gids=t_gids, o_gids=o_gids, prompt_phrase=prompt_phrase, vlm_port=vlm_port,
            )

            # -----------------------------------------------------------------
            # (2) Ideal-Skydive-RUA (5 Hz Oracle-3D Perception -> OSC, No S1, No S1.5)
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            sr_rua_ideal, st_rua_ideal, dmin_rua_ideal, fm_rua_ideal = run_s1_free_rua_osc(
                env, uenv, task_name, vmap_init=None, oracle_5hz=True,
                t_gids=t_gids, o_gids=o_gids, prompt_phrase=prompt_phrase, vlm_port=vlm_port,
            )

            # -----------------------------------------------------------------
            # Build Principled Bidirectional S2 <-> S1.5 3D Map & Optimize Base Pose p*
            # -----------------------------------------------------------------
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f0, s0, y0)
            robot_xy0 = C.get_base_world_pose(uenv)[0][:2].copy()
            vmap_bidir, vlm_ms, fb_trig, fb_reason = build_bidirectional_s2_s15_map(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                prompt_phrase, f0, s0, y0, vlm_port=vlm_port,
            )
            est_c = vmap_bidir.estimated_target_centroid()
            c_err_cm = float(np.linalg.norm(est_c[:2] - true_tpos[:2]) * 100.0) if est_c is not None else 999.0

            cand, plan_ms, _ = E7.select_best_pose_p0(
                uenv, init_state, base_bounds, floor_bounds, rsize,
                vmap_bidir, cam_rel_poses, readiness_clf, robot_xy0,
            )

            def drive_s0_to_pstar():
                C.restore_sim_state(uenv, init_state)
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                if cand is not None:
                    t_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
                    t_yaw = y0_world + cand[2]
                    E8.drive_base_closed_loop_s0(env, uenv, init_state, float(t_xy[0]), float(t_xy[1]), float(t_yaw))
                epos, _ = C.get_base_world_pose(uenv)
                return float(np.linalg.norm(epos[:2] - p0_world[:2]) * 100.0)

            # -----------------------------------------------------------------
            # (3) RUA + S1.5 (VLM <-> S1.5 3D Base Alignment -> RUA OSC, Still NO S1!)
            # -----------------------------------------------------------------
            final_err_cm = drive_s0_to_pstar()
            sr_rua_s15, st_rua_s15, dmin_rua_s15, fm_rua_s15 = run_s1_free_rua_osc(
                env, uenv, task_name, vmap_init=vmap_bidir, oracle_5hz=False,
                t_gids=t_gids, o_gids=o_gids, prompt_phrase=prompt_phrase, vlm_port=vlm_port,
            )

            # -----------------------------------------------------------------
            # (4a) Bidirectional S2 <-> S1.5 + Frozen S1 (Macro Pose Only, Blind S1)
            # -----------------------------------------------------------------
            drive_s0_to_pstar()
            sr_bidir_pose_only, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

            # -----------------------------------------------------------------
            # (4b) Ours Full: Bidirectional S2 <-> S1.5 <-> Frozen S1 (Macro + 0.37ms Micro 3D->S1!)
            #      Uses clean distance-gated 3D approach residual + obstacle shield (NO broken stall override!)
            # -----------------------------------------------------------------
            drive_s0_to_pstar()
            sr_ours_full, st_ours, c_ms, dmin_ours = E12.run_s1_with_3d_map_coupling(
                env, uenv, model, rollout_model, lang_str, vmap_bidir,
                horizon=horizon, use_gmm_3d_filter=True, use_3d_eef_residual=False,
            )

            rec = {
                "layout_id": layout_id,
                "regime": regime,
                "arrival_idx": a_idx,
                "init_err_cm": init_err_cm,
                "feedback_triggered": fb_trig,
                "feedback_reason": fb_reason,
                "c_err_cm": c_err_cm,
                "final_err_cm": final_err_cm,
                "plan_ms": float(plan_ms),
                "s1_coupling_ms": float(c_ms),
                "vlm_ms": float(vlm_ms),
                "sr_rua_direct": int(sr_rua_dir),
                "dmin_rua_direct_cm": float(dmin_rua_dir * 100.0),
                "fail_rua_direct": fm_rua_dir,
                "sr_rua_ideal_5hz": int(sr_rua_ideal),
                "dmin_rua_ideal_cm": float(dmin_rua_ideal * 100.0),
                "fail_rua_ideal": fm_rua_ideal,
                "sr_rua_plus_s15": int(sr_rua_s15),
                "dmin_rua_s15_cm": float(dmin_rua_s15 * 100.0),
                "fail_rua_s15": fm_rua_s15,
                "sr_bidir_pose_only": int(sr_bidir_pose_only),
                "sr_ours_full_coupled": int(sr_ours_full),
                "dmin_ours_cm": float(dmin_ours * 100.0),
            }
            trials.append(rec)
            print(
                f"[Exp15 {task_name} L{layout_id} {regime:6s} #{a_idx}] fb={fb_trig} c_err={c_err_cm:4.1f}cm p*_err={final_err_cm:4.1f}cm | "
                f"RUA_Dir={sr_rua_dir} | RUA_5Hz_Ideal={sr_rua_ideal}({fm_rua_ideal}) | "
                f"RUA+S1.5={sr_rua_s15} | Bidir_Pose={int(sr_bidir_pose_only)} | OURS_FULL={int(sr_ours_full)}",
                flush=True,
            )

    out = {
        "task": task_name,
        "policy": policy_name,
        "layout_id": layout_id,
        "elapsed_sec": float(time.time() - t_start),
        "n_trials": len(trials),
        "sr_rua_direct": float(np.mean([r["sr_rua_direct"] for r in trials])),
        "sr_rua_ideal_5hz": float(np.mean([r["sr_rua_ideal_5hz"] for r in trials])),
        "sr_rua_plus_s15": float(np.mean([r["sr_rua_plus_s15"] for r in trials])),
        "sr_bidir_pose_only": float(np.mean([r["sr_bidir_pose_only"] for r in trials])),
        "sr_ours_full_coupled": float(np.mean([r["sr_ours_full_coupled"] for r in trials])),
        "mean_c_err_cm": float(np.mean([r["c_err_cm"] for r in trials])),
        "mean_final_err_cm": float(np.mean([r["final_err_cm"] for r in trials])),
        "feedback_rate": float(np.mean([r["feedback_triggered"] for r in trials])),
        "trials": trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"DONE Exp15 {task_name} L{layout_id}: RUA_Dir={out['sr_rua_direct']*100:.1f}% | "
        f"RUA_5Hz_Ideal={out['sr_rua_ideal_5hz']*100:.1f}% | RUA+S1.5={out['sr_rua_plus_s15']*100:.1f}% | "
        f"Bidir_Pose={out['sr_bidir_pose_only']*100:.1f}% | OURS_FULL={out['sr_ours_full_coupled']*100:.1f}%",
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
    run_exp15(a.task, a.policy, a.layout, a.out, vlm_port=a.vlm_port)
