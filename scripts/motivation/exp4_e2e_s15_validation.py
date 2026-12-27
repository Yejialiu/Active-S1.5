"""
End-to-End Experimental Validation:
  1. Concrete Online Sparse 3D Voxel & Deficit Map Construction (Zero-Oracle)
  2. Active Angle Regulation + Zero-Render Analytical Pose Selection (S1.5)
  3. S2 / S1 / S0 Hierarchical Architecture Ablation under S2 Arrival Error Regimes

Compares 4 full closed-loop pipelines on unseen RoboCasa test kitchens (Layouts 1, 4, 7, 8, 9):
  - S2_Direct:           S2 coarse arrival -> direct frozen S1 policy execution
  - S2_BestView:         S2 arrival -> online 3D active scan -> max target visibility pose -> S1
  - S2_S15_SingleView:   S2 arrival -> single-view 3D map -> zero-render 3D probe pose -> S1
  - S2_S15_Full:         S2 arrival -> active-scan 3D map -> zero-render 3D probe pose -> S1

All 3D maps are built strictly online from onboard RGB-D + kinematics (no oracle target pos or ref voxels).
The 6-D 3D readiness probe is trained strictly Leave-One-Scene-Out (LOSO) from pre-collected Exp1 data.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


class OnlineSparseVoxelMap:
    """
    Lightweight explicit 3D sparse voxel map built strictly online from onboard cameras.
    Stores:
      - target_rays: dict[(ix, iy, iz) -> list[unit_ray_vec]]
      - obstacle_voxels: set[(ix, iy, iz)]
    Supports zero-render analytical visibility & collision scoring for candidate SE(2) poses.
    """

    def __init__(self, voxel_size=C.VOXEL_SIZE):
        self.voxel_size = float(voxel_size)
        self.target_rays = {}
        self.obstacle_voxels = set()
        self.n_frames_fused = 0
        self.total_fusion_ms = 0.0

    def update(self, target_vox_dict, obstacle_vox_set, elapsed_ms=0.0):
        for k, rays in target_vox_dict.items():
            self.target_rays.setdefault(k, []).extend(rays)
        self.obstacle_voxels.update(obstacle_vox_set)
        self.n_frames_fused += 1
        self.total_fusion_ms += float(elapsed_ms)

    def target_centers_world(self):
        if not self.target_rays:
            return np.zeros((0, 3), dtype=np.float64)
        keys = np.array(list(self.target_rays.keys()), dtype=np.float64)
        return (keys + 0.5) * self.voxel_size

    def obstacle_centers_world(self):
        if not self.obstacle_voxels:
            return np.zeros((0, 3), dtype=np.float64)
        keys = np.array(list(self.obstacle_voxels), dtype=np.float64)
        return (keys + 0.5) * self.voxel_size

    def estimated_target_centroid(self):
        pts = self.target_centers_world()
        if len(pts) == 0:
            return None
        # 3D bounding-box center (5th-95th percentile midpoint) is less biased by uneven
        # single-side point density on doors/drawers than raw point median.
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        return 0.5 * (lo + hi)

    def estimate_deficit_frontier_count(self):
        """
        Count target voxels that either have low parallax (< 10 deg) or single-view observation,
        serving as an online zero-oracle proxy for 3D geometric deficit.
        """
        low_par = 0
        for rays in self.target_rays.values():
            if len(rays) < 2:
                low_par += 1
                continue
            arr = np.stack(rays, axis=0)
            dots = np.clip(arr @ arr.T, -1.0, 1.0)
            if float(np.rad2deg(np.arccos(dots)).max()) < 10.0:
                low_par += 1
        return low_par

    def check_base_collision_3d(self, base_xy, robot_radius=0.18):
        """Pure 3D explicit obstacle-voxel footprint collision check (no simulator oracle)."""
        obs_pts = self.obstacle_centers_world()
        if len(obs_pts) == 0:
            return True
        # Check obstacles within mobile base chassis vertical envelope [0.05m, 0.70m]
        # (upper wall cabinets above 0.70m overhang the counter and do not collide with the wheeled base)
        m = (obs_pts[:, 2] >= 0.05) & (obs_pts[:, 2] <= 0.70)
        obs_pts = obs_pts[m]
        if len(obs_pts) == 0:
            return True
        dists = np.linalg.norm(obs_pts[:, :2] - base_xy[None, :], axis=1)
        return bool(np.min(dists) >= robot_radius)

    def analytical_visibility_features(
        self,
        cand_base_pos,
        cand_base_yaw,
        cam_rel_poses,
        z_min=0.08,
        z_max=2.5,
        grid_bins=24,
    ):
        """
        Zero-render analytical projection of online target & obstacle voxels into
        the candidate pose's camera frustums using exact per-camera intrinsics K
        and a coarse z-buffer occlusion test.
        Returns raw 4-D explicit 3D state:
          [n_seen_target, n_seen_obs, dist_to_target_m, heading_err_deg]
        """
        t_pts = self.target_centers_world()
        o_pts = self.obstacle_centers_world()
        if len(t_pts) == 0:
            return np.array([0.0, 0.0, 2.0, 90.0], dtype=np.float64)

        n_t = len(t_pts)
        n_o = len(o_pts)

        c_y, s_y = np.cos(cand_base_yaw), np.sin(cand_base_yaw)
        R_wb = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        seen_t_all = np.zeros(n_t, dtype=bool)
        seen_o_all = np.zeros(n_o, dtype=bool)

        for cam_name, (rel_pos, rel_rot, tan_x, tan_y) in cam_rel_poses.items():
            cam_pos = cand_base_pos + R_wb @ rel_pos
            cam_rot = R_wb @ rel_rot  # cam-to-world (OpenCV: +Z forward)

            t_cam = (t_pts - cam_pos[None, :]) @ cam_rot
            tz = t_cam[:, 2]
            in_t = (
                (tz > z_min)
                & (tz < z_max)
                & (np.abs(t_cam[:, 0]) <= tz * tan_x)
                & (np.abs(t_cam[:, 1]) <= tz * tan_y)
            )

            zbuf = np.full((grid_bins, grid_bins), np.inf, dtype=np.float64)
            if n_o > 0:
                o_cam = (o_pts - cam_pos[None, :]) @ cam_rot
                oz = o_cam[:, 2]
                in_o = (
                    (oz > z_min)
                    & (oz < z_max)
                    & (np.abs(o_cam[:, 0]) <= oz * tan_x)
                    & (np.abs(o_cam[:, 1]) <= oz * tan_y)
                )
                if np.any(in_o):
                    ou = ((o_cam[in_o, 0] / (oz[in_o] * tan_x)) * 0.5 + 0.5) * (grid_bins - 1)
                    ov = ((o_cam[in_o, 1] / (oz[in_o] * tan_y)) * 0.5 + 0.5) * (grid_bins - 1)
                    ui = np.clip(ou.astype(np.int32), 0, grid_bins - 1)
                    vi = np.clip(ov.astype(np.int32), 0, grid_bins - 1)
                    np.minimum.at(zbuf, (vi, ui), oz[in_o])
                    seen_o_all[in_o] = True

            if np.any(in_t):
                tu = ((t_cam[in_t, 0] / (tz[in_t] * tan_x)) * 0.5 + 0.5) * (grid_bins - 1)
                tv = ((t_cam[in_t, 1] / (tz[in_t] * tan_y)) * 0.5 + 0.5) * (grid_bins - 1)
                tui = np.clip(tu.astype(np.int32), 0, grid_bins - 1)
                tvi = np.clip(tv.astype(np.int32), 0, grid_bins - 1)
                unoccluded = tz[in_t] <= (zbuf[tvi, tui] + 0.06)
                idx_in = np.where(in_t)[0]
                seen_t_all[idx_in[unoccluded]] = True

        centroid = self.estimated_target_centroid()
        dvec = centroid[:2] - cand_base_pos[:2]
        dist_to_target = float(np.linalg.norm(dvec))
        bearing = float(np.arctan2(dvec[1], dvec[0]))
        heading_err_deg = float(
            np.rad2deg(abs((bearing - cand_base_yaw + np.pi) % (2 * np.pi) - np.pi))
        )

        return np.array(
            [float(seen_t_all.sum()), float(seen_o_all.sum()), dist_to_target, heading_err_deg],
            dtype=np.float64,
        )


def calibrate_camera_rel_poses(uenv):
    """
    Extract static nominal camera extrinsics and FOV tangents relative to robot base frame
    strictly from robot kinematics and camera intrinsics.
    """
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
    )

    base_pos, base_yaw = C.get_base_world_pose(uenv)
    c_y, s_y = np.cos(base_yaw), np.sin(base_yaw)
    R_wb = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_bw = R_wb.T

    rel = {}
    for cam in C.ONBOARD_CAMERAS:
        ext = get_camera_extrinsic_matrix(uenv.sim, cam)
        K = get_camera_intrinsic_matrix(uenv.sim, cam, 128, 128)
        tan_x = float(K[0, 2] / max(1e-6, K[0, 0]))
        tan_y = float(K[1, 2] / max(1e-6, K[1, 1]))
        cam_pos_w = ext[:3, 3]
        cam_rot_w = ext[:3, :3]
        rel_pos = R_bw @ (cam_pos_w - base_pos)
        rel_rot = R_bw @ cam_rot_w
        rel[cam] = (rel_pos, rel_rot, tan_x, tan_y)
    return rel


def train_loso_readiness_probe(results_dir, task_name, policy_name, heldout_layout):
    """
    Train the lightweight scale-invariant 4-D linear readiness probe strictly
    Leave-One-Scene-Out (LOSO) using only the OTHER 4 kitchens from Exp1 data.
    Within each training scene, target_cov_all and obs_cov_all are normalized by
    the scene max so that the unknown ground-truth voxel denominators cancel out!
    """
    X_list, y_list = [], []
    for l in C.TEST_LAYOUTS:
        if l == heldout_layout:
            continue
        candidates = [
            os.path.join(results_dir, f"exp1_{policy_name}_{task_name}_layout{l}.json"),
            os.path.join(results_dir, f"exp1_layout{l}.json") if (task_name == "CloseSingleDoor" and policy_name == "bc_xfmr") else "",
        ]
        jpath = next((p for p in candidates if p and os.path.exists(p)), None)
        if jpath is None:
            continue
        with open(jpath) as f:
            d = json.load(f)
        valid_recs = [r for r in d["records"] if r.get("collision_free", False)]
        if not valid_recs:
            continue
        max_t = max(1e-6, max(r["target_cov_all"] for r in valid_recs))
        max_o = max(1e-6, max(r["obs_cov_all"] for r in valid_recs))
        for r in valid_recs:
            X_list.append([
                r["target_cov_all"] / max_t,
                r["obs_cov_all"] / max_o,
                r["dist_to_target"],
                r["heading_err_deg"],
            ])
            y_list.append(int(r["success"]))

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=0),
    )
    clf.fit(X, y)
    return clf


def get_s2_arrival_poses(regime):
    """
    Realistic S2 coarse-planning arrival error regimes in local (fwd, side, dyaw_deg):
      - small (~15-22 cm, 15 deg): optimistic S2 / tight room
      - medium (~30-45 cm, 25-30 deg): typical VLM/nav S2 coarse arrival
      - large (~50-65 cm, 30-35 deg): occluded / wide-room S2 arrival
    """
    if regime == "small":
        return [
            (-0.15, -0.15, 15.0),
            (-0.15,  0.15, -15.0),
            (-0.20, -0.10, 15.0),
            (-0.20,  0.10, -15.0),
        ]
    elif regime == "medium":
        return [
            (-0.30, -0.25, 25.0),
            (-0.30,  0.25, -25.0),
            (-0.35, -0.20, 25.0),
            (-0.35,  0.20, -25.0),
        ]
    elif regime == "large":
        return [
            (-0.45, -0.35, 30.0),
            (-0.45,  0.35, -30.0),
            (-0.50, -0.25, 30.0),
            (-0.50,  0.25, -30.0),
        ]
    raise ValueError(f"Unknown regime: {regime}")


def online_active_scan(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    t_gids,
    o_gids,
    start_fwd,
    start_side,
    start_yaw,
    voxel_map,
    n_steps=2,
):
    """
    Cost-aware online active scan (S1.5):
      Step 1: Zero-base-cost Wrist Peek (left/right sweep) to complete local target & obstacle geometry
      Step 2: If geometric deficit remains high, execute one low-cost lateral Base Side Shift
    Returns total base travel (m) during scanning.
    """
    base_travel = 0.0
    C.set_base_local_delta(uenv, init_state, start_fwd, start_side, start_yaw)
    prev_xy = C.get_base_world_pose(uenv)[0][:2].copy()

    # Step 0: Initial observation at S2 arrival pose
    t0 = time.perf_counter()
    tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    voxel_map.update(tv, ov, (time.perf_counter() - t0) * 1000.0)

    # Step 1: Zero-base-cost Wrist Peek (two sweeps)
    wrist_sweeps = [
        {0: 0.60, 1: -0.35, 3: 0.35, 5: -0.50},
        {0: -0.60, 1: -0.35, 3: 0.35, 5: -0.50},
    ]
    for wd in wrist_sweeps:
        C.set_base_local_delta(uenv, init_state, start_fwd, start_side, start_yaw)
        C.set_arm_wrist_delta(uenv, init_state["arm_qpos"], wd)
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        t0 = time.perf_counter()
        tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
        voxel_map.update(tv, ov, (time.perf_counter() - t0) * 1000.0)

    # Step 2: Cost-aware Base Side Shift toward opposite flank if deficit > 40%
    if n_steps >= 2:
        deficit_ratio = voxel_map.estimate_deficit_frontier_count() / max(1, len(voxel_map.target_rays))
        if deficit_ratio > 0.40 or len(voxel_map.target_rays) < 40:
            side_sign = -1.0 if start_side >= 0 else 1.0
            for dlat in [0.24, -0.24]:
                s_new = start_side + side_sign * dlat
                y_new = float(np.clip(np.arctan2(-s_new, max(0.52 - start_fwd, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
                C.set_base_local_delta(uenv, init_state, start_fwd, s_new, y_new)
                if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    continue
                cur_xy = C.get_base_world_pose(uenv)[0][:2].copy()
                base_travel += float(np.linalg.norm(cur_xy - prev_xy))
                prev_xy = cur_xy
                t0 = time.perf_counter()
                tv, ov, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                voxel_map.update(tv, ov, (time.perf_counter() - t0) * 1000.0)
                break

    # Restore arm to canonical pose at current base
    C.set_base_local_delta(uenv, init_state, start_fwd, start_side, start_yaw)
    return base_travel


def select_best_pose_zero_render(
    uenv,
    init_state,
    base_bounds,
    floor_bounds,
    rsize,
    voxel_map,
    cam_rel_poses,
    readiness_clf,
    mode="s15_probe",
):
    """
    Zero-render candidate SE(2) pose sampling & selection using ONLY the online 3D sparse voxel map.
    mode:
      - 's15_probe': score candidates with LOSO 6-D 3D spatial readiness probe
      - 'best_view': score candidates by max target 3D visibility (Sensing != Execution baseline)
    """
    t0 = time.perf_counter()
    centroid = voxel_map.estimated_target_centroid()
    if centroid is None:
        return None, 0.0, 0

    init_pos = init_state["init_base_pos"]
    init_yaw = init_state["init_base_yaw"]
    fwd_dir_w = np.array([np.cos(init_yaw), np.sin(init_yaw)], dtype=np.float64)
    side_dir_w = np.array([-np.sin(init_yaw), np.cos(init_yaw)], dtype=np.float64)

    best_cand = None
    n_eval = 0

    fwd_grid = [-0.40, -0.25, -0.12, -0.05, 0.0]
    side_grid = [-0.25, -0.12, 0.0, 0.12, 0.25]
    dyaw_grid_deg = [-15.0, 0.0, 15.0]

    feat_batch = []
    cand_batch = []

    for f in fwd_grid:
        for s in side_grid:
            for y_deg in dyaw_grid_deg:
                y_rad = float(np.deg2rad(y_deg))
                cand_xy = init_pos[:2] + f * fwd_dir_w + s * side_dir_w
                cand_pos = np.array([cand_xy[0], cand_xy[1], init_pos[2]], dtype=np.float64)
                cand_yaw = init_yaw + y_rad

                # 1. Fast online 3D obstacle-voxel collision filter (interior rejection; S0 enforces exact clearance)
                if not voxel_map.check_base_collision_3d(cand_xy, robot_radius=0.08):
                    continue

                # 2. Zero-render analytical 4-D 3D spatial features
                feats = voxel_map.analytical_visibility_features(
                    cand_pos, cand_yaw, cam_rel_poses
                )
                # Require target to actually be visible from the candidate pose
                if feats[0] <= 0:
                    continue
                feat_batch.append(feats)
                cand_batch.append((f, s, y_rad, cand_xy))
                n_eval += 1

    if not feat_batch:
        return None, (time.perf_counter() - t0) * 1000.0, 0

    X_raw = np.stack(feat_batch, axis=0)
    # Within-scene scale-invariant normalization for target & obstacle visibility
    X_cand = X_raw.copy()
    X_cand[:, 0] = X_raw[:, 0] / max(1e-6, float(X_raw[:, 0].max()))
    X_cand[:, 1] = X_raw[:, 1] / max(1e-6, float(X_raw[:, 1].max()))

    if mode == "s15_probe":
        scores = readiness_clf.predict_proba(X_cand)[:, 1]
    elif mode == "best_view":
        scores = X_cand[:, 0]  # relative target_cov_all
    else:
        raise ValueError(mode)

    # Pick highest-scoring physically collision-free pose (S0 safety gate)
    order = np.argsort(-scores)
    for idx in order:
        f, s, y_rad, cand_xy = cand_batch[idx]
        C.set_base_local_delta(uenv, init_state, f, s, y_rad)
        if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            best_cand = (f, s, y_rad, float(scores[idx]), X_cand[idx].tolist())
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_cand, elapsed_ms, n_eval


def run_validation(task_name, policy_name, layouts, regimes, out_path, horizon=250):
    results_dir = os.path.dirname(out_path)
    config, env_meta, model, rollout_model, _ = C.load_frozen_policy(
        env_name=task_name, method_name=policy_name, seed=1
    )

    all_trials = []
    t_start = time.time()

    for layout_id in layouts:
        print(f"\n[{task_name} | {policy_name}] === Layout {layout_id} ===", flush=True)
        env, _ = C.create_scene_env(
            config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta
        )
        uenv = env.unwrapped.env
        init_state = C.save_initial_sim_state(uenv)
        lang_str = uenv.get_ep_meta()["lang"]
        base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
        t_gids, o_gids, true_target_pos = C.get_target_and_obstacle_geom_ids(uenv)
        cam_rel_poses = calibrate_camera_rel_poses(uenv)
        readiness_clf = train_loso_readiness_probe(results_dir, task_name, policy_name, layout_id)

        for regime in regimes:
            arrivals = get_s2_arrival_poses(regime)
            valid_arrivals = []
            for f0, s0, y0_deg in arrivals:
                C.set_base_local_delta(uenv, init_state, f0, s0, np.deg2rad(y0_deg))
                if C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                    valid_arrivals.append((f0, s0, float(np.deg2rad(y0_deg))))
                if len(valid_arrivals) >= 2:
                    break
            C.restore_sim_state(uenv, init_state)

            for a_idx, (f0, s0, y0) in enumerate(valid_arrivals):
                init_err_m = float(np.hypot(f0, s0))
                init_err_deg = float(abs(np.rad2deg(y0)))

                # --- Method 1: S2_Direct (No pose adjustment) ---
                C.restore_sim_state(uenv, init_state)
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                succ_direct, steps_direct = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

                # --- Build Single-View 3D Map at S2 arrival ---
                C.restore_sim_state(uenv, init_state)
                C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                sv_map = OnlineSparseVoxelMap()
                t0 = time.perf_counter()
                tv0, ov0, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
                sv_map.update(tv0, ov0, (time.perf_counter() - t0) * 1000.0)

                # --- Method 2: S2_S15_SingleView (No Active Scan) ---
                cand_sv, plan_ms_sv, n_eval_sv = select_best_pose_zero_render(
                    uenv, init_state, base_bounds, floor_bounds, rsize,
                    sv_map, cam_rel_poses, readiness_clf, mode="s15_probe",
                )
                C.restore_sim_state(uenv, init_state)
                if cand_sv is not None:
                    C.set_base_local_delta(uenv, init_state, cand_sv[0], cand_sv[1], cand_sv[2])
                    sv_final_err = float(np.hypot(cand_sv[0], cand_sv[1]))
                else:
                    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                    sv_final_err = init_err_m
                succ_sv, steps_sv = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

                # --- Build Active-Scan Online 3D Map ---
                C.restore_sim_state(uenv, init_state)
                as_map = OnlineSparseVoxelMap()
                scan_travel = online_active_scan(
                    uenv, init_state, base_bounds, floor_bounds, rsize,
                    t_gids, o_gids, f0, s0, y0, as_map, n_steps=2,
                )
                sv_n_tvox = len(sv_map.target_rays)
                as_n_tvox = len(as_map.target_rays)
                sv_n_ovox = len(sv_map.obstacle_voxels)
                as_n_ovox = len(as_map.obstacle_voxels)
                _, _, as_mv_frac = C.compute_parallax_angles_deg(as_map.target_rays)

                # --- Method 3: S2_BestView (Max Target Visibility, Sensing != Execution) ---
                cand_bv, plan_ms_bv, _ = select_best_pose_zero_render(
                    uenv, init_state, base_bounds, floor_bounds, rsize,
                    as_map, cam_rel_poses, readiness_clf, mode="best_view",
                )
                C.restore_sim_state(uenv, init_state)
                if cand_bv is not None:
                    C.set_base_local_delta(uenv, init_state, cand_bv[0], cand_bv[1], cand_bv[2])
                    bv_final_err = float(np.hypot(cand_bv[0], cand_bv[1]))
                else:
                    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                    bv_final_err = init_err_m
                succ_bv, steps_bv = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

                # --- Method 4: S2_S15_Full (Online Active Scan + Zero-Render 3D Readiness Probe) ---
                cand_full, plan_ms_full, n_eval_full = select_best_pose_zero_render(
                    uenv, init_state, base_bounds, floor_bounds, rsize,
                    as_map, cam_rel_poses, readiness_clf, mode="s15_probe",
                )
                C.restore_sim_state(uenv, init_state)
                if cand_full is not None:
                    C.set_base_local_delta(uenv, init_state, cand_full[0], cand_full[1], cand_full[2])
                    full_final_err = float(np.hypot(cand_full[0], cand_full[1]))
                else:
                    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
                    full_final_err = init_err_m
                succ_full, steps_full = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=horizon)

                rec = {
                    "task": task_name,
                    "policy": policy_name,
                    "layout_id": layout_id,
                    "regime": regime,
                    "arrival_idx": a_idx,
                    "init_err_m": init_err_m,
                    "init_err_deg": init_err_deg,
                    "sv_target_voxels": sv_n_tvox,
                    "as_target_voxels": as_n_tvox,
                    "sv_obstacle_voxels": sv_n_ovox,
                    "as_obstacle_voxels": as_n_ovox,
                    "as_multiview_frac": float(as_mv_frac),
                    "scan_travel_m": float(scan_travel),
                    "plan_ms_sv": float(plan_ms_sv),
                    "plan_ms_full": float(plan_ms_full),
                    "n_candidates_eval": int(n_eval_full),
                    "direct_success": int(succ_direct),
                    "bestview_success": int(succ_bv),
                    "s15_singleview_success": int(succ_sv),
                    "s15_full_success": int(succ_full),
                    "bv_final_err_m": float(bv_final_err),
                    "sv_final_err_m": float(sv_final_err),
                    "full_final_err_m": float(full_final_err),
                }
                all_trials.append(rec)
                print(
                    f"  L{layout_id} [{regime:6s} #{a_idx}] err={init_err_m*100:.0f}cm | "
                    f"vox {sv_n_tvox}->{as_n_tvox} | plan={plan_ms_full:.1f}ms | "
                    f"SR: Direct={int(succ_direct)} BV={int(succ_bv)} SV3D={int(succ_sv)} S1.5={int(succ_full)}",
                    flush=True,
                )

        del env

    # Aggregate summary
    def agg(sub):
        if not sub:
            return {}
        return {
            "n": len(sub),
            "direct_sr": float(np.mean([r["direct_success"] for r in sub])),
            "bestview_sr": float(np.mean([r["bestview_success"] for r in sub])),
            "s15_singleview_sr": float(np.mean([r["s15_singleview_success"] for r in sub])),
            "s15_full_sr": float(np.mean([r["s15_full_success"] for r in sub])),
            "mean_plan_ms": float(np.mean([r["plan_ms_full"] for r in sub])),
            "mean_vox_gain_pct": float(np.mean([(r["as_target_voxels"] - r["sv_target_voxels"]) / max(1, r["sv_target_voxels"]) * 100.0 for r in sub])),
            "mean_final_err_cm_full": float(np.mean([r["full_final_err_m"] * 100.0 for r in sub])),
            "mean_final_err_cm_bv": float(np.mean([r["bv_final_err_m"] * 100.0 for r in sub])),
        }

    summary = {
        "task": task_name,
        "policy": policy_name,
        "elapsed_sec": float(time.time() - t_start),
        "overall": agg(all_trials),
        "by_regime": {reg: agg([r for r in all_trials if r["regime"] == reg]) for reg in regimes},
        "trials": all_trials,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {summary['elapsed_sec']:.1f}s")
    print("OVERALL:", json.dumps(summary["overall"], indent=2))
    print("BY REGIME:", json.dumps(summary["by_regime"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="CloseSingleDoor")
    parser.add_argument("--policy", type=str, default="bc_xfmr")
    parser.add_argument("--layouts", type=int, nargs="+", default=C.TEST_LAYOUTS)
    parser.add_argument("--regimes", type=str, nargs="+", default=["small", "medium", "large"])
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    run_validation(args.task, args.policy, args.layouts, args.regimes, args.out, horizon=args.horizon)
