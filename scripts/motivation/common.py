"""
Shared utilities for fresh Active-Sensing Mobilization motivation experiments
on RoboCasa (unseen test kitchen layouts) with a frozen lightweight policy (bc_xfmr).

No prior experiment logs or results are used. All measurements are computed
directly from MuJoCo physics, onboard cameras, and the frozen bc_xfmr policy.
"""
import os
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from shapely.geometry import Polygon, Point

sys.path.insert(0, "/data/yjliu/robot/mobipi")

from robosuite.utils.camera_utils import (
    get_real_depth_map,
    get_camera_intrinsic_matrix,
    get_camera_extrinsic_matrix,
)
from mobipi.macros import POLICY_CKPT_ROOT_DIR, DATA_ROOT_DIR
from mobipi.utils.policy_utils import get_config_for_policy, load_policy
from mobipi.utils.env_utils import (
    load_env,
    get_env_map_and_default_robot_init_pose,
    compute_robot_angle_from_mat,
)

TEST_LAYOUTS = [1, 4, 7, 8, 9]
ONBOARD_CAMERAS = [
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
]
BODY_CAMERAS = [
    "robot0_agentview_left",
    "robot0_agentview_right",
]
VOXEL_SIZE = 0.025  # 2.5 cm 3D voxel resolution


def load_frozen_policy(env_name="CloseSingleDoor", method_name="bc_xfmr", seed=1):
    """
    Load any frozen RoboCasa policy (bc_xfmr or bc_xfmr_nav) directly from its .pth
    checkpoint without requiring the 4GB HDF5 training dataset on disk.
    """
    from glob import glob
    import json
    import robomimic.utils.torch_utils as TorchUtils
    import robomimic.utils.lang_utils as LangUtils
    import robomimic.utils.file_utils as FileUtils
    from robomimic.algo import algo_factory, RolloutPolicy
    from robomimic.config import config_factory

    folder_env = "TurnOnFaucet" if (env_name == "TurnOnSinkFaucet" and method_name == "bc_xfmr") else env_name
    dataset_glob = "mg-1500-nav" if method_name == "bc_xfmr_nav" else "mg-300"
    search_regex = os.path.join(
        POLICY_CKPT_ROOT_DIR,
        "robocasa",
        method_name,
        f"*-{folder_env}",
        f"seed_{seed}_*_{dataset_glob}",
        "*/models/model_epoch_*.pth",
    )
    valid_ckpts = glob(search_regex)
    if not valid_ckpts:
        # fallback wildcard
        search_regex2 = os.path.join(
            POLICY_CKPT_ROOT_DIR,
            "robocasa",
            method_name,
            f"*{folder_env}*",
            f"seed_{seed}_*",
            "*/models/model_epoch_*.pth",
        )
        valid_ckpts = glob(search_regex2)
    if not valid_ckpts:
        raise FileNotFoundError(f"No checkpoint found for {method_name}/{env_name} (tried {search_regex})")

    # Pick highest epoch checkpoint
    ckpt_path = max(valid_ckpts, key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
    ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=ckpt_path)

    ext_cfg = json.loads(ckpt_dict["config"]) if isinstance(ckpt_dict["config"], str) else ckpt_dict["config"]
    config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)

    import robomimic.utils.obs_utils as ObsUtils
    ObsUtils.initialize_obs_utils_with_config(config)

    env_meta = ckpt_dict["env_metadata"]
    shape_meta = ckpt_dict["shape_metadata"]
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    lang_encoder = LangUtils.LangEncoder(device=device)

    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta["all_shapes"],
        ac_dim=shape_meta["ac_dim"],
        device=device,
    )
    model.deserialize(ckpt_dict["model"])
    model.set_eval()

    def _to_numpy_stats(stats_dict):
        if stats_dict is None:
            return None
        out = {}
        for k, v in stats_dict.items():
            if isinstance(v, dict):
                out[k] = {sk: np.array(sv, dtype=np.float32) if isinstance(sv, list) else sv for sk, sv in v.items()}
            else:
                out[k] = np.array(v, dtype=np.float32) if isinstance(v, list) else v
        return out

    rollout_model = RolloutPolicy(
        model,
        obs_normalization_stats=_to_numpy_stats(ckpt_dict.get("obs_normalization_stats", None)),
        action_normalization_stats=_to_numpy_stats(ckpt_dict.get("action_normalization_stats", None)),
        lang_encoder=lang_encoder,
    )
    return config, env_meta, model, rollout_model, lang_encoder


def load_frozen_bc_xfmr(env_name="CloseSingleDoor", seed=1):
    config, _, model, rollout_model, lang_encoder = load_frozen_policy(
        env_name=env_name, method_name="bc_xfmr", seed=seed
    )
    return config, model, rollout_model, lang_encoder


def create_scene_env(config, layout_id, style_id=None, seed=0, env_meta=None):
    if style_id is None:
        style_id = layout_id
    override_args = {
        "layout_and_style_ids": [[layout_id, style_id]],
        "place_robot_for_nav": False,
        "seed": seed,
    }
    if env_meta is not None:
        from copy import deepcopy
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils

        ObsUtils.initialize_obs_utils_with_config(config)
        em = deepcopy(env_meta)
        em["env_kwargs"].update(override_args)
        env = EnvUtils.create_env_from_metadata(
            env_meta=em,
            env_name=em["env_name"],
            render=False,
            render_offscreen=True,
            use_image_obs=True,
        )
        env = EnvUtils.wrap_env_from_config(env, config=config)
    else:
        env = load_env(config, override_args)
    obs = env.reset()
    return env, obs


def get_base_world_pose(uenv):
    pos = uenv.sim.data.get_body_xpos("mobilebase0_base").copy()
    mat = uenv.sim.data.get_body_xmat("mobilebase0_base").reshape(3, 3).copy()
    yaw = float(compute_robot_angle_from_mat(mat))
    return pos, yaw


def save_initial_sim_state(uenv):
    state = {
        "qpos": uenv.sim.data.qpos.copy(),
        "qvel": uenv.sim.data.qvel.copy(),
        "init_base_pos": uenv.sim.data.get_body_xpos("mobilebase0_base").copy(),
        "init_base_yaw": get_base_world_pose(uenv)[1],
        "arm_qpos": uenv.sim.data.qpos[uenv.robots[0]._ref_joint_pos_indexes].copy(),
    }
    if hasattr(uenv, "microwave") and hasattr(uenv.microwave, "_turned_on"):
        state["microwave_turned_on"] = bool(uenv.microwave._turned_on)
    return state


def restore_sim_state(uenv, state):
    uenv.sim.data.qpos[:] = state["qpos"]
    uenv.sim.data.qvel[:] = state["qvel"]
    uenv.sim.data.ctrl[:] = 0.0
    if "microwave_turned_on" in state and hasattr(uenv, "microwave"):
        uenv.microwave._turned_on = state["microwave_turned_on"]
    uenv.sim.forward()
    if hasattr(uenv.robots[0], "composite_controller") and hasattr(
        uenv.robots[0].composite_controller, "reset"
    ):
        uenv.robots[0].composite_controller.reset()


def set_base_local_delta(uenv, init_state, fwd, side, dyaw):
    """
    Restore initial scene state and move mobile base by (fwd, side, dyaw)
    in the robot's initial local frame (fwd > 0 moves toward target, fwd < 0 backs off).
    """
    restore_sim_state(uenv, init_state)
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_forward", float(fwd))
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_side", float(side))
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_yaw", float(dyaw))
    uenv.sim.forward()


def set_base_world_pose(uenv, init_state, target_x, target_y, target_yaw):
    """
    Place mobile base at world (target_x, target_y, target_yaw) cleanly
    by converting world delta into the initial robot frame.
    """
    restore_sim_state(uenv, init_state)
    p0 = init_state["init_base_pos"]
    yaw0 = init_state["init_base_yaw"]
    dx = target_x - p0[0]
    dy = target_y - p0[1]
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    fwd = c * dx - s * dy
    side = s * dx + c * dy
    dyaw = (target_yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_forward", float(fwd))
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_side", float(side))
    uenv.sim.data.set_joint_qpos("mobilebase0_joint_mobile_yaw", float(dyaw))
    uenv.sim.forward()


def set_arm_wrist_delta(uenv, base_arm_qpos, joint_deltas):
    """
    Apply small joint deltas (dict of joint_idx -> delta_rad) to arm/wrist
    for Wrist Peek without moving the mobile base.
    """
    idxs = uenv.robots[0]._ref_joint_pos_indexes
    q = base_arm_qpos.copy()
    for j_idx, delta in joint_deltas.items():
        q[j_idx] = q[j_idx] + float(delta)
    uenv.sim.data.qpos[idxs] = q
    uenv.sim.forward()


def check_pose_collision_free(uenv, base_fixture_bounds_2d, floor_fixture_bounds_2d, robot_size):
    """
    Check both 2D geometric footprint clearance AND MuJoCo 3D contact checks
    between robot geoms and environment fixtures.
    """
    pos, _ = get_base_world_pose(uenv)
    pt = Point(float(pos[0]), float(pos[1]))
    floor_poly = Polygon(floor_fixture_bounds_2d).buffer(-robot_size * 0.5)
    if not floor_poly.contains(pt):
        return False
    for bounds in base_fixture_bounds_2d:
        if Polygon(bounds).buffer(robot_size * 0.25).contains(pt):
            return False

    # MuJoCo 3D contact check: ignore floor/wheel contacts
    model = uenv.sim.model
    data = uenv.sim.data
    for i in range(data.ncon):
        con = data.contact[i]
        g1 = model.geom_id2name(con.geom1) or ""
        g2 = model.geom_id2name(con.geom2) or ""
        is_r1 = g1.startswith("robot0_") or g1.startswith("mobilebase0_") or g1.startswith("gripper0_")
        is_r2 = g2.startswith("robot0_") or g2.startswith("mobilebase0_") or g2.startswith("gripper0_")
        if is_r1 == is_r2:
            continue
        other = g2 if is_r1 else g1
        if "floor" in other.lower():
            continue
        if con.dist < -0.005:  # >5mm penetration
            return False
    return True


def get_target_fixture(uenv):
    """Return the primary target fixture across any RoboCasa single-stage task."""
    for attr in ["door_fxtr", "drawer", "microwave", "sink", "stove", "init_robot_base_pos"]:
        fx = getattr(uenv, attr, None)
        if fx is not None and hasattr(fx, "name") and hasattr(fx, "pos"):
            return fx
    raise AttributeError(f"Could not locate target fixture on env {type(uenv).__name__}")


def get_target_and_obstacle_geom_ids(uenv, obstacle_radius=1.35):
    """
    Identify MuJoCo geom IDs belonging to:
      1. target_geom_ids: the target task fixture (door, drawer, microwave, sink, etc.)
      2. obstacle_geom_ids: nearby non-floor fixtures within obstacle_radius of target
    """
    model = uenv.sim.model
    target_fxtr = get_target_fixture(uenv)
    target_name = target_fxtr.name
    target_pos = np.array(target_fxtr.pos, dtype=np.float64)

    target_geom_ids = set()
    obstacle_geom_ids = set()

    for gid in range(model.ngeom):
        gname = model.geom_id2name(gid) or ""
        if target_name in gname:
            target_geom_ids.add(gid)
            continue
        if (
            gname.startswith("robot0_")
            or gname.startswith("mobilebase0_")
            or gname.startswith("gripper0_")
            or "floor" in gname.lower()
            or "wall" in gname.lower()
        ):
            continue
        gpos = uenv.sim.data.geom_xpos[gid]
        if np.linalg.norm(gpos[:2] - target_pos[:2]) <= obstacle_radius and gpos[2] <= 1.9:
            obstacle_geom_ids.add(gid)

    return target_geom_ids, obstacle_geom_ids, target_pos


def backproject_camera_voxels(
    uenv,
    camera_name,
    target_geom_ids,
    obstacle_geom_ids,
    width=128,
    height=128,
    voxel_size=VOXEL_SIZE,
):
    """
    Render depth + segmentation from an onboard camera and backproject visible
    target and nearby-obstacle pixels into 3D voxel indices + viewing ray unit vectors.
    """
    _, depth_raw = uenv.sim.render(
        width=width, height=height, camera_name=camera_name, depth=True
    )
    seg = uenv.sim.render(
        width=width, height=height, camera_name=camera_name, segmentation=True
    )
    # MuJoCo render is vertically flipped relative to standard image coordinates
    depth_raw = np.clip(
        np.nan_to_num(depth_raw[::-1], nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0
    )
    seg = seg[::-1]

    depth_m = get_real_depth_map(uenv.sim, depth_raw)
    geom_ids = seg[:, :, 1]  # seg[..., 0] is objtype, seg[..., 1] is objid

    K = get_camera_intrinsic_matrix(uenv.sim, camera_name, height, width)
    ext = get_camera_extrinsic_matrix(uenv.sim, camera_name)  # 4x4 cam-to-world
    cam_pos = ext[:3, 3]
    cam_rot = ext[:3, :3]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = (depth_m > 0.05) & (depth_m < 4.0)
    target_mask = valid & np.isin(geom_ids, list(target_geom_ids))
    obstacle_mask = valid & np.isin(geom_ids, list(obstacle_geom_ids))

    def mask_to_voxels(mask):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return {}, 0
        z = depth_m[ys, xs]
        x_cam = (xs - cx) * z / fx
        y_cam = (ys - cy) * z / fy
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)  # (N, 3)
        pts_world = (pts_cam @ cam_rot.T) + cam_pos[None, :]
        rays = pts_world - cam_pos[None, :]
        norms = np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-8
        rays = rays / norms

        vox = np.floor(pts_world / voxel_size).astype(np.int32)
        vox_dict = {}
        # deduplicate voxels while keeping one representative viewing ray
        _, uniq_idx = np.unique(vox, axis=0, return_index=True)
        for idx in uniq_idx:
            key = (int(vox[idx, 0]), int(vox[idx, 1]), int(vox[idx, 2]))
            vox_dict[key] = rays[idx]
        return vox_dict, int(len(xs))

    t_vox, t_px = mask_to_voxels(target_mask)
    o_vox, o_px = mask_to_voxels(obstacle_mask)
    return {
        "target_voxels": t_vox,
        "obstacle_voxels": o_vox,
        "target_pixel_frac": t_px / float(width * height),
        "obstacle_pixel_frac": o_px / float(width * height),
        "cam_pos": cam_pos.copy(),
    }


def observe_cameras_voxels(
    uenv,
    cameras,
    target_geom_ids,
    obstacle_geom_ids,
    width=128,
    height=128,
):
    """
    Merge single-step observations from the specified list of cameras.
    Returns:
      target_voxels: dict[voxel_key -> list of unit ray vectors]
      obstacle_voxels: set[voxel_key]
      target_px_frac: mean target pixel fraction across cameras
    """
    target_voxels = {}
    obstacle_voxels = set()
    px_fracs = []
    for cam in cameras:
        out = backproject_camera_voxels(
            uenv, cam, target_geom_ids, obstacle_geom_ids, width=width, height=height
        )
        px_fracs.append(out["target_pixel_frac"])
        for k, ray in out["target_voxels"].items():
            target_voxels.setdefault(k, []).append(ray)
        obstacle_voxels.update(out["obstacle_voxels"].keys())
    return target_voxels, obstacle_voxels, float(np.mean(px_fracs))


def build_reference_3d_voxel_sets(
    uenv,
    init_state,
    base_fixture_bounds_2d,
    floor_fixture_bounds_2d,
    robot_size,
    target_geom_ids,
    obstacle_geom_ids,
):
    """
    Build ground-truth reachable 3D reference voxel sets for the target fixture
    and nearby collision obstacles by scanning a dense multi-angle ring of
    collision-free poses around the nominal workspace.
    """
    ref_target = set()
    ref_obstacle = set()
    for fwd in [0.0, -0.15, -0.30, -0.50, -0.70]:
        for side in [-0.55, -0.30, -0.15, 0.0, 0.15, 0.30, 0.55]:
            for dyaw_deg in [-50, -25, 0, 25, 50]:
                set_base_local_delta(uenv, init_state, fwd, side, np.deg2rad(dyaw_deg))
                if not check_pose_collision_free(
                    uenv, base_fixture_bounds_2d, floor_fixture_bounds_2d, robot_size
                ):
                    continue
                tv, ov, _ = observe_cameras_voxels(
                    uenv, ONBOARD_CAMERAS, target_geom_ids, obstacle_geom_ids
                )
                ref_target.update(tv.keys())
                ref_obstacle.update(ov)
    restore_sim_state(uenv, init_state)
    return ref_target, ref_obstacle


def compute_parallax_angles_deg(voxel_rays_dict):
    """
    For each observed 3D voxel, compute the maximum angular separation (in degrees)
    between viewing rays that observed that voxel.
    Returns (mean_max_angle_deg, p90_max_angle_deg, multi_view_frac).
    """
    if not voxel_rays_dict:
        return 0.0, 0.0, 0.0
    max_angles = []
    multi_count = 0
    for rays in voxel_rays_dict.values():
        if len(rays) < 2:
            max_angles.append(0.0)
            continue
        arr = np.stack(rays, axis=0)  # (K, 3)
        dots = np.clip(arr @ arr.T, -1.0, 1.0)
        angles = np.rad2deg(np.arccos(dots))
        m_ang = float(np.max(angles))
        max_angles.append(m_ang)
        if m_ang >= 5.0:
            multi_count += 1
    return (
        float(np.mean(max_angles)),
        float(np.percentile(max_angles, 90)),
        float(multi_count / len(voxel_rays_dict)),
    )


def sync_frame_stack(env):
    """
    Refresh FrameStackWrapper history after instantaneous pose changes so
    all temporal slots reflect the current pose observation.
    """
    raw_obs = env.env.get_observation() if hasattr(env, "env") else env.get_observation()
    if hasattr(env, "_get_initial_obs_history"):
        env.timestep = 0
        if hasattr(env, "update_obs"):
            env.update_obs(raw_obs, reset=True)
        env.obs_history = env._get_initial_obs_history(init_obs=raw_obs)
        return env._get_stacked_obs_from_history()
    return raw_obs


def query_frozen_policy_probes(model, rollout_model, env, lang_str):
    """
    Zero-render, single-forward-pass probes directly from the frozen bc_xfmr policy:
      - native encoder feature embedding (reusing policy's own visual+proprio encoder)
      - GMM action predictive variance (uncertainty)
      - GMM component dispersion (multimodality / hesitation)
      - wall-clock inference latency (ms)
    """
    obs = sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)
    ob = rollout_model._prepare_observation(obs)
    pnet = model.nets["policy"]

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    with torch.no_grad():
        # 1. Native encoder features on latest timestep: shape (B, D)
        ob_last = {k: v[:, -1] for k, v in ob.items()}
        feats = pnet.nets["encoder"](obs=ob_last, goal=None)
        last_feat = feats[0].detach().cpu().numpy()

        # 2. GMM action distribution from transformer on stacked [B, T, ...]
        dist = pnet.forward_train(
            obs_dict=ob, actions=None, goal_dict=None, low_noise_eval=False
        )
        # dist has batch_shape (B, T), event_shape (ac_dim,)
        var_last = dist.variance[0, -1]  # (ac_dim,)
        gmm_total_var = float(var_last.sum().item())
        gmm_arm_var = float(var_last[:7].sum().item())

        # Mixture component dispersion (variance of component means weighted by probs)
        comp_means = dist.component_distribution.mean[0, -1]  # (M, ac_dim)
        mix_probs = dist.mixture_distribution.probs[0, -1]  # (M,)
        mean_act = (mix_probs[:, None] * comp_means).sum(dim=0)
        mode_disp = float(
            (mix_probs[:, None] * (comp_means - mean_act[None, :]) ** 2).sum().item()
        )
        # Mixture categorical entropy (hesitation across modes)
        mix_entropy = float(
            -(mix_probs * torch.log(mix_probs.clamp(min=1e-8))).sum().item()
        )
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "feat": last_feat,
        "gmm_total_var": gmm_total_var,
        "gmm_arm_var": gmm_arm_var,
        "mode_dispersion": mode_disp,
        "mix_entropy": mix_entropy,
        "latency_ms": latency_ms,
    }


def run_closed_loop_rollout(env, rollout_model, lang_str, horizon=250):
    """
    Run frozen bc_xfmr policy closed-loop from the current env state.
    Returns (success: bool, steps: int).
    """
    obs = sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)

    success = False
    steps = 0
    for step in range(horizon):
        act = rollout_model(obs)
        obs, r, done, info = env.step(act)
        steps = step + 1
        if env.is_success()["task"]:
            success = True
            break
        if done:
            break
    return success, steps
