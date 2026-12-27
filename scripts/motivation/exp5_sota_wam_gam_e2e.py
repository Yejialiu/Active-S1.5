"""
Exp 5: End-to-End SOTA WAM (14 GB GAM) Validation under S2 Coarse Arrival Errors
on Strictly Unseen Held-Out LIBERO-Spatial Tasks (task_ids = 1, 3, 5, 7, 9).

Two clean isolated phases (one MuJoCo EGL context per process, ~7 GB peak VRAM):
  --phase refine  : Sample collision-free S2 arrival poses (small/medium/large) and run
                    closed-loop S1.5 3D-DA3 pose alignment + learned continue gate.
  --phase rollout : Load official released 14 GB GAM spatial WAM policy and execute real
                    closed-loop manipulation rollouts from BOTH s2_pose (S2 Direct) and
                    s15_pose (S2 + S1.5), measuring true end-to-end manipulation SR.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data/yjliu/robot/NWMM")
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
LIBERO_ROOT = GAM_ROOT / "LIBERO"
DEPS_ROOT = GAM_ROOT / ".gam_eval_deps"

for p in (DEPS_ROOT, LIBERO_ROOT, GAM_ROOT / "src", ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(GAM_ROOT / ".libero_config_da3"))
os.environ.setdefault("DA3_ROOT", str(GAM_ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REGIMES = {
    "small": (0.20, 20.0),   # radius_m, yaw_deg
    "medium": (0.35, 45.0),
    "large": (0.50, 90.0),
}
POSE_CKPT = ROOT / "checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt"
GAM_CONFIG = GAM_ROOT / "checkpoints_hf/3da-libero-gam/spatial/config.yaml"
GAM_CKPT = GAM_ROOT / "checkpoints_hf/3da-libero-gam/spatial/gam.pt"


def angle_error_deg(a: float, b: float) -> float:
    return float(math.degrees(abs(math.atan2(math.sin(a - b), math.cos(a - b)))))


def pose_error(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(p[:2] - q[:2])), angle_error_deg(float(p[2]), float(q[2]))


def sample_collision_free_s2_pose(env, default_pose, radius_m, yaw_deg, rng, max_attempts=256):
    """Sample a collision-free S2 coarse arrival pose around default_pose with minimum 50% radius."""
    for _ in range(max_attempts):
        # Annulus [0.55*r, r] so each regime cleanly represents its S2 arrival error tier
        r = radius_m * math.sqrt(rng.uniform(0.30, 1.0))
        theta = rng.uniform(-math.pi, math.pi)
        dyaw = math.radians(rng.uniform(-yaw_deg, yaw_deg))
        cand = np.array(
            [
                float(default_pose[0]) + r * math.cos(theta),
                float(default_pose[1]) + r * math.sin(theta),
                float(default_pose[2]) + dyaw,
            ],
            dtype=np.float32,
        )
        info = env.set_robot_base_world_pose(cand)
        if info.get("collision_free", False):
            return cand
    raise RuntimeError(f"Failed to sample collision-free S2 pose for r={radius_m}, yaw={yaw_deg}")


def run_phase_refine(task_id: int, trials: int, out_path: str, render_gpu: int, seed: int):
    from nwmm.gam_delta_pose import (
        GAMSpatialRGBBackbone,
        apply_robot_delta_to_world,
        load_continue_gate_checkpoint,
        load_delta_pose_checkpoint,
    )
    from robot.evaluation.rollout_env import create_rollout_env_libero
    from robot.modeling.conditioning import TextConditioner
    from scripts.collect_gam_delta_pose_rgb import robot_root_world_pose
    from scripts.train_gam_delta_pose_head import canonical_proprio_7d

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_head, raw_pose_ckpt = load_delta_pose_checkpoint(POSE_CKPT, device)
    pose_head = pose_head.to(device).eval()
    config = dict(raw_pose_ckpt["config"])
    gate = load_continue_gate_checkpoint(raw_pose_ckpt, device)
    gate = gate.to(device).eval()

    cameras = tuple(config.get("cameras", ("robot0_robotview", "robot0_eye_in_hand")))
    scales = torch.tensor(config["target_scales"], dtype=torch.float32, device=device)
    backtrack_scales = (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625)

    text_encoder = TextConditioner(
        encoder_type="t5",
        t5_model=config["task_language_model"],
        proj_dim=int(config.get("language_feature_dim", 768)),
    ).to(device).eval()

    backbone = GAMSpatialRGBBackbone(
        gam_repo_dir=config["gam_root"],
        da3_ckpt_path=config["da3_ckpt"],
        gam_policy_ckpt_path=str(GAM_CKPT),
        level=int(config["gam_da3_level"]),
        output_mode=config["feature_mode"],
        spatial_grid_size=int(config["spatial_grid_size"]),
        spatial_projection_dim=int(config["spatial_projection_dim"]),
        spatial_projection_seed=int(config["seed"]),
    ).to(device).eval()

    env, task_name, init_states = create_rollout_env_libero(
        suite_name="libero_spatial",
        task_id=task_id,
        camera_names=cameras,
        camera_size=224,
        render_gpu_device_id=render_gpu,
        control_freq=20,
        env_image_hflip=True,
        env_image_vflip=True,
        env_image_rotate180=True,
    )

    with torch.inference_mode():
        tokens = text_encoder.encode_tokens([task_name], pad_to=77)
        hidden = tokens["last_hidden_state"]
        mask = tokens["attention_mask"].to(hidden.dtype).unsqueeze(-1)
        task_feat = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)).float()
        if config.get("modality_pre_normalized"):
            task_feat = torch.nn.functional.layer_norm(task_feat, (task_feat.shape[1],))

    p_mean = torch.tensor(config["proprio_mean"], device=device).unsqueeze(0)
    p_std = torch.tensor(config["proprio_std"], device=device).unsqueeze(0)

    def predict(obs: dict) -> tuple[np.ndarray, float]:
        arrays = [np.asarray(obs[f"{cam}_image"], dtype=np.float32) / 255.0 for cam in cameras]
        images = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            feats = backbone(images).reshape(1, len(cameras), -1).flatten(1).float()
        if config.get("modality_pre_normalized"):
            feats = torch.nn.functional.layer_norm(feats, (feats.shape[1],))
        if config.get("include_proprio"):
            live_row = {
                "proprio": {
                    k: np.asarray(obs[k], dtype=np.float32).tolist()
                    for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
                }
            }
            prop = canonical_proprio_7d(live_row).to(device).unsqueeze(0)
            feats = torch.cat((feats, (prop - p_mean) / p_std), dim=1)
        feats = torch.cat((feats, task_feat), dim=1)
        with torch.inference_mode():
            delta = (pose_head(feats) * scales).squeeze(0).cpu().numpy()
            prob = float(torch.sigmoid(gate(feats)).item())
        return delta, prob

    rng = np.random.default_rng(seed + task_id * 1000)
    episodes = []

    for regime_name, (r_m, y_deg) in REGIMES.items():
        for tr in range(trials):
            init_idx = tr % len(init_states)
            env.set_init_state(init_states[init_idx])
            default_pose = robot_root_world_pose(env).copy()
            s2_pose = sample_collision_free_s2_pose(env, default_pose, r_m, y_deg, rng)
            xy0, yaw0 = pose_error(s2_pose, default_pose)

            t0 = time.perf_counter()
            stop_reason = "max_refines"
            n_applied = 0
            for step_idx in range(7):  # min 1, max 6 corrections
                actual = robot_root_world_pose(env)
                obs = env.get_observation()
                delta, gate_prob = predict(obs)
                if step_idx >= 1 and gate_prob < 0.5:
                    stop_reason = "gate"
                    break
                if step_idx >= 6:
                    break
                accepted = False
                for sc in backtrack_scales:
                    cmd = apply_robot_delta_to_world(actual, delta * sc)
                    info = env.set_robot_base_world_pose(cmd)
                    if info.get("collision_free", False):
                        accepted = True
                        n_applied += 1
                        break
                    env.set_robot_base_world_pose(actual)
                if not accepted:
                    stop_reason = "collision_blocked"
                    break

            refine_ms = (time.perf_counter() - t0) * 1000.0
            s15_pose = robot_root_world_pose(env).copy()
            xy1, yaw1 = pose_error(s15_pose, default_pose)

            ep = {
                "task_id": int(task_id),
                "task_name": str(task_name),
                "regime": regime_name,
                "trial": int(tr),
                "init_idx": int(init_idx),
                "default_pose": default_pose.tolist(),
                "s2_pose": s2_pose.tolist(),
                "s15_pose": s15_pose.tolist(),
                "xy_err_init_cm": float(xy0 * 100.0),
                "yaw_err_init_deg": float(yaw0),
                "xy_err_final_cm": float(xy1 * 100.0),
                "yaw_err_final_deg": float(yaw1),
                "n_refine_steps": int(n_applied),
                "refine_ms": float(refine_ms),
                "stop_reason": stop_reason,
            }
            episodes.append(ep)
            print(
                f"[Refine T{task_id} | {regime_name:6s} #{tr}] "
                f"{xy0*100:4.1f}cm/{yaw0:4.1f}deg -> {xy1*100:4.1f}cm/{yaw1:4.1f}deg "
                f"({n_applied} steps, {refine_ms:.0f}ms, {stop_reason})",
                flush=True,
            )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"task_id": task_id, "task_name": task_name, "episodes": episodes}, f, indent=2)
    print(f"Saved {out_path} ({len(episodes)} episodes)", flush=True)


def run_phase_rollout(poses_path: str, out_path: str, render_gpu: int, max_steps: int):
    from omegaconf import OmegaConf
    import eval_libero_unified as ELU

    data = json.load(open(poses_path))
    task_id = int(data["task_id"])
    episodes = data["episodes"]

    # Build official CLI args matching eval_gam_hf_libero_spatial.sh
    parser = ELU.build_arg_parser()
    args = parser.parse_args(
        [
            "--config", str(GAM_CONFIG),
            "--ckpt", str(GAM_CKPT),
            "--stage", "1",
            "--preset", "libero_original_20",
            "--suites", "libero_spatial",
            "--num-trials-per-task", "1",
            "--max-steps", str(max_steps),
            "--num-steps-wait", "10",
            "--action-horizon", "1",
            "--action-repeat", "1",
            "--policy-hz", "20",
            "--history-horizon", "1",
            "--rollout-decode-horizon", "1",
            "--env-control-hz", "20",
            "--camera-size", "256",
            "--render-gpu-device-id", str(render_gpu),
            "--no-registry",
            "--seed", "42",
            "--env-seed", "42",
        ]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        from robot.evaluation.closed_loop_libero_eval import _install_mujoco_glcontext_patch
        _install_mujoco_glcontext_patch(render_gpu)
    except Exception:
        pass

    cfg = OmegaConf.load(args.config)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    policy, policy_info = ELU.load_policy(args, cfg, ckpt, device)
    rollout_action_frame = ELU.resolve_rollout_action_frame(args.action_frame, policy_info)
    policy_info["rollout_action_frame"] = rollout_action_frame
    action_horizon = 1
    policy.active_action_horizon = int(action_horizon)

    raw_cam_keys = ELU.rollout_camera_keys_from_dataset_cfg(
        policy_info.get("dataset_cfg", {}), int(policy_info.get("n_views", 2))
    )
    camera_names = tuple(k[:-6] if k.endswith("_image") else k for k in raw_cam_keys)
    env, task_name, init_states = ELU.create_rollout_env_libero(
        suite_name="libero_spatial",
        task_id=task_id,
        camera_names=camera_names,
        camera_size=args.camera_size,
        render_gpu_device_id=render_gpu,
        control_freq=args.env_control_hz,
        horizon=max_steps + 10,
        camera_depths=False,
        env_image_hflip=bool(
            policy_info.get(
                "libero_hdf5_env_hflip",
                policy_info.get("libero_hdf5_env_rotate180", policy_info.get("libero_hdf5_env_hflip_fix", False)),
            )
        ),
        env_image_rotate180=bool(
            policy_info.get(
                "libero_hdf5_env_rotate180",
                policy_info.get("libero_hdf5_env_hflip_fix", False),
            )
        ),
    )
    action_repeat, _, _ = ELU.resolve_action_repeat(
        args.action_repeat,
        policy_info=policy_info,
        env=env,
        policy_hz_override=args.policy_hz,
    )
    task_desc = ELU.normalize_text_prompt_for_policy(
        task_name, policy_info.get("text_prompt_mode", "raw")
    )

    def rollout_at_pose(init_idx: int, target_world_pose: list[float]) -> tuple[bool, int]:
        # Hook randomize_robot_base_pose so official rollout_episode places robot at exact world pose
        pose_arr = np.asarray(target_world_pose, dtype=np.float32)

        def _fixed_pose(**kwargs):
            info = env.set_robot_base_world_pose(pose_arr)
            return info, env.get_observation()

        env.randomize_robot_base_pose = _fixed_pose
        res = ELU.rollout_episode(
            env=env,
            init_state=init_states[init_idx],
            policy=policy,
            max_steps=max_steps,
            action_horizon=action_horizon,
            action_repeat=action_repeat,
            action_repeat_mode=args.action_repeat_mode,
            num_steps_wait=10,
            camera_size=args.camera_size,
            record_video=False,
            detailed_video=False,
            binarize_gripper=not args.no_binarize_gripper,
            task_desc=task_desc,
            action_frame=rollout_action_frame,
            proprio_orientation=policy_info.get("proprio_orientation", args.proprio_orientation),
            random_base_pose_radius=1.0,  # triggers our _fixed_pose hook cleanly
            random_base_yaw_degrees=0.0,
        )
        return bool(res.get("success", False)), int(res.get("steps", max_steps))

    results = []
    t_all = time.time()
    for ep in episodes:
        s_direct, st_direct = rollout_at_pose(ep["init_idx"], ep["s2_pose"])
        s_s15, st_s15 = rollout_at_pose(ep["init_idx"], ep["s15_pose"])
        rec = dict(ep)
        rec.update(
            {
                "direct_success": int(s_direct),
                "direct_steps": int(st_direct),
                "s15_success": int(s_s15),
                "s15_steps": int(st_s15),
            }
        )
        results.append(rec)
        print(
            f"[WAM GAM T{task_id} | {ep['regime']:6s} #{ep['trial']}] "
            f"err {ep['xy_err_init_cm']:4.1f}cm/{ep['yaw_err_init_deg']:4.1f}° -> "
            f"{ep['xy_err_final_cm']:4.1f}cm/{ep['yaw_err_final_deg']:4.1f}° | "
            f"WAM SR: Direct={int(s_direct)} ({st_direct}st) | S1.5={int(s_s15)} ({st_s15}st)",
            flush=True,
        )

    out_obj = {
        "task_id": task_id,
        "task_name": task_name,
        "elapsed_sec": float(time.time() - t_all),
        "direct_sr": float(np.mean([r["direct_success"] for r in results])),
        "s15_sr": float(np.mean([r["s15_success"] for r in results])),
        "episodes": results,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(
        f"DONE T{task_id} in {out_obj['elapsed_sec']:.1f}s | "
        f"Direct SR={out_obj['direct_sr']*100:.1f}% | S1.5 SR={out_obj['s15_sr']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["refine", "rollout"], required=True)
    p.add_argument("--task-id", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--poses", type=str, default="")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--render-gpu", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument("--seed", type=int, default=20261217)
    a = p.parse_args()
    if a.phase == "refine":
        run_phase_refine(a.task_id, a.trials, a.out, a.render_gpu, a.seed)
    else:
        run_phase_rollout(a.poses, a.out, a.render_gpu, a.max_steps)
