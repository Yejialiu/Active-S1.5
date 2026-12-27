"""
P1-1: Tangential Detour Backtracking on Strictly Unseen Cross-Suite `libero_90`
(Safe target tasks 0, 10, 20, 30, 40 x 5 collision-free S2 poses = 25 episodes).

Addresses the exact P0 bottleneck (20/25 trajectories terminated by straight-line
`collision_blocked` on table corners):
  - When straight-line `delta * scale` is blocked by a fixture, tries tangential
    detour rotations (+/- 25, +/- 50, +/- 75 deg on the XY vector, keeping yaw) and
    pure yaw-first alignment, allowing the robot to slide smoothly around table edges.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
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

POSE_CKPT = ROOT / "checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt"
GAM_CKPT = GAM_ROOT / "checkpoints_hf/3da-libero-gam/spatial/gam.pt"
SAFE_TASKS = [0, 10, 20, 30, 40]


def angle_err_deg(a: float, b: float) -> float:
    return float(math.degrees(abs(math.atan2(math.sin(a - b), math.cos(a - b)))))


def pose_err(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(p[:2] - q[:2])), angle_err_deg(float(p[2]), float(q[2]))


def rotate_xy(delta: np.ndarray, deg: float, scale: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy, dyaw = float(delta[0]) * scale, float(delta[1]) * scale, float(delta[2]) * scale
    return np.array([c * dx - s * dy, s * dx + c * dy, dyaw], dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render-gpu", type=int, default=5)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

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
    pose_head, raw_ckpt = load_delta_pose_checkpoint(POSE_CKPT, device)
    pose_head = pose_head.to(device).eval()
    config = dict(raw_ckpt["config"])
    gate = load_continue_gate_checkpoint(raw_ckpt, device).to(device).eval()

    cameras = tuple(config.get("cameras", ("robot0_robotview", "robot0_eye_in_hand")))
    scales = torch.tensor(config["target_scales"], dtype=torch.float32, device=device)
    straight_scales = (1.0, 0.75, 0.5, 0.25, 0.125)
    detour_angles = (25.0, -25.0, 50.0, -50.0, 75.0, -75.0)
    detour_scales = (0.75, 0.5, 0.25)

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

    p_mean = torch.tensor(config["proprio_mean"], device=device).unsqueeze(0)
    p_std = torch.tensor(config["proprio_std"], device=device).unsqueeze(0)

    records = []
    rng = np.random.default_rng(20261217)  # exact same seed as P0 exp7b!

    for tid in SAFE_TASKS:
        env, task_name, init_states = create_rollout_env_libero(
            suite_name="libero_90",
            task_id=tid,
            camera_names=cameras,
            camera_size=224,
            render_gpu_device_id=args.render_gpu,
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

        def predict(obs):
            arrays = [np.asarray(obs[f"{c}_image"], dtype=np.float32) / 255.0 for c in cameras]
            imgs = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).to(device)
            with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                feats = backbone(imgs).reshape(1, len(cameras), -1).flatten(1).float()
            if config.get("modality_pre_normalized"):
                feats = torch.nn.functional.layer_norm(feats, (feats.shape[1],))
            if config.get("include_proprio"):
                row = {
                    "proprio": {
                        k: np.asarray(obs[k], dtype=np.float32).tolist()
                        for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
                    }
                }
                prop = canonical_proprio_7d(row).to(device).unsqueeze(0)
                feats = torch.cat((feats, (prop - p_mean) / p_std), dim=1)
            feats = torch.cat((feats, task_feat), dim=1)
            with torch.inference_mode():
                delta = (pose_head(feats) * scales).squeeze(0).cpu().numpy()
                prob = float(torch.sigmoid(gate(feats)).item())
            return delta, prob

        for tr in range(args.trials):
            env.set_init_state(init_states[tr % len(init_states)])
            default_pose = robot_root_world_pose(env).copy()

            s2_pose = None
            for _ in range(256):
                r = 0.50 * math.sqrt(rng.uniform(0.15, 1.0))
                th = rng.uniform(-math.pi, math.pi)
                dy = math.radians(rng.uniform(-90.0, 90.0))
                cand = np.array(
                    [default_pose[0] + r * math.cos(th), default_pose[1] + r * math.sin(th), default_pose[2] + dy],
                    dtype=np.float32,
                )
                if env.set_robot_base_world_pose(cand).get("collision_free", False):
                    s2_pose = cand
                    break
            if s2_pose is None:
                continue

            xy0, yaw0 = pose_err(s2_pose, default_pose)
            env.set_robot_base_world_pose(s2_pose)
            stop_reason = "max_refines"
            detours_used = 0

            for step_idx in range(8):
                actual = robot_root_world_pose(env).copy()
                obs = env.get_observation()
                delta, gprob = predict(obs)
                if step_idx >= 1 and gprob < 0.5:
                    stop_reason = "gate"
                    break
                if step_idx >= 7:
                    break

                # 1. Try straight-line scales first
                accepted = False
                for sc in straight_scales:
                    cmd = apply_robot_delta_to_world(actual, delta * sc)
                    if env.set_robot_base_world_pose(cmd).get("collision_free", False):
                        accepted = True
                        break
                    env.set_robot_base_world_pose(actual)

                # 2. P1 Tangential Detour Backtracking when straight line is blocked!
                if not accepted:
                    for sc in detour_scales:
                        for ang in detour_angles:
                            d_rot = rotate_xy(delta, ang, sc)
                            cmd = apply_robot_delta_to_world(actual, d_rot)
                            if env.set_robot_base_world_pose(cmd).get("collision_free", False):
                                accepted = True
                                detours_used += 1
                                break
                            env.set_robot_base_world_pose(actual)
                        if accepted:
                            break

                # 3. Last resort: pure yaw alignment in-place
                if not accepted and abs(float(delta[2])) > math.radians(2.0):
                    d_yaw = np.array([0.0, 0.0, float(delta[2]) * 0.75], dtype=np.float32)
                    cmd = apply_robot_delta_to_world(actual, d_yaw)
                    if env.set_robot_base_world_pose(cmd).get("collision_free", False):
                        accepted = True
                        detours_used += 1
                    else:
                        env.set_robot_base_world_pose(actual)

                if not accepted:
                    stop_reason = "collision_blocked"
                    break

            final_pose = robot_root_world_pose(env).copy()
            xy1, yaw1 = pose_err(final_pose, default_pose)
            records.append(
                {
                    "task_id": tid,
                    "trial": tr,
                    "init_xy_cm": xy0 * 100.0,
                    "init_yaw_deg": yaw0,
                    "final_xy_cm": xy1 * 100.0,
                    "final_yaw_deg": yaw1,
                    "strict": int(xy1 <= 0.05 and yaw1 <= 10.0),
                    "loose": int(xy1 <= 0.10 and yaw1 <= 20.0),
                    "detours_used": detours_used,
                    "stop_reason": stop_reason,
                }
            )
            print(
                f"[P1 Detour T{tid:2d} #{tr}] {xy0*100:4.1f}cm/{yaw0:4.1f}° -> "
                f"{xy1*100:4.1f}cm/{yaw1:4.1f}° (detours={detours_used}, {stop_reason})",
                flush=True,
            )

    summary = {
        "n": len(records),
        "init_xy_cm": float(np.mean([r["init_xy_cm"] for r in records])),
        "init_yaw_deg": float(np.mean([r["init_yaw_deg"] for r in records])),
        "final_xy_cm": float(np.mean([r["final_xy_cm"] for r in records])),
        "final_yaw_deg": float(np.mean([r["final_yaw_deg"] for r in records])),
        "strict_pct": float(np.mean([r["strict"] for r in records]) * 100.0),
        "loose_pct": float(np.mean([r["loose"] for r in records]) * 100.0),
        "collision_blocked_count": int(sum(r["stop_reason"] == "collision_blocked" for r in records)),
        "mean_detours": float(np.mean([r["detours_used"] for r in records])),
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\nP1 SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
