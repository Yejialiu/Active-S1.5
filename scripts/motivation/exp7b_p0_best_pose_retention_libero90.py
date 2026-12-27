"""
P0-3: Best-Pose Retention + OOD-Aware Stop on Strictly Unseen Cross-Suite `libero_90`
(Safe target tasks 0, 10, 20, 30, 40 x 5 collision-free S2 poses = 25 episodes).

Compares on the EXACT SAME 25 unseen cross-suite episodes (zero oracle):
  1. Baseline Greedy Adaptive Refinement (keeps last pose before gate/collision_blocked)
  2. P0 Best-Pose Retention + OOD-Aware Stop (tracks min predicted residual norm across
     visited collision-free poses; stops early on 2 non-improving steps and restores q_best).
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

POSE_CKPT = ROOT / "checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt"
GAM_CKPT = GAM_ROOT / "checkpoints_hf/3da-libero-gam/spatial/gam.pt"
SAFE_TASKS = [0, 10, 20, 30, 40]


def angle_err_deg(a: float, b: float) -> float:
    return float(math.degrees(abs(math.atan2(math.sin(a - b), math.cos(a - b)))))


def pose_err(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(p[:2] - q[:2])), angle_err_deg(float(p[2]), float(q[2]))


def pred_residual_norm(delta: np.ndarray, yaw_weight_m: float = 0.35) -> float:
    return float(np.linalg.norm(delta[:2]) + yaw_weight_m * abs(float(delta[2])))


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

    p_mean = torch.tensor(config["proprio_mean"], device=device).unsqueeze(0)
    p_std = torch.tensor(config["proprio_std"], device=device).unsqueeze(0)

    records = []
    rng = np.random.default_rng(20261217)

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

            # Sample collision-free S2 pose (radius 0.50m, yaw +/- 90 deg)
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

            # Run full 6-step collision-safe rollout and record visited states
            env.set_robot_base_world_pose(s2_pose)
            visited = []
            stop_reason_base = "max_refines"
            best_score = float("inf")
            best_pose = s2_pose.copy()
            non_improve = 0
            p0_stop_pose = None
            p0_stop_reason = "max_refines"

            for step_idx in range(7):
                actual = robot_root_world_pose(env).copy()
                obs = env.get_observation()
                delta, gprob = predict(obs)
                rnorm = pred_residual_norm(delta)
                visited.append((actual, rnorm, gprob))

                if rnorm < best_score - 0.005:
                    best_score = rnorm
                    best_pose = actual.copy()
                    non_improve = 0
                else:
                    if step_idx >= 1:
                        non_improve += 1

                if p0_stop_pose is None and step_idx >= 1 and (gprob < 0.5 or non_improve >= 2):
                    p0_stop_pose = best_pose.copy()
                    p0_stop_reason = "gate" if gprob < 0.5 else "ood_non_improve"

                if step_idx >= 1 and gprob < 0.5:
                    stop_reason_base = "gate"
                    break
                if step_idx >= 6:
                    break

                accepted = False
                for sc in backtrack_scales:
                    cmd = apply_robot_delta_to_world(actual, delta * sc)
                    if env.set_robot_base_world_pose(cmd).get("collision_free", False):
                        accepted = True
                        break
                    env.set_robot_base_world_pose(actual)
                if not accepted:
                    stop_reason_base = "collision_blocked"
                    break

            base_pose = visited[-1][0]
            if p0_stop_pose is None:
                p0_stop_pose = best_pose.copy()
                p0_stop_reason = "best_retained_" + stop_reason_base

            b_xy, b_yaw = pose_err(base_pose, default_pose)
            p_xy, p_yaw = pose_err(p0_stop_pose, default_pose)
            records.append(
                {
                    "task_id": tid,
                    "trial": tr,
                    "init_xy_cm": xy0 * 100.0,
                    "init_yaw_deg": yaw0,
                    "base_xy_cm": b_xy * 100.0,
                    "base_yaw_deg": b_yaw,
                    "base_strict": int(b_xy <= 0.05 and b_yaw <= 10.0),
                    "base_loose": int(b_xy <= 0.10 and b_yaw <= 20.0),
                    "p0_xy_cm": p_xy * 100.0,
                    "p0_yaw_deg": p_yaw,
                    "p0_strict": int(p_xy <= 0.05 and p_yaw <= 10.0),
                    "p0_loose": int(p_xy <= 0.10 and p_yaw <= 20.0),
                    "base_stop": stop_reason_base,
                    "p0_stop": p0_stop_reason,
                }
            )
            print(
                f"[libero_90 T{tid:2d} #{tr}] init={xy0*100:4.1f}cm/{yaw0:4.1f}° | "
                f"Base={b_xy*100:4.1f}cm/{b_yaw:4.1f}° | P0-Retain={p_xy*100:4.1f}cm/{p_yaw:4.1f}° ({p0_stop_reason})",
                flush=True,
            )

    summary = {
        "n": len(records),
        "init_xy_cm": float(np.mean([r["init_xy_cm"] for r in records])),
        "init_yaw_deg": float(np.mean([r["init_yaw_deg"] for r in records])),
        "base_xy_cm": float(np.mean([r["base_xy_cm"] for r in records])),
        "base_yaw_deg": float(np.mean([r["base_yaw_deg"] for r in records])),
        "base_strict_pct": float(np.mean([r["base_strict"] for r in records]) * 100.0),
        "base_loose_pct": float(np.mean([r["base_loose"] for r in records]) * 100.0),
        "p0_xy_cm": float(np.mean([r["p0_xy_cm"] for r in records])),
        "p0_yaw_deg": float(np.mean([r["p0_yaw_deg"] for r in records])),
        "p0_strict_pct": float(np.mean([r["p0_strict"] for r in records]) * 100.0),
        "p0_loose_pct": float(np.mean([r["p0_loose"] for r in records]) * 100.0),
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
