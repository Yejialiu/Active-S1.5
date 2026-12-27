"""Evaluate learned-gate adaptive GAM RGB base-pose refinement in LIBERO."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nwmm.gam_delta_pose import (  # noqa: E402
    GAMSpatialRGBBackbone,
    apply_robot_delta_to_world,
    load_continue_gate_checkpoint,
    load_delta_pose_checkpoint,
)
from nwmm.gam_future_scorer import GAMFutureLatentScorer  # noqa: E402
from nwmm.pose_world_model import build_pose_world_model  # noqa: E402
from nwmm.success_critic import build_success_critic  # noqa: E402
from scripts.train_gam_delta_pose_head import canonical_proprio_7d  # noqa: E402
from scripts.collect_gam_delta_pose_rgb import robot_root_world_pose  # noqa: E402
from scripts.train_gam_delta_pose_head import load_rows  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def angle_error(first: float, second: float) -> float:
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


def pose_error(pose: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    return (
        float(np.linalg.norm(pose[:2] - target[:2])),
        float(math.degrees(angle_error(float(pose[2]), float(target[2])))),
    )


def robot_delta_norm(delta: np.ndarray, yaw_weight_m: float) -> float:
    delta = np.asarray(delta, dtype=np.float32).reshape(3)
    return float(np.linalg.norm(delta[:2]) + float(yaw_weight_m) * abs(float(delta[2])))


def parse_float_tuple(text: str) -> tuple[float, ...]:
    return tuple(float(value) for value in text.split(",") if value.strip())


def make_candidate_deltas(
    predicted_delta: np.ndarray,
    *,
    delta_scales: tuple[float, ...],
    lateral_offsets: tuple[float, ...],
    yaw_offsets: tuple[float, ...],
) -> list[dict]:
    predicted_delta = np.asarray(predicted_delta, dtype=np.float32).reshape(3)
    candidates = [
        {
            "source": "current",
            "delta_robot": np.zeros(3, dtype=np.float32),
            "proposal_scale": 0.0,
            "lateral_offset_m": 0.0,
            "yaw_offset_rad": 0.0,
        }
    ]
    for scale in delta_scales:
        scaled = predicted_delta * float(scale)
        candidates.append(
            {
                "source": "delta_prior",
                "delta_robot": scaled.astype(np.float32),
                "proposal_scale": float(scale),
                "lateral_offset_m": 0.0,
                "yaw_offset_rad": 0.0,
            }
        )
        for lateral in lateral_offsets:
            if lateral == 0.0:
                continue
            perturbed = scaled.copy()
            perturbed[1] += float(lateral)
            candidates.append(
                {
                    "source": "lateral_perturb",
                    "delta_robot": perturbed.astype(np.float32),
                    "proposal_scale": float(scale),
                    "lateral_offset_m": float(lateral),
                    "yaw_offset_rad": 0.0,
                }
            )
        for yaw in yaw_offsets:
            if yaw == 0.0:
                continue
            perturbed = scaled.copy()
            perturbed[2] += float(yaw)
            candidates.append(
                {
                    "source": "yaw_perturb",
                    "delta_robot": perturbed.astype(np.float32),
                    "proposal_scale": float(scale),
                    "lateral_offset_m": 0.0,
                    "yaw_offset_rad": float(yaw),
                }
            )
    return candidates


def sensing_score(
    *,
    continue_probability: float,
    predicted_delta: np.ndarray,
    motion_delta: np.ndarray,
    yaw_weight_m: float,
    gate_weight: float,
    residual_weight: float,
    motion_weight: float,
) -> float:
    residual = robot_delta_norm(predicted_delta, yaw_weight_m)
    motion = robot_delta_norm(motion_delta, yaw_weight_m)
    return float(
        -float(gate_weight) * float(continue_probability)
        -float(residual_weight) * residual
        -float(motion_weight) * motion
    )


def imagined_candidate_scores(
    critic,
    image: np.ndarray,
    candidate_deltas: np.ndarray,
    device: torch.device,
    image_size: int | None = None,
) -> np.ndarray:
    """Score future base motions from the current RGB, without future rendering."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("WM critic image must have shape [H,W,3]")
    deltas = np.asarray(candidate_deltas, dtype=np.float32)
    if deltas.ndim != 2 or deltas.shape[1] != 3:
        raise ValueError("candidate_deltas must have shape [N,3]")
    image_tensor = torch.from_numpy(
        (image.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
    )[None].to(device)
    if image_size is not None and image_tensor.shape[-2:] != (image_size, image_size):
        image_tensor = torch.nn.functional.interpolate(
            image_tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
    delta_tensor = torch.from_numpy(deltas)[None].to(device)
    with torch.inference_mode():
        scores = critic.score(image_tensor, delta_tensor)[0]
    return scores.detach().float().cpu().numpy()


def jepa_pose_candidate_scores(
    pose_jepa,
    image: np.ndarray,
    candidate_deltas: np.ndarray,
    device: torch.device,
    image_size: int | None = None,
    theta_weight: float = 0.25,
    latent_weight: float = 0.05,
) -> np.ndarray:
    """Score candidate motions from the current RGB using pose-JEPA latents."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Pose-JEPA image must have shape [H,W,3]")
    deltas = np.asarray(candidate_deltas, dtype=np.float32)
    if deltas.ndim != 2 or deltas.shape[1] != 3:
        raise ValueError("candidate_deltas must have shape [N,3]")
    image_tensor = torch.from_numpy(
        (image.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
    )[None].to(device)
    if image_size is not None and image_tensor.shape[-2:] != (image_size, image_size):
        image_tensor = torch.nn.functional.interpolate(
            image_tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
    delta_tensor = torch.from_numpy(deltas)[None].to(device)
    with torch.inference_mode():
        scores = pose_jepa.score_candidates(
            image_tensor,
            delta_tensor,
            theta_weight=theta_weight,
            latent_weight=latent_weight,
        )[0]
    return scores.detach().float().cpu().numpy()


def summarize_scores(records: list[dict]) -> dict[str, float]:
    selected = [
        candidate
        for row in records
        for step in row["trajectory"]
        for candidate in step.get("candidate_sensing", [])
        if candidate.get("selected")
    ]
    if not selected:
        return {}
    scores = np.asarray([candidate["score"] for candidate in selected], dtype=np.float32)
    summary = {
        "selected_candidate_score_mean": float(scores.mean()),
        "selected_candidate_score_median": float(np.median(scores)),
    }
    if all("continue_probability" in candidate for candidate in selected):
        gates = np.asarray(
            [candidate["continue_probability"] for candidate in selected], dtype=np.float32
        )
        summary["selected_candidate_continue_probability_mean"] = float(gates.mean())
    if all("predicted_residual_norm" in candidate for candidate in selected):
        residuals = np.asarray(
            [candidate["predicted_residual_norm"] for candidate in selected], dtype=np.float32
        )
        summary["selected_candidate_predicted_residual_norm_mean"] = float(residuals.mean())
    return summary


def grouped_accuracy(records: list[dict]) -> dict[str, float]:
    initial_xy = np.asarray([row["trajectory"][0]["xy_error_m"] for row in records])
    initial_yaw = np.asarray([row["trajectory"][0]["yaw_error_deg"] for row in records])
    xy = np.asarray([row["final_xy_m"] for row in records])
    yaw = np.asarray([row["final_yaw_deg"] for row in records])
    return {
        "num_samples": len(records),
        "initial_xy_mean_m": float(initial_xy.mean()),
        "xy_mean_m": float(xy.mean()),
        "initial_yaw_mean_deg": float(initial_yaw.mean()),
        "yaw_mean_deg": float(yaw.mean()),
        "xy_improved_fraction": float(np.mean(xy < initial_xy)),
        "yaw_improved_fraction": float(np.mean(yaw < initial_yaw)),
        "initial_within_5cm_10deg": float(
            np.mean((initial_xy <= 0.05) & (initial_yaw <= 10.0))
        ),
        "within_5cm_10deg": float(np.mean((xy <= 0.05) & (yaw <= 10.0))),
        "within_10cm_20deg": float(np.mean((xy <= 0.10) & (yaw <= 20.0))),
        "mean_refines": float(np.mean([row["num_refines"] for row in records])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--generalization-split",
        choices=["seen_task", "heldout_task"],
        default=None,
        help="Optionally evaluate only seen or held-out tasks from a multi-task manifest",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-indices", default=None, help="Optional comma-separated manifest indices")
    parser.add_argument("--samples-per-task", type=int, default=None)
    parser.add_argument("--max-refines", type=int, default=6)
    parser.add_argument("--min-refines", type=int, default=1)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument(
        "--selector",
        choices=["delta", "wm_sensing", "wm_imagined", "wm_jepa_pose", "wm_gam_future"],
        default="delta",
        help=(
            "delta keeps the original controller; wm_sensing scores simulator-rendered "
            "candidate views; wm_imagined scores every delta from the current RGB only; "
            "wm_jepa_pose scores candidate deltas with a pose-JEPA world model; "
            "wm_gam_future scores candidate deltas with GAM's native future_predictor."
        ),
    )
    parser.add_argument(
        "--wm-critic-checkpoint",
        default=None,
        help="CandidateSuccessCritic checkpoint required by --selector wm_imagined.",
    )
    parser.add_argument(
        "--wm-camera",
        default="robot0_robotview",
        help="Current observation camera used by imagined WM / pose-JEPA scoring.",
    )
    parser.add_argument("--wm-motion-weight", type=float, default=0.0)
    parser.add_argument(
        "--wm-gam-score-mode",
        choices=["latent_change", "progress", "value", "hybrid", "value_fallback"],
        default="progress",
        help="GAM future score. progress avoids the no-op optimum; latent_change is diagnostic.",
    )
    parser.add_argument("--wm-gam-hybrid-progress-weight", type=float, default=0.5)
    parser.add_argument("--wm-gam-value-fallback-margin", type=float, default=0.01)
    parser.add_argument(
        "--wm-gam-value-checkpoint",
        default=None,
        help="Trained GAMFutureValueHead checkpoint required by --wm-gam-score-mode value.",
    )
    parser.add_argument(
        "--wm-gam-finetuned-predictor",
        default=None,
        help="Optional rendered-future-latent fine-tuned GAM future_predictor checkpoint.",
    )
    parser.add_argument(
        "--wm-jepa-checkpoint",
        default=None,
        help="ImagePoseJEPAWorldModel checkpoint required by --selector wm_jepa_pose.",
    )
    parser.add_argument("--wm-jepa-theta-weight", type=float, default=0.25)
    parser.add_argument("--wm-jepa-latent-weight", type=float, default=0.05)
    parser.add_argument("--wm-gam-repo-dir", default="vendor/Geometric-Action-Model")
    parser.add_argument(
        "--wm-gam-config",
        default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml",
    )
    parser.add_argument(
        "--wm-gam-checkpoint",
        default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt",
    )
    parser.add_argument(
        "--wm-gam-da3-checkpoint",
        default="vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth",
    )
    parser.add_argument(
        "--collision-backtrack-scales",
        default="1.0,0.75,0.5,0.25,0.125,0.0625",
        help="Comma-separated delta scales tried during endpoint collision checking",
    )
    parser.add_argument(
        "--sensing-delta-scales",
        default="1.0,0.75,0.5,0.25,0.125",
        help="Comma-separated pose-head delta scales used as WM-sensing candidates",
    )
    parser.add_argument(
        "--sensing-lateral-offsets-m",
        default="-0.05,0.05",
        help="Comma-separated robot-frame lateral offsets around each scaled proposal",
    )
    parser.add_argument(
        "--sensing-yaw-offsets-degrees",
        default="-10,10",
        help="Comma-separated yaw offsets around each scaled proposal",
    )
    parser.add_argument("--sensing-yaw-weight-m", type=float, default=0.15)
    parser.add_argument("--sensing-gate-weight", type=float, default=1.0)
    parser.add_argument("--sensing-residual-weight", type=float, default=1.0)
    parser.add_argument("--sensing-motion-weight", type=float, default=0.15)
    parser.add_argument("--sensing-score-min-improvement", type=float, default=0.01)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    args = parser.parse_args()
    backtrack_scales = parse_float_tuple(args.collision_backtrack_scales)
    if not backtrack_scales or any(not 0.0 < value <= 1.0 for value in backtrack_scales):
        raise ValueError("Collision backtrack scales must be in (0, 1]")
    sensing_delta_scales = parse_float_tuple(args.sensing_delta_scales)
    sensing_lateral_offsets = parse_float_tuple(args.sensing_lateral_offsets_m)
    sensing_yaw_offsets = tuple(
        math.radians(value) for value in parse_float_tuple(args.sensing_yaw_offsets_degrees)
    )
    if not sensing_delta_scales:
        raise ValueError("At least one sensing delta scale is required")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_head, checkpoint = load_delta_pose_checkpoint(args.checkpoint, device)
    gate = load_continue_gate_checkpoint(checkpoint, device)
    wm_critic = None
    wm_critic_config = None
    pose_jepa = None
    pose_jepa_config = None
    wm_gam_future = None
    wm_gam_value_config = None
    wm_gam_finetune_config = None
    if args.selector == "wm_imagined":
        if not args.wm_critic_checkpoint:
            raise ValueError("--selector wm_imagined requires --wm-critic-checkpoint")
        wm_checkpoint = torch.load(args.wm_critic_checkpoint, map_location="cpu")
        wm_critic_config = wm_checkpoint.get("config", {})
        wm_critic = build_success_critic(wm_critic_config).to(device)
        wm_critic.load_state_dict(wm_checkpoint["model_state_dict"])
        wm_critic.eval()
    if args.selector == "wm_jepa_pose":
        if not args.wm_jepa_checkpoint:
            raise ValueError("--selector wm_jepa_pose requires --wm-jepa-checkpoint")
        pose_jepa_checkpoint = torch.load(args.wm_jepa_checkpoint, map_location="cpu")
        pose_jepa_config = pose_jepa_checkpoint.get("config", {})
        pose_jepa = build_pose_world_model(pose_jepa_config).to(device)
        pose_jepa.load_state_dict(pose_jepa_checkpoint["model_state_dict"])
        pose_jepa.eval()
    if args.selector == "wm_gam_future":
        wm_gam_future = GAMFutureLatentScorer(
            repo_dir=args.wm_gam_repo_dir,
            config_path=args.wm_gam_config,
            checkpoint_path=args.wm_gam_checkpoint,
            da3_ckpt_path=args.wm_gam_da3_checkpoint,
            device=device,
        ).to(device)
        if args.wm_gam_finetuned_predictor:
            wm_gam_finetune_config = wm_gam_future.load_finetuned_future_predictor(
                args.wm_gam_finetuned_predictor
            )
        if args.wm_gam_score_mode in {"value", "hybrid", "value_fallback"}:
            if not args.wm_gam_value_checkpoint:
                raise ValueError("--wm-gam-score-mode value requires --wm-gam-value-checkpoint")
            wm_gam_value_config = wm_gam_future.load_value_head(args.wm_gam_value_checkpoint)
    config = checkpoint["config"]
    manifest = Path(config["manifest"]).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else manifest.parent
    rows = [row for row in load_rows(data_dir / "manifest.jsonl") if row["split"] == args.split]
    if args.generalization_split is not None:
        rows = [
            row
            for row in rows
            if row.get("generalization_split") == args.generalization_split
        ]
        if not rows:
            raise ValueError(
                f"No {args.split} rows match generalization split "
                f"{args.generalization_split}"
            )
    if args.sample_indices:
        requested_indices = {int(value) for value in args.sample_indices.split(",") if value.strip()}
        rows = [row for row in rows if int(row["sample_index"]) in requested_indices]
        found_indices = {int(row["sample_index"]) for row in rows}
        if found_indices != requested_indices:
            raise ValueError(f"Requested sample indices not in split: {requested_indices - found_indices}")
    if args.samples_per_task is not None:
        limited_rows = []
        task_counts: Counter = Counter()
        for row in rows:
            key = (row.get("suite"), int(row.get("task_id", -1)))
            if task_counts[key] < args.samples_per_task:
                limited_rows.append(row)
                task_counts[key] += 1
        rows = limited_rows
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    metadata = json.loads((data_dir / "metadata.json").read_text())
    cameras = tuple(config["cameras"])
    checkpoint_map = config.get("gam_policy_ckpt_map") or {}
    backbone = None
    loaded_checkpoint_path = None
    scales = torch.tensor(config["target_scales"], dtype=torch.float32, device=device)
    text_encoder = None
    text_feature_cache = {}
    if config.get("task_language_model"):
        from robot.modeling.conditioning import TextConditioner

        text_encoder = TextConditioner(
            encoder_type="t5",
            t5_model=config["task_language_model"],
            proj_dim=int(config.get("language_feature_dim", 768)),
        ).to(device).eval()

    def language_feature(task_name: str) -> torch.Tensor | None:
        if text_encoder is None:
            return None
        if task_name not in text_feature_cache:
            with torch.inference_mode():
                tokens = text_encoder.encode_tokens([task_name], pad_to=77)
                hidden = tokens["last_hidden_state"]
                mask = tokens["attention_mask"].to(hidden.dtype).unsqueeze(-1)
                text_feature_cache[task_name] = (
                    (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
                ).float()
        return text_feature_cache[task_name]

    def load_backbone(suite: str) -> GAMSpatialRGBBackbone:
        nonlocal backbone, loaded_checkpoint_path
        checkpoint_path = checkpoint_map.get(suite, config["gam_policy_ckpt"])
        if backbone is not None and loaded_checkpoint_path == checkpoint_path:
            return backbone
        if backbone is not None:
            del backbone
            backbone = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"loading GAM backbone for {suite}: {checkpoint_path}", flush=True)
        backbone = GAMSpatialRGBBackbone(
            gam_repo_dir=config["gam_root"],
            da3_ckpt_path=config["da3_ckpt"],
            gam_policy_ckpt_path=checkpoint_path,
            level=int(config["gam_da3_level"]),
            output_mode=config["feature_mode"],
            spatial_grid_size=int(config["spatial_grid_size"]),
            spatial_projection_dim=int(config["spatial_projection_dim"]),
            spatial_projection_seed=int(config["seed"]),
        ).to(device).eval()
        loaded_checkpoint_path = checkpoint_path
        return backbone

    def predict(obs: dict, suite: str, task_name: str) -> tuple[np.ndarray, float]:
        arrays = [np.asarray(obs[f"{camera}_image"], dtype=np.float32) / 255.0 for camera in cameras]
        images = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).to(device)
        active_backbone = load_backbone(suite)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            features = active_backbone(images).reshape(1, len(cameras), -1).flatten(1).float()
        if config.get("modality_pre_normalized"):
            features = torch.nn.functional.layer_norm(features, (features.shape[1],))
        if config.get("include_proprio"):
            live_row = {
                "proprio": {
                    key: np.asarray(obs[key], dtype=np.float32).tolist()
                    for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
                }
            }
            proprio = canonical_proprio_7d(live_row).to(device).unsqueeze(0)
            mean = torch.tensor(config["proprio_mean"], device=device).unsqueeze(0)
            std = torch.tensor(config["proprio_std"], device=device).unsqueeze(0)
            features = torch.cat((features, (proprio - mean) / std), dim=1)
        task_feature = language_feature(task_name)
        if task_feature is not None:
            if config.get("modality_pre_normalized"):
                task_feature = torch.nn.functional.layer_norm(
                    task_feature, (task_feature.shape[1],)
                )
            features = torch.cat((features, task_feature), dim=1)
        with torch.inference_mode():
            delta = (pose_head(features) * scales).squeeze(0)
            probability = torch.sigmoid(gate(features)).item()
        return delta.cpu().numpy(), float(probability)

    def evaluate_sensing_candidates(
        env,
        *,
        current_pose: np.ndarray,
        predicted_delta: np.ndarray,
        suite: str,
        task_name: str,
    ) -> tuple[list[dict], int | None]:
        candidates = make_candidate_deltas(
            predicted_delta,
            delta_scales=sensing_delta_scales,
            lateral_offsets=sensing_lateral_offsets,
            yaw_offsets=sensing_yaw_offsets,
        )
        sensed = []
        best_index = None
        best_score = -float("inf")
        current_score = None
        for candidate_index, candidate in enumerate(candidates):
            motion_delta = np.asarray(candidate["delta_robot"], dtype=np.float32)
            candidate_pose = apply_robot_delta_to_world(current_pose, motion_delta)
            pose_info = env.set_robot_base_world_pose(candidate_pose)
            record = {
                "candidate_index": candidate_index,
                "source": candidate["source"],
                "proposal_scale": candidate["proposal_scale"],
                "lateral_offset_m": candidate["lateral_offset_m"],
                "yaw_offset_deg": math.degrees(float(candidate["yaw_offset_rad"])),
                "motion_delta_robot": motion_delta.tolist(),
                "world_pose": candidate_pose.tolist(),
                "collision_free": bool(pose_info["collision_free"]),
                "selected": False,
            }
            if pose_info["collision_free"]:
                candidate_delta, candidate_gate = predict(env.get_observation(), suite, task_name)
                score = sensing_score(
                    continue_probability=candidate_gate,
                    predicted_delta=candidate_delta,
                    motion_delta=motion_delta,
                    yaw_weight_m=args.sensing_yaw_weight_m,
                    gate_weight=args.sensing_gate_weight,
                    residual_weight=args.sensing_residual_weight,
                    motion_weight=args.sensing_motion_weight,
                )
                record.update(
                    {
                        "predicted_delta_robot": candidate_delta.tolist(),
                        "continue_probability": float(candidate_gate),
                        "predicted_residual_norm": robot_delta_norm(
                            candidate_delta, args.sensing_yaw_weight_m
                        ),
                        "motion_norm": robot_delta_norm(motion_delta, args.sensing_yaw_weight_m),
                        "score": score,
                    }
                )
                if candidate["source"] == "current":
                    current_score = score
                if score > best_score:
                    best_score = score
                    best_index = candidate_index
            sensed.append(record)
            env.set_robot_base_world_pose(current_pose)
        if best_index is not None and current_score is not None:
            best_record = sensed[best_index]
            best_record["score_improvement_over_current"] = float(
                best_record["score"] - current_score
            )
            best_record["selected"] = True
        return sensed, best_index

    def evaluate_imagined_candidates(
        obs: dict,
        *,
        current_pose: np.ndarray,
        predicted_delta: np.ndarray,
    ) -> tuple[list[dict], int]:
        candidates = make_candidate_deltas(
            predicted_delta,
            delta_scales=sensing_delta_scales,
            lateral_offsets=sensing_lateral_offsets,
            yaw_offsets=sensing_yaw_offsets,
        )
        deltas = np.stack([candidate["delta_robot"] for candidate in candidates])
        camera_key = f"{args.wm_camera}_image"
        if camera_key not in obs:
            raise KeyError(f"WM camera observation is unavailable: {camera_key}")
        wm_scores = imagined_candidate_scores(
            wm_critic,
            obs[camera_key],
            deltas,
            device,
            image_size=int(wm_critic_config.get("image_size", 224)),
        )
        sensed = []
        for candidate_index, (candidate, wm_score) in enumerate(zip(candidates, wm_scores)):
            motion_delta = np.asarray(candidate["delta_robot"], dtype=np.float32)
            motion_norm = robot_delta_norm(motion_delta, args.sensing_yaw_weight_m)
            score = float(wm_score) - args.wm_motion_weight * motion_norm
            sensed.append(
                {
                    "candidate_index": candidate_index,
                    "source": candidate["source"],
                    "proposal_scale": candidate["proposal_scale"],
                    "lateral_offset_m": candidate["lateral_offset_m"],
                    "yaw_offset_deg": math.degrees(float(candidate["yaw_offset_rad"])),
                    "motion_delta_robot": motion_delta.tolist(),
                    "world_pose": apply_robot_delta_to_world(current_pose, motion_delta).tolist(),
                    "wm_success_probability": float(wm_score),
                    "motion_norm": motion_norm,
                    "score": score,
                    "selected": False,
                    "score_source": "current_rgb_candidate_conditioned_wm",
                }
            )
        best_index = int(np.argmax([candidate["score"] for candidate in sensed]))
        current_score = sensed[0]["score"]
        sensed[best_index]["selected"] = True
        sensed[best_index]["score_improvement_over_current"] = float(
            sensed[best_index]["score"] - current_score
        )
        return sensed, best_index

    def evaluate_jepa_pose_candidates(
        obs: dict,
        *,
        current_pose: np.ndarray,
        predicted_delta: np.ndarray,
    ) -> tuple[list[dict], int]:
        if pose_jepa is None or pose_jepa_config is None:
            raise RuntimeError("Pose-JEPA selector was not initialized")
        candidates = make_candidate_deltas(
            predicted_delta,
            delta_scales=sensing_delta_scales,
            lateral_offsets=sensing_lateral_offsets,
            yaw_offsets=sensing_yaw_offsets,
        )
        deltas = np.stack([candidate["delta_robot"] for candidate in candidates])
        camera_key = f"{args.wm_camera}_image"
        if camera_key not in obs:
            raise KeyError(f"Pose-JEPA camera observation is unavailable: {camera_key}")
        jepa_scores = jepa_pose_candidate_scores(
            pose_jepa,
            obs[camera_key],
            deltas,
            device,
            image_size=int(pose_jepa_config.get("image_size", 224)),
            theta_weight=args.wm_jepa_theta_weight,
            latent_weight=args.wm_jepa_latent_weight,
        )
        sensed = []
        for candidate_index, (candidate, jepa_score) in enumerate(zip(candidates, jepa_scores)):
            motion_delta = np.asarray(candidate["delta_robot"], dtype=np.float32)
            motion_norm = robot_delta_norm(motion_delta, args.sensing_yaw_weight_m)
            score = float(jepa_score) - args.wm_motion_weight * motion_norm
            sensed.append(
                {
                    "candidate_index": candidate_index,
                    "source": candidate["source"],
                    "proposal_scale": candidate["proposal_scale"],
                    "lateral_offset_m": candidate["lateral_offset_m"],
                    "yaw_offset_deg": math.degrees(float(candidate["yaw_offset_rad"])),
                    "motion_delta_robot": motion_delta.tolist(),
                    "world_pose": apply_robot_delta_to_world(current_pose, motion_delta).tolist(),
                    "wm_jepa_pose_score": float(jepa_score),
                    "motion_norm": motion_norm,
                    "score": score,
                    "selected": False,
                    "score_source": "current_rgb_pose_jepa_candidate_delta",
                }
            )
        best_index = int(np.argmax([candidate["score"] for candidate in sensed]))
        current_score = sensed[0]["score"]
        sensed[best_index]["selected"] = True
        sensed[best_index]["score_improvement_over_current"] = float(
            sensed[best_index]["score"] - current_score
        )
        return sensed, best_index

    def evaluate_gam_future_candidates(
        obs: dict,
        *,
        current_pose: np.ndarray,
        predicted_delta: np.ndarray,
        task_name: str,
    ) -> tuple[list[dict], int]:
        if wm_gam_future is None:
            raise RuntimeError("GAM future predictor selector was not initialized")
        candidates = make_candidate_deltas(
            predicted_delta,
            delta_scales=sensing_delta_scales,
            lateral_offsets=sensing_lateral_offsets,
            yaw_offsets=sensing_yaw_offsets,
        )
        deltas = np.stack([candidate["delta_robot"] for candidate in candidates])
        camera_key = f"{args.wm_camera}_image"
        if camera_key not in obs:
            raise KeyError(f"GAM future camera observation is unavailable: {camera_key}")
        image = torch.from_numpy(
            (np.asarray(obs[camera_key], dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()
        )[None, None].to(device)
        with torch.inference_mode():
            gam_scores = wm_gam_future.score(
                image,
                torch.from_numpy(deltas),
                prompts=[task_name],
                score_mode=args.wm_gam_score_mode,
                hybrid_progress_weight=args.wm_gam_hybrid_progress_weight,
                value_fallback_margin=args.wm_gam_value_fallback_margin,
            )
        sensed = []
        for candidate_index, (candidate, gam_score) in enumerate(zip(candidates, gam_scores.detach().cpu().tolist())):
            motion_delta = np.asarray(candidate["delta_robot"], dtype=np.float32)
            motion_norm = robot_delta_norm(motion_delta, args.sensing_yaw_weight_m)
            score = float(gam_score) - args.wm_motion_weight * motion_norm
            sensed.append(
                {
                    "candidate_index": candidate_index,
                    "source": candidate["source"],
                    "proposal_scale": candidate["proposal_scale"],
                    "lateral_offset_m": candidate["lateral_offset_m"],
                    "yaw_offset_deg": math.degrees(float(candidate["yaw_offset_rad"])),
                    "motion_delta_robot": motion_delta.tolist(),
                    "world_pose": apply_robot_delta_to_world(current_pose, motion_delta).tolist(),
                    "wm_gam_future_score": float(gam_score),
                    "motion_norm": motion_norm,
                    "score": score,
                    "selected": False,
                    "score_source": f"current_rgb_gam_future_predictor_{args.wm_gam_score_mode}_candidate_delta",
                }
            )
        best_index = int(np.argmax([candidate["score"] for candidate in sensed]))
        current_score = sensed[0]["score"]
        sensed[best_index]["selected"] = True
        sensed[best_index]["score_improvement_over_current"] = float(
            sensed[best_index]["score"] - current_score
        )
        return sensed, best_index

    records = []
    grouped_rows: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        key = (
            str(row.get("suite", metadata.get("suite"))),
            int(row.get("task_id", metadata.get("task_id", 0))),
            int(row.get("init_state_index", metadata.get("init_state_index", 0))),
        )
        grouped_rows.setdefault(key, []).append(row)
    processed = 0
    task_names = []
    for (suite, task_id, init_state_index), task_rows in grouped_rows.items():
        env, task_name, init_states = create_rollout_env_libero(
            suite_name=suite,
            task_id=task_id,
            camera_names=cameras,
            camera_size=int(metadata["camera_size"]),
            render_gpu_device_id=args.render_gpu_device_id,
            control_freq=20,
            env_image_hflip=True,
            env_image_vflip=True,
            env_image_rotate180=True,
        )
        task_names.append(task_name)
        try:
            env.set_init_state(init_states[init_state_index % len(init_states)])
            for row in task_rows:
                target = np.asarray(row["default_world_pose"], dtype=np.float32)
                current = np.asarray(row["current_world_pose"], dtype=np.float32)
                initial_info = env.set_robot_base_world_pose(current)
                if not initial_info["collision_free"]:
                    raise ValueError(
                        "Evaluation manifest contains a colliding initial pose: "
                        f"sample={row['sample_index']} suite={suite} task={task_id} "
                        f"details={initial_info}"
                    )
                trajectory = []
                collision_free = [bool(initial_info["collision_free"])]
                rejected_collision_candidates = 0
                stop_reason = "max_refines"
                for refine_index in range(args.max_refines + 1):
                    actual = robot_root_world_pose(env)
                    xy_error, yaw_error = pose_error(actual, target)
                    obs = env.get_observation()
                    delta, gate_probability = predict(obs, suite, task_name)
                    predicted_delta_norm = robot_delta_norm(delta, args.sensing_yaw_weight_m)
                    step = {
                        "refine_index": refine_index,
                        "world_pose": actual.tolist(),
                        "xy_error_m": xy_error,
                        "yaw_error_deg": yaw_error,
                        "predicted_delta_robot": delta.tolist(),
                        "predicted_delta_norm": predicted_delta_norm,
                        "continue_probability": gate_probability,
                    }
                    trajectory.append(step)
                    if refine_index >= args.min_refines and gate_probability < args.gate_threshold:
                        stop_reason = "gate"
                        break
                    if refine_index >= args.max_refines:
                        break
                    if args.selector == "delta":
                        accepted = False
                        for delta_scale in backtrack_scales:
                            commanded = apply_robot_delta_to_world(actual, delta * delta_scale)
                            pose_info = env.set_robot_base_world_pose(commanded)
                            if pose_info["collision_free"]:
                                collision_free.append(True)
                                step["applied_delta_scale"] = delta_scale
                                accepted = True
                                break
                            rejected_collision_candidates += 1
                            env.set_robot_base_world_pose(actual)
                        if not accepted:
                            stop_reason = "collision_blocked"
                            break
                    elif args.selector == "wm_sensing":
                        candidate_sensing, selected_index = evaluate_sensing_candidates(
                            env,
                            current_pose=actual,
                            predicted_delta=delta,
                            suite=suite,
                            task_name=task_name,
                        )
                        step["candidate_sensing"] = candidate_sensing
                        step["num_sensing_candidates"] = len(candidate_sensing)
                        step["num_collision_free_sensing_candidates"] = int(
                            sum(candidate["collision_free"] for candidate in candidate_sensing)
                        )
                        rejected_collision_candidates += int(
                            sum(not candidate["collision_free"] for candidate in candidate_sensing)
                        )
                        if selected_index is None:
                            stop_reason = "collision_blocked"
                            break
                        selected = candidate_sensing[selected_index]
                        score_gain = float(selected.get("score_improvement_over_current", 0.0))
                        step["selected_candidate_index"] = int(selected_index)
                        step["selected_candidate_source"] = selected["source"]
                        step["selected_candidate_score"] = float(selected["score"])
                        step["selected_candidate_score_gain"] = score_gain
                        if (
                            refine_index >= args.min_refines
                            and (
                                selected["source"] == "current"
                                or score_gain < args.sensing_score_min_improvement
                            )
                        ):
                            stop_reason = "sensing_plateau"
                            env.set_robot_base_world_pose(actual)
                            break
                        selected_info = env.set_robot_base_world_pose(
                            np.asarray(selected["world_pose"], dtype=np.float32)
                        )
                        if not selected_info["collision_free"]:
                            stop_reason = "collision_blocked"
                            env.set_robot_base_world_pose(actual)
                            break
                        collision_free.append(True)
                        step["applied_delta_scale"] = selected["proposal_scale"]
                        step["applied_candidate_source"] = selected["source"]
                    elif args.selector == "wm_imagined":
                        candidate_sensing, selected_index = evaluate_imagined_candidates(
                            obs,
                            current_pose=actual,
                            predicted_delta=delta,
                        )
                        step["candidate_sensing"] = candidate_sensing
                        step["num_sensing_candidates"] = len(candidate_sensing)
                        step["candidate_render_count"] = 0
                        selected = candidate_sensing[selected_index]
                        score_gain = float(selected["score_improvement_over_current"])
                        step["selected_candidate_index"] = selected_index
                        step["selected_candidate_source"] = selected["source"]
                        step["selected_candidate_score"] = float(selected["score"])
                        step["selected_candidate_score_gain"] = score_gain
                        if (
                            refine_index >= args.min_refines
                            and (
                                selected["source"] == "current"
                                or score_gain < args.sensing_score_min_improvement
                            )
                        ):
                            stop_reason = "sensing_plateau"
                            break
                        selected_info = env.set_robot_base_world_pose(
                            np.asarray(selected["world_pose"], dtype=np.float32)
                        )
                        if not selected_info["collision_free"]:
                            rejected_collision_candidates += 1
                            stop_reason = "collision_blocked"
                            env.set_robot_base_world_pose(actual)
                            break
                        collision_free.append(True)
                        step["applied_delta_scale"] = selected["proposal_scale"]
                        step["applied_candidate_source"] = selected["source"]
                    elif args.selector == "wm_gam_future":
                        candidate_sensing, selected_index = evaluate_gam_future_candidates(
                            obs,
                            current_pose=actual,
                            predicted_delta=delta,
                            task_name=task_name,
                        )
                        step["candidate_sensing"] = candidate_sensing
                        step["num_sensing_candidates"] = len(candidate_sensing)
                        step["candidate_render_count"] = 0
                        selected = candidate_sensing[selected_index]
                        score_gain = float(selected["score_improvement_over_current"])
                        step["selected_candidate_index"] = selected_index
                        step["selected_candidate_source"] = selected["source"]
                        step["selected_candidate_score"] = float(selected["score"])
                        step["selected_candidate_score_gain"] = score_gain
                        if (
                            refine_index >= args.min_refines
                            and (
                                selected["source"] == "current"
                                or score_gain < args.sensing_score_min_improvement
                            )
                        ):
                            stop_reason = "sensing_plateau"
                            break
                        ranked_indices = np.argsort(
                            [-candidate["score"] for candidate in candidate_sensing]
                        )
                        accepted_index = None
                        current_score = float(candidate_sensing[0]["score"])
                        for ranked_index in ranked_indices:
                            fallback = candidate_sensing[int(ranked_index)]
                            if fallback["source"] == "current":
                                continue
                            if float(fallback["score"]) - current_score < args.sensing_score_min_improvement:
                                continue
                            selected_info = env.set_robot_base_world_pose(
                                np.asarray(fallback["world_pose"], dtype=np.float32)
                            )
                            if selected_info["collision_free"]:
                                accepted_index = int(ranked_index)
                                selected = fallback
                                break
                            rejected_collision_candidates += 1
                            env.set_robot_base_world_pose(actual)
                        if accepted_index is None:
                            stop_reason = "collision_blocked"
                            env.set_robot_base_world_pose(actual)
                            break
                        for candidate in candidate_sensing:
                            candidate["selected"] = False
                        selected["selected"] = True
                        step["selected_candidate_index"] = accepted_index
                        step["selected_candidate_source"] = selected["source"]
                        step["selected_candidate_score"] = float(selected["score"])
                        step["selected_candidate_score_gain"] = float(
                            selected["score"] - current_score
                        )
                        collision_free.append(True)
                        step["applied_delta_scale"] = selected["proposal_scale"]
                        step["applied_candidate_source"] = selected["source"]
                    else:
                        candidate_sensing, selected_index = evaluate_jepa_pose_candidates(
                            obs,
                            current_pose=actual,
                            predicted_delta=delta,
                        )
                        step["candidate_sensing"] = candidate_sensing
                        step["num_sensing_candidates"] = len(candidate_sensing)
                        step["candidate_render_count"] = 0
                        selected = candidate_sensing[selected_index]
                        score_gain = float(selected["score_improvement_over_current"])
                        step["selected_candidate_index"] = selected_index
                        step["selected_candidate_source"] = selected["source"]
                        step["selected_candidate_score"] = float(selected["score"])
                        step["selected_candidate_score_gain"] = score_gain
                        if (
                            refine_index >= args.min_refines
                            and (
                                selected["source"] == "current"
                                or score_gain < args.sensing_score_min_improvement
                            )
                        ):
                            stop_reason = "sensing_plateau"
                            break
                        selected_info = env.set_robot_base_world_pose(
                            np.asarray(selected["world_pose"], dtype=np.float32)
                        )
                        if not selected_info["collision_free"]:
                            rejected_collision_candidates += 1
                            stop_reason = "collision_blocked"
                            env.set_robot_base_world_pose(actual)
                            break
                        collision_free.append(True)
                        step["applied_delta_scale"] = selected["proposal_scale"]
                        step["applied_candidate_source"] = selected["source"]

                final = trajectory[-1]
                records.append(
                    {
                        "sample_index": int(row["sample_index"]),
                        "suite": suite,
                        "task_id": task_id,
                        "task_name": row.get("task_name", task_name),
                        "generalization_split": row.get("generalization_split", "single_task"),
                        "num_refines": len(trajectory) - 1,
                        "stop_reason": stop_reason,
                        "final_xy_m": final["xy_error_m"],
                        "final_yaw_deg": final["yaw_error_deg"],
                        "collision_free": collision_free,
                        "rejected_collision_candidates": rejected_collision_candidates,
                        "trajectory": trajectory,
                    }
                )
                processed += 1
                if processed % 10 == 0 or processed == 1:
                    print(f"adaptive refine {processed}/{len(rows)}", flush=True)
        finally:
            env.close()

    initial_xy = np.asarray([row["trajectory"][0]["xy_error_m"] for row in records])
    initial_yaw = np.asarray([row["trajectory"][0]["yaw_error_deg"] for row in records])
    xy = np.asarray([row["final_xy_m"] for row in records])
    yaw = np.asarray([row["final_yaw_deg"] for row in records])
    counts = Counter(row["num_refines"] for row in records)
    metrics = {
        "task_name": task_names[0] if len(task_names) == 1 else "multi_task",
        "split": args.split,
        "selector": args.selector,
        "wm_critic_checkpoint": args.wm_critic_checkpoint,
        "wm_critic_config": wm_critic_config,
        "wm_jepa_checkpoint": args.wm_jepa_checkpoint,
        "wm_jepa_config": pose_jepa_config,
        "wm_jepa_theta_weight": args.wm_jepa_theta_weight,
        "wm_jepa_latent_weight": args.wm_jepa_latent_weight,
        "wm_gam_score_mode": args.wm_gam_score_mode,
        "wm_gam_hybrid_progress_weight": args.wm_gam_hybrid_progress_weight,
        "wm_gam_value_fallback_margin": args.wm_gam_value_fallback_margin,
        "wm_gam_value_checkpoint": args.wm_gam_value_checkpoint,
        "wm_gam_value_config": wm_gam_value_config,
        "wm_gam_finetuned_predictor": args.wm_gam_finetuned_predictor,
        "wm_gam_finetune_config": wm_gam_finetune_config,
        "num_samples": len(records),
        "gate_threshold": args.gate_threshold,
        "max_refines": args.max_refines,
        "mean_refines": float(np.mean([row["num_refines"] for row in records])),
        "refine_count_histogram": {str(key): value for key, value in sorted(counts.items())},
        "initial_xy_mean_m": float(initial_xy.mean()),
        "xy_mean_m": float(xy.mean()),
        "xy_median_m": float(np.median(xy)),
        "initial_yaw_mean_deg": float(initial_yaw.mean()),
        "yaw_mean_deg": float(yaw.mean()),
        "yaw_median_deg": float(np.median(yaw)),
        "xy_improved_fraction": float(np.mean(xy < initial_xy)),
        "yaw_improved_fraction": float(np.mean(yaw < initial_yaw)),
        "initial_within_5cm_10deg": float(
            np.mean((initial_xy <= 0.05) & (initial_yaw <= 10.0))
        ),
        "within_5cm_10deg": float(np.mean((xy <= 0.05) & (yaw <= 10.0))),
        "within_10cm_20deg": float(np.mean((xy <= 0.10) & (yaw <= 20.0))),
        "collision_free_all_steps": float(np.mean([all(row["collision_free"]) for row in records])),
        "initial_pose_collision_free": float(
            np.mean([row["collision_free"][0] for row in records])
        ),
        "accepted_refine_endpoints_collision_free": float(
            np.mean([all(row["collision_free"][1:]) for row in records])
        ),
        "rejected_collision_candidates": int(
            sum(row["rejected_collision_candidates"] for row in records)
        ),
        "collision_blocked": int(sum(row["stop_reason"] == "collision_blocked" for row in records)),
        "stopped_by_gate": int(sum(row["stop_reason"] == "gate" for row in records)),
        "stopped_by_sensing_plateau": int(
            sum(row["stop_reason"] == "sensing_plateau" for row in records)
        ),
    }
    metrics.update(summarize_scores(records))
    metrics["by_generalization_split"] = {
        group: grouped_accuracy([row for row in records if row["generalization_split"] == group])
        for group in sorted({row["generalization_split"] for row in records})
    }
    metrics["by_suite"] = {
        suite: grouped_accuracy([row for row in records if row["suite"] == suite])
        for suite in sorted({row["suite"] for row in records})
    }
    metrics["by_task"] = {
        f"{suite}/task_{task_id}": grouped_accuracy(
            [row for row in records if row["suite"] == suite and row["task_id"] == task_id]
        )
        for suite, task_id in sorted({(row["suite"], row["task_id"]) for row in records})
    }
    output = Path(
        args.output or Path(args.checkpoint).with_suffix(f".{args.split}_adaptive.jsonl")
    ).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"records: {output}")


if __name__ == "__main__":
    main()
