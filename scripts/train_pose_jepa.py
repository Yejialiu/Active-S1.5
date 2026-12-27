import argparse
import glob
import json
import os
import random
import re
import sys

_NWMM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _NWMM_ROOT not in sys.path:
    sys.path.insert(0, _NWMM_ROOT)

import numpy as np
import open3d as o3d
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from nwmm.pose_world_model import build_pose_world_model, jepa_pose_loss
from nwmm.candidate_labels import score_softmax_weights, valid_candidate_mask, valid_score_order


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_point_cloud(path, pointnum, seed, center_pose=None, radius_xy=None):
    rng = np.random.default_rng(seed)
    pcd = o3d.io.read_point_cloud(path)
    points = np.asarray(pcd.points, dtype=np.float32)
    colors = np.asarray(pcd.colors, dtype=np.float32)
    if len(colors) == 0:
        colors = np.zeros_like(points)
    if center_pose is not None and radius_xy is not None and len(points):
        center_xy = np.asarray(center_pose[:2], dtype=np.float32)
        keep = np.linalg.norm(points[:, :2] - center_xy[None], axis=1) <= float(radius_xy)
        if np.any(keep):
            points = points[keep]
            colors = colors[keep]
    pc = np.concatenate([points, colors], axis=1)
    if len(pc) > pointnum:
        pc = pc[rng.choice(len(pc), pointnum, replace=False)]
    elif len(pc) < pointnum:
        pc = np.vstack([pc, np.zeros((pointnum - len(pc), pc.shape[1]), dtype=np.float32)])
    return pc.astype(np.float32)


def load_rgb_image(path, image_size):
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(array, (2, 0, 1)).astype(np.float32)


def wrap_angle_np(x):
    return np.arctan2(np.sin(x), np.cos(x))


def pose_heading_from_mat(mat):
    mat = np.asarray(mat, dtype=np.float32).reshape(3, 3)
    return float(np.arctan2(mat[1, 0], mat[0, 0]))


def pose_to_robot_delta(target_poses, context_pose):
    target_poses = np.asarray(target_poses, dtype=np.float32)
    context_pose = np.asarray(context_pose, dtype=np.float32)
    dx = target_poses[:, 0] - context_pose[0]
    dy = target_poses[:, 1] - context_pose[1]
    c = np.cos(context_pose[2])
    s = np.sin(context_pose[2])
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy
    local_theta = wrap_angle_np(target_poses[:, 2] - context_pose[2])
    return np.stack([local_x, local_y, local_theta], axis=1).astype(np.float32)


def clip_robot_delta_steps(delta_poses, max_xy_step=None, max_theta_step=None):
    """Limit robot-frame target deltas to one local correction step."""
    delta_poses = np.asarray(delta_poses, dtype=np.float32).copy()
    if max_xy_step is not None and float(max_xy_step) > 0:
        xy = delta_poses[:, :2]
        norm = np.linalg.norm(xy, axis=1, keepdims=True)
        scale = np.minimum(1.0, float(max_xy_step) / np.maximum(norm, 1e-6))
        delta_poses[:, :2] = xy * scale
    if max_theta_step is not None and float(max_theta_step) > 0:
        delta_poses[:, 2] = np.clip(
            delta_poses[:, 2],
            -float(max_theta_step),
            float(max_theta_step),
        )
    delta_poses[:, 2] = wrap_angle_np(delta_poses[:, 2])
    return delta_poses.astype(np.float32)


def pad_pose_targets(target_poses, target_weights, top_k):
    """Pad variable target sets so ordinary DataLoader collation is valid."""
    target_poses = np.asarray(target_poses, dtype=np.float32)
    target_weights = np.asarray(target_weights, dtype=np.float32)
    if len(target_poses) == 0:
        raise ValueError("Cannot pad an empty target pose set.")
    if len(target_poses) >= int(top_k):
        return target_poses, target_weights
    pad_count = int(top_k) - len(target_poses)
    target_poses = np.concatenate(
        [target_poses, np.repeat(target_poses[-1:], pad_count, axis=0)],
        axis=0,
    )
    target_weights = np.concatenate(
        [target_weights, np.zeros(pad_count, dtype=np.float32)],
        axis=0,
    )
    return target_poses.astype(np.float32), target_weights.astype(np.float32)


def layout_style_from_path(path):
    match = re.search(r"layout(\d+)_style(\d+)", path)
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def load_success_pose_records(path):
    if not path:
        return []
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "poses" in data:
        records = data["poses"]
    elif isinstance(data, dict) and "rows" in data:
        records = data["rows"]
    elif isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = []
        for key, value in data.items():
            match = re.search(r"layout(\d+)(?:_style(\d+))?", str(key))
            if match is None:
                continue
            record = {"layout_id": int(match.group(1)), "pose": value}
            if match.group(2) is not None:
                record["style_id"] = int(match.group(2))
            records.append(record)
    else:
        raise ValueError(f"Unsupported success pose JSON format: {path}")

    normalized = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("success pose records must be objects")
        pose = record.get("pose", record.get("canonical_base_pose"))
        if pose is None:
            continue
        item = dict(record)
        item["pose"] = np.asarray(pose, dtype=np.float32)
        if item["pose"].shape != (3,):
            raise ValueError(f"success pose must have shape [3], got {item['pose'].shape}")
        normalized.append(item)
    return normalized


def _record_matches(record, layout_id, style_id, task_language=None, task_object=None):
    if layout_id is None:
        return False
    if "layout_id" in record and int(record["layout_id"]) != int(layout_id):
        return False
    if "style_id" in record and int(record["style_id"]) != int(style_id):
        return False
    if "layout" in record and int(record["layout"]) != int(layout_id):
        return False
    if "style" in record and int(record["style"]) != int(style_id):
        return False
    if record.get("task_language") and task_language is not None:
        if str(record["task_language"]) != str(task_language):
            return False
    if record.get("task_object") and task_object is not None:
        if str(record["task_object"]) != str(task_object):
            return False
    return True


def select_success_pose_records(records, layout_id, style_id, task_language=None, task_object=None):
    matches = [
        record
        for record in records
        if _record_matches(
            record,
            layout_id,
            style_id,
            task_language=task_language,
            task_object=task_object,
        )
    ]
    if matches:
        return matches
    return [
        record
        for record in records
        if _record_matches(record, layout_id, style_id)
        and not record.get("task_language")
        and not record.get("task_object")
    ]


def context_pose_from_info(data):
    if "world_mobi_context_pose" in data:
        return np.asarray(data["world_mobi_context_pose"], dtype=np.float32)
    if "base_pos_history" in data and "base_mat_history" in data:
        base_pos = np.asarray(data["base_pos_history"][0], dtype=np.float32)
        heading = pose_heading_from_mat(data["base_mat_history"][0])
        return np.array([base_pos[0], base_pos[1], heading], dtype=np.float32)
    raise KeyError(
        "robot_delta target frame requires world_mobi_context_pose or "
        "base_pos_history/base_mat_history in ep*_info.npz"
    )


def pose_from_info_key(data, key):
    if key not in data:
        return None
    pose = np.asarray(data[key], dtype=np.float32)
    if pose.shape != (3,):
        return None
    return pose


def pre_policy_pose_from_info(data):
    pose = pose_from_info_key(data, "pre_policy_pose")
    if pose is not None:
        return pose
    if "base_vec_history" in data:
        base_vec_history = np.asarray(data["base_vec_history"], dtype=np.float32)
        if len(base_vec_history):
            return np.asarray(base_vec_history[-1], dtype=np.float32)
    return None


def planned_goal_pose_from_info(data):
    pose = pose_from_info_key(data, "planned_goal_pose")
    if pose is not None:
        return pose
    pose = pose_from_info_key(data, "navigation_goal_pose")
    if pose is not None:
        return pose
    if "sampled_points" in data:
        points = np.asarray(data["sampled_points"], dtype=np.float32)
        if len(points):
            return np.asarray(points[0], dtype=np.float32)
    return None


def append_valid_score_targets(target_poses, target_scores, points, scores, top_k, skip_indices=None):
    skip_indices = set(skip_indices or [])
    valid_order = valid_score_order(scores)
    for idx in valid_order:
        idx = int(idx)
        if idx in skip_indices:
            continue
        target_poses.append(np.asarray(points[idx], dtype=np.float32))
        target_scores.append(float(scores[idx]))
        if len(target_poses) >= int(top_k):
            break
    return target_poses, target_scores


class WorldMobiJEPADataset(Dataset):
    def __init__(
        self,
        local_log_dir,
        mobipi_log_dir,
        input_modality="point_cloud",
        pointnum=8192,
        image_size=224,
        top_k=20,
        repeat=128,
        seed=1,
        target_local_radius=None,
        target_frame="global",
        score_weight_temperature=0.10,
        teacher_pose_source="score",
        delta_max_xy_step=None,
        delta_max_theta_step=None,
        success_pose_json=None,
    ):
        self.local_log_dirs = [p for p in str(local_log_dir).split(",") if p]
        self.mobipi_log_dirs = [p for p in str(mobipi_log_dir).split(",") if p]
        if len(self.mobipi_log_dirs) == 1 and len(self.local_log_dirs) > 1:
            self.mobipi_log_dirs = self.mobipi_log_dirs * len(self.local_log_dirs)
        if len(self.local_log_dirs) != len(self.mobipi_log_dirs):
            raise ValueError("--local-log-dir and --mobipi-log-dir must have matching comma-separated counts.")
        self.input_modality = input_modality
        self.pointnum = int(pointnum)
        self.image_size = int(image_size)
        self.top_k = int(top_k)
        self.repeat = int(repeat)
        self.seed = int(seed)
        self.target_local_radius = target_local_radius
        self.target_frame = target_frame
        self.score_weight_temperature = float(score_weight_temperature)
        self.teacher_pose_source = teacher_pose_source
        self.delta_max_xy_step = delta_max_xy_step
        self.delta_max_theta_step = delta_max_theta_step
        self.success_pose_records = load_success_pose_records(success_pose_json)

        self.items = []
        for dir_idx, (local_dir, info_dir) in enumerate(zip(self.local_log_dirs, self.mobipi_log_dirs)):
            if self.input_modality == "image":
                local_paths = sorted(glob.glob(os.path.join(local_dir, "ep*_local_realtime.png")))
            elif self.input_modality == "point_cloud":
                local_paths = sorted(glob.glob(os.path.join(local_dir, "ep*_local_realtime.pcd")))
            else:
                raise ValueError(f"Unsupported input_modality: {self.input_modality}")
            for local_path in local_paths:
                ep = int(os.path.basename(local_path).split("_")[0][2:])
                mobi_info = os.path.join(info_dir, f"ep{ep}_info.npz")
                if not os.path.exists(mobi_info):
                    continue
                data = np.load(mobi_info, allow_pickle=True)
                layout_id, style_id = layout_style_from_path(mobi_info)
                task_language = str(data["task_language"]) if "task_language" in data else None
                task_object = str(data["task_object"]) if "task_object" in data else None
                success_records = select_success_pose_records(
                    self.success_pose_records,
                    layout_id,
                    style_id,
                    task_language=task_language,
                    task_object=task_object,
                )
                points = None
                order = None
                if success_records:
                    target_poses = np.stack(
                        [record["pose"] for record in success_records[: self.top_k]],
                        axis=0,
                    ).astype(np.float32)
                    target_scores = np.ones(len(target_poses), dtype=np.float32)
                else:
                    points = np.asarray(data["sampled_points"], dtype=np.float32)
                    scores = np.asarray(data["sampled_scores"], dtype=np.float32)
                    valid_order = valid_score_order(scores)
                    valid_mask = valid_candidate_mask(scores)
                    max_score = float(np.nanmax(scores)) if len(scores) else 0.0
                    synthetic_score = max(max_score, 0.0) + 1.0
                    if self.teacher_pose_source == "score":
                        if len(valid_order) == 0:
                            print(f"skip {mobi_info}: no valid positive Mobi-pi scores")
                            continue
                        order = valid_order[: self.top_k]
                        target_poses = points[order]
                        target_scores = scores[order]
                    elif self.teacher_pose_source == "first":
                        if len(points) == 0 or not bool(valid_mask[0]):
                            print(f"skip {mobi_info}: first Mobi-pi candidate is not valid")
                            continue
                        target_poses = [np.asarray(points[0], dtype=np.float32)]
                        target_scores = [synthetic_score]
                        target_poses, target_scores = append_valid_score_targets(
                            target_poses,
                            target_scores,
                            points,
                            scores,
                            self.top_k,
                            skip_indices={0},
                        )
                        target_poses = np.stack(target_poses, axis=0).astype(np.float32)
                        target_scores = np.asarray(target_scores, dtype=np.float32)
                    elif self.teacher_pose_source == "nav_or_score":
                        nav_pose = self._nav_reached_pose_or_none(data)
                        if nav_pose is not None:
                            target_poses = [nav_pose]
                            target_scores = [synthetic_score]
                            target_poses, target_scores = append_valid_score_targets(
                                target_poses,
                                target_scores,
                                points,
                                scores,
                                self.top_k,
                            )
                            target_poses = np.stack(target_poses, axis=0).astype(np.float32)
                            target_scores = np.asarray(target_scores, dtype=np.float32)
                        else:
                            if len(valid_order) == 0:
                                print(f"skip {mobi_info}: no reached nav pose and no valid positive Mobi-pi scores")
                                continue
                            order = valid_order[: self.top_k]
                            target_poses = points[order]
                            target_scores = scores[order]
                    elif self.teacher_pose_source in ("planned_goal", "pre_policy"):
                        if self.teacher_pose_source == "planned_goal":
                            teacher_pose = planned_goal_pose_from_info(data)
                        else:
                            teacher_pose = pre_policy_pose_from_info(data)
                        if teacher_pose is None:
                            print(f"skip {mobi_info}: missing {self.teacher_pose_source} pose")
                            continue
                        target_poses = [teacher_pose]
                        target_scores = [synthetic_score]
                        target_poses, target_scores = append_valid_score_targets(
                            target_poses,
                            target_scores,
                            points,
                            scores,
                            self.top_k,
                        )
                        target_poses = np.stack(target_poses, axis=0).astype(np.float32)
                        target_scores = np.asarray(target_scores, dtype=np.float32)
                    else:
                        raise ValueError(f"Unsupported teacher_pose_source: {self.teacher_pose_source}")
                target_weights = score_softmax_weights(
                    target_scores,
                    temperature=self.score_weight_temperature,
                )
                if not np.any(target_weights):
                    # nav_or_score may replace target0's score, but all ordinary
                    # pose targets still have to originate from valid scores.
                    print(f"skip {mobi_info}: selected targets have no valid scores")
                    continue
                context_pose = None
                if self.target_frame == "robot_delta":
                    context_pose = context_pose_from_info(data)
                    target_poses = pose_to_robot_delta(target_poses, context_pose)
                    target_poses = clip_robot_delta_steps(
                        target_poses,
                        max_xy_step=self.delta_max_xy_step,
                        max_theta_step=self.delta_max_theta_step,
                    )
                elif self.target_frame != "global":
                    raise ValueError(f"Unsupported target_frame: {self.target_frame}")
                if self.input_modality == "image":
                    wm_input = load_rgb_image(local_path, self.image_size)
                else:
                    crop_center = target_poses[0] if self.target_local_radius is not None else None
                    wm_input = load_point_cloud(
                        local_path,
                        self.pointnum,
                        self.seed + ep + 1000 * dir_idx,
                        center_pose=crop_center,
                        radius_xy=self.target_local_radius,
                    )
                target_poses, target_weights = pad_pose_targets(
                    target_poses,
                    target_weights,
                    self.top_k,
                )
                self.items.append((ep, wm_input, target_poses, target_weights, context_pose, local_path))
        if not self.items:
            raise ValueError("No paired local point clouds and Mobi-pi score logs found.")

    @staticmethod
    def _nav_reached_pose_or_none(data, max_xy_error=0.30, max_theta_error=0.30):
        if "base_vec_history" not in data or "error_history" not in data:
            return None
        base_vec_history = np.asarray(data["base_vec_history"], dtype=np.float32)
        error_history = np.asarray(data["error_history"], dtype=np.float32)
        if len(base_vec_history) == 0 or len(error_history) == 0:
            return None
        final_error = np.asarray(error_history[-1], dtype=np.float32)
        if np.linalg.norm(final_error[:2]) > float(max_xy_error):
            return None
        if abs(float(final_error[2])) > float(max_theta_error):
            return None
        return np.asarray(base_vec_history[-1], dtype=np.float32)

    def __len__(self):
        return len(self.items) * self.repeat

    def __getitem__(self, idx):
        item_idx = idx % len(self.items)
        ep, wm_input, target_poses, target_weights, context_pose, local_path = self.items[item_idx]
        wm_input = wm_input.copy()
        if idx >= len(self.items) and self.input_modality == "point_cloud":
            wm_input[:, :3] += np.random.normal(0.0, 0.003, size=wm_input[:, :3].shape).astype(np.float32)
        item = {
            "episode": ep,
            "wm_input": torch.from_numpy(wm_input),
            "target_poses": torch.from_numpy(target_poses),
            "target_weights": torch.from_numpy(target_weights),
        }
        if context_pose is not None:
            item["context_pose"] = torch.from_numpy(context_pose)
        return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-log-dir", required=True)
    parser.add_argument("--mobipi-log-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-modality", choices=["point_cloud", "image"], default="point_cloud")
    parser.add_argument(
        "--image-encoder",
        choices=["scratch", "jepa_wm_droid", "vjepa2_ac_droid", "gam_da3"],
        default="scratch",
    )
    parser.add_argument("--pretrained-model-name", default="jepa_wm_droid")
    parser.add_argument("--pretrained-feature-dim", type=int, default=1024)
    parser.add_argument("--freeze-pretrained-image-encoder", action="store_true")
    parser.add_argument("--jepa-hub-repo", default="facebookresearch/jepa-wms")
    parser.add_argument("--gam-repo-dir", default=None)
    parser.add_argument("--gam-da3-ckpt-path", default=None)
    parser.add_argument("--gam-da3-model-name", default="da3-giant")
    parser.add_argument("--gam-da3-level", type=int, default=3)
    parser.add_argument("--pointnum", type=int, default=8192)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=128)
    parser.add_argument("--target-local-radius", type=float, default=None)
    parser.add_argument("--target-frame", choices=["global", "robot_delta"], default="global")
    parser.add_argument(
        "--delta-max-xy-step",
        type=float,
        default=None,
        help="For robot_delta targets, clip each target translation to this one-step distance in meters.",
    )
    parser.add_argument(
        "--delta-max-theta-step",
        type=float,
        default=None,
        help="For robot_delta targets, clip each target yaw correction to this one-step absolute angle in radians.",
    )
    parser.add_argument(
        "--delta-max-theta-step-deg",
        type=float,
        default=None,
        help="Degree version of --delta-max-theta-step. Takes precedence when set.",
    )
    parser.add_argument("--score-weight-temperature", type=float, default=0.10)
    parser.add_argument(
        "--teacher-pose-source",
        choices=["score", "first", "nav_or_score", "planned_goal", "pre_policy"],
        default="score",
    )
    parser.add_argument(
        "--success-pose-json",
        default=None,
        help=(
            "Optional JSON file with verified success poses. When a record matches "
            "the episode layout/style/task metadata, these poses override Mobi-pi "
            "candidate scores as teacher targets."
        ),
    )
    parser.add_argument("--num-candidates", type=int, default=32)
    parser.add_argument("--theta-weight", type=float, default=0.25)
    parser.add_argument("--latent-loss-weight", type=float, default=0.05)
    parser.add_argument("--diversity-loss-weight", type=float, default=0.02)
    parser.add_argument("--diversity-temperature", type=float, default=0.10)
    parser.add_argument("--best-pose-loss-weight", type=float, default=0.0)
    parser.add_argument("--first-pose-loss-weight", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    set_seed(args.seed)
    delta_max_theta_step = args.delta_max_theta_step
    if args.delta_max_theta_step_deg is not None:
        delta_max_theta_step = float(np.deg2rad(args.delta_max_theta_step_deg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = WorldMobiJEPADataset(
        args.local_log_dir,
        args.mobipi_log_dir,
        input_modality=args.input_modality,
        pointnum=args.pointnum,
        image_size=args.image_size,
        top_k=args.top_k,
        repeat=args.repeat,
        seed=args.seed,
        target_local_radius=args.target_local_radius,
        target_frame=args.target_frame,
        score_weight_temperature=args.score_weight_temperature,
        teacher_pose_source=args.teacher_pose_source,
        delta_max_xy_step=args.delta_max_xy_step,
        delta_max_theta_step=delta_max_theta_step,
        success_pose_json=args.success_pose_json,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = build_pose_world_model(
        {
            "input_modality": args.input_modality,
            "pointnum": args.pointnum,
            "image_size": args.image_size,
            "num_candidates": args.num_candidates,
            "image_encoder": args.image_encoder,
            "pretrained_model_name": args.pretrained_model_name,
            "pretrained_feature_dim": args.pretrained_feature_dim,
            "freeze_pretrained_encoder": args.freeze_pretrained_image_encoder,
            "jepa_hub_repo": args.jepa_hub_repo,
            "gam_repo_dir": args.gam_repo_dir,
            "gam_da3_ckpt_path": args.gam_da3_ckpt_path,
            "gam_da3_model_name": args.gam_da3_model_name,
            "gam_da3_level": args.gam_da3_level,
            "target_frame": args.target_frame,
        }
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    last_metrics = None
    for epoch in range(args.epochs):
        model.train()
        totals = {}
        count = 0
        for batch in loader:
            wm_input = batch["wm_input"].to(device).float()
            target = batch["target_poses"].to(device).float()
            target_weights = batch["target_weights"].to(device).float()
            loss, metrics = jepa_pose_loss(
                model,
                wm_input,
                target,
                target_weights=target_weights,
                theta_weight=args.theta_weight,
                latent_loss_weight=args.latent_loss_weight,
                diversity_loss_weight=args.diversity_loss_weight,
                diversity_temperature=args.diversity_temperature,
                best_pose_loss_weight=args.best_pose_loss_weight,
                first_pose_loss_weight=args.first_pose_loss_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
            count += 1
        last_metrics = {key: value / count for key, value in totals.items()}
        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch:04d} " + " ".join(f"{k}={v:.5f}" for k, v in last_metrics.items()))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_modality": args.input_modality,
                "pointnum": args.pointnum,
                "image_size": args.image_size,
                "top_k": args.top_k,
                "num_candidates": args.num_candidates,
                "latent_loss_weight": args.latent_loss_weight,
                "theta_weight": args.theta_weight,
                "diversity_loss_weight": args.diversity_loss_weight,
                "diversity_temperature": args.diversity_temperature,
                "best_pose_loss_weight": args.best_pose_loss_weight,
                "first_pose_loss_weight": args.first_pose_loss_weight,
                "score_weight_temperature": args.score_weight_temperature,
                "latent_dim": 256,
                "hidden_dim": 256,
                "in_channels": 3,
                "image_encoder": args.image_encoder,
                "pretrained_model_name": args.pretrained_model_name,
                "pretrained_feature_dim": args.pretrained_feature_dim,
                "freeze_pretrained_encoder": args.freeze_pretrained_image_encoder,
                "jepa_hub_repo": args.jepa_hub_repo,
                "gam_repo_dir": args.gam_repo_dir,
                "gam_da3_ckpt_path": args.gam_da3_ckpt_path,
                "gam_da3_model_name": args.gam_da3_model_name,
                "gam_da3_level": args.gam_da3_level,
                "local_log_dir": args.local_log_dir,
                "mobipi_log_dir": args.mobipi_log_dir,
                "target_local_radius": args.target_local_radius,
                "target_frame": args.target_frame,
                "teacher_pose_source": args.teacher_pose_source,
                "delta_max_xy_step": args.delta_max_xy_step,
                "delta_max_theta_step": delta_max_theta_step,
                "delta_max_theta_step_deg": (
                    None if delta_max_theta_step is None else float(np.rad2deg(delta_max_theta_step))
                ),
            },
            "metrics": last_metrics,
        },
        args.output,
    )
    meta_path = args.output.replace(".pt", ".json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "output": args.output,
                "metrics": last_metrics,
                "num_items": len(dataset.items),
                "input_modality": args.input_modality,
                "pointnum": args.pointnum,
                "image_size": args.image_size,
                "image_encoder": args.image_encoder,
                "pretrained_model_name": args.pretrained_model_name,
                "pretrained_feature_dim": args.pretrained_feature_dim,
                "freeze_pretrained_encoder": args.freeze_pretrained_image_encoder,
                "jepa_hub_repo": args.jepa_hub_repo,
                "gam_repo_dir": args.gam_repo_dir,
                "gam_da3_ckpt_path": args.gam_da3_ckpt_path,
                "gam_da3_model_name": args.gam_da3_model_name,
                "gam_da3_level": args.gam_da3_level,
                "local_log_dir": args.local_log_dir,
                "mobipi_log_dir": args.mobipi_log_dir,
                "success_pose_json": args.success_pose_json,
                "target_frame": args.target_frame,
                "target_local_radius": args.target_local_radius,
                "top_k": args.top_k,
                "repeat": args.repeat,
                "num_candidates": args.num_candidates,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "score_weight_temperature": args.score_weight_temperature,
                "theta_weight": args.theta_weight,
                "latent_loss_weight": args.latent_loss_weight,
                "diversity_loss_weight": args.diversity_loss_weight,
                "diversity_temperature": args.diversity_temperature,
                "best_pose_loss_weight": args.best_pose_loss_weight,
                "first_pose_loss_weight": args.first_pose_loss_weight,
                "teacher_pose_source": args.teacher_pose_source,
                "delta_max_xy_step": args.delta_max_xy_step,
                "delta_max_theta_step": delta_max_theta_step,
                "delta_max_theta_step_deg": (
                    None if delta_max_theta_step is None else float(np.rad2deg(delta_max_theta_step))
                ),
            },
            f,
            indent=2,
        )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
