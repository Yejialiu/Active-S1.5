import argparse
import glob
import json
import os
import random
import re
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from nwmm.candidate_labels import load_rollout_candidate_labels
from nwmm.success_critic import build_success_critic


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def global_pose_to_robot_delta(pose, context_pose):
    pose = np.asarray(pose, dtype=np.float32)
    context = np.asarray(context_pose, dtype=np.float32)
    dx, dy = pose[0] - context[0], pose[1] - context[1]
    c, s = np.cos(context[2]), np.sin(context[2])
    return np.asarray(
        [c * dx + s * dy, -s * dx + c * dy, np.arctan2(np.sin(pose[2] - context[2]), np.cos(pose[2] - context[2]))],
        dtype=np.float32,
    )


def expand_paths(spec):
    paths = []
    for part in str(spec).split(","):
        matches = sorted(glob.glob(part.strip()))
        paths.extend(matches or ([part.strip()] if part.strip() else []))
    return list(dict.fromkeys(os.path.abspath(path) for path in paths))


def infer_layout_id(*paths):
    for path in paths:
        match = re.search(r"layout(\d+)", str(path))
        if match:
            return int(match.group(1))
    return None


class RolloutSuccessDataset(Dataset):
    def __init__(self, label_paths, image_size=224, allowed_layouts=(0, 2, 3, 5, 6), allow_any_layout=False):
        self.image_size = int(image_size)
        self.items = []
        for label_path in label_paths:
            labels = load_rollout_candidate_labels(label_path)
            for label in labels:
                layout_id = infer_layout_id(label_path, label.context_image)
                if not allow_any_layout and layout_id not in set(allowed_layouts):
                    raise ValueError(
                        f"Refusing training label from layout {layout_id}: {label_path}. "
                        f"Allowed training layouts are {tuple(allowed_layouts)}; use "
                        "--allow-any-layout only for diagnostics/smoke tests."
                    )
                if label.context_pose is None:
                    raise ValueError(f"Missing context_pose for {label_path}")
                pose_delta = global_pose_to_robot_delta(label.pose, label.context_pose)
                self.items.append((label, pose_delta, layout_id))
        if not self.items:
            raise ValueError("No rollout candidate labels found.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        label, pose_delta, layout_id = self.items[index]
        image = Image.open(label.context_image).convert("RGB").resize((self.image_size, self.image_size))
        image = np.transpose(np.asarray(image, dtype=np.float32) / 255.0, (2, 0, 1))
        trials = max(label.num_trials, 1)
        nav_trials = max(label.num_nav_success, 0)
        return {
            "image": torch.from_numpy(image),
            "pose": torch.from_numpy(pose_delta),
            "valid": torch.tensor(label.source_valid, dtype=torch.float32),
            "nav": torch.tensor(label.num_nav_success / trials, dtype=torch.float32),
            "manip": torch.tensor(label.num_success / max(nav_trials, 1), dtype=torch.float32),
            "success": torch.tensor(label.num_success / trials, dtype=torch.float32),
            "trial_weight": torch.tensor(float(trials), dtype=torch.float32),
            "manip_weight": torch.tensor(float(nav_trials), dtype=torch.float32),
            "group_id": label.group_id,
            "layout_id": -1 if layout_id is None else layout_id,
        }


def weighted_bce(logits, targets, weights):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def same_group_ranking_loss(logits, targets, group_ids, margin=0.1):
    losses = []
    for i in range(len(logits)):
        for j in range(i + 1, len(logits)):
            if group_ids[i] != group_ids[j] or abs(float(targets[i] - targets[j])) < 1e-6:
                continue
            hi, lo = (i, j) if targets[i] > targets[j] else (j, i)
            losses.append(torch.relu(float(margin) - (logits[hi] - logits[lo])))
    return torch.stack(losses).mean() if losses else logits.new_zeros(())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, help="Comma-separated JSON paths or glob patterns.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--image-encoder", choices=["scratch", "jepa_wm_droid", "vjepa2_ac_droid"], default="scratch")
    parser.add_argument("--pretrained-model-name", default="vjepa2_ac_droid")
    parser.add_argument("--pretrained-feature-dim", type=int, default=1408)
    parser.add_argument("--unfreeze-pretrained-encoder", action="store_true")
    parser.add_argument("--allowed-layouts", default="0,2,3,5,6")
    parser.add_argument("--allow-any-layout", action="store_true")
    parser.add_argument("--valid-loss-weight", type=float, default=0.1)
    parser.add_argument("--nav-loss-weight", type=float, default=0.5)
    parser.add_argument("--manip-loss-weight", type=float, default=0.5)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    set_seed(args.seed)
    label_paths = expand_paths(args.labels)
    allowed_layouts = tuple(int(value) for value in args.allowed_layouts.split(",") if value.strip())
    dataset = RolloutSuccessDataset(
        label_paths,
        image_size=args.image_size,
        allowed_layouts=allowed_layouts,
        allow_any_layout=args.allow_any_layout,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    config = {
        "model_type": "candidate_success_critic",
        "image_size": args.image_size,
        "target_frame": "robot_delta",
        "latent_dim": 256,
        "hidden_dim": 256,
        "image_encoder": args.image_encoder,
        "pretrained_model_name": args.pretrained_model_name,
        "pretrained_feature_dim": args.pretrained_feature_dim,
        "freeze_pretrained_encoder": not args.unfreeze_pretrained_encoder,
        "jepa_hub_repo": "facebookresearch/jepa-wms",
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_success_critic(config).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    metrics = None
    for epoch in range(args.epochs):
        totals = {key: 0.0 for key in ("loss", "valid", "nav", "manip", "success", "ranking", "brier")}
        batches = 0
        model.train()
        for batch in loader:
            output = model(batch["image"].to(device), batch["pose"].to(device))
            trial_weight = batch["trial_weight"].to(device)
            valid_loss = weighted_bce(output["valid_logit"], batch["valid"].to(device), trial_weight)
            nav_loss = weighted_bce(output["nav_logit"], batch["nav"].to(device), trial_weight)
            manip_loss = weighted_bce(output["manip_logit"], batch["manip"].to(device), batch["manip_weight"].to(device))
            success_loss = weighted_bce(output["success_logit"], batch["success"].to(device), trial_weight)
            ranking_loss = same_group_ranking_loss(
                output["success_logit"], batch["success"].to(device), batch["group_id"]
            )
            loss = (
                success_loss
                + args.valid_loss_weight * valid_loss
                + args.nav_loss_weight * nav_loss
                + args.manip_loss_weight * manip_loss
                + args.ranking_loss_weight * ranking_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            brier = ((torch.sigmoid(output["success_logit"]) - batch["success"].to(device)) ** 2).mean()
            values = (loss, valid_loss, nav_loss, manip_loss, success_loss, ranking_loss, brier)
            for key, value in zip(totals, values):
                totals[key] += float(value.detach().cpu())
            batches += 1
        metrics = {key: value / max(batches, 1) for key, value in totals.items()}
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch:04d} " + " ".join(f"{key}={value:.5f}" for key, value in metrics.items()))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config, "metrics": metrics}, args.output)
    with open(args.output.replace(".pt", ".json"), "w") as f:
        json.dump(
            {
                "output": os.path.abspath(args.output),
                "labels": label_paths,
                "num_candidates": len(dataset),
                "allowed_layouts": allowed_layouts,
                "metrics": metrics,
                "config": config,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
