"""Train a value head on frozen GAM action-conditioned future latents."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_future_scorer import GAMFutureLatentScorer, GAMFutureValueHead  # noqa: E402


def wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def make_candidates(target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = [np.zeros(3, dtype=np.float32)]
    values.extend(scale * target for scale in (1.0, 0.75, 0.5, 0.25))
    for offset in (-0.05, 0.05):
        candidate = target.copy()
        candidate[1] += offset
        values.append(candidate)
    for offset in (-math.radians(10.0), math.radians(10.0)):
        candidate = target.copy()
        candidate[2] = wrap_angle(np.asarray(candidate[2] + offset)).item()
        values.append(candidate)
    for _ in range(4):
        candidate = target + rng.normal(0.0, [0.12, 0.12, math.radians(25.0)]).astype(np.float32)
        candidate[2] = wrap_angle(np.asarray(candidate[2])).item()
        values.append(candidate)
    return np.asarray(values, dtype=np.float32)


def residual_value(candidates: np.ndarray, target: np.ndarray, yaw_weight_m: float) -> np.ndarray:
    residual = target[None] - candidates
    residual[:, 2] = wrap_angle(residual[:, 2])
    cost = np.linalg.norm(residual[:, :2], axis=1) + yaw_weight_m * np.abs(residual[:, 2])
    return np.exp(-cost / 0.10).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--repo-dir", default="vendor/Geometric-Action-Model")
    parser.add_argument("--config", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml")
    parser.add_argument("--checkpoint", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt")
    parser.add_argument("--da3-checkpoint", default="vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth")
    parser.add_argument("--output", required=True)
    parser.add_argument("--finetuned-predictor", default=None)
    parser.add_argument("--max-rows", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--yaw-weight-m", type=float, default=0.15)
    parser.add_argument("--rank-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir).expanduser().resolve()
    rows = [json.loads(line) for line in (data_dir / "manifest.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row.get("split", "train") == "train"]
    if not rows:
        raise ValueError("no training rows found")
    selected = rng.permutation(len(rows))[: args.max_rows]
    rows = [rows[int(index)] for index in selected]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = GAMFutureLatentScorer(
        repo_dir=args.repo_dir,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        da3_ckpt_path=args.da3_checkpoint,
        device=device,
    ).to(device)
    if args.finetuned_predictor:
        scorer.load_finetuned_future_predictor(args.finetuned_predictor)

    feature_sets = []
    target_sets = []
    for index, row in enumerate(rows):
        image_rel = row.get("images", {}).get("robot0_robotview", row["image"])
        image = Image.open(data_dir / image_rel).convert("RGB")
        image_tensor = torch.from_numpy(
            np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        )[None, None]
        target = np.asarray(row["target_delta_robot"], dtype=np.float32)
        candidates = make_candidates(target, rng)
        with torch.inference_mode():
            features, _ = scorer.rollout_features(
                image_tensor,
                torch.from_numpy(candidates),
                prompts=[row["task_name"]],
            )
        feature_sets.append(features.cpu())
        target_sets.append(torch.from_numpy(residual_value(candidates, target, args.yaw_weight_m)))
        if (index + 1) % 8 == 0:
            print(f"extracted {index + 1}/{len(rows)} rows", flush=True)

    row_order = torch.randperm(len(rows))
    num_val_rows = max(1, len(rows) // 5)
    val_rows = set(row_order[:num_val_rows].tolist())
    train_indices = [i for i in range(len(rows)) if i not in val_rows]
    val_indices = [i for i in range(len(rows)) if i in val_rows]
    train_x = torch.cat([feature_sets[i] for i in train_indices]).to(device)
    train_y = torch.cat([target_sets[i] for i in train_indices]).to(device)
    val_x = torch.cat([x for i, x in enumerate(feature_sets) if i in val_rows]).to(device)
    val_y = torch.cat([y for i, y in enumerate(target_sets) if i in val_rows]).to(device)
    train_group_sizes = [len(target_sets[i]) for i in train_indices]

    def pairwise_rank_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        offset = 0
        for size in train_group_sizes:
            pred_group = prediction[offset : offset + size]
            target_group = target[offset : offset + size]
            target_diff = target_group[:, None] - target_group[None, :]
            mask = target_diff > 0.05
            if mask.any():
                pred_diff = pred_group[:, None] - pred_group[None, :]
                losses.append(torch.nn.functional.softplus(-pred_diff[mask]).mean())
            offset += size
        return torch.stack(losses).mean()

    pose_tail_dim = 4
    head = GAMFutureValueHead(
        train_x.shape[1], args.hidden_dim, pose_tail_dim=pose_tail_dim
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    best_state = None
    best_val = float("inf")
    for epoch in range(args.epochs):
        head.train()
        prediction = head(train_x)
        mse_loss = torch.nn.functional.mse_loss(prediction, train_y)
        rank_loss = pairwise_rank_loss(prediction, train_y)
        loss = mse_loss + args.rank_weight * rank_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        head.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(head(val_x), val_y).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"epoch {epoch + 1}: loss={loss.item():.6f} "
                f"train_mse={mse_loss.item():.6f} rank={rank_loss.item():.6f} "
                f"val_mse={val_loss:.6f}",
                flush=True,
            )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "input_dim": int(train_x.shape[1]),
        "hidden_dim": args.hidden_dim,
        "pose_tail_dim": pose_tail_dim,
        "num_rows": len(rows),
        "num_train_candidates": int(train_x.shape[0]),
        "num_val_candidates": int(val_x.shape[0]),
        "yaw_weight_m": args.yaw_weight_m,
        "rank_weight": args.rank_weight,
        "best_val_mse": best_val,
        "data_dir": str(data_dir),
        "row_selection": "seeded_random_train_rows",
        "seed": args.seed,
        "prompt_conditioned": True,
        "finetuned_predictor": args.finetuned_predictor,
    }
    torch.save({"model_state_dict": best_state, "config": config}, output)
    output.with_suffix(".json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
