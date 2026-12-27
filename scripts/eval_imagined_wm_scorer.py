"""Evaluate a no-render candidate scorer against rendered WM teacher logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nwmm.success_critic import build_success_critic
from scripts.train_imagined_wm_scorer import TeacherCandidateDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    dataset = TeacherCandidateDataset(
        args.results,
        args.manifests,
        image_size=int(config.get("image_size", 224)),
        temperature=args.temperature,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_success_critic(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predictions, targets, groups = [], [], []
    with torch.inference_mode():
        for batch in loader:
            output = model(batch["image"].to(device), batch["pose"].to(device))
            predictions.extend(torch.sigmoid(output["success_logit"]).cpu().tolist())
            targets.extend(batch["target"].tolist())
            groups.extend(batch["group"].tolist())
    predictions = np.asarray(predictions, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    groups = np.asarray(groups, dtype=np.int64)
    correlation = float(np.corrcoef(predictions, targets)[0, 1]) if len(targets) > 1 else float("nan")
    agreements = []
    for group in np.unique(groups):
        mask = groups == group
        agreements.append(int(np.argmax(predictions[mask])) == int(np.argmax(targets[mask])))
    metrics = {
        "num_candidates": int(len(targets)),
        "mse": float(np.mean((predictions - targets) ** 2)),
        "mae": float(np.mean(np.abs(predictions - targets))),
        "pearson": correlation,
        "top1_agreement": float(np.mean(agreements)),
        "num_candidate_sets": int(len(agreements)),
    }
    print(json.dumps(metrics, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
