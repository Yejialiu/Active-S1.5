"""Smoke-test GAM native future_predictor candidate scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_future_scorer import GAMFutureLatentScorer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25")
    parser.add_argument("--repo-dir", default="vendor/Geometric-Action-Model")
    parser.add_argument("--config", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml")
    parser.add_argument("--checkpoint", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt")
    parser.add_argument("--da3-checkpoint", default="vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth")
    parser.add_argument("--output", default="results/gam_future_scorer_smoke.json")
    parser.add_argument("--score-mode", choices=["latent_change", "progress"], default="progress")
    args = parser.parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    row = json.loads((data_dir / "manifest.jsonl").read_text().splitlines()[0])
    image_rel = row.get("images", {}).get("robot0_robotview", row["image"])
    image = Image.open(data_dir / image_rel).convert("RGB").resize((224, 224))
    image_tensor = torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    image_tensor = image_tensor[None, None]
    target_delta = np.asarray(row["target_delta_robot"], dtype=np.float32)
    candidates = np.stack(
        [
            np.zeros(3, dtype=np.float32),
            target_delta,
            0.75 * target_delta,
            0.5 * target_delta,
        ],
        axis=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = GAMFutureLatentScorer(
        repo_dir=args.repo_dir,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        da3_ckpt_path=args.da3_checkpoint,
        device=device,
    ).to(device)
    with torch.inference_mode():
        scores = scorer.score(
            image_tensor,
            torch.from_numpy(candidates),
            score_mode=args.score_mode,
        ).detach().cpu().tolist()
    result = {
        "sample_index": int(row["sample_index"]),
        "candidate_deltas": candidates.tolist(),
        "scores": scores,
        "best_index": int(np.argmax(scores)),
        "score_mode": args.score_mode,
        "load_info": scorer.load_info,
        "score_source": "gam_student_da3_future_predictor_action_conditioned_latent_rollout",
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
