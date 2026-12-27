"""Fine-tune GAM's native future_predictor with rendered future-image latents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_future_scorer import (  # noqa: E402
    GAMFutureLatentScorer,
    base_delta_to_pose_condition,
)


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    return torch.from_numpy(array)[None, None]


def channel_norm(value: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(value.float(), (value.shape[-1],))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-dir", required=True)
    parser.add_argument("--repo-dir", default="vendor/Geometric-Action-Model")
    parser.add_argument("--config", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml")
    parser.add_argument("--checkpoint", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt")
    parser.add_argument("--da3-checkpoint", default="vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--last-blocks", type=int, default=2)
    parser.add_argument("--delta-loss-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    pairs_dir = Path(args.pairs_dir).expanduser().resolve()
    rows = [json.loads(line) for line in (pairs_dir / "manifest.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("pair manifest is empty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = GAMFutureLatentScorer(
        repo_dir=args.repo_dir,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        da3_ckpt_path=args.da3_checkpoint,
        device=device,
    ).to(device)
    scorer.student_da3.requires_grad_(False).eval()
    scorer.future_predictor.requires_grad_(False)

    train_prefixes = (
        "pose_condition_proj",
        "lang_proj",
        "out_visual_norm",
        "future_visual_proj",
    )
    trainable_names = []
    block_start = max(0, len(scorer.future_predictor.blocks) - args.last_blocks)
    for name, parameter in scorer.future_predictor.named_parameters():
        trainable = name.startswith(train_prefixes)
        if name.startswith("blocks."):
            block_index = int(name.split(".")[1])
            trainable = block_index >= block_start
        parameter.requires_grad_(trainable)
        if trainable:
            trainable_names.append(name)
    parameters = [p for p in scorer.future_predictor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    print(f"trainable parameters: {sum(p.numel() for p in parameters):,}", flush=True)

    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        order = torch.randperm(len(rows)).tolist()
        losses = []
        scorer.future_predictor.train()
        for step, row_index in enumerate(order):
            row = rows[row_index]
            current_image = load_image(Path(row["current_image"])).to(device)
            future_path = Path(row["future_image"])
            if not future_path.is_absolute():
                future_path = pairs_dir / future_path
            future_image = load_image(future_path).to(device)
            delta = torch.tensor(row["candidate_delta_robot"], device=device, dtype=torch.float32)[None]
            with torch.no_grad():
                current_tokens = scorer.encode_current(current_image, num_views=1)
                target_tokens = scorer.encode_current(future_image, num_views=1)
            action_history = torch.zeros(
                1, 1, scorer.action_steps_per_token, 7, device=device, dtype=delta.dtype
            )
            pose_condition = base_delta_to_pose_condition(delta)[:, None]
            lang_feats, lang_mask = scorer.encode_prompts([row["task_name"]])
            proprio = torch.zeros(1, 7, device=device, dtype=current_tokens.dtype)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                prediction = scorer.future_predictor(
                    past_visual_tokens=current_tokens,
                    proprio=proprio,
                    proprio_history=proprio[:, None],
                    past_action_history=action_history,
                    pose_condition=pose_condition,
                    lang_feats=lang_feats,
                    lang_padding_mask=lang_mask,
                )["predicted_next_visual_tokens"]
                raw_loss = F.mse_loss(prediction.float(), target_tokens.float())
                pred_delta = prediction.float() - current_tokens.float()
                target_delta = target_tokens.float() - current_tokens.float()
                delta_loss = F.mse_loss(channel_norm(pred_delta), channel_norm(target_delta))
                loss = raw_loss + args.delta_loss_weight * delta_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 16 == 0:
                print(f"epoch {epoch + 1} step {step + 1}/{len(rows)} loss={np.mean(losses[-16:]):.6f}", flush=True)
        epoch_loss = float(np.mean(losses))
        print(f"epoch {epoch + 1}: mean_loss={epoch_loss:.6f}", flush=True)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in scorer.future_predictor.named_parameters()
                if name in trainable_names
            }

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "num_pairs": len(rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "last_blocks": args.last_blocks,
        "delta_loss_weight": args.delta_loss_weight,
        "best_train_loss": best_loss,
        "target_encoder": "GAM student_da3 early visual tokens, frozen stop-gradient",
        "predictor": "GAM future_predictor",
        "trainable_parameter_count": int(sum(p.numel() for p in parameters)),
    }
    torch.save({"model_state_dict": best_state, "config": config}, output)
    output.with_suffix(".json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
