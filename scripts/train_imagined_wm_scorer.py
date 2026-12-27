"""Distill rendered WM-sensing teacher scores into a no-render candidate scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from nwmm.success_critic import build_success_critic


class TeacherCandidateDataset(Dataset):
    def __init__(self, result_paths, manifest_paths, image_size=224, temperature=0.5):
        manifests = {}
        for path in manifest_paths:
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                key = (str(row.get("suite", "")), int(row.get("task_id", -1)), int(row["sample_index"]))
                manifests[key] = (Path(path).parent, row)
        self.items = []
        group_index = 0
        for result_path in result_paths:
            for line in Path(result_path).read_text().splitlines():
                record = json.loads(line)
                key = (
                    str(record.get("suite", "")),
                    int(record.get("task_id", -1)),
                    int(record["sample_index"]),
                )
                if key not in manifests:
                    continue
                root, row = manifests[key]
                trajectory = record.get("trajectory", [])
                first = next((step for step in trajectory if step.get("refine_index") == 0), None)
                if first is None:
                    continue
                image_rel = row.get("images", {}).get("robot0_robotview", row.get("image"))
                image_path = root / image_rel
                for candidate in first.get("candidate_sensing", []):
                    delta = candidate.get("motion_delta_robot")
                    if delta is None or "score" not in candidate:
                        continue
                    teacher_score = float(candidate["score"])
                    target = 1.0 / (1.0 + np.exp(-teacher_score / max(float(temperature), 1e-6)))
                    if not candidate.get("collision_free", True):
                        target = 0.0
                    self.items.append((image_path, delta, target, group_index))
                group_index += 1
        if not self.items:
            raise ValueError("No teacher candidates found; check result/manifest alignment.")
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_path, delta, target, group_index = self.items[index]
        image = Image.open(image_path).convert("RGB").resize((self.image_size, self.image_size))
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return {
            "image": torch.from_numpy(array),
            "pose": torch.tensor(delta, dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "group": torch.tensor(group_index, dtype=torch.int64),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--image-encoder",
        choices=["scratch", "jepa_wm_droid", "vjepa2_ac_droid"],
        default="scratch",
    )
    parser.add_argument("--pretrained-model-name", default="vjepa2_ac_droid")
    parser.add_argument("--pretrained-feature-dim", type=int, default=1408)
    parser.add_argument("--unfreeze-pretrained-encoder", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    dataset = TeacherCandidateDataset(args.results, args.manifests, args.image_size, args.temperature)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            output = model(batch["image"].to(device), batch["pose"].to(device))
            loss = F.binary_cross_entropy_with_logits(
                output["success_logit"], batch["target"].to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        if epoch == 0 or epoch == args.epochs - 1 or epoch % 10 == 9:
            print(f"epoch={epoch:04d} loss={total / max(len(loader), 1):.6f}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, output)
    output.with_suffix(".json").write_text(json.dumps({"num_items": len(dataset), "config": config}, indent=2))


if __name__ == "__main__":
    main()
