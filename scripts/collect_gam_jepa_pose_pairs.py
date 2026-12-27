"""Collect simulator-rendered pose-transition pairs for GAM JEPA fine-tuning."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nwmm.gam_delta_pose import apply_robot_delta_to_world  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def candidate_deltas(target: np.ndarray, count: int) -> list[np.ndarray]:
    candidates = [target * scale for scale in (1.0, 0.75, 0.5, 0.25)]
    yaw = target.copy()
    yaw[2] += math.radians(-10.0 if target[2] >= 0 else 10.0)
    candidates.append(yaw)
    return [np.asarray(item, dtype=np.float32) for item in candidates[:count]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-rows", type=int, default=64)
    parser.add_argument("--candidates-per-row", type=int, default=3)
    parser.add_argument("--camera", default="robot0_robotview")
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    source = Path(args.source_data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)
    (output / "future_images").mkdir()
    metadata = json.loads((source / "metadata.json").read_text())
    rows = [json.loads(line) for line in (source / "manifest.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row.get("split") == args.split]
    rng = np.random.default_rng(args.seed)
    selected = rng.permutation(len(rows))[: args.max_rows]
    rows = [rows[int(index)] for index in selected]

    grouped: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        key = (str(row["suite"]), int(row["task_id"]), int(row.get("init_state_index", 0)))
        grouped.setdefault(key, []).append(row)

    pair_index = 0
    written = []
    camera_size = int(metadata.get("camera_size", 224))
    with (output / "manifest.jsonl").open("w", buffering=1) as manifest:
        for (suite, task_id, init_state_index), task_rows in grouped.items():
            env, task_name, init_states = create_rollout_env_libero(
                suite_name=suite,
                task_id=task_id,
                camera_names=(args.camera,),
                camera_size=camera_size,
                render_gpu_device_id=args.render_gpu_device_id,
                control_freq=20,
                env_image_hflip=True,
                env_image_vflip=True,
                env_image_rotate180=True,
            )
            try:
                env.set_init_state(init_states[init_state_index % len(init_states)])
                for row in task_rows:
                    current_pose = np.asarray(row["current_world_pose"], dtype=np.float32)
                    current_info = env.set_robot_base_world_pose(current_pose)
                    if not current_info["collision_free"]:
                        continue
                    target = np.asarray(row["target_delta_robot"], dtype=np.float32)
                    current_rel = row.get("images", {}).get(args.camera, row["image"])
                    for delta in candidate_deltas(target, args.candidates_per_row):
                        future_pose = apply_robot_delta_to_world(current_pose, delta)
                        pose_info = env.set_robot_base_world_pose(future_pose)
                        if not pose_info["collision_free"]:
                            env.set_robot_base_world_pose(current_pose)
                            continue
                        observation = env.get_observation()
                        future_rel = Path("future_images") / f"{pair_index:07d}.jpg"
                        Image.fromarray(np.asarray(observation[f"{args.camera}_image"], dtype=np.uint8)).save(
                            output / future_rel, quality=95, subsampling=0
                        )
                        pair = {
                            "pair_index": pair_index,
                            "source_sample_index": int(row["sample_index"]),
                            "suite": suite,
                            "task_id": task_id,
                            "task_name": task_name,
                            "current_image": str(source / current_rel),
                            "future_image": str(future_rel),
                            "candidate_delta_robot": delta.tolist(),
                            "current_world_pose": current_pose.tolist(),
                            "future_world_pose": future_pose.tolist(),
                            "target_source": "simulator_rendered_candidate_rgb",
                        }
                        manifest.write(json.dumps(pair) + "\n")
                        written.append(pair)
                        pair_index += 1
                        env.set_robot_base_world_pose(current_pose)
            finally:
                env.close()

    summary = {
        "num_source_rows": len(rows),
        "num_pairs": len(written),
        "camera": args.camera,
        "camera_size": camera_size,
        "source_data_dir": str(source),
        "candidate_target": "GAM student_da3 early visual tokens from rendered future RGB",
    }
    (output / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
