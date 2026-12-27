"""Aggregate repeated fixed-pose episodes into critic-ready success labels."""

import argparse
import json
import os

import numpy as np


def final_nav_error(data):
    if "error_history" not in data or len(data["error_history"]) == 0:
        return np.asarray([np.inf, np.inf, np.inf], dtype=np.float32)
    return np.asarray(data["error_history"][-1], dtype=np.float32)


def nav_succeeded(error, max_xy_error, max_theta_error):
    return bool(
        np.linalg.norm(np.asarray(error)[:2]) <= float(max_xy_error)
        and abs(float(np.asarray(error)[2])) <= float(max_theta_error)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-file", required=True)
    parser.add_argument("--run-dir", required=True, help="Directory containing ep*_info.npz.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-nav-xy-error", type=float, default=0.30)
    parser.add_argument("--max-nav-theta-error", type=float, default=0.30)
    args = parser.parse_args()

    with open(args.pose_file, "r") as f:
        pose_data = json.load(f)
    poses = np.asarray(pose_data["poses"], dtype=np.float32)
    scores = np.asarray(pose_data.get("scores", np.full(len(poses), np.nan)), dtype=np.float32)
    repeat = int(pose_data.get("repeat", 1))
    source_info = pose_data.get("source_info")
    context_image = None
    context_pose = None
    if source_info and os.path.exists(source_info):
        with np.load(source_info, allow_pickle=True) as data:
            if "world_mobi_context_pose" in data:
                context_pose = np.asarray(data["world_mobi_context_pose"], dtype=np.float32).tolist()
            image_candidate = source_info.replace("_info.npz", "_local_realtime.png")
            if os.path.exists(image_candidate):
                context_image = image_candidate

    rows = []
    for episode, pose in enumerate(poses):
        path = os.path.join(args.run_dir, f"ep{episode}_info.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=True) as data:
            error = final_nav_error(data)
            success = float(np.asarray(data.get("success", 0.0)).reshape(-1)[0])
        rows.append(
            {
                "episode": episode,
                "candidate_index": episode // repeat,
                "pose": pose.tolist(),
                "source_score": float(scores[episode]),
                "success": success,
                "nav_success": float(nav_succeeded(error, args.max_nav_xy_error, args.max_nav_theta_error)),
                "final_nav_error": error.tolist(),
            }
        )

    summary = []
    for candidate_index in sorted(set(row["candidate_index"] for row in rows)):
        group = [row for row in rows if row["candidate_index"] == candidate_index]
        summary.append(
            {
                "candidate_index": candidate_index,
                "pose": group[0]["pose"],
                "source_score": group[0]["source_score"],
                "success_rate": float(np.mean([row["success"] for row in group])),
                "num_success": int(sum(row["success"] > 0 for row in group)),
                "num_trials": len(group),
                "nav_success_trials": int(sum(row["nav_success"] > 0 for row in group)),
            }
        )
    output = {
        "pose_file": os.path.abspath(args.pose_file),
        "source_info": source_info,
        "context_image": context_image,
        "context_pose": context_pose,
        "run_root": os.path.abspath(args.run_dir),
        "group_id": os.path.abspath(args.run_dir),
        "rows": rows,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(args.output)


if __name__ == "__main__":
    main()
