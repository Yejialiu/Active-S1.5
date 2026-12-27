"""Generate stratified SE(2) perturbations for fixed-pose rollout labeling."""

import argparse
import json
import math
import os

import numpy as np


def parse_floats(value):
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--center", required=True, help="Global center pose x,y,theta.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-info", default=None)
    parser.add_argument("--radii", default="0,0.05,0.10,0.15,0.20,0.30")
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--yaw-degrees", default="0,-5,5,-10,10,-20,20,-30,30")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    center = np.asarray(parse_floats(args.center), dtype=np.float32)
    if center.shape != (3,):
        raise ValueError("--center must be x,y,theta")
    radii = parse_floats(args.radii)
    yaws = [math.radians(value) for value in parse_floats(args.yaw_degrees)]
    candidates = []
    seen = set()
    for radius in radii:
        directions = [0.0] if abs(radius) < 1e-9 else np.linspace(0.0, 2.0 * np.pi, args.directions, endpoint=False)
        for direction in directions:
            for yaw in yaws:
                pose = center + np.asarray([radius * np.cos(direction), radius * np.sin(direction), yaw], dtype=np.float32)
                pose[2] = np.arctan2(np.sin(pose[2]), np.cos(pose[2]))
                key = tuple(np.round(pose, 6))
                if key not in seen:
                    seen.add(key)
                    candidates.append(pose)
    if args.max_candidates and len(candidates) > args.max_candidates:
        rng = np.random.default_rng(args.seed)
        # Always retain the exact center, then subsample the remainder.
        rest = np.arange(1, len(candidates))
        keep = np.concatenate([[0], rng.choice(rest, args.max_candidates - 1, replace=False)])
        candidates = [candidates[int(index)] for index in keep]
    candidates = np.asarray(candidates, dtype=np.float32)
    repeated = np.repeat(candidates, args.repeat, axis=0)
    output = {
        "source_info": args.source_info,
        "source": "stratified_perturbation",
        "center_pose": center.tolist(),
        "radii": radii,
        "yaw_degrees": parse_floats(args.yaw_degrees),
        "repeat": args.repeat,
        "top_k": len(candidates),
        "poses": repeated.tolist(),
        "scores": np.full(len(repeated), np.nan).tolist(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"{args.output}: {len(candidates)} candidates x {args.repeat} trials")


if __name__ == "__main__":
    main()
