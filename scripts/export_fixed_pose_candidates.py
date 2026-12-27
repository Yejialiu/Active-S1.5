import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from nwmm.candidate_labels import valid_score_order


def load_candidate_poses(info_path, source, top_k, include_invalid=False):
    data = np.load(info_path, allow_pickle=True)
    points = np.asarray(data["sampled_points"], dtype=np.float32)
    scores = np.asarray(data["sampled_scores"], dtype=np.float32)
    if source == "score":
        order = np.argsort(scores)[::-1] if include_invalid else valid_score_order(scores)
    elif source == "history":
        order = np.arange(len(points))
        if not include_invalid:
            valid = set(int(i) for i in valid_score_order(scores))
            order = np.asarray([i for i in order if int(i) in valid], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported source: {source}")
    order = order[:top_k]
    return points[order], scores[order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--info", required=True, help="Path to ep*_info.npz from a BO/rich log.")
    parser.add_argument("--output", required=True, help="Output JSON file with key `poses`.")
    parser.add_argument("--source", choices=["score", "history"], default="score")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Also export -1/-2/-3 sentinel candidates (diagnostics only).",
    )
    args = parser.parse_args()

    poses, scores = load_candidate_poses(
        args.info,
        args.source,
        args.top_k,
        include_invalid=args.include_invalid,
    )
    if len(poses) == 0:
        raise ValueError(
            "No valid positive-score candidates found. Use --include-invalid only "
            "for explicit failure diagnostics."
        )
    repeated_poses = np.repeat(poses, args.repeat, axis=0)
    repeated_scores = np.repeat(scores, args.repeat, axis=0)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(
            {
                "source_info": args.info,
                "source": args.source,
                "top_k": args.top_k,
                "repeat": args.repeat,
                "poses": repeated_poses.tolist(),
                "scores": repeated_scores.tolist(),
            },
            f,
            indent=2,
        )
    print(args.output)


if __name__ == "__main__":
    main()
