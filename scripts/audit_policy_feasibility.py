"""Gate pose-mobilization experiments on manipulation-policy feasibility."""

import argparse
import glob
import json
import os
import re

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", required=True)
    parser.add_argument("--layouts", default="1,4,7,8,9")
    parser.add_argument("--existence-threshold", type=float, default=0.01)
    parser.add_argument("--stable-threshold", type=float, default=0.50)
    parser.add_argument("--output", required=True)
    parser.add_argument("--require-stable", action="store_true")
    args = parser.parse_args()

    requested = [int(value) for value in args.layouts.split(",") if value.strip()]
    rows = []
    for layout_id in requested:
        pattern = os.path.join(args.log_root, "**", f"layout{layout_id}_style*_seed*", "ep*_info.npz")
        paths = sorted(glob.glob(pattern, recursive=True))
        if not paths:
            rows.append({"layout_id": layout_id, "status": "missing", "success_rate": None})
            continue
        values = []
        for path in paths:
            with np.load(path, allow_pickle=True) as data:
                if "success" in data:
                    values.append(float(np.asarray(data["success"]).reshape(-1)[0]))
        # vanilla_policy writes its aggregate rollout rate to every ep file.
        success_rate = float(np.mean(values)) if values else 0.0
        if success_rate >= args.stable_threshold:
            status = "stable"
        elif success_rate >= args.existence_threshold:
            status = "exists_but_unstable"
        else:
            status = "not_demonstrated"
        rows.append(
            {
                "layout_id": layout_id,
                "status": status,
                "success_rate": success_rate,
                "num_log_files": len(paths),
                "log_dir": os.path.dirname(paths[0]),
            }
        )
    existence_pass = all(row["status"] in ("stable", "exists_but_unstable") for row in rows)
    stable_pass = all(row["status"] == "stable" for row in rows)
    result = {
        "definition": "Manipulation policy at the task-defined canonical/default base pose; no navigation or learned pose selection.",
        "layouts": requested,
        "existence_threshold": args.existence_threshold,
        "stable_threshold": args.stable_threshold,
        "existence_pass": existence_pass,
        "stable_pass": stable_pass,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    for row in rows:
        rate = "missing" if row["success_rate"] is None else f"{row['success_rate']:.3f}"
        print(f"layout{row['layout_id']}: {rate} ({row['status']})")
    print(f"existence_pass={existence_pass} stable_pass={stable_pass}")
    if not existence_pass or (args.require_stable and not stable_pass):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
