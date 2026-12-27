import argparse
import glob
import json
import os
import re

import numpy as np


def parse_layout_style_seed(path):
    name = os.path.basename(path.rstrip(os.sep))
    match = re.match(r"layout(?P<layout>\d+)_style(?P<style>\d+)_seed(?P<seed>\d+)", name)
    if not match:
        return None
    return {key: int(value) for key, value in match.groupdict().items()}


def summarize_log_root(log_root):
    rows = []
    pattern = os.path.join(
        log_root,
        "CloseSingleDoor",
        "world_mobi_v3wm_realtime",
        "bc_xfmr",
        "layout*_style*_seed*",
    )
    for run_dir in sorted(glob.glob(pattern)):
        ids = parse_layout_style_seed(run_dir)
        if ids is None:
            continue
        successes = []
        for info_path in sorted(glob.glob(os.path.join(run_dir, "ep*_info.npz"))):
            try:
                data = np.load(info_path, allow_pickle=True)
                if "success" in data:
                    successes.append(float(data["success"].item()))
            except Exception as exc:
                rows.append(
                    {
                        **ids,
                        "run_dir": run_dir,
                        "error": f"failed to read {info_path}: {exc}",
                    }
                )
        if successes:
            rows.append(
                {
                    **ids,
                    "episodes": len(successes),
                    "successes": int(np.sum(successes)),
                    "success_rate": float(np.mean(successes)),
                    "run_dir": run_dir,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch-log-root", required=True)
    parser.add_argument("--pretrained-log-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    scratch = summarize_log_root(args.scratch_log_root)
    pretrained = summarize_log_root(args.pretrained_log_root)
    payload = {
        "scratch_log_root": args.scratch_log_root,
        "pretrained_log_root": args.pretrained_log_root,
        "scratch": scratch,
        "pretrained": pretrained,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    by_key = {}
    for label, rows in (("scratch", scratch), ("pretrained", pretrained)):
        for row in rows:
            if "success_rate" not in row:
                continue
            key = (row["layout"], row["style"], row["seed"])
            by_key.setdefault(key, {})[label] = row

    print("layout style seed scratch pretrained delta")
    for key in sorted(by_key):
        pair = by_key[key]
        scratch_rate = pair.get("scratch", {}).get("success_rate")
        pretrained_rate = pair.get("pretrained", {}).get("success_rate")
        delta = None
        if scratch_rate is not None and pretrained_rate is not None:
            delta = pretrained_rate - scratch_rate
        print(
            key[0],
            key[1],
            key[2],
            "NA" if scratch_rate is None else f"{scratch_rate:.3f}",
            "NA" if pretrained_rate is None else f"{pretrained_rate:.3f}",
            "NA" if delta is None else f"{delta:+.3f}",
        )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
