#!/usr/bin/env python3
import argparse
import os
from pathlib import Path


def size_text(path):
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f}{unit}" if unit != "B" else f"{size}B"
        size /= 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gam-root",
        default="/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model",
    )
    args = parser.parse_args()
    root = Path(args.gam_root).resolve()
    checks = {
        "GAM repo": root / "README.md",
        "Depth-Anything-3 source": root / "src" / "Depth-Anything-3" / "src" / "depth_anything_3",
        "DA3 base checkpoint": root / "checkpoints" / "track4world_da3.pth",
        "GAM HF checkpoint root": root / "checkpoints_hf" / "3da-libero-gam",
    }
    ok = True
    for label, path in checks.items():
        exists = path.exists()
        ok &= exists or label == "GAM HF checkpoint root"
        suffix = f" ({size_text(path)})" if exists and path.is_file() else ""
        print(f"{label}: {'OK' if exists else 'MISSING'} {path}{suffix}")
    if not (root / "checkpoints" / "track4world_da3.pth").exists():
        print(
            "\nDownload DA3 base checkpoint:\n"
            "  python - <<'PY'\n"
            "  from huggingface_hub import hf_hub_download\n"
            f"  hf_hub_download('SeonghuJeon/3da-libero-training-assets', repo_type='dataset', filename='checkpoints/track4world_da3.pth', local_dir='{root}')\n"
            "  PY"
        )
    if not (root / "checkpoints_hf" / "3da-libero-gam").exists():
        print(
            "\nOptional LIBERO GAM manipulation checkpoints:\n"
            f"  hf download SeonghuJeon/3da-libero-gam --local-dir {root / 'checkpoints_hf' / '3da-libero-gam'}"
        )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
