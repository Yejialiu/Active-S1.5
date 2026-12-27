import argparse
import os
import shutil
import subprocess


EXPECTED_NAME = "dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth"
HF_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
PUBLIC_PTH_URL = ""
HF_CANDIDATES = [
    EXPECTED_NAME,
    "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "dinov3-vitl16-pretrain-lvd1689m.pth",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        default=os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "vendor", "pretrained")
        ),
    )
    parser.add_argument("--repo-id", default=HF_REPO)
    parser.add_argument(
        "--source-file",
        default=None,
        help="Local raw DINOv3 ViT-L/16 .pth obtained from Meta's gated download.",
    )
    parser.add_argument(
        "--url",
        default=PUBLIC_PTH_URL,
        help="Direct gated Meta download URL for the raw .pth. Public fallback is intentionally empty.",
    )
    args = parser.parse_args()

    output_dir = os.path.join(args.output_root, "dinov3")
    output_path = os.path.join(output_dir, EXPECTED_NAME)
    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"exists {output_path}")
        return

    if args.source_file:
        if not os.path.exists(args.source_file) or os.path.getsize(args.source_file) == 0:
            raise SystemExit(f"--source-file is missing or empty: {args.source_file}")
        shutil.copy2(args.source_file, output_path)
        print(f"saved {output_path}")
        return

    if args.url:
        tmp_path = output_path + ".download"
        try:
            subprocess.run(
                ["wget", "-q", "-c", args.url, "-O", tmp_path],
                check=True,
            )
            if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                raise RuntimeError(f"Downloaded empty file: {tmp_path}")
            os.replace(tmp_path, output_path)
            print(f"saved {output_path}")
            return
        except Exception as public_exc:
            print(f"direct .pth download failed, falling back to Hugging Face metadata: {public_exc}")

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Install it in the active env with "
            "`pip install huggingface_hub`."
        ) from exc

    try:
        files = set(list_repo_files(args.repo_id))
    except Exception as exc:
        raise SystemExit(
            f"Could not list {args.repo_id}. This model is gated; run "
            "`huggingface-cli login` with an account that has accepted the "
            "DINOv3 license/access terms, then rerun this script. "
            f"Original error: {exc}"
        ) from exc

    filename = next((name for name in HF_CANDIDATES if name in files), None)
    if filename is None:
        raise SystemExit(
            f"Could not find a known DINOv3 ViT-L/16 checkpoint in {args.repo_id}. "
            f"Looked for: {HF_CANDIDATES}. Available .pth files: "
            f"{[name for name in sorted(files) if name.endswith('.pth')]}. "
            "The official HF repo currently exposes Transformers safetensors, "
            "while JEPA-WM's DINO hub path expects a raw PyTorch .pth checkpoint. "
            "Use `--source-file /path/to/raw.pth` or `--url <Meta emailed .pth URL>` "
            "after accepting the gated DINOv3 terms."
        )

    try:
        downloaded = hf_hub_download(repo_id=args.repo_id, filename=filename)
    except Exception as exc:
        raise SystemExit(
            f"Could not download {filename} from {args.repo_id}. If access is "
            "gated, run `huggingface-cli login` after accepting the DINOv3 "
            f"terms. Original error: {exc}"
        ) from exc

    if os.path.abspath(downloaded) != os.path.abspath(output_path):
        shutil.copy2(downloaded, output_path)
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
