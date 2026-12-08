"""Download NTU-ARIS MMAUD sequence subset from Hugging Face (preserved from colleague repo)."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="V1/filesystem_format/Mavic3")
    parser.add_argument("--local-dir", default="data/raw/MMAUD")
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import snapshot_download  # type: ignore

    print(f"[INFO] Downloading NTU-ARIS MMAUD '{args.sequence}' into '{args.local_dir}'...")
    snapshot_download(
        repo_id="Yuan-Shenghai/MMAUD",
        repo_type="dataset",
        allow_patterns=[
            f"{args.sequence}/*",
            f"{args.sequence}/**",
            "calibration/**/*.yaml",
            "calibration/*.yaml",
        ],
        local_dir=args.local_dir,
    )
    print(f"[INFO] Download complete: {args.local_dir}")


if __name__ == "__main__":
    main()
