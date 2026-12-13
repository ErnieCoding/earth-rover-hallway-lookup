"""Download the recorded drives (HDF5, ~0.8 GB) from the Hugging Face dataset.

    python -m rovernav.data.download            # into ./logs
    python -m rovernav.data.download --dest D:/rover-logs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..config import DATASET_REPO, LOGS_DIR


def download(dest: Path = LOGS_DIR, repo: str = DATASET_REPO, pattern: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    allow = [pattern] if pattern else ["*.h5", "**/*.h5"]
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest), allow_patterns=allow)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=LOGS_DIR)
    parser.add_argument("--repo", default=DATASET_REPO)
    parser.add_argument("--only", help="glob of files to fetch, e.g. 'full/*.h5'")
    args = parser.parse_args()
    path = download(args.dest, args.repo, args.only)
    files = sorted(path.rglob("*.h5"))
    print(f"{len(files)} recordings in {path}")


if __name__ == "__main__":
    main()
