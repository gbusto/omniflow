"""Helpers for syncing local outputs to a Hugging Face dataset repo.

Function usage:
    from omniflow.utils.hf_helper import sync_hf_dataset
    sync_hf_dataset(source_folder="./OUT", repo_id="yourname/my_dataset", path_in_repo=".")

CLI usage:
    python -m omniflow.utils.hf_helper --source ./OUT --repo yourname/my_dataset \
        --path-in-repo . --include "**/*.png" manifest.* --exclude "**/.DS_Store" "**/*.tmp"

Requires `huggingface_hub` (pip install huggingface_hub). Safe to rerun; unchanged files are skipped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def sync_hf_dataset(
    source_folder: str | Path,
    repo_id: str,
    *,
    repo_type: str = "dataset",
    path_in_repo: str | None = ".",
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    commit_message: str | None = "sync from omniflow",
) -> None:
    """Upload a local folder to a Hugging Face Hub repo.

    Args:
        source_folder: Local folder path to sync.
        repo_id: Target repository (e.g., "username/my_dataset").
        repo_type: "dataset" (default) or "model"/"space".
        path_in_repo: Subfolder inside the repo to upload to (default ".").
        allow_patterns: Optional glob patterns to include (e.g., ["**/*.png", "manifest.*"]).
        ignore_patterns: Optional glob patterns to exclude.
        commit_message: Commit message for the upload.
    """
    try:
        from huggingface_hub import upload_folder
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required; install with `pip install huggingface_hub`"
        ) from exc

    folder_path = Path(source_folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Source folder not found: {folder_path}")

    upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=str(folder_path),
        path_in_repo=path_in_repo,
        allow_patterns=list(allow_patterns) if allow_patterns else None,
        ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
        commit_message=commit_message,
    )


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Sync a local folder to a Hugging Face dataset repo")
    ap.add_argument("--source", required=True, help="Local source folder (e.g., ./OUT)")
    ap.add_argument("--repo", required=True, help="Target repo id (e.g., yourname/my_dataset)")
    ap.add_argument("--path-in-repo", default=".", help="Subfolder in repo (default: .)")
    ap.add_argument("--include", nargs="*", default=["**/*.png", "manifest.*"], help="Allow patterns to include")
    ap.add_argument("--exclude", nargs="*", default=["**/.DS_Store", "**/*.tmp"], help="Ignore patterns to exclude")
    ap.add_argument("--message", default="sync from omniflow", help="Commit message")
    args = ap.parse_args()

    try:
        sync_hf_dataset(
            source_folder=args.source,
            repo_id=args.repo,
            path_in_repo=args.path_in_repo,
            allow_patterns=args.include,
            ignore_patterns=args.exclude,
            commit_message=args.message,
        )
    except Exception as e:
        print(f"Sync failed: {e}", file=sys.stderr)
        raise
    else:
        print("Sync completed.")


