"""Hugging Face Hub storage for data shards and checkpoints.

Kaggle commits start with an empty /kaggle/working, so anything a later session
needs must live on the Hub. Both repos are created PRIVATE and refused if they
are public. Making them public is a separate, manual step for you.

Token: read from the HF_TOKEN environment variable (Kaggle Secrets are exported
into the environment by the notebook setup cell). It is never written to disk.
"""
from __future__ import annotations

import os
from typing import List, Optional

DATA_REPO_TYPE = "dataset"
CKPT_REPO_TYPE = "model"
CKPT_KEEP_ON_HUB = 2


def _api():
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    return HfApi(token=token) if token else HfApi()


def ensure_private(repo: str, repo_type: str) -> None:
    """Create the repo if needed, then refuse unless it is private."""
    api = _api()
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo, repo_type=repo_type)
    if not getattr(info, "private", False):
        raise RuntimeError(f"{repo} is PUBLIC. Refusing to store data or weights there.")


def upload_file(local_path: str, path_in_repo: str, repo: str, repo_type: str,
                message: str = "") -> None:
    _api().upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo,
                       repo_id=repo, repo_type=repo_type,
                       commit_message=message or f"add {path_in_repo}")


def download_patterns(repo: str, repo_type: str, local_dir: str,
                      patterns: Optional[List[str]] = None) -> None:
    """Mirror the matching files of a repo into local_dir (skips existing files)."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type=repo_type, local_dir=local_dir,
                      allow_patterns=patterns, token=os.environ.get("HF_TOKEN"))


def list_files(repo: str, repo_type: str) -> List[str]:
    try:
        return _api().list_repo_files(repo, repo_type=repo_type)
    except Exception:
        return []  # repo does not exist yet


def prune_checkpoints(repo: str, keep: int = CKPT_KEEP_ON_HUB) -> List[str]:
    """Delete all but the newest `keep` checkpoint files on the Hub."""
    api = _api()
    files = sorted(f for f in list_files(repo, CKPT_REPO_TYPE)
                   if f.startswith("ckpt/ckpt_") and f.endswith(".pt"))
    old = files[:-keep] if keep > 0 else files
    for f in old:
        api.delete_file(path_in_repo=f, repo_id=repo, repo_type=CKPT_REPO_TYPE,
                        commit_message=f"prune {f}")
    return old


def free_deleted_checkpoints(repo: str) -> int:
    """Permanently delete checkpoint copies that are only in the repo's history.

    `delete_file` removes a file from the current version, but the Hub keeps it in the
    history, and history counts against private storage. Checkpoints are 1.5 GB each,
    so pruning alone filled the storage. Files still in the current version are kept,
    matched by content hash. Returns the number of bytes freed.
    """
    api = _api()
    current = {f.lfs.sha256 for f in api.list_repo_tree(repo, repo_type=CKPT_REPO_TYPE, recursive=True)
               if getattr(f, "lfs", None) is not None}
    stale = [f for f in api.list_lfs_files(repo, repo_type=CKPT_REPO_TYPE)
             if f.filename.startswith("ckpt/") and f.file_oid not in current]
    if stale:
        api.permanently_delete_lfs_files(repo, stale, repo_type=CKPT_REPO_TYPE)
    return sum(f.size for f in stale)


def latest_checkpoint_on_hub(repo: str) -> Optional[str]:
    files = sorted(f for f in list_files(repo, CKPT_REPO_TYPE)
                   if f.startswith("ckpt/ckpt_") and f.endswith(".pt"))
    return files[-1] if files else None


def download_file(repo: str, repo_type: str, path_in_repo: str, local_dir: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, repo_type=repo_type, filename=path_in_repo,
                           local_dir=local_dir, token=os.environ.get("HF_TOKEN"))

