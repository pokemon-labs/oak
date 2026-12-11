"""Periodic Hugging Face Hub uploader that prunes local checkpoints once verified on HF.

    python -m oak.rl.hf_sync opencover/ataraxos-runs /workspace/oak/runs/rby5c rby5c \
        --every 15 --keep 2

Unlike `hf upload --every`, this script:
1. Ignores `*.tmp` files so half-written checkpoints are never uploaded.
2. After each successful upload, queries the HF repo file list and deletes local
   `ckpt<N>.pt` and `teams<N>.npz` files that are confirmed on HF, always keeping
   the newest `--keep` of each on disk so `--resume` stays instant and nothing is
   deleted unless safely remote.
3. Never deletes logs/configs (`log.jsonl`, `train.log`, `gpu.csv`, `config.json`)
   and never deletes anything from the remote HF repo.
"""

from __future__ import annotations

import argparse
import os
import re
import time

_CKPT_RE = re.compile(r"^ckpt(\d+)\.pt$")
_TEAMS_RE = re.compile(r"^teams(\d+)\.npz$")


def _prune_group(
    local_dir: str,
    prefix: str,
    pattern: re.Pattern[str],
    remote_files: set[str],
    keep: int,
) -> list[str]:
    matched: list[tuple[int, str]] = []
    for name in os.listdir(local_dir):
        m = pattern.match(name)
        if m is not None:
            matched.append((int(m.group(1)), name))
    matched.sort(key=lambda x: x[0])

    protected = {name for _, name in matched[-keep:]} if keep > 0 else set()
    deleted: list[str] = []
    for _, name in matched:
        if name in protected:
            continue
        remote_path = f"{prefix}/{name}" if prefix else name
        if remote_path not in remote_files:
            continue
        path = os.path.join(local_dir, name)
        try:
            os.remove(path)
            deleted.append(name)
        except FileNotFoundError:
            pass
    return deleted


def sync_once(
    api,
    repo_id: str,
    local_dir: str,
    path_in_repo: str = "",
    *,
    repo_type: str = "model",
    keep: int = 2,
) -> list[str]:
    prefix = path_in_repo.strip("/")
    api.upload_folder(
        folder_path=local_dir,
        path_in_repo=prefix,
        repo_id=repo_id,
        repo_type=repo_type,
        ignore_patterns=["*.tmp", "*.tmp.*"],
    )
    remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
    deleted: list[str] = []
    deleted.extend(_prune_group(local_dir, prefix, _CKPT_RE, remote_files, keep))
    deleted.extend(_prune_group(local_dir, prefix, _TEAMS_RE, remote_files, keep))
    return deleted


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo_id", help="Hugging Face repo id, e.g. opencover/ataraxos-runs")
    p.add_argument("local_dir", help="Local run directory to upload and prune")
    p.add_argument(
        "path_in_repo",
        nargs="?",
        default="",
        help="Subdirectory in the HF repo (default: repo root)",
    )
    p.add_argument(
        "--repo_type",
        default="model",
        choices=["model", "dataset", "space"],
    )
    p.add_argument(
        "--every",
        type=float,
        default=15.0,
        help="Minutes between sync cycles (default: 15)",
    )
    p.add_argument(
        "--keep",
        type=int,
        default=2,
        help="Newest local ckpt*.pt and teams*.npz files to retain (default: 2)",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Run a single upload+prune pass and exit",
    )
    args = p.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    while True:
        t0 = time.time()
        try:
            deleted = sync_once(
                api,
                args.repo_id,
                args.local_dir,
                args.path_in_repo,
                repo_type=args.repo_type,
                keep=args.keep,
            )
            dt = time.time() - t0
            if deleted:
                print(
                    (
                        f"[hf_sync] synced in {dt:.1f}s, pruned {len(deleted)} local files: "
                        f"{deleted[0]}..{deleted[-1]}"
                        if len(deleted) > 1
                        else f"[hf_sync] synced in {dt:.1f}s, pruned 1 local file: {deleted[0]}"
                    ),
                    flush=True,
                )
            else:
                print(f"[hf_sync] synced in {dt:.1f}s, nothing to prune", flush=True)
        except Exception as e:
            print(f"[hf_sync] sync failed (nothing pruned): {e}", flush=True)
            if args.once:
                raise
        if args.once:
            break
        time.sleep(max(1.0, args.every * 60.0))


if __name__ == "__main__":
    main()
