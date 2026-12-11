"""Unit tests for oak.rl.hf_sync upload + verified-prune logic."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "hf_sync",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "src",
        "oak",
        "rl",
        "hf_sync.py",
    ),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
sync_once = _MOD.sync_once


class _FakeHfApi:
    def __init__(self, remote: set[str] | None = None, fail_upload: bool = False):
        self.remote = set(remote or set())
        self.fail_upload = fail_upload
        self.upload_calls: list[dict] = []

    def upload_folder(
        self,
        *,
        folder_path: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        ignore_patterns: list[str],
    ):
        self.upload_calls.append(
            dict(
                folder_path=folder_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                ignore_patterns=ignore_patterns,
            )
        )
        if self.fail_upload:
            raise RuntimeError("network error")
        prefix = path_in_repo.strip("/")
        for name in os.listdir(folder_path):
            if name.endswith(".tmp") or ".tmp." in name:
                continue
            self.remote.add(f"{prefix}/{name}" if prefix else name)

    def list_repo_files(self, *, repo_id: str, repo_type: str):
        return sorted(self.remote)


class TestHfSync(unittest.TestCase):
    def test_prunes_only_verified_old_ckpts_and_teams(self):
        with tempfile.TemporaryDirectory() as d:
            for it in (25, 50, 75, 100):
                open(os.path.join(d, f"ckpt{it}.pt"), "wb").close()
                open(os.path.join(d, f"teams{it}.npz"), "wb").close()
            for keep_name in (
                "log.jsonl",
                "train.log",
                "gpu.csv",
                "config.json",
                "ckpt125.pt.tmp",
            ):
                open(os.path.join(d, keep_name), "wb").close()

            api = _FakeHfApi()
            deleted = sync_once(api, "org/repo", d, "rby5c", keep=2)

            self.assertEqual(
                sorted(deleted),
                ["ckpt25.pt", "ckpt50.pt", "teams25.npz", "teams50.npz"],
            )
            remaining = sorted(os.listdir(d))
            self.assertEqual(
                remaining,
                [
                    "ckpt100.pt",
                    "ckpt125.pt.tmp",
                    "ckpt75.pt",
                    "config.json",
                    "gpu.csv",
                    "log.jsonl",
                    "teams100.npz",
                    "teams75.npz",
                    "train.log",
                ],
            )
            self.assertNotIn("rby5c/ckpt125.pt.tmp", api.remote)
            self.assertIn("rby5c/ckpt25.pt", api.remote)

    def test_never_deletes_unverified_files(self):
        with tempfile.TemporaryDirectory() as d:
            for it in (25, 50, 75):
                open(os.path.join(d, f"ckpt{it}.pt"), "wb").close()

            # Simulate remote listing missing ckpt25.pt even after upload
            class _PartialApi(_FakeHfApi):
                def upload_folder(self, **kwargs):
                    self.remote.add("rby5c/ckpt50.pt")
                    self.remote.add("rby5c/ckpt75.pt")

            api = _PartialApi()
            deleted = sync_once(api, "org/repo", d, "rby5c", keep=1)
            self.assertEqual(deleted, ["ckpt50.pt"])
            self.assertEqual(sorted(os.listdir(d)), ["ckpt25.pt", "ckpt75.pt"])

    def test_failed_upload_prunes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            for it in (25, 50, 75):
                open(os.path.join(d, f"ckpt{it}.pt"), "wb").close()
            api = _FakeHfApi(
                remote={"rby5c/ckpt25.pt", "rby5c/ckpt50.pt", "rby5c/ckpt75.pt"},
                fail_upload=True,
            )
            with self.assertRaises(RuntimeError):
                sync_once(api, "org/repo", d, "rby5c", keep=1)
            self.assertEqual(
                sorted(os.listdir(d)), ["ckpt25.pt", "ckpt50.pt", "ckpt75.pt"]
            )


if __name__ == "__main__":
    unittest.main()
