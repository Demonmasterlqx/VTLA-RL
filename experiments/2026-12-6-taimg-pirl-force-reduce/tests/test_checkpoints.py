"""Exercise retention and publication with temporary artifacts, without models."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import checkpoints
import run
from common import digest, read_json, write_json


def point(directory, step):
    path = directory / f"global_step_{step}"
    (path / "actor/dcp_checkpoint").mkdir(parents=True)
    (path / "actor/dcp_checkpoint/shard").write_bytes(b"optimizer-and-rng")
    sidecar = path / checkpoints.SIDECAR
    sidecar.parent.mkdir(parents=True)
    sidecar.write_bytes(b"exportable-delta")
    (path / "train_config.yaml").write_text("synthetic export dependency")
    write_json(
        path / "multi_task_state.json",
        {"step": step, "names": ["vitasoy", "coca_cola"]},
    )
    write_json(
        path / "checkpoint.json",
        {
            "step": step,
            "sidecar_sha256": digest(sidecar),
            "config_sha256": digest(path / "train_config.yaml"),
        },
    )
    return path


class CheckpointLifecycleTest(unittest.TestCase):
    def test_supervisor_waits_for_first_log_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(run, "OUT", Path(temporary)):
                self.assertIsNone(run.logging_progress())
                with self.assertRaisesRegex(ValueError, "Missing final"):
                    run.logging_progress(2200)

    def test_rolling_retention_and_interrupted_compaction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            points = {
                step: point(root, step) for step in (100, 200, 300, 400, 410, 420, 430)
            }
            incomplete = root / "global_step_440"
            incomplete.mkdir()
            (incomplete / "in-progress").write_bytes(b"writing")
            # A prior compaction was interrupted after the non-resumable marker.
            write_json(
                points[100] / "export_only.json", {"step": 100, "complete": False}
            )
            checkpoints.prune(checkpoints.committed(root), {100})
            self.assertTrue((points[100] / checkpoints.SIDECAR).is_file())
            self.assertTrue(read_json(points[100] / "export_only.json")["complete"])
            self.assertFalse((points[100] / "actor/dcp_checkpoint").exists())
            self.assertTrue(
                (points[200] / "actor/dcp_checkpoint").exists()
            )  # Upload pending.
            self.assertFalse(points[410].exists())
            self.assertTrue((incomplete / "in-progress").exists())
            checkpoints.prune(checkpoints.committed(root), {100, 200})
            self.assertFalse((points[200] / "actor/dcp_checkpoint").exists())
            for step in (300, 400, 420, 430):
                self.assertTrue((points[step] / "actor/dcp_checkpoint/shard").is_file())

    def test_export_and_upload_failures_preserve_milestone(self):
        for failure in ("export", "upload"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                directory = root / "train" / checkpoints.EXPERIMENT / "checkpoints"
                path = point(directory, 100)
                exporter = (
                    patch.object(
                        checkpoints,
                        "export_bundle",
                        side_effect=RuntimeError("export failed"),
                    )
                    if failure == "export"
                    else patch.object(
                        checkpoints, "export_bundle", return_value=root / "bundle"
                    )
                )
                with (
                    patch.object(checkpoints, "OUT", root),
                    exporter,
                    patch.object(
                        checkpoints.subprocess,
                        "run",
                        return_value=subprocess.CompletedProcess([], 1),
                    ) as upload,
                    patch.object(checkpoints.time, "sleep"),
                ):
                    with self.assertRaises(RuntimeError):
                        checkpoints.maintain_once("test/repo")
                self.assertTrue((path / "actor/dcp_checkpoint/shard").exists())
                self.assertFalse((root / "uploads/100.json").exists())
                self.assertEqual(upload.call_count, 0 if failure == "export" else 3)

    def test_bundle_checksum_and_inventory_reject_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "adapter.safetensors"
            model.write_bytes(b"finished-adapter")
            write_json(root / "checksums.json", {model.name: digest(model)})
            self.assertEqual(
                checkpoints.bundle_inventory(root)[model.name]["size"],
                len(b"finished-adapter"),
            )
            model.write_bytes(b"unfinished")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                checkpoints.bundle_inventory(root)
            model.write_bytes(b"finished-adapter")
            (root / "unexpected.pt").write_bytes(b"not-a-bundle-member")
            with self.assertRaisesRegex(ValueError, "file list"):
                checkpoints.bundle_inventory(root)


if __name__ == "__main__":
    unittest.main()
