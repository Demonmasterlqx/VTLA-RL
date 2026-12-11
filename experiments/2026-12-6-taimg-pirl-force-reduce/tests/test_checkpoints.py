"""Exercise retention and publication with temporary artifacts, without models."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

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
    def test_extension_requires_original_identity_and_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "train" / checkpoints.EXPERIMENT / "checkpoints"
            path = point(directory, 2200)
            identity = {"run_id": "original-run"}
            with patch.object(run, "OUT", root), patch.object(run, "audit_checkpoint"):
                with self.assertRaisesRegex(ValueError, "original.*identity.json"):
                    run.resume_state(True)
                write_json(root / "_launcher/identity.json", identity)
                self.assertEqual(run.resume_state(True), (identity, 2200))
                later = point(directory, 2310)
                self.assertEqual(run.resume_state(True), (identity, 2310))
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    run.resume_state(False)
                for checkpoint in (path, later):
                    write_json(checkpoint / "export_only.json", {"complete": True})
                with self.assertRaisesRegex(ValueError, "full checkpoint"):
                    run.resume_state(True)

    def test_extension_preserves_run_and_waits_for_new_terminal_upload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Record/experiments").mkdir(parents=True)
            identity = {
                "run_id": "original-run",
                "repo_id": "test/repo",
                "workspace": "test",
                "started_at": "2026-12-07T00:00:00+00:00",
            }
            write_json(root / "_launcher/identity.json", identity)
            write_json(root / "validation/completed.json", {"step": 2200})
            write_json(root / "validation/cloud.json", {"matched_steps": 2200})
            write_json(root / "uploads/2200.json", {"step": 2200})
            directory = root / "train" / checkpoints.EXPERIMENT / "checkpoints"
            point(directory, 2200)
            maintainer = Mock()
            maintainer.poll.return_value = None
            training = Mock(returncode=0)
            training.poll.return_value = 0

            def start(command, **kwargs):
                if "maintain" in command:
                    return maintainer
                self.assertIn("stage2_6200", command)
                self.assertIn(
                    f"runner.resume_dir={directory}/global_step_2200", command
                )
                self.assertIn("runner.logger.log_start_step=2200", command)
                self.assertEqual(os.environ["SWANLAB_RUN_ID"], "original-run")
                self.assertEqual(os.environ["SWANLAB_RESUME"], "must")
                point(directory, 6200)
                return training

            with (
                patch.object(run, "OUT", root),
                patch.object(run, "ROOT", root),
                patch.object(run, "audit_checkpoint"),
                patch.object(run, "logging_progress", return_value=6199),
                patch.object(run, "cloud_audit", return_value="test-url") as audit,
                patch.object(run, "stop"),
                patch.object(run.subprocess, "Popen", side_effect=start) as processes,
                patch.object(run.subprocess, "run"),
                patch.object(
                    run.time,
                    "sleep",
                    side_effect=lambda _: write_json(
                        root / "uploads/6200.json", {"step": 6200}
                    ),
                ) as wait,
                patch("huggingface_hub.HfApi"),
                patch("swanlab.Api") as swanlab_api,
                patch.object(sys, "argv", ["run.py", "--extend-to-6200"]),
                patch.dict(
                    os.environ,
                    HF_REPO_ID="test/repo",
                    HF_TOKEN="test",
                    SWANLAB_WORKSPACE="test",
                ),
            ):
                swanlab_api.return_value.run.return_value.name = run.EXPERIMENT
                run.main()
                self.assertEqual(processes.call_count, 2)
                wait.assert_called_once_with(15)
                swanlab_api.return_value.run.assert_called_once_with(
                    "test/VTLA-RL/original-run"
                )
                audit.assert_called_once_with("original-run", 6200)
            self.assertEqual(read_json(root / "_launcher/identity.json"), identity)
            self.assertEqual(
                read_json(root / "validation/completed-2200.json")["step"], 2200
            )
            self.assertEqual(
                read_json(root / "validation/cloud-2200.json")["matched_steps"], 2200
            )
            self.assertEqual(
                read_json(root / "validation/completed.json")["step"], 6200
            )

    def test_extension_exports_intermediate_and_final_bundles(self):
        for step, final in ((2300, False), (6200, True)):
            with self.subTest(step=step), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                checkpoint = point(root / "checkpoints", step)
                write_json(
                    checkpoint / "checkpoint.json", {"metadata": {"is_final": final}}
                )
                with (
                    patch.object(checkpoints, "OUT", root),
                    patch.object(checkpoints, "bundle_inventory", return_value={}),
                    patch.object(checkpoints.subprocess, "run") as execute,
                ):
                    checkpoints.export_bundle(checkpoint)
                export_command = execute.call_args_list[0].args[0]
                self.assertEqual("--allow_non_final" in export_command, not final)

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
