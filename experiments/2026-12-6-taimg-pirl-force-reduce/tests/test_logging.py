"""Check supervision against real TensorBoard event files, without training."""

from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run
from common import read_json, write_json


def write_events(root, metrics):
    writer = EventFileWriter(str(root / "train/tensorboard"))
    for key, points in metrics.items():
        for step, value in points.items():
            writer.add_event(
                Event(
                    wall_time=time.time(),
                    step=step,
                    summary=Summary(value=[Summary.Value(tag=key, simple_value=value)]),
                )
            )
    writer.close()


class LoggingTest(unittest.TestCase):
    def test_pure_ppo_progress_and_stage_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_events(root, {"train/actor/total_loss": {0: 0.5, 1: 0.25}})
            with patch.object(run, "OUT", root):
                self.assertEqual(run.logging_progress(), 1)
                self.assertEqual(run.logging_progress(2), 1)
                with self.assertRaisesRegex(ValueError, "expected 2"):
                    run.logging_progress(3)

    def test_nonfinite_loss_stops_supervisor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_events(root, {"train/actor/total_loss": {0: float("nan")}})
            with patch.object(run, "OUT", root):
                with self.assertRaisesRegex(ValueError, "Nonfinite metric"):
                    run.logging_progress()

    def test_cloud_audit_matches_pure_ppo_logs_and_rejects_missing_step(self):
        for target in (2200, 6200):
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                metrics = {
                    key: dict.fromkeys(range(target), value)
                    for key, value in (
                        ("train/actor/total_loss", 0.25),
                        ("train/multi_task/vitasoy/valid_samples", 64.0),
                        ("train/multi_task/coca_cola/valid_samples", 64.0),
                    )
                }
                write_events(root, metrics)
                write_json(root / "_launcher/identity.json", {"workspace": "test"})
                cloud_run = Mock(url="https://example.test/run")
                cloud_run.name = run.EXPERIMENT

                def cloud_metrics(keys, range_query, metrics=metrics):
                    return {
                        "list": [
                            {
                                "key": key,
                                "metrics": [
                                    {"step": step, "value": value}
                                    for step, value in metrics.get(key, {}).items()
                                    if range_query["start"]
                                    <= step
                                    <= range_query["end"]
                                ],
                            }
                            for key in keys
                        ]
                    }

                cloud_run.metrics.side_effect = cloud_metrics
                with patch.object(run, "OUT", root), patch("swanlab.Api") as api:
                    api.return_value.run.return_value = cloud_run
                    self.assertEqual(run.cloud_audit("test-run", target), cloud_run.url)
                    self.assertEqual(
                        read_json(root / "validation/cloud.json")["matched_steps"],
                        target,
                    )
                    del metrics["train/actor/total_loss"][target - 1]
                    with self.assertRaisesRegex(ValueError, "Missing log steps"):
                        run.cloud_audit("test-run", target)


if __name__ == "__main__":
    unittest.main()
