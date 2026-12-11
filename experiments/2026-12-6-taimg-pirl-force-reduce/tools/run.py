"""Run or extend training with one logging identity and a supervised artifact worker."""

import argparse
from datetime import datetime, timezone
import math
import os
import secrets
import signal
import subprocess
import sys
import time

from checkpoints import audit_checkpoint, committed
from common import EXPERIMENT, OUT, ROOT, STAGES, TOOLS, read_json, require, write_json

LOSS_METRIC = "train/actor/total_loss"


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def logging_progress(target=None):
    directory = OUT / "train/tensorboard"
    if not directory.is_dir():
        require(target is None, "Missing final TensorBoard logs")
        return None
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    latest = None
    for key in events.Tags().get("scalars", []):
        if not key.startswith("train/"):
            continue
        points = events.Scalars(key)
        require(all(math.isfinite(p.value) for p in points), f"Nonfinite metric: {key}")
        if key == LOSS_METRIC and points:
            latest = max(p.step for p in points)
    if target is not None:
        require(
            latest == target - 1, f"TensorBoard ends at {latest}, expected {target - 1}"
        )
    return latest


def cloud_audit(run_id, target):
    import swanlab
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    workspace = read_json(OUT / "_launcher/identity.json")["workspace"]
    run = swanlab.Api().run(f"{workspace}/VTLA-RL/{run_id}")
    require(run.name == EXPERIMENT, "SwanLab run name changed")
    keys = [
        LOSS_METRIC,
        "train/multi_task/vitasoy/valid_samples",
        "train/multi_task/coca_cola/valid_samples",
    ]
    events = EventAccumulator(
        str(OUT / "train/tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    cloud = {key: {} for key in keys}
    for start in range(0, target, 100):
        result = run.metrics(keys=keys, range_query={"start": start, "end": start + 99})
        for item in result["list"]:
            cloud[item["key"]].update({p["step"]: p["value"] for p in item["metrics"]})
    for key in keys:
        local = {p.step: p.value for p in events.Scalars(key)}
        require(
            set(local) == set(cloud[key]) == set(range(target)),
            f"Missing log steps: {key}",
        )
        require(
            all(
                math.isclose(local[s], cloud[key][s], rel_tol=1e-6, abs_tol=1e-9)
                for s in local
            ),
            f"SwanLab/TensorBoard values differ: {key}",
        )
    write_json(
        OUT / "validation/cloud.json",
        {"run_id": run_id, "url": run.url, "matched_steps": target},
    )
    return run.url


def resume_state(extend_to_6200):
    checkpoint_dir = OUT / "train" / EXPERIMENT / "checkpoints"
    points = committed(checkpoint_dir)
    latest = max(
        (s for s, p in points if not (p / "export_only.json").exists()), default=0
    )
    terminal = 6200 if extend_to_6200 else 2200
    require(latest <= terminal, "Run already exceeds the configured terminal step")
    if extend_to_6200:
        require(
            latest >= 2200,
            "Continuation needs a full checkpoint at step2200 or later; bundles cannot resume",
        )
    identity_path = OUT / "_launcher/identity.json"
    require(
        not latest or identity_path.is_file(),
        "Missing original _launcher/identity.json; refusing to create a new SwanLab run",
    )
    identity = read_json(identity_path) if identity_path.exists() else None
    if identity is not None:
        require(identity.get("run_id"), "Original SwanLab run_id is missing")
    if latest:
        audit_checkpoint(checkpoint_dir / f"global_step_{latest}")
    return identity, latest


def main():
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-to-6200", action="store_true")
    args = parser.parse_args()
    stages = STAGES if args.extend_to_6200 else STAGES[:2]
    terminal = stages[-1][1]
    identity, latest = resume_state(args.extend_to_6200)
    repo = os.environ["HF_REPO_ID"]
    HfApi(token=os.environ["HF_TOKEN"]).repo_info(repo, repo_type="model")
    # Explicit workspace is needed for the final cloud readback; never infer a different account.
    workspace = os.environ.get("SWANLAB_WORKSPACE")
    require(workspace, "Set SWANLAB_WORKSPACE to the SwanLab user or team workspace")
    identity_path = OUT / "_launcher/identity.json"
    if identity is not None:
        require(
            identity["repo_id"] == repo and identity["workspace"] == workspace,
            "Run upload/log destination changed",
        )
    else:
        identity = {
            "run_id": secrets.token_hex(4),
            "repo_id": repo,
            "workspace": workspace,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(identity_path, identity)
    os.environ["SWANLAB_RUN_ID"] = identity["run_id"]
    if args.extend_to_6200:
        import swanlab

        remote = swanlab.Api().run(f"{workspace}/VTLA-RL/{identity['run_id']}")
        require(remote.name == EXPERIMENT, "Original SwanLab experiment differs")
    # Preserve the old terminal receipts while the extension is in progress.
    for name, field in (("completed", "step"), ("cloud", "matched_steps")):
        receipt = OUT / "validation" / f"{name}.json"
        if receipt.exists():
            old_target = read_json(receipt)[field]
            if old_target < terminal:
                receipt.replace(receipt.with_name(f"{name}-{old_target}.json"))
    record = (
        ROOT
        / "Record/experiments"
        / (
            identity["started_at"].replace(":", "-")
            + "-task820-no-adverb-pirl-force-reduce.md"
        )
    )
    if not record.exists():
        record.write_text(
            f"# {EXPERIMENT}\n\nStarted: {identity['started_at']}\n\n"
            f"Contract: experiments/{EXPERIMENT}/Readme.md\n\n"
            f"Resolved parameters: {OUT}/config/\n\n"
            f"Launch: bash experiments/{EXPERIMENT}/run_stage12.sh --run"
            f"{' --extend-to-6200' if args.extend_to_6200 else ''} (host tmux → Docker 0.11.2)\n\n"
            f"SwanLab: https://swanlab.cn/@{workspace}/VTLA-RL/runs/{identity['run_id']}\n\n"
            f"Logs: {OUT}/train/attempts/; {OUT}/train/tensorboard/\n\n"
            f"Checkpoints: {OUT}/train/{EXPERIMENT}/checkpoints/\n\nBundles: {OUT}/bundles/\n"
        )
    checkpoint_dir = OUT / "train" / EXPERIMENT / "checkpoints"
    with record.open("a") as stream:
        stream.write(
            f"\nTraining target: {latest}→{terminal}; SwanLab run_id={identity['run_id']}.\n"
        )
    attempts = OUT / "train/attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    with (OUT / "_launcher/maintenance.log").open("a", buffering=1) as maintenance_log:
        maintainer = subprocess.Popen(
            [sys.executable, str(TOOLS / "checkpoints.py"), "maintain", "--repo", repo],
            stdout=maintenance_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            for stage, target in stages:
                if latest >= target:
                    continue
                os.environ["SWANLAB_RESUME"] = "must" if latest else "allow"
                resume = (
                    str(checkpoint_dir / f"global_step_{latest}") if latest else "null"
                )
                command = [
                    sys.executable,
                    str(ROOT / "RLinf/examples/embodiment/train_embodied_agent.py"),
                    "--config-path",
                    str(OUT / "config"),
                    "--config-name",
                    stage,
                    f"runner.resume_dir={resume}",
                    f"runner.logger.log_start_step={latest}",
                ]
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                log = attempts / f"{stamp}-{stage}.log"
                print(
                    f"gradient_checkpointing=enabled; {stage} {latest}->{target}; log={log}",
                    flush=True,
                )
                with record.open("a") as stream:
                    stream.write(
                        f"\nAttempt {stamp}: {stage} {latest}→{target}; log {log}\n"
                    )
                with log.open("w", buffering=1) as stream:
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT / "RLinf",
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        previous, advanced_at = None, time.monotonic()
                        while process.poll() is None:
                            require(
                                maintainer.poll() is None,
                                "Artifact maintenance failed; inspect _launcher/maintenance.log",
                            )
                            current = logging_progress()
                            if current != previous:
                                previous, advanced_at = current, time.monotonic()
                            require(
                                time.monotonic() - advanced_at < 3600,
                                "No new training metric for one hour",
                            )
                            print(f"PROGRESS {stage} logged_step={current}", flush=True)
                            time.sleep(15)
                        require(
                            process.returncode == 0,
                            f"Training failed ({process.returncode}): {log}",
                        )
                    finally:
                        stop(process)
                        with record.open("a") as record_stream:
                            record_stream.write(
                                f"Attempt {stamp} exited with code {process.returncode}.\n"
                            )
                latest = target
                while not (
                    checkpoint_dir / f"global_step_{target}/checkpoint.json"
                ).exists():
                    require(maintainer.poll() is None, "Checkpoint audit failed")
                    time.sleep(15)
                logging_progress(target)
            # Let the artifact worker finish without interrupting an in-flight export/upload.
            while not (OUT / "uploads" / f"{terminal}.json").exists():
                require(maintainer.poll() is None, "Final bundle export/upload failed")
                time.sleep(15)
        finally:
            stop(maintainer)
    subprocess.run(
        [sys.executable, str(TOOLS / "checkpoints.py"), "once", "--repo", repo],
        check=True,
    )
    logging_progress(terminal)
    url = cloud_audit(identity["run_id"], terminal)
    finished = datetime.now(timezone.utc)
    duration = (
        finished - datetime.fromisoformat(identity["started_at"])
    ).total_seconds()
    write_json(
        OUT / "validation/completed.json",
        {
            "step": terminal,
            "finished_at": finished.isoformat(),
            "wall_seconds_including_recovery": duration,
            "swanlab": url,
        },
    )
    with record.open("a") as stream:
        stream.write(
            f"\nCompleted step{terminal}: {finished.isoformat()}; elapsed including recovery: {duration:.0f} s.\n"
            f"Final checkpoint/bundle/HF receipts and cloud-log audit: {OUT}/validation/\n"
        )


if __name__ == "__main__":
    main()
