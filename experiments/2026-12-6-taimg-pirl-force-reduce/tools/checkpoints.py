"""Maintain committed checkpoints; publish only validated inference bundles."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from common import (
    EXPERIMENT,
    OUT,
    ROOT,
    STAGES,
    TOOLS,
    digest,
    read_json,
    require,
    write_json,
)

SIDECAR = "actor/model_state_dict/trainable_weights.pt"
KEEP = {
    SIDECAR,
    "train_config.yaml",
    "checkpoint.json",
    "multi_task_state.json",
    "export_only.json",
}


def committed(directory):
    points = []
    for path in Path(directory).glob("global_step_*"):
        match = re.fullmatch(r"global_step_([1-9][0-9]*)", path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        step = int(match[1])
        if step % 10 or not (path / "multi_task_state.json").is_file():
            continue
        marker = read_json(path / "multi_task_state.json")
        require(marker["step"] == step, f"Checkpoint completion marker differs: {path}")
        require(marker["names"] == ["vitasoy", "coca_cola"], f"Task mismatch: {path}")
        points.append((step, path))
    return sorted(points)


def audit_checkpoint(path):
    import torch
    from torch.distributed.checkpoint import FileSystemReader

    step = int(path.name.removeprefix("global_step_"))
    require(
        not (path / "export_only.json").exists(),
        f"Export-only point cannot resume: {path}",
    )
    metadata = FileSystemReader(path / "actor/dcp_checkpoint").read_metadata()
    keys = list(metadata.state_dict_metadata)
    for component in ("model", "optimizers", "lr_schedulers", "rng"):
        require(
            any(component in key.split(".") for key in keys),
            f"DCP missing {component}: {path}",
        )
    for storage in metadata.storage_data.values():
        shard = path / "actor/dcp_checkpoint" / storage.relative_path
        require(
            shard.stat().st_size >= storage.offset + storage.length,
            f"Truncated DCP shard: {shard}",
        )
    for entry in path.rglob("*"):
        require(not entry.is_symlink(), f"Checkpoint contains symlink: {entry}")
    weights = torch.load(path / SIDECAR, map_location="cpu", weights_only=True)
    meta = weights["metadata"]
    require(
        meta["global_step"] == step and meta["world_size"] == 8,
        f"Wrong checkpoint step/world: {path}",
    )
    require(
        meta["discrete_state_input"] is False
        and meta["gradient_checkpointing"] is True,
        f"Wrong model contract: {path}",
    )
    require(
        all(torch.isfinite(value).all() for value in weights["model"].values()),
        f"Nonfinite weights: {path}",
    )
    if not (path / "train_config.yaml").exists():
        stage = next(name for name, target in STAGES if step <= target)
        shutil.copy2(
            OUT / "config" / f"{stage}.yaml",
            path / "train_config.yaml",
        )
    write_json(
        path / "checkpoint.json",
        {
            "step": step,
            "metadata": meta,
            "sidecar_sha256": digest(path / SIDECAR),
            "config_sha256": digest(path / "train_config.yaml"),
        },
    )


def retention_plan(points, published):
    full = {step for step, path in points if not (path / "export_only.json").exists()}
    hundreds = sorted(step for step in full if step % 100 == 0)[-2:]
    others = sorted(step for step in full if step % 100 != 0)[-2:]
    keep = set(hundreds + others)
    actions = []
    for step, path in points:
        compacting = path / "export_only.json"
        unfinished = compacting.exists() and not read_json(compacting)["complete"]
        if (step in full and step not in keep or unfinished) and (
            step % 100 != 0 or step in published
        ):
            actions.append((step, path, "compact" if step % 100 == 0 else "delete"))
    return actions


def prune(points, published):
    for step, path, action in retention_plan(points, published):
        require((path / "checkpoint.json").is_file(), f"Unaudited point: {path}")
        if action == "delete":
            shutil.rmtree(path)
        else:
            receipt = read_json(path / "checkpoint.json")
            require(
                digest(path / SIDECAR) == receipt["sidecar_sha256"],
                f"Changed export sidecar: {path}",
            )
            require(
                digest(path / "train_config.yaml") == receipt["config_sha256"],
                f"Changed export config: {path}",
            )
            # Mark before removal so an interrupted compaction cannot be resumed.
            write_json(
                path / "export_only.json",
                {"step": step, "resumable": False, "complete": False},
            )
            for entry in sorted(
                path.rglob("*"), key=lambda p: len(p.parts), reverse=True
            ):
                if entry.is_file() and entry.relative_to(path).as_posix() not in KEEP:
                    entry.unlink()
                elif entry.is_dir() and not any(entry.iterdir()):
                    entry.rmdir()
            write_json(
                path / "export_only.json",
                {"step": step, "resumable": False, "complete": True},
            )
        print(f"RETENTION {action} step={step}", flush=True)


def bundle_inventory(bundle):
    expected = read_json(bundle / "checksums.json")
    files = {
        p.relative_to(bundle).as_posix(): p for p in bundle.rglob("*") if p.is_file()
    }
    require(
        set(files) == set(expected) | {"checksums.json"},
        "Bundle file list differs from checksums",
    )
    inventory = {}
    for name, path in files.items():
        require(not path.is_symlink(), f"Bundle symlink: {path}")
        sha = digest(path)
        require(
            name == "checksums.json" or sha == expected[name],
            f"Bundle checksum mismatch: {name}",
        )
        data = path.read_bytes()
        inventory[name] = {
            "size": len(data),
            "sha256": sha,
            "git_blob": hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\0" + data
            ).hexdigest(),
        }
    return inventory


def export_bundle(path):
    step = int(path.name.removeprefix("global_step_"))
    bundle = OUT / "bundles" / path.name
    receipt_path = OUT / "validation" / f"bundle-{step}.json"
    if receipt_path.exists():
        require(
            bundle_inventory(bundle) == read_json(receipt_path)["files"],
            "Validated bundle changed",
        )
        return bundle
    merged = OUT / "exports" / path.name
    if not bundle.exists():
        command = [
            sys.executable,
            "-m",
            "rlinf.utils.ckpt_convertor.export_openpi_lora_for_t2vla",
            "--train_config_path",
            str(path / "train_config.yaml"),
            "--ckpt_path",
            str(path / SIDECAR),
            "--output_dir",
            str(merged),
            "--bundle_dir",
            str(bundle),
            "--no_save_adapter",
        ]
        if not read_json(path / "checkpoint.json")["metadata"]["is_final"]:
            command.append("--allow_non_final")
        subprocess.run(command, cwd=ROOT / "RLinf", check=True)
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=str(ROOT / "T2-VLA/src"))
    subprocess.run(
        [
            str(ROOT / "T2-VLA/.venv/bin/python"),
            str(TOOLS / "audit_bundle.py"),
            str(bundle),
        ],
        env=env,
        check=True,
    )
    files = bundle_inventory(bundle)
    write_json(
        receipt_path,
        {
            "step": step,
            "boundary": "T2-VLA CPU strict bundle load and hashes",
            "files": files,
        },
    )
    # The bundle and compact sidecar can recreate merged weights.
    if merged.exists():
        shutil.rmtree(merged)
    return bundle


def upload_bundle(bundle, repo_id):
    from huggingface_hub import HfApi

    step = int(bundle.name.removeprefix("global_step_"))
    files = bundle_inventory(bundle)
    require(
        files == read_json(OUT / "validation" / f"bundle-{step}.json")["files"],
        "Bundle has not passed the T2-VLA consumer audit",
    )
    receipt_path = OUT / "uploads" / f"{step}.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        require(
            receipt["repo_id"] == repo_id and receipt["files"] == files,
            "Uploaded bundle or destination changed",
        )
        return
    api = HfApi(token=os.environ["HF_TOKEN"])
    # The destination must already exist; the launcher verifies access before training.
    prefix = f"bundles/{bundle.name}"
    result = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bundle),
        path_in_repo=prefix,
        commit_message=f"Exported TacImage PiRL bundle step {step}",
    )
    remote = {
        item.path[len(prefix) + 1 :]: item
        for item in api.list_repo_tree(
            repo_id,
            repo_type="model",
            path_in_repo=prefix,
            revision=result.oid,
            recursive=True,
        )
        if hasattr(item, "size")
    }
    require(set(remote) == set(files), "HF bundle file list mismatch")
    for name, local in files.items():
        item = remote[name]
        require(item.size == local["size"], f"HF size mismatch: {name}")
        actual = item.lfs.sha256 if item.lfs else item.blob_id
        require(
            actual == local["sha256" if item.lfs else "git_blob"],
            f"HF hash mismatch: {name}",
        )
    write_json(
        receipt_path,
        {
            "repo_id": repo_id,
            "revision": result.oid,
            "step": step,
            "files": files,
            "url": f"https://huggingface.co/{repo_id}/tree/{result.oid}/{prefix}",
        },
    )
    print(f"UPLOAD_VERIFIED {repo_id} step={step} revision={result.oid}", flush=True)


def audited_points():
    points = committed(OUT / "train" / EXPERIMENT / "checkpoints")
    for _, path in points:
        if not (path / "checkpoint.json").exists():
            audit_checkpoint(path)
    return points


def maintain_once(repo_id):
    points = audited_points()
    # Prune non-milestones before a potentially slow export/upload.
    published = set()
    for receipt in (OUT / "uploads").glob("*.json"):
        require(
            read_json(receipt)["repo_id"] == repo_id,
            "Existing upload belongs to another HF repository",
        )
        published.add(int(receipt.stem))
    prune(points, published)
    for step, path in points:
        if step % 100 or step in published:
            continue
        bundle = export_bundle(path)
        for attempt in range(3):
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__)),
                    "upload",
                    str(bundle),
                    "--repo",
                    repo_id,
                ]
            )
            if result.returncode == 0:
                break
            if attempt == 2:
                raise RuntimeError(
                    f"Bundle upload failed after three attempts: {bundle}"
                )
            time.sleep(10 * (attempt + 1))
        published.add(step)
    prune(audited_points(), published)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["maintain", "once", "upload"])
    parser.add_argument("bundle", nargs="?", type=Path)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    if args.action == "upload":
        upload_bundle(args.bundle, args.repo)
    else:
        while True:
            maintain_once(args.repo)
            if args.action == "once":
                break
            time.sleep(15)


if __name__ == "__main__":
    main()
