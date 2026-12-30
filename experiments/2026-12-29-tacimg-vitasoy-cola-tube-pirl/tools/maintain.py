"""Audit checkpoints, export adapters, upload milestones, and prune old points."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[3]))
EXPERIMENT = "2026-12-29-tacimg-vitasoy-cola-tube-pirl"
RUN_DIR = Path(os.environ.get("TACIMG_RUN_DIR", ROOT / "results" / EXPERIMENT))
CHECKPOINT_DIR = RUN_DIR / "train" / EXPERIMENT / "checkpoints"
CONFIG_DIR = ROOT / "RLinf/examples/embodiment/config" / EXPERIMENT
SIDECAR = Path("actor/model_state_dict/trainable_weights.pt")
EXPECTED_TASKS = {"vitasoy", "coca_cola", "tube"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"global_step_([1-9][0-9]*)", path.name)
    require(match is not None, f"Invalid checkpoint directory: {path}")
    return int(match.group(1))


def candidates() -> list[Path]:
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(
        (
            path
            for path in CHECKPOINT_DIR.glob("global_step_*")
            if path.is_dir()
            and not path.is_symlink()
            and re.fullmatch(r"global_step_[1-9][0-9]*", path.name)
        ),
        key=checkpoint_step,
    )


def is_marked_complete(path: Path) -> bool:
    marker_path = path / "multi_task_state.json"
    if not marker_path.is_file():
        return False
    marker = read_json(marker_path)
    return (
        marker.get("step") == checkpoint_step(path)
        and set(marker.get("names", ())) == EXPECTED_TASKS
    )


def audit_checkpoint(path: Path) -> dict:
    import torch
    from torch.distributed.checkpoint import FileSystemReader

    step = checkpoint_step(path)
    require(is_marked_complete(path), f"Checkpoint completion marker is invalid: {path}")
    require(
        not (path / "export_only.json").exists(),
        f"Export-only point cannot resume: {path}",
    )
    dcp = path / "actor/dcp_checkpoint"
    require(dcp.is_dir(), f"Missing DCP checkpoint: {dcp}")
    metadata = FileSystemReader(dcp).read_metadata()
    keys = list(metadata.state_dict_metadata)
    for component in ("model", "optimizers", "lr_schedulers", "rng"):
        require(
            any(component in key.split(".") for key in keys),
            f"DCP missing {component}: {path}",
        )
    for storage in metadata.storage_data.values():
        shard = dcp / storage.relative_path
        require(shard.is_file(), f"Missing DCP shard: {shard}")
        require(
            shard.stat().st_size >= storage.offset + storage.length,
            f"Truncated DCP shard: {shard}",
        )
    for entry in path.rglob("*"):
        require(not entry.is_symlink(), f"Checkpoint contains symlink: {entry}")
    sidecar = path / SIDECAR
    require(sidecar.is_file(), f"Missing trainable adapter sidecar: {path}")
    weights = torch.load(sidecar, map_location="cpu", weights_only=True)
    metadata_dict = weights.get("metadata", {})
    require(metadata_dict.get("global_step") == step, f"Sidecar step mismatch: {path}")
    require(metadata_dict.get("world_size") == 8, f"Expected world_size=8: {path}")
    require(
        metadata_dict.get("discrete_state_input") is False,
        f"Expected no-state checkpoint: {path}",
    )
    require(
        all(torch.isfinite(value).all() for value in weights["model"].values()),
        f"Nonfinite adapter weights: {path}",
    )
    receipt = {
        "step": step,
        "tasks": sorted(EXPECTED_TASKS),
        "sidecar_sha256": sha256(sidecar),
        "metadata": metadata_dict,
    }
    write_json(path / "checkpoint.json", receipt)
    return receipt


def complete_points() -> list[tuple[int, Path]]:
    points = []
    for path in candidates():
        if is_marked_complete(path):
            step = checkpoint_step(path)
            audit_checkpoint(path)
            points.append((step, path))
    return points


def adapter_inventory(bundle: Path) -> dict[str, dict]:
    adapter_root = bundle / "action_expert_lora_adapter"
    require(adapter_root.is_dir(), f"Missing action-expert adapter directory: {adapter_root}")
    result = {}
    for path in sorted(adapter_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(adapter_root).as_posix()
        require(
            "checkpoint" not in relative and Path(relative).name != "model.safetensors",
            f"Full model/checkpoint file is forbidden: {relative}",
        )
        result[relative] = {
            "size": path.stat().st_size,
            "sha256": sha256(path),
            "git_blob": git_blob_sha1(path),
        }
    require(
        any(name.endswith("adapter_model.safetensors") for name in result),
        f"No exported adapter in {bundle}",
    )
    require(
        any(name.endswith("adapter_config.json") for name in result),
        f"No adapter config in {bundle}",
    )
    return result


def export_adapter(step: int, checkpoint: Path) -> Path:
    bundle = RUN_DIR / "bundles" / f"global_step_{step}"
    manifest_path = bundle / "export_manifest.json"
    if manifest_path.is_file() and read_json(manifest_path).get("complete") is True:
        adapter_inventory(bundle)
        return bundle
    if bundle.exists():
        shutil.rmtree(bundle)
    staging = RUN_DIR / "bundles" / f".staging-global_step_{step}"
    if staging.exists():
        shutil.rmtree(staging)
    export_dir = RUN_DIR / "_exports" / f"global_step_{step}"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / ("stage1.yaml" if step <= 200 else "stage2.yaml")
    command = [
        str(ROOT / "RLinf/.venv/bin/python"),
        "-m",
        "rlinf.utils.ckpt_convertor.export_openpi_lora_for_t2vla",
        "--train_config_path",
        str(config),
        "--ckpt_path",
        str(checkpoint / SIDECAR),
        "--output_dir",
        str(export_dir),
        "--allow_non_final",
    ]
    subprocess.run(command, cwd=ROOT / "RLinf", check=True)
    adapter_dir = export_dir / "action_expert_lora_adapter"
    require(
        (adapter_dir / "adapter_config.json").is_file(),
        f"Adapter export incomplete: {adapter_dir}",
    )
    require(
        (adapter_dir / "adapter_model.safetensors").is_file(),
        f"Adapter export incomplete: {adapter_dir}",
    )
    staging.mkdir(parents=True)
    shutil.copytree(adapter_dir, staging / adapter_dir.name)
    files = adapter_inventory(staging)
    write_json(
        staging / "export_manifest.json",
        {
            "complete": True,
            "step": step,
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": sha256(checkpoint / SIDECAR),
            "files": files,
        },
    )
    staging.replace(bundle)
    shutil.rmtree(export_dir, ignore_errors=True)
    return bundle


def hf_api():
    import requests
    from huggingface_hub import HfApi, configure_http_backend

    require(os.environ.get("HF_TOKEN"), "HF_TOKEN is missing")

    class BoundedSession(requests.Session):
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", (10, 120))
            return super().request(*args, **kwargs)

    configure_http_backend(backend_factory=BoundedSession)
    return HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])


def prepare_hf() -> str:
    api = hf_api()
    owner = api.whoami()["name"]
    repo_id = f"{owner}/{EXPERIMENT}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    require(not info.private, f"Existing HF repository is private: {repo_id}")
    write_json(RUN_DIR / "_launcher/hf_repo.json", {"owner": owner, "repo_id": repo_id})
    print(f"HF_REPO_READY {repo_id}", flush=True)
    return repo_id


def upload_bundle(bundle: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    manifest = read_json(bundle / "export_manifest.json")
    require(manifest.get("complete") is True, f"Adapter export is not complete: {bundle}")
    files = adapter_inventory(bundle)
    require(files == manifest["files"], f"Adapter bundle changed after export: {bundle}")
    receipt_path = RUN_DIR / "uploads" / f"{bundle.name}.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require(
            receipt["repo_id"] == repo_id and receipt["files"] == files,
            f"Upload receipt mismatch: {receipt_path}",
        )
        return
    api = hf_api()
    owner = repo_id.split("/", 1)[0]
    require(api.whoami()["name"] == owner, "HF_TOKEN owner changed")
    prefix = f"adapters/{bundle.name}/action_expert_lora_adapter"
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bundle / "action_expert_lora_adapter"),
        path_in_repo=prefix,
        commit_message=f"Upload exported LoRA adapter at step {bundle.name.removeprefix('global_step_')}",
    )
    remote = {
        item.path[len(prefix) + 1 :]: item
        for item in api.list_repo_tree(
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=prefix,
            revision=commit.oid,
            recursive=True,
        )
        if hasattr(item, "size")
    }
    require(set(remote) == set(files), f"HF adapter file list mismatch: {bundle}")
    for name, local in files.items():
        item = remote[name]
        require(item.size == local["size"], f"HF adapter size mismatch: {name}")
        remote_hash = item.lfs.sha256 if item.lfs else item.blob_id
        expected = local["sha256"] if item.lfs else local["git_blob"]
        require(remote_hash == expected, f"HF adapter hash mismatch: {name}")
    write_json(
        receipt_path,
        {
            "repo_id": repo_id,
            "revision": commit.oid,
            "step": int(bundle.name.removeprefix("global_step_")),
            "files": files,
            "url": f"https://huggingface.co/{repo_id}/tree/{commit.oid}/{prefix}",
        },
    )
    print(f"HF_UPLOAD_VERIFIED {repo_id} {bundle.name}", flush=True)


def prune(points: list[tuple[int, Path]]) -> None:
    keep = {step for step, _ in points[-2:]}
    keep.update(step for step, _ in points if step % 100 == 0)
    for step, path in points:
        if step in keep:
            continue
        shutil.rmtree(path)
        print(f"RETENTION_DELETED {path}", flush=True)


def once(repo_id: str | None) -> int:
    points = complete_points()
    for step, checkpoint in points:
        if step % 100 == 0 and repo_id:
            bundle = export_adapter(step, checkpoint)
            upload_bundle(bundle, repo_id)
    points = complete_points()
    prune(points)
    return points[-1][0] if points else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare-hf", "latest", "once", "watch"])
    parser.add_argument("--repo")
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    if args.action == "prepare-hf":
        prepare_hf()
        return
    if args.action == "latest":
        points = complete_points()
        print(points[-1][0] if points else 0)
        return
    if args.action == "once":
        once(args.repo)
        return
    require(args.repo, "--repo is required for watch")
    while True:
        once(args.repo)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
