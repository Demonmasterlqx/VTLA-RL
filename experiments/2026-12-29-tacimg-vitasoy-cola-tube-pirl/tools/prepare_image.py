"""Prepare, build, and publish the experiment's narrow Docker source overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "2026-12-29-tacimg-vitasoy-cola-tube-pirl"
BASE_IMAGE = "ccr.ccs.tencentyun.com/vtla/vtla:0.12.0"
IMAGE = "ccr.ccs.tencentyun.com/vtla/vtla:0.12.1"
BASE_VERSION = "0.12.0"
IMAGE_VERSION = "0.12.1"
OUT = ROOT / "results" / EXPERIMENT
CONTEXT = OUT / "image" / "context"

OVERLAY_TREES = (
    Path("RLinf/examples/embodiment/config") / EXPERIMENT,
    Path(
        "Tabero_X/benchmarks/datasets/realworld/config/"
        "gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm"
    ),
    Path(
        "Tabero_X/benchmarks/datasets/realworld/config/"
        "gentle_grasp_0.5_griper_pos_random_delta_adaptive_mass_test_+-1cm"
    ),
    Path("experiments") / EXPERIMENT,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def image_label(image: str, label: str) -> str:
    return subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            image,
            "--format",
            f'{{{{index .Config.Labels "{label}"}}}}',
        ],
        text=True,
    ).strip()


def git_revision(repo: str) -> dict[str, str]:
    head = subprocess.check_output(
        ["git", "-C", str(ROOT / repo), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(ROOT / repo), "status", "--short"], text=True
    )
    return {"head": head, "status": status}


def source_files() -> list[Path]:
    result: list[Path] = []
    for relative_tree in OVERLAY_TREES:
        source_tree = ROOT / relative_tree
        require(source_tree.exists(), f"Missing overlay tree: {source_tree}")
        for source in sorted(source_tree.rglob("*")):
            if not source.is_file() or source.is_symlink():
                continue
            if any(part in {".git", ".venv", "__pycache__"} for part in source.parts):
                continue
            if source.name.startswith(".env"):
                continue
            result.append(source)
    return sorted(set(result))


def prepare() -> Path:
    base_version = image_label(BASE_IMAGE, "org.vtla.version")
    require(
        base_version == BASE_VERSION,
        f"Expected base image label {BASE_VERSION}, got {base_version!r}",
    )
    if CONTEXT.exists():
        shutil.rmtree(CONTEXT)
    workspace = CONTEXT / "workspace"
    workspace.mkdir(parents=True)
    files: list[dict[str, str]] = []
    for source in source_files():
        relative = source.relative_to(ROOT)
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append({"path": relative.as_posix(), "sha256": sha256(target)})

    dockerfile = workspace / f"experiments/{EXPERIMENT}/Dockerfile"
    require(dockerfile.is_file(), f"Missing experiment Dockerfile: {dockerfile}")
    shutil.copy2(dockerfile, CONTEXT / "Dockerfile")

    manifest = {
        "experiment": EXPERIMENT,
        "base_image": BASE_IMAGE,
        "base_config_id": subprocess.check_output(
            ["docker", "image", "inspect", BASE_IMAGE, "--format", "{{.Id}}"],
            text=True,
        ).strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repositories": {
            repo: git_revision(repo) for repo in (".", "RLinf", "Tabero_X")
        },
        "removed_from_base": [
            "Tabero_X/benchmarks/datasets/realworld/config/"
            "gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm/stage3"
        ],
        "files": files,
    }
    (CONTEXT / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "image").mkdir(parents=True, exist_ok=True)
    (OUT / "image/source_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"context": str(CONTEXT), "source_files": len(files)}))
    return CONTEXT


def build(context: Path) -> None:
    run(
        [
            "docker",
            "build",
            "--pull=false",
            "--network=none",
            "-t",
            IMAGE,
            str(context),
        ]
    )
    version = image_label(IMAGE, "org.vtla.version")
    require(version == IMAGE_VERSION, f"Expected image version {IMAGE_VERSION}, got {version}")
    base = image_label(IMAGE, "org.vtla.base")
    require(base == BASE_VERSION, f"Expected image base {BASE_VERSION}, got {base}")
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    (OUT / "image/image-id").write_text(image_id + "\n")
    validation = OUT / "image/validation"
    validation.mkdir(parents=True, exist_ok=True)
    run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--entrypoint",
            "bash",
            IMAGE,
            "-lc",
            (
                "set -euo pipefail; "
                "source /root/VTLA-RL/docker/env_setup/rlinf.sh; "
                "export PYTHONPATH=/root/VTLA-RL/T2-VLA/src:/root/VTLA-RL/Tabero_X:$PYTHONPATH; "
                "cd /root/VTLA-RL/RLinf; "
                "/root/VTLA-RL/RLinf/.venv/bin/python - <<'PY'\n"
                "from omegaconf import OmegaConf\n"
                "for name in ('stage1', 'stage2'):\n"
                "    path = '/root/VTLA-RL/RLinf/examples/embodiment/config/"
                f"{EXPERIMENT}/' + name + '.yaml'\n"
                "    cfg = OmegaConf.load(path)\n"
                "    assert cfg.runner.max_steps in (200, 400)\n"
                "print('CONFIG_IMPORT_OK')\n"
                "PY"
            ),
        ],
        stdout=(validation / "config-import.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    metadata = {
        "image": IMAGE,
        "image_id": image_id,
        "base_image": BASE_IMAGE,
        "base_config_id": image_label(IMAGE, "org.opencontainers.image.base.digest"),
        "version": version,
        "config_import_validation": str(validation / "config-import.log"),
        "training_started": False,
    }
    (OUT / "image/build-validation.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


def push() -> None:
    version = image_label(IMAGE, "org.vtla.version")
    require(version == IMAGE_VERSION, f"Expected image version {IMAGE_VERSION}, got {version}")
    run(["docker", "push", IMAGE])
    inspect = subprocess.check_output(
        ["docker", "buildx", "imagetools", "inspect", IMAGE], text=True
    )
    remote_digest = next(
        (
            line.split(": ", 1)[1].strip()
            for line in inspect.splitlines()
            if line.startswith("Digest: ")
        ),
        None,
    )
    require(remote_digest, "Registry did not return a remote image digest")
    (OUT / "image/remote-inspect.txt").write_text(inspect)
    (OUT / "image/push-validation.json").write_text(
        json.dumps(
            {
                "image": IMAGE,
                "local_image_id": subprocess.check_output(
                    ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"],
                    text=True,
                ).strip(),
                "remote_digest": remote_digest,
                "published_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"PUBLISHED {IMAGE} {remote_digest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    require(args.build or args.push, "Use --build and/or --push")
    context = prepare() if args.build else CONTEXT
    if args.build:
        build(context)
    if args.push:
        push()


if __name__ == "__main__":
    main()
