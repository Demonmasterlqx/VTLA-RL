"""Build and check the 0.11.2 source overlay on the 0.11.0 version tag."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from common import (
    BASE_IMAGE,
    EXPERIMENT,
    IMAGE,
    IMAGE_VERSION,
    OUT,
    ROOT,
    digest,
    read_json,
    require,
    write_json,
)

SCOPE = {
    "RLinf": ("rlinf/", "examples/", "tests/", "toolkits/"),
    "T2-VLA": ("src/", "scripts/", "packages/openpi-client/src/"),
    "Tabero_X": (
        "source/tac_manip/",
        "benchmarks/openpi/",
        "benchmarks/datasets/realworld/config/",
    ),
    ".": ("docker/env_setup/", f"experiments/{EXPERIMENT}/"),
}
SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".md", ".txt"}


def source_paths():
    for repo, prefixes in SCOPE.items():
        names = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(ROOT / repo),
                    "ls-files",
                    "-co",
                    "--exclude-standard",
                    "-z",
                ]
            )
            .decode()
            .split("\0")
        )
        for name in sorted(set(names)):
            source = ROOT / repo / name
            if (
                name.startswith(prefixes)
                and (source.suffix in SUFFIXES or source.name == "Dockerfile")
                and source.is_file()
                and not source.is_symlink()
                and not source.name.startswith(".env")
            ):
                yield source


def prepare():
    base_version = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            BASE_IMAGE,
            "--format",
            '{{index .Config.Labels "org.opencontainers.image.version"}}',
        ],
        text=True,
    ).strip()
    require(
        base_version == "0.11.0", f"Expected base version 0.11.0, got {base_version}"
    )
    context = OUT / "image/context"
    workspace = context / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    manifest = {}
    for source in source_paths():
        relative = source.relative_to(ROOT)
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest[str(relative)] = digest(target)
    # The base inventory is recorded with the original 0.11.0 release.
    base_manifest = read_json(
        ROOT / "results/docker-0.11.0-20261124/source-manifest.json"
    )
    removed = []
    for item in base_manifest["files"]:
        name = item["path"]
        for repo, prefixes in SCOPE.items():
            prefixes = (
                prefixes if repo == "." else tuple(f"{repo}/{p}" for p in prefixes)
            )
            if (
                name.startswith(prefixes)
                and Path(name).suffix in SUFFIXES
                and not (ROOT / name).exists()
            ):
                removed.append(name)
                break
    revisions = {
        repo: {
            "head": subprocess.check_output(
                ["git", "-C", str(ROOT / repo), "rev-parse", "HEAD"], text=True
            ).strip(),
            "status": subprocess.check_output(
                ["git", "-C", str(ROOT / repo), "status", "--short"], text=True
            ),
        }
        for repo in (".", "RLinf", "T2-VLA", "Tabero_X", "IsaacLab")
    }
    for directory in (context, OUT / "image"):
        write_json(directory / "source_manifest.json", manifest)
        write_json(directory / "source_revisions.json", revisions)
        write_json(directory / "removed_sources.json", removed)
    shutil.copy2(ROOT / f"experiments/{EXPERIMENT}/Dockerfile", context / "Dockerfile")
    print(
        json.dumps(
            {"source_files": len(manifest), "removed": removed, "context": str(context)}
        )
    )
    return context


def build(context):
    subprocess.run(
        [
            "docker",
            "build",
            "--pull=false",
            "--network=none",
            "-t",
            IMAGE,
            str(context),
        ],
        check=True,
    )
    version = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            IMAGE,
            "--format",
            '{{index .Config.Labels "org.vtla.version"}}',
        ],
        text=True,
    ).strip()
    require(version == IMAGE_VERSION, f"Expected image {IMAGE_VERSION}, got {version}")
    validation = OUT / "image/validation" / version
    validation.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "TACIMG_RUN_DIR=/tmp/tacimg-validation",
            "-e",
            "OMP_NUM_THREADS=1",
            "-v",
            f"{validation}:/tmp/tacimg-validation",
            "--entrypoint",
            "bash",
            IMAGE,
            "-lc",
            f'source /root/VTLA-RL/docker/env_setup/rlinf.sh; export PYTHONPATH="$ROOT/T2-VLA/src:$ROOT/Tabero_X:$PYTHONPATH"; exec python "$ROOT/experiments/{EXPERIMENT}/tools/preflight.py" --image-only --extend-to-6200',
        ],
        check=True,
    )
    write_json(
        OUT / "image/release-validation.json",
        {
            "image": IMAGE,
            "image_version": version,
            "base_image": BASE_IMAGE,
            "config_import_validation": read_json(
                validation / "validation/preflight.json"
            ),
            "training_restore_inference_verified": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    context = prepare()
    if args.build:
        build(context)


if __name__ == "__main__":
    main()
