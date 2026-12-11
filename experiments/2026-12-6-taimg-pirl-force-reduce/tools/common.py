"""Paths and artifact utilities shared by this experiment's tools."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "2026-12-6-taimg-pirl-force-reduce"
TOOLS = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TACIMG_RUN_DIR", ROOT / "results" / EXPERIMENT))
BASE = (
    ROOT
    / "models/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823/step_30000"
)
NORM = "pi05_horizon50_tacimg_task820_firm_mixed"
BASE_HASH = "6e549631ace7d4ddad23ffefbb0e6b7d1b8ee41ba43beecf93a22b4be9f9fe0c"
NORM_HASH = "07f6f6f0a860bb6297961027cbb409732fdefba0e7e4fa6a92482daf576687b8"
BASE_IMAGE = "ccr.ccs.tencentyun.com/vtla/vtla:0.11.0"
IMAGE_VERSION = "0.11.2"
IMAGE = f"ccr.ccs.tencentyun.com/vtla/vtla:{IMAGE_VERSION}"
STAGES = (("stage1", 200), ("stage2", 2200), ("stage2_6200", 6200))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)
