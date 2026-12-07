"""Load an exported bundle through the actual T2-VLA consumer on CPU."""

from pathlib import Path
import sys

import torch
from openpi.policies.tabero_lora_bundle import load_lora_bundle_model
from openpi.training.config import get_config

from common import BASE, NORM, read_json, require

bundle = Path(sys.argv[1])
manifest = read_json(bundle / "manifest.json")
name = manifest["policy_contract"]["config_name"]
loaded = load_lora_bundle_model(
    get_config(name),
    BASE / "model.safetensors",
    bundle,
    base_config_name=name,
    norm_asset_id=NORM,
)
require(
    all(torch.isfinite(parameter).all() for parameter in loaded.model.parameters()),
    "Nonfinite bundle weights",
)
print(f"LOAD_OK: {bundle}")
