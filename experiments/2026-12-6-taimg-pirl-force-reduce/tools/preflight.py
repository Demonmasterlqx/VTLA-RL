"""Check the image version and resolve the experiment before starting workers."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from common import (
    BASE,
    BASE_HASH,
    EXPERIMENT,
    IMAGE_VERSION,
    NORM,
    NORM_HASH,
    OUT,
    ROOT,
    STAGES,
    digest,
    read_json,
    require,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--extend-to-6200", action="store_true")
    args = parser.parse_args()
    if args.extend_to_6200 and not args.image_only:
        from run import resume_state

        resume_state(True)
    version = Path("/opt/vtla/version").read_text().strip()
    require(version == IMAGE_VERSION, f"Expected image {IMAGE_VERSION}, got {version}")
    for name in read_json("/opt/vtla/removed_sources.json"):
        require(not (ROOT / name).exists(), f"Deleted source remains in image: {name}")
    patches = ROOT / "T2-VLA/src/openpi/models_pytorch/transformers_replace"
    for source in patches.rglob("*.py"):
        for repo in ("RLinf", "T2-VLA"):
            installed = (
                ROOT
                / repo
                / ".venv/lib/python3.11/site-packages/transformers"
                / source.relative_to(patches)
            )
            require(
                installed.read_bytes() == source.read_bytes(),
                f"Transformers patch differs: {installed}",
            )
    import torch
    import swanlab
    from rlinf.utils.ppo_multi_task import validate_config

    consumer_peft = subprocess.check_output(
        [
            str(ROOT / "T2-VLA/.venv/bin/python"),
            "-c",
            "import importlib.metadata; print(importlib.metadata.version('peft'))",
        ],
        text=True,
    ).strip()
    require(
        consumer_peft == importlib.metadata.version("peft"),
        "Exporter/consumer PEFT versions differ",
    )

    os.environ["ROOT"] = str(ROOT)
    os.environ["TACIMG_RUN_DIR"] = str(OUT)
    config_dir = ROOT / "RLinf/examples/embodiment/config"
    stages = {}
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        for stage, target in STAGES if args.extend_to_6200 else STAGES[:2]:
            cfg = compose(config_name=f"{EXPERIMENT}/{stage}")
            OmegaConf.resolve(cfg)
            validate_config(cfg)
            require(
                dict(cfg.cluster.component_placement)
                == {k: "0-7" for k in ("actor", "rollout", "env")},
                "Wrong GPU placement",
            )
            require(
                cfg.env.train.total_num_envs == 128
                and cfg.actor.micro_batch_size * 8
                == cfg.actor.global_batch_size
                == 384,
                "Wrong training scale",
            )
            require(
                cfg.runner.max_steps == cfg.runner.max_epochs == target,
                "Wrong stage target",
            )
            require(
                not cfg.actor.enable_sft_co_train
                and cfg.actor.fsdp_config.gradient_checkpointing,
                "Wrong training method/checkpointing",
            )
            require(
                not cfg.actor.model.openpi.discrete_state_input
                and cfg.actor.model.openpi.num_images_in_input == 3,
                "Wrong TacImage input",
            )
            require(
                list(cfg.actor.model.openpi.tactile_streams) == [],
                "Unexpected TacField input",
            )
            require(
                cfg.env.eval is None and cfg.runner.val_check_interval == -1,
                "Periodic evaluation must be disabled",
            )
            force = cfg.env.train.init_params.success.normalize_effort_reward
            require(
                force.min_reward == 0
                and force.max_reward == 1
                and force.coefficient == 10,
                "Wrong reward clamp",
            )
            require(
                [t.name for t in cfg.env.train.multi_task.tasks]
                == ["vitasoy", "coca_cola"],
                "Wrong tasks",
            )
            require(
                all(
                    t.init_params.success.normalize_effort_reward.enabled
                    == (stage != "stage1")
                    for t in cfg.env.train.multi_task.tasks
                ),
                "Wrong reward stage",
            )
            require(
                list(cfg.runner.logger.logger_backends) == ["tensorboard", "swanlab"],
                "Wrong logging backends",
            )
            snapshot = OUT / "config" / f"{stage}.yaml"
            if snapshot.exists():
                require(
                    OmegaConf.to_container(OmegaConf.load(snapshot))
                    == OmegaConf.to_container(cfg),
                    "Existing run configuration differs; use its original image and settings",
                )
            else:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                OmegaConf.save(cfg, snapshot)
            env_stage = "stage1" if stage == "stage1" else "stage2"
            source_env = (
                ROOT
                / "Tabero_X/benchmarks/datasets/realworld/config/gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm"
                / env_stage
            )
            env = OUT / "env" / env_stage
            if not env.exists():
                shutil.copytree(source_env, env)
            for path in source_env.rglob("*.json"):
                require(
                    digest(path) == digest(env / path.relative_to(source_env)),
                    "Frozen environment config differs",
                )
            stages[stage] = {
                "target": target,
                "resolved_config_sha256": digest(snapshot),
            }
    if not args.image_only:
        require(
            (BASE / "model.safetensors").is_file(),
            "Base model missing: follow the HF download command in the experiment README",
        )
        require(
            digest(BASE / "model.safetensors") == BASE_HASH,
            "Base weights differ from the pinned HF revision",
        )
        require(
            digest(BASE / "assets" / NORM / "norm_stats.json") == NORM_HASH,
            "Wrong normalization asset",
        )
        require(
            torch.cuda.device_count() == 8,
            "This run requires exactly eight visible GPUs",
        )
    result = {
        "boundary": "version/config/import checks"
        if args.image_only
        else "version/config/model-hash/GPU preflight",
        "image_version": version,
        "stages": stages,
        "torch": torch.__version__,
        "swanlab": swanlab.__version__,
        "peft": importlib.metadata.version("peft"),
        "consumer_peft": consumer_peft,
        "training_started": False,
    }
    write_json(OUT / "validation/preflight.json", result)
    print(result)


if __name__ == "__main__":
    main()
