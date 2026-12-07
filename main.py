"""
This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research 
template [repo](https://github.com/buoyancy99/research-template). 
By its MIT license, you must keep the above sentence in `README.md` 
and the `LICENSE` file to credit the author.

Main entrypoint for the supported local-checkpoint experiments.
"""

import os
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from omegaconf.omegaconf import open_dict

from utils.print_utils import cyan
from utils.distributed_utils import is_rank_zero
from utils.hydra_utils import unwrap_shortcuts


def resolve_local_checkpoint_path(cfg: DictConfig) -> Path | None:
    """Resolve the optional local checkpoint used for warm start or full resume."""
    if cfg.get("resume") or cfg.get("load") or cfg.get("requeue"):
        raise ValueError(
            "Cloud run loading is not part of this release; use checkpoint_path "
            "and resume_training_state=true for a local full resume."
        )
    value = cfg.get("checkpoint_path")
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Local checkpoint not found: {path}")
    return path


def run_local(cfg: DictConfig):
    checkpoint_path = resolve_local_checkpoint_path(cfg)
    if cfg.get("demo_inputs"):
        from tools.demo import generate_demo_videos
        output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        generate_demo_videos(cfg, checkpoint_path, output_dir)
        return

    from experiments import build_experiment
    from utils.wandb_utils import SpaceEfficientWandbLogger

    os.environ["WANDB__SERVICE_WAIT"] = "300"

    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    cfg_choice = OmegaConf.to_container(hydra_cfg.runtime.choices)

    with open_dict(cfg):
        if cfg_choice["experiment"] is not None:
            cfg.experiment._name = cfg_choice["experiment"]
        if cfg_choice["dataset"] is not None:
            cfg.dataset._name = cfg_choice["dataset"]
        if cfg_choice["algorithm"] is not None:
            cfg.algorithm._name = cfg_choice["algorithm"]

    if "debug" in cfg and cfg.debug:
        cfg.wandb.mode = "disabled"

    output_dir = Path(hydra_cfg.runtime.output_dir)
    if is_rank_zero:
        print(cyan(f"Outputs will be saved to:"), output_dir)

    if cfg.wandb.mode != "disabled":
        name = f"{cfg.name} ({output_dir.parent.name}/{output_dir.name})"

        offline = cfg.wandb.mode != "online"
        default_log_model = "all" if not offline else False
        log_model = cfg.wandb.get("log_model", default_log_model)
        wandb_kwargs = {
            k: v
            for k, v in OmegaConf.to_container(cfg.wandb, resolve=True).items()
            if k not in ["mode", "log_model"]
        }
        logger = SpaceEfficientWandbLogger(
            name=name,
            save_dir=str(output_dir),
            offline=offline,
            log_model=log_model,
            config=OmegaConf.to_container(cfg),
            **wandb_kwargs,
        )
    else:
        logger = None

    experiment = build_experiment(cfg, logger, checkpoint_path)
    for task in cfg.experiment.tasks:
        experiment.exec_task(task)


@hydra.main(
    version_base=None,
    config_path="configurations",
    config_name="config",
)
def run(cfg: DictConfig):
    if "name" not in cfg:
        raise ValueError(
            "must specify a name for the run with command line argument '+name=[name]'"
        )

    if cfg.get("release_inference", False) and not cfg.get("demo_inputs") and (cfg.debug or cfg.wandb.mode == "disabled"):
        raise ValueError("Inference video saving requires logging. Use wandb.mode=offline "
                         "and debug=false; no W&B account is needed.")

    if cfg.get("release_inference", False) and cfg.experiment.validation.batch_size != 1:
        raise ValueError("Inference requires experiment.validation.batch_size=1.")

    if cfg.wandb.mode == "online" and not cfg.wandb.get("entity", None):
        raise ValueError(
            "must specify wandb entity in 'configurations/config.yaml' or with command line"
            " argument 'wandb.entity=[entity]' \n An entity is your wandb user name or group"
            " name. This is used for logging. If you don't have an wandb account, please signup at https://wandb.ai/"
        )

    if cfg.wandb.project is None:
        cfg.wandb.project = str(Path(__file__).parent.name)

    resolve_local_checkpoint_path(cfg)
    run_local(cfg)


if __name__ == "__main__":
    sys.argv = unwrap_shortcuts(
        sys.argv, config_path="configurations", config_name="config"
    )
    run()  # pylint: disable=no-value-for-parameter
