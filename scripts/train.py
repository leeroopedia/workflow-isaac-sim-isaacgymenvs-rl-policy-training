#!/usr/bin/env python3
"""Train an RL policy on an Isaac Gym environment using PPO.

This is the main entry point for the RL Policy Training workflow. It
orchestrates the full pipeline:

  1. Parse and merge Hydra configuration
  2. Create the GPU-accelerated vectorized environment
  3. Initialize the rl_games PPO agent with observers
  4. Run the training loop with periodic checkpointing
  5. Save final checkpoint and experiment config

Usage:
    # Train Cartpole with default settings
    python scripts/train.py task=Cartpole num_envs=512

    # Train Ant with custom hyperparameters
    python scripts/train.py task=Ant num_envs=4096 headless=True max_iterations=10000

    # Resume from a checkpoint
    python scripts/train.py task=Ant checkpoint=runs/Ant/nn/last.pth

    # Enable WandB logging
    python scripts/train.py task=Cartpole wandb_activate=True wandb_project=my_project

    # Run inference/evaluation
    python scripts/train.py task=Cartpole test=True checkpoint=runs/Cartpole/nn/best.pth

Reference: isaacgymenvs/train.py
"""

import logging
import os
from datetime import datetime

import hydra
from omegaconf import DictConfig, OmegaConf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@hydra.main(version_base="1.1", config_name="config", config_path="../isaacgymenvs/cfg")
def launch_rlg_hydra(cfg: DictConfig) -> None:
    """Hydra entry point for RL policy training.

    This function is decorated with @hydra.main to enable Hydra's
    configuration composition. All parameters can be overridden via CLI.

    The function follows the IsaacGymEnvs training pipeline:
      1. Set seeds for reproducibility
      2. Register the environment creator with rl_games
      3. Build the Runner with observers (GPU, WandB, PBT)
      4. Register AMP agent extensions
      5. Dispatch to training or inference mode

    Args:
        cfg: Composed Hydra DictConfig containing task, train, and
            workflow-level parameters.
    """
    # Import Isaac Gym before other GPU libraries
    # noinspection PyUnresolvedReferences
    import isaacgym  # noqa: F401

    import gym
    import isaacgymenvs
    from isaacgymenvs.pbt.pbt import PbtAlgoObserver, initial_pbt_check
    from isaacgymenvs.tasks import isaacgym_task_map
    from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict
    from isaacgymenvs.utils.rlgames_utils import (
        ComplexObsRLGPUEnv,
        MultiObserver,
        RLGPUAlgoObserver,
        RLGPUEnv,
        multi_gpu_get_rank,
    )
    from isaacgymenvs.utils.utils import set_np_formatting, set_seed
    from isaacgymenvs.utils.wandb_utils import WandbAlgoObserver
    from rl_games.algos_torch import model_builder
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    from isaacgymenvs.learning import amp_continuous
    from isaacgymenvs.learning import amp_models
    from isaacgymenvs.learning import amp_network_builder
    from isaacgymenvs.learning import amp_players

    if cfg.pbt.enabled:
        initial_pbt_check(cfg)

    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{cfg.wandb_name}_{time_str}"

    # Resolve checkpoint to absolute path
    if cfg.checkpoint:
        cfg.checkpoint = hydra.utils.to_absolute_path(cfg.checkpoint)

    cfg_dict = omegaconf_to_dict(cfg)
    print_dict(cfg_dict)

    set_np_formatting()

    # Multi-GPU rank
    global_rank = int(os.getenv("RANK", "0"))

    # Set seed (random if -1)
    cfg.seed = set_seed(
        cfg.seed,
        torch_deterministic=cfg.torch_deterministic,
        rank=global_rank,
    )

    # --- Step 3: Environment Creation ---
    def create_isaacgym_env(**kwargs):
        envs = isaacgymenvs.make(
            cfg.seed,
            cfg.task_name,
            cfg.task.env.numEnvs,
            cfg.sim_device,
            cfg.rl_device,
            cfg.graphics_device_id,
            cfg.headless,
            cfg.multi_gpu,
            cfg.capture_video,
            cfg.force_render,
            cfg,
            **kwargs,
        )
        if cfg.capture_video:
            envs.is_vector_env = True
            envs = gym.wrappers.RecordVideo(
                envs,
                f"videos/{run_name}",
                step_trigger=lambda step: step % cfg.capture_video_freq == 0,
                video_length=cfg.capture_video_len,
            )
        return envs

    env_configurations.register(
        "rlgpu",
        {
            "vecenv_type": "RLGPU",
            "env_creator": lambda **kwargs: create_isaacgym_env(**kwargs),
        },
    )

    # Register vec env type based on observation format
    ige_env_cls = isaacgym_task_map[cfg.task_name]
    dict_cls = (
        ige_env_cls.dict_obs_cls
        if hasattr(ige_env_cls, "dict_obs_cls") and ige_env_cls.dict_obs_cls
        else False
    )

    if dict_cls:
        obs_spec = {}
        actor_net_cfg = cfg.train.params.network
        obs_spec["obs"] = {
            "names": list(actor_net_cfg.inputs.keys()),
            "concat": actor_net_cfg.name != "complex_net",
            "space_name": "observation_space",
        }
        if "central_value_config" in cfg.train.params.config:
            critic_net_cfg = cfg.train.params.config.central_value_config.network
            obs_spec["states"] = {
                "names": list(critic_net_cfg.inputs.keys()),
                "concat": critic_net_cfg.name != "complex_net",
                "space_name": "state_space",
            }
        vecenv.register(
            "RLGPU",
            lambda config_name, num_actors, **kwargs: ComplexObsRLGPUEnv(
                config_name, num_actors, obs_spec, **kwargs
            ),
        )
    else:
        vecenv.register(
            "RLGPU",
            lambda config_name, num_actors, **kwargs: RLGPUEnv(
                config_name, num_actors, **kwargs
            ),
        )

    # --- Step 2: Configuration Preprocessing ---
    from isaacgymenvs.train import preprocess_train_config

    rlg_config_dict = omegaconf_to_dict(cfg.train)
    rlg_config_dict = preprocess_train_config(cfg, rlg_config_dict)

    # --- Step 4: RL Agent Initialization ---
    observers = [RLGPUAlgoObserver()]

    if cfg.pbt.enabled:
        observers.append(PbtAlgoObserver(cfg))

    if cfg.wandb_activate:
        cfg.seed += global_rank
        if global_rank == 0:
            observers.append(WandbAlgoObserver(cfg))

    def build_runner(algo_observer):
        runner = Runner(algo_observer)
        runner.algo_factory.register_builder(
            "amp_continuous",
            lambda **kwargs: amp_continuous.AMPAgent(**kwargs),
        )
        runner.player_factory.register_builder(
            "amp_continuous",
            lambda **kwargs: amp_players.AMPPlayerContinuous(**kwargs),
        )
        model_builder.register_model(
            "continuous_amp",
            lambda network, **kwargs: amp_models.ModelAMPContinuous(network),
        )
        model_builder.register_network(
            "amp",
            lambda **kwargs: amp_network_builder.AMPBuilder(),
        )
        return runner

    runner = build_runner(MultiObserver(observers))
    runner.load(rlg_config_dict)
    runner.reset()

    # --- Step 6: Save experiment config ---
    if not cfg.test:
        experiment_dir = os.path.join(
            "runs",
            cfg.train.params.config.name
            + "_{date:%d-%H-%M-%S}".format(date=datetime.now()),
        )
        os.makedirs(experiment_dir, exist_ok=True)
        with open(os.path.join(experiment_dir, "config.yaml"), "w") as f:
            f.write(OmegaConf.to_yaml(cfg))
        logger.info("Experiment config saved to %s", experiment_dir)

    # --- Step 5: Training Loop / Inference ---
    logger.info(
        "Starting %s for task=%s",
        "inference" if cfg.test else "training",
        cfg.task_name,
    )
    runner.run(
        {
            "train": not cfg.test,
            "play": cfg.test,
            "checkpoint": cfg.checkpoint,
            "sigma": cfg.sigma if cfg.sigma != "" else None,
        }
    )
    logger.info("Run completed successfully")


if __name__ == "__main__":
    launch_rlg_hydra()
