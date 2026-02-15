"""RL-Games Runner construction and AMP agent registration.

Builds and configures the rl_games Runner, which orchestrates the
full training lifecycle: agent creation, rollout collection, PPO
updates, and checkpoint saving. Also registers custom agent types
like AMP (Adversarial Motion Priors) into the rl_games factory system.

Reference: isaacgymenvs/train.py (build_runner function, lines 186-215)
"""

import logging
from typing import Optional

from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner
from rl_games.algos_torch import model_builder

logger = logging.getLogger(__name__)


def build_runner(algo_observer: AlgoObserver) -> Runner:
    """Create an rl_games Runner with AMP agent support registered.

    The Runner is the top-level training coordinator in rl_games. This
    function creates a Runner instance and registers the custom AMP
    (Adversarial Motion Priors) agent, player, model, and network
    builders used by IsaacGymEnvs.

    Args:
        algo_observer: An AlgoObserver (typically a MultiObserver) that
            receives callbacks during training for logging and metrics.

    Returns:
        A configured Runner ready to be loaded with a config dict.

    Example:
        >>> from src.training.observers import RLGPUAlgoObserver, MultiObserver
        >>> observer = MultiObserver([RLGPUAlgoObserver()])
        >>> runner = build_runner(observer)
        >>> runner.load(rlg_config_dict)
        >>> runner.reset()
        >>> runner.run({'train': True})
    """
    runner = Runner(algo_observer)

    # Register AMP (Adversarial Motion Priors) extensions
    try:
        from isaacgymenvs.learning import amp_continuous
        from isaacgymenvs.learning import amp_players
        from isaacgymenvs.learning import amp_models
        from isaacgymenvs.learning import amp_network_builder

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
        logger.info("AMP agent extensions registered successfully")
    except ImportError:
        logger.debug("AMP extensions not available (isaacgymenvs.learning not found)")

    return runner


def setup_wandb_observer(cfg: object) -> Optional[AlgoObserver]:
    """Create a WandB observer if wandb_activate is True in config.

    Args:
        cfg: Hydra DictConfig with wandb_* fields.

    Returns:
        A WandbAlgoObserver if activated, otherwise None.
    """
    if not getattr(cfg, "wandb_activate", False):
        return None

    try:
        from isaacgymenvs.utils.wandb_utils import WandbAlgoObserver
        logger.info("WandB integration activated (project=%s)", cfg.wandb_project)
        return WandbAlgoObserver(cfg)
    except ImportError:
        logger.warning("wandb or isaacgymenvs.utils.wandb_utils not available")
        return None
