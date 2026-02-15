"""Training configuration preprocessing.

Converts Hydra DictConfig into the dictionary format expected by rl_games,
injecting common parameters like device and experiment name so they don't
need to be repeated in every task-specific YAML.

Reference: isaacgymenvs/train.py (preprocess_train_config)
"""

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def preprocess_train_config(cfg: Any, config_dict: Dict) -> Dict:
    """Add common parameters to the rl_games training config.

    Merges workflow-level settings (device, PBT, experiment name) into
    the training config dict that rl_games Runner.load() expects.

    Args:
        cfg: Top-level Hydra DictConfig with workflow parameters.
        config_dict: The rl_games training config dict (from cfg.train).

    Returns:
        The modified config_dict with injected parameters.

    Example:
        >>> rlg_config = omegaconf_to_dict(cfg.train)
        >>> rlg_config = preprocess_train_config(cfg, rlg_config)
    """
    train_cfg = config_dict["params"]["config"]

    train_cfg["device"] = cfg.rl_device
    train_cfg["population_based_training"] = cfg.pbt.enabled
    train_cfg["pbt_idx"] = cfg.pbt.policy_idx if cfg.pbt.enabled else None
    train_cfg["full_experiment_name"] = cfg.get("full_experiment_name")

    logger.info("rl_device: %s", cfg.rl_device)
    logger.info("sim_device: %s", cfg.sim_device)

    # Apply model size multiplier if specified
    try:
        multiplier = config_dict["params"]["network"]["mlp"]["model_size_multiplier"]
        if multiplier != 1:
            units = config_dict["params"]["network"]["mlp"]["units"]
            for i, u in enumerate(units):
                units[i] = u * multiplier
            logger.info("Scaled MLP units by x%d to %s", multiplier, units)
    except KeyError:
        pass

    return config_dict
