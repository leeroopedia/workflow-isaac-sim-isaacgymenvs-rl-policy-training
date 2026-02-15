"""Checkpoint management and experiment logging.

Handles saving of training configurations alongside model checkpoints
for reproducibility, and provides utilities for locating and loading
previously saved checkpoints.

Reference: isaacgymenvs/train.py (config dump, lines 201-208)
           isaacgymenvs/learning/common_agent.py (checkpoint saving, lines 171-178)
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def create_experiment_dir(
    base_dir: str = "runs",
    experiment_name: str = "default",
) -> str:
    """Create a timestamped experiment directory.

    Args:
        base_dir: Parent directory for all experiments.
        experiment_name: Name prefix for the experiment.

    Returns:
        Path to the created experiment directory.

    Example:
        >>> exp_dir = create_experiment_dir("runs", "Cartpole")
        >>> # Creates: runs/Cartpole_15-14-30-00/
    """
    time_suffix = datetime.now().strftime("%d-%H-%M-%S")
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{time_suffix}")
    os.makedirs(exp_dir, exist_ok=True)
    logger.info("Experiment directory: %s", exp_dir)
    return exp_dir


def save_config(experiment_dir: str, cfg: object) -> str:
    """Save the full Hydra config to the experiment directory.

    Args:
        experiment_dir: Path to the experiment output directory.
        cfg: Hydra DictConfig to serialize.

    Returns:
        Path to the saved config file.
    """
    from omegaconf import OmegaConf

    config_path = os.path.join(experiment_dir, "config.yaml")
    with open(config_path, "w") as f:
        f.write(OmegaConf.to_yaml(cfg))
    logger.info("Config saved to %s", config_path)
    return config_path


def find_latest_checkpoint(
    experiment_dir: str,
    pattern: str = "*.pth",
) -> Optional[str]:
    """Find the most recent checkpoint in an experiment directory.

    Looks in the nn/ subdirectory (rl_games convention) for .pth files
    and returns the most recently modified one.

    Args:
        experiment_dir: Path to the experiment directory.
        pattern: Glob pattern for checkpoint files.

    Returns:
        Path to the latest checkpoint, or None if no checkpoints found.
    """
    nn_dir = Path(experiment_dir) / "nn"
    if not nn_dir.exists():
        return None

    checkpoints = sorted(nn_dir.glob(pattern), key=os.path.getmtime)
    if not checkpoints:
        return None

    latest = str(checkpoints[-1])
    logger.info("Found checkpoint: %s", latest)
    return latest


def list_experiments(base_dir: str = "runs") -> list:
    """List all experiment directories with their checkpoints.

    Args:
        base_dir: Parent directory containing experiment folders.

    Returns:
        List of dicts with 'name', 'path', and 'checkpoints' keys.
    """
    experiments = []
    base = Path(base_dir)
    if not base.exists():
        return experiments

    for exp_dir in sorted(base.iterdir()):
        if exp_dir.is_dir():
            entry = {
                "name": exp_dir.name,
                "path": str(exp_dir),
                "checkpoints": [],
            }
            nn_dir = exp_dir / "nn"
            if nn_dir.exists():
                entry["checkpoints"] = [
                    str(p) for p in sorted(nn_dir.glob("*.pth"))
                ]
            experiments.append(entry)

    return experiments
