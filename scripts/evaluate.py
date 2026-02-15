#!/usr/bin/env python3
"""Evaluate a trained RL policy checkpoint.

Convenience wrapper around the training script that sets test=True
and configures inference-specific parameters.

Usage:
    # Evaluate a Cartpole checkpoint
    python scripts/evaluate.py task=Cartpole checkpoint=runs/Cartpole/nn/best.pth

    # Evaluate with rendering (non-headless)
    python scripts/evaluate.py task=Ant checkpoint=runs/Ant/nn/last.pth headless=False

    # Evaluate with reduced environments
    python scripts/evaluate.py task=Humanoid checkpoint=path/to/model.pth num_envs=64

Reference: isaacgymenvs/train.py (test=True path)
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run policy evaluation by invoking the train script in test mode."""
    # Inject test=True into sys.argv so Hydra picks it up
    if "test=True" not in sys.argv:
        sys.argv.append("test=True")

    logger.info("Starting policy evaluation...")
    logger.info("Args: %s", " ".join(sys.argv[1:]))

    # Import and call the training entry point (which handles test mode)
    from scripts.train import launch_rlg_hydra
    launch_rlg_hydra()


if __name__ == "__main__":
    main()
