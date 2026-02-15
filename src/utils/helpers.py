"""General-purpose utilities for seed management, formatting, and dict operations.

Reference: isaacgymenvs/utils/utils.py
"""

import logging
import os
import random
from collections import OrderedDict
from typing import Any, Dict

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int, torch_deterministic: bool = False, rank: int = 0) -> int:
    """Set random seed across all relevant libraries for reproducibility.

    Args:
        seed: Desired seed value. Use -1 for a random seed.
        torch_deterministic: If True, enable fully deterministic CUDA operations.
            This may reduce performance.
        rank: GPU rank offset for multi-GPU training.

    Returns:
        The actual seed used (may differ from input if -1 was given).
    """
    if seed == -1 and torch_deterministic:
        seed = 42 + rank
    elif seed == -1:
        seed = np.random.randint(0, 10000)
    else:
        seed = seed + rank

    logger.info("Setting seed: %d", seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch_deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    return seed


def set_np_formatting() -> None:
    """Set NumPy print formatting for readable training output."""
    np.set_printoptions(
        edgeitems=30,
        infstr="inf",
        linewidth=4000,
        nanstr="nan",
        precision=2,
        suppress=False,
        threshold=10000,
    )


def flatten_dict(
    d: Dict[str, Any],
    prefix: str = "",
    separator: str = ".",
) -> Dict[str, Any]:
    """Flatten a nested dictionary into a single-level dict with joined keys.

    Args:
        d: Nested dictionary to flatten.
        prefix: Key prefix for recursion.
        separator: Character used to join nested keys.

    Returns:
        Flat dictionary.

    Example:
        >>> flatten_dict({'a': {'b': 1, 'c': 2}})
        {'a.b': 1, 'a.c': 2}
    """
    result: Dict[str, Any] = {}
    for key, value in d.items():
        full_key = f"{prefix}{separator}{key}" if prefix else key
        if isinstance(value, (dict, OrderedDict)):
            result.update(flatten_dict(value, full_key, separator))
        else:
            result[full_key] = value
    return result


def omegaconf_to_dict(cfg: Any) -> dict:
    """Convert an OmegaConf DictConfig to a plain Python dict.

    Args:
        cfg: An OmegaConf DictConfig object.

    Returns:
        A plain dict with resolved values.
    """
    from omegaconf import OmegaConf
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
