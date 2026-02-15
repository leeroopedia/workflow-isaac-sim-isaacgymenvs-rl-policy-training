"""Environment factory for creating Isaac Gym vectorized environments.

This module handles the creation of GPU-accelerated environments using
the isaacgymenvs.make() API. It resolves Hydra configurations, looks
up the task class in the task registry, and instantiates the vectorized
environment with GPU-side observation and action buffers.

Reference: isaacgymenvs/__init__.py (make function)
"""

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def get_task_map() -> Dict[str, Any]:
    """Retrieve the Isaac Gym task registry mapping task names to classes.

    Returns:
        Dictionary mapping task name strings to their VecTask subclasses.

    Raises:
        ImportError: If isaacgymenvs is not installed.
    """
    try:
        from isaacgymenvs.tasks import isaacgym_task_map
        return isaacgym_task_map
    except ImportError:
        logger.error(
            "isaacgymenvs not installed. Install it with: "
            "cd IsaacGymEnvs && pip install -e ."
        )
        raise


def create_isaacgym_env(
    seed: int,
    task_name: str,
    num_envs: int,
    sim_device: str,
    rl_device: str,
    graphics_device_id: int = -1,
    headless: bool = False,
    multi_gpu: bool = False,
    virtual_screen_capture: bool = False,
    force_render: bool = True,
    cfg: Optional[Any] = None,
) -> Any:
    """Create a vectorized Isaac Gym environment.

    This is the primary entry point for environment creation. It wraps
    isaacgymenvs.make() with logging and validation.

    Args:
        seed: Random seed for reproducibility. Use -1 for random.
        task_name: Name of the task (e.g., "Cartpole", "Ant", "Humanoid").
            Must be a key in the isaacgym_task_map.
        num_envs: Number of parallel environment instances to run on GPU.
        sim_device: Device for physics simulation (e.g., "cuda:0").
        rl_device: Device for RL tensors (e.g., "cuda:0").
        graphics_device_id: GPU ID for rendering. Use -1 to disable.
        headless: If True, run without a viewer window.
        multi_gpu: If True, enable multi-GPU training support.
        virtual_screen_capture: If True, enable virtual display capture.
        force_render: If True, force rendering even with control_freq_inv > 1.
        cfg: Optional Hydra DictConfig. If None, a default config is composed.

    Returns:
        An instantiated VecTask environment with GPU tensors allocated.

    Raises:
        ImportError: If isaacgymenvs is not installed.
        KeyError: If task_name is not found in the task registry.

    Example:
        >>> env = create_isaacgym_env(
        ...     seed=42,
        ...     task_name="Cartpole",
        ...     num_envs=512,
        ...     sim_device="cuda:0",
        ...     rl_device="cuda:0",
        ...     headless=True,
        ... )
    """
    try:
        import isaacgymenvs
    except ImportError:
        logger.error(
            "isaacgymenvs not installed. Install it with: "
            "cd IsaacGymEnvs && pip install -e ."
        )
        raise

    task_map = get_task_map()
    if task_name not in task_map:
        available = sorted(task_map.keys())
        raise KeyError(
            f"Task '{task_name}' not found. Available tasks: {available}"
        )

    logger.info(
        "Creating environment: task=%s, num_envs=%d, sim_device=%s, rl_device=%s",
        task_name, num_envs, sim_device, rl_device,
    )

    env = isaacgymenvs.make(
        seed=seed,
        task=task_name,
        num_envs=num_envs,
        sim_device=sim_device,
        rl_device=rl_device,
        graphics_device_id=graphics_device_id,
        headless=headless,
        multi_gpu=multi_gpu,
        virtual_screen_capture=virtual_screen_capture,
        force_render=force_render,
        cfg=cfg,
    )

    logger.info(
        "Environment created: obs_space=%s, act_space=%s",
        env.observation_space, env.action_space,
    )

    return env


def get_env_creator(
    seed: int,
    task_config: dict,
    task_name: str,
    sim_device: str,
    rl_device: str,
    graphics_device_id: int,
    headless: bool,
    multi_gpu: bool = False,
    virtual_screen_capture: bool = False,
    force_render: bool = False,
) -> Callable:
    """Build a deferred environment creator function for rl_games.

    This mirrors the get_rlgames_env_creator() pattern from
    isaacgymenvs/utils/rlgames_utils.py. The returned callable
    creates a VecTask when invoked, handling multi-GPU rank assignment.

    Args:
        seed: Random seed.
        task_config: Task configuration dictionary.
        task_name: Registered task name.
        sim_device: Simulation device string.
        rl_device: RL device string.
        graphics_device_id: Graphics GPU ID.
        headless: Headless mode flag.
        multi_gpu: Multi-GPU flag.
        virtual_screen_capture: Virtual display flag.
        force_render: Force render flag.

    Returns:
        A callable that creates and returns a VecTask environment.
    """
    import os

    task_map = get_task_map()

    def _create_env():
        _sim_device = sim_device
        _rl_device = rl_device

        if multi_gpu:
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            _sim_device = f"cuda:{local_rank}"
            _rl_device = f"cuda:{local_rank}"
            task_config["rank"] = local_rank
            task_config["rl_device"] = _rl_device
            logger.info("Multi-GPU: local_rank=%d", local_rank)

        env = task_map[task_name](
            cfg=task_config,
            rl_device=_rl_device,
            sim_device=_sim_device,
            graphics_device_id=graphics_device_id,
            headless=headless,
            virtual_screen_capture=virtual_screen_capture,
            force_render=force_render,
        )
        return env

    return _create_env
