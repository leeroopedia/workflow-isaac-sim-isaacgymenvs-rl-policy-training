#!/usr/bin/env python3
"""List all available Isaac Gym tasks in the task registry.

Usage:
    python scripts/list_tasks.py
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Print all registered Isaac Gym tasks."""
    try:
        # Isaac Gym must be imported before other GPU modules
        import isaacgym  # noqa: F401
        from isaacgymenvs.tasks import isaacgym_task_map
    except ImportError:
        logger.error(
            "isaacgymenvs is not installed. Install with:\n"
            "  cd IsaacGymEnvs && pip install -e ."
        )
        sys.exit(1)

    tasks = sorted(isaacgym_task_map.keys())
    print(f"\nAvailable Isaac Gym Tasks ({len(tasks)} total):")
    print("=" * 50)
    for i, task in enumerate(tasks, 1):
        print(f"  {i:3d}. {task}")
    print()


if __name__ == "__main__":
    main()
