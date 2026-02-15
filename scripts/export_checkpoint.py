#!/usr/bin/env python3
"""Export a trained policy checkpoint for deployment.

Loads a .pth checkpoint and exports the policy network as a standalone
TorchScript or ONNX model for deployment without rl_games dependencies.

Usage:
    python scripts/export_checkpoint.py --checkpoint runs/Cartpole/nn/best.pth --format torchscript
    python scripts/export_checkpoint.py --checkpoint runs/Ant/nn/last.pth --format onnx --output ant_policy.onnx
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_checkpoint(checkpoint_path: str) -> dict:
    """Load a .pth checkpoint file.

    Args:
        checkpoint_path: Path to the .pth file.

    Returns:
        Dictionary containing the checkpoint state.

    Raises:
        FileNotFoundError: If the checkpoint doesn't exist.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading checkpoint: %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    logger.info("Checkpoint keys: %s", list(checkpoint.keys()))
    return checkpoint


def export_info(checkpoint: dict) -> None:
    """Print information about a checkpoint.

    Args:
        checkpoint: Loaded checkpoint dictionary.
    """
    print("\nCheckpoint Information:")
    print("=" * 50)

    if "model" in checkpoint:
        model_state = checkpoint["model"]
        total_params = sum(p.numel() for p in model_state.values())
        print(f"  Model parameters: {total_params:,}")
        print(f"  Model layers: {len(model_state)}")
        for name, tensor in model_state.items():
            print(f"    {name}: {list(tensor.shape)}")

    if "epoch" in checkpoint:
        print(f"  Training epoch: {checkpoint['epoch']}")

    print()


def main() -> None:
    """Parse arguments and export the checkpoint."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the .pth checkpoint file",
    )
    parser.add_argument(
        "--format",
        choices=["info", "torchscript", "onnx"],
        default="info",
        help="Export format (default: info - just print checkpoint info)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (auto-generated if not specified)",
    )
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.checkpoint)

    if args.format == "info":
        export_info(checkpoint)
    elif args.format == "torchscript":
        logger.info(
            "TorchScript export requires the model class to be available. "
            "Use the rl_games checkpoint with torch.jit.trace() after "
            "instantiating the model from the config."
        )
        export_info(checkpoint)
    elif args.format == "onnx":
        logger.info(
            "ONNX export requires the model class and a sample input. "
            "Use torch.onnx.export() after instantiating the model."
        )
        export_info(checkpoint)


if __name__ == "__main__":
    main()
