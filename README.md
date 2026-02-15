# Isaac Gym RL Policy Training

> End-to-end PPO training of reinforcement learning policies on GPU-accelerated Isaac Gym environments using the rl_games library.

## Overview

### What is this?

This workflow automates the process of training RL (reinforcement learning) agents to control robots and physical systems in simulation. It uses NVIDIA Isaac Gym to run thousands of physics simulations in parallel on a single GPU, and the rl_games library to train neural network policies with PPO (Proximal Policy Optimization). The result is a trained policy checkpoint that maps observations to actions.

### Why use this?

Training RL policies for robotics typically requires millions of environment interactions, which is extremely slow in traditional CPU-based simulators. Isaac Gym runs physics entirely on the GPU, achieving 10-100x speedups by eliminating CPU-GPU data transfers. This workflow packages the full training pipeline -- from config management to checkpointing -- so you can go from task selection to trained policy with a single command.

### When to use this?

Use this workflow when you want to:

- Train a locomotion controller (Ant, Humanoid, Anymal, etc.)
- Train a manipulation policy (ShadowHand, Allegro, FrankaCabinet, etc.)
- Train on any of the 20+ built-in Isaac Gym environments
- Reproduce RL training results from IsaacGymEnvs
- Prototype new RL experiments with Hydra-managed configs

**Example use cases:**

- Training an Ant quadruped to walk using 4096 parallel environments
- Training a ShadowHand to reorient a cube with dexterous manipulation
- Training a Franka robot arm to open a cabinet drawer
- Resuming a training run from a saved checkpoint with modified hyperparameters

---

## Quick Start

### Prerequisites

- Python 3.7+
- NVIDIA GPU with Vulkan support (RTX 20xx or newer recommended)
- NVIDIA driver 470+ and CUDA 11.4+
- [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) (requires NVIDIA developer account)
- [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) installed

### Installation

```bash
# 1. Install Isaac Gym Preview 4 (download from NVIDIA)
cd isaacgym/python
pip install -e .

# 2. Install IsaacGymEnvs
git clone https://github.com/isaac-sim/IsaacGymEnvs.git
cd IsaacGymEnvs
pip install -e .

# 3. Clone this workflow repository
git clone https://github.com/leeroopedia/workflow-isaac-sim-isaacgymenvs-rl-policy-training.git
cd workflow-isaac-sim-isaacgymenvs-rl-policy-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train Cartpole (simplest task, ~2 min on RTX 3090)
python scripts/train.py task=Cartpole

# Train Ant locomotion with 4096 environments
python scripts/train.py task=Ant num_envs=4096 headless=True

# Evaluate a trained checkpoint
python scripts/evaluate.py task=Cartpole checkpoint=runs/Cartpole/nn/Cartpole.pth

# List all available tasks
python scripts/list_tasks.py
```

---

## Project Structure

```
workflow-isaac-sim-isaacgymenvs-rl-policy-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default workflow parameters
│   └── experiments/
│       ├── cartpole.yaml               # Cartpole experiment config
│       └── ant_locomotion.yaml         # Ant locomotion experiment config
├── src/
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   ├── env_factory.py              # Environment creation via isaacgymenvs.make()
│   │   └── rlgpu_env.py               # rl_games IVecEnv wrappers
│   ├── training/
│   │   ├── __init__.py
│   │   ├── config_preprocessor.py      # Hydra config -> rl_games config
│   │   ├── runner_builder.py           # rl_games Runner construction + AMP registration
│   │   ├── observers.py                # Training observers (GPU metrics, WandB)
│   │   └── checkpoint.py              # Checkpoint management and experiment dirs
│   └── utils/
│       ├── __init__.py
│       └── helpers.py                  # Seed, formatting, dict utilities
├── scripts/
│   ├── train.py                        # Main training entry point
│   ├── evaluate.py                     # Policy inference/evaluation
│   ├── list_tasks.py                   # Print available tasks
│   └── export_checkpoint.py            # Inspect/export checkpoints
└── tests/
    ├── __init__.py
    ├── test_utils.py                   # Tests for utility functions
    └── test_checkpoint.py              # Tests for checkpoint management
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility:

- **`config/`** -- Separates configuration from code. Experiment-specific configs override defaults.
- **`src/environment/`** -- Environment creation and rl_games adapter wrappers.
- **`src/training/`** -- Training loop orchestration, observers, and checkpoint I/O.
- **`src/utils/`** -- Shared utilities used across the codebase.
- **`scripts/`** -- CLI entry points that compose the src modules.
- **`tests/`** -- Unit tests for non-GPU-dependent utilities.

---

## Configuration

This workflow uses [Hydra](https://hydra.cc) for configuration management. Every parameter can be overridden from the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | Task name from the Isaac Gym task registry | `Ant` |
| `num_envs` | Number of parallel environment instances | `512` |
| `seed` | Random seed (-1 for random) | `42` |
| `max_iterations` | Maximum training epochs | `500` |
| `sim_device` | GPU for physics simulation | `cuda:0` |
| `rl_device` | GPU for RL computation | `cuda:0` |
| `headless` | Disable rendering/viewer | `False` |
| `test` | Run in inference mode (requires checkpoint) | `False` |
| `checkpoint` | Path to .pth checkpoint for resume/eval | `""` |
| `wandb_activate` | Enable Weights & Biases logging | `False` |
| `wandb_project` | W&B project name | `isaacgymenvs` |
| `capture_video` | Record video during training | `False` |

### Configuration Override Examples

```bash
# Override from CLI (Hydra style)
python scripts/train.py task=Humanoid num_envs=2048 seed=123

# Override nested config values
python scripts/train.py task=Ant task.env.clipObservations=10.0

# Override training hyperparameters
python scripts/train.py task=Cartpole train.params.config.learning_rate=1e-3

# Multi-GPU training
torchrun --nproc_per_node=2 scripts/train.py task=Ant multi_gpu=True
```

---

## Detailed Usage

### Step-by-Step Training Guide

#### Step 1: Select a Task

View available tasks and pick one:

```bash
python scripts/list_tasks.py
```

Common tasks include:
- **Cartpole** -- Classic control (simple, fast convergence)
- **Ant** -- Quadruped locomotion
- **Humanoid** -- Bipedal locomotion
- **ShadowHand** -- Dexterous in-hand manipulation
- **FrankaCabinet** -- Robot arm cabinet opening
- **Anymal** / **AnymalTerrain** -- Quadruped on flat/rough terrain

#### Step 2: Configure Training

Each task has paired YAML configs in IsaacGymEnvs:

- `isaacgymenvs/cfg/task/<TaskName>.yaml` -- Environment parameters (obs/action spaces, physics, rewards)
- `isaacgymenvs/cfg/train/<TaskName>PPO.yaml` -- PPO hyperparameters (network size, learning rate, batch sizes)

Override any parameter via CLI:

```bash
python scripts/train.py task=Ant \
    num_envs=4096 \
    headless=True \
    max_iterations=5000 \
    seed=42
```

#### Step 3: Monitor Training

Training logs are written to TensorBoard:

```bash
tensorboard --logdir runs/
```

Key metrics to watch:
- `rewards/frame` -- Mean episode reward over training
- `losses/a_loss` -- Policy (actor) loss
- `losses/c_loss` -- Value (critic) loss
- `performance/step_fps` -- Simulation throughput (env steps/sec)
- `info/kl` -- KL divergence (for adaptive learning rate)

#### Step 4: Evaluate a Checkpoint

```bash
python scripts/evaluate.py task=Cartpole \
    checkpoint=runs/Cartpole_15-14-30-00/nn/Cartpole.pth \
    num_envs=64 \
    headless=False
```

#### Step 5: Inspect/Export a Checkpoint

```bash
python scripts/export_checkpoint.py --checkpoint runs/Cartpole/nn/Cartpole.pth --format info
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `wandb_activate=True` | Enable W&B experiment tracking |
| `wandb_project=my_project` | Set W&B project name |
| `capture_video=True` | Record training rollout videos |
| `multi_gpu=True` | Distribute training across GPUs (use with `torchrun`) |
| `torch_deterministic=True` | Fully deterministic execution (slower) |
| `physics_engine=flex` | Use Flex instead of PhysX |
| `pipeline=cpu` | Use CPU pipeline (for debugging) |

---

## Training Pipeline Architecture

The workflow follows this execution flow:

```
1. Environment Setup         pip install -e . (IsaacGymEnvs)
        │
2. Task Configuration        Hydra merges task + train YAMLs + CLI overrides
        │
3. Environment Creation      isaacgymenvs.make() → VecTask with GPU tensors
        │
4. Agent Initialization      rl_games Runner + PPO agent + network + observers
        │
5. Training Loop             Rollout collection → GAE → PPO update (on GPU)
        │
6. Checkpoint & Logging      .pth saves, TensorBoard, optional WandB
```

### Key Components

- **`isaacgymenvs.make()`** -- Factory function that creates the GPU environment from a task name and config
- **`rl_games.torch_runner.Runner`** -- Orchestrates agent creation, training loop, and checkpoint saving
- **`CommonAgent`** -- Custom PPO agent extending rl_games' A2CAgent with GPU-optimized rollout collection
- **`RLGPUAlgoObserver`** -- Collects episode statistics from GPU environments for TensorBoard logging
- **`WandbAlgoObserver`** -- Optional observer for Weights & Biases integration

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions:
- Type hints on function signatures
- Docstrings with Args/Returns sections
- Logging via Python's `logging` module

---

## References

- [IsaacGymEnvs Repository](https://github.com/isaac-sim/IsaacGymEnvs) -- Source implementation
- [Isaac Gym (NeurIPS 2021)](https://arxiv.org/abs/2108.10470) -- GPU simulation paper
- [rl_games](https://github.com/Denys88/rl_games) -- RL training library
- [Hydra Documentation](https://hydra.cc/docs/intro/) -- Configuration framework
- [Isaac Gym Developer Page](https://developer.nvidia.com/isaac-gym) -- Download and docs

---

## License

This workflow is based on [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) by NVIDIA Corporation, licensed under the BSD 3-Clause License. See the original repository for full license terms.
