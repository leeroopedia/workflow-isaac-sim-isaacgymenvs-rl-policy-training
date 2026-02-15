"""Training observers for logging and monitoring.

Observers hook into the rl_games training loop to collect metrics
from both the algorithm (losses, learning rate) and the environment
(episode rewards, custom metrics). They write to TensorBoard and
optionally to Weights & Biases.

Reference: isaacgymenvs/utils/rlgames_utils.py (RLGPUAlgoObserver, MultiObserver)
"""

import logging
from collections import deque
from typing import Any, Dict, List

import numpy as np
import torch
from rl_games.common.algo_observer import AlgoObserver

logger = logging.getLogger(__name__)


def _flatten_dict(d: dict, prefix: str = "", separator: str = "/") -> dict:
    """Flatten a nested dictionary into dot-separated keys."""
    result = {}
    for key, value in d.items():
        full_key = f"{prefix}{separator}{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_flatten_dict(value, full_key, separator))
        else:
            result[full_key] = value
    return result


class RLGPUAlgoObserver(AlgoObserver):
    """Observer that logs per-episode stats from GPU environments.

    Collects episode info dictionaries emitted by VecTask environments
    and writes aggregated statistics (mean reward, episode length, custom
    metrics) to TensorBoard at each training epoch.
    """

    def __init__(self) -> None:
        super().__init__()
        self.algo = None
        self.writer = None
        self.ep_infos: List[dict] = []
        self.direct_info: Dict[str, Any] = {}
        self.episode_cumulative: Dict[str, torch.Tensor] = {}
        self.episode_cumulative_avg: Dict[str, deque] = {}
        self.new_finished_episodes: bool = False

    def after_init(self, algo: Any) -> None:
        """Called after the RL agent is initialized."""
        self.algo = algo
        self.writer = self.algo.writer

    def process_infos(self, infos: dict, done_indices: torch.Tensor) -> None:
        """Process info dicts from environment steps.

        Args:
            infos: Dictionary of info from the environment. Expected keys:
                - 'episode': per-episode summary stats
                - 'episode_cumulative': cumulative per-step metrics
            done_indices: Indices of environments that finished an episode.
        """
        if not isinstance(infos, dict):
            return

        if "episode" in infos:
            self.ep_infos.append(infos["episode"])

        if "episode_cumulative" in infos:
            for key, value in infos["episode_cumulative"].items():
                if key not in self.episode_cumulative:
                    self.episode_cumulative[key] = torch.zeros_like(value)
                self.episode_cumulative[key] += value

                for done_idx in done_indices:
                    self.new_finished_episodes = True
                    idx = done_idx.item()
                    if key not in self.episode_cumulative_avg:
                        self.episode_cumulative_avg[key] = deque(
                            [], maxlen=self.algo.games_to_track
                        )
                    self.episode_cumulative_avg[key].append(
                        self.episode_cumulative[key][idx].item()
                    )
                    self.episode_cumulative[key][idx] = 0

        if infos:
            infos_flat = _flatten_dict(infos, separator="/")
            self.direct_info = {}
            for k, v in infos_flat.items():
                if isinstance(v, (float, int)) or (
                    isinstance(v, torch.Tensor) and v.dim() == 0
                ):
                    self.direct_info[k] = v

    def after_print_stats(self, frame: int, epoch_num: int, total_time: float) -> None:
        """Write collected episode stats to TensorBoard."""
        if self.ep_infos:
            for key in self.ep_infos[0]:
                infotensor = torch.tensor([], device=self.algo.device)
                for ep_info in self.ep_infos:
                    val = ep_info[key]
                    if not isinstance(val, torch.Tensor):
                        val = torch.tensor([val])
                    if val.dim() == 0:
                        val = val.unsqueeze(0)
                    infotensor = torch.cat((infotensor, val.to(self.algo.device)))
                self.writer.add_scalar(f"Episode/{key}", torch.mean(infotensor), epoch_num)
            self.ep_infos.clear()

        if self.new_finished_episodes:
            for key in self.episode_cumulative_avg:
                vals = self.episode_cumulative_avg[key]
                self.writer.add_scalar(f"episode_cumulative/{key}", np.mean(vals), frame)
                self.writer.add_scalar(f"episode_cumulative_min/{key}_min", np.min(vals), frame)
                self.writer.add_scalar(f"episode_cumulative_max/{key}_max", np.max(vals), frame)
            self.new_finished_episodes = False

        for k, v in self.direct_info.items():
            self.writer.add_scalar(f"{k}/frame", v, frame)
            self.writer.add_scalar(f"{k}/iter", v, epoch_num)
            self.writer.add_scalar(f"{k}/time", v, total_time)


class MultiObserver(AlgoObserver):
    """Meta-observer that dispatches calls to multiple child observers.

    Allows combining RLGPUAlgoObserver with WandbAlgoObserver, PBT
    observers, or any other AlgoObserver implementations.
    """

    def __init__(self, observers: List[AlgoObserver]) -> None:
        super().__init__()
        self.observers = observers

    def _call_all(self, method: str, *args: Any, **kwargs: Any) -> None:
        for observer in self.observers:
            getattr(observer, method)(*args, **kwargs)

    def before_init(self, base_name: str, config: dict, experiment_name: str) -> None:
        self._call_all("before_init", base_name, config, experiment_name)

    def after_init(self, algo: Any) -> None:
        self._call_all("after_init", algo)

    def process_infos(self, infos: dict, done_indices: torch.Tensor) -> None:
        self._call_all("process_infos", infos, done_indices)

    def after_steps(self) -> None:
        self._call_all("after_steps")

    def after_clear_stats(self) -> None:
        self._call_all("after_clear_stats")

    def after_print_stats(self, frame: int, epoch_num: int, total_time: float) -> None:
        self._call_all("after_print_stats", frame, epoch_num, total_time)
