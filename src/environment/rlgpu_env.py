"""RL-Games compatible wrappers for Isaac Gym GPU environments.

These wrappers adapt VecTask environments to the IVecEnv interface
expected by rl_games, enabling the library's Runner and Agent to
interact with Isaac Gym's GPU-resident tensors without CPU transfers.

Reference: isaacgymenvs/utils/rlgames_utils.py (RLGPUEnv, ComplexObsRLGPUEnv)
"""

import logging
from typing import Any, Dict, Optional, Tuple

import gym
import numpy as np
import torch
from rl_games.common import env_configurations, vecenv

logger = logging.getLogger(__name__)


class RLGPUEnv(vecenv.IVecEnv):
    """Standard rl_games wrapper for Isaac Gym GPU environments.

    Bridges VecTask's step/reset interface to rl_games' IVecEnv.
    Observations are flat tensors of shape (num_envs, num_obs).
    """

    def __init__(self, config_name: str, num_actors: int, **kwargs: Any) -> None:
        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        return self.env.step(actions)

    def reset(self) -> torch.Tensor:
        return self.env.reset()

    def reset_done(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.env.reset_done()

    def get_number_of_agents(self) -> int:
        return self.env.get_number_of_agents()

    def get_env_info(self) -> Dict[str, gym.spaces.Space]:
        """Return observation, action, and optional state space info."""
        info = {
            "action_space": self.env.action_space,
            "observation_space": self.env.observation_space,
        }
        if hasattr(self.env, "amp_observation_space"):
            info["amp_observation_space"] = self.env.amp_observation_space
        if self.env.num_states > 0:
            info["state_space"] = self.env.state_space
        return info

    def set_train_info(self, env_frames: int, *args: Any, **kwargs: Any) -> None:
        """Forward training progress info to the environment (for curricula)."""
        if hasattr(self.env, "set_train_info"):
            self.env.set_train_info(env_frames, *args, **kwargs)

    def get_env_state(self) -> Optional[dict]:
        """Return serializable environment state for checkpoint saving."""
        if hasattr(self.env, "get_env_state"):
            return self.env.get_env_state()
        return None

    def set_env_state(self, env_state: dict) -> None:
        """Restore environment state from a checkpoint."""
        if hasattr(self.env, "set_env_state"):
            self.env.set_env_state(env_state)


class ComplexObsRLGPUEnv(vecenv.IVecEnv):
    """rl_games wrapper for environments with dictionary observations.

    Used for asymmetric actor-critic setups where the actor and critic
    receive different observation sets (e.g., the critic gets privileged
    state information not available to the actor).
    """

    def __init__(
        self,
        config_name: str,
        num_actors: int,
        obs_spec: Dict[str, Dict],
        **kwargs: Any,
    ) -> None:
        """Initialize the complex observation wrapper.

        Args:
            config_name: rl_games environment config name.
            num_actors: Number of actors (environments).
            obs_spec: Observation specification, e.g.:
                {
                    'obs': {'names': ['obs_1'], 'concat': True, 'space_name': 'observation_space'},
                    'states': {'names': ['state_1'], 'concat': True, 'space_name': 'state_space'},
                }
        """
        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)
        self.obs_spec = obs_spec

    def _generate_obs(
        self, env_obs: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Convert environment observations to rl_games format."""
        return {
            k: self._concat_or_dict(env_obs, v["names"], v["concat"])
            for k, v in self.obs_spec.items()
        }

    def _concat_or_dict(
        self,
        obs_dict: Dict[str, torch.Tensor],
        names: list,
        concat: bool,
    ) -> Any:
        if concat:
            return torch.cat([obs_dict[name] for name in names], dim=1)
        return {k: obs_dict[k] for k in names}

    def step(self, action: torch.Tensor) -> Tuple[Dict, torch.Tensor, torch.Tensor, dict]:
        env_obs, rewards, dones, infos = self.env.step(action)
        return self._generate_obs(env_obs), rewards, dones, infos

    def reset(self) -> Dict[str, Any]:
        return self._generate_obs(self.env.reset())

    def get_number_of_agents(self) -> int:
        return self.env.get_number_of_agents()

    def get_env_info(self) -> Dict[str, gym.spaces.Space]:
        info = {"action_space": self.env.action_space}
        for k, v in self.obs_spec.items():
            if v["concat"]:
                total_dim = sum(
                    self.env.observation_space[s].shape[0] for s in v["names"]
                )
                info[v["space_name"]] = gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(total_dim,), dtype=np.float32
                )
            else:
                info[v["space_name"]] = gym.spaces.Dict(
                    {k: self.env.observation_space[k] for k in v["names"]}
                )
        return info

    def set_train_info(self, env_frames: int, *args: Any, **kwargs: Any) -> None:
        if hasattr(self.env, "set_train_info"):
            self.env.set_train_info(env_frames, *args, **kwargs)

    def get_env_state(self) -> Optional[dict]:
        if hasattr(self.env, "get_env_state"):
            return self.env.get_env_state()
        return None

    def set_env_state(self, env_state: dict) -> None:
        if hasattr(self.env, "set_env_state"):
            self.env.set_env_state(env_state)
