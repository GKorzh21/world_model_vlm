"""MiniGrid environment wrappers.

We use a *fully observable* top-down RGB render as the observation, so that a
VLM (CLIP) can judge the spatial relation between the agent and the goal
(e.g. "agent at the green goal"). The default MiniGrid POV observation rotates
with the agent and hides the goal, which is unsuitable for VLM scoring.

Action space is reduced to the 3 navigation actions that matter in the empty
room / doorkey tasks:
    0 -> turn left
    1 -> turn right
    2 -> move forward
"""
import numpy as np
import gymnasium as gym
import minigrid  # noqa: F401  (registers envs)
from PIL import Image

NAV_ACTIONS = [0, 1, 2]  # left, right, forward
N_ACTIONS = len(NAV_ACTIONS)


class FullRGBMiniGrid:
    """Thin wrapper exposing a 64x64x3 top-down RGB observation in [0, 1]."""

    def __init__(self, env_id="MiniGrid-Empty-6x6-v0", img_size=64, tile_size=12,
                 max_steps=64, seed=None):
        self.env = gym.make(env_id, render_mode="rgb_array", max_steps=max_steps)
        self.img_size = img_size
        self.tile_size = tile_size
        self.n_actions = N_ACTIONS
        self._rng = np.random.default_rng(seed)

    def _obs(self):
        frame = self.env.unwrapped.get_frame(highlight=False, tile_size=self.tile_size)
        img = Image.fromarray(frame).resize((self.img_size, self.img_size), Image.NEAREST)
        return np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0,1]

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return self._obs(), info

    def step(self, action):
        """action in {0,1,2}. Returns (obs, reward, terminated, truncated, info)."""
        real_a = NAV_ACTIONS[int(action)]
        _, reward, terminated, truncated, info = self.env.step(real_a)
        info["success"] = bool(terminated and reward > 0)
        return self._obs(), float(reward), terminated, truncated, info

    def sample_action(self):
        return int(self._rng.integers(self.n_actions))

    def close(self):
        self.env.close()
