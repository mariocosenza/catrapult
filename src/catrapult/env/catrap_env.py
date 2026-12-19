from __future__ import annotations

from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from numpy.typing import NDArray
from .engine import CatrapEngine, GridState
from .generator import LevelGenerator


class CatrapEnv(gym.Env):
    """Goal-conditioned Gymnasium environment for simplified Catrap."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        generator: LevelGenerator | None = None,
        fixed_levels: list[GridState] | None = None,
        grid_shape: tuple[int, int] = (8, 10),
        num_channels: int = 9,
        subgoal_dim: int = 10,
        max_steps: int = 200,
        render_mode: str | None = None,
    ) -> None:
        # TODO: Configure spaces.Dict (multi-channel grid tensor + 5-primitive subgoal vector) and Discrete(6)
        super().__init__()
        raise NotImplementedError

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
        # TODO: Call super().reset(seed=seed), load/generate level, reset engine, return (obs, info)
        super().reset(seed=seed)
        raise NotImplementedError

    def step(
        self,
        action: int,
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        # TODO: Advance CatrapEngine, compute reward, evaluate terminated/truncated, return 5-tuple
        raise NotImplementedError

    def set_subgoal(
        self,
        encoded_subgoal: NDArray[np.float32],
        target_mask: NDArray[np.float32] | None = None,
    ) -> None:
        # TODO: Update active subgoal vector and spatial target/avoid mask from Strategic Planner
        raise NotImplementedError

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        # TODO: Pack 9 channels (walls, platforms, ladders, obstacles, player, blocks, enemies, delta, target_mask) + subgoal
        raise NotImplementedError

    def _build_info(self) -> dict[str, Any]:
        # TODO: Return diagnostics (remaining_enemies, is_deadlock, block_moves, subgoal_completed)
        raise NotImplementedError

    def render(self) -> NDArray[np.uint8] | None:
        # TODO: Lazily initialize PygameRenderer and render current GridState
        raise NotImplementedError

    def close(self) -> None:
        # TODO: Release PygameRenderer resources if initialized
        raise NotImplementedError