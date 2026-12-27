from __future__ import annotations

from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from numpy.typing import NDArray
from .engine import Action, CatrapEngine, CellType, GridState
from .generator import LevelGenerator


class CatrapEnv(gym.Env):
    """Goal-conditioned Gymnasium environment for simplified Catrap."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        generator: LevelGenerator | None = None,
        fixed_levels: list[GridState] | None = None,
        grid_shape: tuple[int, int] = (10, 13),
        num_channels: int = 8,
        subgoal_dim: int = 10,
        max_steps: int = 200,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if generator is None and not fixed_levels:
            raise ValueError("Provide at least one of `generator` or `fixed_levels`.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")

        self.generator = generator
        self.fixed_levels = fixed_levels
        self.height, self.width = grid_shape
        self.num_channels = num_channels
        self.subgoal_dim = subgoal_dim
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.observation_space = spaces.Dict({
            "grid": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self.num_channels, self.height, self.width),
                dtype=np.float32,
            ),
            "subgoal": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self.subgoal_dim,),
                dtype=np.float32,
            ),
        })
        self.action_space = spaces.Discrete(len(Action))

        self.engine: CatrapEngine | None = None
        self.current_step: int = 0
        self.block_moves: int = 0
        self._prev_occ: NDArray[np.float32] | None = None
        self._active_subgoal = np.zeros((self.subgoal_dim,), dtype=np.float32)
        self._target_mask = np.zeros((self.height, self.width), dtype=np.float32)
        self._renderer: Any = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        self.block_moves = 0
        self._prev_occ = None

        if options is not None and "level_idx" in options and self.fixed_levels:
            initial_state = self.fixed_levels[options["level_idx"]].clone()
        elif self.generator is not None:
            gen_seed = int(self.np_random.integers(0, 2**31 - 1))
            generated = self.generator.generate(seed=gen_seed)
            initial_state = generated[0] if isinstance(generated, tuple) else generated
        else:
            assert self.fixed_levels is not None
            idx = int(self.np_random.integers(0, len(self.fixed_levels)))
            initial_state = self.fixed_levels[idx].clone()

        self.engine = CatrapEngine(initial_state)
        self._active_subgoal.fill(0.0)
        self._target_mask.fill(0.0)

        obs = self._build_observation()
        info = self._build_info()

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(
        self,
        action: int,
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self.engine is None:
            raise RuntimeError("Call `reset()` before calling `step()`.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.current_step += 1
        state = self.engine.step(Action(int(action)))

        enemy_defeated = any(e.startswith("enemy_eliminated:") for e in state.events)
        if any(e.startswith("block_pushed:") for e in state.events):
            self.block_moves += 1

        obs = self._build_observation()
        info = self._build_info()
        #TODO define rewards
        reward = -0.01
        if enemy_defeated:
            reward += 1.0
        if info["subgoal_completed"]:
            reward += 2.0
        if state.is_won:
            reward += 10.0
        elif state.is_failed:
            reward -= 5.0

        terminated = bool(state.is_won or state.is_failed)
        truncated = bool(not terminated and self.current_step >= self.max_steps)

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def set_subgoal(
        self,
        encoded_subgoal: NDArray[np.float32],
        target_mask: NDArray[np.float32] | None = None,
    ) -> None:
        self._active_subgoal = np.asarray(encoded_subgoal, dtype=np.float32).reshape(self.subgoal_dim)
        if target_mask is not None:
            self._target_mask = np.asarray(target_mask, dtype=np.float32).reshape(self.height, self.width)
        else:
            self._target_mask.fill(0.0)

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        assert self.engine is not None
        state = self.engine.state
        grid = np.zeros((self.num_channels, self.height, self.width), dtype=np.float32)

        grid[0] = (state.static_grid == CellType.WALL).astype(np.float32)
        grid[1] = (state.static_grid == CellType.LADDER).astype(np.float32)
        grid[2, state.player_pos[0], state.player_pos[1]] = 1.0
        grid[3] = (state.static_grid == CellType.BLOCK).astype(np.float32)
        grid[4] = (state.static_grid == CellType.ENEMY).astype(np.float32)
        grid[5] = (state.static_grid == CellType.GHOST).astype(np.float32)

        current_occ = grid[2] + grid[3] + grid[4] + grid[5]
        if self._prev_occ is not None:
            grid[6] = np.clip(current_occ - self._prev_occ, -1.0, 1.0)
        self._prev_occ = current_occ.copy()

        grid[7] = self._target_mask

        return {
            "grid": grid,
            "subgoal": self._active_subgoal.copy(),
        }

    def _build_info(self) -> dict[str, Any]:
        assert self.engine is not None
        state = self.engine.state
        remaining_enemies = len(state.enemies)

        positive_targets = self._target_mask > 0.5
        subgoal_completed = False
        if np.any(positive_targets):
            player_on_target = bool(positive_targets[state.player_pos[0], state.player_pos[1]])
            block_on_target = any(positive_targets[br, bc] for br, bc in state.blocks.values())
            subgoal_completed = player_on_target or block_on_target

        return {
            "remaining_enemies": remaining_enemies,
            "is_deadlock": bool(state.is_failed),
            "block_moves": self.block_moves,
            "subgoal_completed": subgoal_completed,
        }

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        assert self.engine is not None
        if self._renderer is None:
            from .renderer import PygameRenderer
            self._renderer = PygameRenderer(
                height=self.height,
                width=self.width,
            )
        return self._renderer.render(self.engine.state, mode=self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
